/* forward.c: the forward pass of Qwen4 (step 16), on the CPU or on a GPU,
 * from the ops of src/ops/ (docs/contract/qwen4-35b-a3b.md, Op contract):
 * the cpu-only line's pass (step C9) in this line's dispatch style, every
 * op through ath_<op>(dev, ...).
 *
 * The residual stream X is [T, hc · hidden]: hc branches, each starting as
 * the token's embedding. A layer adds the n-gram embeddings (layer 1),
 * then mixes the branches into the mixer's input (a gated residual),
 * injects the mixer's output into every branch, and does the same around
 * the MoE. After the last layer a final mix gives the output head's input.
 *
 * Attention is sparse as the reference's: a query with at most
 * indexer_budget complete tokens before its unfinished group of
 * indexer_compress_ratio attends to every token up to itself (up to 2051
 * tokens of context for Qwen4-35B-A3B: ath_attn over the cache, with the
 * positions, as Qwen3.5's), and a later one to the tokens of the groups the
 * indexer scores best and of its unfinished group (ath_index_select, then
 * ath_attn_idx: on both devices, step 17). The indexer's state is each token's key and each complete
 * group's compressed key, kept on every pass (ath_ix_compress decides on
 * the device which tokens complete a group).
 *
 * On a GPU the routed experts are wherever the engine put them (ath_exec
 * .experts: the most used in device memory, the others computed by the CPU
 * from host memory, step 12), in Q8_0 when the checkpoint's are FP8; the
 * n-gram tables stay in host memory, the CPU gathers the rows of the call
 * and copies them over. On the CPU each chosen FP8 expert is dequantized as
 * the reference does (bf16) and runs from there.
 */
#include "qwen4.h"

#include <math.h>
#include <string.h>

/* l2norm() in the reference uses a fixed epsilon (as Qwen3.5) */
#define L2NORM_EPS 1e-6f
/* Qwen4's RMSNorms are zero-centered: weight 1 + w (the gated one aside) */
#define NOFF 1.0f

typedef struct {
    const ath_model         *m;
    const ath_qwen4_model   *q;
    const ath_qwen4_config  *c;
    ath_state               *s;
    ath_arena               *a;
    ath_pool                *pool;  /* CPU: threads for the matmuls, or NULL */
    const ath_device        *dev;   /* NULL: the CPU                        */
    ath_dev_arena           *da;    /* GPU: working memory                  */
    const ath_tensor        *w;     /* GPU: the params' device copies       */
    const ath_exec          *x;     /* where the pass runs (the experts)    */
    ath_dtype                act;
    int64_t                  T, P;  /* tokens in this call, before them      */
    float                    eps;
    ath_tensor               pos;   /* i32 [T]: P, P + 1, ... where the pass runs */
    ath_tensor               rpos;  /* i32 [T]: the rows' RoPE positions: pos, or one
                                     * past them in the draft head (rope_off 1)      */
    int32_t                  rope_off;
    void *const             *snap;  /* ath_batch.snap, or NULL                       */
    const int32_t           *ids;   /* [T] the token ids in host memory      */
    /* GPU: each n-gram layer's rows [T, ple_dim] on the device, queued at the
     * start of the pass (ple_queue) */
    ath_tensor               ple_rows[ATH_QWEN4_MAX_PLE];
    bool                     ple_pending;   /* queued, not yet waited for */
    ath_state *const        *seqs;  /* forward_seqs (step 20): row i's state;
                                     * NULL: every row is s's             */
} fwd;

/* Whether the ops with a state run a row at a time: a row per sequence
 * (step 20), or the states after the first row wanted (f->snap). */
static bool by_row(const fwd *f) { return f->seqs || (f->snap && f->T > 1); }

/* The state of row r. */
static ath_state *seq(const fwd *f, int64_t r) { return f->seqs ? f->seqs[r] : f->s; }

/* ---- tensors ------------------------------------------------------------------- */

static ath_tier tier(const fwd *f) { return f->dev ? ATH_TIER_VRAM : ATH_TIER_RAM; }

/* A new contiguous tensor where the pass runs. */
static ath_status tmp(fwd *f, ath_tensor *t, ath_dtype dt, int32_t ndim, int64_t d0, int64_t d1, int64_t d2)
{
    const int64_t shape[3] = {d0, d1, d2};
    ATH_CHECK(ath_tensor_init(t, dt, ndim, shape, NULL, tier(f)));
    const size_t bytes = ath_tensor_nbytes(t);
    t->data = f->dev ? ath_dev_arena_alloc(f->da, bytes ? bytes : 1, 0) : ath_arena_alloc(f->a, bytes ? bytes : 1, 64);
    return t->data ? ATH_OK : ATH_ERR_NOMEM;
}

/* A new contiguous tensor in host memory, wherever the pass runs. */
static ath_status htmp(fwd *f, ath_tensor *t, ath_dtype dt, int32_t ndim, int64_t d0, int64_t d1, int64_t d2)
{
    const int64_t shape[3] = {d0, d1, d2};
    ATH_CHECK(ath_tensor_init(t, dt, ndim, shape, NULL, ATH_TIER_RAM));
    const size_t bytes = ath_tensor_nbytes(t);
    t->data = ath_arena_alloc(f->a, bytes ? bytes : 1, 64);
    return t->data ? ATH_OK : ATH_ERR_NOMEM;
}

/* The tensor of param p where the pass reads it: its device copy on a GPU,
 * the param itself on the CPU and for params read in host memory. */
static const ath_tensor *W(const fwd *f, const ath_param *p)
{
    return f->w && !(p->flags & ATH_P_HOST) ? &f->w[p - f->m->params] : &p->t;
}

static ath_status view(const ath_tensor *t, ath_tensor *out, int32_t ndim, int64_t d0, int64_t d1, int64_t d2)
{
    const int64_t shape[3] = {d0, d1, d2};
    return ath_tensor_reshape(t, ndim, shape, out);
}

/* A tensor over state memory, on the side the pass runs on. */
static ath_status wrap(const fwd *f, ath_tensor *t, ath_dtype dt, void *data, int32_t ndim, int64_t d0, int64_t d1,
                       int64_t d2)
{
    const int64_t shape[3] = {d0, d1, d2};
    return ath_tensor_init(t, dt, ndim, shape, data, tier(f));
}

/* dst[r, :] = src[r, col : col + n], n the last dimension of dst: exact
 * copies; on a GPU one strided copy on the compute stream. */
static ath_status copy_cols(const fwd *f, const ath_tensor *src, int64_t col, ath_tensor *dst)
{
    const size_t es = ath_dtype_size(src->dtype);
    const int64_t sc = src->shape[src->ndim - 1], dc = dst->shape[dst->ndim - 1];
    const int64_t rows = ath_tensor_numel(dst) / dc;
    if (f->dev)
        return ath_copy_2d(f->dev, dst->data, (size_t)dc * es, (const char *)src->data + (size_t)col * es,
                           (size_t)sc * es, (size_t)dc * es, (size_t)rows, ATH_STREAM_COMPUTE);
    for (int64_t r = 0; r < rows; r++)
        memcpy((char *)dst->data + (size_t)(r * dc) * es, (const char *)src->data + (size_t)(r * sc + col) * es,
               (size_t)dc * es);
    return ATH_OK;
}

/* dst[r, col : col + n] = src[r, :], n the last dimension of src. */
static ath_status put_cols(const fwd *f, const ath_tensor *src, int64_t col, ath_tensor *dst)
{
    const size_t es = ath_dtype_size(src->dtype);
    const int64_t sc = src->shape[src->ndim - 1], dc = dst->shape[dst->ndim - 1];
    const int64_t rows = ath_tensor_numel(src) / sc;
    if (f->dev)
        return ath_copy_2d(f->dev, (char *)dst->data + (size_t)col * es, (size_t)dc * es, src->data, (size_t)sc * es,
                           (size_t)sc * es, (size_t)rows, ATH_STREAM_COMPUTE);
    for (int64_t r = 0; r < rows; r++)
        memcpy((char *)dst->data + (size_t)(r * dc + col) * es, (const char *)src->data + (size_t)(r * sc) * es,
               (size_t)sc * es);
    return ATH_OK;
}

static ath_status copy_bytes(const fwd *f, void *dst, const void *src, size_t bytes)
{
    if (f->dev)
        return ath_copy(f->dev, dst, src, bytes, ATH_STREAM_COMPUTE);
    memcpy(dst, src, bytes);
    return ATH_OK;
}

static ath_status mm(fwd *f, const ath_tensor *x, const ath_param *w, ath_tensor *out)
{
    return ath_matmul(f->dev, f->pool, x, W(f, w), out);
}

/* ---- the gated residual (contract, The residual of four branches) ------------------ */

/* X [T, hc · H] → the block's input h [T, H] and, with an injection weight,
 * w [T, hc]: n = norm of each branch; m = sigmoid(up(silu(down(n) / hc)));
 * h = mean over the branches of m ⊙ n; w = 2 sigmoid(inject(n) / hc). */
static ath_status hc_pre(fwd *f, const ath_qwen4_hc *hc, const ath_tensor *X, ath_tensor *h, ath_tensor *w)
{
    const ath_qwen4_config *c = f->c;
    const int64_t T = X->shape[0], G = c->hc, HC = G * c->hidden;
    ath_tensor n, a, mix;
    ATH_CHECK(tmp(f, &n, f->act, 2, T, HC, 0));
    ATH_CHECK(ath_rmsnorm_groups(f->dev, X, W(f, hc->norm), G, NOFF, f->eps, &n));
    ATH_CHECK(tmp(f, &a, f->act, 2, T, c->hc_rank, 0));
    if (w) {   /* down and the injection weight read the same n: one pass */
        ATH_CHECK(tmp(f, w, f->act, 2, T, G, 0));
        const ath_tensor *ws[2] = {W(f, hc->down), W(f, hc->inject)};
        ath_tensor *os[2] = {&a, w};
        ATH_CHECK(ath_matmul_n(f->dev, f->pool, &n, 2, ws, os));
    } else {
        ATH_CHECK(mm(f, &n, hc->down, &a));
    }
    ATH_CHECK(ath_act_scaled(f->dev, &a, ATH_ACT_SILU, 1.0f / (float)G, 1.0f, &a));
    ATH_CHECK(tmp(f, &mix, f->act, 2, T, HC, 0));
    ATH_CHECK(mm(f, &a, hc->up, &mix));
    ATH_CHECK(ath_act_scaled(f->dev, &mix, ATH_ACT_SIGMOID, 1.0f, 1.0f, &mix));
    ATH_CHECK(tmp(f, h, f->act, 2, T, c->hidden, 0));
    ATH_CHECK(ath_hc_mix(f->dev, &mix, &n, G, h));
    return w ? ath_act_scaled(f->dev, w, ATH_ACT_SIGMOID, 1.0f / (float)G, 2.0f, w) : ATH_OK;
}

/* ---- Gated DeltaNet (as Qwen3.5; the gated norm with a sigmoid gate) ---------------- */

static ath_status gated_deltanet(fwd *f, const ath_qwen4_layer *L, const ath_tensor *h, ath_tensor *y)
{
    const ath_qwen4_config *c = f->c;
    const int64_t T = f->T;
    const int64_t nk = c->lin_k_heads, nv = c->lin_v_heads, dk = c->lin_k_dim, dv = c->lin_v_dim;
    const int64_t key_dim = nk * dk, value_dim = nv * dv, conv_dim = 2 * key_dim + value_dim;
    const ath_dtype act = f->act;

    ath_tensor qkv, z, a, b;
    ATH_CHECK(tmp(f, &qkv, act, 2, T, conv_dim, 0));
    ATH_CHECK(tmp(f, &z, act, 2, T, value_dim, 0));
    ATH_CHECK(tmp(f, &a, act, 2, T, nv, 0));
    ATH_CHECK(tmp(f, &b, act, 2, T, nv, 0));
    const ath_tensor *pw[] = {W(f, L->qkv_proj), W(f, L->z_proj), W(f, L->a_proj), W(f, L->b_proj)};
    ath_tensor *po[] = {&qkv, &z, &a, &b};
    ATH_CHECK(ath_matmul_n(f->dev, f->pool, h, 4, pw, po));

    /* the convolution over all channels, then q, k, v as column ranges of
     * its output, read where they are (Qwen3.5's, step 10) */
    ath_tensor conv_state, mixed, q, k, v;
    ATH_CHECK(tmp(f, &mixed, act, 2, T, conv_dim, 0));
    /* the ops with a state: on every row at once, or a row at a time on its
     * sequence's state (f->seqs), with the states after the first row copied
     * aside (f->snap): the same bits */
    const int64_t per = by_row(f) ? 1 : T;
    const bool snap = f->snap && T > 1;
    for (int64_t t0 = 0; t0 < T; t0 += per) {
        ath_tensor xs = qkv, ms = mixed;
        ATH_CHECK(wrap(f, &conv_state, act, seq(f, t0)->buf[L->conv_state], 2, c->conv_kernel - 1, conv_dim, 0));
        if (per == 1) {
            ATH_CHECK(ath_tensor_slice(&qkv, 0, t0, 1, &xs));
            ATH_CHECK(ath_tensor_slice(&mixed, 0, t0, 1, &ms));
        }
        ATH_CHECK(ath_conv(f->dev, &xs, W(f, L->conv), &conv_state, ATH_ACT_SILU, &ms));
        if (snap && t0 == 0)
            ATH_CHECK(copy_bytes(f, f->snap[L->conv_state], conv_state.data, ath_tensor_nbytes(&conv_state)));
    }
    const size_t es = ath_dtype_size(act);
    ATH_CHECK(wrap(f, &q, act, mixed.data, 3, T, nk, dk));
    ATH_CHECK(wrap(f, &k, act, (char *)mixed.data + (size_t)key_dim * es, 3, T, nk, dk));
    ATH_CHECK(wrap(f, &v, act, (char *)mixed.data + (size_t)(2 * key_dim) * es, 3, T, nv, dv));
    q.stride[0] = k.stride[0] = v.stride[0] = conv_dim;

    ath_tensor g, beta, rec, o;
    ATH_CHECK(tmp(f, &g, ATH_DTYPE_F32, 2, T, nv, 0));
    ATH_CHECK(tmp(f, &beta, act, 2, T, nv, 0));
    ATH_CHECK(ath_gdn_gates(f->dev, &a, &b, W(f, L->a_log), false, W(f, L->dt_bias), &g, &beta));
    ATH_CHECK(tmp(f, &o, act, 3, T, nv, dv));
    for (int64_t t0 = 0; t0 < T; t0 += per) {
        ath_tensor qs = q, ks = k, vs = v, gs = g, bs = beta, os = o;
        ATH_CHECK(wrap(f, &rec, ATH_DTYPE_F32, seq(f, t0)->buf[L->recurrent], 3, nv, dk, dv));
        if (per == 1) {
            ATH_CHECK(ath_tensor_slice(&q, 0, t0, 1, &qs));
            ATH_CHECK(ath_tensor_slice(&k, 0, t0, 1, &ks));
            ATH_CHECK(ath_tensor_slice(&v, 0, t0, 1, &vs));
            ATH_CHECK(ath_tensor_slice(&g, 0, t0, 1, &gs));
            ATH_CHECK(ath_tensor_slice(&beta, 0, t0, 1, &bs));
            ATH_CHECK(ath_tensor_slice(&o, 0, t0, 1, &os));
        }
        ATH_CHECK(ath_gdn(f->dev, &qs, &ks, &vs, &gs, &bs, (float)(1.0 / sqrt((double)dk)), L2NORM_EPS, false, &rec,
                          f->da, &os));
        if (snap && t0 == 0)
            ATH_CHECK(copy_bytes(f, f->snap[L->recurrent], rec.data, ath_tensor_nbytes(&rec)));
    }

    ath_tensor o_rows, z_rows, on, on_flat;
    ATH_CHECK(view(&o, &o_rows, 2, T * nv, dv, 0));
    ATH_CHECK(view(&z, &z_rows, 2, T * nv, dv, 0));
    ATH_CHECK(tmp(f, &on, act, 2, T * nv, dv, 0));
    ATH_CHECK(ath_rmsnorm_gated_act(f->dev, &o_rows, &z_rows, W(f, L->norm), ATH_ACT_SIGMOID, f->eps, &on));
    ATH_CHECK(view(&on, &on_flat, 2, T, value_dim, 0));
    return mm(f, &on_flat, L->out_proj, y);
}

/* ---- sparse attention ---------------------------------------------------------------- */

/* The queries from row i0 on, each over the tokens the indexer picks for
 * it (contract, Sparse attention): its best ix_budget / ix_ratio complete
 * groups and its unfinished group, in order of position (ath_index_select),
 * then attention over them (ath_attn_idx). The launches do not depend on
 * the positions (the groups of the whole cache, the positions in device
 * memory), so a decode step past graph_until is recorded once (step 17). */
static ath_status sparse_rows(fwd *f, ath_state *s, const ath_qwen4_layer *L, const ath_tensor *qk,
                              const ath_tensor *qr, const ath_tensor *kc, const ath_tensor *vc, int64_t i0, int64_t Ts,
                              float scale, ath_tensor *o)
{
    const ath_qwen4_config *c = f->c;
    const int64_t D = c->ix_dim, R = c->ix_ratio, GB = c->ix_budget / R;
    const int64_t ixh = c->ix_heads, rs = GB * R + R - 1;
    const ath_dtype act = f->act;
    /* the indexer's queries of the sparse rows: QK-norm per head, then RoPE */
    ath_tensor qks, qi, src, dst, qi_rows, qn, qn3, qrot, comp, ps, rps, qrs, os, idx, last;
    ATH_CHECK(ath_tensor_slice(qk, 0, i0, Ts, &qks));
    ATH_CHECK(ath_tensor_slice(&f->pos, 0, i0, Ts, &ps));
    ATH_CHECK(ath_tensor_slice(&f->rpos, 0, i0, Ts, &rps));
    ATH_CHECK(tmp(f, &qi, act, 2, Ts * ixh, D, 0));
    ATH_CHECK(view(&qks, &src, 2, Ts, (ixh + c->ix_kv_heads) * D, 0));
    ATH_CHECK(view(&qi, &dst, 2, Ts, ixh * D, 0));
    ATH_CHECK(copy_cols(f, &src, 0, &dst));
    ATH_CHECK(view(&qi, &qi_rows, 2, Ts * ixh, D, 0));
    ATH_CHECK(tmp(f, &qn, act, 2, Ts * ixh, D, 0));
    ATH_CHECK(ath_rmsnorm(f->dev, &qi_rows, W(f, L->ix_q_norm), NOFF, f->eps, &qn));
    ATH_CHECK(view(&qn, &qn3, 3, Ts, ixh, D));
    ATH_CHECK(tmp(f, &qrot, act, 3, Ts, ixh, D));
    ATH_CHECK(ath_rope(f->dev, &qn3, &rps, c->rope_dim, (float)c->rope_theta, &qrot));
    ATH_CHECK(wrap(f, &comp, act, s->buf[L->ix_tail], 2, s->capacity / R, D, 0));
    /* the keys of each query, then attention over them */
    ATH_CHECK(tmp(f, &idx, ATH_DTYPE_I32, 2, Ts, rs, 0));
    ATH_CHECK(tmp(f, &last, ATH_DTYPE_I32, 1, Ts, 0, 0));
    ATH_CHECK(ath_index_select(f->dev, &qrot, NULL, &comp, &ps, R, GB, f->a, f->da, &idx, &last));
    ATH_CHECK(ath_tensor_slice(qr, 0, i0, Ts, &qrs));
    ATH_CHECK(ath_tensor_slice(o, 0, i0, Ts, &os));
    return ath_attn_idx(f->dev, &qrs, kc, vc, &idx, &last, scale, f->da, &os);
}

/* Full attention as Qwen3.5's (query and output gate interleaved per head,
 * QK-norm, RoPE, the KV cache, the output gated by sigmoid(gate), o_proj),
 * sparse: the queries whose complete groups fit the indexer's budget attend
 * to every key up to themselves, the others to the keys the indexer picks.
 * First the indexer's state: the keys of the call's tokens, then the
 * compressed key of every group they complete. */
/* Rows [r0, r0 + n) of the pass, all of state s from position P on: the
 * indexer's state (their keys, the compressed key of every group they
 * complete), their keys and values into the cache, then attention. */
static ath_status attend(fwd *f, ath_state *s, const ath_qwen4_layer *L, int64_t P, int64_t r0, int64_t n,
                         const ath_tensor *newk, const ath_tensor *k_new, const ath_tensor *v_new,
                         const ath_tensor *qk, const ath_tensor *qr, float scale, ath_tensor *o)
{
    const ath_qwen4_config *c = f->c;
    const int64_t cap = s->capacity, nkv = c->n_kv_heads, hd = c->head_dim, D = c->ix_dim, R = c->ix_ratio;
    const ath_dtype act = f->act;
    int64_t Td = 0;   /* the dense queries: at most ix_budget / ix_ratio complete groups up to them */
    while (Td < n && (P + Td + 1) / R <= c->ix_budget / R)
        Td++;
    char *kv = s->buf[L->kv];
    ath_tensor kc, vc, keys, comp, nks, kns, vns, ps;
    ATH_CHECK(wrap(f, &kc, act, kv, 3, cap, nkv, hd));
    ATH_CHECK(wrap(f, &vc, act, kv + ath_tensor_nbytes(&kc), 3, cap, nkv, hd));
    ATH_CHECK(wrap(f, &keys, act, s->buf[L->ix_keys], 2, cap, D, 0));
    ATH_CHECK(wrap(f, &comp, act, s->buf[L->ix_tail], 2, cap / R, D, 0));
    ATH_CHECK(ath_tensor_slice(newk, 0, r0, n, &nks));
    ATH_CHECK(ath_tensor_slice(k_new, 0, r0, n, &kns));
    ATH_CHECK(ath_tensor_slice(v_new, 0, r0, n, &vns));
    ATH_CHECK(ath_tensor_slice(&f->pos, 0, r0, n, &ps));
    ATH_CHECK(ath_scatter_rows(f->dev, &nks, &ps, &keys));
    ATH_CHECK(ath_ix_compress(f->dev, &keys, &ps, R, W(f, L->ix_k_norm), NOFF, f->eps, c->rope_dim,
                              (float)c->rope_theta, f->rope_off, &comp));
    ATH_CHECK(ath_scatter_rows(f->dev, &kns, &ps, &kc));
    ATH_CHECK(ath_scatter_rows(f->dev, &vns, &ps, &vc));

    /* the dense queries over the cache up to their positions, the others
     * over the keys the indexer picks */
    if (Td > 0) {
        ath_tensor qd, od, pd;
        ATH_CHECK(ath_tensor_slice(qr, 0, r0, Td, &qd));
        ATH_CHECK(ath_tensor_slice(o, 0, r0, Td, &od));
        ATH_CHECK(ath_tensor_slice(&f->pos, 0, r0, Td, &pd));
        ATH_CHECK(ath_attn(f->dev, &qd, &kc, &vc, &pd, scale, f->da, &od));
    }
    if (Td < n)
        ATH_CHECK(sparse_rows(f, s, L, qk, qr, &kc, &vc, r0 + Td, n - Td, scale, o));
    return ATH_OK;
}

static ath_status attention(fwd *f, const ath_qwen4_layer *L, const ath_tensor *h, ath_tensor *y)
{
    const ath_qwen4_config *c = f->c;
    const int64_t T = f->T;
    const int64_t nh = c->n_heads, nkv = c->n_kv_heads, hd = c->head_dim;
    const int64_t D = c->ix_dim, ixh = c->ix_heads;
    const ath_dtype act = f->act;
    for (int64_t r = 0; r < (f->seqs ? T : 1); r++)
        if (seq(f, r)->kv != act) {
            ath_log(ATH_LOG_ERROR, "qwen4: the KV cache in %s: only in the activation dtype (step 17)",
                    ath_dtype_name(seq(f, r)->kv));
            return ATH_ERR_UNSUPPORTED;
        }

    /* projections: query and gate, keys, values, the indexer's queries and key */
    ath_tensor qg, k, v_new, v_flat, qk, newk;
    ATH_CHECK(tmp(f, &qg, act, 2, T, nh * 2 * hd, 0));
    ATH_CHECK(tmp(f, &k, act, 2, T, nkv * hd, 0));
    ATH_CHECK(tmp(f, &v_new, act, 3, T, nkv, hd));
    ATH_CHECK(view(&v_new, &v_flat, 2, T, nkv * hd, 0));
    ATH_CHECK(tmp(f, &qk, act, 2, T, (ixh + c->ix_kv_heads) * D, 0));
    const ath_tensor *pw[] = {W(f, L->q_proj), W(f, L->k_proj), W(f, L->v_proj), W(f, L->ix_qk)};
    ath_tensor *po[] = {&qg, &k, &v_flat, &qk};
    ATH_CHECK(ath_matmul_n(f->dev, f->pool, h, 4, pw, po));
    ATH_CHECK(tmp(f, &newk, act, 2, T, D, 0));
    ATH_CHECK(copy_cols(f, &qk, ixh * D, &newk));

    /* query and gate apart, QK-norm, RoPE */
    ath_tensor qg_rows, q, q_rows, gate, gate_rows, k_rows, qn, kn, qn3, kn3, qr, k_new;
    ATH_CHECK(tmp(f, &q, act, 3, T, nh, hd));
    ATH_CHECK(tmp(f, &gate, act, 3, T, nh, hd));
    ATH_CHECK(view(&qg, &qg_rows, 2, T * nh, 2 * hd, 0));
    ATH_CHECK(view(&q, &q_rows, 2, T * nh, hd, 0));
    ATH_CHECK(view(&gate, &gate_rows, 2, T * nh, hd, 0));
    ATH_CHECK(copy_cols(f, &qg_rows, 0, &q_rows));     /* per head: query [0, hd), gate [hd, 2 hd) */
    ATH_CHECK(copy_cols(f, &qg_rows, hd, &gate_rows));
    ATH_CHECK(view(&k, &k_rows, 2, T * nkv, hd, 0));
    ATH_CHECK(tmp(f, &qn, act, 2, T * nh, hd, 0));
    ATH_CHECK(tmp(f, &kn, act, 2, T * nkv, hd, 0));
    ATH_CHECK(ath_rmsnorm(f->dev, &q_rows, W(f, L->q_norm), NOFF, f->eps, &qn));
    ATH_CHECK(ath_rmsnorm(f->dev, &k_rows, W(f, L->k_norm), NOFF, f->eps, &kn));
    ATH_CHECK(view(&qn, &qn3, 3, T, nh, hd));
    ATH_CHECK(view(&kn, &kn3, 3, T, nkv, hd));
    ATH_CHECK(tmp(f, &qr, act, 3, T, nh, hd));
    ATH_CHECK(tmp(f, &k_new, act, 3, T, nkv, hd));
    ATH_CHECK(ath_rope(f->dev, &qn3, &f->rpos, c->rope_dim, (float)c->rope_theta, &qr));
    ATH_CHECK(ath_rope(f->dev, &kn3, &f->rpos, c->rope_dim, (float)c->rope_theta, &k_new));

    /* the states and attention: the call's rows, or a row per sequence */
    ath_tensor o, o_flat, gate_flat, og;
    const float scale = (float)(1.0 / sqrt((double)hd));
    ATH_CHECK(tmp(f, &o, act, 3, T, nh, hd));
    if (f->seqs) {
        for (int64_t r = 0; r < T; r++)
            ATH_CHECK(attend(f, seq(f, r), L, seq(f, r)->n_past, r, 1, &newk, &k_new, &v_new, &qk, &qr, scale, &o));
    } else {
        ATH_CHECK(attend(f, f->s, L, f->P, 0, T, &newk, &k_new, &v_new, &qk, &qr, scale, &o));
    }
    ATH_CHECK(view(&o, &o_flat, 2, T, nh * hd, 0));
    ATH_CHECK(view(&gate, &gate_flat, 2, T, nh * hd, 0));
    ATH_CHECK(tmp(f, &og, act, 2, T, nh * hd, 0));
    ATH_CHECK(ath_sigmoid_mul(f->dev, &o_flat, &gate_flat, &og));
    return mm(f, &og, L->o_proj, y);
}

/* ---- the MoE (contract, Mixers and the MoE) ----------------------------------------- */

/* An expert's matrix as the CPU reads it: a bf16 or f32 weight as it is,
 * an FP8 one dequantized as the reference does (bf16, in the arena). */
static ath_status cpu_weight(fwd *f, const ath_qwen4_w *w, ath_tensor *out)
{
    if (!w->scale) {
        *out = w->w->t;
        return ATH_OK;
    }
    ATH_CHECK(htmp(f, out, ATH_DTYPE_BF16, 2, w->w->t.shape[0], w->w->t.shape[1], 0));
    return ath_fp8_dequant_ref(&w->w->t, &w->scale->t, f->c->fp8_block, out);
}

/* The shared expert's output ys and its gate's logit sg. */
static ath_status shared_expert(fwd *f, const ath_qwen4_layer *L, const ath_tensor *h, ath_tensor *sg, ath_tensor *ys)
{
    const int64_t T = f->T, Is = f->c->shared_inter;
    ath_tensor gs, us, hs;
    ATH_CHECK(tmp(f, &gs, f->act, 2, T, Is, 0));
    ATH_CHECK(tmp(f, &us, f->act, 2, T, Is, 0));
    ATH_CHECK(tmp(f, &hs, f->act, 2, T, Is, 0));
    const ath_tensor *pw[] = {W(f, L->shared_gate_proj), W(f, L->shared_up_proj), W(f, L->shared_gate)};
    ath_tensor *po[] = {&gs, &us, sg};
    ATH_CHECK(ath_matmul_n(f->dev, f->pool, h, 3, pw, po));
    ATH_CHECK(ath_swiglu(f->dev, &gs, &us, &hs));
    return mm(f, &hs, L->shared_down_proj, ys);
}

/* The router's logits rounded to the activation dtype (the reference's
 * bf16 linear), then softmax, the k best, their weights renormalized
 * (ath_moe_route: norm_topk); the routed experts, on a GPU beside the
 * shared expert and its gate (ath_moe_experts_begin: with an expert away
 * from the device the GPU has that to do while the CPU computes); out = Σ w y + sigmoid(gate) · shared, rounded once
 * (ath_moe_combine; the reference adds expert by expert, rounding each
 * time: within a bf16 rounding of it). */
static ath_status moe(fwd *f, int32_t l, const ath_qwen4_layer *L, const ath_tensor *h, ath_tensor *out)
{
    const ath_qwen4_config *c = f->c;
    const int64_t T = f->T, H = c->hidden, E = c->n_experts, k = c->n_active;
    const int64_t I = c->expert_inter;
    const ath_dtype act = f->act;

    ath_tensor logits, lf, sg, ids, w, ys, y;
    ATH_CHECK(tmp(f, &logits, act, 2, T, E, 0));
    ATH_CHECK(mm(f, h, L->router, &logits));
    lf = logits;
    if (act != ATH_DTYPE_F32) {
        ATH_CHECK(tmp(f, &lf, ATH_DTYPE_F32, 2, T, E, 0));
        ATH_CHECK(ath_act_scaled(f->dev, &logits, ATH_ACT_NONE, 1.0f, 1.0f, &lf));
    }
    ATH_CHECK(tmp(f, &ids, ATH_DTYPE_I32, 2, T, k, 0));
    ATH_CHECK(tmp(f, &w, act, 2, T, k, 0));
    ATH_CHECK(f->dev ? ath_moe_route_gpu(f->dev, &lf, &ids, &w) : ath_moe_route_ref(&lf, &ids, &w));
    ATH_CHECK(tmp(f, &sg, act, 2, T, 1, 0));
    ATH_CHECK(tmp(f, &ys, act, 2, T, H, 0));
    ATH_CHECK(tmp(f, &y, act, 3, T, k, H));
    if (f->dev) {
        const ath_moe_experts *ex = f->x->experts ? &f->x->experts[l] : NULL;
        if (!ex || !ex->dev_tab || !f->x->moe_ws) {
            ath_log(ATH_LOG_ERROR, "qwen4: a MoE layer on a GPU needs the engine's experts (ath_exec.experts)");
            return ATH_ERR_UNSUPPORTED;
        }
        ath_tensor hb;
        ath_moe_pending p;
        ATH_CHECK(tmp(f, &hb, act, 3, T, k, I));
        ATH_CHECK(ath_moe_experts_begin(f->dev, h, &ids, ex, f->x->moe_ws, false, &hb, &y, &p));
        const ath_status st = shared_expert(f, L, h, &sg, &ys), en = ath_moe_experts_end(f->dev, &p);
        ATH_CHECK(st != ATH_OK ? st : en);
    } else {
        ATH_CHECK(shared_expert(f, L, h, &sg, &ys));
        /* each chosen expert once: its weights read (dequantized), then its tokens */
        const int32_t *id = ids.data;
        const size_t es = ath_dtype_size(act);
        for (int32_t e = 0; e < E; e++) {
            bool used = false;
            for (int64_t i = 0; i < T * k && !used; i++)
                used = id[i] == e;
            if (!used)
                continue;
            const ath_arena_pos mark = ath_arena_mark(f->a);
            ath_tensor gw, uw, dw;
            ATH_CHECK(cpu_weight(f, &L->gate_proj[e], &gw));
            ATH_CHECK(cpu_weight(f, &L->up_proj[e], &uw));
            ATH_CHECK(cpu_weight(f, &L->down_proj[e], &dw));
            for (int64_t i = 0; i < T * k; i++) {
                if (id[i] != e)
                    continue;
                ath_tensor xr, cell;
                ATH_CHECK(ath_tensor_slice(h, 0, i / k, 1, &xr));
                ATH_CHECK(wrap(f, &cell, act, (char *)y.data + (size_t)(i * H) * es, 2, 1, H, 0));
                ATH_CHECK(ath_moe_expert_ref(&xr, &gw, &uw, &dw, &cell));
            }
            ath_arena_reset(f->a, mark);
        }
    }
    return f->dev ? ath_moe_combine_gpu(f->dev, &y, &w, &ys, &sg, out) : ath_moe_combine_ref(&y, &w, &ys, &sg, out);
}

/* ---- n-gram embeddings (contract, N-gram embeddings) -------------------------------- */

/* The token ids each n-gram of token t reads: tok[s] is the token s
 * positions back, or eos when that position is before the sequence or past
 * an end of text (_shift_right_ignore_eos). hist holds the ids of the
 * ngram − 1 positions before this call, then the call's. */
static void ngram_tokens(const ath_qwen4_config *c, const int32_t *hist, int64_t t, int32_t *tok)
{
    const int32_t N = c->ngram;
    const int32_t *at = hist + (N - 1) + t;   /* the token itself */
    tok[0] = at[0];
    bool cut = false;   /* an end of text at one of the positions t − s + 1 … t − 1 */
    for (int32_t s = 1; s < N; s++) {
        if (s > 1)
            cut = cut || at[-(s - 1)] == c->eos;
        tok[s] = cut ? c->eos : at[-s];
    }
}

/* The rows of T n-grams, gathered from the tables in host memory into out
 * [T, ple_dim] (act): each head's row times the tables' scale (FP8Embedding:
 * the row in the scale's dtype, times it). The ids state gives the ids
 * before them (end of text before the first token, !cont) and takes their
 * last ngram − 1 (and, with after1, the ones a pass of the first token
 * alone leaves there: ath_batch.snap); hist holds T + ngram ids, rows
 * T · heads.
 *
 * Every row of the call first, its page asked for without waiting
 * (ath_ckpt_prefetch; the cpu-only line's C11), then the gather: the tables
 * (20 GB for Qwen4-35B-A3B) stay on the disk, read where they lie, and the
 * reads of the rows that are not cached run together instead of one page
 * fault after another (a fresh 4096-token prompt: 65,536 rows, 94,074 major
 * faults and a TTFT of 15 s before). */
static void ngram_fill(const ath_qwen4_config *c, const ath_qwen4_ple *p, int32_t *state, int32_t *after1, bool cont,
                       const int32_t *ids, int64_t T, ath_dtype act, void *out, int32_t *hist, int64_t *rows)
{
    const int64_t D = c->ple_dim;
    const int32_t N = c->ngram, heads = (N - 1) * c->heads_per_ngram;
    const int64_t dh = D / heads;
    for (int32_t i = 0; i < N - 1; i++)
        hist[i] = cont ? state[i] : c->eos;
    memcpy(hist + N - 1, ids, (size_t)T * sizeof *hist);
    for (int32_t i = 0; i < N - 1; i++)
        state[i] = hist[T + i];
    for (int32_t i = 0; after1 && i < N - 1; i++)
        after1[i] = hist[1 + i];
    const float scale = p->table_scale
                            ? ath_round_to(act, ath_load_f32(p->table_scale->t.data, p->table_scale->t.dtype, 0))
                            : 1.0f;
    for (int64_t t = 0; t < T; t++) {
        int32_t tok[8];
        ngram_tokens(c, hist, t, tok);
        for (int32_t order = 2, hd = 0; order <= N; order++) {
            uint64_t mixed = 0;
            for (int32_t s = 0; s < order; s++)
                mixed ^= (uint64_t)tok[s] * (uint64_t)p->mult[s];
            for (int32_t i = 0; i < c->heads_per_ngram; i++, hd++) {
                int64_t r = (int64_t)mixed % p->size[hd];
                r = (r < 0 ? r + p->size[hd] : r) + p->offset[hd];
                rows[t * heads + hd] = r;
                const ath_tensor *sh = &p->shards[r / p->shard_rows]->t;
                const size_t es = ath_dtype_size(sh->dtype);
                ath_ckpt_prefetch(p->ckpt, (const uint8_t *)sh->data + (size_t)(r % p->shard_rows * dh) * es,
                                  (size_t)dh * es);
            }
        }
    }
    for (int64_t t = 0; t < T; t++)
        for (int32_t hd = 0; hd < heads; hd++) {
            const int64_t r = rows[t * heads + hd];
            const ath_tensor *sh = &p->shards[r / p->shard_rows]->t;
            const int64_t row = r % p->shard_rows;
            for (int64_t j = 0; j < dh; j++) {
                const float v = sh->dtype == ATH_DTYPE_F8_E4M3
                                    ? ath_f8e4m3_to_f32(((const uint8_t *)sh->data)[row * dh + j]) * scale
                                    : ath_load_f32(sh->data, sh->dtype, row * dh + j);
                ath_store_f32(out, act, t * D + hd * dh + j, v);
            }
        }
}

/* The CPU's pass: the call's rows into e [T, ple_dim] (host memory). */
static ath_status ngram_rows(fwd *f, const ath_qwen4_ple *p, ath_tensor *e)
{
    int32_t *hist = ath_arena_alloc(f->a, (size_t)(f->T + f->c->ngram) * sizeof *hist, 64);
    int64_t *rows = ath_arena_alloc(f->a, (size_t)f->T * 32 * sizeof *rows, 64);
    if (!hist || !rows || !f->ids)
        return hist && rows ? ATH_ERR_INVALID_ARG : ATH_ERR_NOMEM;
    ATH_CHECK(htmp(f, e, f->act, 2, f->T, f->c->ple_dim, 0));
    if (!f->seqs) {
        ngram_fill(f->c, p, f->s->buf[p->ids_state], f->snap ? f->snap[p->ids_state] : NULL, f->P > 0, f->ids, f->T,
                   f->act, e->data, hist, rows);
        return ATH_OK;
    }
    const size_t row = (size_t)f->c->ple_dim * ath_dtype_size(f->act);
    for (int64_t r = 0; r < f->T; r++)   /* a row per sequence (step 20) */
        ngram_fill(f->c, p, f->seqs[r]->buf[p->ids_state], NULL, f->seqs[r]->n_past > 0, f->ids + r, 1, f->act,
                   (char *)e->data + (size_t)r * row, hist, rows);
    return ATH_OK;
}

/* ---- the n-gram rows on a GPU (step 17) ----------------------------------------------
 * The CPU gathers them inside the device's stream, so that a pass needs no
 * ids in host memory (a device batch: the decoder's recorded steps): the
 * ids and the first position to pinned memory, the rows on a thread of the
 * runtime (ath_host_call), back to the device. On the side stream from the
 * start of the pass, so that they overlap the layers before the first
 * n-gram layer, which waits for them. In pieces of at most WS_TOKENS
 * tokens, one after the other on the stream: the ids state goes from each
 * to the next. The ids state is the CPU's while a pass is queued: copy or
 * reset a state after its passes have finished (ath_model_forward with
 * logits on the host waits for them).
 *
 * A pass of at most WS_TOKENS tokens leaves its rows in pinned memory and a
 * kernel of the n-gram layer reads them there (2026-12-24, ath_embed on the
 * rows as a table): a copy would wait in the copy engine behind the experts
 * that the tier moves between steps, 0.4 ms of a decoded token. */

enum { WS_TOKENS = 256, WS_RING = 8 };

typedef struct q4_ws q4_ws;

typedef struct {
    q4_ws    *ws;
    int32_t   T;                               /* the piece's tokens */
    int32_t   at;                              /* its first row in rows */
    ath_dtype act;
    int32_t  *ids_state[ATH_QWEN4_MAX_PLE];    /* each n-gram layer's, host memory */
    int32_t  *after1[ATH_QWEN4_MAX_PLE];       /* ath_batch.snap's, or NULL        */
} ple_job;

struct q4_ws {
    const ath_device      *d;
    const ath_qwen4_model *q;
    int32_t               *in;       /* pinned [WS_TOKENS + 1]: the piece's ids, then its first position */
    void                  *rows;     /* pinned [n_ple][WS_TOKENS][ple_dim] f32-sized */
    int32_t               *hist;     /* [WS_TOKENS + ngram]                          */
    int64_t               *picked;   /* [WS_TOKENS][32]: the piece's table rows      */
    void                  *iota;     /* device [WS_TOKENS]: 0, 1, 2, …               */
    ath_event              ready, done;
    ath_arena              kept;     /* the jobs of recorded passes, for the engine's life */
    ple_job                ring[WS_RING];
    int32_t                next;
};

static void *ws_rows(const q4_ws *ws, int32_t i)
{
    return (char *)ws->rows + (size_t)i * WS_TOKENS * (size_t)ws->q->c.ple_dim * sizeof(float);
}

static void ple_run(void *ctx)
{
    const ple_job *j = ctx;
    const q4_ws *ws = j->ws;
    const ath_qwen4_config *c = &ws->q->c;
    const bool cont = ws->in[WS_TOKENS] > 0;
    for (int32_t i = 0; i < c->n_ple; i++)
        ngram_fill(c, &ws->q->ple[i], j->ids_state[i], j->after1[i], cont, ws->in, j->T, j->act,
                   (char *)ws_rows(ws, i) + (size_t)j->at * (size_t)c->ple_dim * ath_dtype_size(j->act), ws->hist,
                   ws->picked);
}

/* A job that lasts as long as the work that runs it (as src/ops/moe.c's):
 * kept for ever when a graph records it, otherwise a slot of the ring. */
static ath_status ws_job(q4_ws *ws, ple_job **out)
{
    bool capturing = false;
    ATH_CHECK(ath_stream_capturing(ws->d, ATH_STREAM_COMPUTE, &capturing));
    if (capturing) {
        *out = ath_arena_alloc(&ws->kept, sizeof **out, _Alignof(ple_job));
        return *out ? ATH_OK : ATH_ERR_NOMEM;
    }
    if (ws->next == WS_RING) {
        ATH_CHECK(ath_stream_sync(ws->d, ATH_STREAM_D2H));
        ws->next = 0;
    }
    *out = &ws->ring[ws->next++];
    return ATH_OK;
}

/* Every n-gram layer's rows for the call into f->ple_rows, after the ids
 * (device) and the positions are ready on the compute stream. */
static ath_status ple_queue(fwd *f, const ath_tensor *ids)
{
    q4_ws *ws = f->x->family_ws;
    const ath_qwen4_config *c = f->c;
    if (!ws || ws->d != f->dev) {
        ath_log(ATH_LOG_ERROR, "qwen4: a pass on a GPU needs the engine's working state (ath_exec.family_ws)");
        return ATH_ERR_INVALID_ARG;
    }
    const ath_device *d = f->dev;
    const int64_t T = f->T, D = c->ple_dim;
    const size_t es = ath_dtype_size(f->act);
    for (int32_t i = 0; i < c->n_ple; i++)
        ATH_CHECK(tmp(f, &f->ple_rows[i], f->act, 2, T, D, 0));
    ATH_CHECK(ath_event_record(d, &ws->ready, ATH_STREAM_COMPUTE));
    ATH_CHECK(ath_stream_wait(d, ATH_STREAM_D2H, &ws->ready));
    /* pieces of the call's tokens, or (f->seqs, step 20) a row per sequence */
    const int64_t piece = f->seqs ? 1 : WS_TOKENS;
    const bool stay = T <= WS_TOKENS;   /* every row fits in pinned memory: ple reads them there */
    for (int64_t t0 = 0; t0 < T; t0 += piece) {
        const int64_t n = T - t0 < piece ? T - t0 : piece;
        ple_job *j;
        ATH_CHECK(ws_job(ws, &j));
        *j = (ple_job){.ws = ws, .T = (int32_t)n, .at = stay ? (int32_t)t0 : 0, .act = f->act};
        for (int32_t i = 0; i < c->n_ple; i++)
            j->ids_state[i] = seq(f, t0)->buf[f->q->ple[i].ids_state],
            j->after1[i] = f->snap && t0 == 0 ? f->snap[f->q->ple[i].ids_state] : NULL;
        ATH_CHECK(ath_copy(d, ws->in, (const int32_t *)ids->data + t0, (size_t)n * sizeof(int32_t), ATH_STREAM_D2H));
        ATH_CHECK(ath_copy(d, ws->in + WS_TOKENS, (const int32_t *)f->pos.data + t0, sizeof(int32_t), ATH_STREAM_D2H));
        ATH_CHECK(ath_host_call(d, ATH_STREAM_D2H, ple_run, j));
        for (int32_t i = 0; i < c->n_ple && !stay; i++)
            ATH_CHECK(ath_copy(d, (char *)f->ple_rows[i].data + (size_t)(t0 * D) * es, ws_rows(ws, i),
                               (size_t)(n * D) * es, ATH_STREAM_D2H));
    }
    ATH_CHECK(ath_event_record(d, &ws->done, ATH_STREAM_D2H));
    f->ple_pending = true;
    return ATH_OK;
}

/* A pass that fails before its first n-gram layer still joins the side
 * stream back (a recording needs every stream it forked joined). */
static ath_status ple_join(fwd *f, ath_status st)
{
    if (f->ple_pending) {
        const q4_ws *ws = f->x->family_ws;
        ath_stream_wait(f->dev, ATH_STREAM_COMPUTE, &ws->done);
        f->ple_pending = false;
    }
    return st;
}

void ath_qwen4_ws_close(void *p)
{
    q4_ws *ws = p;
    if (!ws)
        return;
    if (ws->d) {
        ath_stream_sync(ws->d, ATH_STREAM_D2H);   /* no job may still be running */
        ath_event_destroy(ws->d, &ws->ready);
        ath_event_destroy(ws->d, &ws->done);
        ath_pinned_free(ws->d, ws->in);
        ath_pinned_free(ws->d, ws->rows);
        ath_dev_free(ws->d, ws->iota);
    }
    ath_arena_free(&ws->kept);
    memset(ws, 0, sizeof *ws);
}

ath_status ath_qwen4_ws_open(const ath_model *m, const ath_device *d, ath_arena *a, void **out)
{
    const ath_qwen4_model *q = m->family_data;
    *out = NULL;
    if (q->c.n_ple == 0)
        return ATH_OK;
    q4_ws *ws = ath_arena_zalloc(a, sizeof *ws, _Alignof(q4_ws));
    int32_t *hist = ath_arena_alloc(a, (size_t)(WS_TOKENS + q->c.ngram) * sizeof *hist, 64);
    int64_t *picked = ath_arena_alloc(a, (size_t)WS_TOKENS * 32 * sizeof *picked, 64);
    if (!ws || !hist || !picked)
        return ATH_ERR_NOMEM;
    ws->d = d, ws->q = q, ws->hist = hist, ws->picked = picked;
    ath_arena_init(&ws->kept, 0);
    void *in = NULL;
    ath_status st = ath_pinned_alloc(d, (WS_TOKENS + 1) * sizeof(int32_t), &in);
    ws->in = in;
    if (st == ATH_OK)
        st = ath_pinned_alloc(d, (size_t)q->c.n_ple * WS_TOKENS * (size_t)q->c.ple_dim * sizeof(float), &ws->rows);
    if (st == ATH_OK)
        st = ath_dev_alloc(d, WS_TOKENS * sizeof(int32_t), &ws->iota);
    if (st == ATH_OK) {
        for (int32_t i = 0; i < WS_TOKENS; i++)
            ws->in[i] = i;
        st = ath_copy(d, ws->iota, ws->in, WS_TOKENS * sizeof(int32_t), ATH_STREAM_COMPUTE);
        if (st == ATH_OK)
            st = ath_stream_sync(d, ATH_STREAM_COMPUTE);
    }
    if (st == ATH_OK)
        st = ath_event_create(d, &ws->ready, false);
    if (st == ATH_OK)
        st = ath_event_create(d, &ws->done, false);
    if (st != ATH_OK) {
        ath_qwen4_ws_close(ws);
        return st;
    }
    *out = ws;
    return ATH_OK;
}

/* X += gated n-gram values (contract): key = norm_key(key_proj(e)) per
 * branch, value = value_proj(e), query = norm_query(X) per branch, gv the
 * gate of their dot product times value, then the dilated convolution of
 * its norm (the last (conv − 1) · ngram rows in the state) added to it. */
static ath_status ple(fwd *f, const ath_qwen4_ple *p, ath_tensor *X)
{
    const ath_qwen4_config *c = f->c;
    const int64_t T = f->T, G = c->hc, H = c->hidden, HC = G * H;
    const ath_dtype act = f->act;
    ath_tensor e;
    if (f->dev) {   /* queued at the start of the pass (ple_queue) */
        const q4_ws *ws = f->x->family_ws;
        ATH_CHECK(ath_stream_wait(f->dev, ATH_STREAM_COMPUTE, &ws->done));
        f->ple_pending = false;
        e = f->ple_rows[p - f->q->ple];
        if (T <= WS_TOKENS) {
            ath_tensor rows, at;
            ATH_CHECK(ath_tensor_init(&rows, act, 2, (const int64_t[]){T, c->ple_dim},
                                      ws_rows(ws, (int32_t)(p - f->q->ple)), ATH_TIER_PINNED));
            ATH_CHECK(ath_tensor_init(&at, ATH_DTYPE_I32, 1, &T, ws->iota, ATH_TIER_VRAM));
            ATH_CHECK(ath_embed(f->dev, &rows, &at, &e));
        }
    } else {
        ATH_CHECK(ngram_rows(f, p, &e));
    }
    ath_tensor key, keyn, value, query, gv, gvn, cv, conv_state;
    ATH_CHECK(tmp(f, &key, act, 2, T, HC, 0));
    ATH_CHECK(tmp(f, &value, act, 2, T, H, 0));
    const ath_tensor *pw[] = {W(f, p->key_proj), W(f, p->value_proj)};
    ath_tensor *po[] = {&key, &value};
    ATH_CHECK(ath_matmul_n(f->dev, f->pool, &e, 2, pw, po));
    ATH_CHECK(tmp(f, &keyn, act, 2, T, HC, 0));
    ATH_CHECK(ath_rmsnorm_groups(f->dev, &key, W(f, p->norm_key), G, NOFF, f->eps, &keyn));
    ATH_CHECK(tmp(f, &query, act, 2, T, HC, 0));
    ATH_CHECK(ath_rmsnorm_groups(f->dev, X, W(f, p->norm_query), G, NOFF, f->eps, &query));
    ATH_CHECK(tmp(f, &gv, act, 2, T, HC, 0));
    ATH_CHECK(ath_ple_gate(f->dev, &keyn, &query, &value, G, &gv));
    ATH_CHECK(tmp(f, &gvn, act, 2, T, HC, 0));
    ATH_CHECK(ath_rmsnorm_groups(f->dev, &gv, W(f, p->norm_conv), G, NOFF, f->eps, &gvn));
    ATH_CHECK(tmp(f, &cv, act, 2, T, HC, 0));
    const int64_t S = (int64_t)(c->ple_conv - 1) * c->ngram;   /* the convolution's last inputs */
    const int64_t per = by_row(f) ? 1 : T;
    for (int64_t t0 = 0; t0 < T; t0 += per) {
        ath_tensor xs = gvn, ys = cv;
        ATH_CHECK(wrap(f, &conv_state, act, seq(f, t0)->buf[p->conv_state], 2, S, HC, 0));
        if (per == 1) {
            ATH_CHECK(ath_tensor_slice(&gvn, 0, t0, 1, &xs));
            ATH_CHECK(ath_tensor_slice(&cv, 0, t0, 1, &ys));
        }
        ATH_CHECK(ath_conv_dilated(f->dev, &xs, W(f, p->conv), &conv_state, c->ngram, ATH_ACT_SILU, &ys));
        if (f->snap && T > 1 && t0 == 0)
            ATH_CHECK(copy_bytes(f, f->snap[p->conv_state], conv_state.data, ath_tensor_nbytes(&conv_state)));
    }
    ATH_CHECK(ath_add(f->dev, &gv, &cv, &gv));
    return ath_add(f->dev, X, &gv, X);
}

/* ---- a layer and the whole pass ----------------------------------------------------- */

/* Layer l of the schedule: a main layer, or the draft head's after them. */
static ath_status layer(fwd *f, int32_t l, ath_tensor *X)
{
    const bool draft = l >= f->c->n_layers;
    const ath_qwen4_layer *L = draft ? &f->q->draft[l - f->c->n_layers] : &f->q->layer[l];
    const bool attn = draft || f->c->mixer[l] == ATH_QWEN4_ATTENTION;
    const int64_t G = f->c->hc;
    if (L->ple >= 0)
        ATH_CHECK(ple(f, &f->q->ple[L->ple], X));
    ath_tensor h, w, y;
    ATH_CHECK(hc_pre(f, &L->hc_attn, X, &h, &w));
    ATH_CHECK(tmp(f, &y, f->act, 2, f->T, f->c->hidden, 0));
    ATH_CHECK(attn ? attention(f, L, &h, &y) : gated_deltanet(f, L, &h, &y));
    ATH_CHECK(ath_hc_inject(f->dev, X, &y, &w, G, X));
    ATH_CHECK(hc_pre(f, &L->hc_mlp, X, &h, &w));
    ATH_CHECK(moe(f, l, L, &h, &y));
    return ath_hc_inject(f->dev, X, &y, &w, G, X);
}

/* The logits of X's last row, or of every row (as many as logits has): a
 * final mix, then the output head. On a GPU, logits in host memory wait for
 * the pass. */
static ath_status project(fwd *f, const ath_qwen4_hc *mixer, const ath_tensor *X, ath_tensor *logits, bool on_dev)
{
    const int64_t n = logits->shape[0];
    ath_tensor rows, out, l = *logits;
    ATH_CHECK(ath_tensor_slice(X, 0, X->shape[0] - n, n, &rows));
    ATH_CHECK(hc_pre(f, mixer, &rows, &out, NULL));
    if (f->dev && !on_dev)
        ATH_CHECK(tmp(f, &l, ATH_DTYPE_F32, 2, n, f->m->vocab_size, 0));
    ATH_CHECK(mm(f, &out, f->q->head, &l));
    if (!f->dev || on_dev)
        return ATH_OK;
    ATH_CHECK(ath_copy(f->dev, logits->data, l.data, ath_tensor_nbytes(&l), ATH_STREAM_COMPUTE));
    return ath_stream_sync(f->dev, ATH_STREAM_COMPUTE);
}

static ath_status run(fwd *fp, const ath_batch *b, const ath_hooks *h, ath_arena *scratch)
{
    fwd f = *fp;
    const ath_qwen4_model *q = f.q;
    const ath_qwen4_config *c = f.c;
    const int64_t T = f.T, H = c->hidden, G = c->hc;
    const bool on_dev = b->flags & ATH_BATCH_DEVICE;
    /* token ids and positions (as Qwen3.5's): given in device memory with a
     * device batch; otherwise on the host and, on a GPU, copied over */
    ath_tensor ids, e, X;
    const int64_t one[1] = {T};
    if (on_dev) {
        ATH_CHECK(ath_tensor_init(&ids, ATH_DTYPE_I32, 1, one, (void *)b->tokens, ATH_TIER_VRAM));
        ATH_CHECK(ath_tensor_init(&f.pos, ATH_DTYPE_I32, 1, one, (void *)b->pos, ATH_TIER_VRAM));
    } else {
        f.ids = b->tokens;
        ath_tensor pos_host;
        ATH_CHECK(htmp(&f, &pos_host, ATH_DTYPE_I32, 1, T, 0, 0));
        for (int64_t i = 0; i < T; i++)
            ((int32_t *)pos_host.data)[i] = f.seqs ? f.seqs[i]->n_past : (int32_t)(f.P + i);
        if (f.dev) {
            ATH_CHECK(tmp(&f, &ids, ATH_DTYPE_I32, 1, T, 0, 0));
            ATH_CHECK(tmp(&f, &f.pos, ATH_DTYPE_I32, 1, T, 0, 0));
            ATH_CHECK(ath_copy(f.dev, ids.data, b->tokens, (size_t)T * sizeof(int32_t), ATH_STREAM_COMPUTE));
            ATH_CHECK(ath_copy(f.dev, f.pos.data, pos_host.data, (size_t)T * sizeof(int32_t), ATH_STREAM_COMPUTE));
        } else {
            ATH_CHECK(ath_tensor_init(&ids, ATH_DTYPE_I32, 1, one, (void *)b->tokens, ATH_TIER_RAM));
            f.pos = pos_host;
        }
    }
    f.rpos = f.pos;
    /* the embedding into every branch; then the n-gram rows' side stream: a
     * recorded step runs what was queued before the fork without waiting for
     * the runtime's thread that gathers them */
    ATH_CHECK(tmp(&f, &e, f.act, 2, T, H, 0));
    ATH_CHECK(ath_embed(f.dev, W(&f, q->embed), &ids, &e));
    ATH_CHECK(tmp(&f, &X, f.act, 2, T, G * H, 0));
    for (int64_t g = 0; g < G; g++)
        ATH_CHECK(put_cols(&f, &e, g * H, &X));
    if (f.dev && c->n_ple > 0)
        ATH_CHECK(ple_queue(&f, &ids));

    for (int32_t l = 0; l < c->n_layers; l++) {
        if (h && h->on_residual)
            h->on_residual(h->u, l, &X);
        const ath_arena_pos mark = ath_arena_mark(scratch);
        const ath_dev_arena_pos dmark = f.dev ? ath_dev_arena_mark(f.da) : (ath_dev_arena_pos){0};
        const ath_status st = layer(&f, l, &X);
        if (f.dev)
            ath_dev_arena_reset(f.da, dmark);   /* the next layer's work comes after on the stream */
        ath_arena_reset(scratch, mark);
        ATH_CHECK(ple_join(&f, st));
    }
    if (h && h->on_residual)
        h->on_residual(h->u, c->n_layers, &X);
    if (b->hidden)   /* the draft head reads the branches before the final mix */
        ATH_CHECK(copy_bytes(&f, b->hidden->data, X.data, ath_tensor_nbytes(&X)));
    if (!b->logits)
        return ATH_OK;

    /* the final mix gives the output head's input (it replaces the final norm),
     * on the rows that need logits */
    return project(&f, &q->mixer, &X, b->logits, on_dev);
}

ath_status ath_qwen4_forward(const ath_model *m, const ath_batch *b, ath_state *s, const ath_hooks *h,
                             ath_arena *scratch, const ath_exec *x_)
{
    const ath_qwen4_model *q = m->family_data;
    fwd f = {
        .m = m, .q = q, .c = &q->c, .s = s, .a = scratch, .pool = x_->pool, .dev = x_->dev, .da = x_->scratch,
        .w = x_->dev ? x_->weights : NULL, .x = x_, .act = s->act, .T = b->n_tokens, .P = s->n_past,
        .eps = (float)q->c.rms_eps, .snap = b->snap,
    };
    return run(&f, b, h, scratch);
}

/* The draft head, as the reference's MtpLayerHC (contract, The MTP head):
 * e = fc_embedding(norm(embedding of the token after each row)); each
 * branch b of the row's hidden (the main model's branches before its final
 * mix) becomes fc_hidden(norm_b(hidden_b)) + e; the head's layers; its own
 * final mix; the output head. The rows' caches are at their positions,
 * their RoPE one past them (rope_off). */
ath_status ath_qwen4_draft(const ath_model *m, const ath_draft *d, ath_state *s, ath_arena *scratch, const ath_exec *x_)
{
    const ath_qwen4_model *q = m->family_data;
    const ath_qwen4_config *c = &q->c;
    if (!q->n_draft)
        return ATH_ERR_UNSUPPORTED;
    fwd f = {
        .m = m, .q = q, .c = c, .s = s, .a = scratch, .pool = x_->pool, .dev = x_->dev, .da = x_->scratch,
        .w = x_->dev ? x_->weights : NULL, .x = x_, .act = s->act, .T = d->n_tokens, .P = d->pos0,
        .eps = (float)c->rms_eps, .rope_off = 1,
    };
    if (f.dev && !W(&f, q->d_enorm)->data) {
        ath_log(ATH_LOG_ERROR, "qwen4: the draft head is not on the device (the engine places it on request)");
        return ATH_ERR_UNSUPPORTED;
    }
    const int64_t T = f.T, H = c->hidden, G = c->hc, HC = G * H;
    const bool on_dev = d->flags & ATH_BATCH_DEVICE;
    /* the tokens and the positions, pos0 … pos0 + T: the rows' are the first T, RoPE's the last */
    ath_tensor ids, ps;
    if (on_dev) {
        ATH_CHECK(ath_tensor_init(&ids, ATH_DTYPE_I32, 1, &T, (void *)d->tokens, ATH_TIER_VRAM));
        ATH_CHECK(ath_tensor_init(&ps, ATH_DTYPE_I32, 1, (const int64_t[]){T + 1}, (void *)d->pos, ATH_TIER_VRAM));
    } else {
        ATH_CHECK(htmp(&f, &ps, ATH_DTYPE_I32, 1, T + 1, 0, 0));
        for (int64_t i = 0; i <= T; i++)
            ((int32_t *)ps.data)[i] = (int32_t)(f.P + i);
        ATH_CHECK(ath_tensor_init(&ids, ATH_DTYPE_I32, 1, &T, (void *)d->tokens, ATH_TIER_RAM));
        if (f.dev) {
            const ath_tensor hp = ps;
            ATH_CHECK(tmp(&f, &ids, ATH_DTYPE_I32, 1, T, 0, 0));
            ATH_CHECK(tmp(&f, &ps, ATH_DTYPE_I32, 1, T + 1, 0, 0));
            ATH_CHECK(ath_copy(f.dev, ids.data, d->tokens, (size_t)T * sizeof(int32_t), ATH_STREAM_COMPUTE));
            ATH_CHECK(ath_copy(f.dev, ps.data, hp.data, (size_t)(T + 1) * sizeof(int32_t), ATH_STREAM_COMPUTE));
        }
    }
    ATH_CHECK(ath_tensor_slice(&ps, 0, 0, T, &f.pos));
    ATH_CHECK(ath_tensor_slice(&ps, 0, 1, T, &f.rpos));

    ath_tensor e, en, ep, hn, hn_rows, hp, eb, eb_rows, X, X_rows;
    ATH_CHECK(tmp(&f, &e, f.act, 2, T, H, 0));
    ATH_CHECK(ath_embed(f.dev, W(&f, q->embed), &ids, &e));
    ATH_CHECK(tmp(&f, &en, f.act, 2, T, H, 0));
    ATH_CHECK(ath_rmsnorm(f.dev, &e, W(&f, q->d_enorm), NOFF, f.eps, &en));
    ATH_CHECK(tmp(&f, &ep, f.act, 2, T, H, 0));
    ATH_CHECK(mm(&f, &en, q->d_fc_e, &ep));
    ATH_CHECK(tmp(&f, &hn, f.act, 2, T, HC, 0));
    ATH_CHECK(ath_rmsnorm_groups(f.dev, d->hidden, W(&f, q->d_hnorm), G, NOFF, f.eps, &hn));
    ATH_CHECK(view(&hn, &hn_rows, 2, T * G, H, 0));
    ATH_CHECK(tmp(&f, &hp, f.act, 2, T * G, H, 0));
    ATH_CHECK(mm(&f, &hn_rows, q->d_fc_h, &hp));
    ATH_CHECK(tmp(&f, &eb, f.act, 2, T, HC, 0));   /* e once per branch */
    for (int64_t g = 0; g < G; g++)
        ATH_CHECK(put_cols(&f, &ep, g * H, &eb));
    ATH_CHECK(view(&eb, &eb_rows, 2, T * G, H, 0));
    ATH_CHECK(tmp(&f, &X, f.act, 2, T, HC, 0));
    ATH_CHECK(view(&X, &X_rows, 2, T * G, H, 0));
    ATH_CHECK(ath_add(f.dev, &hp, &eb_rows, &X_rows));
    for (int32_t i = 0; i < q->n_draft; i++)
        ATH_CHECK(layer(&f, c->n_layers + i, &X));
    return d->logits ? project(&f, &q->d_mixer, &X, d->logits, on_dev) : ATH_OK;
}

/* A row per sequence (step 20): the ops with a state (the n-gram rows and
 * their convolution, the GDN's, attend) run a row at a time on its own,
 * the others on every row at once, as they give each row the bits it gets
 * alone. */
ath_status ath_qwen4_forward_seqs(const ath_model *m, const ath_batch *b, ath_state *const *states,
                                  ath_arena *scratch, const ath_exec *x_)
{
    const ath_qwen4_model *q = m->family_data;
    fwd f = {
        .m = m, .q = q, .c = &q->c, .s = states[0], .a = scratch, .pool = x_->pool, .dev = x_->dev,
        .da = x_->scratch, .w = x_->dev ? x_->weights : NULL, .x = x_, .act = states[0]->act, .T = b->n_tokens,
        .P = states[0]->n_past, .eps = (float)q->c.rms_eps, .seqs = states,
    };
    return run(&f, b, NULL, scratch);
}
