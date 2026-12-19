/* forward.c: the forward pass of Qwen4 on the CPU (step C9), from the ops
 * of src/ops/ (docs/contract/qwen4-35b-a3b.md, Op contract).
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
 * tokens of context for Qwen4-35B-A3B), and a later one to the tokens of
 * the groups the indexer scores best and of its unfinished group
 * (ath_index_topk_ref, then one query of attention over the gathered keys).
 * The indexer's state is each token's key and each complete group's
 * compressed key.
 *
 * The draft head (step C10, contract The MTP head) is one more such layer
 * over the next token's embedding and the main model's branches before its
 * final mix, then its own final mix and the output head.
 */
#include "qwen4.h"

#include <math.h>
#include <string.h>

/* l2norm() in the reference uses a fixed epsilon (as Qwen3.5) */
#define L2NORM_EPS 1e-6f

typedef struct {
    const ath_model         *m;
    const ath_qwen4_model   *q;
    const ath_qwen4_config  *c;
    ath_state               *s;
    ath_arena               *a;
    ath_pool                *pool;
    ath_dtype                act;
    int64_t                  T, P;
    float                    eps;
    ath_tensor               pos;   /* i32 [T]: P, P + 1, ... */
    const int32_t           *ids;   /* [T]                    */
    ath_profile             *prof;
    void *const             *steps;
    /* RoPE positions are P + i + rope_off: 0, or 1 in the draft head (its
     * row at position p reads the token at p + 1 and the reference gives it
     * position p + 1; the groups of the indexer still start at multiples of
     * ix_ratio of the cache) */
    int32_t                  rope_off;
} fwd;

#define OP(f, kind, call)                                          \
    do {                                                           \
        const double op_t0_ = (f)->prof ? ath_clock_s() : 0.0;     \
        ATH_CHECK(call);                                           \
        if ((f)->prof)                                             \
            (f)->prof->seconds[kind] += ath_clock_s() - op_t0_;    \
    } while (0)

/* ---- tensors ------------------------------------------------------------------- */

static ath_status tmp(fwd *f, ath_tensor *t, ath_dtype dt, int32_t ndim, int64_t d0, int64_t d1, int64_t d2)
{
    const int64_t shape[3] = {d0, d1, d2};
    ATH_CHECK(ath_tensor_init(t, dt, ndim, shape, NULL, ATH_TIER_RAM));
    const size_t bytes = ath_tensor_nbytes(t);
    t->data = ath_arena_alloc(f->a, bytes ? bytes : 1, 64);
    return t->data ? ATH_OK : ATH_ERR_NOMEM;
}

static ath_status view(const ath_tensor *t, ath_tensor *out, int32_t ndim, int64_t d0, int64_t d1, int64_t d2)
{
    const int64_t shape[3] = {d0, d1, d2};
    return ath_tensor_reshape(t, ndim, shape, out);
}

static ath_status wrap(ath_tensor *t, ath_dtype dt, void *data, int32_t ndim, int64_t d0, int64_t d1, int64_t d2)
{
    const int64_t shape[3] = {d0, d1, d2};
    return ath_tensor_init(t, dt, ndim, shape, data, ATH_TIER_RAM);
}

/* dst[r, :] = src[r, col : col + width of dst]: exact copies. */
static void copy_cols(const ath_tensor *src, int64_t col, ath_tensor *dst)
{
    const size_t es = ath_dtype_size(src->dtype);
    const int64_t sc = src->shape[src->ndim - 1], dc = dst->shape[dst->ndim - 1];
    const int64_t rows = ath_tensor_numel(dst) / dc;
    for (int64_t r = 0; r < rows; r++)
        memcpy((char *)dst->data + (size_t)(r * dc) * es, (const char *)src->data + (size_t)(r * sc + col) * es,
               (size_t)dc * es);
}

/* A bf16 matmul weight with its packed copy, if prepare made one; rows r0 … r0
 * + rows of it (r0 a multiple of 16) as the panels of that copy. */
static ath_mm_weight mmw(const fwd *f, const ath_param *p)
{
    return (ath_mm_weight){.w = &p->t, .pairs = f->q->packed ? f->q->packed[p - f->m->params] : NULL};
}

static ath_mm_weight mmw_rows(const fwd *f, const ath_param *p, int64_t r0, const ath_tensor *slice)
{
    ath_mm_weight w = mmw(f, p);
    w.w = slice;
    if (w.pairs)
        w.pairs += (size_t)(r0 / 16) * (size_t)((p->t.shape[1] + 1) / 2) * 16;
    return w;
}

static ath_status mm(fwd *f, const ath_tensor *x, const ath_param *w, ath_tensor *out)
{
    const ath_mm_weight mw = mmw(f, w);
    OP(f, ATH_PROF_MATMUL, ath_matmul_fast_w(x, &mw, out, f->pool, f->a));
    return ATH_OK;
}

/* An FP8 weight's panels, if prepare made them (step C11). */
static const void *fp8_packed(const fwd *f, const ath_param *p)
{
    return f->q->packed8 ? f->q->packed8[p - f->m->params] : NULL;
}

/* An FP8 or bf16 weight. */
static ath_status mm_w(fwd *f, const ath_tensor *x, const ath_qwen4_w *w, ath_tensor *out)
{
    if (w->scale)
        OP(f, ATH_PROF_MATMUL, ath_matmul_fp8_fast(x, &w->w->t, fp8_packed(f, w->w), &w->scale->t, f->c->fp8_block, out,
                                                   f->pool, f->a));
    else
        OP(f, ATH_PROF_MATMUL, ath_matmul_fast(x, &w->w->t, out, f->pool, f->a));
    return ATH_OK;
}

/* ---- the gated residual (contract, The residual of four branches) ------------------ */

/* X [T, hc · H] → the block's input h [T, H] and, with an injection weight,
 * w [T, hc]: n = norm of each branch; m = sigmoid(up(silu(down(n) / hc)));
 * h = mean over the branches of m ⊙ n; w = 2 sigmoid(inject(n) / hc). */
static ath_status hc_pre(fwd *f, const ath_qwen4_hc *hc, const ath_tensor *X, ath_tensor *h, ath_tensor *w)
{
    const ath_qwen4_config *c = f->c;
    const int64_t T = f->T, G = c->hc, HC = G * c->hidden;
    ath_tensor n, a, mix;
    ATH_CHECK(tmp(f, &n, f->act, 2, T, HC, 0));
    OP(f, ATH_PROF_NORM, ath_rmsnorm_groups_fast(X, &hc->norm->t, G, 1.0f, f->eps, &n, f->pool));
    ATH_CHECK(tmp(f, &a, f->act, 2, T, c->hc_rank, 0));
    ath_tensor w16 = {0};
    if (w && hc->inject16_pairs) {   /* the injection weight padded to 16 rows, with down in one call */
        ATH_CHECK(tmp(f, &w16, f->act, 2, T, 16, 0));
        const ath_mm_weight ws[2] = {mmw(f, hc->down), {.w = &hc->inject16, .pairs = hc->inject16_pairs}};
        ath_tensor *os[2] = {&a, &w16};
        OP(f, ATH_PROF_MATMUL, ath_matmul_fast_n(&n, ws, os, 2, f->pool, f->a));
    } else {
        ATH_CHECK(mm(f, &n, hc->down, &a));
    }
    OP(f, ATH_PROF_ELEMENTWISE, ath_act_fast(&a, ATH_ACT_SILU, 1.0f / (float)G, 1.0f, &a, f->pool));
    ATH_CHECK(tmp(f, &mix, f->act, 2, T, HC, 0));
    ATH_CHECK(mm(f, &a, hc->up, &mix));
    OP(f, ATH_PROF_ELEMENTWISE, ath_act_fast(&mix, ATH_ACT_SIGMOID, 1.0f, 1.0f, &mix, f->pool));
    ATH_CHECK(tmp(f, h, f->act, 2, T, c->hidden, 0));
    OP(f, ATH_PROF_ELEMENTWISE, ath_hc_mix_fast(&mix, &n, G, h, f->pool));
    if (!w)
        return ATH_OK;
    ATH_CHECK(tmp(f, w, f->act, 2, T, G, 0));
    if (w16.data)
        copy_cols(&w16, 0, w);
    else
        ATH_CHECK(mm(f, &n, hc->inject, w));
    OP(f, ATH_PROF_ELEMENTWISE, ath_act_fast(w, ATH_ACT_SIGMOID, 1.0f / (float)G, 2.0f, w, f->pool));
    return ATH_OK;
}

/* ---- Gated DeltaNet (as Qwen3.5; the gated norm with a sigmoid gate) ---------------- */

static ath_status gated_deltanet(fwd *f, const ath_qwen4_layer *L, const ath_tensor *xn, ath_tensor *out)
{
    const ath_qwen4_config *c = f->c;
    const int64_t T = f->T;
    const int64_t nk = c->lin_k_heads, nv = c->lin_v_heads, dk = c->lin_k_dim, dv = c->lin_v_dim;
    const int64_t key_dim = nk * dk, value_dim = nv * dv, K1 = c->conv_kernel - 1;
    const ath_dtype act = f->act;

    /* q, k and v as three row ranges of in_proj_qkv, with the convolution's
     * channels in the same order */
    ath_tensor wpart[3], cpart[3];
    const int64_t start[3] = {0, key_dim, 2 * key_dim}, len[3] = {key_dim, key_dim, value_dim};
    for (int i = 0; i < 3; i++) {
        ATH_CHECK(ath_tensor_slice(&L->qkv_proj->t, 0, start[i], len[i], &wpart[i]));
        ATH_CHECK(ath_tensor_slice(&L->conv->t, 0, start[i], len[i], &cpart[i]));
    }
    ath_tensor qp, kp, vp, z, a, b;
    ATH_CHECK(tmp(f, &qp, act, 2, T, key_dim, 0));
    ATH_CHECK(tmp(f, &kp, act, 2, T, key_dim, 0));
    ATH_CHECK(tmp(f, &vp, act, 2, T, value_dim, 0));
    ATH_CHECK(tmp(f, &z, act, 2, T, value_dim, 0));
    ATH_CHECK(tmp(f, &a, act, 2, T, nv, 0));
    ATH_CHECK(tmp(f, &b, act, 2, T, nv, 0));
    {
        const ath_mm_weight w[6] = {mmw_rows(f, L->qkv_proj, start[0], &wpart[0]),
                                    mmw_rows(f, L->qkv_proj, start[1], &wpart[1]),
                                    mmw_rows(f, L->qkv_proj, start[2], &wpart[2]),
                                    mmw(f, L->z_proj), mmw(f, L->a_proj), mmw(f, L->b_proj)};
        ath_tensor *o[6] = {&qp, &kp, &vp, &z, &a, &b};
        OP(f, ATH_PROF_MATMUL, ath_matmul_fast_n(xn, w, o, 6, f->pool, f->a));
    }
    /* the conv state after each token but the last (ath_batch.steps) */
    if (f->steps && f->steps[L->conv_state] && T > 1) {
        const int64_t es = (int64_t)ath_dtype_size(act), state_bytes = K1 * (2 * key_dim + value_dim) * es;
        const ath_tensor *part_in[3] = {&qp, &kp, &vp};
        const char *pre = f->s->buf[L->conv_state];
        char *dst = f->steps[L->conv_state];
        for (int p = 0, off = 0; p < 3; off += (int)(K1 * len[p] * es), p++) {
            const int64_t rb = len[p] * es;
            for (int64_t t = 0; t + 1 < T; t++)
                for (int64_t r = 0; r < K1; r++) {
                    const int64_t src = t + 1 + r;
                    const char *from = src < K1 ? pre + off + src * rb : (const char *)part_in[p]->data + (src - K1) * rb;
                    memcpy(dst + t * state_bytes + off + r * rb, from, (size_t)rb);
                }
        }
    }
    ath_tensor qn, kn, v, v2, g, beta, rec, o;
    ATH_CHECK(tmp(f, &qn, ATH_DTYPE_F32, 3, T, nk, dk));
    ATH_CHECK(tmp(f, &kn, ATH_DTYPE_F32, 3, T, nk, dk));
    ATH_CHECK(tmp(f, &v, act, 3, T, nv, dv));
    ATH_CHECK(view(&v, &v2, 2, T, value_dim, 0));
    {
        ath_tensor qn2, kn2, part;
        ATH_CHECK(view(&qn, &qn2, 2, T, key_dim, 0));
        ATH_CHECK(view(&kn, &kn2, 2, T, key_dim, 0));
        char *st = f->s->buf[L->conv_state];
        ATH_CHECK(wrap(&part, act, st, 2, K1, key_dim, 0));
        OP(f, ATH_PROF_CONV, ath_conv_l2norm_fast(&qp, &cpart[0], &part, ATH_ACT_SILU, act, dk, L2NORM_EPS, &qn2,
                                                  f->pool, f->a));
        st += ath_tensor_nbytes(&part);
        ATH_CHECK(wrap(&part, act, st, 2, K1, key_dim, 0));
        OP(f, ATH_PROF_CONV, ath_conv_l2norm_fast(&kp, &cpart[1], &part, ATH_ACT_SILU, act, dk, L2NORM_EPS, &kn2,
                                                  f->pool, f->a));
        st += ath_tensor_nbytes(&part);
        ATH_CHECK(wrap(&part, act, st, 2, K1, value_dim, 0));
        OP(f, ATH_PROF_CONV, ath_conv_fast(&vp, &cpart[2], &part, ATH_ACT_SILU, &v2, f->pool));
    }
    ATH_CHECK(tmp(f, &g, ATH_DTYPE_F32, 2, T, nv, 0));
    ATH_CHECK(tmp(f, &beta, act, 2, T, nv, 0));
    OP(f, ATH_PROF_RECURRENCE, ath_gdn_gates_fast(&a, &b, &L->a_log->t, &L->dt_bias->t, &g, &beta, f->pool));
    ATH_CHECK(wrap(&rec, ATH_DTYPE_F32, f->s->buf[L->recurrent], 3, nv, dk, dv));
    ATH_CHECK(tmp(f, &o, act, 3, T, nv, dv));
    ath_tensor rsteps, *rs = NULL;
    if (f->steps && f->steps[L->recurrent] && T > 1) {
        ATH_CHECK(ath_tensor_init(&rsteps, ATH_DTYPE_F32, 4, (int64_t[]){T - 1, nv, dk, dv}, f->steps[L->recurrent],
                                  ATH_TIER_RAM));
        rs = &rsteps;
    }
    OP(f, ATH_PROF_RECURRENCE,
       ath_gdn_steps_fast(&qn, &kn, &v, &g, &beta, (float)(1.0 / sqrt((double)dk)), &rec, &o, rs, f->pool));
    ath_tensor o_rows, z_rows, on, on_flat;
    ATH_CHECK(view(&o, &o_rows, 2, T * nv, dv, 0));
    ATH_CHECK(view(&z, &z_rows, 2, T * nv, dv, 0));
    ATH_CHECK(tmp(f, &on, act, 2, T * nv, dv, 0));
    OP(f, ATH_PROF_NORM, ath_rmsnorm_gated_act_fast(&o_rows, &z_rows, &L->norm->t, ATH_ACT_SIGMOID, f->eps, &on, f->pool));
    ATH_CHECK(view(&on, &on_flat, 2, T, value_dim, 0));
    return mm(f, &on_flat, L->out_proj, out);
}

/* ---- attention, dense, and the indexer's state ------------------------------------- */

/* The indexer's keys of this call's tokens into the state, then the
 * compressed key of every group they complete: k_layernorm(mean of its keys
 * in fp32, rounded) with RoPE at the group's first position. */
static ath_status indexer_state(fwd *f, const ath_qwen4_layer *L, const ath_tensor *xn, ath_tensor *qk)
{
    const ath_qwen4_config *c = f->c;
    const int64_t T = f->T, P = f->P, D = c->ix_dim, R = c->ix_ratio;
    const int64_t width = (int64_t)(c->ix_heads + c->ix_kv_heads) * D;
    ath_tensor keys, newk;
    ATH_CHECK(tmp(f, qk, f->act, 2, T, width, 0));
    ATH_CHECK(mm(f, xn, L->ix_qk, qk));
    ATH_CHECK(wrap(&keys, f->act, f->s->buf[L->ix_keys], 2, f->s->capacity, D, 0));
    ATH_CHECK(ath_tensor_slice(&keys, 0, P, T, &newk));
    copy_cols(qk, (int64_t)c->ix_heads * D, &newk);
    const int64_t g0 = P / R, g1 = (P + T) / R;   /* groups completed now: [g0, g1) */
    if (g1 <= g0)
        return ATH_OK;
    const int64_t n = g1 - g0;
    ath_tensor mean, normed, normed3, rot3, pos, comp, dst;
    ATH_CHECK(tmp(f, &mean, f->act, 2, n, D, 0));
    for (int64_t g = 0; g < n; g++)
        for (int64_t i = 0; i < D; i++) {
            float s = 0.0f;
            for (int64_t r = 0; r < R; r++)
                s += ath_load_f32(keys.data, f->act, ((g0 + g) * R + r) * D + i);
            ath_store_f32(mean.data, f->act, g * D + i, s / (float)R);
        }
    ATH_CHECK(tmp(f, &normed, f->act, 2, n, D, 0));
    OP(f, ATH_PROF_NORM, ath_rmsnorm_fast(&mean, &L->ix_k_norm->t, 1.0f, f->eps, &normed, f->pool));
    ATH_CHECK(tmp(f, &pos, ATH_DTYPE_I32, 1, n, 0, 0));
    for (int64_t g = 0; g < n; g++)   /* the position of the group's first token */
        ((int32_t *)pos.data)[g] = (int32_t)((g0 + g) * R + f->rope_off);
    ATH_CHECK(view(&normed, &normed3, 3, n, 1, D));
    ATH_CHECK(wrap(&comp, f->act, f->s->buf[L->ix_tail], 2, f->s->capacity / R, D, 0));
    ATH_CHECK(ath_tensor_slice(&comp, 0, g0, n, &dst));
    ATH_CHECK(view(&dst, &rot3, 3, n, 1, D));
    OP(f, ATH_PROF_ELEMENTWISE, ath_rope_fast(&normed3, &pos, c->rope_dim, (float)c->rope_theta, &rot3, f->pool));
    return ATH_OK;
}

/* The attention of the queries from row i0 on, each over the tokens the
 * indexer picks for it (contract, Sparse attention): its best ix_budget /
 * ix_ratio complete groups and its unfinished group, in order of position;
 * the gathered keys and values, then one query of attention. */
static ath_status sparse_rows(fwd *f, const ath_qwen4_layer *L, const ath_tensor *qk, const ath_tensor *qr,
                              const ath_tensor *kc, const ath_tensor *vc, int64_t i0, float scale, ath_tensor *o)
{
    const ath_qwen4_config *c = f->c;
    const int64_t T = f->T, P = f->P, D = c->ix_dim, R = c->ix_ratio, GB = c->ix_budget / R;
    const int64_t nh = c->n_heads, nkv = c->n_kv_heads, hd = c->head_dim, ixh = c->ix_heads;
    const ath_dtype act = f->act;
    /* the indexer's queries: QK-norm per head, then RoPE */
    ath_tensor qi, qi_rows, qn, qn3, qrot;
    ATH_CHECK(tmp(f, &qi, act, 2, T * ixh, D, 0));
    {
        ath_tensor src;
        ATH_CHECK(view(qk, &src, 2, T, (ixh + c->ix_kv_heads) * D, 0));
        ath_tensor dst;
        ATH_CHECK(view(&qi, &dst, 2, T, ixh * D, 0));
        copy_cols(&src, 0, &dst);
    }
    ATH_CHECK(view(&qi, &qi_rows, 2, T * ixh, D, 0));
    ATH_CHECK(tmp(f, &qn, act, 2, T * ixh, D, 0));
    OP(f, ATH_PROF_NORM, ath_rmsnorm_fast(&qi_rows, &L->ix_q_norm->t, 1.0f, f->eps, &qn, f->pool));
    ATH_CHECK(view(&qn, &qn3, 3, T, ixh, D));
    ATH_CHECK(tmp(f, &qrot, act, 3, T, ixh, D));
    OP(f, ATH_PROF_ELEMENTWISE, ath_rope_fast(&qn3, &f->pos, c->rope_dim, (float)c->rope_theta, &qrot, f->pool));
    ath_tensor comp;
    ATH_CHECK(wrap(&comp, act, f->s->buf[L->ix_tail], 2, f->s->capacity / R, D, 0));
    const int64_t max_groups = (P + T) / R;
    int32_t *groups = ath_arena_alloc(f->a, (size_t)(GB + 1) * sizeof *groups, 64);
    float *scores = ath_arena_alloc(f->a, (size_t)(2 * max_groups + 1) * sizeof *scores, 64);
    int64_t *tokens = ath_arena_alloc(f->a, (size_t)(GB * R + R) * sizeof *tokens, 64);
    if (!groups || !scores || !tokens)
        return ATH_ERR_NOMEM;
    const size_t rb = (size_t)(nkv * hd) * ath_dtype_size(act);
    for (int64_t i = i0; i < T; i++) {
        const int64_t p = P + i, cg = (p + 1) / R;
        ath_tensor q1, k1;
        ATH_CHECK(ath_tensor_slice(&qrot, 0, i, 1, &q1));
        ATH_CHECK(view(&q1, &k1, 2, ixh, D, 0));
        int64_t ng = 0;
        OP(f, ATH_PROF_ATTENTION, ath_index_topk_ref(&k1, &comp, cg, GB, groups, &ng, scores));
        int64_t n = 0;
        for (int64_t g = 0; g < ng; g++)
            for (int64_t r = 0; r < R; r++)
                tokens[n++] = (int64_t)groups[g] * R + r;
        for (int64_t t = cg * R; t <= p; t++)   /* the unfinished group up to the query */
            tokens[n++] = t;
        const ath_arena_pos mark = ath_arena_mark(f->a);
        ath_tensor kg, vg, qrow, orow;
        ATH_CHECK(tmp(f, &kg, act, 3, n, nkv, hd));
        ATH_CHECK(tmp(f, &vg, act, 3, n, nkv, hd));
        for (int64_t j = 0; j < n; j++) {
            memcpy((char *)kg.data + (size_t)j * rb, (const char *)kc->data + (size_t)tokens[j] * rb, rb);
            memcpy((char *)vg.data + (size_t)j * rb, (const char *)vc->data + (size_t)tokens[j] * rb, rb);
        }
        ATH_CHECK(ath_tensor_slice(qr, 0, i, 1, &qrow));
        ATH_CHECK(ath_tensor_slice(o, 0, i, 1, &orow));
        OP(f, ATH_PROF_ATTENTION, ath_attn_fast(&qrow, &kg, &vg, scale, &orow, f->pool, f->a));
        ath_arena_reset(f->a, mark);
        (void)nh;
    }
    return ATH_OK;
}

/* Full attention (as Qwen3.5: query and output gate interleaved per head,
 * QK-norm, RoPE, the KV cache, the output gated by sigmoid(gate), o_proj),
 * sparse: the queries whose complete groups fit the indexer's budget attend
 * to every key up to themselves (they are the first of the call), the
 * others to the keys the indexer picks. */
static ath_status attention(fwd *f, const ath_qwen4_layer *L, const ath_tensor *xn, ath_tensor *out)
{
    const ath_qwen4_config *c = f->c;
    const int64_t T = f->T, P = f->P, S = P + T, cap = f->s->capacity;
    const int64_t nh = c->n_heads, nkv = c->n_kv_heads, hd = c->head_dim;
    const ath_dtype act = f->act;
    ath_tensor qk;
    ATH_CHECK(indexer_state(f, L, xn, &qk));
    int64_t Td = 0;   /* the dense queries: at most ix_budget / ix_ratio complete groups up to them */
    while (Td < T && (P + Td + 1) / c->ix_ratio <= c->ix_budget / c->ix_ratio)
        Td++;

    char *kv = f->s->buf[L->kv];
    ath_tensor kc, vc, k_new, v_new, k_all, v_all;
    ATH_CHECK(wrap(&kc, act, kv, 3, cap, nkv, hd));
    ATH_CHECK(wrap(&vc, act, kv + ath_tensor_nbytes(&kc), 3, cap, nkv, hd));
    ATH_CHECK(ath_tensor_slice(&kc, 0, P, T, &k_new));
    ATH_CHECK(ath_tensor_slice(&vc, 0, P, T, &v_new));
    ATH_CHECK(ath_tensor_slice(&kc, 0, 0, S, &k_all));
    ATH_CHECK(ath_tensor_slice(&vc, 0, 0, S, &v_all));

    ath_tensor qg, qg_rows, q, q_rows, gate, gate_rows, k, k_rows, v_flat;
    ATH_CHECK(tmp(f, &qg, act, 2, T, nh * 2 * hd, 0));
    ATH_CHECK(tmp(f, &k, act, 2, T, nkv * hd, 0));
    ATH_CHECK(view(&v_new, &v_flat, 2, T, nkv * hd, 0));
    {
        const ath_mm_weight w[3] = {mmw(f, L->q_proj), mmw(f, L->k_proj), mmw(f, L->v_proj)};
        ath_tensor *o[3] = {&qg, &k, &v_flat};
        OP(f, ATH_PROF_MATMUL, ath_matmul_fast_n(xn, w, o, 3, f->pool, f->a));
    }
    ATH_CHECK(tmp(f, &q, act, 3, T, nh, hd));
    ATH_CHECK(tmp(f, &gate, act, 3, T, nh, hd));
    ATH_CHECK(view(&qg, &qg_rows, 2, T * nh, 2 * hd, 0));
    ATH_CHECK(view(&q, &q_rows, 2, T * nh, hd, 0));
    ATH_CHECK(view(&gate, &gate_rows, 2, T * nh, hd, 0));
    copy_cols(&qg_rows, 0, &q_rows);
    copy_cols(&qg_rows, hd, &gate_rows);

    ath_tensor qn, kn, qn3, kn3, qr;
    ATH_CHECK(view(&k, &k_rows, 2, T * nkv, hd, 0));
    ATH_CHECK(tmp(f, &qn, act, 2, T * nh, hd, 0));
    ATH_CHECK(tmp(f, &kn, act, 2, T * nkv, hd, 0));
    OP(f, ATH_PROF_NORM, ath_rmsnorm_fast(&q_rows, &L->q_norm->t, 1.0f, f->eps, &qn, f->pool));
    OP(f, ATH_PROF_NORM, ath_rmsnorm_fast(&k_rows, &L->k_norm->t, 1.0f, f->eps, &kn, f->pool));
    ATH_CHECK(view(&qn, &qn3, 3, T, nh, hd));
    ATH_CHECK(view(&kn, &kn3, 3, T, nkv, hd));
    ATH_CHECK(tmp(f, &qr, act, 3, T, nh, hd));
    OP(f, ATH_PROF_ELEMENTWISE, ath_rope_fast(&qn3, &f->pos, c->rope_dim, (float)c->rope_theta, &qr, f->pool));
    OP(f, ATH_PROF_ELEMENTWISE, ath_rope_fast(&kn3, &f->pos, c->rope_dim, (float)c->rope_theta, &k_new, f->pool));

    ath_tensor o, o_flat, gate_flat, og;
    const float scale = (float)(1.0 / sqrt((double)hd));
    ATH_CHECK(tmp(f, &o, act, 3, T, nh, hd));
    if (Td == T) {
        OP(f, ATH_PROF_ATTENTION, ath_attn_fast(&qr, &k_all, &v_all, scale, &o, f->pool, f->a));
    } else {
        if (Td > 0) {
            ath_tensor qd, od, kd, vd;
            ATH_CHECK(ath_tensor_slice(&qr, 0, 0, Td, &qd));
            ATH_CHECK(ath_tensor_slice(&o, 0, 0, Td, &od));
            ATH_CHECK(ath_tensor_slice(&kc, 0, 0, P + Td, &kd));
            ATH_CHECK(ath_tensor_slice(&vc, 0, 0, P + Td, &vd));
            OP(f, ATH_PROF_ATTENTION, ath_attn_fast(&qd, &kd, &vd, scale, &od, f->pool, f->a));
        }
        ATH_CHECK(sparse_rows(f, L, &qk, &qr, &kc, &vc, Td, scale, &o));
    }
    (void)S;
    ATH_CHECK(view(&o, &o_flat, 2, T, nh * hd, 0));
    ATH_CHECK(view(&gate, &gate_flat, 2, T, nh * hd, 0));
    ATH_CHECK(tmp(f, &og, act, 2, T, nh * hd, 0));
    OP(f, ATH_PROF_ELEMENTWISE, ath_sigmoid_mul_fast(&o_flat, &gate_flat, &og, f->pool));
    return mm(f, &og, L->o_proj, out);
}

/* ---- the MoE (contract, Mixers and the MoE) ----------------------------------------- */

static ath_status moe(fwd *f, const ath_qwen4_layer *L, const ath_tensor *h, ath_tensor *out)
{
    const ath_qwen4_config *c = f->c;
    const int64_t T = f->T, H = c->hidden, E = c->n_experts, k = c->n_active, ie = c->expert_inter;
    const ath_dtype act = f->act;
    ath_tensor logits, idx, wts;
    ATH_CHECK(tmp(f, &logits, act, 2, T, E, 0));
    ATH_CHECK(mm(f, h, L->router, &logits));
    ATH_CHECK(tmp(f, &idx, ATH_DTYPE_I32, 2, T, k, 0));
    ATH_CHECK(tmp(f, &wts, act, 2, T, k, 0));
    OP(f, ATH_PROF_ELEMENTWISE, ath_moe_route_fast(&logits, (int32_t)k, c->norm_topk, &idx, &wts, f->pool));

    /* the routed experts: the rows each one gets, their gate and up in one
     * call, SwiGLU, their down in one call, then added into out in
     * increasing expert id as index_add_ adds them */
    memset(out->data, 0, ath_tensor_nbytes(out));
    const int32_t *ix = idx.data;
    int64_t *count = ath_arena_zalloc(f->a, (size_t)E * sizeof *count, 64);
    int32_t *rows = ath_arena_alloc(f->a, (size_t)(T * k) * sizeof *rows, 64);
    int64_t *slot = ath_arena_alloc(f->a, (size_t)(T * k) * sizeof *slot, 64);
    int32_t *used = ath_arena_alloc(f->a, (size_t)(T * k) * sizeof *used, 64);
    if (!count || !rows || !slot || !used)
        return ATH_ERR_NOMEM;
    for (int64_t i = 0; i < T * k; i++)
        count[ix[i]]++;
    int32_t ne = 0;
    for (int64_t e = 0; e < E; e++)
        if (count[e])
            used[ne++] = (int32_t)e;
    /* rows grouped by expert, in increasing expert id, tokens in order */
    int64_t *first = ath_arena_alloc(f->a, (size_t)(ne + 1) * sizeof *first, 64);
    if (!first)
        return ATH_ERR_NOMEM;
    first[0] = 0;
    for (int32_t u = 0; u < ne; u++) {
        int64_t n = first[u];
        for (int64_t t = 0; t < T; t++)
            for (int64_t j = 0; j < k; j++)
                if (ix[t * k + j] == used[u]) {
                    rows[n] = (int32_t)t;
                    slot[n++] = t * k + j;
                }
        first[u + 1] = n;
    }
    const size_t rb = (size_t)H * ath_dtype_size(act);
    const int64_t nr = first[ne];
    ath_tensor xs_all, g_all, u_all, h_all, d_all;
    ATH_CHECK(tmp(f, &xs_all, act, 2, nr, H, 0));
    ATH_CHECK(tmp(f, &g_all, act, 2, nr, ie, 0));
    ATH_CHECK(tmp(f, &u_all, act, 2, nr, ie, 0));
    ATH_CHECK(tmp(f, &h_all, act, 2, nr, ie, 0));
    ATH_CHECK(tmp(f, &d_all, act, 2, nr, H, 0));
    for (int64_t i = 0; i < nr; i++)
        memcpy((char *)xs_all.data + (size_t)i * rb, (const char *)h->data + (size_t)rows[i] * rb, rb);
    /* gate and up: the FP8 experts with at most 8 rows (decode, a speculative
     * pass, most of a short prompt's) in one run of the pool, the others one
     * by one; SwiGLU over all the rows; down the same way */
    const size_t ne1 = (size_t)(ne ? ne : 1);
    ath_tensor *xs = ath_arena_alloc(f->a, 5 * ne1 * sizeof *xs, _Alignof(ath_tensor));
    const ath_tensor **xp = ath_arena_alloc(f->a, 6 * ne1 * sizeof *xp, _Alignof(void *));
    const ath_tensor **wp = ath_arena_alloc(f->a, 2 * ne1 * sizeof *wp, _Alignof(void *));
    const void **pp = ath_arena_alloc(f->a, 2 * ne1 * sizeof *pp, _Alignof(void *));
    ath_tensor **op = ath_arena_alloc(f->a, 2 * ne1 * sizeof *op, _Alignof(void *));
    bool *batch = ath_arena_alloc(f->a, ne1 * sizeof *batch, _Alignof(bool));
    if (!xs || !xp || !wp || !pp || !op || !batch)
        return ATH_ERR_NOMEM;
    ath_tensor *gs = xs + ne1, *us = gs + ne1, *hs = us + ne1, *ds = hs + ne1;
    const ath_tensor **sp = xp + 2 * ne1;
    int32_t nb = 0;
    for (int32_t u = 0; u < ne; u++) {
        const int64_t r0 = first[u], n = first[u + 1] - first[u];
        ATH_CHECK(ath_tensor_slice(&xs_all, 0, r0, n, &xs[u]));
        ATH_CHECK(ath_tensor_slice(&g_all, 0, r0, n, &gs[u]));
        ATH_CHECK(ath_tensor_slice(&u_all, 0, r0, n, &us[u]));
        ATH_CHECK(ath_tensor_slice(&h_all, 0, r0, n, &hs[u]));
        ATH_CHECK(ath_tensor_slice(&d_all, 0, r0, n, &ds[u]));
        const ath_qwen4_w *g = &L->gate_proj[used[u]], *up = &L->up_proj[used[u]];
        /* the experts with at most 8 rows in one run; the others alone, on
         * every thread (in panels too, step C11: in the run one expert of
         * hundreds of rows held its threads while the others waited; a
         * 4096-token prompt 238 -> 224 tokens/s) */
        batch[u] = g->scale && up->scale && L->down_proj[used[u]].scale && n <= 8;
        if (!batch[u]) {
            ATH_CHECK(mm_w(f, &xs[u], g, &gs[u]));
            ATH_CHECK(mm_w(f, &xs[u], up, &us[u]));
            continue;
        }
        xp[2 * nb] = xp[2 * nb + 1] = &xs[u];
        wp[2 * nb] = &g->w->t, sp[2 * nb] = &g->scale->t, op[2 * nb] = &gs[u], pp[2 * nb] = fp8_packed(f, g->w);
        wp[2 * nb + 1] = &up->w->t, sp[2 * nb + 1] = &up->scale->t, op[2 * nb + 1] = &us[u];
        pp[2 * nb + 1] = fp8_packed(f, up->w);
        nb++;
    }
    if (nb)
        OP(f, ATH_PROF_MATMUL, ath_matmul_fp8_many(2 * nb, xp, wp, pp, sp, c->fp8_block, op, f->pool, f->a));
    if (nr)
        OP(f, ATH_PROF_ELEMENTWISE, ath_swiglu_fast(&g_all, &u_all, &h_all, f->pool));
    nb = 0;
    for (int32_t u = 0; u < ne; u++) {
        const ath_qwen4_w *d = &L->down_proj[used[u]];
        if (!batch[u]) {
            ATH_CHECK(mm_w(f, &hs[u], d, &ds[u]));
            continue;
        }
        xp[nb] = &hs[u], wp[nb] = &d->w->t, sp[nb] = &d->scale->t, op[nb] = &ds[u], pp[nb] = fp8_packed(f, d->w);
        nb++;
    }
    if (nb)
        OP(f, ATH_PROF_MATMUL, ath_matmul_fp8_many(nb, xp, wp, pp, sp, c->fp8_block, op, f->pool, f->a));
    /* each expert's rows times their weights into out, in increasing expert id */
    ath_tensor acc, w;
    ATH_CHECK(tmp(f, &acc, act, 2, nr > 0 ? nr : 1, H, 0));
    ATH_CHECK(tmp(f, &w, act, 2, nr > 0 ? nr : 1, 1, 0));
    for (int64_t i = 0; i < nr; i++)
        ath_store_f32(w.data, act, i, ath_load_f32(wts.data, act, slot[i]));
    for (int32_t u = 0; u < ne; u++) {
        const int64_t r0 = first[u], n = first[u + 1] - first[u];
        ath_tensor au, wu, du;
        ATH_CHECK(ath_tensor_slice(&acc, 0, r0, n, &au));
        ATH_CHECK(ath_tensor_slice(&w, 0, r0, n, &wu));
        ATH_CHECK(ath_tensor_slice(&d_all, 0, r0, n, &du));
        for (int64_t i = 0; i < n; i++)
            memcpy((char *)au.data + (size_t)i * rb, (const char *)out->data + (size_t)rows[r0 + i] * rb, rb);
        OP(f, ATH_PROF_ELEMENTWISE, ath_hc_inject_fast(&au, &du, &wu, 1, &au, f->pool));
        for (int64_t i = 0; i < n; i++)
            memcpy((char *)out->data + (size_t)rows[r0 + i] * rb, (const char *)au.data + (size_t)i * rb, rb);
    }

    /* the shared expert, times sigmoid(its gate), added last */
    ath_tensor sh, sd, sg;
    ATH_CHECK(tmp(f, &sh, act, 2, T, c->shared_inter, 0));
    {
        const ath_mm_weight gw = mmw(f, L->shared_gate_proj), uw = mmw(f, L->shared_up_proj);
        OP(f, ATH_PROF_MATMUL, ath_matmul_swiglu_fast(h, &gw, &uw, &sh, f->pool, f->a));
    }
    ATH_CHECK(tmp(f, &sd, act, 2, T, H, 0));
    ATH_CHECK(mm(f, &sh, L->shared_down_proj, &sd));
    ATH_CHECK(tmp(f, &sg, act, 2, T, 1, 0));
    ATH_CHECK(mm(f, h, L->shared_gate, &sg));
    OP(f, ATH_PROF_ELEMENTWISE, ath_act_fast(&sg, ATH_ACT_SIGMOID, 1.0f, 1.0f, &sg, f->pool));
    OP(f, ATH_PROF_ELEMENTWISE, ath_hc_inject_fast(out, &sd, &sg, 1, out, f->pool));
    return ATH_OK;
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

static ath_status ple(fwd *f, const ath_qwen4_ple *p, ath_tensor *X)
{
    const ath_qwen4_config *c = f->c;
    const int64_t T = f->T, G = c->hc, H = c->hidden, HC = G * H, D = c->ple_dim;
    const int32_t N = c->ngram, heads = (N - 1) * c->heads_per_ngram;
    const int64_t dh = D / heads;
    const ath_dtype act = f->act;

    /* the ids: the state's last N − 1 (eos at the start of a sequence), then the call's */
    int32_t *hist = ath_arena_alloc(f->a, (size_t)(T + N) * sizeof *hist, 64);
    if (!hist)
        return ATH_ERR_NOMEM;
    int32_t *state = f->s->buf[p->ids_state];
    for (int32_t i = 0; i < N - 1; i++)
        hist[i] = f->P > 0 ? state[i] : c->eos;
    memcpy(hist + N - 1, f->ids, (size_t)T * sizeof *hist);
    for (int32_t i = 0; i < N - 1; i++)
        state[i] = hist[T + i];
    /* the ids after each token but the last (ath_batch.steps): the N − 1 up to it */
    if (f->steps && f->steps[p->ids_state] && T > 1)
        for (int64_t t = 0; t + 1 < T; t++)
            memcpy((int32_t *)f->steps[p->ids_state] + t * (N - 1), hist + t + 1, (size_t)(N - 1) * sizeof *hist);

    /* the rows of the 16 heads, each dh values of its table */
    ath_tensor e;
    ATH_CHECK(tmp(f, &e, act, 2, T, D, 0));
    /* FP8Embedding: row → the scale's dtype, times the scale; in a bf16 model
     * the scale is a bf16 parameter (contract, Tensors) */
    const float scale = p->table_scale
                            ? ath_round_to(act, ath_load_f32(p->table_scale->t.data, p->table_scale->t.dtype, 0))
                            : 1.0f;
    /* each row of the tables first, and its pages asked for (step C11): the
     * tables (20 GB for Qwen4-35B-A3B) stay on the disk, read where they lie,
     * and the reads of a token's 16 rows that are not cached run together
     * instead of one page fault after another */
    int64_t *rows = ath_arena_alloc(f->a, (size_t)(T * heads) * sizeof *rows, 64);
    if (!rows)
        return ATH_ERR_NOMEM;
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
                ath_safetensors_prefetch(&f->m->ckpt, (const uint8_t *)sh->data + (size_t)(r % p->shard_rows * dh) * es,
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
                ath_store_f32(e.data, act, t * D + hd * dh + j, v);
            }
        }

    ath_tensor key, keyn, value, query, gv, gvn, cv, conv_state;
    ATH_CHECK(tmp(f, &key, act, 2, T, HC, 0));
    ATH_CHECK(mm(f, &e, p->key_proj, &key));
    ATH_CHECK(tmp(f, &keyn, act, 2, T, HC, 0));
    OP(f, ATH_PROF_NORM, ath_rmsnorm_groups_fast(&key, &p->norm_key->t, G, 1.0f, f->eps, &keyn, f->pool));
    ATH_CHECK(tmp(f, &value, act, 2, T, H, 0));
    ATH_CHECK(mm(f, &e, p->value_proj, &value));
    ATH_CHECK(tmp(f, &query, act, 2, T, HC, 0));
    OP(f, ATH_PROF_NORM, ath_rmsnorm_groups_fast(X, &p->norm_query->t, G, 1.0f, f->eps, &query, f->pool));
    ATH_CHECK(tmp(f, &gv, act, 2, T, HC, 0));
    OP(f, ATH_PROF_ELEMENTWISE, ath_ple_gate_fast(&keyn, &query, &value, G, &gv, f->pool));
    ATH_CHECK(tmp(f, &gvn, act, 2, T, HC, 0));
    OP(f, ATH_PROF_NORM, ath_rmsnorm_groups_fast(&gv, &p->norm_conv->t, G, 1.0f, f->eps, &gvn, f->pool));
    ATH_CHECK(tmp(f, &cv, act, 2, T, HC, 0));
    const int64_t S = (int64_t)(c->ple_conv - 1) * N;   /* the convolution's last inputs */
    /* the conv state after each token but the last: [state; gvn] rows t + 1 … t + S */
    if (f->steps && f->steps[p->conv_state] && T > 1) {
        const size_t rb = (size_t)HC * ath_dtype_size(act), sb = (size_t)S * rb;
        const char *pre = f->s->buf[p->conv_state];
        char *dst = f->steps[p->conv_state];
        for (int64_t t = 0; t + 1 < T; t++)
            for (int64_t r = 0; r < S; r++) {
                const int64_t src = t + 1 + r;
                memcpy(dst + (size_t)t * sb + (size_t)r * rb,
                       src < S ? pre + (size_t)src * rb : (const char *)gvn.data + (size_t)(src - S) * rb, rb);
            }
    }
    ATH_CHECK(wrap(&conv_state, act, f->s->buf[p->conv_state], 2, S, HC, 0));
    OP(f, ATH_PROF_CONV, ath_conv_dilated_fast(&gvn, &p->conv->t, &conv_state, N, ATH_ACT_SILU, &cv, f->pool));
    OP(f, ATH_PROF_ELEMENTWISE, ath_add_fast(&gv, &cv, &gv, f->pool));
    OP(f, ATH_PROF_ELEMENTWISE, ath_add_fast(X, &gv, X, f->pool));
    return ATH_OK;
}

/* ---- a layer and the whole pass ----------------------------------------------------- */

static ath_status layer_with(fwd *f, const ath_qwen4_layer *L, bool attn, ath_tensor *X)
{
    const int64_t G = f->c->hc;
    if (L->ple >= 0)
        ATH_CHECK(ple(f, &f->q->ple[L->ple], X));
    ath_tensor h, w, y;
    ATH_CHECK(hc_pre(f, &L->hc_attn, X, &h, &w));
    ATH_CHECK(tmp(f, &y, f->act, 2, f->T, f->c->hidden, 0));
    ATH_CHECK(attn ? attention(f, L, &h, &y) : gated_deltanet(f, L, &h, &y));
    OP(f, ATH_PROF_ELEMENTWISE, ath_hc_inject_fast(X, &y, &w, G, X, f->pool));
    ATH_CHECK(hc_pre(f, &L->hc_mlp, X, &h, &w));
    ATH_CHECK(moe(f, L, &h, &y));
    OP(f, ATH_PROF_ELEMENTWISE, ath_hc_inject_fast(X, &y, &w, G, X, f->pool));
    return ATH_OK;
}

ath_status ath_qwen4_forward(const ath_model *m, const ath_batch *b, ath_state *s, const ath_hooks *h,
                             ath_arena *scratch, ath_pool *pool)
{
    const ath_qwen4_model *q = m->family_data;
    const ath_qwen4_config *c = &q->c;
    fwd f = {
        .m = m, .q = q, .c = c, .s = s, .a = scratch, .pool = pool, .act = s->act, .T = b->n_tokens,
        .P = s->n_past, .eps = (float)c->rms_eps, .ids = b->tokens, .prof = h ? h->profile : NULL, .steps = b->steps,
    };
    const int64_t T = f.T, H = c->hidden, G = c->hc;
    ath_tensor ids, e, X;
    ATH_CHECK(wrap(&ids, ATH_DTYPE_I32, (void *)b->tokens, 1, T, 0, 0));
    ATH_CHECK(tmp(&f, &f.pos, ATH_DTYPE_I32, 1, T, 0, 0));
    for (int64_t i = 0; i < T; i++)
        ((int32_t *)f.pos.data)[i] = (int32_t)(f.P + i);
    ATH_CHECK(tmp(&f, &e, f.act, 2, T, H, 0));
    ATH_CHECK(ath_embed_ref(&q->embed->t, &ids, &e));
    ATH_CHECK(tmp(&f, &X, f.act, 2, T, G * H, 0));
    const size_t rb = (size_t)H * ath_dtype_size(f.act);
    for (int64_t t = 0; t < T; t++)
        for (int64_t g = 0; g < G; g++)
            memcpy((char *)X.data + (size_t)(t * G + g) * rb, (const char *)e.data + (size_t)t * rb, rb);

    for (int32_t l = 0; l < c->n_layers; l++) {
        if (h && h->on_residual)
            h->on_residual(h->u, l, &X);
        const ath_arena_pos mark = ath_arena_mark(scratch);
        const ath_status st = layer_with(&f, &q->layer[l], c->mixer[l] == ATH_QWEN4_ATTENTION, &X);
        ath_arena_reset(scratch, mark);
        ATH_CHECK(st);
    }
    if (h && h->on_residual)
        h->on_residual(h->u, c->n_layers, &X);

    /* the draft head reads the branches before the final mix (step C10) */
    if (b->hidden)
        memcpy(b->hidden->data, X.data, ath_tensor_nbytes(&X));
    if (!b->logits)
        return ATH_OK;
    /* the final mix gives the output head's input (it replaces the final norm) */
    ath_tensor out;
    ATH_CHECK(hc_pre(&f, &q->mixer, &X, &out, NULL));
    ath_tensor rows = out;
    if (b->logits->shape[0] == 1)
        ATH_CHECK(ath_tensor_slice(&out, 0, T - 1, 1, &rows));
    const ath_mm_weight hw = mmw(&f, q->head);
    OP(&f, ATH_PROF_HEAD, ath_matmul_fast_w(&rows, &hw, b->logits, f.pool, f.a));
    return ATH_OK;
}

/* ---- the draft head (multi-token prediction, step C10) ---------------------------- */

/* As the reference's MtpLayerHC: e = fc_embedding(norm(embedding of the
 * token after each row)); each branch b of the row's hidden (the main
 * model's branches before its final mix) becomes fc_hidden(norm_b(hidden_b))
 * + e; the head's layers; its final mix; the output head. The rows' RoPE
 * positions are one past theirs (rope_off), as the reference's. */
ath_status ath_qwen4_draft(const ath_model *m, const ath_draft *d, ath_state *s, ath_arena *scratch, ath_pool *pool)
{
    const ath_qwen4_model *q = m->family_data;
    const ath_qwen4_config *c = &q->c;
    if (!q->n_draft)
        return ATH_ERR_UNSUPPORTED;
    fwd f = {
        .m = m, .q = q, .c = c, .s = s, .a = scratch, .pool = pool, .act = s->act, .T = d->n_tokens,
        .P = d->pos0, .eps = (float)c->rms_eps, .ids = d->tokens, .rope_off = 1,
    };
    const int64_t T = f.T, H = c->hidden, G = c->hc, HC = G * H;
    ath_tensor ids, e, en, ep, hn, hn_rows, hp, X, X_rows, ep_rep;
    ATH_CHECK(wrap(&ids, ATH_DTYPE_I32, (void *)d->tokens, 1, T, 0, 0));
    ATH_CHECK(tmp(&f, &f.pos, ATH_DTYPE_I32, 1, T, 0, 0));
    for (int64_t i = 0; i < T; i++)
        ((int32_t *)f.pos.data)[i] = (int32_t)(f.P + i + f.rope_off);

    /* the token's embedding, normalized, projected */
    ATH_CHECK(tmp(&f, &e, f.act, 2, T, H, 0));
    ATH_CHECK(ath_embed_ref(&q->embed->t, &ids, &e));
    ATH_CHECK(tmp(&f, &en, f.act, 2, T, H, 0));
    OP(&f, ATH_PROF_NORM, ath_rmsnorm_fast(&e, &q->d_enorm->t, 1.0f, f.eps, &en, f.pool));
    ATH_CHECK(tmp(&f, &ep, f.act, 2, T, H, 0));
    ATH_CHECK(mm(&f, &en, q->d_fc_e, &ep));
    /* each branch of the hidden row, normalized, projected, plus e */
    ATH_CHECK(tmp(&f, &hn, f.act, 2, T, HC, 0));
    OP(&f, ATH_PROF_NORM, ath_rmsnorm_groups_fast(d->hidden, &q->d_hnorm->t, G, 1.0f, f.eps, &hn, f.pool));
    ATH_CHECK(view(&hn, &hn_rows, 2, T * G, H, 0));
    ATH_CHECK(tmp(&f, &hp, f.act, 2, T * G, H, 0));
    ATH_CHECK(mm(&f, &hn_rows, q->d_fc_h, &hp));
    ATH_CHECK(tmp(&f, &ep_rep, f.act, 2, T * G, H, 0));
    const size_t rb = (size_t)H * ath_dtype_size(f.act);
    for (int64_t t = 0; t < T; t++)
        for (int64_t g = 0; g < G; g++)
            memcpy((char *)ep_rep.data + (size_t)(t * G + g) * rb, (const char *)ep.data + (size_t)t * rb, rb);
    ATH_CHECK(tmp(&f, &X, f.act, 2, T, HC, 0));
    ATH_CHECK(view(&X, &X_rows, 2, T * G, H, 0));
    OP(&f, ATH_PROF_ELEMENTWISE, ath_add_fast(&hp, &ep_rep, &X_rows, f.pool));

    for (int32_t i = 0; i < q->n_draft; i++) {
        const ath_arena_pos mark = ath_arena_mark(scratch);
        const ath_status st = layer_with(&f, &q->draft[i], true, &X);
        ath_arena_reset(scratch, mark);
        ATH_CHECK(st);
    }
    if (!d->logits && !d->hidden_out)
        return ATH_OK;
    /* the last row: its branches feed a guess one token further (step C7) */
    ath_tensor last, xn;
    ATH_CHECK(ath_tensor_slice(&X, 0, T - 1, 1, &last));
    if (d->hidden_out)
        memcpy(d->hidden_out->data, last.data, ath_tensor_nbytes(&last));
    if (!d->logits)
        return ATH_OK;
    f.T = 1;
    ATH_CHECK(hc_pre(&f, &q->d_mixer, &last, &xn, NULL));
    if (!d->head_rows) {
        const ath_mm_weight hw = mmw(&f, q->head);
        return ath_matmul_fast_w(&xn, &hw, d->logits, f.pool, f.a);
    }
    /* part of the vocabulary (step C6.5): the head's first head_rows rows
     * (its first panels when packed), then one dot product per extra id */
    ath_tensor wpart, lpart;
    ATH_CHECK(ath_tensor_slice(&q->head->t, 0, 0, d->head_rows, &wpart));
    ATH_CHECK(wrap(&lpart, ATH_DTYPE_F32, d->logits->data, 2, 1, d->head_rows, 0));
    const ath_mm_weight part = mmw_rows(&f, q->head, 0, &wpart);
    ATH_CHECK(ath_matmul_fast_w(&xn, &part, &lpart, f.pool, f.a));
    return ath_matmul_rows_fast(&xn, &q->head->t, d->extra, d->n_extra, (float *)d->logits->data + d->head_rows,
                                f.pool);
}
