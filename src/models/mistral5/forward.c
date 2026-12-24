/* forward.c: the forward pass of Mistral 5 (step 19), on the CPU or on a
 * GPU, from the ops of src/ops/ (docs/contract/mistral5-nano.md, Op
 * contract), every op through ath_<op>(dev, ...).
 *
 * The residual X is [T, 3 hidden]: three streams, each starting as the
 * token's embedding. A block reads a mix of them, runs its mixer (Gated
 * DeltaProduct or sparse attention) and writes the output into each; then
 * the same around its FFN, if it has one. A MoE's router and routed experts
 * read the streams before the mixer's write, its shared expert after it.
 *
 * MXFP8. The products with a qscale_weight are ath_matmul on bf16 weights
 * whose values are on the e4m3 grid (the engine puts the device's copies
 * there, ATH_P_E4M3; the CPU pass quantizes each weight when it reads it),
 * over activations put on the grid here (ath_e4m3_quant). The cache of keys
 * and values and the indexer's keys hold such values too.
 *
 * Attention sees every token up to itself while they are at most ix_topk,
 * and past that the ix_topk positions the indexer scores best: the groups
 * of ath_index_select with one token each.
 *
 * The routed experts work on the latent vector. On a GPU they are wherever
 * the engine put them (ath_exec.experts); on the CPU they run from the
 * checkpoint's own bytes: the same bits.
 */
#include "mistral5.h"

#include <math.h>
#include <string.h>

/* The epsilon of the L2 norm of queries and keys (contract, GDP) */
#define L2NORM_EPS 1e-6f
#define KV_BLOCK 128   /* values per scale in the cache and the indexer */

typedef struct {
    const ath_model     *m;
    const ath_m5_model  *q;
    const ath_m5_config *c;
    ath_state           *s;
    ath_arena           *a;
    ath_pool            *pool;  /* CPU: threads, or NULL              */
    const ath_device    *dev;   /* NULL: the CPU                      */
    ath_dev_arena       *da;    /* GPU: working memory                */
    const ath_exec      *x;
    ath_dtype            act;
    int64_t              T, P;  /* tokens in this call, before them   */
    float                eps;
    ath_tensor           pos;   /* i32 [T], where the pass runs       */
    void *const         *snap;  /* ath_batch.snap, or NULL            */
    ath_state *const    *seqs;  /* forward_seqs (step 20): row i's state;
                                 * NULL: every row is s's             */
} fwd;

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

/* The tensor of param p where the pass reads it. */
static const ath_tensor *W(const fwd *f, const ath_param *p)
{
    return f->dev ? &f->x->weights[p - f->m->params] : &p->t;
}

static ath_status view(const ath_tensor *t, ath_tensor *out, int32_t ndim, int64_t d0, int64_t d1, int64_t d2)
{
    const int64_t shape[3] = {d0, d1, d2};
    return ath_tensor_reshape(t, ndim, shape, out);
}

/* A tensor over state memory. */
static ath_status wrap(const fwd *f, ath_tensor *t, ath_dtype dt, void *data, int32_t ndim, int64_t d0, int64_t d1,
                       int64_t d2)
{
    const int64_t shape[3] = {d0, d1, d2};
    return ath_tensor_init(t, dt, ndim, shape, data, tier(f));
}

/* ---- matmuls --------------------------------------------------------------------- */

typedef struct {
    const ath_tensor *src;
    ath_tensor       *dst;
    int64_t           block;
    ath_status        st;
} grid_job;

static void grid_task(void *ctx, int32_t k, int32_t n)
{
    grid_job *j = ctx;
    const int64_t M = j->src->shape[0], r0 = M * k / n, r1 = M * (k + 1) / n;
    ath_tensor s, d;
    if (r1 == r0)
        return;
    ath_status st = ath_tensor_slice(j->src, 0, r0, r1 - r0, &s);
    if (st == ATH_OK)
        st = ath_tensor_slice(j->dst, 0, r0, r1 - r0, &d);
    if (st == ATH_OK)
        st = ath_e4m3_quant_ref(&s, j->block, &d);
    if (st != ATH_OK)
        j->st = st;
}

/* The weight of a matmul as the pass reads it: on the CPU an MXFP8 one is
 * put on its grid here, in the arena. */
static ath_status weight(fwd *f, const ath_m5_w *w, ath_tensor *out)
{
    *out = *W(f, w->w);
    if (f->dev || !w->qs)
        return ATH_OK;
    ATH_CHECK(tmp(f, out, w->w->t.dtype, 2, w->w->t.shape[0], w->w->t.shape[1], 0));
    grid_job j = {.src = &w->w->t, .dst = out, .block = f->c->qblock, .st = ATH_OK};
    if (f->pool)
        ath_pool_run(f->pool, ath_pool_threads(f->pool), grid_task, &j);
    else
        grid_task(&j, 0, 1);
    return j.st;
}

static ath_status mm(fwd *f, const ath_tensor *x, const ath_param *w, ath_tensor *out)
{
    return ath_matmul(f->dev, f->pool, x, W(f, w), out);
}

/* A new tensor with x on the grid of MXFP8's activations. */
static ath_status grid(fwd *f, const ath_tensor *x, ath_tensor *out)
{
    ATH_CHECK(tmp(f, out, f->act, 2, x->shape[0], x->shape[1], 0));
    return ath_e4m3_quant(f->dev, x, f->c->qblock, out);
}

/* out = w · x for an MXFP8 weight, xq already on the grid. */
static ath_status mm8(fwd *f, const ath_tensor *xq, const ath_m5_w *w, ath_tensor *out)
{
    const ath_arena_pos mark = ath_arena_mark(f->a);
    ath_tensor g;
    ATH_CHECK(weight(f, w, &g));
    ATH_CHECK(ath_matmul(f->dev, f->pool, xq, &g, out));
    ath_arena_reset(f->a, mark);
    return ATH_OK;
}

/* ---- the wide residual -------------------------------------------------------------- */

/* A block's input: the streams mixed by the logits, then the RMSNorm. */
static ath_status read_norm(fwd *f, const ath_tensor *X, const ath_param *logits, const ath_param *norm, ath_tensor *h)
{
    ath_tensor r;
    ATH_CHECK(tmp(f, &r, f->act, 2, X->shape[0], f->c->hidden, 0));
    ATH_CHECK(tmp(f, h, f->act, 2, X->shape[0], f->c->hidden, 0));
    return ath_wide_read_rmsnorm(f->dev, X, W(f, logits), W(f, norm), 0.0f, f->eps, &r, h);
}

static ath_status write_out(fwd *f, const ath_m5_conn *k, const ath_tensor *u, const ath_tensor *v, ath_tensor *X)
{
    return ath_wide_write(f->dev, u, v, W(f, k->write), W(f, k->retention), (float)f->c->max_forget, X);
}

/* n bytes from src to dst, where the pass runs (after the work queued so far). */
static ath_status copy_bytes(const fwd *f, void *dst, const void *src, size_t n)
{
    if (f->dev)
        return ath_copy(f->dev, dst, src, n, ATH_STREAM_COMPUTE);
    memcpy(dst, src, n);
    return ATH_OK;
}

/* ---- Gated DeltaProduct --------------------------------------------------------------- */

static ath_status gdp(fwd *f, const ath_m5_layer *L, const ath_tensor *h, ath_tensor *y)
{
    const ath_m5_config *c = f->c;
    const int64_t T = f->T, H = c->gdp_heads, J = c->gdp_steps, dk = c->gdp_k_dim, dv = c->gdp_v_dim;
    const ath_dtype act = f->act;
    const int64_t dim[3] = {H * dk, H * J * dk, H * J * dv};

    ath_tensor p[3], z, a, b;
    for (int i = 0; i < 3; i++)
        ATH_CHECK(tmp(f, &p[i], act, 2, T, dim[i], 0));
    ATH_CHECK(tmp(f, &z, act, 2, T, H * dv, 0));
    ATH_CHECK(tmp(f, &a, act, 2, T, H, 0));
    ATH_CHECK(tmp(f, &b, act, 2, T, H * J, 0));
    const ath_tensor *pw[] = {W(f, L->gq), W(f, L->gk), W(f, L->gv), W(f, L->g_gate), W(f, L->g_decay), W(f, L->g_beta)};
    ath_tensor *po[] = {&p[0], &p[1], &p[2], &z, &a, &b};
    for (int i = 0; i < 6; i += 3)   /* at most ATH_MATMUL_N_MAX at a time */
        ATH_CHECK(ath_matmul_n(f->dev, f->pool, h, 3, pw + i, po + i));

    /* q, k and v, each through its convolution; their states one after the
     * other. With f->snap (ath_batch.snap) the two ops with a state run a
     * token at a time, and the states after the first token are copied out:
     * the same bits, as a pass of several tokens gives each the bits of a
     * pass of one. With f->seqs (step 20) they run a row at a time, each on
     * its sequence's states. */
    const bool snap = f->snap && T > 1;
    const int64_t per = snap || f->seqs ? 1 : T;   /* tokens per call of an op with a state */
    const ath_param *cw[3] = {L->q_conv, L->k_conv, L->v_conv};
    ath_tensor o3[3], cs[3];
    char *st = NULL;
    size_t conv_bytes = 0;
    for (int i = 0; i < 3; i++)
        ATH_CHECK(tmp(f, &o3[i], act, 2, T, dim[i], 0));
    for (int64_t t0 = 0; t0 < T; t0 += per) {
        st = seq(f, t0)->buf[L->conv_state];
        conv_bytes = 0;
        for (int i = 0; i < 3; i++) {
            ATH_CHECK(wrap(f, &cs[i], act, st + conv_bytes, 2, c->gdp_conv - 1, dim[i], 0));
            conv_bytes += ath_tensor_nbytes(&cs[i]);
        }
        for (int i = 0; i < 3; i++) {
            ath_tensor pi = p[i], oi = o3[i];
            if (per == 1) {
                ATH_CHECK(ath_tensor_slice(&p[i], 0, t0, 1, &pi));
                ATH_CHECK(ath_tensor_slice(&o3[i], 0, t0, 1, &oi));
            }
            ATH_CHECK(ath_conv(f->dev, &pi, W(f, cw[i]), &cs[i], ATH_ACT_SILU, &oi));
        }
        if (snap && t0 == 0)
            ATH_CHECK(copy_bytes(f, f->snap[L->conv_state], st, conv_bytes));
    }

    ath_tensor q, k, v, g, beta, rec, o, o_flat, og, on;
    ATH_CHECK(view(&o3[0], &q, 3, T, H, dk));
    ATH_CHECK(view(&o3[1], &k, 3, T, H * J, dk));
    ATH_CHECK(view(&o3[2], &v, 3, T, H * J, dv));
    ATH_CHECK(tmp(f, &g, ATH_DTYPE_F32, 2, T, H, 0));
    ATH_CHECK(tmp(f, &beta, ATH_DTYPE_F32, 2, T, H * J, 0));   /* f32: bf16 would round β near 1 to 1 */
    ATH_CHECK(ath_gdn_gates(f->dev, &a, &b, W(f, L->a_log), false, W(f, L->dt_bias), &g, &beta));
    ATH_CHECK(tmp(f, &o, act, 3, T, H, dv));
    const float scale = (float)(1.0 / sqrt((double)dk));
    for (int64_t t0 = 0; t0 < T; t0 += per) {
        ATH_CHECK(wrap(f, &rec, ATH_DTYPE_F32, seq(f, t0)->buf[L->recurrent], 3, H, dk, dv));
        ath_tensor qs = q, ks = k, vs = v, gs = g, bs = beta, os = o;
        if (per == 1) {
            ATH_CHECK(ath_tensor_slice(&q, 0, t0, 1, &qs));
            ATH_CHECK(ath_tensor_slice(&k, 0, t0, 1, &ks));
            ATH_CHECK(ath_tensor_slice(&v, 0, t0, 1, &vs));
            ATH_CHECK(ath_tensor_slice(&g, 0, t0, 1, &gs));
            ATH_CHECK(ath_tensor_slice(&beta, 0, t0, 1, &bs));
            ATH_CHECK(ath_tensor_slice(&o, 0, t0, 1, &os));
        }
        ATH_CHECK(ath_gdn(f->dev, &qs, &ks, &vs, &gs, &bs, scale, L2NORM_EPS, false, &rec, f->da, &os));
        if (snap && t0 == 0)
            ATH_CHECK(copy_bytes(f, f->snap[L->recurrent], rec.data, ath_tensor_nbytes(&rec)));
    }

    ATH_CHECK(view(&o, &o_flat, 2, T, H * dv, 0));
    ATH_CHECK(tmp(f, &og, act, 2, T, H * dv, 0));
    ATH_CHECK(ath_swiglu(f->dev, &z, &o_flat, &og));             /* silu(gate) · o */
    ATH_CHECK(tmp(f, &on, act, 2, T, H * dv, 0));
    ATH_CHECK(ath_rmsnorm_groups(f->dev, &og, W(f, L->o_norm), H, 0.0f, f->eps, &on));
    return mm(f, &on, L->g_out, y);
}

/* ---- sparse attention -------------------------------------------------------------------- */

/* Rows [i0, i0 + n) of the queries over the positions the indexer picks. */
static ath_status sparse_rows(fwd *f, const ath_tensor *qi, const ath_tensor *wi, const ath_tensor *keys,
                              const ath_tensor *q, const ath_tensor *kc, const ath_tensor *vc, int64_t i0, int64_t n,
                              float scale, ath_tensor *o)
{
    const int64_t K = f->c->ix_topk;
    ath_tensor qis, wis, ps, qs, os, idx, last;
    ATH_CHECK(ath_tensor_slice(qi, 0, i0, n, &qis));
    ATH_CHECK(ath_tensor_slice(wi, 0, i0, n, &wis));
    ATH_CHECK(ath_tensor_slice(&f->pos, 0, i0, n, &ps));
    ATH_CHECK(ath_tensor_slice(q, 0, i0, n, &qs));
    ATH_CHECK(ath_tensor_slice(o, 0, i0, n, &os));
    ATH_CHECK(tmp(f, &idx, ATH_DTYPE_I32, 2, n, K, 0));
    ATH_CHECK(tmp(f, &last, ATH_DTYPE_I32, 1, n, 0, 0));
    ATH_CHECK(ath_index_select(f->dev, &qis, &wis, keys, &ps, 1, K, f->a, f->da, &idx, &last));
    return ath_attn_idx(f->dev, &qs, kc, vc, &idx, &last, scale, f->da, &os);
}

/* Rows [r0, r0 + n) of the pass, all of state s from position P on: their
 * keys and values into its cache, their indexer keys into its rows, then
 * attention, over every position while there are at most ix_topk and over
 * the indexer's picks past that (qi and wi: the indexer's queries and
 * weights, needed only then). */
static ath_status attend(fwd *f, ath_state *s, const ath_m5_layer *L, int64_t P, int64_t r0, int64_t n,
                         const ath_tensor *k3, const ath_tensor *v3, const ath_tensor *kn, const ath_tensor *q,
                         const ath_tensor *qi, const ath_tensor *wi, float scale, ath_tensor *o)
{
    const ath_m5_config *c = f->c;
    const int64_t cap = s->capacity, hd = c->head_dim, D = c->ix_dim;
    ath_tensor kc, vc, keys, ks, vs, kns, ps;
    char *kv = s->buf[L->kv];
    ATH_CHECK(wrap(f, &kc, f->act, kv, 3, cap, 1, hd));
    ATH_CHECK(wrap(f, &vc, f->act, kv + ath_tensor_nbytes(&kc), 3, cap, 1, hd));
    ATH_CHECK(wrap(f, &keys, f->act, s->buf[L->ix_keys], 2, cap, D, 0));
    ATH_CHECK(ath_tensor_slice(k3, 0, r0, n, &ks));
    ATH_CHECK(ath_tensor_slice(v3, 0, r0, n, &vs));
    ATH_CHECK(ath_tensor_slice(kn, 0, r0, n, &kns));
    ATH_CHECK(ath_tensor_slice(&f->pos, 0, r0, n, &ps));
    ATH_CHECK(ath_scatter_rows(f->dev, &ks, &ps, &kc));
    ATH_CHECK(ath_scatter_rows(f->dev, &vs, &ps, &vc));
    /* the indexer's key of every token, kept from the first one on */
    ATH_CHECK(ath_scatter_rows(f->dev, &kns, &ps, &keys));

    /* the first Td queries see at most ix_topk tokens: all of them */
    int64_t Td = c->ix_topk - P;
    Td = Td < 0 ? 0 : Td > n ? n : Td;
    if (Td > 0) {
        ath_tensor qd, od, pd;
        ATH_CHECK(ath_tensor_slice(q, 0, r0, Td, &qd));
        ATH_CHECK(ath_tensor_slice(o, 0, r0, Td, &od));
        ATH_CHECK(ath_tensor_slice(&f->pos, 0, r0, Td, &pd));
        ATH_CHECK(ath_attn(f->dev, &qd, &kc, &vc, &pd, scale, f->da, &od));
    }
    if (Td < n)
        ATH_CHECK(sparse_rows(f, qi, wi, &keys, q, &kc, &vc, r0 + Td, n - Td, scale, o));
    return ATH_OK;
}

static ath_status attention(fwd *f, const ath_m5_layer *L, const ath_tensor *h, ath_tensor *y)
{
    const ath_m5_config *c = f->c;
    const int64_t T = f->T, nh = c->n_heads, hd = c->head_dim, ih = c->ix_heads, D = c->ix_dim;
    const ath_dtype act = f->act;
    if (f->s->kv != act) {
        ath_log(ATH_LOG_ERROR, "mistral5: the KV cache in %s: only in the activation dtype",
                ath_dtype_name(f->s->kv));
        return ATH_ERR_UNSUPPORTED;
    }
    ath_tensor hq, qf, kf, vf, q, k3, v3;
    ATH_CHECK(grid(f, h, &hq));
    ATH_CHECK(tmp(f, &qf, act, 2, T, nh * hd, 0));
    ATH_CHECK(tmp(f, &kf, act, 2, T, hd, 0));
    ATH_CHECK(tmp(f, &vf, act, 2, T, hd, 0));
    ATH_CHECK(mm8(f, &hq, &L->q, &qf));
    ATH_CHECK(mm8(f, &hq, &L->k, &kf));
    ATH_CHECK(mm8(f, &hq, &L->v, &vf));
    if (!L->kv_plain) {
        ATH_CHECK(ath_e4m3_quant(f->dev, &kf, KV_BLOCK, &kf));
        ATH_CHECK(ath_e4m3_quant(f->dev, &vf, KV_BLOCK, &vf));
    }
    ATH_CHECK(view(&kf, &k3, 3, T, 1, hd));
    ATH_CHECK(view(&vf, &v3, 3, T, 1, hd));

    /* the indexer's keys */
    ath_tensor ik, kn;
    ATH_CHECK(tmp(f, &ik, act, 2, T, D, 0));
    ATH_CHECK(tmp(f, &kn, act, 2, T, D, 0));
    ATH_CHECK(mm(f, h, L->ix_k, &ik));
    ATH_CHECK(ath_layernorm(f->dev, &ik, W(f, L->ix_k_norm), W(f, L->ix_k_bias), (float)c->ix_eps, &kn));
    ATH_CHECK(ath_e4m3_quant(f->dev, &kn, KV_BLOCK, &kn));

    /* the indexer's queries, for the rows past ix_topk: some row is when
     * the last one is (one sequence), or any one is (f->seqs) */
    bool sparse = false;
    for (int64_t r = 0; r < (f->seqs ? T : 1); r++)
        sparse |= (f->seqs ? seq(f, r)->n_past : f->P + T - 1) >= c->ix_topk;
    const float scale = (float)(1.0 / sqrt((double)hd));
    ath_tensor o, o_flat, oq, qi = {0}, wi = {0};
    ATH_CHECK(view(&qf, &q, 3, T, nh, hd));
    ATH_CHECK(tmp(f, &o, act, 3, T, nh, hd));
    if (sparse) {
        ath_tensor qn, qnq, qif;
        ATH_CHECK(tmp(f, &qn, act, 2, T, c->hidden, 0));
        ATH_CHECK(ath_layernorm(f->dev, h, W(f, L->ix_q_norm), W(f, L->ix_q_bias), (float)c->ix_eps, &qn));
        ATH_CHECK(grid(f, &qn, &qnq));
        ATH_CHECK(tmp(f, &qif, act, 2, T, ih * D, 0));
        ATH_CHECK(mm8(f, &qnq, &L->ix_q, &qif));
        ATH_CHECK(ath_e4m3_quant(f->dev, &qif, KV_BLOCK, &qif));
        ATH_CHECK(view(&qif, &qi, 3, T, ih, D));
        ATH_CHECK(tmp(f, &wi, act, 2, T, ih, 0));
        ATH_CHECK(mm(f, h, L->ix_w, &wi));
    }
    if (f->seqs) {
        for (int64_t r = 0; r < T; r++)   /* a row per sequence (step 20) */
            ATH_CHECK(attend(f, seq(f, r), L, seq(f, r)->n_past, r, 1, &k3, &v3, &kn, &q, &qi, &wi, scale, &o));
    } else {
        ATH_CHECK(attend(f, f->s, L, f->P, 0, T, &k3, &v3, &kn, &q, &qi, &wi, scale, &o));
    }
    ATH_CHECK(view(&o, &o_flat, 2, T, nh * hd, 0));
    ATH_CHECK(grid(f, &o_flat, &oq));
    return mm8(f, &oq, &L->o, y);
}

/* ---- FFNs --------------------------------------------------------------------------------- */

/* w2 · act(w1 · f): the dense FFN and the shared expert. */
static ath_status mlp(fwd *f, const ath_m5_layer *L, const ath_tensor *x, ath_tensor *y)
{
    ath_tensor xq, u, uq;
    ATH_CHECK(grid(f, x, &xq));
    ATH_CHECK(tmp(f, &u, f->act, 2, f->T, L->w1.w->t.shape[0], 0));
    ATH_CHECK(mm8(f, &xq, &L->w1, &u));
    ATH_CHECK(ath_act_scaled(f->dev, &u, ATH_ACT_RELU2, 1.0f, 1.0f, &u));
    ATH_CHECK(grid(f, &u, &uq));
    return mm8(f, &uq, &L->w2, y);
}

/* The CPU's table of a block's experts: the checkpoint's bytes, a matrix's
 * nibbles and then its scales (weights.c checks that they are together). */
static ath_status cpu_experts(fwd *f, const ath_m5_layer *L, ath_moe_experts *ex)
{
    const int64_t E = f->c->n_experts;
    const void **tab = ath_arena_zalloc(f->a, (size_t)(3 * E) * sizeof *tab, _Alignof(void *));
    uint8_t *away = ath_arena_zalloc(f->a, (size_t)E, 1);
    if (!tab || !away)
        return ATH_ERR_NOMEM;
    for (int64_t e = 0; e < E; e++) {
        tab[E + e] = L->ex_w1[e].w->t.data;
        tab[2 * E + e] = L->ex_w2[e].w->t.data;
    }
    *ex = (ath_moe_experts){.n_experts = E, .inter = f->c->expert_inter, .hidden = f->c->latent,
                            .dev_dtype = ATH_DTYPE_MXFP4, .host_dtype = ATH_DTYPE_MXFP4, .host_tab = tab,
                            .on_dev = away};
    return ATH_OK;
}

/* The routed experts' part of a MoE, from c, the streams before the
 * mixer. Begun before the mixer (2026-12-23): on a GPU the experts then run
 * beside the mixer and the shared expert (ath_moe_experts_begin: the CPU's
 * share, the bus's and the slots'), and routed_end finishes them after. */
typedef struct {
    ath_tensor      w, y;
    ath_moe_pending p;
} moe_run;

static ath_status routed_begin(fwd *f, int32_t l, const ath_m5_layer *L, const ath_tensor *x, moe_run *r)
{
    const ath_m5_config *c = f->c;
    const int64_t T = f->T, Z = c->latent, k = c->n_active;
    const ath_dtype act = f->act;
    ath_tensor logits, z, ids;
    ATH_CHECK(tmp(f, &logits, act, 2, T, c->n_experts, 0));
    ATH_CHECK(tmp(f, &z, act, 2, T, Z, 0));
    const ath_tensor *pw[] = {W(f, L->router), W(f, L->down)};
    ath_tensor *po[] = {&logits, &z};
    ATH_CHECK(ath_matmul_n(f->dev, f->pool, x, 2, pw, po));
    ATH_CHECK(tmp(f, &ids, ATH_DTYPE_I32, 2, T, k, 0));
    ATH_CHECK(tmp(f, &r->w, ATH_DTYPE_F32, 2, T, k, 0));
    ATH_CHECK(ath_moe_route_sigmoid(f->dev, &logits, W(f, L->router_bias), (float)c->routed_scale, &ids, &r->w));
    ATH_CHECK(tmp(f, &r->y, act, 3, T, k, Z));
    if (f->dev) {
        const ath_moe_experts *ex = f->x->experts ? &f->x->experts[l] : NULL;
        if (!ex || !ex->dev_tab || !f->x->moe_ws) {
            ath_log(ATH_LOG_ERROR, "mistral5: a MoE layer on a GPU needs the engine's experts (ath_exec.experts)");
            return ATH_ERR_UNSUPPORTED;
        }
        ath_tensor hb;
        ATH_CHECK(tmp(f, &hb, act, 3, T, k, c->expert_inter));
        return ath_moe_experts_begin(f->dev, &z, &ids, ex, f->x->moe_ws, true, &hb, &r->y, &r->p);
    }
    ath_moe_experts ex;
    ATH_CHECK(cpu_experts(f, L, &ex));
    return ath_moe_experts_cpu(&z, &ids, &ex, &r->y, f->pool, f->a);
}

static ath_status routed_end(fwd *f, const ath_m5_layer *L, moe_run *r, ath_tensor *out)
{
    const int64_t T = f->T, Z = f->c->latent;
    ath_tensor s, sn;
    ATH_CHECK(tmp(f, &s, f->act, 2, T, Z, 0));
    if (f->dev) {
        ATH_CHECK(ath_moe_experts_end(f->dev, &r->p));
        ATH_CHECK(ath_moe_combine_gpu(f->dev, &r->y, &r->w, NULL, NULL, &s));
    } else {
        ATH_CHECK(ath_moe_combine_ref(&r->y, &r->w, NULL, NULL, &s));
    }
    ATH_CHECK(tmp(f, &sn, f->act, 2, T, Z, 0));
    ATH_CHECK(ath_rmsnorm(f->dev, &s, W(f, L->latent_norm), 0.0f, f->eps, &sn));
    return mm(f, &sn, L->up, out);
}

/* ---- the pass -------------------------------------------------------------------------------- */

/* The part of a block between the routed experts' start and their end. */
static ath_status block_mid(fwd *f, const ath_m5_layer *L, const ath_m5_block *B, ath_tensor *X, ath_tensor *u)
{
    ath_tensor h, y;
    ATH_CHECK(read_norm(f, X, L->mix_conn.read, L->mix_norm, &h));
    ATH_CHECK(tmp(f, &y, f->act, 2, f->T, f->c->hidden, 0));
    ATH_CHECK(B->mixer == ATH_M5_GDP ? gdp(f, L, &h, &y) : attention(f, L, &h, &y));
    ATH_CHECK(write_out(f, &L->mix_conn, &y, NULL, X));
    if (B->ffn == ATH_M5_NO_FFN)
        return ATH_OK;
    ATH_CHECK(read_norm(f, X, L->ffn_conn.read, L->ffn_norm, &h));
    ATH_CHECK(tmp(f, u, f->act, 2, f->T, f->c->hidden, 0));
    return mlp(f, L, &h, u);
}

static ath_status block(fwd *f, int32_t l, ath_tensor *X)
{
    const ath_m5_layer *L = &f->q->layer[l];
    const ath_m5_block *B = &f->c->block[l];
    if (B->ffn == ATH_M5_MOE) {
        /* the routed experts first, from the streams before the mixer */
        ath_tensor c, u, r;
        moe_run mr = {0};
        ATH_CHECK(read_norm(f, X, L->moe_read, L->moe_norm, &c));
        ATH_CHECK(routed_begin(f, l, L, &c, &mr));
        ath_status st = block_mid(f, L, B, X, &u);
        if (st != ATH_OK) {
            if (f->dev)
                (void)ath_moe_experts_end(f->dev, &mr.p);   /* the side streams joined back */
            return st;
        }
        ATH_CHECK(tmp(f, &r, f->act, 2, f->T, f->c->hidden, 0));
        ATH_CHECK(routed_end(f, L, &mr, &r));
        return write_out(f, &L->ffn_conn, &u, &r, X);
    }
    ath_tensor u;
    ATH_CHECK(block_mid(f, L, B, X, &u));
    return B->ffn == ATH_M5_NO_FFN ? ATH_OK : write_out(f, &L->ffn_conn, &u, NULL, X);
}

/* The ids of the tokens and f->pos, where the pass runs: given in device
 * memory with a device batch (pos not NULL); otherwise on the host, the
 * positions f->P and on, and copied over for a GPU. */
static ath_status inputs(fwd *f, const int32_t *tokens, const int32_t *pos, ath_tensor *ids)
{
    const int64_t T = f->T, one[1] = {T};
    if (pos) {
        ATH_CHECK(ath_tensor_init(ids, ATH_DTYPE_I32, 1, one, (void *)tokens, ATH_TIER_VRAM));
        return ath_tensor_init(&f->pos, ATH_DTYPE_I32, 1, one, (void *)pos, ATH_TIER_VRAM);
    }
    int32_t *p = ath_arena_alloc(f->a, (size_t)T * sizeof *p, 64);
    if (!p)
        return ATH_ERR_NOMEM;
    for (int64_t i = 0; i < T; i++)
        p[i] = f->seqs ? f->seqs[i]->n_past : (int32_t)(f->P + i);
    if (!f->dev) {
        ATH_CHECK(ath_tensor_init(ids, ATH_DTYPE_I32, 1, one, (void *)tokens, ATH_TIER_RAM));
        return ath_tensor_init(&f->pos, ATH_DTYPE_I32, 1, one, p, ATH_TIER_RAM);
    }
    ATH_CHECK(tmp(f, ids, ATH_DTYPE_I32, 1, T, 0, 0));
    ATH_CHECK(tmp(f, &f->pos, ATH_DTYPE_I32, 1, T, 0, 0));
    ATH_CHECK(ath_copy(f->dev, ids->data, tokens, (size_t)T * sizeof(int32_t), ATH_STREAM_COMPUTE));
    return ath_copy(f->dev, f->pos.data, p, (size_t)T * sizeof(int32_t), ATH_STREAM_COMPUTE);
}

/* src [T, n] into the columns of dst from col on. */
static ath_status put_cols(const fwd *f, const ath_tensor *src, int64_t col, ath_tensor *dst)
{
    const size_t es = ath_dtype_size(src->dtype), row = (size_t)src->shape[1] * es, step = (size_t)dst->shape[1] * es;
    char *to = (char *)dst->data + (size_t)col * es;
    if (f->dev)
        return ath_copy_2d(f->dev, to, step, src->data, row, row, (size_t)src->shape[0], ATH_STREAM_COMPUTE);
    for (int64_t t = 0; t < src->shape[0]; t++)
        memcpy(to + (size_t)t * step, (const char *)src->data + (size_t)t * row, row);
    return ATH_OK;
}

/* The main head on the normalized rows, into dst (f32): where the pass runs
 * for a device batch, otherwise the host's, waited for. */
static ath_status project(fwd *f, const ath_tensor *rows, ath_tensor *dst, bool on_dev)
{
    ath_tensor logits = *dst;
    if (f->dev && !on_dev)
        ATH_CHECK(tmp(f, &logits, ATH_DTYPE_F32, 2, rows->shape[0], f->m->vocab_size, 0));
    ATH_CHECK(mm(f, rows, f->q->head, &logits));
    if (!f->dev || on_dev)
        return ATH_OK;
    ATH_CHECK(ath_copy(f->dev, dst->data, logits.data, ath_tensor_nbytes(&logits), ATH_STREAM_COMPUTE));
    return ath_stream_sync(f->dev, ATH_STREAM_COMPUTE);
}

static ath_status run(fwd *fp, const ath_batch *b, const ath_hooks *h, ath_arena *scratch)
{
    fwd f = *fp;
    const ath_m5_model *q = f.q;
    const int64_t T = f.T, H = f.c->hidden, S = ATH_M5_STREAMS;
    const bool on_dev = b->flags & ATH_BATCH_DEVICE;
    ath_tensor ids, e, X;
    ATH_CHECK(inputs(&f, b->tokens, on_dev ? b->pos : NULL, &ids));

    /* the embedding into every stream */
    ATH_CHECK(tmp(&f, &e, f.act, 2, T, H, 0));
    ATH_CHECK(ath_embed(f.dev, W(&f, q->embed), &ids, &e));
    ATH_CHECK(tmp(&f, &X, f.act, 2, T, S * H, 0));
    for (int64_t i = 0; i < S; i++)
        ATH_CHECK(put_cols(&f, &e, i * H, &X));

    for (int32_t l = 0; l < f.c->n_blocks; l++) {
        if (h && h->on_residual)
            h->on_residual(h->u, l, &X);
        const ath_arena_pos mark = ath_arena_mark(scratch);
        const ath_dev_arena_pos dmark = f.dev ? ath_dev_arena_mark(f.da) : (ath_dev_arena_pos){0};
        const ath_status st = block(&f, l, &X);
        if (f.dev)
            ath_dev_arena_reset(f.da, dmark);   /* the next block's work comes after on the stream */
        ath_arena_reset(scratch, mark);
        ATH_CHECK(st);
    }
    if (h && h->on_residual)
        h->on_residual(h->u, f.c->n_blocks, &X);
    if (!b->logits && !b->hidden)
        return ATH_OK;

    /* the readout, of the rows that are asked for: every one for the draft
     * head's input, which is the final norm's output */
    ath_tensor rows = X, out, last;
    if (!b->hidden && b->logits->shape[0] == 1)
        ATH_CHECK(ath_tensor_slice(&X, 0, T - 1, 1, &rows));
    ATH_CHECK(read_norm(&f, &rows, q->final_read, q->final_norm, &out));
    if (b->hidden) {
        if (f.dev)
            ATH_CHECK(ath_copy(f.dev, b->hidden->data, out.data, ath_tensor_nbytes(&out), ATH_STREAM_COMPUTE));
        else
            memcpy(b->hidden->data, out.data, ath_tensor_nbytes(&out));
        if (!b->logits)
            return ATH_OK;
    }
    last = out;
    if (b->logits->shape[0] == 1)
        ATH_CHECK(ath_tensor_slice(&out, 0, out.shape[0] - 1, 1, &last));
    return project(&f, &last, b->logits, on_dev);
}

ath_status ath_m5_forward(const ath_model *m, const ath_batch *b, ath_state *s, const ath_hooks *h, ath_arena *scratch,
                          const ath_exec *x)
{
    const ath_m5_model *q = m->family_data;
    fwd f = {.m = m, .q = q, .c = &q->c, .s = s, .a = scratch, .pool = x->pool, .dev = x->dev, .da = x->scratch,
             .x = x, .act = s->act, .T = b->n_tokens, .P = s->n_past, .eps = (float)q->c.norm_eps,
             .snap = b->snap};
    return run(&f, b, h, scratch);
}

/* A row per sequence (step 20): the ops with a state run a row at a time
 * on its own (gdp, attend), the others on every row at once, as they give
 * each row the bits it gets alone. */
ath_status ath_m5_forward_seqs(const ath_model *m, const ath_batch *b, ath_state *const *states, ath_arena *scratch,
                               const ath_exec *x)
{
    const ath_m5_model *q = m->family_data;
    fwd f = {.m = m, .q = q, .c = &q->c, .s = states[0], .a = scratch, .pool = x->pool, .dev = x->dev,
             .da = x->scratch, .x = x, .act = states[0]->act, .T = b->n_tokens, .P = states[0]->n_past,
             .eps = (float)q->c.norm_eps, .seqs = states};
    for (int32_t i = 0; i < b->n_tokens; i++)
        if (states[i]->kv != f.act) {
            ath_log(ATH_LOG_ERROR, "mistral5: the KV cache in %s: only in the activation dtype",
                    ath_dtype_name(states[i]->kv));
            return ATH_ERR_UNSUPPORTED;
        }
    return run(&f, b, NULL, scratch);
}

/* ---- the draft head (contract, The MTP head) -------------------------------------------- */

/* Row i: the token after position p, and the main model's output at p. One
 * guess per row, of the token after that one; the reference applies the head
 * again on its own output for a second and a third (not here yet). A device
 * batch (2026-12-23) has its tokens and positions on the device; d->pos0 is
 * then the first row's position when the work is queued, which decides as
 * for the main pass which rows see every token (a recorded draft is replayed
 * on the same side of ix_topk). */
ath_status ath_m5_draft(const ath_model *m, const ath_draft *d, ath_state *s, ath_arena *scratch, const ath_exec *x)
{
    const ath_m5_model *q = m->family_data;
    const ath_m5_layer *L = &q->draft;
    fwd f = {.m = m, .q = q, .c = &q->c, .s = s, .a = scratch, .pool = x->pool, .dev = x->dev, .da = x->scratch,
             .x = x, .act = s->act, .T = d->n_tokens, .P = d->pos0, .eps = (float)q->c.norm_eps};
    const int64_t T = f.T, H = f.c->hidden;
    const bool on_dev = d->flags & ATH_BATCH_DEVICE;
    if (f.dev && !W(&f, q->d_norm)->data) {
        ath_log(ATH_LOG_ERROR, "mistral5: the draft head is not on the device (the engine places it on request)");
        return ATH_ERR_UNSUPPORTED;
    }
    ath_tensor ids, e, en, hn, cat, cq, r, h, c, y, u, last, out;
    ATH_CHECK(inputs(&f, d->tokens, on_dev ? d->pos : NULL, &ids));
    ath_tensor *const t[] = {&e, &en, &hn, &r, &h, &c, &y, &u};
    for (size_t i = 0; i < ATH_ARRAY_LEN(t); i++)
        ATH_CHECK(tmp(&f, t[i], f.act, 2, T, H, 0));
    ATH_CHECK(ath_embed(f.dev, W(&f, q->embed), &ids, &e));
    ATH_CHECK(ath_rmsnorm(f.dev, &e, W(&f, q->d_enorm), 0.0f, f.eps, &en));
    ATH_CHECK(ath_rmsnorm(f.dev, d->hidden, W(&f, q->d_hnorm), 0.0f, f.eps, &hn));
    ATH_CHECK(tmp(&f, &cat, f.act, 2, T, 2 * H, 0));
    ATH_CHECK(put_cols(&f, &en, 0, &cat));
    ATH_CHECK(put_cols(&f, &hn, H, &cat));
    ATH_CHECK(grid(&f, &cat, &cq));
    ATH_CHECK(mm8(&f, &cq, &q->d_linear, &r));

    ATH_CHECK(ath_rmsnorm(f.dev, &r, W(&f, L->mix_norm), 0.0f, f.eps, &h));
    ATH_CHECK(ath_rmsnorm(f.dev, &r, W(&f, L->moe_norm), 0.0f, f.eps, &c));
    moe_run mr = {0};   /* the routed experts beside the attention, as in a block */
    ATH_CHECK(routed_begin(&f, f.c->n_blocks, L, &c, &mr));
    ath_status st = attention(&f, L, &h, &y);
    if (st == ATH_OK)
        st = ath_add(f.dev, &r, &y, &r);
    if (st == ATH_OK)
        st = ath_rmsnorm(f.dev, &r, W(&f, L->ffn_norm), 0.0f, f.eps, &h);
    if (st == ATH_OK)
        st = mlp(&f, L, &h, &y);
    if (st != ATH_OK) {
        if (f.dev)
            (void)ath_moe_experts_end(f.dev, &mr.p);
        return st;
    }
    ATH_CHECK(routed_end(&f, L, &mr, &u));
    ATH_CHECK(ath_add(f.dev, &y, &u, &y));
    ATH_CHECK(ath_add(f.dev, &r, &y, &r));
    if (!d->logits)
        return ATH_OK;
    const int64_t nr = d->logits->shape[0];   /* the last row, or every row */
    ATH_CHECK(ath_tensor_slice(&r, 0, T - nr, nr, &last));
    ATH_CHECK(tmp(&f, &out, f.act, 2, nr, H, 0));
    ATH_CHECK(ath_rmsnorm(f.dev, &last, W(&f, q->d_norm), 0.0f, f.eps, &out));
    return project(&f, &out, d->logits, on_dev);
}
