/* forward.c: the Qwen3.5 forward pass, composed from the reference ops and
 * the fast CPU paths, which give the same bits as their references on the
 * threads of the caller's pool: ath_matmul_fast, ath_attn_fast (query and
 * head pairs) and ath_gdn_fast (value heads).
 *
 * One call runs T tokens of one sequence at positions P … P + T − 1, where P
 * is the number of tokens the state has already seen: a whole prompt
 * (prefill), the next piece of one, or a single token (decode) all take the
 * same path. Per layer (docs/contract/qwen35-0.8b.md, Decoder layer):
 *
 *   h = x + mixer(rmsnorm(x))        Gated DeltaNet or full attention
 *   x = h + mlp(rmsnorm(h))
 *
 * then logits = rmsnorm(x) · headᵀ, in fp32, for every token or the last.
 *
 * Every activation is stored in the state's activation dtype: bf16 rounds
 * each op's output once, where the reference rounds it too (it also rounds
 * some intermediate values that athanor keeps in fp32: contract and
 * tests/README.md); f32 keeps everything in fp32, an exact forward pass
 * against which the bf16 one and later the GPU are measured. Values the
 * reference keeps in fp32 whatever the activation dtype stay fp32 here too:
 * the L2-normalized q and k, the decay g, the recurrent state, the logits.
 *
 * The state buffers (model.h, state specs declared in family.c):
 *   KV         [capacity, n_kv_heads, head_dim] keys, then the same for values
 *   CONV       the last K − 1 inputs of the convolution, per part (step C4):
 *              [K − 1, key_dim] for q, then the same for k, then
 *              [K − 1, value_dim] for v
 *   RECURRENT  [n_v_heads, k_dim, v_dim] fp32
 *
 * Working tensors come from the scratch arena and are released after every
 * layer, so scratch memory is one layer's worth for T tokens.
 */
#include "qwen35.h"

#include "ops/ops.h"

#include <math.h>
#include <string.h>

/* l2norm() in the reference uses a fixed epsilon, not rms_norm_eps
 * (contract, Gated DeltaNet layer). */
#define L2NORM_EPS 1e-6f

typedef struct {
    const ath_model         *m;
    const ath_qwen35_config *c;
    ath_state               *s;
    ath_arena               *a;
    ath_pool                *pool;  /* threads for the fast paths, or NULL */
    ath_dtype                act;
    int64_t                  T;     /* tokens in this call            */
    int64_t                  P;     /* tokens before them (n_past)    */
    float                    eps;   /* rms_norm_eps                   */
    ath_tensor               pos;   /* i32 [T]: P, P + 1, ...         */
    ath_profile             *prof;  /* the caller's profile, or NULL  */
    void *const             *steps; /* ath_batch.steps, or NULL       */
} fwd;

/* Run call (an ath_status expression) and return its status on failure;
 * with a profile, add its time to kind. */
#define OP(f, kind, call)                                          \
    do {                                                           \
        const double op_t0_ = (f)->prof ? ath_clock_s() : 0.0;     \
        ATH_CHECK(call);                                           \
        if ((f)->prof)                                             \
            (f)->prof->seconds[kind] += ath_clock_s() - op_t0_;    \
    } while (0)

/* ---- tensors ------------------------------------------------------------------- */

/* A new contiguous tensor in the scratch arena. */
static ath_status tmp(fwd *f, ath_tensor *t, ath_dtype dt, int32_t ndim, int64_t d0, int64_t d1, int64_t d2)
{
    const int64_t shape[3] = {d0, d1, d2};
    ATH_CHECK(ath_tensor_init(t, dt, ndim, shape, NULL, ATH_TIER_RAM));
    size_t bytes = ath_tensor_nbytes(t);
    t->data = ath_arena_alloc(f->a, bytes ? bytes : 1, 64);
    return t->data ? ATH_OK : ATH_ERR_NOMEM;
}

/* The same elements as t, seen with another shape. */
static ath_status view(const ath_tensor *t, ath_tensor *out, int32_t ndim, int64_t d0, int64_t d1, int64_t d2)
{
    const int64_t shape[3] = {d0, d1, d2};
    return ath_tensor_reshape(t, ndim, shape, out);
}

/* A host tensor over memory the forward pass does not own (state, tokens). */
static ath_status wrap(ath_tensor *t, ath_dtype dt, void *data, int32_t ndim, int64_t d0, int64_t d1, int64_t d2)
{
    const int64_t shape[3] = {d0, d1, d2};
    return ath_tensor_init(t, dt, ndim, shape, data, ATH_TIER_RAM);
}

/* dst[r, :] = src[r, col : col + n] for every row r, n the last dimension of
 * dst: a slice of the last dimension copied out (exactly) so that the ops get
 * contiguous tensors. src and dst have the same dtype and number of rows. */
/* dst[i] = the columns col[i] … of every row of src, for i < n, as many as
 * dst[i]'s last dimension; exact copies. A prompt's copies run on the pool
 * in ranges of rows (step C4: at 4096 tokens they took about 2 ms per
 * layer on the calling thread). */
typedef struct {
    const ath_tensor  *src;
    ath_tensor *const *dst;
    const int64_t     *col;
    int32_t            n;
    int64_t            rows;
} cols_job;

static void copy_rows(const cols_job *j, int64_t r0, int64_t r1)
{
    const size_t es = ath_dtype_size(j->src->dtype);
    const int64_t sc = j->src->shape[j->src->ndim - 1];
    for (int32_t i = 0; i < j->n; i++) {
        const int64_t dc = j->dst[i]->shape[j->dst[i]->ndim - 1];
        for (int64_t r = r0; r < r1; r++)
            memcpy((char *)j->dst[i]->data + (size_t)(r * dc) * es,
                   (const char *)j->src->data + (size_t)(r * sc + j->col[i]) * es, (size_t)dc * es);
    }
}

static void cols_task(void *ctx, int32_t t, int32_t n)
{
    const cols_job *j = ctx;
    copy_rows(j, j->rows * t / n, j->rows * (t + 1) / n);
}

static void copy_cols(fwd *f, const ath_tensor *src, ath_tensor *const *dst, const int64_t *col, int32_t n)
{
    enum { MIN_BYTES_PER_RUN = 1 << 18, TASKS_PER_THREAD = 4 };
    const cols_job j = {.src = src, .dst = dst, .col = col, .n = n,
                        .rows = ath_tensor_numel(dst[0]) / dst[0]->shape[dst[0]->ndim - 1]};
    const int32_t threads = ath_pool_threads(f->pool);
    if (threads < 2 || ath_tensor_nbytes(src) < MIN_BYTES_PER_RUN) {
        copy_rows(&j, 0, j.rows);
        return;
    }
    const int64_t tasks = (int64_t)threads * TASKS_PER_THREAD;
    ath_pool_run(f->pool, (int32_t)(tasks < j.rows ? tasks : j.rows), cols_task, (void *)&j);
}

/* ---- mixers --------------------------------------------------------------------- */

/* Full attention (contract, Full-attention layer): q_proj gives query and
 * output gate interleaved per head; QK-norm, RoPE, the new keys and values
 * appended to the KV cache; causal attention over every position so far;
 * the output gated by sigmoid(gate), then o_proj. */
static ath_status attention(fwd *f, const ath_qwen35_layer *L, const ath_tensor *xn, ath_tensor *out)
{
    const ath_qwen35_config *c = f->c;
    const int64_t T = f->T, P = f->P, S = P + T, cap = f->s->capacity;
    const int64_t nh = c->n_heads, nkv = c->n_kv_heads, hd = c->head_dim;
    const ath_dtype act = f->act;

    /* KV cache of this layer: keys [cap, nkv, hd], then values. */
    char *kv = f->s->buf[L->kv];
    ath_tensor kc, vc, k_new, v_new, k_all, v_all;
    ATH_CHECK(wrap(&kc, act, kv, 3, cap, nkv, hd));
    ATH_CHECK(wrap(&vc, act, kv + ath_tensor_nbytes(&kc), 3, cap, nkv, hd));
    ATH_CHECK(ath_tensor_slice(&kc, 0, P, T, &k_new));
    ATH_CHECK(ath_tensor_slice(&vc, 0, P, T, &v_new));
    ATH_CHECK(ath_tensor_slice(&kc, 0, 0, S, &k_all));
    ATH_CHECK(ath_tensor_slice(&vc, 0, 0, S, &v_all));

    /* projections; the values go straight into the cache */
    ath_tensor qg, qg_rows, q, q_rows, gate, gate_rows, k, k_rows, v_flat;
    ATH_CHECK(tmp(f, &qg, act, 2, T, nh * 2 * hd, 0));
    ATH_CHECK(tmp(f, &k, act, 2, T, nkv * hd, 0));
    ATH_CHECK(view(&v_new, &v_flat, 2, T, nkv * hd, 0));
    {
        const ath_mm_weight w[3] = {L->mm[ATH_QWEN35_MM_Q], L->mm[ATH_QWEN35_MM_K], L->mm[ATH_QWEN35_MM_V]};
        ath_tensor *o[3] = {&qg, &k, &v_flat};
        OP(f, ATH_PROF_MATMUL, ath_matmul_fast_n(xn, w, o, 3, f->pool, f->a));
    }
    ATH_CHECK(tmp(f, &q, act, 3, T, nh, hd));
    ATH_CHECK(tmp(f, &gate, act, 3, T, nh, hd));
    ATH_CHECK(view(&qg, &qg_rows, 2, T * nh, 2 * hd, 0));
    ATH_CHECK(view(&q, &q_rows, 2, T * nh, hd, 0));
    ATH_CHECK(view(&gate, &gate_rows, 2, T * nh, hd, 0));
    {   /* per head: query [0, hd), gate [hd, 2 hd) */
        ath_tensor *dst[2] = {&q_rows, &gate_rows};
        copy_cols(f, &qg_rows, dst, (const int64_t[]){0, hd}, 2);
    }

    /* QK-norm (zero-centered, per head), then RoPE; rotated keys into the cache */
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

    /* attention over positions 0 … S − 1, output gate, output projection */
    ath_tensor o, o_flat, gate_flat, og;
    ATH_CHECK(tmp(f, &o, act, 3, T, nh, hd));
    OP(f, ATH_PROF_ATTENTION, ath_attn_fast(&qr, &k_all, &v_all, (float)(1.0 / sqrt((double)hd)), &o, f->pool, f->a));
    ATH_CHECK(view(&o, &o_flat, 2, T, nh * hd, 0));
    ATH_CHECK(view(&gate, &gate_flat, 2, T, nh * hd, 0));
    ATH_CHECK(tmp(f, &og, act, 2, T, nh * hd, 0));
    OP(f, ATH_PROF_ELEMENTWISE, ath_sigmoid_mul_fast(&o_flat, &gate_flat, &og, f->pool));
    OP(f, ATH_PROF_MATMUL, ath_matmul_fast_w(&og, &L->mm[ATH_QWEN35_MM_O], out, f->pool, f->a));
    return ATH_OK;
}

/* Gated DeltaNet (contract, Gated DeltaNet layer): projections; causal conv
 * with SiLU over the q, k, v channels, continuing from the conv state; L2
 * norm of q and k; gates; the gated delta rule on the recurrent state; gated
 * RMSNorm with z per value head; out_proj. */
static ath_status gated_deltanet(fwd *f, const ath_qwen35_layer *L, const ath_tensor *xn, ath_tensor *out)
{
    const ath_qwen35_config *c = f->c;
    const int64_t T = f->T;
    const int64_t nk = c->lin_k_heads, nv = c->lin_v_heads, dk = c->lin_k_dim, dv = c->lin_v_dim;
    const int64_t key_dim = nk * dk, value_dim = nv * dv;
    const ath_dtype act = f->act;

    /* the projections, q, k and v apart (step C4: three row ranges of
     * qkv_proj, the same sums), then the convolution with SiLU per part, each
     * continuing from its part of the conv state; q, k, v come out separate,
     * as the reference splits them after the convolution */
    ath_tensor qp, kp, vp, z, a, b;
    ATH_CHECK(tmp(f, &qp, act, 2, T, key_dim, 0));
    ATH_CHECK(tmp(f, &kp, act, 2, T, key_dim, 0));
    ATH_CHECK(tmp(f, &vp, act, 2, T, value_dim, 0));
    ATH_CHECK(tmp(f, &z, act, 2, T, value_dim, 0));
    ATH_CHECK(tmp(f, &a, act, 2, T, nv, 0));
    ATH_CHECK(tmp(f, &b, act, 2, T, nv, 0));
    {
        const ath_mm_weight w[6] = {L->mm[ATH_QWEN35_MM_LQ], L->mm[ATH_QWEN35_MM_LK], L->mm[ATH_QWEN35_MM_LV],
                                    L->mm[ATH_QWEN35_MM_Z],  L->mm[ATH_QWEN35_MM_A],  L->mm[ATH_QWEN35_MM_B]};
        ath_tensor *o[6] = {&qp, &kp, &vp, &z, &a, &b};
        OP(f, ATH_PROF_MATMUL, ath_matmul_fast_n(xn, w, o, 6, f->pool, f->a));
    }
    /* the convolution with SiLU per part, each continuing from its part of
     * the conv state; q and k go straight on to their L2 norms (step C5:
     * ath_conv_l2norm_fast, the bits of the convolution's rounded outputs
     * normalized), fp32 from there, as in the reference */
    ath_tensor qn, kn, v, v2, g, beta, rec, o;
    /* the conv state after each token but the last (step C7), before the
     * convolution moves it on: its last K − 1 inputs then, from the state's
     * rows and the projections' */
    if (f->steps && f->steps[L->conv_state] && T > 1) {
        const int64_t K1 = c->conv_kernel - 1, es = (int64_t)ath_dtype_size(act);
        const ath_tensor *part_in[3] = {&qp, &kp, &vp};
        const int64_t width[3] = {key_dim, key_dim, value_dim};
        const int64_t state_bytes = K1 * (2 * key_dim + value_dim) * es;
        const char *pre = f->s->buf[L->conv_state];
        char *dst = f->steps[L->conv_state];
        for (int p = 0, off = 0; p < 3; off += (int)(K1 * width[p] * es), p++) {
            const int64_t rb = width[p] * es;
            for (int64_t t = 0; t + 1 < T; t++)
                for (int64_t r = 0; r < K1; r++) {   /* row r of the state after token t */
                    const int64_t src = t + 1 + r;   /* in [pre; x] */
                    const char *from = src < K1 ? pre + off + src * rb
                                                : (const char *)part_in[p]->data + (src - K1) * rb;
                    memcpy(dst + t * state_bytes + off + r * rb, from, (size_t)rb);
                }
        }
    }
    ATH_CHECK(tmp(f, &qn, ATH_DTYPE_F32, 3, T, nk, dk));
    ATH_CHECK(tmp(f, &kn, ATH_DTYPE_F32, 3, T, nk, dk));
    ATH_CHECK(tmp(f, &v, act, 3, T, nv, dv));
    ATH_CHECK(view(&v, &v2, 2, T, value_dim, 0));
    {
        ath_tensor qn2, kn2, part;
        ATH_CHECK(view(&qn, &qn2, 2, T, key_dim, 0));
        ATH_CHECK(view(&kn, &kn2, 2, T, key_dim, 0));
        char *st = f->s->buf[L->conv_state];
        ATH_CHECK(wrap(&part, act, st, 2, c->conv_kernel - 1, key_dim, 0));
        OP(f, ATH_PROF_CONV, ath_conv_l2norm_fast(&qp, &L->conv_part[0], &part, ATH_ACT_SILU, act, dk, L2NORM_EPS, &qn2,
                                                  f->pool, f->a));
        st += ath_tensor_nbytes(&part);
        ATH_CHECK(wrap(&part, act, st, 2, c->conv_kernel - 1, key_dim, 0));
        OP(f, ATH_PROF_CONV, ath_conv_l2norm_fast(&kp, &L->conv_part[1], &part, ATH_ACT_SILU, act, dk, L2NORM_EPS, &kn2,
                                                  f->pool, f->a));
        st += ath_tensor_nbytes(&part);
        ATH_CHECK(wrap(&part, act, st, 2, c->conv_kernel - 1, value_dim, 0));
        OP(f, ATH_PROF_CONV, ath_conv_fast(&vp, &L->conv_part[2], &part, ATH_ACT_SILU, &v2, f->pool));
    }

    /* beta = sigmoid(b) is rounded to the activation dtype, as the reference
     * computes it on the bf16 projection; g is fp32 */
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

    /* gated RMSNorm per value head, then the output projection */
    ath_tensor o_rows, z_rows, on, on_flat;
    ATH_CHECK(view(&o, &o_rows, 2, T * nv, dv, 0));
    ATH_CHECK(view(&z, &z_rows, 2, T * nv, dv, 0));
    ATH_CHECK(tmp(f, &on, act, 2, T * nv, dv, 0));
    OP(f, ATH_PROF_NORM, ath_rmsnorm_gated_fast(&o_rows, &z_rows, &L->norm->t, f->eps, &on, f->pool));
    ATH_CHECK(view(&on, &on_flat, 2, T, value_dim, 0));
    OP(f, ATH_PROF_MATMUL, ath_matmul_fast_w(&on_flat, &L->mm[ATH_QWEN35_MM_OUT], out, f->pool, f->a));
    return ATH_OK;
}

/* SwiGLU MLP (contract, MLP): down(silu(gate(x)) · up(x)). Gate, up and
 * SwiGLU in one call (step C5): a long prompt never stores gate and up. */
static ath_status mlp(fwd *f, const ath_qwen35_layer *L, const ath_tensor *xn, ath_tensor *out)
{
    const int64_t T = f->T, I = f->c->intermediate;
    ath_tensor h;
    ATH_CHECK(tmp(f, &h, f->act, 2, T, I, 0));
    OP(f, ATH_PROF_MATMUL,
       ath_matmul_swiglu_fast(xn, &L->mm[ATH_QWEN35_MM_GATE], &L->mm[ATH_QWEN35_MM_UP], &h, f->pool, f->a));
    OP(f, ATH_PROF_MATMUL, ath_matmul_fast_w(&h, &L->mm[ATH_QWEN35_MM_DOWN], out, f->pool, f->a));
    return ATH_OK;
}

/* One decoder layer, in place on the residual stream x [T, hidden]: L's
 * params, full attention or Gated DeltaNet. Both residual additions round
 * once to the activation dtype, as the reference's. */
static ath_status layer_with(fwd *f, const ath_qwen35_layer *L, bool full_attention, ath_tensor *x)
{
    const int64_t T = f->T, H = f->c->hidden;
    ath_tensor xn, y;
    ATH_CHECK(tmp(f, &xn, f->act, 2, T, H, 0));
    ATH_CHECK(tmp(f, &y, f->act, 2, T, H, 0));

    OP(f, ATH_PROF_NORM, ath_rmsnorm_fast(x, &L->input_norm->t, 1.0f, f->eps, &xn, f->pool));
    if (full_attention)
        ATH_CHECK(attention(f, L, &xn, &y));
    else
        ATH_CHECK(gated_deltanet(f, L, &xn, &y));
    OP(f, ATH_PROF_ELEMENTWISE, ath_add_fast(x, &y, x, f->pool));

    OP(f, ATH_PROF_NORM, ath_rmsnorm_fast(x, &L->post_norm->t, 1.0f, f->eps, &xn, f->pool));
    ATH_CHECK(mlp(f, L, &xn, &y));
    OP(f, ATH_PROF_ELEMENTWISE, ath_add_fast(x, &y, x, f->pool));
    return ATH_OK;
}

static ath_status layer(fwd *f, int32_t l, ath_tensor *x)
{
    const ath_qwen35_layer *L = &((const ath_qwen35_model *)f->m->family_data)->layer[l];
    return layer_with(f, L, f->c->mixer[l] == ATH_QWEN35_ATTENTION, x);
}

/* ---- entry point ------------------------------------------------------------------ */

ath_status ath_qwen35_forward(const ath_model *m, const ath_batch *b, ath_state *s, const ath_hooks *h,
                              ath_arena *scratch, ath_pool *pool)
{
    const ath_qwen35_model *q = m->family_data;
    const ath_qwen35_config *c = &q->c;
    if (c->moe) {
        ath_log(ATH_LOG_ERROR, "qwen35: the forward pass of MoE layers arrives in step 12");
        return ATH_ERR_UNSUPPORTED;
    }
    fwd f = {
        .m = m, .c = c, .s = s, .a = scratch, .pool = pool, .act = s->act,
        .T = b->n_tokens, .P = s->n_past, .eps = (float)c->rms_eps, .prof = h ? h->profile : NULL,
        .steps = b->steps,
    };
    const int64_t T = f.T, H = c->hidden;

    ath_tensor ids, x;
    ATH_CHECK(wrap(&ids, ATH_DTYPE_I32, (void *)b->tokens, 1, T, 0, 0));
    ATH_CHECK(tmp(&f, &f.pos, ATH_DTYPE_I32, 1, T, 0, 0));
    for (int64_t i = 0; i < T; i++)
        ((int32_t *)f.pos.data)[i] = (int32_t)(f.P + i);
    ATH_CHECK(tmp(&f, &x, f.act, 2, T, H, 0));
    ATH_CHECK(ath_embed_ref(&q->embed->t, &ids, &x));

    for (int32_t l = 0; l < c->n_layers; l++) {
        if (h && h->on_residual)
            h->on_residual(h->u, l, &x);
        ath_arena_pos mark = ath_arena_mark(scratch);
        ath_status st = layer(&f, l, &x);
        ath_arena_reset(scratch, mark);
        ATH_CHECK(st);
    }
    if (h && h->on_residual)
        h->on_residual(h->u, c->n_layers, &x);

    /* every token's output after the final norm, for the draft head (step
     * C6), straight into b->hidden: the norm of a row has the same bits
     * whatever the rows around it (norm.c), so the logits too */
    if (b->hidden)
        OP(&f, ATH_PROF_NORM, ath_rmsnorm_fast(&x, &q->norm->t, 1.0f, f.eps, b->hidden, f.pool));
    if (!b->logits)
        return ATH_OK;
    /* final norm and output projection on the rows that need logits */
    ath_tensor rows = b->hidden ? *b->hidden : x, xn;
    if (b->logits->shape[0] == 1)
        ATH_CHECK(ath_tensor_slice(b->hidden ? b->hidden : &x, 0, T - 1, 1, &rows));
    if (b->hidden) {
        xn = rows;
    } else {
        ATH_CHECK(tmp(&f, &xn, f.act, 2, rows.shape[0], H, 0));
        OP(&f, ATH_PROF_NORM, ath_rmsnorm_fast(&rows, &q->norm->t, 1.0f, f.eps, &xn, f.pool));
    }
    OP(&f, ATH_PROF_HEAD, ath_matmul_fast_w(&xn, &q->head_mm, b->logits, f.pool, f.a));
    return ATH_OK;
}

/* ---- the draft head (multi-token prediction, step C6) ------------------------------

 * Row i is position p = pos0 + i of the main model: the token after it,
 * t = tokens[i], and the main model's output there, h = hidden row i (vLLM
 * 0.34.0, qwen3_5_mtp.py; contract qwen35-0.8b.md, MTP head):
 *
 *   x = fc([rmsnorm_e(embed(t)); rmsnorm_h(h)])      [2 hidden] -> [hidden]
 *   x = layer(x)          full attention (its own cache, at position p) and
 *                         its MLP
 *   logits = rmsnorm(x) · headᵀ                      the main model's head
 *
 * The guess only decides how many tokens a decode step keeps, never which
 * (src/infer/spec.c), so its arithmetic is free; it follows the main
 * layers' code, with the same ops. */
ath_status ath_qwen35_draft(const ath_model *m, const ath_draft *d, ath_state *s, ath_arena *scratch, ath_pool *pool)
{
    const ath_qwen35_model *q = m->family_data;
    const ath_qwen35_config *c = &q->c;
    if (!q->n_draft)
        return ATH_ERR_UNSUPPORTED;
    fwd f = {
        .m = m, .c = c, .s = s, .a = scratch, .pool = pool, .act = s->act,
        .T = d->n_tokens, .P = d->pos0, .eps = (float)c->rms_eps,
    };
    const int64_t T = f.T, H = c->hidden;
    ath_tensor ids, e, en, hn, cat, x;
    ATH_CHECK(wrap(&ids, ATH_DTYPE_I32, (void *)d->tokens, 1, T, 0, 0));
    ATH_CHECK(tmp(&f, &f.pos, ATH_DTYPE_I32, 1, T, 0, 0));
    for (int64_t i = 0; i < T; i++)
        ((int32_t *)f.pos.data)[i] = (int32_t)(f.P + i);

    /* fc of the two normalized halves side by side, the embedding's first */
    ATH_CHECK(tmp(&f, &e, f.act, 2, T, H, 0));
    ATH_CHECK(ath_embed_ref(&q->embed->t, &ids, &e));
    ATH_CHECK(tmp(&f, &en, f.act, 2, T, H, 0));
    ATH_CHECK(tmp(&f, &hn, f.act, 2, T, H, 0));
    ATH_CHECK(ath_rmsnorm_fast(&e, &q->d_enorm->t, 1.0f, f.eps, &en, f.pool));
    ATH_CHECK(ath_rmsnorm_fast(d->hidden, &q->d_hnorm->t, 1.0f, f.eps, &hn, f.pool));
    ATH_CHECK(tmp(&f, &cat, f.act, 2, T, 2 * H, 0));
    const size_t rb = (size_t)H * ath_dtype_size(f.act);
    for (int64_t i = 0; i < T; i++) {
        memcpy((char *)cat.data + (size_t)(2 * i) * rb, (const char *)en.data + (size_t)i * rb, rb);
        memcpy((char *)cat.data + (size_t)(2 * i + 1) * rb, (const char *)hn.data + (size_t)i * rb, rb);
    }
    ATH_CHECK(tmp(&f, &x, f.act, 2, T, H, 0));
    ATH_CHECK(ath_matmul_fast_w(&cat, &q->d_fc_mm, &x, f.pool, f.a));
    for (int32_t i = 0; i < q->n_draft; i++) {
        ath_arena_pos mark = ath_arena_mark(scratch);
        ath_status st = layer_with(&f, &q->draft[i], true, &x);
        ath_arena_reset(scratch, mark);
        ATH_CHECK(st);
    }
    if (!d->logits && !d->hidden_out)
        return ATH_OK;
    ath_tensor rows, xn;
    ATH_CHECK(ath_tensor_slice(&x, 0, T - 1, 1, &rows));
    if (d->hidden_out)
        xn = *d->hidden_out;
    else
        ATH_CHECK(tmp(&f, &xn, f.act, 2, 1, H, 0));
    ATH_CHECK(ath_rmsnorm_fast(&rows, &q->d_norm->t, 1.0f, f.eps, &xn, f.pool));
    if (!d->logits)
        return ATH_OK;
    if (!d->head_rows)
        return ath_matmul_fast_w(&xn, &q->head_mm, d->logits, f.pool, f.a);
    /* part of the vocabulary (step C6.5): the first head_rows rows of the
     * head are its first head_rows / 16 panels packed, then one dot product
     * per extra id with its row of the checkpoint */
    ath_tensor wpart, lpart;
    ATH_CHECK(ath_tensor_slice(&q->head->t, 0, 0, d->head_rows, &wpart));
    ATH_CHECK(wrap(&lpart, ATH_DTYPE_F32, d->logits->data, 2, 1, d->head_rows, 0));
    const ath_mm_weight part = {.w = &wpart, .pairs = q->head_mm.pairs};
    ATH_CHECK(ath_matmul_fast_w(&xn, &part, &lpart, f.pool, f.a));
    return ath_matmul_rows_fast(&xn, &q->head->t, d->extra, d->n_extra, (float *)d->logits->data + d->head_rows,
                                f.pool);
}
