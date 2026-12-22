/* gdn.c: Gated DeltaNet gates and the gated delta rule, recurrent form. See ops.h.
 *
 * Each value head keeps a state S [dk, dv] that maps keys to values. Per token:
 * decay the whole state by α = exp(g); read what it predicts for the key,
 * u = Sᵀk; write the correction β (v − u) along k; read the output with the
 * query. Columns of S (one per value dimension) never interact, so the update
 * runs column by column and needs no scratch memory. This is the
 * token-by-token form (torch_recurrent_gated_delta_rule in the reference); the
 * chunked form used for prefill by the reference and, from step 10, by the GPU
 * computes the same recurrence (contract, Gated DeltaNet layer).
 *
 * Several updates per token (step 19: Gated DeltaProduct). With J keys, values
 * and β per head and token the state decays once, takes the J corrections one
 * after the other, and is read once, after the last: the same recurrence over
 * a sequence of J T steps, whose steps other than a token's first do not
 * decay. J = 1 is the Gated DeltaNet, with the bits it always had.
 *
 * The query and key are L2-normalized here (step 10), with the expression of
 * ath_l2norm_ref, so the values are the bits that op would have stored.
 */
#include "ops/check.h"
#include "ops/launch.h"
#include "ops/ops.h"

#include <math.h>

/* torch.nn.functional.softplus with beta 1 and threshold 20. */
static float softplus(float x)
{
    return x > 20.0f ? x : log1pf(expf(x));
}

static ath_status gates_args(const ath_tensor *a, const ath_tensor *b, const ath_tensor *a_log,
                             const ath_tensor *dt_bias, const ath_tensor *g, const ath_tensor *beta,
                             ops_where where)
{
    static const char op[] = "gdn_gates";
    ATH_CHECK(ops_float(a, op, "a"));
    ATH_CHECK(ops_float(b, op, "b"));
    ATH_CHECK(ops_float(a_log, op, "a_log"));
    ATH_CHECK(ops_float(dt_bias, op, "dt_bias"));
    ATH_CHECK(ops_float(g, op, "g"));
    ATH_CHECK(ops_float(beta, op, "beta"));
    if (a->ndim != 2 || b->ndim != 2 || !ath_tensor_same_shape(a, g) || !ath_tensor_same_shape(b, beta) ||
        b->shape[0] != a->shape[0] || a_log->ndim != 1 || a_log->shape[0] != a->shape[1] ||
        !ath_tensor_same_shape(a_log, dt_bias))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "shapes must be a, g [T, nv], b, beta [T, nv J], a_log, dt_bias [nv]");
    return OPS_PLACE(op, where, a, b, a_log, dt_bias, g, beta);
}

ath_status ath_gdn_gates_ref(const ath_tensor *a, const ath_tensor *b, const ath_tensor *a_log, bool a_given,
                             const ath_tensor *dt_bias, ath_tensor *g, ath_tensor *beta)
{
    ATH_CHECK(gates_args(a, b, a_log, dt_bias, g, beta, OPS_HOST));
    const int64_t T = a->shape[0], nv = a->shape[1];
    for (int64_t t = 0; t < T; t++)
        for (int64_t h = 0; h < nv; h++) {
            int64_t e = t * nv + h;
            const float A = a_given ? ld(a_log, h) : -expf(ld(a_log, h));
            st(g, e, A * softplus(ld(a, e) + ld(dt_bias, h)));
        }
    for (int64_t e = 0; e < ath_tensor_numel(b); e++)
        st(beta, e, 1.0f / (1.0f + expf(-ld(b, e))));
    return ATH_OK;
}

static const char gdn_op[] = "gdn";

static ath_status gdn_args(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v, const ath_tensor *g,
                           const ath_tensor *beta, const ath_tensor *state, const ath_tensor *out,
                           ops_where where)
{
    const char *op = gdn_op;
    ATH_CHECK(ops_float_rows(q, op, "q"));
    ATH_CHECK(ops_float_rows(k, op, "k"));
    ATH_CHECK(ops_float_rows(v, op, "v"));
    ATH_CHECK(ops_float(g, op, "g"));
    ATH_CHECK(ops_float(beta, op, "beta"));
    ATH_CHECK(ops_tensor(state, ATH_DTYPE_F32, op, "state"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (q->ndim != 3 || k->ndim != 3 || v->ndim != 3 || out->ndim != 3 || g->ndim != 2 || beta->ndim != 2 ||
        state->ndim != 3)
        return ops_fail(ATH_ERR_INVALID_ARG, op,
                        "shapes must be q [T, nk, dk], k [T, nk J, dk], v [T, nv J, dv], g [T, nv], beta [T, nv J], "
                        "state [nv, dk, dv], out [T, nv, dv]");
    const int64_t T = q->shape[0], nk = q->shape[1], dk = q->shape[2], nv = out->shape[1], dv = out->shape[2];
    const int64_t J = nk > 0 ? k->shape[1] / nk : 0;
    if (nk <= 0 || J < 1 || k->shape[0] != T || k->shape[1] != nk * J || k->shape[2] != dk || v->shape[0] != T ||
        v->shape[1] != nv * J || v->shape[2] != dv || out->shape[0] != T || g->shape[0] != T || g->shape[1] != nv ||
        beta->shape[0] != T || beta->shape[1] != nv * J || state->shape[0] != nv || state->shape[1] != dk ||
        state->shape[2] != dv || nv % nk != 0)
        return ops_fail(ATH_ERR_INVALID_ARG, op,
                        "q [%lld, %lld, %lld] and out [%lld, %lld, %lld] with J = %lld need k [T, nk J, dk], "
                        "v [T, nv J, dv], g [T, nv], beta [T, nv J], state [nv, dk, dv], nv a multiple of nk",
                        (long long)T, (long long)nk, (long long)dk, (long long)out->shape[0], (long long)nv,
                        (long long)dv, (long long)J);
    return OPS_PLACE(op, where, q, k, v, g, beta, state, out);
}

/* 1 / |x| over x[base .. base + n), as ath_l2norm_ref computes it. */
static float l2_inv(const ath_tensor *x, int64_t base, int64_t n, float eps)
{
    float ss = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        float v = ld(x, base + i);
        ss += v * v;
    }
    return 1.0f / sqrtf(ss / 1.0f + eps);
}

ath_status ath_gdn_ref(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                       const ath_tensor *g, const ath_tensor *beta, float q_scale, float l2_eps, bool tiled,
                       ath_tensor *state, ath_tensor *out)
{
    ATH_CHECK(gdn_args(q, k, v, g, beta, state, out, OPS_HOST));
    const int64_t T = q->shape[0], nk = q->shape[1], dk = q->shape[2];
    const int64_t nv = out->shape[1], dv = out->shape[2], J = k->shape[1] / nk;
    const int64_t group = nv / nk;
    float *S0 = state->data;
    for (int64_t t = 0; t < T; t++)
        for (int64_t h = 0; h < nv; h++) {
            float *S = S0 + h * dk * dv;
            const int64_t kh = tiled ? h % nk : h / group;          /* query/key head of value head h */
            const int64_t qb = t * q->stride[0] + kh * dk, ob = (t * nv + h) * dv;
            const float iq = l2_inv(q, qb, dk, l2_eps);
            for (int64_t u1 = 0; u1 < J; u1++) {                     /* the token's updates */
                const float alpha = u1 == 0 ? expf(ld(g, t * nv + h)) : 1.0f;
                const int64_t kb = t * k->stride[0] + (kh * J + u1) * dk;
                const int64_t vb = t * v->stride[0] + (h * J + u1) * dv;
                const float b = ld(beta, (t * nv + h) * J + u1);
                const float ik = l2_inv(k, kb, dk, l2_eps);
                for (int64_t j = 0; j < dv; j++) {
                    float u = 0.0f;
                    for (int64_t i = 0; i < dk; i++) {
                        S[i * dv + j] *= alpha;
                        u += S[i * dv + j] * (ld(k, kb + i) * ik);
                    }
                    float delta = (ld(v, vb + j) - u) * b;
                    float o = 0.0f;
                    for (int64_t i = 0; i < dk; i++) {
                        S[i * dv + j] += (ld(k, kb + i) * ik) * delta;
                        o += S[i * dv + j] * ((ld(q, qb + i) * iq) * q_scale);
                    }
                    if (u1 == J - 1)
                        st(out, ob + j, o);
                }
            }
        }
    return ATH_OK;
}

ath_status ath_gdn_gates_gpu(const ath_device *d, const ath_tensor *a, const ath_tensor *b,
                             const ath_tensor *a_log, bool a_given, const ath_tensor *dt_bias, ath_tensor *g,
                             ath_tensor *beta)
{
    ATH_CHECK(gates_args(a, b, a_log, dt_bias, g, beta, OPS_GPU));
    return ath_gdn_gates_launch(d, a, b, a_log, a_given, dt_bias, g, beta);
}

ath_status ath_gdn_gpu(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                       const ath_tensor *g, const ath_tensor *beta, float q_scale, float l2_eps, bool tiled,
                       ath_tensor *state, ath_dev_arena *scratch, ath_tensor *out)
{
    ATH_CHECK(gdn_args(q, k, v, g, beta, state, out, OPS_GPU));
    if (q->shape[2] > ATH_GDN_MAX_DK)
        return ops_fail(ATH_ERR_UNSUPPORTED, gdn_op, "key head dim %lld > %d on the GPU", (long long)q->shape[2],
                        ATH_GDN_MAX_DK);
    /* prompts: the chunked form, with its working memory from scratch (step 10) */
    const int64_t steps = q->shape[0] * (k->shape[1] / q->shape[1]);
    if (scratch && steps >= ATH_GDN_CHUNK_MIN_T && ath_gdn_chunk_fits(d, q, k, v, g)) {
        const ath_dev_arena_pos mark = ath_dev_arena_mark(scratch);
        void *work = ath_dev_arena_alloc(scratch, ath_gdn_chunk_bytes(d, steps, q->shape[2], out->shape[1], out->shape[2]), 0);
        if (!work)
            return ATH_ERR_NOMEM;
        ath_status st = ath_gdn_chunk_launch(d, q, k, v, g, beta, q_scale, l2_eps, tiled, state, work, out);
        ath_dev_arena_reset(scratch, mark);   /* the next work on the stream comes after the kernels */
        return st;
    }
    return ath_gdn_launch(d, q, k, v, g, beta, q_scale, l2_eps, tiled, state, out);
}
