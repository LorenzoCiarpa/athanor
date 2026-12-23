/* wide.c: the small ops of Mistral 5's blocks (step 19). See ops.h and the
 * contract (docs/contract/mistral5-nano.md, Op contract).
 *
 *   e4m3_quant      blocks of a row through e4m3, on a power of two
 *   wide_read       the residual's streams mixed into a block's input
 *   wide_write      a block's output into every stream
 *   layernorm       LayerNorm with weight and bias
 *   route_sigmoid   the router: sigmoid scores, biased choice
 *
 * The quantization is the one of src/ops/mxfp4.h (the same functions, IEEE
 * operations only): the CPU and the GPU give the same bits, and a value
 * already on its block's grid keeps them. The kernels (cuda/wide.cu) repeat
 * the expressions of the others in the same order, but for the sums of
 * layernorm, which they take over a block's threads.
 */
#include "ops/check.h"
#include "ops/launch.h"
#include "ops/mxfp4.h"
#include "ops/ops.h"

#include <math.h>
#include <string.h>

/* ---- e4m3 ---------------------------------------------------------------------------- */

static ath_status quant_args(const ath_tensor *x, int64_t block, const ath_tensor *out, ops_where where)
{
    static const char op[] = "e4m3_quant";
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (!ath_tensor_same_shape(x, out) || (block != 32 && block != 64 && block != 128) || ops_last(x) % block)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "x and out of one shape, whole blocks of 32, 64 or 128 values");
    return OPS_PLACE(op, where, x, out);
}

ath_status ath_e4m3_quant_ref(const ath_tensor *x, int64_t block, ath_tensor *out)
{
    ATH_CHECK(quant_args(x, block, out, OPS_HOST));
    const int64_t n = ath_tensor_numel(x);
    for (int64_t b = 0; b < n; b += block) {
        uint32_t amax = 0;
        for (int64_t i = 0; i < block; i++) {
            const float v = ld(x, b + i);
            uint32_t u;
            memcpy(&u, &v, sizeof u);
            u &= 0x7fffffffu;
            amax = u > amax ? u : amax;
        }
        const ath_fp4_sa s = ath_fp4_block(amax);
        for (int64_t i = 0; i < block; i++)
            st(out, b + i, (float)ath_fp4_act(ld(x, b + i), s.inv) * (s.d * 2.0f));   /* units of 2^-9 s_a */
    }
    return ATH_OK;
}

ath_status ath_e4m3_quant_gpu(const ath_device *d, const ath_tensor *x, int64_t block, ath_tensor *out)
{
    ATH_CHECK(quant_args(x, block, out, OPS_GPU));
    return ath_e4m3_quant_launch(d, x, block, out);
}

/* ---- the wide residual ------------------------------------------------------------------- */

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

static ath_status read_args(const ath_tensor *x, const ath_tensor *logits, const ath_tensor *out, ops_where where)
{
    static const char op[] = "wide_read";
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(ops_float(logits, op, "logits"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (x->ndim != 2 || out->ndim != 2 || logits->ndim != 1 || logits->shape[0] < 1 ||
        logits->shape[0] > ATH_WIDE_MAX || out->shape[0] != x->shape[0] ||
        out->shape[1] * logits->shape[0] != x->shape[1])
        return ops_fail(ATH_ERR_INVALID_ARG, op, "x [T, S D], logits [S], out [T, D], S <= %d", ATH_WIDE_MAX);
    return OPS_PLACE(op, where, x, logits, out);
}

ath_status ath_wide_read_ref(const ath_tensor *x, const ath_tensor *logits, ath_tensor *out)
{
    ATH_CHECK(read_args(x, logits, out, OPS_HOST));
    const int64_t T = out->shape[0], D = out->shape[1], S = logits->shape[0];
    float w[ATH_WIDE_MAX];
    for (int64_t s = 0; s < S; s++)
        w[s] = ath_round_to(x->dtype, sigmoid(ld(logits, s)));
    for (int64_t t = 0; t < T; t++)
        for (int64_t i = 0; i < D; i++) {
            float a = w[0] * ld(x, t * S * D + i);
            for (int64_t s = 1; s < S; s++)
                a = fmaf(w[s], ld(x, (t * S + s) * D + i), a);
            st(out, t * D + i, a);
        }
    return ATH_OK;
}

ath_status ath_wide_read_gpu(const ath_device *d, const ath_tensor *x, const ath_tensor *logits, ath_tensor *out)
{
    ATH_CHECK(read_args(x, logits, out, OPS_GPU));
    return ath_wide_read_launch(d, x, logits, out);
}

ath_status ath_wide_read_rmsnorm_ref(const ath_tensor *x, const ath_tensor *logits, const ath_tensor *w,
                                     float w_offset, float eps, ath_tensor *r, ath_tensor *out)
{
    ATH_CHECK(ath_wide_read_ref(x, logits, r));
    return ath_rmsnorm_ref(r, w, w_offset, eps, out);
}

ath_status ath_wide_read_rmsnorm_gpu(const ath_device *d, const ath_tensor *x, const ath_tensor *logits,
                                     const ath_tensor *w, float w_offset, float eps, ath_tensor *r, ath_tensor *out)
{
    ATH_CHECK(read_args(x, logits, r, OPS_GPU));
    if (!w || r->dtype != x->dtype || out->ndim != 2 || out->shape[0] != r->shape[0] || out->shape[1] != r->shape[1] ||
        w->ndim != 1 || w->shape[0] != r->shape[1])
        return ops_fail(ATH_ERR_INVALID_ARG, "wide_read_rmsnorm", "r [T, D] in x's dtype, w [D], out [T, D]");
    ATH_CHECK(OPS_PLACE("wide_read_rmsnorm", OPS_GPU, w, out));
    if (ath_wide_read_norm_fits(x, w, out))
        return ath_wide_read_norm_launch(d, x, logits, w, w_offset, eps, out);
    ATH_CHECK(ath_wide_read_launch(d, x, logits, r));
    return ath_rmsnorm_gpu(d, r, w, w_offset, eps, out);
}

static ath_status write_args(const ath_tensor *u, const ath_tensor *v, const ath_tensor *write,
                             const ath_tensor *retention, const ath_tensor *x, ops_where where)
{
    static const char op[] = "wide_write";
    ATH_CHECK(ops_float(u, op, "u"));
    ATH_CHECK(ops_float(write, op, "write"));
    ATH_CHECK(ops_float(retention, op, "retention"));
    ATH_CHECK(ops_float(x, op, "x"));
    if (v) {
        ATH_CHECK(ops_float(v, op, "v"));
        ATH_CHECK(OPS_PLACE(op, where, v));
    }
    if (x->ndim != 2 || u->ndim != 2 || (v && (!ath_tensor_same_shape(u, v) || u->dtype != v->dtype)) ||
        write->ndim != 1 || !ath_tensor_same_shape(write, retention) || write->shape[0] < 1 ||
        write->shape[0] > ATH_WIDE_MAX || u->shape[0] != x->shape[0] || u->shape[1] * write->shape[0] != x->shape[1])
        return ops_fail(ATH_ERR_INVALID_ARG, op, "u, v [T, D] of one dtype, write, retention [S], x [T, S D], S <= %d",
                        ATH_WIDE_MAX);
    return OPS_PLACE(op, where, u, write, retention, x);
}

ath_status ath_wide_write_ref(const ath_tensor *u, const ath_tensor *v, const ath_tensor *write,
                              const ath_tensor *retention, float max_forget, ath_tensor *x)
{
    ATH_CHECK(write_args(u, v, write, retention, x, OPS_HOST));
    const int64_t T = u->shape[0], D = u->shape[1], S = write->shape[0];
    for (int64_t s = 0; s < S; s++) {
        const float w = 2.0f * sigmoid(ld(write, s)), k = 1.0f - max_forget * sigmoid(-ld(retention, s));
        for (int64_t t = 0; t < T; t++)
            for (int64_t i = 0; i < D; i++) {
                const int64_t e = (t * S + s) * D + i;
                const float a = v ? ld(u, t * D + i) + ld(v, t * D + i) : ld(u, t * D + i);
                st(x, e, fmaf(k, ld(x, e), w * a));
            }
    }
    return ATH_OK;
}

ath_status ath_wide_write_gpu(const ath_device *d, const ath_tensor *u, const ath_tensor *v, const ath_tensor *write,
                              const ath_tensor *retention, float max_forget, ath_tensor *x)
{
    ATH_CHECK(write_args(u, v, write, retention, x, OPS_GPU));
    return ath_wide_write_launch(d, u, v, write, retention, max_forget, x);
}

/* ---- LayerNorm ----------------------------------------------------------------------------- */

static ath_status ln_args(const ath_tensor *x, const ath_tensor *w, const ath_tensor *b, const ath_tensor *out,
                          ops_where where)
{
    static const char op[] = "layernorm";
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(ops_float(w, op, "w"));
    ATH_CHECK(ops_float(b, op, "b"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (x->ndim < 1 || ops_last(x) < 1 || !ath_tensor_same_shape(x, out) || w->ndim != 1 ||
        w->shape[0] != ops_last(x) || !ath_tensor_same_shape(w, b))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "x, out [..., D], w, b [D]");
    return OPS_PLACE(op, where, x, w, b, out);
}

ath_status ath_layernorm_ref(const ath_tensor *x, const ath_tensor *w, const ath_tensor *b, float eps, ath_tensor *out)
{
    ATH_CHECK(ln_args(x, w, b, out, OPS_HOST));
    const int64_t D = ops_last(x), rows = ops_rows(x);
    for (int64_t r = 0; r < rows; r++) {
        float m = 0.0f, ss = 0.0f;
        for (int64_t i = 0; i < D; i++)
            m += ld(x, r * D + i);
        m /= (float)D;
        for (int64_t i = 0; i < D; i++) {
            const float c = ld(x, r * D + i) - m;
            ss += c * c;
        }
        const float inv = 1.0f / sqrtf(ss / (float)D + eps);
        for (int64_t i = 0; i < D; i++)
            st(out, r * D + i, fmaf((ld(x, r * D + i) - m) * inv, ld(w, i), ld(b, i)));
    }
    return ATH_OK;
}

ath_status ath_layernorm_gpu(const ath_device *d, const ath_tensor *x, const ath_tensor *w, const ath_tensor *b,
                             float eps, ath_tensor *out)
{
    ATH_CHECK(ln_args(x, w, b, out, OPS_GPU));
    return ath_layernorm_launch(d, x, w, b, eps, out);
}

/* ---- the router ------------------------------------------------------------------------------- */

static ath_status route_args(const ath_tensor *logits, const ath_tensor *bias, const ath_tensor *ids,
                             const ath_tensor *w, ops_where where)
{
    static const char op[] = "moe_route_sigmoid";
    ATH_CHECK(ops_float(logits, op, "logits"));
    ATH_CHECK(ops_tensor(bias, ATH_DTYPE_F32, op, "bias"));
    ATH_CHECK(ops_tensor(ids, ATH_DTYPE_I32, op, "ids"));
    ATH_CHECK(ops_float(w, op, "w"));
    if (logits->ndim != 2 || bias->ndim != 1 || bias->shape[0] != logits->shape[1] || ids->ndim != 2 ||
        !ath_tensor_same_shape(ids, w) || ids->shape[0] != logits->shape[0] || ids->shape[1] < 1 ||
        ids->shape[1] > ATH_MOE_MAX_K || ids->shape[1] > logits->shape[1] ||
        logits->shape[1] > ATH_ROUTE_SIGMOID_MAX)
        return ops_fail(ATH_ERR_INVALID_ARG, op,
                        "logits [T, n], bias [n], ids and w [T, k], 1 <= k <= min(n, %d), n <= %d", ATH_MOE_MAX_K,
                        ATH_ROUTE_SIGMOID_MAX);
    return OPS_PLACE(op, where, logits, bias, ids, w);
}

ath_status ath_moe_route_sigmoid_ref(const ath_tensor *logits, const ath_tensor *bias, float scale, ath_tensor *ids,
                                     ath_tensor *w)
{
    ATH_CHECK(route_args(logits, bias, ids, w, OPS_HOST));
    const int64_t T = logits->shape[0], n = logits->shape[1], k = ids->shape[1];
    const float *b = bias->data;
    int32_t *id = ids->data;
    for (int64_t t = 0; t < T; t++) {
        float p[ATH_ROUTE_SIGMOID_MAX], ps = 0.0f;
        bool taken[ATH_ROUTE_SIGMOID_MAX] = {false};
        int32_t pick[ATH_MOE_MAX_K];
        for (int64_t e = 0; e < n; e++)
            p[e] = sigmoid(ld(logits, t * n + e));
        for (int64_t j = 0; j < k; j++) {               /* the lower index first on ties */
            int32_t best = -1;
            for (int32_t e = 0; e < n; e++)
                if (!taken[e] && (best < 0 || p[e] + b[e] > p[best] + b[best]))
                    best = e;
            taken[best] = true;
            pick[j] = best;
            ps += p[best];                              /* in order of rank, as torch's sum over top-k */
        }
        for (int64_t j = 0; j < k; j++) {               /* sorted by expert index */
            int64_t r = 0;
            for (int64_t i = 0; i < k; i++)
                r += pick[i] < pick[j];
            id[t * k + r] = pick[j];
            st(w, t * k + r, p[pick[j]] / ps * scale);
        }
    }
    return ATH_OK;
}

ath_status ath_moe_route_sigmoid_gpu(const ath_device *d, const ath_tensor *logits, const ath_tensor *bias,
                                     float scale, ath_tensor *ids, ath_tensor *w)
{
    ATH_CHECK(route_args(logits, bias, ids, w, OPS_GPU));
    return ath_moe_route_sigmoid_launch(d, logits, bias, scale, ids, w);
}
