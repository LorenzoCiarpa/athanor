/* hc.c: the elementwise ops of Qwen4's residual of several branches (gated
 * residuals, hyper-connections; step 16). See ops.h and the contract
 * (docs/contract/qwen4-35b-a3b.md, The residual of four branches).
 *
 * Each op rounds where the reference rounds a bf16 tensor: the product of
 * two activations, then a sum or mean in fp32 (torch's CPU reductions of
 * bf16 accumulate in fp32 and round once). The references are the cpu-only
 * line's (step C9), with libm's expf as the other references here; the
 * kernels (cuda/hc.cu) repeat their expressions in the same order.
 */
#include "ops/check.h"
#include "ops/launch.h"
#include "ops/mxfp4.h"
#include "ops/ops.h"

#include <math.h>

/* The rounding of a product of a and b: to bf16 when either is bf16. */
static ath_dtype prod_dtype(const ath_tensor *a, const ath_tensor *b)
{
    return a->dtype == ATH_DTYPE_BF16 || b->dtype == ATH_DTYPE_BF16 ? ATH_DTYPE_BF16 : ATH_DTYPE_F32;
}

/* ---- act(scale · x) · mult ---------------------------------------------------------- */

static ath_status act_args(const ath_tensor *x, ath_act act, const ath_tensor *out, ops_where where)
{
    static const char op[] = "act_scaled";
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (!ath_tensor_same_shape(x, out))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "x and out must have the same shape");
    if (act != ATH_ACT_NONE && act != ATH_ACT_SILU && act != ATH_ACT_SIGMOID && act != ATH_ACT_RELU2)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "unknown activation %d", (int)act);
    return OPS_PLACE(op, where, x, out);
}

ath_status ath_act_scaled_ref(const ath_tensor *x, ath_act act, float scale, float mult, ath_tensor *out)
{
    ATH_CHECK(act_args(x, act, out, OPS_HOST));
    const int64_t n = ath_tensor_numel(x);
    for (int64_t i = 0; i < n; i++) {
        const float v = ld(x, i) * scale;
        float y = v;
        if (act == ATH_ACT_SILU)
            y = v / (1.0f + expf(-v));
        else if (act == ATH_ACT_SIGMOID)
            y = 1.0f / (1.0f + expf(-v));
        else if (act == ATH_ACT_RELU2)
            y = ath_relu2_tanh(v);
        st(out, i, y * mult);
    }
    return ATH_OK;
}

ath_status ath_act_scaled_gpu(const ath_device *d, const ath_tensor *x, ath_act act, float scale, float mult, ath_tensor *out)
{
    ATH_CHECK(act_args(x, act, out, OPS_GPU));
    return ath_act_launch(d, x, act, scale, mult, out);
}

/* ---- the mix of the branches ------------------------------------------------------- */

static ath_status mix_args(const ath_tensor *m, const ath_tensor *n, int64_t groups, const ath_tensor *out,
                           ops_where where)
{
    static const char op[] = "hc_mix";
    ATH_CHECK(ops_float(m, op, "m"));
    ATH_CHECK(ops_float(n, op, "n"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (groups < 1 || !ath_tensor_same_shape(m, n) || ops_last(m) % groups || ops_last(out) * groups != ops_last(m) ||
        ops_rows(out) != ops_rows(m))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "m, n [..., groups D] and out [..., D]");
    return OPS_PLACE(op, where, m, n, out);
}

ath_status ath_hc_mix_ref(const ath_tensor *m, const ath_tensor *n, int64_t groups, ath_tensor *out)
{
    ATH_CHECK(mix_args(m, n, groups, out, OPS_HOST));
    const ath_dtype pd = prod_dtype(m, n);
    const int64_t D = ops_last(out), rows = ops_rows(out);
    for (int64_t r = 0; r < rows; r++)
        for (int64_t i = 0; i < D; i++) {
            float s = 0.0f;
            for (int64_t g = 0; g < groups; g++) {
                const int64_t e = (r * groups + g) * D + i;
                s += ath_round_to(pd, ld(m, e) * ld(n, e));
            }
            st(out, r * D + i, s / (float)groups);
        }
    return ATH_OK;
}

ath_status ath_hc_mix_gpu(const ath_device *d, const ath_tensor *m, const ath_tensor *n, int64_t groups,
                          ath_tensor *out)
{
    ATH_CHECK(mix_args(m, n, groups, out, OPS_GPU));
    return ath_hc_launch(d, ATH_HC_MIX, m, n, NULL, groups, out);
}

/* ---- a block's output into every branch -------------------------------------------- */

static ath_status inject_args(const ath_tensor *x, const ath_tensor *y, const ath_tensor *w, int64_t groups,
                              const ath_tensor *out, ops_where where)
{
    static const char op[] = "hc_inject";
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(ops_float(y, op, "y"));
    ATH_CHECK(ops_float(w, op, "w"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (groups < 1 || !ath_tensor_same_shape(x, out) || ops_last(x) != groups * ops_last(y) ||
        ops_rows(x) != ops_rows(y) || ops_last(w) != groups || ops_rows(w) != ops_rows(x))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "x, out [..., groups D], y [..., D], w [..., groups]");
    return OPS_PLACE(op, where, x, y, w, out);
}

ath_status ath_hc_inject_ref(const ath_tensor *x, const ath_tensor *y, const ath_tensor *w, int64_t groups,
                             ath_tensor *out)
{
    ATH_CHECK(inject_args(x, y, w, groups, out, OPS_HOST));
    const ath_dtype pd = prod_dtype(y, w);
    const int64_t D = ops_last(y), rows = ops_rows(x);
    for (int64_t r = 0; r < rows; r++)
        for (int64_t g = 0; g < groups; g++) {
            const float wg = ld(w, r * groups + g);
            for (int64_t i = 0; i < D; i++) {
                const int64_t e = (r * groups + g) * D + i;
                st(out, e, ld(x, e) + ath_round_to(pd, ld(y, r * D + i) * wg));
            }
        }
    return ATH_OK;
}

ath_status ath_hc_inject_gpu(const ath_device *d, const ath_tensor *x, const ath_tensor *y, const ath_tensor *w,
                             int64_t groups, ath_tensor *out)
{
    ATH_CHECK(inject_args(x, y, w, groups, out, OPS_GPU));
    return ath_hc_launch(d, ATH_HC_INJECT, x, y, w, groups, out);
}

/* ---- the gate of Qwen4's n-gram embeddings (contract, N-gram embeddings) ---------- */

static ath_status ple_args(const ath_tensor *k, const ath_tensor *q, const ath_tensor *v, int64_t groups,
                           const ath_tensor *out, ops_where where)
{
    static const char op[] = "ple_gate";
    ATH_CHECK(ops_float(k, op, "k"));
    ATH_CHECK(ops_float(q, op, "q"));
    ATH_CHECK(ops_float(v, op, "v"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (groups < 1 || !ath_tensor_same_shape(k, q) || !ath_tensor_same_shape(k, out) ||
        ops_last(k) != groups * ops_last(v) || ops_rows(k) != ops_rows(v))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "k, q, out [..., groups D] and v [..., D]");
    return OPS_PLACE(op, where, k, q, v, out);
}

ath_status ath_ple_gate_ref(const ath_tensor *k, const ath_tensor *q, const ath_tensor *v, int64_t groups,
                            ath_tensor *out)
{
    ATH_CHECK(ple_args(k, q, v, groups, out, OPS_HOST));
    const ath_dtype dt = out->dtype, pd = prod_dtype(k, q);
    const int64_t D = ops_last(v), rows = ops_rows(v);
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);
    for (int64_t r = 0; r < rows; r++)
        for (int64_t g = 0; g < groups; g++) {
            float s = 0.0f;
            for (int64_t i = 0; i < D; i++) {
                const int64_t e = (r * groups + g) * D + i;
                s += ath_round_to(pd, ld(k, e) * ld(q, e));
            }
            s = ath_round_to(dt, ath_round_to(dt, s) * inv_sqrt_d);
            const float mag = ath_round_to(dt, sqrtf(fabsf(s) > 1e-6f ? fabsf(s) : 1e-6f));
            const float gate = s > 0 ? mag : s < 0 ? -mag : 0.0f;
            const float sig = ath_round_to(dt, 1.0f / (1.0f + expf(-gate)));
            for (int64_t i = 0; i < D; i++)
                st(out, (r * groups + g) * D + i, sig * ld(v, r * D + i));
        }
    return ATH_OK;
}

ath_status ath_ple_gate_gpu(const ath_device *d, const ath_tensor *k, const ath_tensor *q, const ath_tensor *v,
                            int64_t groups, ath_tensor *out)
{
    ATH_CHECK(ple_args(k, q, v, groups, out, OPS_GPU));
    return ath_hc_launch(d, ATH_HC_PLE_GATE, k, q, v, groups, out);
}
