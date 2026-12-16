/* norm.c: RMSNorm (plain and zero-centered), gated RMSNorm, L2 norm. See ops.h.
 *
 * All three normalize each row over the last dimension with the statistic
 * summed in fp32 in order, then scale, in the order the reference does it
 * (contract, sections RMSNorm and Gated RMSNorm):
 *
 *   rmsnorm        x · rsqrt(mean(x²) + eps) · (w_offset + w)
 *   rmsnorm_gated  round(x · rsqrt(mean(x²) + eps)) · w · silu(z)
 *   l2norm         x · rsqrt(Σ x² + eps)
 *
 * Rows are independent: the _fast versions run the reference's loop over
 * ranges of rows on the threads of a pool (par.h).
 */
#include "ops/check.h"
#include "ops/ops.h"
#include "ops/par.h"

#include <math.h>

/* 1 / sqrt(Σ x² / div + eps) over the row starting at element base. */
static float inv_rms(const ath_tensor *x, int64_t base, int64_t D, float div, float eps)
{
    float ss = 0.0f;
    for (int64_t i = 0; i < D; i++) {
        float v = ld(x, base + i);
        ss += v * v;
    }
    return 1.0f / sqrtf(ss / div + eps);
}

/* x and out of the same shape; w (if with_weight) a vector over the last dimension. */
static ath_status check_rows(const char *op, const ath_tensor *x, const ath_tensor *out,
                             bool with_weight, const ath_tensor *w)
{
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (!ath_tensor_same_shape(x, out) || x->ndim < 1)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "x and out must have the same shape");
    if (with_weight) {
        ATH_CHECK(ops_float(w, op, "w"));
        if (w->ndim != 1 || w->shape[0] != ops_last(x))
            return ops_fail(ATH_ERR_INVALID_ARG, op, "w must be [%lld]", (long long)ops_last(x));
    }
    return ATH_OK;
}

/* The arguments of a norm. */
typedef struct {
    const ath_tensor *x, *z, *w, *out;
    float             w_offset, eps;
    int64_t           D;
} nj;

static void rmsnorm_rows(const void *ctx, int64_t r0, int64_t r1)
{
    const nj *n = ctx;
    const int64_t D = n->D;
    for (int64_t r = r0; r < r1; r++) {
        float inv = inv_rms(n->x, r * D, D, (float)D, n->eps);
        for (int64_t i = 0; i < D; i++)
            st(n->out, r * D + i, ld(n->x, r * D + i) * inv * (n->w_offset + ld(n->w, i)));
    }
}

static void rmsnorm_gated_rows(const void *ctx, int64_t r0, int64_t r1)
{
    const nj *n = ctx;
    const int64_t D = n->D;
    for (int64_t r = r0; r < r1; r++) {
        float inv = inv_rms(n->x, r * D, D, (float)D, n->eps);
        for (int64_t i = 0; i < D; i++) {
            int64_t e = r * D + i;
            float v = ath_round_to(n->x->dtype, ld(n->x, e) * inv);
            float g = ld(n->z, e);
            st(n->out, e, ld(n->w, i) * v * (g / (1.0f + expf(-g))));
        }
    }
}

static void l2norm_rows(const void *ctx, int64_t r0, int64_t r1)
{
    const nj *n = ctx;
    const int64_t D = n->D;
    for (int64_t r = r0; r < r1; r++) {
        float inv = inv_rms(n->x, r * D, D, 1.0f, n->eps);
        for (int64_t i = 0; i < D; i++)
            st(n->out, r * D + i, ld(n->x, r * D + i) * inv);
    }
}

static ath_status check_gated(const ath_tensor *x, const ath_tensor *z, const ath_tensor *w,
                              const ath_tensor *out)
{
    static const char op[] = "rmsnorm_gated";
    ATH_CHECK(check_rows(op, x, out, true, w));
    ATH_CHECK(ops_float(z, op, "z"));
    if (!ath_tensor_same_shape(x, z))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "x and z must have the same shape");
    return ATH_OK;
}

ath_status ath_rmsnorm_ref(const ath_tensor *x, const ath_tensor *w, float w_offset, float eps,
                           ath_tensor *out)
{
    ATH_CHECK(check_rows("rmsnorm", x, out, true, w));
    const nj n = {.x = x, .w = w, .out = out, .w_offset = w_offset, .eps = eps, .D = ops_last(x)};
    rmsnorm_rows(&n, 0, ops_rows(x));
    return ATH_OK;
}

ath_status ath_rmsnorm_fast(const ath_tensor *x, const ath_tensor *w, float w_offset, float eps,
                            ath_tensor *out, ath_pool *pool)
{
    ATH_CHECK(check_rows("rmsnorm", x, out, true, w));
    const nj n = {.x = x, .w = w, .out = out, .w_offset = w_offset, .eps = eps, .D = ops_last(x)};
    ops_par_rows(pool, ops_rows(x), 3.0 * (double)ath_tensor_numel(x), rmsnorm_rows, &n);
    return ATH_OK;
}

ath_status ath_rmsnorm_gated_ref(const ath_tensor *x, const ath_tensor *z, const ath_tensor *w,
                                 float eps, ath_tensor *out)
{
    ATH_CHECK(check_gated(x, z, w, out));
    const nj n = {.x = x, .z = z, .w = w, .out = out, .eps = eps, .D = ops_last(x)};
    rmsnorm_gated_rows(&n, 0, ops_rows(x));
    return ATH_OK;
}

ath_status ath_rmsnorm_gated_fast(const ath_tensor *x, const ath_tensor *z, const ath_tensor *w,
                                  float eps, ath_tensor *out, ath_pool *pool)
{
    ATH_CHECK(check_gated(x, z, w, out));
    const nj n = {.x = x, .z = z, .w = w, .out = out, .eps = eps, .D = ops_last(x)};
    ops_par_rows(pool, ops_rows(x), 24.0 * (double)ath_tensor_numel(x), rmsnorm_gated_rows, &n);
    return ATH_OK;
}

ath_status ath_l2norm_ref(const ath_tensor *x, float eps, ath_tensor *out)
{
    ATH_CHECK(check_rows("l2norm", x, out, false, NULL));
    const nj n = {.x = x, .out = out, .eps = eps, .D = ops_last(x)};
    l2norm_rows(&n, 0, ops_rows(x));
    return ATH_OK;
}

ath_status ath_l2norm_fast(const ath_tensor *x, float eps, ath_tensor *out, ath_pool *pool)
{
    ATH_CHECK(check_rows("l2norm", x, out, false, NULL));
    const nj n = {.x = x, .out = out, .eps = eps, .D = ops_last(x)};
    ops_par_rows(pool, ops_rows(x), 2.0 * (double)ath_tensor_numel(x), l2norm_rows, &n);
    return ATH_OK;
}
