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
#include "ops/simd.h"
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
            st(n->out, e, ld(n->w, i) * v * (g / (1.0f + ops_expf(-g))));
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

/* The _fast versions run these on AVX-512 (simd.h): the statistic as in
 * the reference (one chain per row), then 16 elements per register with the
 * scalar loop's operations in its order; the same bits. Since step C4 the
 * statistic of 16 rows runs at once, one row per lane (inv_rms16): a row's
 * chain alone waited on every addition, about 5 cycles per element. */
#ifdef OPS_HAVE_AVX512
/* inv[l] = inv_rms of row r0 + l for l < nr (at most 16), D a multiple of
 * 16: per 16 elements, the 16 rows' elements transposed in registers so
 * that lane l adds row l's squares in order of i. sqrt and the division are
 * correctly rounded in both, so the lanes give inv_rms's bits. */
__attribute__((target("avx512f")))
static void inv_rms16(const ath_tensor *x, int64_t r0, int64_t nr, int64_t D, float div, float eps, float *inv)
{
    __m512 ss = _mm512_setzero_ps();
    for (int64_t i = 0; i < D; i += 16) {
        __m512 v[16];
        for (int64_t l = 0; l < 16; l++)
            v[l] = l < nr ? ops_load16(x, (r0 + l) * D + i) : _mm512_setzero_ps();
        ops_transpose16(v);
        for (int k = 0; k < 16; k++)
            ss = _mm512_add_ps(ss, _mm512_mul_ps(v[k], v[k]));
    }
    const __m512 r = _mm512_div_ps(_mm512_set1_ps(1.0f),
                                   _mm512_sqrt_ps(_mm512_add_ps(_mm512_div_ps(ss, _mm512_set1_ps(div)),
                                                                _mm512_set1_ps(eps))));
    _Alignas(64) float all[16];
    _mm512_store_ps(all, r);
    for (int64_t l = 0; l < nr; l++)
        inv[l] = all[l];
}

/* v rounded to bf16 and back, as ath_round_to(ATH_DTYPE_BF16, v). */
__attribute__((target("avx512f"), always_inline))
static inline __m512 round_bf16(__m512 v)
{
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i r = _mm512_add_epi32(u, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff)));
    r = _mm512_and_si512(r, _mm512_set1_epi32((int)0xffff0000u));
    const __mmask16 nan = _mm512_cmpgt_epu32_mask(_mm512_and_si512(u, _mm512_set1_epi32(0x7fffffff)),
                                                  _mm512_set1_epi32(0x7f800000));
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(r, nan, _mm512_set1_epi32(0x7fc00000)));
}

__attribute__((target("avx512f")))
static void rmsnorm_rows16(const void *ctx, int64_t r0, int64_t r1)
{
    const nj *n = ctx;
    const int64_t D = n->D;
    if (D % 16) {
        rmsnorm_rows(ctx, r0, r1);
        return;
    }
    const __m512 off = _mm512_set1_ps(n->w_offset);
    float invs[16];
    for (int64_t r = r0; r < r1; r++) {
        if ((r - r0) % 16 == 0)
            inv_rms16(n->x, r, r1 - r < 16 ? r1 - r : 16, D, (float)D, n->eps, invs);
        const __m512 inv = _mm512_set1_ps(invs[(r - r0) % 16]);
        for (int64_t i = 0; i < D; i += 16)
            ops_store16(n->out, r * D + i,
                        _mm512_mul_ps(_mm512_mul_ps(ops_load16(n->x, r * D + i), inv),
                                      _mm512_add_ps(off, ops_load16(n->w, i))));
    }
}

__attribute__((target("avx512f")))
static void rmsnorm_gated_rows16(const void *ctx, int64_t r0, int64_t r1)
{
    const nj *n = ctx;
    const int64_t D = n->D;
    if (D % 16) {
        rmsnorm_gated_rows(ctx, r0, r1);
        return;
    }
    const bool bf16 = n->x->dtype == ATH_DTYPE_BF16;
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512i sign = _mm512_set1_epi32((int)0x80000000u);
    float invs[16];
    for (int64_t r = r0; r < r1; r++) {
        if ((r - r0) % 16 == 0)
            inv_rms16(n->x, r, r1 - r < 16 ? r1 - r : 16, D, (float)D, n->eps, invs);
        const __m512 inv = _mm512_set1_ps(invs[(r - r0) % 16]);
        for (int64_t i = 0; i < D; i += 16) {
            const int64_t e = r * D + i;
            __m512 v = _mm512_mul_ps(ops_load16(n->x, e), inv);
            if (bf16)
                v = round_bf16(v);
            const __m512 g = ops_load16(n->z, e);
            const __m512 ng = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(g), sign));
            const __m512 silu = _mm512_div_ps(g, _mm512_add_ps(one, ops_expf16(ng)));
            ops_store16(n->out, e, _mm512_mul_ps(_mm512_mul_ps(ops_load16(n->w, i), v), silu));
        }
    }
}

__attribute__((target("avx512f")))
static void l2norm_rows16(const void *ctx, int64_t r0, int64_t r1)
{
    const nj *n = ctx;
    const int64_t D = n->D;
    if (D % 16) {
        l2norm_rows(ctx, r0, r1);
        return;
    }
    float invs[16];
    for (int64_t r = r0; r < r1; r++) {
        if ((r - r0) % 16 == 0)
            inv_rms16(n->x, r, r1 - r < 16 ? r1 - r : 16, D, 1.0f, n->eps, invs);
        const __m512 inv = _mm512_set1_ps(invs[(r - r0) % 16]);
        for (int64_t i = 0; i < D; i += 16)
            ops_store16(n->out, r * D + i, _mm512_mul_ps(ops_load16(n->x, r * D + i), inv));
    }
}
#define FAST(f) (ops_avx512() ? f##16 : f)
#else
#define FAST(f) (f)
#endif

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
    ops_par_rows(pool, ops_rows(x), 3.0 * (double)ath_tensor_numel(x), FAST(rmsnorm_rows), &n);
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
    ops_par_rows(pool, ops_rows(x), 24.0 * (double)ath_tensor_numel(x), FAST(rmsnorm_gated_rows), &n);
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
    ops_par_rows(pool, ops_rows(x), 2.0 * (double)ath_tensor_numel(x), FAST(l2norm_rows), &n);
    return ATH_OK;
}
