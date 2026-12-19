/* matmul_q8.c: Q8_0 weights (step C11): quantizing, and the dot products of
 * ath_matmul_* against them (matmul.c calls these). See ops.h and q8_0.h.
 *
 * The order of a dot product. A Q8_0 element is d · q, d an f16 scale of a
 * block of 32 and q an int8. q is exact in bf16 (8 significant bits), so
 * with bf16 activations each block is a bf16 dot product, which this line
 * computes in the CPU's order (VDPBF16PS, matmul.c), and its scale joins
 * once per block:
 *
 *   s   = the 32 terms x[k] · q[k] of block b in pairs (k, k + 1), the odd
 *         term first, one rounding per step, from zero (ops_dp_pair);
 *   acc = fma(d_b, s, acc), one rounding, for b = 0, 1, …; acc starts at 0.
 *
 * With f32 activations s sums the block in order of k, a rounded product
 * then a rounded sum, and acc is the same fma. main's step 12 defines
 * another order for Q8_0 (each block a chain of 32 fma, 16 partial sums and
 * a tree), so that a CPU and a GPU agree; this line has no GPU, and its
 * bf16 order lets one VDPBF16PS do 32 products of a block.
 *
 * The vector path holds 16 outputs per register (lane i: row i of a panel
 * of Q8_0_P16): per block, the 16 rows' scales (one load, f16 → f32) and,
 * per pair, their 32 values (one 32-byte load, int8 → f32 → bf16, exact),
 * then one VDPBF16PS per row of x; after the block one fma per row. Each
 * output is the chain above, so the bits of ops_q8_dot.
 */
#include "ops/check.h"
#include "ops/ops.h"
#include "ops/par.h"
#include "ops/q8_0.h"
#include "ops/simd.h"

#include <math.h>

/* ---- the reference ---------------------------------------------------------- */

float ops_q8_dot(const ath_tensor *x, int64_t r, const ath_tensor *w, int64_t m)
{
    const int64_t K = w->shape[1], nb = K / ATH_Q8_0_BLOCK;
    float acc = 0.0f;
    if (x->dtype == ATH_DTYPE_BF16) {
        const uint16_t *xr = (const uint16_t *)x->data + r * K;
        for (int64_t b = 0; b < nb; b++) {
            float s = 0.0f;
            for (int64_t k = b * ATH_Q8_0_BLOCK; k < (b + 1) * ATH_Q8_0_BLOCK; k += 2)
                s = ops_dp_pair(s, xr[k + 1], ath_f32_to_bf16((float)ops_q8_value(w, m, k + 1)), xr[k],
                                ath_f32_to_bf16((float)ops_q8_value(w, m, k)));
            acc = fmaf(ops_q8_scale(w, m, b), s, acc);
        }
        return acc;
    }
    for (int64_t b = 0; b < nb; b++) {
        float s = 0.0f;
        for (int64_t k = b * ATH_Q8_0_BLOCK; k < (b + 1) * ATH_Q8_0_BLOCK; k++)
            s += ld(x, r * K + k) * (float)ops_q8_value(w, m, k);
        acc = fmaf(ops_q8_scale(w, m, b), s, acc);
    }
    return acc;
}

static void rows_scalar(const ath_tensor *x, int64_t r0, int64_t r1, const ath_tensor *w, int64_t m0, int64_t m1,
                        const ath_tensor *out)
{
    const int64_t M = w->shape[0];
    for (int64_t m = m0; m < m1; m++)
        for (int64_t r = r0; r < r1; r++)
            st(out, r * M + m, ops_q8_dot(x, r, w, m));
}

/* ---- the vector path ------------------------------------------------------------ */

#ifdef OPS_HAVE_AVX512
enum { QR = 12 };   /* rows of x per pass over a panel: 2 QR accumulators in registers */

/* Rows x[0 .. R − 1] (row stride K) against one panel: out rows orow …,
 * outputs m0 … m0 + 15. next: the panel after it, fetched a block's share
 * per block, or NULL. */
__attribute__((target("avx512f,avx512bf16"), always_inline))
static inline void panel_rows(const uint16_t *x, int64_t K, const int R, const uint8_t *pw, const uint8_t *next,
                              const ath_tensor *out, int64_t orow, int64_t M, int64_t m0)
{
    const int64_t nb = K / ATH_Q8_0_BLOCK;
    __m512 acc[QR];
#pragma GCC unroll 12
    for (int r = 0; r < R; r++)
        acc[r] = _mm512_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *blk = pw + b * OPS_Q8_PBLOCK;
        if (next)
            for (int l = 0; l < OPS_Q8_PBLOCK; l += 64)
                _mm_prefetch((const char *)next + b * OPS_Q8_PBLOCK + l, _MM_HINT_T1);
        const __m512 d = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)blk));
        const uint16_t *xb = x + b * ATH_Q8_0_BLOCK;
        __m512 s[QR];
#pragma GCC unroll 12
        for (int r = 0; r < R; r++)
            s[r] = _mm512_setzero_ps();
#pragma GCC unroll 16
        for (int p = 0; p < 16; p++) {
            const __m512 lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(blk + 32 + 32 * p))));
            const __m512 hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(blk + 48 + 32 * p))));
            const __m512bh wv = _mm512_cvtne2ps_pbh(hi, lo);
#pragma GCC unroll 12
            for (int r = 0; r < R; r++) {
                uint32_t xq;
                memcpy(&xq, xb + r * K + 2 * p, sizeof xq);
                s[r] = _mm512_dpbf16_ps(s[r], wv, (__m512bh)_mm512_set1_epi32((int)xq));
            }
        }
#pragma GCC unroll 12
        for (int r = 0; r < R; r++)
            acc[r] = _mm512_fmadd_ps(s[r], d, acc[r]);
    }
#pragma GCC unroll 12
    for (int r = 0; r < R; r++)
        ops_store16(out, (orow + r) * M + m0, acc[r]);
}

/* panel_rows with R a constant, so that its accumulators stay in registers. */
__attribute__((target("avx512f,avx512bf16")))
static void panel_any(const uint16_t *x, int64_t K, int R, const uint8_t *pw, const uint8_t *next, const ath_tensor *out,
                      int64_t orow, int64_t M, int64_t m0)
{
    switch (R) {
#define PANEL_CASE(n) \
    case n: panel_rows(x, K, n, pw, next, out, orow, M, m0); break;
    PANEL_CASE(1) PANEL_CASE(2) PANEL_CASE(3) PANEL_CASE(4) PANEL_CASE(5) PANEL_CASE(6)
    PANEL_CASE(7) PANEL_CASE(8) PANEL_CASE(9) PANEL_CASE(10) PANEL_CASE(11) PANEL_CASE(12)
#undef PANEL_CASE
    default: break;
    }
}

static void rows_vector(const ath_tensor *x, int64_t r0, int64_t r1, const ath_tensor *w, int64_t p0, int64_t p1,
                        const ath_tensor *out)
{
    const int64_t M = w->shape[0], K = w->shape[1];
    const size_t pbytes = (size_t)(K / ATH_Q8_0_BLOCK) * OPS_Q8_PBLOCK;
    const uint8_t *wd = w->data;
    const uint16_t *xd = x->data;
    for (int64_t p = p0; p < p1; p++) {
        const uint8_t *pw = wd + (size_t)p * pbytes, *next = p + 1 < p1 ? pw + pbytes : NULL;
        for (int64_t r = r0; r < r1; r += QR) {
            const int R = r1 - r < QR ? (int)(r1 - r) : QR;
            panel_any(xd + r * K, K, R, pw, r == r0 ? next : NULL, out, r, M, p * ATH_Q8_0_PANEL);
        }
    }
}
#endif

bool ops_q8_vector(const ath_tensor *x, const ath_tensor *w)
{
#ifdef OPS_HAVE_AVX512
    return w->dtype == ATH_DTYPE_Q8_0_P16 && x->dtype == ATH_DTYPE_BF16 && ops_avx512_bf16();
#else
    (void)x, (void)w;
    return false;
#endif
}

void ops_q8_rows(const ath_tensor *x, int64_t r0, int64_t r1, const ath_tensor *w, int64_t p0, int64_t p1,
                 const ath_tensor *out)
{
#ifdef OPS_HAVE_AVX512
    if (ops_q8_vector(x, w)) {
        rows_vector(x, r0, r1, w, p0, p1, out);
        return;
    }
#endif
    const int64_t M = w->shape[0], m1 = p1 * ATH_Q8_0_PANEL < M ? p1 * ATH_Q8_0_PANEL : M;
    rows_scalar(x, r0, r1, w, p0 * ATH_Q8_0_PANEL, m1, out);
}

/* ---- quantizing ------------------------------------------------------------------ */

typedef struct {
    const ath_tensor *src, *dst;
} quant_job;

/* GGML's quantize_row_q8_0_ref, value for value: d = amax / 127, stored as
 * f16 (rounded to nearest even); q = roundf(x · (1 / d)) with the f32 d,
 * 0 for a block of zeros. A GGUF Q8_0 written by llama.cpp from the same
 * values holds the same bytes. */
static void quant_rows(const void *ctx, int64_t r0, int64_t r1)
{
    const quant_job *j = ctx;
    const ath_tensor *src = j->src, *dst = j->dst;
    const int64_t K = src->shape[1], nb = K / ATH_Q8_0_BLOCK;
    uint8_t *out = dst->data;
    for (int64_t m = r0; m < r1; m++)
        for (int64_t b = 0; b < nb; b++) {
            float v[ATH_Q8_0_BLOCK], amax = 0.0f;
            for (int i = 0; i < ATH_Q8_0_BLOCK; i++) {
                v[i] = ld(src, m * K + b * ATH_Q8_0_BLOCK + i);
                amax = fmaxf(amax, fabsf(v[i]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            const uint16_t h = ath_f32_to_f16(d);
            uint8_t *sc = out + ops_q8_scale_off(dst->dtype, K, m, b);
            sc[0] = (uint8_t)(h & 0xff);
            sc[1] = (uint8_t)(h >> 8);
            for (int i = 0; i < ATH_Q8_0_BLOCK; i++)
                out[ops_q8_value_off(dst->dtype, K, m, b * ATH_Q8_0_BLOCK + i)] = (uint8_t)(int8_t)roundf(v[i] * id);
        }
}

ath_status ath_q8_0_quantize(const ath_tensor *src, ath_tensor *dst, ath_pool *pool)
{
    static const char op[] = "q8_0_quantize";
    ATH_CHECK(ops_float(src, op, "src"));
    if (!dst || !dst->data || !ath_dtype_is_quant(dst->dtype) || !ath_tensor_is_contiguous(dst))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "dst: a contiguous Q8_0 or Q8_0_P16 tensor");
    if (src->ndim != 2 || !ath_tensor_same_shape(src, dst))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "src and dst [M, K] of the same shape");
    const quant_job j = {.src = src, .dst = dst};
    ops_par_rows(pool, src->shape[0], (double)src->shape[0] * (double)src->shape[1] * 4.0, quant_rows, &j);
    return ATH_OK;
}
