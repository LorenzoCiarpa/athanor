/* mxfp4.h: MXFP4 weights against e4m3 activations, the canonical order of
 * their dot product and the experts' activation (step 19). Private to
 * src/ops/: C files and .cu files include it, and both compile the same
 * expressions, as q8_0.h's.
 *
 * Weights (core/tensor.h, ATH_DTYPE_MXFP4). A nibble is a sign (bit 3) and a
 * magnitude in {0, 0.5, 1, 1.5, 2, 3, 4, 6}: 0.5 w with w an integer in
 * {0, 1, 2, 3, 4, 6, 8, 12}. 32 columns share s_w = 2^(e - 127), e a byte
 * (e = 0 gives 0: the block of a zeroed row).
 *
 * Activations. The model was trained with the input of these products in
 * e4m3, blocks of 32 sharing a power of two (docs/contract/mistral5-nano.md,
 * Number formats), so the quantization belongs to the product. For a block
 * with largest magnitude A:
 *
 *   s_a = 2^ceil(log2(A / 448))         the smallest that does not overflow
 *   a_i = x_i / s_a rounded to e4m3     to nearest, ties to even
 *
 * An e4m3 value is an integer multiple of 2^-9 below 2^18: a_i is kept as
 * that integer. s_a is at least 2^-100 (smaller blocks lose digits that no
 * activation has), and a block with an infinity or a NaN gives NaN.
 *
 * The canonical dot product (invariant 7 for these experts):
 *
 *   S_b    = Σ a_i w_i over the 32 elements of block b      int32: exact in
 *            any order, |S_b| <= 32 · 229376 · 12 < 2^27
 *   d_b    = (s_a 2^-10) s_w                                a power of two
 *   P[j]   = 0 for j = 0 … 15; for b = 0, 1, …: P[b mod 16] =
 *            fma((float)S_b, d_b, P[b mod 16])
 *   result = ath_q8_0_tree(P)
 *
 * Only the conversion of S_b (to nearest) and the sums between blocks round,
 * in one order everywhere: the reference (mxfp4.c), AVX-512 (mxfp4.c) and
 * the GPU (cuda/mxfp4.cu) give the same bits.
 */
#ifndef ATH_OPS_MXFP4_H
#define ATH_OPS_MXFP4_H

#include "ops/q8_0.h"

#include <stdbool.h>
#include <stddef.h>

#define ATH_FP4_LANES ATH_Q8_0_LANES
#define ATH_MXFP4_MAX_K 8192   /* columns the GPU's kernels take: a row of activations in shared memory */

/* A nibble's value in halves: -12 … 12. */
static inline ATH_HD int32_t ath_fp4_val(uint32_t nibble)
{
    const int32_t m = (int32_t)(0xc8643210u >> (4u * (nibble & 7u)) & 15u);
    const int32_t s = -(int32_t)(nibble >> 3 & 1u);
    return (m ^ s) - s;
}

static inline ATH_HD float ath_fp4_bits(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

/* s_w from its byte: 2^(e - 127), 0 for e = 0. */
static inline ATH_HD float ath_fp4_scale(uint8_t e)
{
    return ath_fp4_bits((uint32_t)e << 23);
}

/* The exponent of s_a from the bits of the block's largest magnitude
 * (finite, not zero): A = m 2^k with 1 <= m < 2, 448 = 1.75 · 2^8. */
static inline ATH_HD int32_t ath_fp4_exp(uint32_t amax)
{
    const int32_t e = (int32_t)(amax >> 23) - 127 - 8 + ((amax & 0x7fffffu) > 0x600000u);
    return e < -100 ? -100 : e;
}

/* A block's activation scale as the products use it, s_a 2^-10, and the
 * factor 2^9 / s_a that turns an activation into units of 2^-9 s_a. A block
 * of zeros gives 0 and 0; an infinity or a NaN gives NaN and 0. */
typedef struct {
    float d, inv;
} ath_fp4_sa;

static inline ATH_HD ath_fp4_sa ath_fp4_block(uint32_t amax)
{
    ath_fp4_sa s = {0.0f, 0.0f};
    if (amax >= 0x7f800000u) {
        s.d = ath_fp4_bits(0x7fc00000u);
    } else if (amax != 0) {
        const int32_t e = ath_fp4_exp(amax);
        s.d = ath_fp4_bits((uint32_t)(e - 10 + 127) << 23);
        s.inv = ath_fp4_bits((uint32_t)(9 - e + 127) << 23);
    }
    return s;
}

/* a_i of one activation: |v| = |x| 2^9 / s_a <= 229376 rounded to 4
 * significant bits, and below 16 to an integer (e4m3's subnormals and its
 * first binade), ties to even. inv = 0 (zeros, not finite) gives 0. */
static inline ATH_HD int32_t ath_fp4_act(float x, float inv)
{
    if (inv == 0.0f)
        return 0;
    const float v = fabsf(x) * inv;
    float r;
    if (v < 16.0f) {
        r = rintf(v);
    } else {
        uint32_t u;
        memcpy(&u, &v, sizeof u);
        u += 0x7ffffu + (u >> 20 & 1u);
        r = ath_fp4_bits(u & 0xfff00000u);
    }
    return x < 0.0f ? -(int32_t)r : (int32_t)r;
}

/* The activation of the FFNs and experts of Mistral 5: relu(16 tanh(x / 16))
 * squared, with a canonical tanh (IEEE operations only, as ath_q8_expf): for
 * y = x / 8 = n ln 2 + r, m = e^y - 1 = 2^n (e^r - 1) + (2^n - 1), and
 * tanh(x / 16) = m / (m + 2). e^r - 1 is the Taylor polynomial of degree 8
 * without its 1, so small x keep their digits. From y = 20 on tanh is 1 in
 * f32. NaN gives NaN. */
#define ATH_RELU2_LIMIT 16.0f

static inline ATH_HD float ath_relu2_tanh(float x)
{
    if (x != x)
        return x;
    if (x <= 0.0f)
        return 0.0f;
    float y = x * 0.125f;
    y = y > 20.0f ? 20.0f : y;
    const float n = floorf(fmaf(y, 1.44269502e+00f, 0.5f));
    float r = fmaf(n, -6.93145752e-01f, y);
    r = fmaf(n, -1.42860677e-06f, r);
    float p = 2.48015876e-05f;                 /* 1/40320 */
    p = fmaf(p, r, 1.98412701e-04f);
    p = fmaf(p, r, 1.38888892e-03f);
    p = fmaf(p, r, 8.33333377e-03f);
    p = fmaf(p, r, 4.16666679e-02f);
    p = fmaf(p, r, 1.66666672e-01f);
    p = fmaf(p, r, 5.00000000e-01f);
    p = fmaf(p, r, 1.0f);
    p = p * r;                                 /* e^r - 1 */
    const float s = ath_fp4_bits((uint32_t)((int32_t)n + 127) << 23);
    const float m = fmaf(s, p, s - 1.0f);
    const float c = ATH_RELU2_LIMIT * (m / (m + 2.0f));
    return c * c;
}

/* ---- the CPU's rows (mxfp4.c) ---- */

#ifndef __CUDACC__
/* Bytes of a row of K activations prepared for ath_fp4_dot (a multiple of
 * 64; the memory must be 64-byte aligned). */
size_t ath_fp4_act_bytes(int64_t K);
/* x [K] quantized, in the layout the dot product reads. */
void   ath_fp4_prepare(const float *x, int64_t K, void *act);
/* Block b alone (x its 32 values): blocks are quantized independently, so
 * threads can each write their own (2026-12-23: the CPU's experts quantize
 * h as they compute it). simd as ath_fp4_dot's. */
void   ath_fp4_prepare_block(const float *x, int64_t K, int64_t b, void *act, bool simd);
/* One canonical dot product: w a row's K / 2 bytes, s its K / 32 scales. */
float  ath_fp4_dot(const uint8_t *w, const uint8_t *s, const void *act, int64_t K, bool simd);
/* Whether this CPU has what the fast path needs (and ATH_CPU_NO_AVX512 is
 * not set: the tests compare both). */
bool   ath_fp4_simd(void);
#endif

#endif /* ATH_OPS_MXFP4_H */
