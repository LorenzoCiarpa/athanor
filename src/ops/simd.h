/* simd.h: what the vector paths of src/ops/ share. Private to src/ops/.
 *
 * - ops_avx512(), ops_avx512_bf16(), ops_fma(): whether the CPU has
 *   AVX-512, AVX-512 with the bf16 dot product, a fused multiply-add, asked
 *   once (ATH_NO_AVX512=1 turns the first two off).
 * - ops_expf(): exp(x) in fp32 with the same bits on every machine, and
 *   ops_expf16(), the same function on 16 lanes (step C2).
 * - ops_load16() and ops_store16(): 16 consecutive elements of an f32 or
 *   bf16 tensor as fp32 lanes, read exactly and written with
 *   ath_store_f32's rounding; ops_transpose16(), a 16 × 16 transpose of
 *   32-bit values in registers.
 *
 * ops_expf is glibc's expf (sysdeps/ieee754/flt-32/e_expf.c, by Szabolcs
 * Nagy) as the x86-64 libm runs it on a CPU with FMA (its __expf_fma
 * variant): the same table of 2^(i/32), polynomial and special cases, and a
 * fused multiply-add exactly where that build fuses one. In double
 * precision, with x = k/32 · ln 2 + r:
 *
 *   kd = fma(x, 32/ln2, 1.5·2^52)       k rounded to nearest, in the low bits
 *   r  = fma(32/ln2, x, −(kd − 1.5·2^52))
 *   s  = 2^(k/32)                        table entry plus k in the exponent
 *   y  = fma(fma(r, C0, C1), r², fma(r, C2, 1)) · s,  rounded to fp32
 *
 * |x| >= 88 and NaN take glibc's special cases. Every op of the main path is
 * a correctly rounded IEEE operation, so the result does not depend on the
 * machine or on the vector width; the scalar version uses the hardware
 * fused multiply-add when the CPU has one and C's fma() otherwise, which
 * gives the same bits. The references use ops_expf instead of libm's expf,
 * which on this project's development machine (glibc 2.43, Zen 5) gives
 * the same bits for all 2^32 inputs: checked exhaustively on 2026-12-17
 * (tests/test_ops.c checks a sample and the special cases).
 */
#ifndef ATH_OPS_SIMD_H
#define ATH_OPS_SIMD_H

#include "core/tensor.h"

#include <stdint.h>
#include <string.h>

bool  ops_avx512(void);
bool  ops_avx512_bf16(void);
bool  ops_fma(void);
float ops_expf(float x);

/* The order of the CPU's bf16 dot product, VDPBF16PS (step C2; matmul.c
 * explains it): ops_dp_step is one step of one lane, acc + a·b with the
 * product exact, rounded once, values below 2^-126 (the inputs and the
 * result) flushed to zero; ops_dp_pair two steps, the odd pair (a1, b1)
 * first, given as bf16 bits; ops_dot_pairs the dot product of two bf16 rows
 * of K values in pairs (k, k + 1), the last pair (K − 1, zero) for K odd.
 * The same bits as the instruction on any CPU. */
float ops_dp_step(float acc, float a, float b);
float ops_dp_pair(float acc, uint16_t a1, uint16_t b1, uint16_t a0, uint16_t b0);
float ops_dot_pairs(const uint16_t *x, const uint16_t *w, int64_t K);

/* The constants of glibc's __exp2f_data: 2^(i/32) minus i in the exponent
 * field, 32/ln 2, the shift that rounds to an integer, the polynomial. */
static const uint64_t ops_exp2f_tab[32] = {
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
};
#define OPS_EXPF_INVLN2N 0x1.71547652b82fep+5
#define OPS_EXPF_SHIFT   0x1.8p+52
#define OPS_EXPF_C0      0x1.c6af84b912394p-20
#define OPS_EXPF_C1      0x1.ebfce50fac4f3p-13
#define OPS_EXPF_C2      0x1.62e42ff0c52d6p-6

/* top 12 bits of |x| at or above those of 88.0f: glibc's special path */
#define OPS_EXPF_SPECIAL 0x42b

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define OPS_HAVE_AVX512 1

/* 8 lanes of the main path, x converted to double. */
__attribute__((target("avx512f"), always_inline))
static inline __m256 ops_expf8_main(__m512d xd)
{
    const __m512d invln2n = _mm512_set1_pd(OPS_EXPF_INVLN2N), shift = _mm512_set1_pd(OPS_EXPF_SHIFT);
    const __m512d kds = _mm512_fmadd_pd(xd, invln2n, shift);
    const __m512i ki = _mm512_castpd_si512(kds);
    const __m512d kd = _mm512_sub_pd(kds, shift);
    const __m512d r = _mm512_fmsub_pd(invln2n, xd, kd);
    const __m512i idx = _mm512_and_si512(ki, _mm512_set1_epi64(31));
    const __m512i t0 = _mm512_loadu_si512(ops_exp2f_tab), t1 = _mm512_loadu_si512(ops_exp2f_tab + 8);
    const __m512i t2 = _mm512_loadu_si512(ops_exp2f_tab + 16), t3 = _mm512_loadu_si512(ops_exp2f_tab + 24);
    const __mmask8 high = _mm512_test_epi64_mask(idx, _mm512_set1_epi64(16));
    __m512i t = _mm512_mask_blend_epi64(high, _mm512_permutex2var_epi64(t0, idx, t1),
                                        _mm512_permutex2var_epi64(t2, idx, t3));
    t = _mm512_add_epi64(t, _mm512_slli_epi64(ki, 47));
    const __m512d s = _mm512_castsi512_pd(t);
    const __m512d z = _mm512_fmadd_pd(r, _mm512_set1_pd(OPS_EXPF_C0), _mm512_set1_pd(OPS_EXPF_C1));
    const __m512d r2 = _mm512_mul_pd(r, r);
    __m512d y = _mm512_fmadd_pd(r, _mm512_set1_pd(OPS_EXPF_C2), _mm512_set1_pd(1.0));
    y = _mm512_fmadd_pd(z, r2, y);
    return _mm512_cvtpd_ps(_mm512_mul_pd(y, s));
}

/* ops_expf on 16 lanes: the same bits as 16 calls. */
__attribute__((target("avx512f"), always_inline))
static inline __m512 ops_expf16(__m512 x)
{
    const __m256 lo = _mm512_castps512_ps256(x);
    const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(x), 1));
    __m512 y = _mm512_castpd_ps(_mm512_insertf64x4(
        _mm512_castpd256_pd512(_mm256_castps_pd(ops_expf8_main(_mm512_cvtps_pd(lo)))),
        _mm256_castps_pd(ops_expf8_main(_mm512_cvtps_pd(hi))), 1));
    const __m512i top = _mm512_and_si512(_mm512_srli_epi32(_mm512_castps_si512(x), 20), _mm512_set1_epi32(0x7ff));
    const __mmask16 special = _mm512_cmpge_epi32_mask(top, _mm512_set1_epi32(OPS_EXPF_SPECIAL));
    if (special) {   /* rare: |x| >= 88 or NaN, lane by lane */
        _Alignas(64) float xs[16], ys[16];
        _mm512_store_ps(xs, x);
        _mm512_store_ps(ys, y);
        for (int l = 0; l < 16; l++)
            if (special >> l & 1)
                ys[l] = ops_expf(xs[l]);
        y = _mm512_load_ps(ys);
    }
    return y;
}

/* r[0 .. 15] transposed in place: lane c of r[i] becomes lane i of r[c]. It
 * moves 32-bit values, so it transposes pairs of bf16 as well as fp32. */
__attribute__((target("avx512f"), always_inline))
static inline void ops_transpose16(__m512 *r)
{
    __m512 t[16];
    for (int i = 0; i < 16; i += 2) {   /* within each 128-bit lane: a0 b0 a1 b1, a2 b2 a3 b3 */
        t[i] = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }
    for (int q = 0; q < 4; q++) {       /* r[4q + c]: rows 4q .. 4q + 3 of columns c, 4 + c, 8 + c, 12 + c */
        r[4 * q + 0] = _mm512_shuffle_ps(t[4 * q + 0], t[4 * q + 2], 0x44);
        r[4 * q + 1] = _mm512_shuffle_ps(t[4 * q + 0], t[4 * q + 2], 0xee);
        r[4 * q + 2] = _mm512_shuffle_ps(t[4 * q + 1], t[4 * q + 3], 0x44);
        r[4 * q + 3] = _mm512_shuffle_ps(t[4 * q + 1], t[4 * q + 3], 0xee);
    }
    for (int c = 0; c < 4; c++) {       /* the four row groups of column c, 4 + c, 8 + c, 12 + c */
        const __m512 a = _mm512_shuffle_f32x4(r[c], r[4 + c], 0x88), b = _mm512_shuffle_f32x4(r[c], r[4 + c], 0xdd);
        const __m512 e = _mm512_shuffle_f32x4(r[8 + c], r[12 + c], 0x88);
        const __m512 f = _mm512_shuffle_f32x4(r[8 + c], r[12 + c], 0xdd);
        t[c] = _mm512_shuffle_f32x4(a, e, 0x88);
        t[8 + c] = _mm512_shuffle_f32x4(a, e, 0xdd);
        t[4 + c] = _mm512_shuffle_f32x4(b, f, 0x88);
        t[12 + c] = _mm512_shuffle_f32x4(b, f, 0xdd);
    }
    for (int i = 0; i < 16; i++)
        r[i] = t[i];
}

/* Elements i .. i + 15 of t (f32 or bf16) as fp32. */
__attribute__((target("avx512f"), always_inline))
static inline __m512 ops_load16(const ath_tensor *t, int64_t i)
{
    if (t->dtype == ATH_DTYPE_BF16)
        return _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)((const uint16_t *)t->data + i))), 16));
    return _mm512_loadu_ps((const float *)t->data + i);
}

/* v rounded to bf16 and back, as ath_round_to(ATH_DTYPE_BF16, v): the
 * bf16 value in the high 16 bits of each lane, the low ones zero. */
__attribute__((target("avx512f"), always_inline))
static inline __m512 ops_round_bf16(__m512 v)
{
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i r = _mm512_add_epi32(u, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff)));
    r = _mm512_and_si512(r, _mm512_set1_epi32((int)0xffff0000u));
    const __mmask16 nan = _mm512_cmpgt_epu32_mask(_mm512_and_si512(u, _mm512_set1_epi32(0x7fffffff)),
                                                  _mm512_set1_epi32(0x7f800000));
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(r, nan, _mm512_set1_epi32(0x7fc00000)));
}

/* 16 fp32 values to bf16 at dst, as ath_f32_to_bf16 rounds them: to
 * nearest, ties to even, every NaN to 0x7fc0. */
__attribute__((target("avx512f"), always_inline))
static inline void ops_store_bf16(uint16_t *dst, __m512 v)
{
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i r = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff))), 16);
    const __mmask16 nan = _mm512_cmpgt_epu32_mask(_mm512_and_si512(u, _mm512_set1_epi32(0x7fffffff)),
                                                  _mm512_set1_epi32(0x7f800000));
    r = _mm512_mask_mov_epi32(r, nan, _mm512_set1_epi32(0x7fc0));
    _mm256_storeu_si256((__m256i *)dst, _mm512_cvtepi32_epi16(r));
}

/* Elements i .. i + 15 of t (f32 or bf16) set to v, rounded as ath_store_f32 rounds. */
__attribute__((target("avx512f"), always_inline))
static inline void ops_store16(const ath_tensor *t, int64_t i, __m512 v)
{
    if (t->dtype == ATH_DTYPE_BF16)
        ops_store_bf16((uint16_t *)t->data + i, v);
    else
        _mm512_storeu_ps((float *)t->data + i, v);
}
#endif

#endif /* ATH_OPS_SIMD_H */
