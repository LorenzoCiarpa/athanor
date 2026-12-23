/* mxfp4.c: the canonical MXFP4 dot product on the CPU (step 19). See
 * mxfp4.h for the order of operations; matmul.c has the reference, one
 * activation at a time, that this file is tested against bit for bit.
 *
 * A row of activations is quantized once and read by every row of weights,
 * so it is kept in the form the product wants: per 64 elements the three
 * bytes of |a| in three runs of 64 bytes and, in a fourth, 0x08 where a is
 * negative; after all of them one float s_a 2^-10 per block. With AVX-512
 * VNNI 64 products are then one byte shuffle and three dot products: the
 * sign of a flips the sign bit of the weight's nibble, a table of 16 bytes
 * turns nibbles into the integers -12 … 12, and vpdpbusd multiplies them by
 * each byte of |a| and adds groups of four in int32. The three sums are
 * combined with shifts, and eight registers (16 blocks) reduce to one that
 * holds the 16 block sums S_b, one per lane, which is the canonical P.
 *
 * The quantization (2026-12-23) takes 16 activations at a time with AVX-512
 * too: both roundings of ath_fp4_act on every lane, the one for its
 * magnitude kept, the same bytes as one lane at a time (the tests compare
 * them). A block depends on its own 32 values only, so ath_fp4_prepare_block
 * lets threads quantize the blocks they computed.
 */
#include "ops/mxfp4.h"

#include <stdbool.h>
#include <stdlib.h>

#if defined(__x86_64__)
#include <immintrin.h>
#define HAVE_X86 1
#endif

#define CHUNK 64                /* elements per group of four byte planes */

static int64_t chunks(int64_t K)
{
    return (K + CHUNK - 1) / CHUNK;
}

size_t ath_fp4_act_bytes(int64_t K)
{
    const size_t n = (size_t)chunks(K) * 4 * CHUNK + (size_t)(K / 32) * sizeof(float);
    return (n + 63) / 64 * 64;
}

/* One block's 32 activations x into its place p in the planes, its scale to *d. */
static void block_scalar(const float *x, uint8_t *p, float *d)
{
    uint32_t amax = 0;
    for (int i = 0; i < 32; i++) {
        uint32_t u;
        memcpy(&u, &x[i], sizeof u);
        u &= 0x7fffffffu;
        amax = u > amax ? u : amax;
    }
    const ath_fp4_sa sa = ath_fp4_block(amax);
    *d = sa.d;
    for (int i = 0; i < 32; i++) {
        const int32_t a = ath_fp4_act(x[i], sa.inv);
        const uint32_t m = (uint32_t)(a < 0 ? -a : a);
        p[i] = (uint8_t)m;
        p[CHUNK + i] = (uint8_t)(m >> 8);
        p[2 * CHUNK + i] = (uint8_t)(m >> 16);
        p[3 * CHUNK + i] = a < 0 ? 8 : 0;
    }
}

static float dot_scalar(const uint8_t *w, const uint8_t *s, const uint8_t *planes, const float *da, int64_t K)
{
    float P[ATH_FP4_LANES] = {0};
    for (int64_t b = 0; b < K / 32; b++) {
        const uint8_t *p = planes + b / 2 * 4 * CHUNK + b % 2 * 32;
        int32_t S = 0;
        for (int i = 0; i < 32; i++) {
            const uint32_t nib = (uint32_t)w[16 * b + i / 2] >> (4 * (i & 1)) & 15u;
            const int32_t m = p[i] | p[CHUNK + i] << 8 | p[2 * CHUNK + i] << 16;
            S += m * ath_fp4_val(nib ^ p[3 * CHUNK + i]);
        }
        P[b % ATH_FP4_LANES] = fmaf((float)S, da[b] * ath_fp4_scale(s[b]), P[b % ATH_FP4_LANES]);
    }
    return ath_q8_0_tree(P);
}

#ifdef HAVE_X86
#define AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))

/* The 16 partial sums (4 elements each) of 64 products. */
AVX512 static inline __m512i products(const uint8_t *w, const uint8_t *p)
{
    const __m512i values = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m512i two = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)w));
    const __m512i nib = _mm512_and_si512(_mm512_or_si512(two, _mm512_slli_epi16(two, 4)), _mm512_set1_epi8(15));
    const __m512i v = _mm512_shuffle_epi8(values, _mm512_xor_si512(nib, _mm512_load_si512(p + 3 * CHUNK)));
    const __m512i z = _mm512_setzero_si512();
    const __m512i s0 = _mm512_dpbusd_epi32(z, _mm512_load_si512(p), v);
    const __m512i s1 = _mm512_dpbusd_epi32(z, _mm512_load_si512(p + CHUNK), v);
    const __m512i s2 = _mm512_dpbusd_epi32(z, _mm512_load_si512(p + 2 * CHUNK), v);
    return _mm512_add_epi32(s0, _mm512_slli_epi32(_mm512_add_epi32(s1, _mm512_slli_epi32(s2, 8)), 8));
}

/* Four registers of partial sums to one: 128-bit lane l of the result has
 * lane l's total of each of the four. */
AVX512 static inline __m512i add4(const __m512i r[4])
{
    const __m512i a = _mm512_add_epi32(_mm512_unpacklo_epi32(r[0], r[1]), _mm512_unpackhi_epi32(r[0], r[1]));
    const __m512i b = _mm512_add_epi32(_mm512_unpacklo_epi32(r[2], r[3]), _mm512_unpackhi_epi32(r[2], r[3]));
    return _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
}

/* The same, 16 activations at a time: both roundings of ath_fp4_act on
 * every lane, the one for its magnitude kept. */
AVX512 static void block_avx512(const float *x, uint8_t *p, float *d)
{
    const __m512i mag = _mm512_set1_epi32(0x7fffffff);
    const __m512 x0 = _mm512_loadu_ps(x), x1 = _mm512_loadu_ps(x + 16);
    const __m512i u0 = _mm512_and_si512(_mm512_castps_si512(x0), mag), u1 = _mm512_and_si512(_mm512_castps_si512(x1), mag);
    const ath_fp4_sa sa = ath_fp4_block(_mm512_reduce_max_epu32(_mm512_max_epu32(u0, u1)));
    *d = sa.d;
    if (sa.inv == 0.0f) {                       /* zeros, or not finite */
        for (int q = 0; q < 4; q++)
            memset(p + q * CHUNK, 0, 32);
        return;
    }
    const __m512 inv = _mm512_set1_ps(sa.inv), sixteen = _mm512_set1_ps(16.0f);
    for (int h = 0; h < 2; h++) {
        const __m512 xv = h ? x1 : x0;
        const __m512 v = _mm512_mul_ps(_mm512_castsi512_ps(h ? u1 : u0), inv);
        const __m512 low = _mm512_roundscale_ps(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512i ub = _mm512_castps_si512(v);
        ub = _mm512_add_epi32(ub, _mm512_add_epi32(_mm512_set1_epi32(0x7ffff),
                                                   _mm512_and_si512(_mm512_srli_epi32(ub, 20), _mm512_set1_epi32(1))));
        ub = _mm512_and_si512(ub, _mm512_set1_epi32((int)0xfff00000u));
        const __m512 r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(v, sixteen, _CMP_LT_OQ), _mm512_castsi512_ps(ub), low);
        const __m512i m = _mm512_cvttps_epi32(r);
        const __mmask16 neg = _mm512_cmp_ps_mask(xv, _mm512_setzero_ps(), _CMP_LT_OQ) & _mm512_test_epi32_mask(m, m);
        _mm_storeu_si128((__m128i *)(p + 16 * h), _mm512_cvtepi32_epi8(m));
        _mm_storeu_si128((__m128i *)(p + CHUNK + 16 * h), _mm512_cvtepi32_epi8(_mm512_srli_epi32(m, 8)));
        _mm_storeu_si128((__m128i *)(p + 2 * CHUNK + 16 * h), _mm512_cvtepi32_epi8(_mm512_srli_epi32(m, 16)));
        _mm_storeu_si128((__m128i *)(p + 3 * CHUNK + 16 * h),
                         _mm512_cvtepi32_epi8(_mm512_maskz_mov_epi32(neg, _mm512_set1_epi32(8))));
    }
}

AVX512 static float dot_avx512(const uint8_t *w, const uint8_t *s, const uint8_t *planes, const float *da, int64_t K)
{
    const __m512i order = _mm512_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);
    const int64_t nb = K / 32;
    __m512 P = _mm512_setzero_ps();
    for (int64_t b = 0; b < nb; b += 16) {
        const int64_t left = nb - b;
        const __mmask16 k = left >= 16 ? 0xffff : (__mmask16)((1u << left) - 1u);
        __m512i r[8];
        if (left >= 16) {
#pragma GCC unroll 8
            for (int c = 0; c < 8; c++)
                r[c] = products(w + 16 * b + 32 * c, planes + (b / 2 + c) * 4 * CHUNK);
        } else {
            for (int c = 0; c < 8; c++) {
                if (2 * c >= left) {
                    r[c] = _mm512_setzero_si512();
                } else if (2 * c + 1 == left) {            /* half a register: 16 bytes of weights */
                    uint8_t half[32] = {0};
                    memcpy(half, w + 16 * b + 32 * c, 16);
                    r[c] = products(half, planes + (b / 2 + c) * 4 * CHUNK);
                } else {
                    r[c] = products(w + 16 * b + 32 * c, planes + (b / 2 + c) * 4 * CHUNK);
                }
            }
        }
        /* register c has block 2 c in its lower half, 2 c + 1 in its upper */
        const __m512i u = add4(r), v = add4(r + 4);
        const __m512i S = _mm512_add_epi32(_mm512_shuffle_i32x4(u, v, 0x88), _mm512_shuffle_i32x4(u, v, 0xdd));
        const __m512i e = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(k, s + b));
        const __m512 d = _mm512_mul_ps(_mm512_maskz_loadu_ps(k, da + b), _mm512_castsi512_ps(_mm512_slli_epi32(e, 23)));
        P = _mm512_mask3_fmadd_ps(_mm512_cvtepi32_ps(_mm512_permutexvar_epi32(order, S)), d, P, k);
    }
    /* the canonical tree, as moe_cpu.c */
    P = _mm512_add_ps(P, _mm512_shuffle_f32x4(P, P, 0x4e));
    P = _mm512_add_ps(P, _mm512_shuffle_f32x4(P, P, 0xb1));
    P = _mm512_add_ps(P, _mm512_permute_ps(P, 0x4e));
    P = _mm512_add_ps(P, _mm512_permute_ps(P, 0xb1));
    return _mm512_cvtss_f32(P);
}
#endif

bool ath_fp4_simd(void)
{
#ifdef HAVE_X86
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("fma") && !getenv("ATH_CPU_NO_AVX512");
#else
    return false;
#endif
}

void ath_fp4_prepare_block(const float *x, int64_t K, int64_t b, void *act, bool simd)
{
    uint8_t *planes = act;
    float *da = (float *)(planes + chunks(K) * 4 * CHUNK);
    if (K % CHUNK && b == K / 32 - 1)           /* the last chunk's other half: zeros */
        memset(planes + (chunks(K) - 1) * 4 * CHUNK, 0, 4 * CHUNK);
    uint8_t *p = planes + b / 2 * 4 * CHUNK + b % 2 * 32;
#ifdef HAVE_X86
    if (simd) {
        block_avx512(x, p, da + b);
        return;
    }
#endif
    (void)simd;
    block_scalar(x, p, da + b);
}

void ath_fp4_prepare(const float *x, int64_t K, void *act)
{
    const bool simd = ath_fp4_simd();
    for (int64_t b = 0; b < K / 32; b++)
        ath_fp4_prepare_block(x + 32 * b, K, b, act, simd);
}

float ath_fp4_dot(const uint8_t *w, const uint8_t *s, const void *act, int64_t K, bool simd)
{
    const uint8_t *planes = act;
    const float *da = (const float *)(planes + chunks(K) * 4 * CHUNK);
#ifdef HAVE_X86
    if (simd)
        return dot_avx512(w, s, planes, da, K);
#endif
    (void)simd;
    return dot_scalar(w, s, planes, da, K);
}
