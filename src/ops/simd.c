/* simd.c: the CPU check and the scalar exp of the vector paths. See simd.h. */
#include "ops/simd.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>

#if defined(__x86_64__) && defined(__GNUC__)
/* 0: AVX-512, 1: FMA, 2: AVX-512 with BF16 and BW (every CPU with BF16 has BW;
 * the bf16 kernels use its 16-bit permutes, step C11), each asked once: the
 * same answer every time */
static bool cpu_has(int which)
{
    static atomic_int cache[3] = {-1, -1, -1};
    int a = atomic_load_explicit(&cache[which], memory_order_relaxed);
    if (a < 0) {
        const bool avx512 = __builtin_cpu_supports("avx512f") && !getenv("ATH_NO_AVX512");
        a = which == 0 ? avx512 : which == 1 ? __builtin_cpu_supports("fma")
                                             : avx512 && __builtin_cpu_supports("avx512bf16") &&
                                                   __builtin_cpu_supports("avx512bw");
        atomic_store_explicit(&cache[which], a, memory_order_relaxed);
    }
    return a;
}
#endif

bool ops_avx512(void)
{
#if defined(__x86_64__) && defined(__GNUC__)
    return cpu_has(0);
#else
    return false;
#endif
}

bool ops_avx512_bf16(void)
{
#if defined(__x86_64__) && defined(__GNUC__)
    return cpu_has(2);
#else
    return false;
#endif
}

bool ops_fma(void)
{
#if defined(__x86_64__) && defined(__GNUC__)
    return cpu_has(1);
#else
    return false;
#endif
}

static inline uint32_t bits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

/* glibc's special cases (|x| >= 88, infinities, NaN); false for the main path. */
static bool special(float x, float *y)
{
    const uint32_t u = bits(x), top = (u >> 20) & 0x7ff;
    if (top < OPS_EXPF_SPECIAL)
        return false;
    if (u == 0xff800000u)              /* −inf */
        *y = 0.0f;
    else if (top >= 0x7f8)             /* +inf, NaN */
        *y = x + x;
    else if (x > 0x1.62e42ep6f)        /* above log(2^128): overflow */
        *y = INFINITY;
    else if (x < -0x1.9fe368p6f)       /* below log(2^-150): underflow to 0 */
        *y = 0.0f;
    else if (x < -0x1.9d1d9ep6f)       /* below log(2^-149): the least subnormal */
        *y = 0x1p-149f;
    else
        return false;
    return true;
}

/* The main path; FMA is a fused multiply-add, in hardware or C's fma(). */
#define EXPF_MAIN(FMA)                                                                  \
    const double xd = (double)x;                                                        \
    const double kds = FMA(xd, OPS_EXPF_INVLN2N, OPS_EXPF_SHIFT);                       \
    uint64_t ki;                                                                        \
    memcpy(&ki, &kds, sizeof ki);                                                       \
    const double kd = kds - OPS_EXPF_SHIFT;                                             \
    const double r = FMA(OPS_EXPF_INVLN2N, xd, -kd);                                    \
    const uint64_t t = ops_exp2f_tab[ki % 32] + (ki << 47);                             \
    double s;                                                                           \
    memcpy(&s, &t, sizeof s);                                                           \
    const double z = FMA(r, OPS_EXPF_C0, OPS_EXPF_C1);                                  \
    const double r2 = r * r;                                                            \
    double y = FMA(r, OPS_EXPF_C2, 1.0);                                                \
    y = FMA(z, r2, y);                                                                  \
    return (float)(y * s);

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("fma")))
static float main_fma(float x)
{
    EXPF_MAIN(__builtin_fma)
}
#endif

static float main_soft(float x)
{
    EXPF_MAIN(fma)
}

float ops_expf(float x)
{
    float y;
    if (special(x, &y))
        return y;
#if defined(__x86_64__) && defined(__GNUC__)
    if (cpu_has(1))
        return main_fma(x);
#endif
    return main_soft(x);
}

/* ---- the bf16 dot product's order (step C2, moved here in step C4) ---------------- */

/* v, or a zero of its sign below 2^-126. */
static inline float flush(float v)
{
    uint32_t u;
    memcpy(&u, &v, sizeof u);
    if (u & 0x7f800000u)
        return v;
    u &= 0x80000000u;
    memcpy(&v, &u, sizeof v);
    return v;
}

/* One step of VDPBF16PS on one lane: acc + a·b with the product exact,
 * rounded once to 24 bits as if the exponent had no lower limit, then
 * flushed below 2^-126; inputs below 2^-126 count as zero. fma() rounds with
 * gradual underflow instead, which differs only when the result is at most
 * 2^-126: there the sum is recomputed in double, exact for such results
 * (both terms are small, or they cancel and their exponents are close), and
 * compared with the point where 24-bit rounding reaches 2^-126. */
#define DP_STEP(FMA)                                                                         \
    a = flush(a), b = flush(b), acc = flush(acc);                                            \
    const float r = FMA(a, b, acc);                                                          \
    if (!(fabsf(r) <= 0x1p-126f))                                                            \
        return r;                                                                            \
    const double e = (double)a * (double)b + (double)acc;                                    \
    if (fabs(e) >= 0x1p-126 - 0x1p-151)                                                      \
        return copysignf(0x1p-126f, (float)e);                                               \
    return e == 0.0 ? r : copysignf(0.0f, (float)e);

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("fma"), always_inline))
static inline float dp_step_fma(float acc, float a, float b)
{
    DP_STEP(__builtin_fmaf)
}
#endif

static inline float dp_step_soft(float acc, float a, float b)
{
    DP_STEP(fmaf)
}

/* One step on bf16 inputs. The sum is never below 2^-126 (it is flushed),
 * so with both inputs normal (exponent field not zero) the step is a plain
 * fused multiply-add unless its result is at most 2^-126; the full step
 * handles zeros, subnormals and that range. */
#define PAIR_STEP(STEP, FMA, acc, xa, wb)                                                    \
    do {                                                                                     \
        const float a_ = ath_bf16_to_f32(xa), b_ = ath_bf16_to_f32(wb);                      \
        float r_;                                                                            \
        if (((xa) & 0x7f80u) && ((wb) & 0x7f80u) &&                                          \
            !((r_ = FMA(a_, b_, acc)) != 0.0f && fabsf(r_) <= 0x1p-126f))                    \
            acc = r_;                                                                        \
        else                                                                                 \
            acc = STEP(acc, a_, b_);                                                         \
    } while (0)

/* Σ x[k] w[k] over k < K in the bf16 × bf16 order. */
#define DOT_PAIRS(STEP, FMA)                                                                 \
    float acc = 0.0f;                                                                        \
    int64_t k = 0;                                                                           \
    for (; k + 1 < K; k += 2) {                                                              \
        PAIR_STEP(STEP, FMA, acc, x[k + 1], w[k + 1]);                                       \
        PAIR_STEP(STEP, FMA, acc, x[k], w[k]);                                               \
    }                                                                                        \
    if (k < K) {                                                                             \
        acc = STEP(acc, 0.0f, 0.0f);                                                         \
        PAIR_STEP(STEP, FMA, acc, x[k], w[k]);                                               \
    }                                                                                        \
    return acc;

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("fma")))
static float dot_pairs_fma(const uint16_t *x, const uint16_t *w, int64_t K)
{
    DOT_PAIRS(dp_step_fma, __builtin_fmaf)
}
#endif

static float dot_pairs_soft(const uint16_t *x, const uint16_t *w, int64_t K)
{
    DOT_PAIRS(dp_step_soft, fmaf)
}

/* The bf16 × bf16 dot product of rows x and w (K bf16 values each). */
float ops_dot_pairs(const uint16_t *x, const uint16_t *w, int64_t K)
{
#if defined(__x86_64__) && defined(__GNUC__)
    if (ops_fma())
        return dot_pairs_fma(x, w, K);
#endif
    return dot_pairs_soft(x, w, K);
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("fma")))
static float dp_step_hw(float acc, float a, float b)
{
    return dp_step_fma(acc, a, b);
}
#endif

float ops_dp_step(float acc, float a, float b)
{
#if defined(__x86_64__) && defined(__GNUC__)
    if (ops_fma())
        return dp_step_hw(acc, a, b);
#endif
    return dp_step_soft(acc, a, b);
}

float ops_dp_pair(float acc, uint16_t a1, uint16_t b1, uint16_t a0, uint16_t b0)
{
    acc = ops_dp_step(acc, ath_bf16_to_f32(a1), ath_bf16_to_f32(b1));
    return ops_dp_step(acc, ath_bf16_to_f32(a0), ath_bf16_to_f32(b0));
}
