/* simd.c: the CPU check and the scalar exp of the vector paths. See simd.h. */
#include "ops/simd.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>

#if defined(__x86_64__) && defined(__GNUC__)
/* 0: AVX-512, 1: FMA, 2: AVX-512 with BF16 (each asked once: the same answer every time) */
static bool cpu_has(int which)
{
    static atomic_int cache[3] = {-1, -1, -1};
    int a = atomic_load_explicit(&cache[which], memory_order_relaxed);
    if (a < 0) {
        const bool avx512 = __builtin_cpu_supports("avx512f") && !getenv("ATH_NO_AVX512");
        a = which == 0 ? avx512 : which == 1 ? __builtin_cpu_supports("fma")
                                             : avx512 && __builtin_cpu_supports("avx512bf16");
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
