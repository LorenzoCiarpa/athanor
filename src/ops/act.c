/* act.c: elementwise activations, gates and the residual add. See ops.h.
 *
 * silu(x) = x / (1 + exp(−x)) and sigmoid(x) = 1 / (1 + exp(−x)), in fp32,
 * written the way torch's CPU kernels compute them. Every element is
 * independent: the _fast versions run the reference's loop over ranges of
 * elements on the threads of a pool (par.h).
 */
#include "ops/check.h"
#include "ops/ops.h"
#include "ops/simd.h"
#include "ops/par.h"

#include <math.h>

static ath_status check_same(const char *op, const ath_tensor *a, const char *an,
                             const ath_tensor *b, const char *bn, const ath_tensor *out)
{
    ATH_CHECK(ops_float(a, op, an));
    ATH_CHECK(ops_float(b, op, bn));
    ATH_CHECK(ops_float(out, op, "out"));
    if (!ath_tensor_same_shape(a, b) || !ath_tensor_same_shape(a, out))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "%s, %s and out must have the same shape", an, bn);
    return ATH_OK;
}

/* The arguments of an elementwise op; a row is one element. */
typedef struct {
    const ath_tensor *a, *b, *out;
} ew;

static void swiglu_rows(const void *ctx, int64_t i0, int64_t i1)
{
    const ew *e = ctx;
    for (int64_t i = i0; i < i1; i++) {
        float g = ld(e->a, i);
        st(e->out, i, g / (1.0f + ops_expf(-g)) * ld(e->b, i));
    }
}

static void sigmoid_mul_rows(const void *ctx, int64_t i0, int64_t i1)
{
    const ew *e = ctx;
    for (int64_t i = i0; i < i1; i++)
        st(e->out, i, ld(e->a, i) * (1.0f / (1.0f + ops_expf(-ld(e->b, i)))));
}

static void add_rows(const void *ctx, int64_t i0, int64_t i1)
{
    const ew *e = ctx;
    for (int64_t i = i0; i < i1; i++)
        st(e->out, i, ld(e->a, i) + ld(e->b, i));
}

/* The _fast versions run these on AVX-512 (simd.h): 16 elements per
 * register with the scalar loop's operations in its order (−g flips the
 * sign bit, as the scalar negation does), the remainder with the scalar
 * loop. The same bits as the references. */
#ifdef OPS_HAVE_AVX512
__attribute__((target("avx512f"), always_inline))
static inline __m512 neg16(__m512 v)
{
    return _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), _mm512_set1_epi32((int)0x80000000u)));
}

__attribute__((target("avx512f")))
static void swiglu_rows16(const void *ctx, int64_t i0, int64_t i1)
{
    const ew *e = ctx;
    const __m512 one = _mm512_set1_ps(1.0f);
    int64_t i = i0;
    for (; i + 16 <= i1; i += 16) {
        const __m512 g = ops_load16(e->a, i);
        const __m512 silu = _mm512_div_ps(g, _mm512_add_ps(one, ops_expf16(neg16(g))));
        ops_store16(e->out, i, _mm512_mul_ps(silu, ops_load16(e->b, i)));
    }
    swiglu_rows(ctx, i, i1);
}

__attribute__((target("avx512f")))
static void sigmoid_mul_rows16(const void *ctx, int64_t i0, int64_t i1)
{
    const ew *e = ctx;
    const __m512 one = _mm512_set1_ps(1.0f);
    int64_t i = i0;
    for (; i + 16 <= i1; i += 16) {
        const __m512 sg = _mm512_div_ps(one, _mm512_add_ps(one, ops_expf16(neg16(ops_load16(e->b, i)))));
        ops_store16(e->out, i, _mm512_mul_ps(ops_load16(e->a, i), sg));
    }
    sigmoid_mul_rows(ctx, i, i1);
}

__attribute__((target("avx512f")))
static void add_rows16(const void *ctx, int64_t i0, int64_t i1)
{
    const ew *e = ctx;
    int64_t i = i0;
    for (; i + 16 <= i1; i += 16)
        ops_store16(e->out, i, _mm512_add_ps(ops_load16(e->a, i), ops_load16(e->b, i)));
    add_rows(ctx, i, i1);
}
#define FAST(f) (ops_avx512() ? f##16 : f)
#else
#define FAST(f) (f)
#endif

/* Work per element, in multiply-adds or the like, for ops_par_rows: an
 * exponential costs about twenty. */
#define EXP_WORK 20.0

ath_status ath_swiglu_ref(const ath_tensor *gate, const ath_tensor *up, ath_tensor *out)
{
    ATH_CHECK(check_same("swiglu", gate, "gate", up, "up", out));
    swiglu_rows(&(ew){gate, up, out}, 0, ath_tensor_numel(out));
    return ATH_OK;
}

ath_status ath_swiglu_fast(const ath_tensor *gate, const ath_tensor *up, ath_tensor *out, ath_pool *pool)
{
    ATH_CHECK(check_same("swiglu", gate, "gate", up, "up", out));
    const int64_t n = ath_tensor_numel(out);
    ops_par_rows(pool, n, EXP_WORK * (double)n, FAST(swiglu_rows), &(ew){gate, up, out});
    return ATH_OK;
}

ath_status ath_sigmoid_mul_ref(const ath_tensor *x, const ath_tensor *gate, ath_tensor *out)
{
    ATH_CHECK(check_same("sigmoid_mul", x, "x", gate, "gate", out));
    sigmoid_mul_rows(&(ew){x, gate, out}, 0, ath_tensor_numel(out));
    return ATH_OK;
}

ath_status ath_sigmoid_mul_fast(const ath_tensor *x, const ath_tensor *gate, ath_tensor *out, ath_pool *pool)
{
    ATH_CHECK(check_same("sigmoid_mul", x, "x", gate, "gate", out));
    const int64_t n = ath_tensor_numel(out);
    ops_par_rows(pool, n, EXP_WORK * (double)n, FAST(sigmoid_mul_rows), &(ew){x, gate, out});
    return ATH_OK;
}

ath_status ath_add_ref(const ath_tensor *a, const ath_tensor *b, ath_tensor *out)
{
    ATH_CHECK(check_same("add", a, "a", b, "b", out));
    add_rows(&(ew){a, b, out}, 0, ath_tensor_numel(out));
    return ATH_OK;
}

ath_status ath_add_fast(const ath_tensor *a, const ath_tensor *b, ath_tensor *out, ath_pool *pool)
{
    ATH_CHECK(check_same("add", a, "a", b, "b", out));
    const int64_t n = ath_tensor_numel(out);
    ops_par_rows(pool, n, (double)n, FAST(add_rows), &(ew){a, b, out});
    return ATH_OK;
}
