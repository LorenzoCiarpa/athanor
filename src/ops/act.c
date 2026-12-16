/* act.c: elementwise activations, gates and the residual add. See ops.h.
 *
 * silu(x) = x / (1 + exp(−x)) and sigmoid(x) = 1 / (1 + exp(−x)), in fp32,
 * written the way torch's CPU kernels compute them. Every element is
 * independent: the _fast versions run the reference's loop over ranges of
 * elements on the threads of a pool (par.h).
 */
#include "ops/check.h"
#include "ops/ops.h"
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
        st(e->out, i, g / (1.0f + expf(-g)) * ld(e->b, i));
    }
}

static void sigmoid_mul_rows(const void *ctx, int64_t i0, int64_t i1)
{
    const ew *e = ctx;
    for (int64_t i = i0; i < i1; i++)
        st(e->out, i, ld(e->a, i) * (1.0f / (1.0f + expf(-ld(e->b, i)))));
}

static void add_rows(const void *ctx, int64_t i0, int64_t i1)
{
    const ew *e = ctx;
    for (int64_t i = i0; i < i1; i++)
        st(e->out, i, ld(e->a, i) + ld(e->b, i));
}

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
    ops_par_rows(pool, n, EXP_WORK * (double)n, swiglu_rows, &(ew){gate, up, out});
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
    ops_par_rows(pool, n, EXP_WORK * (double)n, sigmoid_mul_rows, &(ew){x, gate, out});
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
    ops_par_rows(pool, n, (double)n, add_rows, &(ew){a, b, out});
    return ATH_OK;
}
