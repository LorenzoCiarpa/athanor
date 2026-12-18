/* hc.c: the elementwise ops of Qwen4's residual of several branches (gated
 * residuals, hyper-connections; step C9). See ops.h and the contract
 * (docs/contract/qwen4-35b-a3b.md, The residual of four branches).
 *
 * Each op rounds where the reference rounds a bf16 tensor: the product of
 * two activations, then a sum or mean in fp32 (torch's CPU reductions of
 * bf16 accumulate in fp32 and round once). Every output element depends on
 * its own row only: the _fast versions run the reference's loop over ranges
 * of rows on the threads of a pool (par.h), the same bits; with AVX-512 the
 * activation, the mix and the injection take 16 elements per register, the
 * scalar loop's operations in its order (simd.h: ops_expf16, ops_round_bf16),
 * the same bits (step C9: a decoded token runs them 200 times).
 */
#include "ops/check.h"
#include "ops/ops.h"
#include "ops/simd.h"
#include "ops/par.h"

#include <math.h>

/* ---- act(scale · x) · mult ---------------------------------------------------------- */

typedef struct {
    const ath_tensor *x, *out;
    ath_act           act;
    float             scale, mult;
} actj;

static void act_rows(const void *ctx, int64_t i0, int64_t i1)
{
    const actj *j = ctx;
    for (int64_t i = i0; i < i1; i++) {
        const float v = ld(j->x, i) * j->scale;
        float y = v;
        if (j->act == ATH_ACT_SILU)
            y = v / (1.0f + ops_expf(-v));
        else if (j->act == ATH_ACT_SIGMOID)
            y = 1.0f / (1.0f + ops_expf(-v));
        st(j->out, i, y * j->mult);
    }
}

#ifdef OPS_HAVE_AVX512
__attribute__((target("avx512f")))
static void act_rows16(const void *ctx, int64_t i0, int64_t i1)
{
    const actj *j = ctx;
    const __m512 one = _mm512_set1_ps(1.0f), sc = _mm512_set1_ps(j->scale), mu = _mm512_set1_ps(j->mult);
    const __m512i sign = _mm512_set1_epi32((int)0x80000000u);
    int64_t i = i0;
    for (; i + 16 <= i1; i += 16) {
        const __m512 v = _mm512_mul_ps(ops_load16(j->x, i), sc);
        __m512 y = v;
        if (j->act != ATH_ACT_NONE) {
            const __m512 e = ops_expf16(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v), sign)));
            y = _mm512_div_ps(j->act == ATH_ACT_SILU ? v : one, _mm512_add_ps(one, e));
        }
        ops_store16(j->out, i, _mm512_mul_ps(y, mu));
    }
    act_rows(ctx, i, i1);
}
#define ACT_ROWS (ops_avx512() ? act_rows16 : act_rows)
#else
#define ACT_ROWS act_rows
#endif

static ath_status check_act(const ath_tensor *x, ath_act act, const ath_tensor *out, actj *j, float scale, float mult)
{
    static const char op[] = "act";
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (!ath_tensor_same_shape(x, out))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "x and out must have the same shape");
    if (act != ATH_ACT_NONE && act != ATH_ACT_SILU && act != ATH_ACT_SIGMOID)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "unknown activation %d", (int)act);
    *j = (actj){.x = x, .out = out, .act = act, .scale = scale, .mult = mult};
    return ATH_OK;
}

ath_status ath_act_ref(const ath_tensor *x, ath_act act, float scale, float mult, ath_tensor *out)
{
    actj j;
    ATH_CHECK(check_act(x, act, out, &j, scale, mult));
    act_rows(&j, 0, ath_tensor_numel(x));
    return ATH_OK;
}

ath_status ath_act_fast(const ath_tensor *x, ath_act act, float scale, float mult, ath_tensor *out, ath_pool *pool)
{
    actj j;
    ATH_CHECK(check_act(x, act, out, &j, scale, mult));
    ops_par_rows(pool, ath_tensor_numel(x), 20.0 * (double)ath_tensor_numel(x), ACT_ROWS, &j);
    return ATH_OK;
}

/* ---- the mix of the branches ------------------------------------------------------- */

typedef struct {
    const ath_tensor *a, *b, *c, *out;   /* mix: m, n; inject: x, y, w */
    int64_t           G, D;
} hcj;

static void mix_rows(const void *ctx, int64_t r0, int64_t r1)
{
    const hcj *j = ctx;
    const ath_dtype pd = j->a->dtype == ATH_DTYPE_BF16 || j->b->dtype == ATH_DTYPE_BF16 ? ATH_DTYPE_BF16
                                                                                       : ATH_DTYPE_F32;
    for (int64_t r = r0; r < r1; r++)
        for (int64_t i = 0; i < j->D; i++) {
            float s = 0.0f;
            for (int64_t g = 0; g < j->G; g++) {
                const int64_t e = (r * j->G + g) * j->D + i;
                s += ath_round_to(pd, ld(j->a, e) * ld(j->b, e));
            }
            st(j->out, r * j->D + i, s / (float)j->G);
        }
}

#ifdef OPS_HAVE_AVX512
__attribute__((target("avx512f")))
static void mix_rows16(const void *ctx, int64_t r0, int64_t r1)
{
    const hcj *j = ctx;
    const bool bf = j->a->dtype == ATH_DTYPE_BF16 || j->b->dtype == ATH_DTYPE_BF16;
    const __m512 gs = _mm512_set1_ps((float)j->G);
    if (j->D % 16) {
        mix_rows(ctx, r0, r1);
        return;
    }
    for (int64_t r = r0; r < r1; r++)
        for (int64_t i = 0; i < j->D; i += 16) {
            __m512 s = _mm512_setzero_ps();
            for (int64_t g = 0; g < j->G; g++) {
                const int64_t e = (r * j->G + g) * j->D + i;
                const __m512 p = _mm512_mul_ps(ops_load16(j->a, e), ops_load16(j->b, e));
                s = _mm512_add_ps(s, bf ? ops_round_bf16(p) : p);
            }
            ops_store16(j->out, r * j->D + i, _mm512_div_ps(s, gs));
        }
}
#define MIX_ROWS (ops_avx512() ? mix_rows16 : mix_rows)
#else
#define MIX_ROWS mix_rows
#endif

static ath_status check_mix(const ath_tensor *m, const ath_tensor *n, int64_t groups, const ath_tensor *out, hcj *j)
{
    static const char op[] = "hc_mix";
    ATH_CHECK(ops_float(m, op, "m"));
    ATH_CHECK(ops_float(n, op, "n"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (groups < 1 || !ath_tensor_same_shape(m, n) || ops_last(m) % groups || ops_last(out) * groups != ops_last(m) ||
        ops_rows(out) != ops_rows(m))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "m, n [..., groups D] and out [..., D]");
    *j = (hcj){.a = m, .b = n, .out = out, .G = groups, .D = ops_last(out)};
    return ATH_OK;
}

ath_status ath_hc_mix_ref(const ath_tensor *m, const ath_tensor *n, int64_t groups, ath_tensor *out)
{
    hcj j;
    ATH_CHECK(check_mix(m, n, groups, out, &j));
    mix_rows(&j, 0, ops_rows(out));
    return ATH_OK;
}

ath_status ath_hc_mix_fast(const ath_tensor *m, const ath_tensor *n, int64_t groups, ath_tensor *out,
                           ath_pool *pool)
{
    hcj j;
    ATH_CHECK(check_mix(m, n, groups, out, &j));
    ops_par_rows(pool, ops_rows(out), 2.0 * (double)ath_tensor_numel(m), MIX_ROWS, &j);
    return ATH_OK;
}

/* ---- a block's output into every branch -------------------------------------------- */

static void inject_rows(const void *ctx, int64_t r0, int64_t r1)
{
    const hcj *j = ctx;
    const ath_dtype pd = j->b->dtype == ATH_DTYPE_BF16 || j->c->dtype == ATH_DTYPE_BF16 ? ATH_DTYPE_BF16
                                                                                       : ATH_DTYPE_F32;
    for (int64_t r = r0; r < r1; r++)
        for (int64_t g = 0; g < j->G; g++) {
            const float wg = ld(j->c, r * j->G + g);
            for (int64_t i = 0; i < j->D; i++) {
                const int64_t e = (r * j->G + g) * j->D + i;
                st(j->out, e, ld(j->a, e) + ath_round_to(pd, ld(j->b, r * j->D + i) * wg));
            }
        }
}

#ifdef OPS_HAVE_AVX512
__attribute__((target("avx512f")))
static void inject_rows16(const void *ctx, int64_t r0, int64_t r1)
{
    const hcj *j = ctx;
    const bool bf = j->b->dtype == ATH_DTYPE_BF16 || j->c->dtype == ATH_DTYPE_BF16;
    if (j->D % 16) {
        inject_rows(ctx, r0, r1);
        return;
    }
    for (int64_t r = r0; r < r1; r++)
        for (int64_t g = 0; g < j->G; g++) {
            const __m512 wg = _mm512_set1_ps(ld(j->c, r * j->G + g));
            for (int64_t i = 0; i < j->D; i += 16) {
                const int64_t e = (r * j->G + g) * j->D + i;
                const __m512 p = _mm512_mul_ps(ops_load16(j->b, r * j->D + i), wg);
                ops_store16(j->out, e, _mm512_add_ps(ops_load16(j->a, e), bf ? ops_round_bf16(p) : p));
            }
        }
}
#define INJECT_ROWS (ops_avx512() ? inject_rows16 : inject_rows)
#else
#define INJECT_ROWS inject_rows
#endif

static ath_status check_inject(const ath_tensor *x, const ath_tensor *y, const ath_tensor *w, int64_t groups,
                               const ath_tensor *out, hcj *j)
{
    static const char op[] = "hc_inject";
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(ops_float(y, op, "y"));
    ATH_CHECK(ops_float(w, op, "w"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (groups < 1 || !ath_tensor_same_shape(x, out) || ops_last(x) != groups * ops_last(y) ||
        ops_rows(x) != ops_rows(y) || ops_last(w) != groups || ops_rows(w) != ops_rows(x))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "x, out [..., groups D], y [..., D], w [..., groups]");
    *j = (hcj){.a = x, .b = y, .c = w, .out = out, .G = groups, .D = ops_last(y)};
    return ATH_OK;
}

ath_status ath_hc_inject_ref(const ath_tensor *x, const ath_tensor *y, const ath_tensor *w, int64_t groups,
                             ath_tensor *out)
{
    hcj j;
    ATH_CHECK(check_inject(x, y, w, groups, out, &j));
    inject_rows(&j, 0, ops_rows(x));
    return ATH_OK;
}

ath_status ath_hc_inject_fast(const ath_tensor *x, const ath_tensor *y, const ath_tensor *w, int64_t groups,
                              ath_tensor *out, ath_pool *pool)
{
    hcj j;
    ATH_CHECK(check_inject(x, y, w, groups, out, &j));
    ops_par_rows(pool, ops_rows(x), 2.0 * (double)ath_tensor_numel(x), INJECT_ROWS, &j);
    return ATH_OK;
}

/* ---- the gate of Qwen4's n-gram embeddings (contract, N-gram embeddings) ---------- */

static void ple_rows(const void *ctx, int64_t r0, int64_t r1)
{
    const hcj *j = ctx;   /* a: k, b: q, c: v */
    const ath_dtype dt = j->out->dtype;
    const ath_dtype pd = j->a->dtype == ATH_DTYPE_BF16 || j->b->dtype == ATH_DTYPE_BF16 ? ATH_DTYPE_BF16
                                                                                       : ATH_DTYPE_F32;
    const float inv_sqrt_d = 1.0f / sqrtf((float)j->D);
    for (int64_t r = r0; r < r1; r++)
        for (int64_t g = 0; g < j->G; g++) {
            float s = 0.0f;
            for (int64_t i = 0; i < j->D; i++) {
                const int64_t e = (r * j->G + g) * j->D + i;
                s += ath_round_to(pd, ld(j->a, e) * ld(j->b, e));
            }
            s = ath_round_to(dt, ath_round_to(dt, s) * inv_sqrt_d);
            const float mag = ath_round_to(dt, sqrtf(fabsf(s) > 1e-6f ? fabsf(s) : 1e-6f));
            const float gate = s > 0 ? mag : s < 0 ? -mag : 0.0f;
            const float sig = ath_round_to(dt, 1.0f / (1.0f + ops_expf(-gate)));
            for (int64_t i = 0; i < j->D; i++)
                st(j->out, (r * j->G + g) * j->D + i, sig * ld(j->c, r * j->D + i));
        }
}

static ath_status check_ple(const ath_tensor *k, const ath_tensor *q, const ath_tensor *v, int64_t groups,
                            const ath_tensor *out, hcj *j)
{
    static const char op[] = "ple_gate";
    ATH_CHECK(ops_float(k, op, "k"));
    ATH_CHECK(ops_float(q, op, "q"));
    ATH_CHECK(ops_float(v, op, "v"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (groups < 1 || !ath_tensor_same_shape(k, q) || !ath_tensor_same_shape(k, out) ||
        ops_last(k) != groups * ops_last(v) || ops_rows(k) != ops_rows(v))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "k, q, out [..., groups D] and v [..., D]");
    *j = (hcj){.a = k, .b = q, .c = v, .out = out, .G = groups, .D = ops_last(v)};
    return ATH_OK;
}

ath_status ath_ple_gate_ref(const ath_tensor *k, const ath_tensor *q, const ath_tensor *v, int64_t groups,
                            ath_tensor *out)
{
    hcj j;
    ATH_CHECK(check_ple(k, q, v, groups, out, &j));
    ple_rows(&j, 0, ops_rows(v));
    return ATH_OK;
}

ath_status ath_ple_gate_fast(const ath_tensor *k, const ath_tensor *q, const ath_tensor *v, int64_t groups,
                             ath_tensor *out, ath_pool *pool)
{
    hcj j;
    ATH_CHECK(check_ple(k, q, v, groups, out, &j));
    ops_par_rows(pool, ops_rows(v), 3.0 * (double)ath_tensor_numel(k), ple_rows, &j);
    return ATH_OK;
}
