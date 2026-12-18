/* moe.c: the router of a mixture of experts and FP8 weights (step C9 of the
 * cpu-only line). See ops.h and docs/contract/qwen4-35b-a3b.md (Mixers and
 * the MoE; the FP8 note under Tensors).
 *
 * The router follows the reference's softmax router: softmax in fp32 over
 * every expert, the k most likely (the lowest id first among equals),
 * renormalized to sum 1 in fp32, rounded to the dtype of the weights.
 *
 * An FP8 weight is dequantized as the reference does when it loads the
 * checkpoint on the CPU: (fp8 → f32) × (scale → f32), the product rounded to
 * f32, then to the dtype asked for. A matmul against it is the matmul of
 * the dequantized bf16 weight, so it has the bits of ath_matmul_ref on that
 * weight; the fast path dequantizes into scratch, 16 values per register,
 * and calls ath_matmul_fast.
 */
#include "ops/check.h"
#include "ops/ops.h"
#include "ops/simd.h"
#include "ops/par.h"

#include <string.h>

/* ---- the router -------------------------------------------------------------------- */

static ath_status check_route(const ath_tensor *logits, int32_t k, const ath_tensor *idx,
                              const ath_tensor *weights)
{
    static const char op[] = "moe_route";
    ATH_CHECK(ops_float(logits, op, "logits"));
    ATH_CHECK(ops_tensor(idx, ATH_DTYPE_I32, op, "idx"));
    ATH_CHECK(ops_float(weights, op, "weights"));
    if (logits->ndim != 2 || k < 1 || k > logits->shape[1] || idx->ndim != 2 || idx->shape[0] != logits->shape[0] ||
        idx->shape[1] != k || !ath_tensor_same_shape(idx, weights))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "logits [T, E], idx (i32) and weights [T, k], k ≤ E");
    return ATH_OK;
}

typedef struct {
    const ath_tensor *logits, *idx, *weights;
    int32_t           k;
    bool              norm;
} routej;

static void route_rows(const void *ctx, int64_t t0, int64_t t1)
{
    enum { MAX_E = 4096 };
    const routej *j = ctx;
    const int64_t E = j->logits->shape[1];
    float p[MAX_E];
    for (int64_t t = t0; t < t1; t++) {
        float mx = ld(j->logits, t * E);
        for (int64_t e = 1; e < E; e++)
            mx = ld(j->logits, t * E + e) > mx ? ld(j->logits, t * E + e) : mx;
        float s = 0.0f;
        for (int64_t e = 0; e < E; e++) {
            p[e] = ops_expf(ld(j->logits, t * E + e) - mx);
            s += p[e];
        }
        for (int64_t e = 0; e < E; e++)
            p[e] /= s;
        int32_t *ix = (int32_t *)j->idx->data + t * j->k;
        float top[64], sum = 0.0f;
        for (int32_t c = 0; c < j->k; c++) {   /* the c-th most likely, the lowest id among equals */
            int64_t best = -1;
            for (int64_t e = 0; e < E; e++) {
                bool taken = false;
                for (int32_t d = 0; d < c && !taken; d++)
                    taken = ix[d] == e;
                if (!taken && (best < 0 || p[e] > p[best]))
                    best = e;
            }
            ix[c] = (int32_t)best;
            top[c] = p[best];
            sum += top[c];
        }
        for (int32_t c = 0; c < j->k; c++)
            st(j->weights, t * j->k + c, j->norm ? top[c] / sum : top[c]);
    }
}

ath_status ath_moe_route_ref(const ath_tensor *logits, int32_t k, bool norm, ath_tensor *idx, ath_tensor *weights)
{
    ATH_CHECK(check_route(logits, k, idx, weights));
    if (logits->shape[1] > 4096 || k > 64)
        return ops_fail(ATH_ERR_UNSUPPORTED, "moe_route", "at most 4096 experts and 64 chosen");
    const routej j = {logits, idx, weights, k, norm};
    route_rows(&j, 0, logits->shape[0]);
    return ATH_OK;
}

ath_status ath_moe_route_fast(const ath_tensor *logits, int32_t k, bool norm, ath_tensor *idx, ath_tensor *weights,
                              ath_pool *pool)
{
    ATH_CHECK(check_route(logits, k, idx, weights));
    if (logits->shape[1] > 4096 || k > 64)
        return ops_fail(ATH_ERR_UNSUPPORTED, "moe_route", "at most 4096 experts and 64 chosen");
    const routej j = {logits, idx, weights, k, norm};
    ops_par_rows(pool, logits->shape[0], 30.0 * (double)ath_tensor_numel(logits) * k, route_rows, &j);
    return ATH_OK;
}

/* ---- FP8 weights ------------------------------------------------------------------- */

static ath_status check_dequant(const ath_tensor *w8, const ath_tensor *scale, int64_t block, const ath_tensor *out)
{
    static const char op[] = "fp8_dequant";
    ATH_CHECK(ops_tensor(w8, ATH_DTYPE_F8_E4M3, op, "w"));
    ATH_CHECK(ops_float(scale, op, "scale"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (w8->ndim != 2 || block < 1 || !ath_tensor_same_shape(w8, out) || scale->ndim != 2 ||
        scale->shape[0] != (w8->shape[0] + block - 1) / block || scale->shape[1] != (w8->shape[1] + block - 1) / block)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "w [M, K] F8_E4M3, scale [M / block, K / block] rounded up, out [M, K]");
    return ATH_OK;
}

typedef struct {
    const ath_tensor *w8, *scale, *out;
    int64_t           block;
} dqj;

static void dequant_rows(const void *ctx, int64_t r0, int64_t r1)
{
    const dqj *j = ctx;
    const int64_t K = j->w8->shape[1], SK = j->scale->shape[1];
    const uint8_t *w = j->w8->data;
    for (int64_t r = r0; r < r1; r++)
        for (int64_t c = 0; c < K; c++)
            st(j->out, r * K + c, ath_f8e4m3_to_f32(w[r * K + c]) * ld(j->scale, (r / j->block) * SK + c / j->block));
}

#ifdef OPS_HAVE_AVX512
/* 16 e4m3 values to f32: the sign, then the exponent and mantissa bits
 * placed in an f32 and multiplied by 2^120 (exact, subnormals included:
 * e4m3's bias is 7, f32's 127). 0x7F and 0xFF (NaN) never occur in weights. */
__attribute__((target("avx512f"), always_inline))
static inline __m512 f8x16(const uint8_t *p)
{
    const __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)p));
    const __m512i sign = _mm512_slli_epi32(_mm512_and_si512(b, _mm512_set1_epi32(0x80)), 24);
    const __m512i mag = _mm512_slli_epi32(_mm512_and_si512(b, _mm512_set1_epi32(0x7f)), 20);
    const __m512 v = _mm512_mul_ps(_mm512_castsi512_ps(mag), _mm512_set1_ps(0x1p120f));
    return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(v), sign));
}

__attribute__((target("avx512f")))
static void dequant_rows16(const void *ctx, int64_t r0, int64_t r1)
{
    const dqj *j = ctx;
    const int64_t K = j->w8->shape[1], SK = j->scale->shape[1];
    if (j->block % 16 || K % 16) {
        dequant_rows(ctx, r0, r1);
        return;
    }
    const uint8_t *w = j->w8->data;
    for (int64_t r = r0; r < r1; r++)
        for (int64_t c = 0; c < K; c += 16) {
            const __m512 s = _mm512_set1_ps(ld(j->scale, (r / j->block) * SK + c / j->block));
            ops_store16(j->out, r * K + c, _mm512_mul_ps(f8x16(w + r * K + c), s));
        }
}
#define DEQUANT (ops_avx512() ? dequant_rows16 : dequant_rows)
#else
#define DEQUANT dequant_rows
#endif

ath_status ath_fp8_dequant_ref(const ath_tensor *w8, const ath_tensor *scale, int64_t block, ath_tensor *out)
{
    ATH_CHECK(check_dequant(w8, scale, block, out));
    const dqj j = {w8, scale, out, block};
    dequant_rows(&j, 0, w8->shape[0]);
    return ATH_OK;
}

ath_status ath_fp8_dequant_fast(const ath_tensor *w8, const ath_tensor *scale, int64_t block, ath_tensor *out,
                                ath_pool *pool)
{
    ATH_CHECK(check_dequant(w8, scale, block, out));
    const dqj j = {w8, scale, out, block};
    ops_par_rows(pool, w8->shape[0], 2.0 * (double)ath_tensor_numel(w8), DEQUANT, &j);
    return ATH_OK;
}

/* The weight dequantized to bf16 in scratch. */
static ath_status dequant_into(const ath_tensor *w8, const ath_tensor *scale, int64_t block, ath_arena *scratch,
                               ath_pool *pool, bool fast, ath_tensor *out)
{
    if (!scratch)
        return ops_fail(ATH_ERR_INVALID_ARG, "matmul_fp8", "a scratch arena is needed");
    ATH_CHECK(ath_tensor_init(out, ATH_DTYPE_BF16, 2, w8->shape, NULL, ATH_TIER_RAM));
    out->data = ath_arena_alloc(scratch, ath_tensor_nbytes(out), 64);
    if (!out->data)
        return ATH_ERR_NOMEM;
    return fast ? ath_fp8_dequant_fast(w8, scale, block, out, pool) : ath_fp8_dequant_ref(w8, scale, block, out);
}

ath_status ath_matmul_fp8_ref(const ath_tensor *x, const ath_tensor *w8, const ath_tensor *scale, int64_t block,
                              ath_tensor *out, ath_arena *scratch)
{
    ath_tensor w;
    const ath_arena_pos mark = scratch ? ath_arena_mark(scratch) : (ath_arena_pos){0};
    ath_status st = dequant_into(w8, scale, block, scratch, NULL, false, &w);
    if (st == ATH_OK)
        st = ath_matmul_ref(x, &w, out);
    if (scratch)
        ath_arena_reset(scratch, mark);
    return st;
}

ath_status ath_matmul_fp8_fast(const ath_tensor *x, const ath_tensor *w8, const ath_tensor *scale, int64_t block,
                               ath_tensor *out, ath_pool *pool, ath_arena *scratch)
{
    ath_tensor w;
    const ath_arena_pos mark = scratch ? ath_arena_mark(scratch) : (ath_arena_pos){0};
    ath_status st = dequant_into(w8, scale, block, scratch, pool, true, &w);
    if (st == ATH_OK)
        st = ath_matmul_fast(x, &w, out, pool, scratch);
    if (scratch)
        ath_arena_reset(scratch, mark);
    return st;
}
