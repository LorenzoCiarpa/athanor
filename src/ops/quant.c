/* quant.c: weights into Q8_0, and FP8 weights out of their blocks (step 16).
 * See ops.h, ath_q8_0_quantize, ath_fp8_dequant_ref, ath_q8_0_from_fp8.
 *
 * Qwen4-35B-A3B's checkpoint keeps its dense weights in bf16 and its routed
 * experts in FP8 (e4m3) with an f32 scale per block of 128 × 128; athanor
 * runs both in Q8_0 (docs/STATUS.md, step 16's decisions), quantized when
 * the model is loaded as GGML quantizes: a GGUF Q8_0 that llama.cpp writes
 * from the same values holds the same bytes. An expert's values are first
 * the reference's: the FP8 value times its block's scale in f32, rounded
 * to bf16, as the reference dequantizes it (tests/golden/dump_qwen4.py).
 */
#include "ops/check.h"
#include "ops/ops.h"
#include "ops/q8_0.h"

#include <math.h>

/* GGML's quantize_row_q8_0_ref for one block, value for value: d = amax /
 * 127, stored as f16 (rounded to nearest even); q = roundf(x · (1 / d))
 * with the f32 d, 0 for a block of zeros. */
static void quant_block(const float v[ATH_Q8_0_BLOCK], uint8_t *blk)
{
    float amax = 0.0f;
    for (int i = 0; i < ATH_Q8_0_BLOCK; i++)
        amax = fmaxf(amax, fabsf(v[i]));
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint16_t h = ath_f32_to_f16(d);
    blk[0] = (uint8_t)(h & 0xff);
    blk[1] = (uint8_t)(h >> 8);
    for (int i = 0; i < ATH_Q8_0_BLOCK; i++)
        blk[2 + i] = (uint8_t)(int8_t)roundf(v[i] * id);
}

typedef struct {
    const ath_tensor *src, *scale;   /* scale: FP8 only                         */
    int64_t           block;         /* FP8: the scale's block, in rows and cols */
    ath_tensor       *dst;           /* Q8_0, or f32/bf16 for the dequantization */
    int64_t           M, K;
} qjob;

/* Element (r, c) of an FP8 weight as the reference dequantizes it: the
 * value times its block's scale in f32 (rounded once, as the reference's
 * fp32 product), then rounded to dt. */
static inline float fp8_value(const qjob *j, int64_t r, int64_t c, ath_dtype dt)
{
    const int64_t SK = j->scale->shape[1];
    const float s = ath_load_f32(j->scale->data, j->scale->dtype, (r / j->block) * SK + c / j->block);
    return ath_round_to(dt, ath_f8e4m3_to_f32(((const uint8_t *)j->src->data)[r * j->K + c]) * s);
}

static void quant_task(void *ctx, int32_t t, int32_t n)
{
    const qjob *j = ctx;
    const int64_t r0 = j->M * t / n, r1 = j->M * (t + 1) / n, nb = j->K / ATH_Q8_0_BLOCK;
    const bool fp8 = j->src->dtype == ATH_DTYPE_F8_E4M3;
    uint8_t *out = j->dst->data;
    for (int64_t r = r0; r < r1; r++)
        for (int64_t b = 0; b < nb; b++) {
            float v[ATH_Q8_0_BLOCK];
            for (int i = 0; i < ATH_Q8_0_BLOCK; i++) {
                const int64_t c = b * ATH_Q8_0_BLOCK + i;
                v[i] = fp8 ? fp8_value(j, r, c, ATH_DTYPE_BF16) : ath_load_f32(j->src->data, j->src->dtype, r * j->K + c);
            }
            quant_block(v, out + (r * nb + b) * ATH_Q8_0_BYTES);
        }
}

static void dequant_task(void *ctx, int32_t t, int32_t n)
{
    const qjob *j = ctx;
    const int64_t r0 = j->M * t / n, r1 = j->M * (t + 1) / n;
    for (int64_t r = r0; r < r1; r++)
        for (int64_t c = 0; c < j->K; c++)
            ath_store_f32(j->dst->data, j->dst->dtype, r * j->K + c, fp8_value(j, r, c, j->dst->dtype));
}

/* Tasks for rows of K elements: enough for every thread, none tiny. */
static int32_t row_tasks(const ath_pool *pool, int64_t M, int64_t K)
{
    int64_t n = 4 * (int64_t)ath_pool_threads(pool);
    const int64_t by_work = M * K / (1 << 16);
    n = n < by_work ? n : by_work;
    n = n < M ? n : M;
    return n < 1 ? 1 : (int32_t)n;
}

static ath_status check_q8_dst(const ath_tensor *src, const ath_tensor *dst, const char *op)
{
    ATH_CHECK(ops_tensor(dst, ATH_DTYPE_Q8_0, op, "dst"));
    if (src->ndim != 2 || !ath_tensor_same_shape(src, dst))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "src and dst [M, K] of the same shape, K a multiple of %d",
                        ATH_Q8_0_BLOCK);
    return ATH_OK;
}

ath_status ath_q8_0_quantize(const ath_tensor *src, ath_tensor *dst, ath_pool *pool)
{
    static const char op[] = "q8_0_quantize";
    ATH_CHECK(ops_tensor(src, ATH_DTYPE_COUNT, op, "src"));
    ATH_CHECK(check_q8_dst(src, dst, op));
    ATH_CHECK(OPS_PLACE(op, OPS_HOST, src, dst));
    qjob j = {.src = src, .dst = dst, .M = src->shape[0], .K = src->shape[1]};
    ath_pool_run(pool, row_tasks(pool, j.M, j.K), quant_task, &j);
    return ATH_OK;
}

/* An FP8 weight [M, K] and its scales [ceil(M / block), ceil(K / block)],
 * f32 or bf16. */
static ath_status check_fp8(const ath_tensor *w8, const ath_tensor *scale, int64_t block, const char *op)
{
    ATH_CHECK(ops_tensor(w8, ATH_DTYPE_F8_E4M3, op, "w8"));
    ATH_CHECK(ops_tensor(scale, ATH_DTYPE_COUNT, op, "scale"));
    if (w8->ndim != 2 || scale->ndim != 2 || block < 1 || scale->shape[0] != (w8->shape[0] + block - 1) / block ||
        scale->shape[1] != (w8->shape[1] + block - 1) / block)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "w8 [M, K], scale [ceil(M / %lld), ceil(K / %lld)]", (long long)block,
                        (long long)block);
    return ATH_OK;
}

ath_status ath_fp8_dequant_ref(const ath_tensor *w8, const ath_tensor *scale, int64_t block, ath_tensor *out)
{
    static const char op[] = "fp8_dequant";
    ATH_CHECK(check_fp8(w8, scale, block, op));
    ATH_CHECK(ops_tensor(out, ATH_DTYPE_COUNT, op, "out"));
    if (!ath_tensor_same_shape(w8, out))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "out [M, K] as w8");
    ATH_CHECK(OPS_PLACE(op, OPS_HOST, w8, scale, out));
    qjob j = {.src = w8, .scale = scale, .block = block, .dst = out, .M = w8->shape[0], .K = w8->shape[1]};
    dequant_task(&j, 0, 1);
    return ATH_OK;
}

ath_status ath_q8_0_from_fp8(const ath_tensor *w8, const ath_tensor *scale, int64_t block, ath_tensor *dst,
                             ath_pool *pool)
{
    static const char op[] = "q8_0_from_fp8";
    ATH_CHECK(check_fp8(w8, scale, block, op));
    ATH_CHECK(check_q8_dst(w8, dst, op));
    ATH_CHECK(OPS_PLACE(op, OPS_HOST, w8, scale, dst));
    qjob j = {.src = w8, .scale = scale, .block = block, .dst = dst, .M = w8->shape[0], .K = w8->shape[1]};
    ath_pool_run(pool, row_tasks(pool, j.M, j.K), quant_task, &j);
    return ATH_OK;
}
