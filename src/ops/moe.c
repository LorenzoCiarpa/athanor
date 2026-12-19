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

#include <math.h>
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

/* Decode (step C9): x of at most 8 bf16 rows against an FP8 weight, each
 * block of 16 weight rows converted in registers, 32 values at a time:
 * (fp8 → f32) × scale, rounded to bf16 (VCVTNE2PS2BF16, round to nearest
 * even), then the pairs of the bf16 dot product with VDPBF16PS, one lane
 * per output, the pairs in order: the bits of ath_matmul_ref against the
 * dequantized weight (matmul.c's pairs_rows, which never writes the
 * weight). Needs M a multiple of 16, K and block multiples of 32. */
typedef struct {
    const ath_tensor *x, *w8, *scale, *out;
    int64_t           block, N, M, K;
    const uint8_t    *wp;   /* w8 in panels (ath_fp8_pack, step C11), or NULL */
} fp8j;

#ifdef OPS_HAVE_AVX512
/* The 128 bf16 values a block of scale s gives the magnitudes 0 … 127 of
 * e4m3, (fp8 → f32) × s rounded to nearest even as the kernel rounded each
 * weight until step C11: entries 32 t … 32 t + 31 in lut[t]. */
__attribute__((target("avx512f,avx512bf16")))
static void fp8_lut(__m512 s, __m512i lut[4])
{
    _Alignas(64) uint8_t mag[128];
    for (int i = 0; i < 128; i++)
        mag[i] = (uint8_t)i;
    for (int t = 0; t < 4; t++) {
        const __m512 lo = _mm512_mul_ps(f8x16(mag + 32 * t), s), hi = _mm512_mul_ps(f8x16(mag + 32 * t + 16), s);
        lut[t] = (__m512i)_mm512_cvtne2ps_pbh(hi, lo);
    }
}

/* 32 e4m3 weights of one scale block as bf16, from its table: the
 * magnitude's entry (two 64-entry permutes, the seventh bit picks one), the
 * sign set. Rounding to nearest even is symmetric, so the bits of
 * bf16((fp8 → f32) × s) for either sign. */
__attribute__((target("avx512f,avx512bw"), always_inline))
static inline __m512i fp8x32_lut(const uint8_t *p, const __m512i lut[4])
{
    const __m512i idx = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)p));
    const __m512i lo = _mm512_permutex2var_epi16(lut[0], idx, lut[1]);
    const __m512i hi = _mm512_permutex2var_epi16(lut[2], idx, lut[3]);
    const __m512i v = _mm512_mask_blend_epi16(_mm512_test_epi16_mask(idx, _mm512_set1_epi16(0x40)), lo, hi);
    return _mm512_or_si512(v, _mm512_and_si512(_mm512_slli_epi16(idx, 8), _mm512_set1_epi16((short)0x8000)));
}

__attribute__((target("avx512f,avx512bw,avx512bf16")))
static void fp8_rows(const void *ctx, int64_t b0, int64_t b1)
{
    const fp8j *j = ctx;
    const int64_t K = j->K, M = j->M, N = j->N, SK = j->scale->shape[1], B = j->block;
    const uint16_t *x = j->x->data;
    const uint8_t *wall = j->w8->data;
    for (int64_t b = b0; b < b1; b++) {
        const int64_t m0 = b * 16;
        /* the block's 16 rows share one row of scales (block % 16 == 0) */
        const int64_t srow = (m0 / B) * SK;
        __m512 acc[8];
        __m512i lut[4];
        for (int64_t r = 0; r < N; r++)
            acc[r] = _mm512_setzero_ps();
        /* the next block (16 K bytes, contiguous), 8 lines per step of 32
         * columns: one sequential stream ahead of the 16 rows read now */
        const char *next = m0 + 16 < M ? (const char *)(wall + (m0 + 16) * K) : NULL;
        for (int64_t k0 = 0; k0 < K; k0 += 32) {
            if (k0 % B == 0)   /* step C11: a table per scale block, not a multiply per weight */
                fp8_lut(_mm512_set1_ps(ld(j->scale, srow + k0 / B)), lut);
            if (next)
                for (int l = 0; l < 8; l++)
                    _mm_prefetch(next + (k0 / 32 * 8 + l) * 64, _MM_HINT_T0);
            __m512 v[16];
            const uint8_t *w = wall + m0 * K + k0;
            for (int i = 0; i < 16; i++, w += K)
                v[i] = _mm512_castsi512_ps(fp8x32_lut(w, lut));
            ops_transpose16(v);
            for (int q = 0; q < 16; q++)
                for (int64_t r = 0; r < N; r++) {
                    uint32_t xq;
                    memcpy(&xq, x + r * K + k0 + 2 * q, sizeof xq);
                    acc[r] = _mm512_dpbf16_ps(acc[r], (__m512bh)v[q], (__m512bh)_mm512_set1_epi32((int)xq));
                }
        }
        for (int64_t r = 0; r < N; r++)
            ops_store16(j->out, r * M + m0, acc[r]);
    }
}

/* The same products on w8 in panels (step C11): pair p of 16 rows is one
 * 32-byte load, so no transpose; 12 rows of x per pass over a panel (any
 * number of rows: decode and prompts alike). Each output is still one chain
 * of VDPBF16PS over the pairs in order: the bits of fp8_rows. */
enum { FR = 12 };

__attribute__((target("avx512f,avx512bw,avx512bf16"), always_inline))
static inline void fp8_panel(const fp8j *j, int64_t r0, const int R, int64_t b, const uint8_t *next)
{
    const int64_t K = j->K, M = j->M, SK = j->scale->shape[1], B = j->block;
    const uint16_t *x = (const uint16_t *)j->x->data + r0 * K;
    const uint8_t *pw = j->wp + b * 16 * K;
    const int64_t srow = (b * 16 / B) * SK;
    __m512 acc[FR];
    __m512i lut[4];
#pragma GCC unroll 12
    for (int r = 0; r < R; r++)
        acc[r] = _mm512_setzero_ps();
    for (int64_t k0 = 0; k0 < K; k0 += 32) {
        if (k0 % B == 0)
            fp8_lut(_mm512_set1_ps(ld(j->scale, srow + k0 / B)), lut);
        const uint8_t *c = pw + 16 * k0;   /* columns k0 … k0 + 31 of the 16 rows: 512 bytes */
        if (next)
            for (int l = 0; l < 8; l++)
                _mm_prefetch((const char *)next + 16 * k0 + 64 * l, _MM_HINT_T0);
#pragma GCC unroll 16
        for (int p = 0; p < 16; p++) {
            const __m512bh wv = (__m512bh)fp8x32_lut(c + 32 * p, lut);
#pragma GCC unroll 12
            for (int r = 0; r < R; r++) {
                uint32_t xq;
                memcpy(&xq, x + r * K + k0 + 2 * p, sizeof xq);
                acc[r] = _mm512_dpbf16_ps(acc[r], wv, (__m512bh)_mm512_set1_epi32((int)xq));
            }
        }
    }
#pragma GCC unroll 12
    for (int r = 0; r < R; r++)
        ops_store16(j->out, (r0 + r) * M + b * 16, acc[r]);
}

__attribute__((target("avx512f,avx512bw,avx512bf16")))
static void fp8_panel_any(const fp8j *j, int64_t r0, int R, int64_t b, const uint8_t *next)
{
    switch (R) {
#define FP8_CASE(n) \
    case n: fp8_panel(j, r0, n, b, next); break;
    FP8_CASE(1) FP8_CASE(2) FP8_CASE(3) FP8_CASE(4) FP8_CASE(5) FP8_CASE(6)
    FP8_CASE(7) FP8_CASE(8) FP8_CASE(9) FP8_CASE(10) FP8_CASE(11) FP8_CASE(12)
#undef FP8_CASE
    default: break;
    }
}

/* Panels b0 … b1 − 1, every row of x in passes of FR; the next panel is
 * fetched during the first pass over this one. */
static void fp8_panels(const void *ctx, int64_t b0, int64_t b1)
{
    const fp8j *j = ctx;
    for (int64_t b = b0; b < b1; b++) {
        const uint8_t *next = b + 1 < j->M / 16 ? j->wp + (b + 1) * 16 * j->K : NULL;
        for (int64_t r = 0; r < j->N; r += FR)
            fp8_panel_any(j, r, j->N - r < FR ? (int)(j->N - r) : FR, b, r == 0 ? next : NULL);
    }
}

/* A job's blocks of 16 rows on the path its layout takes. */
static void fp8_blocks(const fp8j *j, int64_t b0, int64_t b1)
{
    if (j->wp)
        fp8_panels(j, b0, b1);
    else
        fp8_rows(j, b0, b1);
}
#endif

/* ---- FP8 weights in panels (step C11) ------------------------------------------- */

size_t ath_fp8_pack_bytes(const ath_tensor *w8)
{
#ifdef OPS_HAVE_AVX512
    if (!w8 || w8->dtype != ATH_DTYPE_F8_E4M3 || w8->ndim != 2 || !ath_tensor_is_contiguous(w8) ||
        w8->shape[0] < 16 || w8->shape[0] % 16 || w8->shape[1] < 32 || w8->shape[1] % 32 || !ops_avx512_bf16())
        return 0;
    return (size_t)(w8->shape[0] * w8->shape[1]);
#else
    (void)w8;
    return 0;
#endif
}

typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    int64_t        K;
} pack8j;

/* Panel b: value k of row i at byte 32 (k / 2) + 2 i + k mod 2 of the panel. */
static void pack8_panels(const void *ctx, int64_t b0, int64_t b1)
{
    const pack8j *j = ctx;
    const int64_t K = j->K;
    for (int64_t b = b0; b < b1; b++) {
        const uint8_t *src = j->src + b * 16 * K;
        uint8_t *dst = j->dst + b * 16 * K;
        for (int i = 0; i < 16; i++)
            for (int64_t k = 0; k < K; k += 2) {
                dst[16 * k + 2 * i] = src[i * K + k];
                dst[16 * k + 2 * i + 1] = src[i * K + k + 1];
            }
    }
}

ath_status ath_fp8_pack(const ath_tensor *w8, void *dst, ath_pool *pool)
{
    if (!ath_fp8_pack_bytes(w8) || !dst || (uintptr_t)dst % 64)
        return ops_fail(ATH_ERR_INVALID_ARG, "fp8_pack", "w8 is not packed (F8_E4M3 [M, K], M a multiple of 16, K "
                                                         "of 32, AVX512_BF16) or dst is not aligned to 64 bytes");
    const pack8j j = {.src = w8->data, .dst = dst, .K = w8->shape[1]};
    ops_par_rows(pool, w8->shape[0] / 16, (double)ath_tensor_nbytes(w8), pack8_panels, &j);
    return ATH_OK;
}

ath_status ath_matmul_fp8_fast(const ath_tensor *x, const ath_tensor *w8, const void *packed, const ath_tensor *scale,
                               int64_t block, ath_tensor *out, ath_pool *pool, ath_arena *scratch)
{
#ifdef OPS_HAVE_AVX512
    const bool pk = packed && ath_fp8_pack_bytes(w8);
    if (ops_avx512_bf16() && x && w8 && out && x->dtype == ATH_DTYPE_BF16 && x->ndim == 2 && w8->ndim == 2 &&
        (x->shape[0] <= 8 || pk) && w8->shape[0] % 16 == 0 && w8->shape[1] % 32 == 0 && block % 32 == 0 &&
        block % 16 == 0 && x->shape[1] == w8->shape[1]) {
        static const char op[] = "matmul_fp8";
        ATH_CHECK(ops_tensor(w8, ATH_DTYPE_F8_E4M3, op, "w"));
        ATH_CHECK(ops_float(scale, op, "scale"));
        ATH_CHECK(ops_tensor(x, ATH_DTYPE_BF16, op, "x"));
        ATH_CHECK(ops_float(out, op, "out"));
        if (scale->ndim != 2 || scale->shape[0] != (w8->shape[0] + block - 1) / block ||
            scale->shape[1] != (w8->shape[1] + block - 1) / block || out->ndim != 2 || out->shape[0] != x->shape[0] ||
            out->shape[1] != w8->shape[0])
            return ops_fail(ATH_ERR_INVALID_ARG, op, "scale [M / block, K / block], out [N, M]");
        const fp8j j = {x, w8, scale, out, block, x->shape[0], w8->shape[0], w8->shape[1], pk ? packed : NULL};
        ops_par_rows(pool, j.M / 16, 2.0 * (double)j.N * (double)j.M * (double)j.K, pk ? fp8_panels : fp8_rows, &j);
        return ATH_OK;
    }
#endif
    ath_tensor w;
    const ath_arena_pos mark = scratch ? ath_arena_mark(scratch) : (ath_arena_pos){0};
    ath_status st = dequant_into(w8, scale, block, scratch, pool, true, &w);
    if (st == ATH_OK)
        st = ath_matmul_fast(x, &w, out, pool, scratch);
    if (scratch)
        ath_arena_reset(scratch, mark);
    return st;
}

/* ---- the indexer of sparse attention (step C9; Qwen4MoeTextIndexerSelector) -------- */

/* The k-th largest of v[0 … n) (k from 1), reordering v: quickselect with a
 * middle pivot, linear on average. */
static float kth_largest(float *v, int64_t n, int64_t k)
{
    int64_t lo = 0, hi = n - 1, want = k - 1;   /* index in descending order */
    while (lo < hi) {
        const float pivot = v[lo + (hi - lo) / 2];
        int64_t i = lo, j = hi;
        while (i <= j) {
            while (v[i] > pivot)
                i++;
            while (v[j] < pivot)
                j--;
            if (i <= j) {
                const float t = v[i];
                v[i++] = v[j];
                v[j--] = t;
            }
        }
        if (want <= j)
            hi = j;
        else if (want >= i)
            lo = i;
        else
            return v[want];
    }
    return v[want];
}

ath_status ath_index_topk_ref(const ath_tensor *q, const ath_tensor *k, int64_t n_groups, int64_t budget,
                              int32_t *out, int64_t *n_out, float *scores)
{
    static const char op[] = "index_topk";
    ATH_CHECK(ops_float(q, op, "q"));
    ATH_CHECK(ops_float(k, op, "k"));
    if (q->ndim != 2 || k->ndim != 2 || q->shape[1] != k->shape[1] || n_groups < 0 || n_groups > k->shape[0] ||
        budget < 1 || !out || !n_out || !scores)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "q [heads, D], k [groups, D], n_groups ≤ groups, out and scores");
    const int64_t H = q->shape[0], D = q->shape[1];
    const float root = sqrtf((float)D);
    for (int64_t g = 0; g < n_groups; g++) {   /* Σ over heads of relu(q_h · k_g), fp32, / √D */
        float s = 0.0f;
        for (int64_t h = 0; h < H; h++) {
            float d = 0.0f;
            for (int64_t i = 0; i < D; i++)
                d += ld(q, h * D + i) * ld(k, g * D + i);
            s += d > 0.0f ? d : 0.0f;
        }
        scores[g] = s / root;
    }
    int64_t m = 0;
    if (n_groups <= budget) {
        for (int64_t g = 0; g < n_groups; g++)
            out[m++] = (int32_t)g;
    } else {
        /* every group above the budget-th largest score, then the ones equal
         * to it in order of ids until the budget */
        float *work = scores + n_groups;
        memcpy(work, scores, (size_t)n_groups * sizeof *work);
        const float th = kth_largest(work, n_groups, budget);
        int64_t above = 0;
        for (int64_t g = 0; g < n_groups; g++)
            above += scores[g] > th;
        int64_t equal = budget - above;
        for (int64_t g = 0; g < n_groups; g++)
            if (scores[g] > th || (scores[g] == th && equal-- > 0))
                out[m++] = (int32_t)g;
    }
    *n_out = m;
    return ATH_OK;
}

/* ---- several FP8 matmuls in one run of the pool (step C9: a layer's experts) -------- */

typedef struct {
    const fp8j *jobs;
    int32_t     n;
    int64_t     blocks;   /* Σ M / 16 */
} fp8many;

#ifdef OPS_HAVE_AVX512
/* Blocks b0 … b1 − 1 of the concatenated jobs' blocks of 16 rows. */
static void fp8_many_rows(const void *ctx, int64_t b0, int64_t b1)
{
    const fp8many *mj = ctx;
    int64_t base = 0;
    for (int32_t i = 0; i < mj->n && b0 < b1; i++) {
        const int64_t nb = mj->jobs[i].M / 16;
        if (b0 < base + nb) {
            const int64_t e = b1 < base + nb ? b1 : base + nb;
            fp8_blocks(&mj->jobs[i], b0 - base, e - base);
            b0 = e;
        }
        base += nb;
    }
}
#endif

ath_status ath_matmul_fp8_many(int32_t n, const ath_tensor *const *x, const ath_tensor *const *w8,
                               const void *const *packed, const ath_tensor *const *scale, int64_t block,
                               ath_tensor *const *out, ath_pool *pool, ath_arena *scratch)
{
    if (n < 0 || (n && (!x || !w8 || !scale || !out)))
        return ops_fail(ATH_ERR_INVALID_ARG, "matmul_fp8", "n matmuls: x, w, scale and out arrays");
#ifdef OPS_HAVE_AVX512
    bool fused = ops_avx512_bf16() && block % 32 == 0;
    for (int32_t i = 0; fused && i < n; i++)
        fused = x[i]->dtype == ATH_DTYPE_BF16 && x[i]->ndim == 2 && w8[i]->ndim == 2 &&
                (x[i]->shape[0] <= 8 || (packed && packed[i] && ath_fp8_pack_bytes(w8[i]))) &&
                w8[i]->shape[0] % 16 == 0 && w8[i]->shape[1] % 32 == 0 && x[i]->shape[1] == w8[i]->shape[1];
    if (fused && n > 0) {
        if (!scratch)
            return ops_fail(ATH_ERR_INVALID_ARG, "matmul_fp8", "several matmuls need a scratch arena");
        const ath_arena_pos mark = ath_arena_mark(scratch);
        fp8j *jobs = ath_arena_alloc(scratch, (size_t)n * sizeof *jobs, _Alignof(fp8j));
        if (!jobs)
            return ATH_ERR_NOMEM;
        int64_t blocks = 0;
        double work = 0;
        for (int32_t i = 0; i < n; i++) {
            static const char op[] = "matmul_fp8";
            ATH_CHECK(ops_tensor(w8[i], ATH_DTYPE_F8_E4M3, op, "w"));
            ATH_CHECK(ops_float(scale[i], op, "scale"));
            ATH_CHECK(ops_tensor(x[i], ATH_DTYPE_BF16, op, "x"));
            ATH_CHECK(ops_float(out[i], op, "out"));
            if (scale[i]->ndim != 2 || scale[i]->shape[0] != (w8[i]->shape[0] + block - 1) / block ||
                scale[i]->shape[1] != (w8[i]->shape[1] + block - 1) / block || out[i]->ndim != 2 ||
                out[i]->shape[0] != x[i]->shape[0] || out[i]->shape[1] != w8[i]->shape[0])
                return ops_fail(ATH_ERR_INVALID_ARG, op, "scale [M / block, K / block], out [N, M]");
            const uint8_t *pk = packed && packed[i] && ath_fp8_pack_bytes(w8[i]) ? packed[i] : NULL;
            jobs[i] = (fp8j){x[i], w8[i], scale[i], out[i], block, x[i]->shape[0], w8[i]->shape[0], w8[i]->shape[1], pk};
            blocks += jobs[i].M / 16;
            work += 2.0 * (double)jobs[i].N * (double)jobs[i].M * (double)jobs[i].K;
        }
        const fp8many mj = {jobs, n, blocks};
        ops_par_rows(pool, blocks, work, fp8_many_rows, &mj);
        ath_arena_reset(scratch, mark);
        return ATH_OK;
    }
#endif
    for (int32_t i = 0; i < n; i++)
        ATH_CHECK(ath_matmul_fp8_fast(x[i], w8[i], packed ? packed[i] : NULL, scale[i], block, out[i], pool, scratch));
    return ATH_OK;
}
