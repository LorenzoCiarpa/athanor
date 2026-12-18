/* matmul.c: dense matrix product against a weight in checkpoint layout. See ops.h.
 *
 * The weight is [M, K], one output feature per row, as nn.Linear stores it:
 * out = x · wᵀ. Each output element is one dot product accumulated in fp32.
 * The order of its terms depends on the dtypes (step C2):
 *
 *   x and w both bf16   the order of the CPU's bf16 dot product (AVX512_BF16,
 *                       VDPBF16PS), which runs it twice as fast as fp32: the
 *                       terms in pairs (k, k + 1) for even k, in order of k,
 *                       the odd term of each pair first; each step adds the
 *                       exact product to the sum and rounds once; values
 *                       below 2^-126 (inputs, and each rounded sum) become
 *                       zero. With K odd the last pair is (K − 1, a zero).
 *   anything else       in order of k, a rounded product then a rounded sum.
 *
 * dp_step() is one step of the first order in C, the same bits as the
 * instruction (checked against it on 192 million random and boundary cases
 * on 2026-12-17), so the reference and every fast path agree on any CPU; a
 * CPU without AVX512_BF16 runs it in scalar code.
 *
 * Two versions compute the same sums with the same bits: the reference, one
 * output at a time, and ath_matmul_fast below.
 */
#include "ops/check.h"
#include "ops/ops.h"
#include "ops/simd.h"

#include <math.h>

static const char op[] = "matmul";

/* Arguments of both versions: N rows of x, M outputs, K terms per sum. */
static ath_status check(const ath_tensor *x, const ath_tensor *w, const ath_tensor *out, int64_t *N, int64_t *M,
                        int64_t *K)
{
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(ops_float(w, op, "w"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (x->ndim < 1 || w->ndim != 2 || out->ndim != x->ndim)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "shapes must be x [..., K], w [M, K], out [..., M]");
    *K = ops_last(x);
    *M = w->shape[0];
    *N = ops_rows(x);
    if (w->shape[1] != *K || ops_last(out) != *M)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "x [..., %lld], w [%lld, %lld], out [..., %lld]",
                        (long long)*K, (long long)w->shape[0], (long long)w->shape[1],
                        (long long)ops_last(out));
    for (int32_t i = 0; i + 1 < x->ndim; i++)
        if (out->shape[i] != x->shape[i])
            return ops_fail(ATH_ERR_INVALID_ARG, op, "out must have the leading dimensions of x");
    return ATH_OK;
}

/* ---- the bf16 × bf16 order ------------------------------------------------------ */

static inline bool pairs_order(const ath_tensor *x, const ath_tensor *w)
{
    return x->dtype == ATH_DTYPE_BF16 && w->dtype == ATH_DTYPE_BF16;
}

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
static float dot_pairs(const uint16_t *x, const uint16_t *w, int64_t K)
{
#if defined(__x86_64__) && defined(__GNUC__)
    if (ops_fma())
        return dot_pairs_fma(x, w, K);
#endif
    return dot_pairs_soft(x, w, K);
}

ath_status ath_matmul_ref(const ath_tensor *x, const ath_tensor *w, ath_tensor *out)
{
    int64_t N, M, K;
    ATH_CHECK(check(x, w, out, &N, &M, &K));

    if (pairs_order(x, w)) {
        const uint16_t *xb = x->data, *wb = w->data;
        for (int64_t r = 0; r < N; r++)
            for (int64_t m = 0; m < M; m++)
                st(out, r * M + m, dot_pairs(xb + r * K, wb + m * K, K));
        return ATH_OK;
    }
    for (int64_t r = 0; r < N; r++)
        for (int64_t m = 0; m < M; m++) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; k++)
                acc += ld(x, r * K + k) * ld(w, m * K + k);
            st(out, r * M + m, acc);
        }
    return ATH_OK;
}

/* ---- ath_matmul_fast ---------------------------------------------------------
 *
 * The reference is slow because it waits: each output is one chain of fp32
 * additions, and every addition needs the result of the previous one, so a
 * core finishes one addition every few cycles while it could start several
 * per cycle. The fast paths compute many outputs together, each still its
 * own chain in the reference's order, so every output keeps the reference's
 * bits; each output is computed by one thread, so the number of threads
 * changes the time and nothing else. tests/test_ops.c and
 * tests/test_golden.c compare the paths with the reference bit for bit.
 *
 * For bf16 × bf16 (the forward pass in bf16):
 *
 *   pairs tiles  (AVX512_BF16, N >= 8, a scratch arena) a tile of 16 rows of
 *                x × 16 outputs in 16 registers, one VDPBF16PS per row and
 *                pair of k: the weights' pairs (16 outputs) are the vector,
 *                the row's pair a broadcast. x and the weights are packed
 *                once per call into [pairs][16] (32-bit pairs), in scratch.
 *   pairs rows   (AVX512_BF16, decode and short prompts) blocks of 16
 *                weight rows read in the checkpoint layout, 16 pairs × 16
 *                rows transposed in registers so that a register holds one
 *                pair of 16 outputs; every row of x (fewer than 8) has its
 *                register of 16 outputs. Decode streams every weight from
 *                RAM once per token, so this path runs at memory speed.
 *   scalar       (without AVX512_BF16) dot_pairs per output.
 *
 * For the other dtypes (the f32 forward pass, the tests):
 *
 *   rows   CHAINS outputs per thread in scalar code, every row of x over one
 *          block of CHAINS weight rows before the next block.
 *   tiles  (AVX-512, N >= 8, a scratch arena) a tile of 16 rows × 16 outputs
 *          in 16 registers, lane i of register l output i of row l: per k a
 *          load of 16 weights (packed as [K][16] fp32) and, per row, a
 *          multiply by a broadcast of x (packed as [K][16]) and an add; no
 *          fused multiply-add, which would round once where the reference
 *          rounds twice.
 *
 * Both tiles paths run, per task, a group of tiles of x that fits in L2
 * against a range of panels of weights. The packing lives in scratch and is
 * gone when the call returns: the weights keep the checkpoint layout.
 */
enum { CHAINS = 8 };

/* Multiply-adds below which waking the pool costs more than it saves. */
#define MIN_WORK_PER_RUN 262144.0

/* Tasks per thread. The pool hands tasks to whichever thread is free
 * (core/threads.h), so with several tasks per thread a core slowed by other
 * work runs fewer of them, instead of holding up the run with a share as
 * large as the others'. Step C1 chose 4; with the vector paths of step C2,
 * 16 evens out the end of a run better (A/B: decode +1.5 %, prefill of 2048
 * tokens +3 %, with 8 in between). */
enum { TASKS_PER_THREAD = 16 };

typedef struct {
    const ath_tensor *x, *w, *out;
    int64_t           N, M, K;
    int64_t           blocks;      /* rows paths: blocks of outputs                    */
    int64_t           tiles;       /* tiles paths: ceil(N / 16) tiles of x             */
    int64_t           panels;      /* tiles paths: M / 16 panels of weights            */
    int64_t           group_tiles, groups;   /* tiles paths: tiles per group, groups   */
    int64_t           pgroups;     /* tiles paths: ranges of panels                    */
    int64_t           kp;          /* pairs tiles: ceil(K / 2) pairs                   */
    void             *xp;          /* tiles paths: x packed                            */
    void             *wp;          /* tiles paths: weights packed                      */
    const uint32_t   *wpk;         /* the weight's packed copy (step C4), or NULL      */
    bool              xp_ready;    /* tiles paths: xp already holds x packed (C4)      */
} job;

/* Tasks for `units` units of work on pool: several per thread, at most one
 * per unit, one alone under MIN_WORK_PER_RUN multiply-adds. */
static int32_t tasks_for(const job *j, ath_pool *pool, int64_t units)
{
    const int64_t threads = ath_pool_threads(pool);
    int64_t n = threads > 1 ? threads * TASKS_PER_THREAD : 1;
    if (n > units)
        n = units;
    if (n > 1 && (double)j->N * (double)j->M * (double)j->K < MIN_WORK_PER_RUN)
        n = 1;
    return n > 0 ? (int32_t)n : 1;
}

/* ---- the rows path ---------------------------------------------------------- */

/* Outputs m .. m + CHAINS − 1 of every row of x, for x in f32 and weights in
 * bf16. The inner loop has no branch, so the compiler unrolls it and keeps
 * the CHAINS accumulators in registers. */
static void block_bf16(const job *j, int64_t m)
{
    const int64_t K = j->K;
    const uint16_t *w = (const uint16_t *)j->w->data + m * K;
    for (int64_t r = 0; r < j->N; r++) {
        float acc[CHAINS] = {0};
        for (int64_t k = 0; k < K; k++) {
            const float xv = ld(j->x, r * K + k);
            for (int i = 0; i < CHAINS; i++)
                acc[i] += xv * ath_bf16_to_f32(w[i * K + k]);
        }
        for (int i = 0; i < CHAINS; i++)
            st(j->out, r * j->M + m + i, acc[i]);
    }
}

/* Outputs m0 .. m1 − 1 one at a time, as the reference: the bf16 × bf16
 * order without AVX512_BF16, the last block when M is not a multiple of
 * CHAINS, and weights in f32 (only the tests have them). */
static void one_at_a_time(const job *j, int64_t m0, int64_t m1)
{
    const int64_t K = j->K;
    if (pairs_order(j->x, j->w)) {
        const uint16_t *x = j->x->data, *w = j->w->data;
        for (int64_t r = 0; r < j->N; r++)
            for (int64_t m = m0; m < m1; m++)
                st(j->out, r * j->M + m, dot_pairs(x + r * K, w + m * K, K));
        return;
    }
    for (int64_t r = 0; r < j->N; r++)
        for (int64_t m = m0; m < m1; m++) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; k++)
                acc += ld(j->x, r * K + k) * ld(j->w, m * K + k);
            st(j->out, r * j->M + m, acc);
        }
}

/* Task t of n: a contiguous range of blocks of CHAINS outputs. */
static void rows_task(void *ctx, int32_t t, int32_t n)
{
    const job *j = ctx;
    for (int64_t b = j->blocks * t / n; b < j->blocks * (t + 1) / n; b++) {
        const int64_t m = b * CHAINS;
        if (m + CHAINS <= j->M && j->w->dtype == ATH_DTYPE_BF16 && !pairs_order(j->x, j->w))
            block_bf16(j, m);
        else
            one_at_a_time(j, m, m + CHAINS <= j->M ? m + CHAINS : j->M);
    }
}

/* ---- the vector paths (AVX-512) ------------------------------------------------- */

#ifdef OPS_HAVE_AVX512
#define HAVE_TILES 1

enum { TILE = 16, PANEL = 16, TILE_MIN_ROWS = 8 };

/* Bytes of packed x a group of tiles may take, so that the group and one
 * panel of weights stay in a core's L2 (1 MB on Zen 5) while every panel of
 * the task passes over the group. */
#define GROUP_BYTES (512.0 * 1024.0)

/* Groups of tiles that fit GROUP_BYTES, and enough ranges of panels for
 * TASKS_PER_THREAD tasks per thread. */
static void plan_groups(job *j, ath_pool *pool, int64_t bytes_per_tile)
{
    const int64_t threads = ath_pool_threads(pool);
    j->group_tiles = (int64_t)(GROUP_BYTES / (double)bytes_per_tile);
    j->group_tiles = j->group_tiles < 1 ? 1 : j->group_tiles;
    j->groups = (j->tiles + j->group_tiles - 1) / j->group_tiles;
    const int64_t want = threads > 1 ? threads * TASKS_PER_THREAD : 1;
    j->pgroups = (want + j->groups - 1) / j->groups;
    j->pgroups = j->pgroups > j->panels ? j->panels : j->pgroups;
}

/* The tiles and panels of task t of a run planned by plan_groups. */
static void task_range(const job *j, int32_t t, int64_t *tile0, int64_t *tile1, int64_t *p0, int64_t *p1)
{
    const int64_t g = t % j->groups, pg = t / j->groups;
    *tile0 = g * j->group_tiles;
    *tile1 = *tile0 + j->group_tiles < j->tiles ? *tile0 + j->group_tiles : j->tiles;
    *p0 = j->panels * pg / j->pgroups;
    *p1 = j->panels * (pg + 1) / j->pgroups;
}

/* The rows of a tile, 16 outputs per register, into out. */
__attribute__((target("avx512f"), always_inline))
static inline void store_tile(const job *j, int64_t tile, int64_t m0, const __m512 *acc)
{
    const int64_t r0 = tile * TILE, rows = j->N - r0 < TILE ? j->N - r0 : TILE;
    for (int64_t l = 0; l < rows; l++)
        ops_store16(j->out, (r0 + l) * j->M + m0, acc[l]);
}

/* -- fp32 tiles (x or w in f32) -- */

/* dst[k * 16 + l] = t[row0 + l, k] in fp32 for l < rows, 0 for the rows
 * past them: 16 rows of a [*, K] tensor interleaved by k. */
__attribute__((target("avx512f")))
static void pack16(const ath_tensor *t, int64_t row0, int64_t rows, int64_t K, float *dst)
{
    int64_t k0 = 0;
    for (; k0 + 16 <= K; k0 += 16) {
        __m512 r[16];
        for (int64_t l = 0; l < 16; l++)
            r[l] = l < rows ? ops_load16(t, (row0 + l) * K + k0) : _mm512_setzero_ps();
        ops_transpose16(r);
        for (int k = 0; k < 16; k++)
            _mm512_store_ps(dst + (k0 + k) * 16, r[k]);
    }
    for (int64_t k = k0; k < K; k++)
        for (int64_t l = 0; l < 16; l++)
            dst[k * 16 + l] = l < rows ? ld(t, (row0 + l) * K + k) : 0.0f;
}

static void pack_x_task(void *ctx, int32_t t, int32_t n)
{
    const job *j = ctx;
    for (int64_t tile = j->tiles * t / n; tile < j->tiles * (t + 1) / n; tile++) {
        const int64_t r0 = tile * TILE;
        pack16(j->x, r0, j->N - r0 < TILE ? j->N - r0 : TILE, j->K, (float *)j->xp + (size_t)(tile * j->K * TILE));
    }
}

static void pack_w_task(void *ctx, int32_t t, int32_t n)
{
    const job *j = ctx;
    for (int64_t p = j->panels * t / n; p < j->panels * (t + 1) / n; p++)
        pack16(j->w, p * PANEL, PANEL, j->K, (float *)j->wp + (size_t)(p * j->K * PANEL));
}

/* acc[l], lane i: Σ_k wp[k][i] · xp[k][l], in order of k, one chain per lane:
 * a rounded product (the reference's x · w: the product does not depend on
 * the order of its factors) and a rounded sum. */
__attribute__((target("avx512f"), always_inline))
static inline void tile_16x16(const float *xp, const float *wp, int64_t K, __m512 *acc)
{
#pragma GCC unroll 16
    for (int l = 0; l < TILE; l++)
        acc[l] = _mm512_setzero_ps();
    for (int64_t k = 0; k < K; k++) {
        const __m512 wv = _mm512_load_ps(wp + k * PANEL);
        const float *xk = xp + k * TILE;
#pragma GCC unroll 16
        for (int l = 0; l < TILE; l++)
            acc[l] = _mm512_add_ps(acc[l], _mm512_mul_ps(wv, _mm512_set1_ps(xk[l])));
    }
}

__attribute__((target("avx512f")))
static void tiles_task(void *ctx, int32_t t, int32_t n)
{
    (void)n;
    const job *j = ctx;
    int64_t tile0, tile1, p0, p1;
    task_range(j, t, &tile0, &tile1, &p0, &p1);
    for (int64_t p = p0; p < p1; p++)
        for (int64_t tile = tile0; tile < tile1; tile++) {
            __m512 acc[TILE];
            tile_16x16((const float *)j->xp + (size_t)(tile * j->K * TILE),
                       (const float *)j->wp + (size_t)(p * j->K * PANEL), j->K, acc);
            store_tile(j, tile, p * PANEL, acc);
        }
}

/* -- bf16 pairs (x and w in bf16, AVX512_BF16) -- */

/* The pair (k, k + 1) of a bf16 row as 32 bits, k + 1 past K giving zero. */
static inline uint32_t pair_at(const uint16_t *row, int64_t k, int64_t K)
{
    return (uint32_t)row[k] | (k + 1 < K ? (uint32_t)row[k + 1] << 16 : 0u);
}

/* dst[p * 16 + l] = pair p of row row0 + l of a bf16 [*, K] tensor, for
 * l < rows, zero past them: 16 rows interleaved by pair. */
__attribute__((target("avx512f")))
static void pack_pairs16(const uint16_t *t, int64_t row0, int64_t rows, int64_t K, uint32_t *dst)
{
    const int64_t kp = (K + 1) / 2;
    int64_t p0 = 0;
    for (; 2 * (p0 + 16) <= K; p0 += 16) {
        __m512 r[16];
        for (int64_t l = 0; l < 16; l++)
            r[l] = l < rows ? _mm512_loadu_ps((const float *)(t + (row0 + l) * K + 2 * p0)) : _mm512_setzero_ps();
        ops_transpose16(r);
        for (int q = 0; q < 16; q++)
            _mm512_store_ps((float *)(dst + (p0 + q) * 16), r[q]);
    }
    for (int64_t p = p0; p < kp; p++)
        for (int64_t l = 0; l < 16; l++)
            dst[p * 16 + l] = l < rows ? pair_at(t + (row0 + l) * K, 2 * p, K) : 0u;
}

static void pack_x_pairs_task(void *ctx, int32_t t, int32_t n)
{
    const job *j = ctx;
    for (int64_t tile = j->tiles * t / n; tile < j->tiles * (t + 1) / n; tile++) {
        const int64_t r0 = tile * TILE;
        pack_pairs16(j->x->data, r0, j->N - r0 < TILE ? j->N - r0 : TILE, j->K,
                     (uint32_t *)j->xp + (size_t)(tile * j->kp * TILE));
    }
}

static void pack_w_pairs_task(void *ctx, int32_t t, int32_t n)
{
    const job *j = ctx;
    for (int64_t p = j->panels * t / n; p < j->panels * (t + 1) / n; p++)
        pack_pairs16(j->w->data, p * PANEL, PANEL, j->K, (uint32_t *)j->wp + (size_t)(p * j->kp * PANEL));
}

/* acc[l], lane i: the bf16 × bf16 sum of row l of the tile and output i of
 * the panel, one VDPBF16PS per row and pair. */
__attribute__((target("avx512f,avx512bf16"), always_inline))
static inline void tile_pairs(const uint32_t *xp, const uint32_t *wp, int64_t kp, __m512 *acc)
{
#pragma GCC unroll 16
    for (int l = 0; l < TILE; l++)
        acc[l] = _mm512_setzero_ps();
    for (int64_t p = 0; p < kp; p++) {
        const __m512bh wv = (__m512bh)_mm512_load_si512(wp + p * PANEL);
        const uint32_t *xk = xp + p * TILE;
#pragma GCC unroll 16
        for (int l = 0; l < TILE; l++)
            acc[l] = _mm512_dpbf16_ps(acc[l], wv, (__m512bh)_mm512_set1_epi32((int)xk[l]));
    }
}

__attribute__((target("avx512f,avx512bf16")))
static void pairs_tiles_task(void *ctx, int32_t t, int32_t n)
{
    (void)n;
    const job *j = ctx;
    int64_t tile0, tile1, p0, p1;
    task_range(j, t, &tile0, &tile1, &p0, &p1);
    for (int64_t p = p0; p < p1; p++)
        for (int64_t tile = tile0; tile < tile1; tile++) {
            __m512 acc[TILE];
            tile_pairs((const uint32_t *)j->xp + (size_t)(tile * j->kp * TILE),
                       (const uint32_t *)j->wp + (size_t)(p * j->kp * PANEL), j->kp, acc);
            store_tile(j, tile, p * PANEL, acc);
        }
}

/* Rows of x (fewer than TILE_MIN_ROWS) against blocks of 16 weight rows in
 * the checkpoint layout: per 16 pairs, the 16 rows' pairs transposed so that
 * register q holds pair q of the 16 outputs, then one VDPBF16PS per row of x
 * and pair. The pairs past the last 16 continue in dp_step, lane by lane. */
__attribute__((target("avx512f,avx512bf16,fma")))
static void pairs_rows(const job *j, int64_t b0, int64_t b1)
{
    const int64_t K = j->K, M = j->M, N = j->N;
    const uint16_t *x = j->x->data, *wall = j->w->data;
    for (int64_t b = b0; b < b1; b++) {
        const int64_t m0 = b * 16;
        const uint16_t *w = wall + m0 * K;
        __m512 acc[TILE_MIN_ROWS];
        for (int64_t r = 0; r < N; r++)
            acc[r] = _mm512_setzero_ps();
        /* the next block's 32 K bytes, in order, a share per step: the
         * memory sees one sequential stream instead of 16 rows at once */
        const char *next = (const char *)(w + 16 * K);
        const int64_t lines = K / 2, steps = K / 32 > 0 ? K / 32 : 1, per = (lines + steps - 1) / steps;
        int64_t p0 = 0;
        for (; 2 * (p0 + 16) <= K; p0 += 16) {
            const int64_t l0 = (p0 / 16) * per;
            for (int64_t l = l0; l < l0 + per && l < lines; l++)
                _mm_prefetch(next + l * 64, _MM_HINT_T1);
            __m512 v[16];
            for (int i = 0; i < 16; i++)
                v[i] = _mm512_loadu_ps((const float *)(w + i * K + 2 * p0));
            ops_transpose16(v);
            for (int q = 0; q < 16; q++)
                for (int64_t r = 0; r < N; r++) {
                    uint32_t xq;
                    memcpy(&xq, x + r * K + 2 * (p0 + q), sizeof xq);
                    acc[r] = _mm512_dpbf16_ps(acc[r], (__m512bh)v[q], (__m512bh)_mm512_set1_epi32((int)xq));
                }
        }
        for (int64_t r = 0; r < N; r++) {
            if (2 * p0 < K) {   /* the last pairs, as dot_pairs continues them */
                _Alignas(64) float a[16];
                _mm512_store_ps(a, acc[r]);
                const uint16_t *xr = x + r * K;
                for (int i = 0; i < 16; i++) {
                    const uint16_t *wr = w + i * K;
                    for (int64_t k = 2 * p0; k < K; k += 2) {
                        const float x1 = k + 1 < K ? ath_bf16_to_f32(xr[k + 1]) : 0.0f;
                        const float w1 = k + 1 < K ? ath_bf16_to_f32(wr[k + 1]) : 0.0f;
                        a[i] = dp_step_fma(a[i], x1, w1);
                        a[i] = dp_step_fma(a[i], ath_bf16_to_f32(xr[k]), ath_bf16_to_f32(wr[k]));
                    }
                }
                acc[r] = _mm512_load_ps(a);
            }
            ops_store16(j->out, r * M + m0, acc[r]);
        }
    }
}

/* The rows path on a packed weight (step C4): block b is panel b, its kp
 * pairs of 16 outputs in order, so a register load is pair p of the 16
 * outputs, without transposes, and the panel is one stream. The last pair's
 * high half is zero past K: dp_step on it adds a zero product, as dot_pairs
 * does. */
__attribute__((target("avx512f,avx512bf16")))
static void pairs_rows_packed(const job *j, int64_t b0, int64_t b1)
{
    const int64_t K = j->K, M = j->M, N = j->N, kp = j->kp;
    const uint16_t *x = j->x->data;
    for (int64_t b = b0; b < b1; b++) {
        const uint32_t *w = j->wpk + b * kp * 16;
        __m512 acc[TILE_MIN_ROWS];
        for (int64_t r = 0; r < N; r++)
            acc[r] = _mm512_setzero_ps();
        /* the next panel, a share per 16 pairs, as pairs_rows prefetches */
        const char *next = (const char *)(w + kp * 16);
        const int64_t steps = (kp + 15) / 16, per = (kp + steps - 1) / steps;
        for (int64_t p0 = 0; p0 < kp; p0 += 16) {
            const int64_t l0 = (p0 / 16) * per;
            for (int64_t l = l0; l < l0 + per && l < kp && b + 1 < b1; l++)
                _mm_prefetch(next + l * 64, _MM_HINT_T1);
            const int64_t pe = p0 + 16 < kp ? p0 + 16 : kp;
            for (int64_t p = p0; p < pe; p++) {
                const __m512bh wv = (__m512bh)_mm512_load_si512(w + p * 16);
                for (int64_t r = 0; r < N; r++)
                    acc[r] = _mm512_dpbf16_ps(acc[r], wv, (__m512bh)_mm512_set1_epi32((int)pair_at(x + r * K, 2 * p, K)));
            }
        }
        for (int64_t r = 0; r < N; r++)
            ops_store16(j->out, r * M + b * 16, acc[r]);
    }
}

static void pairs_rows_task(void *ctx, int32_t t, int32_t n)
{
    const job *j = ctx;
    if (j->wpk)
        pairs_rows_packed(j, j->blocks * t / n, j->blocks * (t + 1) / n);
    else
        pairs_rows(j, j->blocks * t / n, j->blocks * (t + 1) / n);
}

/* Several matmuls in one run: the blocks of all of them, numbered in order,
 * split into ranges. */
typedef struct {
    const job *jobs;
    int32_t    n;
    int64_t    blocks;   /* of all the jobs */
} multi;

static void pairs_rows_multi_task(void *ctx, int32_t t, int32_t n)
{
    const multi *mu = ctx;
    int64_t u0 = mu->blocks * t / n, u1 = mu->blocks * (t + 1) / n, base = 0;
    for (int32_t i = 0; i < mu->n && u0 < u1; i++) {
        const job *j = &mu->jobs[i];
        if (u0 < base + j->blocks) {
            const int64_t e = u1 < base + j->blocks ? u1 : base + j->blocks;
            if (j->wpk)
                pairs_rows_packed(j, u0 - base, e - base);
            else
                pairs_rows(j, u0 - base, e - base);
            u0 = e;
        }
        base += j->blocks;
    }
}

/* The vector paths, if one applies: true when it ran. */
static bool run_vector(job *j, ath_pool *pool, ath_arena *scratch)
{
    const bool pairs = pairs_order(j->x, j->w);
    if ((pairs ? !ops_avx512_bf16() : !ops_avx512()) || j->M < PANEL)
        return false;
    j->kp = (j->K + 1) / 2;
    if (!pairs)
        j->wpk = NULL;
    if (pairs && j->N < TILE_MIN_ROWS) {   /* decode and short prompts */
        j->blocks = j->M / 16;
        ath_pool_run(pool, tasks_for(j, pool, j->blocks), pairs_rows_task, j);
    } else {
        if (!scratch || j->N < TILE_MIN_ROWS)
            return false;
        j->tiles = (j->N + TILE - 1) / TILE;
        j->panels = j->M / PANEL;
        const int64_t steps = pairs ? j->kp : j->K;   /* 4-byte values per row of a packed tile */
        if (!j->xp_ready)
            j->xp = ath_arena_alloc(scratch, (size_t)(j->tiles * steps * TILE) * 4, 64);
        j->wp = j->wpk ? (void *)j->wpk : ath_arena_alloc(scratch, (size_t)(j->panels * steps * PANEL) * 4, 64);
        if (!j->xp || !j->wp)
            return false;
        plan_groups(j, pool, steps * TILE * 4);
        if (!j->xp_ready)
            ath_pool_run(pool, tasks_for(j, pool, j->tiles), pairs ? pack_x_pairs_task : pack_x_task, j);
        if (!j->wpk)
            ath_pool_run(pool, tasks_for(j, pool, j->panels), pairs ? pack_w_pairs_task : pack_w_task, j);
        ath_pool_run(pool, (int32_t)(j->groups * j->pgroups), pairs ? pairs_tiles_task : tiles_task, j);
    }
    if (j->M % 16)   /* the outputs past the last whole block of 16 */
        one_at_a_time(j, j->M - j->M % 16, j->M);
    return true;
}
#endif

/* A packed copy usable for w: the one given, if w is packed at all. */
static const uint32_t *usable_pairs(const ath_mm_weight *mw)
{
    return mw->pairs && ath_matmul_pack_bytes(mw->w) ? mw->pairs : NULL;
}

ath_status ath_matmul_fast(const ath_tensor *x, const ath_tensor *w, ath_tensor *out, ath_pool *pool,
                           ath_arena *scratch)
{
    return ath_matmul_fast_w(x, &(ath_mm_weight){.w = w}, out, pool, scratch);
}

ath_status ath_matmul_fast_w(const ath_tensor *x, const ath_mm_weight *mw, ath_tensor *out, ath_pool *pool,
                             ath_arena *scratch)
{
    if (!mw)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "missing weight");
    const ath_tensor *w = mw->w;
    job j = {.x = x, .w = w, .out = out};
    ATH_CHECK(check(x, w, out, &j.N, &j.M, &j.K));
#ifdef HAVE_TILES
    j.wpk = usable_pairs(mw);
#endif
#ifdef HAVE_TILES
    const ath_arena_pos mark = scratch ? ath_arena_mark(scratch) : (ath_arena_pos){0};
    const bool ran = run_vector(&j, pool, scratch);
    if (scratch)
        ath_arena_reset(scratch, mark);
    if (ran)
        return ATH_OK;
#endif
    j.blocks = (j.M + CHAINS - 1) / CHAINS;
    ath_pool_run(pool, tasks_for(&j, pool, j.blocks), rows_task, &j);
    return ATH_OK;
}

ath_status ath_matmul_fast_n(const ath_tensor *x, const ath_mm_weight *w, ath_tensor *const *out, int32_t n,
                             ath_pool *pool, ath_arena *scratch)
{
    enum { MAX_N = 8 };
    if (n < 1 || n > MAX_N || !w || !out)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "ath_matmul_fast_n takes 1 to %d matmuls, not %d", MAX_N, n);
    job jobs[MAX_N];
    bool together = true;
    for (int32_t i = 0; i < n; i++) {
        jobs[i] = (job){.x = x, .w = w[i].w, .out = out[i]};
        ATH_CHECK(check(x, w[i].w, out[i], &jobs[i].N, &jobs[i].M, &jobs[i].K));
#ifdef HAVE_TILES
        jobs[i].wpk = usable_pairs(&w[i]);
        jobs[i].kp = (jobs[i].K + 1) / 2;
        together = together && pairs_order(x, w[i].w) && jobs[i].N < TILE_MIN_ROWS && jobs[i].M >= PANEL;
#else
        together = false;
#endif
    }
#ifdef HAVE_TILES
    if (together && ops_avx512_bf16()) {   /* decode: every block of every matmul in one run */
        multi mu = {.jobs = jobs, .n = n};
        double work = 0;
        for (int32_t i = 0; i < n; i++) {
            jobs[i].blocks = jobs[i].M / 16;
            mu.blocks += jobs[i].blocks;
            work += (double)jobs[i].N * (double)jobs[i].M * (double)jobs[i].K;
        }
        const int64_t threads = ath_pool_threads(pool);
        int64_t tasks = threads > 1 && work >= MIN_WORK_PER_RUN ? threads * TASKS_PER_THREAD : 1;
        tasks = tasks > mu.blocks ? mu.blocks : tasks;
        ath_pool_run(pool, (int32_t)tasks, pairs_rows_multi_task, &mu);
        for (int32_t i = 0; i < n; i++)
            if (jobs[i].M % 16)
                one_at_a_time(&jobs[i], jobs[i].M - jobs[i].M % 16, jobs[i].M);
        return ATH_OK;
    }
    /* a prompt in bf16 (step C4): x packed once for all n matmuls, which
     * read the same x, instead of once per matmul */
    bool tiles = scratch && n > 1 && ops_avx512_bf16();
    for (int32_t i = 0; i < n && tiles; i++)
        tiles = pairs_order(x, w[i].w) && jobs[i].N >= TILE_MIN_ROWS && jobs[i].M >= PANEL;
    if (tiles) {
        const ath_arena_pos mark0 = ath_arena_mark(scratch);
        job *t0 = &jobs[0];
        t0->tiles = (t0->N + TILE - 1) / TILE;
        void *xp = ath_arena_alloc(scratch, (size_t)(t0->tiles * t0->kp * TILE) * 4, 64);
        if (xp) {
            t0->xp = xp;
            ath_pool_run(pool, tasks_for(t0, pool, t0->tiles), pack_x_pairs_task, t0);
            for (int32_t i = 0; i < n; i++) {
                jobs[i].xp = xp;
                jobs[i].xp_ready = true;
                const ath_arena_pos mark = ath_arena_mark(scratch);
                const bool ran = run_vector(&jobs[i], pool, scratch);
                ath_arena_reset(scratch, mark);
                if (!ran)   /* not expected: the checks above are run_vector's */
                    ATH_CHECK(ath_matmul_fast_w(x, &w[i], out[i], pool, scratch));
            }
            ath_arena_reset(scratch, mark0);
            return ATH_OK;
        }
        ath_arena_reset(scratch, mark0);
    }
#endif
    for (int32_t i = 0; i < n; i++)
        ATH_CHECK(ath_matmul_fast_w(x, &w[i], out[i], pool, scratch));
    return ATH_OK;
}

/* ---- packed weights (step C4) -------------------------------------------------- */

size_t ath_matmul_pack_bytes(const ath_tensor *w)
{
#ifdef HAVE_TILES
    if (!w || w->dtype != ATH_DTYPE_BF16 || w->ndim != 2 || !ath_tensor_is_contiguous(w) || w->shape[0] < 16 ||
        w->shape[0] % 16 || w->shape[1] < 1 || !ops_avx512_bf16())
        return 0;
    return (size_t)(w->shape[0] / 16) * (size_t)((w->shape[1] + 1) / 2) * 16 * 4;
#else
    (void)w;
    return 0;
#endif
}

ath_status ath_matmul_pack(const ath_tensor *w, void *dst, ath_pool *pool)
{
    if (!ath_matmul_pack_bytes(w) || !dst || (uintptr_t)dst % 64)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "ath_matmul_pack: w is not packed (bf16 [M, K], M a multiple of "
                                                 "16, AVX512_BF16) or dst is not aligned to 64 bytes");
#ifdef HAVE_TILES
    job j = {.w = w, .M = w->shape[0], .K = w->shape[1], .wp = dst};
    j.kp = (j.K + 1) / 2;
    j.panels = j.M / PANEL;
    j.N = TILE;   /* for tasks_for's threshold: packing is worth the pool */
    ath_pool_run(pool, tasks_for(&j, pool, j.panels), pack_w_pairs_task, &j);
#else
    (void)pool;
#endif
    return ATH_OK;
}
