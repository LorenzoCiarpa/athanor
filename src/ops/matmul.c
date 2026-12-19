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
#include "ops/par.h"
#include "ops/q8_0.h"
#include "ops/simd.h"

#include <math.h>

static const char op[] = "matmul";

/* Arguments of both versions: N rows of x, M outputs, K terms per sum. */
static ath_status check(const ath_tensor *x, const ath_tensor *w, const ath_tensor *out, int64_t *N, int64_t *M,
                        int64_t *K)
{
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(w && ath_dtype_is_quant(w->dtype) ? ops_tensor(w, w->dtype, op, "w") : ops_float(w, op, "w"));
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

/* The bf16 × bf16 order: ops_dot_pairs and ops_dp_step (simd.h). */
static float dot_pairs(const uint16_t *x, const uint16_t *w, int64_t K)
{
    return ops_dot_pairs(x, w, K);
}

ath_status ath_matmul_ref(const ath_tensor *x, const ath_tensor *w, ath_tensor *out)
{
    int64_t N, M, K;
    ATH_CHECK(check(x, w, out, &N, &M, &K));

    if (ath_dtype_is_quant(w->dtype)) {   /* step C11: the Q8_0 order (matmul_q8.c) */
        for (int64_t r = 0; r < N; r++)
            for (int64_t m = 0; m < M; m++)
                st(out, r * M + m, ops_q8_dot(x, r, w, m));
        return ATH_OK;
    }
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
 *   pairs blocks (AVX512_BF16, N >= 8, a scratch arena; step C4) a block of
 *                6 rows of x × 64 outputs in 24 registers, one VDPBF16PS
 *                per row, panel of 16 outputs and pair of k: the weights'
 *                pairs are the vectors, the row's pair a broadcast read
 *                straight from x. The weights are in panels [pairs][16]
 *                (32-bit pairs): packed once (ath_matmul_pack) or per call
 *                in scratch. Until step C4: tiles of 16 rows × 16 outputs,
 *                x packed too, about 10 % slower on one core and 25 % on 8.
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
 * The tiles and blocks paths run, per task, a group of rows of x that fits
 * in L2 against a range of panels of weights. A packing in scratch is gone
 * when the call returns; a packed weight (step C4) is the caller's.
 */
enum { CHAINS = 8 };

enum { MAX_N = 8 };   /* matmuls per ath_matmul_fast_n call */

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
    int64_t           rtiles, oblocks, g_rt, g_n, pg_n;   /* blocks path (C4)             */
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
static void plan_groups_want(job *j, int64_t want, int64_t bytes_per_tile)
{
    j->group_tiles = (int64_t)(GROUP_BYTES / (double)bytes_per_tile);
    j->group_tiles = j->group_tiles < 1 ? 1 : j->group_tiles;
    j->groups = (j->tiles + j->group_tiles - 1) / j->group_tiles;
    j->pgroups = (want + j->groups - 1) / j->groups;
    j->pgroups = j->pgroups > j->panels ? j->panels : j->pgroups;
}

static void plan_groups(job *j, ath_pool *pool, int64_t bytes_per_tile)
{
    const int64_t threads = ath_pool_threads(pool);
    plan_groups_want(j, threads > 1 ? threads * TASKS_PER_THREAD : 1, bytes_per_tile);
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

/* -- bf16 prompts in blocks of 6 rows × 64 outputs, x read in place (step C4) --
 *
 * The register block of oneDNN's bf16 GEMM (brg_matmul:avx512_core_bf16,
 * weights in panels of 64 outputs): BR rows of x × BV panels of 16 outputs
 * in BR·BV = 24 registers. Per pair of k: BV loads of the weights' pairs
 * and BR broadcasts of the rows' pairs, read straight from x (row-major,
 * so a row's pair is 4 consecutive bytes): 10 loads per 24 VDPBF16PS,
 * where the tiles above need 17 per 16 and x packed first. Each output is
 * still one chain over the pairs in order of k, the same bits. */
enum { BR = 6, BV = 4, BLOCKS_MIN_ROWS = 256 };

__attribute__((target("avx512f,avx512bf16"), always_inline))
static inline void block_rv(const job *j, int64_t r0, int64_t p0, const int R, const int V, const int mode,
                            float *tmp)
{
    const int64_t K = j->K, kp = j->kp, M = j->M, full = K / 2;
    const uint16_t *x = (const uint16_t *)j->x->data + r0 * K;
    const uint32_t *w = (const uint32_t *)j->wp + p0 * kp * PANEL;
    __m512 acc[BR][BV];
#pragma GCC unroll 6
    for (int r = 0; r < R; r++)
#pragma GCC unroll 4
        for (int v = 0; v < V; v++)
            acc[r][v] = _mm512_setzero_ps();
    for (int64_t p = 0; p < kp; p++) {
        __m512bh wv[BV];
#pragma GCC unroll 4
        for (int v = 0; v < V; v++)
            wv[v] = (__m512bh)_mm512_load_si512(w + (v * kp + p) * PANEL);
#pragma GCC unroll 6
        for (int r = 0; r < R; r++) {
            uint32_t xq;
            if (p < full)
                memcpy(&xq, x + r * K + 2 * p, sizeof xq);
            else   /* K odd: the last pair is (K − 1, a zero), as dot_pairs */
                xq = x[r * K + 2 * p];
            const __m512bh xv = (__m512bh)_mm512_set1_epi32((int)xq);
#pragma GCC unroll 4
            for (int v = 0; v < V; v++)
                acc[r][v] = _mm512_dpbf16_ps(acc[r][v], wv[v], xv);
        }
    }
    /* mode 0: the outputs. SwiGLU (step C5): mode 1 keeps gate's outputs,
     * rounded as out would store them, in tmp; mode 2 rounds up's the same
     * way and stores silu(gate) · up, as ath_swiglu_fast computes it */
    const bool bf16 = j->out->dtype == ATH_DTYPE_BF16;
#pragma GCC unroll 6
    for (int r = 0; r < R; r++)
#pragma GCC unroll 4
        for (int v = 0; v < V; v++) {
            if (mode == 0) {
                ops_store16(j->out, (r0 + r) * M + (p0 + v) * PANEL, acc[r][v]);
            } else {
                const __m512 a = bf16 ? ops_round_bf16(acc[r][v]) : acc[r][v];
                float *tv = tmp + (r * BV + v) * PANEL;
                if (mode == 1) {
                    _mm512_store_ps(tv, a);
                } else {
                    const __m512 g = _mm512_load_ps(tv);
                    const __m512 ng = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(g), _mm512_set1_epi32((int)0x80000000u)));
                    const __m512 silu = _mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.0f), ops_expf16(ng)));
                    ops_store16(j->out, (r0 + r) * M + (p0 + v) * PANEL, _mm512_mul_ps(silu, a));
                }
            }
        }
}

/* block_rv with R and V constants, so that its accumulators stay in registers. */
__attribute__((target("avx512f,avx512bf16")))
static void block_any(const job *j, int64_t r0, int64_t p0, int R, int V)
{
#define BLOCK_CASE(r, v) \
    case (r) * 8 + (v): \
        block_rv(j, r0, p0, r, v, 0, NULL); \
        break;
#define BLOCK_ROW(r) BLOCK_CASE(r, 1) BLOCK_CASE(r, 2) BLOCK_CASE(r, 3) BLOCK_CASE(r, 4)
    switch (R * 8 + V) {
        BLOCK_ROW(1) BLOCK_ROW(2) BLOCK_ROW(3) BLOCK_ROW(4) BLOCK_ROW(5) BLOCK_ROW(6)
    default:
        break;
    }
#undef BLOCK_ROW
#undef BLOCK_CASE
}

/* Gate's block, then up's, then SwiGLU (step C5). */
__attribute__((target("avx512f,avx512bf16")))
static void block_swiglu(const job *jg, const job *ju, int64_t r0, int64_t p0, int R, int V)
{
    _Alignas(64) float tmp[BR * BV * PANEL];
#define SW_CASE(r, v) \
    case (r) * 8 + (v): \
        block_rv(jg, r0, p0, r, v, 1, tmp); \
        block_rv(ju, r0, p0, r, v, 2, tmp); \
        break;
#define SW_ROW(r) SW_CASE(r, 1) SW_CASE(r, 2) SW_CASE(r, 3) SW_CASE(r, 4)
    switch (R * 8 + V) {
        SW_ROW(1) SW_ROW(2) SW_ROW(3) SW_ROW(4) SW_ROW(5) SW_ROW(6)
    default:
        break;
    }
#undef SW_ROW
#undef SW_CASE
}

/* Groups of row blocks whose rows of x fit GROUP_BYTES, and ranges of
 * output blocks, for about want tasks; at least threads tasks if the
 * blocks allow. */
static void plan_blocks_want(job *j, int64_t threads, int64_t want)
{
    j->rtiles = (j->N + BR - 1) / BR;
    j->oblocks = (j->panels + BV - 1) / BV;
    j->g_rt = (int64_t)(GROUP_BYTES / (double)(BR * j->K * 2));
    j->g_rt = j->g_rt < 1 ? 1 : j->g_rt;
    j->g_n = (j->rtiles + j->g_rt - 1) / j->g_rt;
    /* few blocks of outputs (a narrow weight): more groups of rows, so
     * that every thread has a task; more than that would read the weights
     * once more per group */
    const int64_t g_min = (threads + j->oblocks - 1) / j->oblocks;
    j->g_n = j->g_n < g_min ? g_min : j->g_n;
    j->g_n = j->g_n > j->rtiles ? j->rtiles : j->g_n;
    j->g_rt = (j->rtiles + j->g_n - 1) / j->g_n;   /* even groups */
    j->g_n = (j->rtiles + j->g_rt - 1) / j->g_rt;
    j->pg_n = (want + j->g_n - 1) / j->g_n;
    j->pg_n = j->pg_n > j->oblocks ? j->oblocks : j->pg_n;
}

static void plan_blocks(job *j, ath_pool *pool)
{
    const int64_t threads = ath_pool_threads(pool);
    plan_blocks_want(j, threads, threads > 1 ? threads * TASKS_PER_THREAD : 1);
}

__attribute__((target("avx512f,avx512bf16")))
static void blocks_task(void *ctx, int32_t t, int32_t n)
{
    (void)n;
    const job *j = ctx;
    const int64_t g = t % j->g_n, pg = t / j->g_n;
    const int64_t rt0 = g * j->g_rt, rt1 = rt0 + j->g_rt < j->rtiles ? rt0 + j->g_rt : j->rtiles;
    const int64_t ob0 = j->oblocks * pg / j->pg_n, ob1 = j->oblocks * (pg + 1) / j->pg_n;
    for (int64_t ob = ob0; ob < ob1; ob++) {
        const int64_t p0 = ob * BV, V = j->panels - p0 < BV ? j->panels - p0 : BV;
        /* the next block's panels into L2, a share per block of rows: a
         * short prompt reads every weight from memory once per call */
        const int64_t pn = (ob + 1) * BV, vn = ob + 1 < ob1 ? (j->panels - pn < BV ? j->panels - pn : BV) : 0;
        const char *next = (const char *)((const uint32_t *)j->wp + pn * j->kp * PANEL);
        const int64_t lines = vn * j->kp, per = (lines + (rt1 - rt0) - 1) / (rt1 - rt0);
        for (int64_t rt = rt0; rt < rt1; rt++) {
            const int64_t r0 = rt * BR, R = j->N - r0 < BR ? j->N - r0 : BR;
            for (int64_t l = (rt - rt0) * per; l < (rt - rt0 + 1) * per && l < lines; l++)
                _mm_prefetch(next + l * 64, _MM_HINT_T1);
            block_any(j, r0, p0, (int)R, (int)V);
        }
    }
}

/* SwiGLU's task: blocks_task's loops over gate's and up's blocks together;
 * jobs[0] is gate, jobs[1] up, with the plan of up. */
__attribute__((target("avx512f,avx512bf16")))
static void swiglu_task(void *ctx, int32_t t, int32_t n)
{
    (void)n;
    const job *jg = &((const job *)ctx)[0], *j = &((const job *)ctx)[1];
    const int64_t g = t % j->g_n, pg = t / j->g_n;
    const int64_t rt0 = g * j->g_rt, rt1 = rt0 + j->g_rt < j->rtiles ? rt0 + j->g_rt : j->rtiles;
    const int64_t ob0 = j->oblocks * pg / j->pg_n, ob1 = j->oblocks * (pg + 1) / j->pg_n;
    for (int64_t ob = ob0; ob < ob1; ob++) {
        const int64_t p0 = ob * BV, V = j->panels - p0 < BV ? j->panels - p0 : BV;
        for (int64_t rt = rt0; rt < rt1; rt++) {
            const int64_t r0 = rt * BR, R = j->N - r0 < BR ? j->N - r0 : BR;
            block_swiglu(jg, j, r0, p0, (int)R, (int)V);
        }
    }
}

/* Several matmuls of one x in one run (step C5): task t of the run is task
 * t − start[i] of matmul i. */
typedef struct {
    job    *jobs;
    int32_t n;
    int32_t start[MAX_N + 1];
} multi_blocks;

__attribute__((target("avx512f,avx512bf16")))
static void blocks_multi_task(void *ctx, int32_t t, int32_t n)
{
    const multi_blocks *mb = ctx;
    int32_t i = 0;
    while (t >= mb->start[i + 1])
        i++;
    blocks_task(&mb->jobs[i], t - mb->start[i], n);
}

__attribute__((target("avx512f,avx512bf16")))
static void tiles_multi_task(void *ctx, int32_t t, int32_t n)
{
    const multi_blocks *mb = ctx;
    int32_t i = 0;
    while (t >= mb->start[i + 1])
        i++;
    pairs_tiles_task(&mb->jobs[i], t - mb->start[i], n);
}

/* Rows of x (fewer than TILE_MIN_ROWS) against blocks of 16 weight rows in
 * the checkpoint layout: per 16 pairs, the 16 rows' pairs transposed so that
 * register q holds pair q of the 16 outputs, then one VDPBF16PS per row of x
 * and pair. The pairs past the last 16 continue in dp_step, lane by lane. */
__attribute__((target("avx512f,avx512bf16")))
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
                        a[i] = ops_dp_step(a[i], x1, w1);
                        a[i] = ops_dp_step(a[i], ath_bf16_to_f32(xr[k]), ath_bf16_to_f32(wr[k]));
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
            if (ath_dtype_is_quant(j->w->dtype))
                ops_q8_rows(j->x, 0, j->N, j->w, u0 - base, e - base, j->out);
            else if (j->wpk)
                pairs_rows_packed(j, u0 - base, e - base);
            else
                pairs_rows(j, u0 - base, e - base);
            u0 = e;
        }
        base += j->blocks;
    }
}

/* Outputs m0 … m1 − 1 (at most 16: past the last whole block of 16, or all
 * of a weight of fewer rows) for every row of x (step C9: Qwen4's injection
 * weights have 4 rows, its shared expert's gate 1). With bf16 pairs on
 * AVX512_BF16: 16 rows of x per register, transposed, so lane i is row
 * n0 + i, and each output's pairs in dot_pairs' order through VDPBF16PS
 * (its product is exact: which operand is x does not matter), the last
 * pairs as dot_pairs continues them: the bits of one_at_a_time; blocks of 16
 * rows on the pool, the rows past the last block one at a time. */
typedef struct {
    const job *j;
    int64_t    m0, m1;
} tailj;

__attribute__((target("avx512f,avx512bf16")))
static void tail_block(const job *j, int64_t n0, int64_t m0, int64_t m1)
{
    const int64_t K = j->K, M = j->M, nm = m1 - m0;
    const uint16_t *x = j->x->data, *w = j->w->data;
    __m512 acc[16];
    for (int64_t m = 0; m < nm; m++)
        acc[m] = _mm512_setzero_ps();
    int64_t p0 = 0;
    for (; 2 * (p0 + 16) <= K; p0 += 16) {
        __m512 v[16];
        for (int i = 0; i < 16; i++)
            v[i] = _mm512_loadu_ps((const float *)(x + (n0 + i) * K + 2 * p0));
        ops_transpose16(v);
        for (int q = 0; q < 16; q++)
            for (int64_t m = 0; m < nm; m++) {
                uint32_t wq;
                memcpy(&wq, w + (m0 + m) * K + 2 * (p0 + q), sizeof wq);
                acc[m] = _mm512_dpbf16_ps(acc[m], (__m512bh)v[q], (__m512bh)_mm512_set1_epi32((int)wq));
            }
    }
    for (int64_t m = 0; m < nm; m++) {
        _Alignas(64) float a[16];
        _mm512_store_ps(a, acc[m]);
        const uint16_t *wr = w + (m0 + m) * K;
        for (int i = 0; i < 16; i++) {
            const uint16_t *xr = x + (n0 + i) * K;
            for (int64_t k = 2 * p0; k < K; k += 2) {   /* the last pairs, as dot_pairs continues them */
                const float x1 = k + 1 < K ? ath_bf16_to_f32(xr[k + 1]) : 0.0f;
                const float w1 = k + 1 < K ? ath_bf16_to_f32(wr[k + 1]) : 0.0f;
                a[i] = ops_dp_step(a[i], x1, w1);
                a[i] = ops_dp_step(a[i], ath_bf16_to_f32(xr[k]), ath_bf16_to_f32(wr[k]));
            }
            st(j->out, (n0 + i) * M + m0 + m, a[i]);
        }
    }
}

static void tail_task(void *ctx, int32_t t, int32_t n)
{
    const tailj *tj = ctx;
    const int64_t blocks = tj->j->N / 16;
    for (int64_t b = blocks * t / n; b < blocks * (t + 1) / n; b++)
        tail_block(tj->j, b * 16, tj->m0, tj->m1);
}

/* one_at_a_time for the rows r0 … r1 − 1 only */
static void one_at_a_time_rows(const job *j, int64_t r0, int64_t r1, int64_t m0, int64_t m1)
{
    job part = *j;
    part.N = r1 - r0;
    ath_tensor xs, os;
    if (ath_tensor_slice(j->x, 0, r0, r1 - r0, &xs) != ATH_OK || ath_tensor_slice(j->out, 0, r0, r1 - r0, &os) != ATH_OK)
        return;
    part.x = &xs, part.out = &os;
    one_at_a_time(&part, m0, m1);
}

static void tail_outputs(const job *j, ath_pool *pool, int64_t m0, int64_t m1)
{
    if (m1 <= m0)
        return;
    if (!pairs_order(j->x, j->w) || !ops_avx512_bf16() || j->N < 16 || m1 - m0 > 16) {
        one_at_a_time(j, m0, m1);
        return;
    }
    const tailj tj = {j, m0, m1};
    const int64_t blocks = j->N / 16, threads = ath_pool_threads(pool);
    const double work = (double)j->N * (double)(m1 - m0) * (double)j->K;
    int64_t tasks = threads > 1 && work >= MIN_WORK_PER_RUN ? threads * TASKS_PER_THREAD : 1;
    tasks = tasks > blocks ? blocks : tasks;
    ath_pool_run(pool, (int32_t)tasks, tail_task, (void *)&tj);
    if (j->N % 16)
        one_at_a_time_rows(j, j->N - j->N % 16, j->N, m0, m1);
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
        j->panels = j->M / PANEL;
        if (pairs) {   /* bf16 prompts (C4): blocks of 6 rows × 64 outputs, x in place;
                        * short prompts in tiles of 16 × 16, x packed */
            j->wp = j->wpk ? (void *)j->wpk : ath_arena_alloc(scratch, (size_t)(j->panels * j->kp * PANEL) * 4, 64);
            if (!j->wp)
                return false;
            if (!j->wpk)
                ath_pool_run(pool, tasks_for(j, pool, j->panels), pack_w_pairs_task, j);
            if (j->N >= BLOCKS_MIN_ROWS) {
                plan_blocks(j, pool);
                ath_pool_run(pool, (int32_t)(j->g_n * j->pg_n), blocks_task, j);
            } else {
                j->tiles = (j->N + TILE - 1) / TILE;
                j->xp = ath_arena_alloc(scratch, (size_t)(j->tiles * j->kp * TILE) * 4, 64);
                if (!j->xp)
                    return false;
                plan_groups(j, pool, j->kp * TILE * 4);
                ath_pool_run(pool, tasks_for(j, pool, j->tiles), pack_x_pairs_task, j);
                ath_pool_run(pool, (int32_t)(j->groups * j->pgroups), pairs_tiles_task, j);
            }
        } else {
            j->tiles = (j->N + TILE - 1) / TILE;
            j->xp = ath_arena_alloc(scratch, (size_t)(j->tiles * j->K * TILE) * 4, 64);
            j->wp = ath_arena_alloc(scratch, (size_t)(j->panels * j->K * PANEL) * 4, 64);
            if (!j->xp || !j->wp)
                return false;
            plan_groups(j, pool, j->K * TILE * 4);
            ath_pool_run(pool, tasks_for(j, pool, j->tiles), pack_x_task, j);
            ath_pool_run(pool, tasks_for(j, pool, j->panels), pack_w_task, j);
            ath_pool_run(pool, (int32_t)(j->groups * j->pgroups), tiles_task, j);
        }
    }
    if (j->M % 16)   /* the outputs past the last whole block of 16 */
        tail_outputs(j, pool, j->M - j->M % 16, j->M);
    return true;
}
#endif

/* ---- Q8_0 weights (step C11) ------------------------------------------------------
 *
 * Tasks over groups of rows of x and ranges of panels of 16 outputs, each
 * by ops_q8_rows (matmul_q8.c): decode and short prompts in one group, so
 * the tasks split the panels and each panel is read once; a prompt in
 * groups of Q8_GROUP_ROWS rows, whose bf16 rows (K = 4096: 768 KB) stay in
 * L2 while the task's panels pass over them. */
enum { Q8_GROUP_ROWS = 96, Q8_SHORT_ROWS = 8 };

typedef struct {
    const job *j;
    int64_t    rows, g_n, panels, pg_n;   /* rows per group, groups, panels, panel ranges */
} q8_run;

static void q8_task(void *ctx, int32_t t, int32_t n)
{
    (void)n;
    const q8_run *q = ctx;
    const job *j = q->j;
    const int64_t g = t / q->pg_n, pr = t % q->pg_n;
    const int64_t r0 = g * q->rows, r1 = r0 + q->rows < j->N ? r0 + q->rows : j->N;
    const int64_t p0 = q->panels * pr / q->pg_n, p1 = q->panels * (pr + 1) / q->pg_n;
    if (p0 < p1)
        ops_q8_rows(j->x, r0, r1, j->w, p0, p1, j->out);
}

static ath_status run_q8(const job *j, ath_pool *pool)
{
    if (j->N == 0 || j->M == 0)
        return ATH_OK;
    q8_run q = {.j = j, .panels = (j->M + ATH_Q8_0_PANEL - 1) / ATH_Q8_0_PANEL};
    q.rows = j->N < Q8_SHORT_ROWS ? j->N : Q8_GROUP_ROWS;
    q.g_n = (j->N + q.rows - 1) / q.rows;
    const int64_t want = tasks_for(j, pool, q.panels * q.g_n);
    q.pg_n = (want + q.g_n - 1) / q.g_n;
    q.pg_n = q.pg_n < 1 ? 1 : (q.pg_n > q.panels ? q.panels : q.pg_n);
    ath_pool_run(pool, (int32_t)(q.g_n * q.pg_n), q8_task, &q);
    return ATH_OK;
}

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
    if (ath_dtype_is_quant(w->dtype))
        return run_q8(&j, pool);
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
    if (j.M < 16 && pairs_order(x, w) && ops_avx512_bf16() && j.N >= 16) {   /* a weight of a few rows */
        tail_outputs(&j, pool, 0, j.M);
        return ATH_OK;
    }
#endif
    j.blocks = (j.M + CHAINS - 1) / CHAINS;
    ath_pool_run(pool, tasks_for(&j, pool, j.blocks), rows_task, &j);
    return ATH_OK;
}

#ifdef HAVE_TILES
/* A bf16 prompt of at least BLOCKS_MIN_ROWS rows (step C5): every matmul of
 * x in blocks, all in one run of the pool, the tasks shared out in
 * proportion to each matmul's work. One start and one tail of the pool
 * instead of one per matmul, and fewer tasks per matmul, each with several
 * blocks of outputs, so that the next block's prefetch has a next block. */
static bool run_blocks_n(job *jobs, int32_t n, ath_pool *pool, ath_arena *scratch)
{
    double total = 0;
    for (int32_t i = 0; i < n; i++) {
        job *j = &jobs[i];
        j->panels = j->M / PANEL;
        j->wp = j->wpk ? (void *)j->wpk : ath_arena_alloc(scratch, (size_t)(j->panels * j->kp * PANEL) * 4, 64);
        if (!j->wp)
            return false;
        if (!j->wpk)
            ath_pool_run(pool, tasks_for(j, pool, j->panels), pack_w_pairs_task, j);
        total += (double)j->M * (double)j->K;
    }
    const int64_t threads = ath_pool_threads(pool), want = threads > 1 ? threads * TASKS_PER_THREAD : 1;
    multi_blocks mb = {.jobs = jobs, .n = n};
    for (int32_t i = 0; i < n; i++) {
        job *j = &jobs[i];
        int64_t share = (int64_t)((double)want * (double)j->M * (double)j->K / total + 0.5);
        plan_blocks_want(j, threads, share < 1 ? 1 : share);
        mb.start[i + 1] = mb.start[i] + (int32_t)(j->g_n * j->pg_n);
    }
    ath_pool_run(pool, mb.start[n], blocks_multi_task, &mb);
    for (int32_t i = 0; i < n; i++)
        if (jobs[i].M % 16)
            tail_outputs(&jobs[i], pool, jobs[i].M - jobs[i].M % 16, jobs[i].M);
    return true;
}
#endif

/* A bf16 prompt of TILE_MIN_ROWS to BLOCKS_MIN_ROWS − 1 rows (step C5):
 * x packed once for every matmul of it, then their tiles in one run, the
 * tasks shared out by work. */
static bool run_tiles_n(job *jobs, int32_t n, ath_pool *pool, ath_arena *scratch)
{
    job *j0 = &jobs[0];
    j0->tiles = (j0->N + TILE - 1) / TILE;
    void *xp = ath_arena_alloc(scratch, (size_t)(j0->tiles * j0->kp * TILE) * 4, 64);
    if (!xp)
        return false;
    j0->xp = xp;
    ath_pool_run(pool, tasks_for(j0, pool, j0->tiles), pack_x_pairs_task, j0);
    double total = 0;
    for (int32_t i = 0; i < n; i++) {
        job *j = &jobs[i];
        j->tiles = j0->tiles;
        j->xp = xp;
        j->panels = j->M / PANEL;
        j->wp = j->wpk ? (void *)j->wpk : ath_arena_alloc(scratch, (size_t)(j->panels * j->kp * PANEL) * 4, 64);
        if (!j->wp)
            return false;
        if (!j->wpk)
            ath_pool_run(pool, tasks_for(j, pool, j->panels), pack_w_pairs_task, j);
        total += (double)j->M * (double)j->K;
    }
    const int64_t threads = ath_pool_threads(pool), want = threads > 1 ? threads * TASKS_PER_THREAD : 1;
    multi_blocks mb = {.jobs = jobs, .n = n};
    for (int32_t i = 0; i < n; i++) {
        job *j = &jobs[i];
        const int64_t share = (int64_t)((double)want * (double)j->M * (double)j->K / total + 0.5);
        plan_groups_want(j, share < 1 ? 1 : share, j->kp * TILE * 4);
        mb.start[i + 1] = mb.start[i] + (int32_t)(j->groups * j->pgroups);
    }
    ath_pool_run(pool, mb.start[n], tiles_multi_task, &mb);
    for (int32_t i = 0; i < n; i++)
        if (jobs[i].M % 16)
            tail_outputs(&jobs[i], pool, jobs[i].M - jobs[i].M % 16, jobs[i].M);
    return true;
}

ath_status ath_matmul_fast_n(const ath_tensor *x, const ath_mm_weight *w, ath_tensor *const *out, int32_t n,
                             ath_pool *pool, ath_arena *scratch)
{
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
        /* decode: bf16 weights, and Q8_0 ones on the vector path (step C11) */
        together = together && (pairs_order(x, w[i].w) || ops_q8_vector(x, w[i].w)) && jobs[i].N < TILE_MIN_ROWS &&
                   jobs[i].M >= PANEL;
#else
        together = false;
#endif
    }
#ifdef HAVE_TILES
    bool prompt = scratch && n > 1 && ops_avx512_bf16();
    for (int32_t i = 0; i < n && prompt; i++)
        prompt = pairs_order(x, w[i].w) && jobs[i].N >= TILE_MIN_ROWS && jobs[i].M >= PANEL;
    if (prompt) {   /* a prompt: every matmul in one run (step C5) */
        const ath_arena_pos mark = ath_arena_mark(scratch);
        const bool ran = jobs[0].N >= BLOCKS_MIN_ROWS ? run_blocks_n(jobs, n, pool, scratch)
                                                      : run_tiles_n(jobs, n, pool, scratch);
        ath_arena_reset(scratch, mark);
        if (ran)
            return ATH_OK;
    }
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
                tail_outputs(&jobs[i], pool, jobs[i].M - jobs[i].M % 16, jobs[i].M);
        return ATH_OK;
    }
#endif
    for (int32_t i = 0; i < n; i++)
        ATH_CHECK(ath_matmul_fast_w(x, &w[i], out[i], pool, scratch));
    return ATH_OK;
}

/* ---- the MLP's first half with SwiGLU (step C5) ---------------------------------- */

ath_status ath_matmul_swiglu_fast(const ath_tensor *x, const ath_mm_weight *gate, const ath_mm_weight *up,
                                  ath_tensor *h, ath_pool *pool, ath_arena *scratch)
{
    if (!gate || !up || !h || !scratch)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "ath_matmul_swiglu_fast: missing argument");
    job jobs[2] = {{.x = x, .w = gate->w, .out = h}, {.x = x, .w = up->w, .out = h}};
    ATH_CHECK(check(x, gate->w, h, &jobs[0].N, &jobs[0].M, &jobs[0].K));
    ATH_CHECK(check(x, up->w, h, &jobs[1].N, &jobs[1].M, &jobs[1].K));
#ifdef HAVE_TILES
    jobs[0].wpk = usable_pairs(gate);
    jobs[1].wpk = usable_pairs(up);
    if (ops_avx512_bf16() && pairs_order(x, gate->w) && pairs_order(x, up->w) && jobs[0].N >= BLOCKS_MIN_ROWS &&
        jobs[0].M >= PANEL && jobs[0].M % PANEL == 0) {   /* in one pass */
        const ath_arena_pos mark = ath_arena_mark(scratch);
        bool ok = true;
        for (int i = 0; i < 2 && ok; i++) {
            job *j = &jobs[i];
            j->kp = (j->K + 1) / 2;
            j->panels = j->M / PANEL;
            j->wp = j->wpk ? (void *)j->wpk : ath_arena_alloc(scratch, (size_t)(j->panels * j->kp * PANEL) * 4, 64);
            ok = j->wp != NULL;
            if (ok && !j->wpk)
                ath_pool_run(pool, tasks_for(j, pool, j->panels), pack_w_pairs_task, j);
        }
        if (ok) {
            plan_blocks(&jobs[1], pool);
            ath_pool_run(pool, (int32_t)(jobs[1].g_n * jobs[1].pg_n), swiglu_task, jobs);
        }
        ath_arena_reset(scratch, mark);
        if (ok)
            return ATH_OK;
    }
#endif
    /* otherwise the two matmuls, then SwiGLU, in h's dtype */
    const ath_arena_pos mark = ath_arena_mark(scratch);
    ath_tensor g, u;
    ath_status st = ath_tensor_init(&g, h->dtype, h->ndim, h->shape, ath_arena_alloc(scratch, ath_tensor_nbytes(h), 64),
                                    ATH_TIER_RAM);
    if (st == ATH_OK)
        st = ath_tensor_init(&u, h->dtype, h->ndim, h->shape, ath_arena_alloc(scratch, ath_tensor_nbytes(h), 64),
                             ATH_TIER_RAM);
    if (st == ATH_OK && (!g.data || !u.data))
        st = ATH_ERR_NOMEM;
    if (st == ATH_OK) {
        const ath_mm_weight w[2] = {*gate, *up};
        ath_tensor *o[2] = {&g, &u};
        st = ath_matmul_fast_n(x, w, o, 2, pool, scratch);
    }
    if (st == ATH_OK)
        st = ath_swiglu_fast(&g, &u, h, pool);
    ath_arena_reset(scratch, mark);
    return st;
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

/* ---- chosen rows of a weight (step C6.5) ------------------------------------------ */

typedef struct {
    const uint16_t *x, *w;
    const int32_t  *rows;
    int64_t         K;
    float          *out;
} rows_job;

static void rows_range(const void *ctx, int64_t r0, int64_t r1)
{
    const rows_job *j = ctx;
    for (int64_t i = r0; i < r1; i++)
        j->out[i] = ops_dot_pairs(j->x, j->w + (int64_t)j->rows[i] * j->K, j->K);
}

typedef struct {
    const ath_tensor *x, *w;
    const int32_t    *rows;
    float            *out;
} rows_q8_job;

static void rows_range_q8(const void *ctx, int64_t r0, int64_t r1)
{
    const rows_q8_job *j = ctx;
    for (int64_t i = r0; i < r1; i++)
        j->out[i] = ops_q8_dot(j->x, 0, j->w, j->rows[i]);
}

ath_status ath_matmul_rows_fast(const ath_tensor *x, const ath_tensor *w, const int32_t *rows, int32_t n, float *out,
                                ath_pool *pool)
{
    if (!x || !w || (n && (!rows || !out)) || n < 0 || x->ndim != 2 || w->ndim != 2 || x->shape[0] != 1 ||
        x->shape[1] != w->shape[1] || !ath_tensor_is_contiguous(x) || !ath_tensor_is_contiguous(w))
        return ATH_ERR_INVALID_ARG;
    if (x->dtype != ATH_DTYPE_BF16 || (w->dtype != ATH_DTYPE_BF16 && !ath_dtype_is_quant(w->dtype)))
        return ATH_ERR_TYPE;
    for (int32_t i = 0; i < n; i++)
        if (rows[i] < 0 || rows[i] >= w->shape[0])
            return ATH_ERR_RANGE;
    if (ath_dtype_is_quant(w->dtype)) {   /* step C11: each the Q8_0 order */
        const rows_q8_job q = {.x = x, .w = w, .rows = rows, .out = out};
        ops_par_rows(pool, n, (double)n * (double)w->shape[1], rows_range_q8, &q);
        return ATH_OK;
    }
    const rows_job j = {.x = x->data, .w = w->data, .rows = rows, .K = w->shape[1], .out = out};
    ops_par_rows(pool, n, (double)n * (double)j.K, rows_range, &j);
    return ATH_OK;
}
