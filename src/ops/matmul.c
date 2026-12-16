/* matmul.c: dense matrix product against a weight in checkpoint layout. See ops.h.
 *
 * The weight is [M, K], one output feature per row, as nn.Linear stores it:
 * out = x · wᵀ. Each output element is one dot product accumulated in fp32 in
 * order of k. For bf16 inputs every product is exact in fp32 (8 + 8
 * significant bits), so the only rounding is in the running sum.
 *
 * Two versions compute the same sums with the same bits: the reference, one
 * output at a time, and ath_matmul_fast below.
 */
#include "ops/check.h"
#include "ops/ops.h"

#include <stdatomic.h>
#include <stdlib.h>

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

ath_status ath_matmul_ref(const ath_tensor *x, const ath_tensor *w, ath_tensor *out)
{
    int64_t N, M, K;
    ATH_CHECK(check(x, w, out, &N, &M, &K));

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
 * per cycle. The fast paths compute many outputs together. Each is still its
 * own chain in the order of k, with a rounded product and a rounded sum per
 * step (no fused multiply-add: GCC does not contract a·b + c in ISO C mode,
 * -std=c11, and the vector path calls mul and add separately), so every
 * output keeps the reference's bits. Each output is computed by one thread,
 * in one order, so the number of threads changes the time and nothing else.
 * tests/test_ops.c and tests/test_golden.c compare the paths with the
 * reference bit for bit, also with f32 inputs, where a fused multiply-add
 * would differ.
 *
 * Two paths:
 *
 *   rows   (any CPU; decode and short prompts) CHAINS outputs per thread
 *          in scalar code, every row of x over one block of CHAINS weight
 *          rows before the next block, in the checkpoint layout. Decode
 *          streams every weight from RAM once per token, so this path is
 *          already as fast as the memory.
 *   tiles  (AVX-512, N >= TILE_MIN_ROWS, a scratch arena; step C2) a tile of
 *          16 rows of x × 16 outputs in 16 registers: lane l of register j
 *          is output j of row l, one chain per lane. Per k one load of 16
 *          x values serves 16 outputs, each a mul with a broadcast weight
 *          and an add. x is packed once per call into tiles [K][16] (fp32,
 *          rows past N zero), each thread packs the 16 weight rows of its
 *          panel into [K][16] fp32 and runs every tile of x over them. The
 *          packing lives in scratch and is gone when the call returns: the
 *          weights keep the checkpoint layout (docs/proposals/
 *          cpu-matmul-avx512.md, the per-call variant).
 */
enum { CHAINS = 8 };

/* Multiply-adds below which waking the pool costs more than it saves. */
#define MIN_WORK_PER_RUN 262144.0

/* Tasks per thread. The pool hands tasks to whichever thread is free
 * (core/threads.h), so with several tasks per thread a core slowed by other
 * work runs fewer of them, instead of holding up the run with a share as
 * large as the others'. */
enum { TASKS_PER_THREAD = 4 };

typedef struct {
    const ath_tensor *x, *w, *out;
    int64_t           N, M, K;
    int64_t           blocks;     /* rows path: ceil(M / CHAINS)                   */
    int64_t           tiles;      /* tiles path: ceil(N / TILE) tiles of x        */
    int64_t           panels;     /* tiles path: M / PANEL panels of weights      */
    int64_t           group_tiles, groups;   /* tiles path: tiles per group, groups */
    int64_t           pgroups;    /* tiles path: ranges of panels                 */
    float            *xp;         /* tiles path: x packed, [tiles][K][TILE]       */
    float            *wp;         /* tiles path: weights packed, [panels][K][PANEL] */
} job;

/* ---- the rows path --------------------------------------------------------- */

/* Outputs m .. m + CHAINS − 1 of every row of x, for weights in bf16 (the
 * checkpoint's dtype). The inner loop has no branch, so the compiler unrolls
 * it and keeps the CHAINS accumulators in registers; a generic element load
 * (ld, which branches on the dtype) would keep them in memory. */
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

/* Outputs m0 .. m1 − 1 one at a time, as the reference: the last block when
 * M is not a multiple of CHAINS, and weights in f32 (no checkpoint stores a
 * matmul weight in f32; the tests do). */
static void one_at_a_time(const job *j, int64_t m0, int64_t m1)
{
    const int64_t K = j->K;
    for (int64_t r = 0; r < j->N; r++)
        for (int64_t m = m0; m < m1; m++) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; k++)
                acc += ld(j->x, r * K + k) * ld(j->w, m * K + k);
            st(j->out, r * j->M + m, acc);
        }
}

/* Task t of n: a contiguous range of blocks. */
static void rows_task(void *ctx, int32_t t, int32_t n)
{
    const job *j = ctx;
    for (int64_t b = j->blocks * t / n; b < j->blocks * (t + 1) / n; b++) {
        const int64_t m = b * CHAINS;
        if (m + CHAINS <= j->M && j->w->dtype == ATH_DTYPE_BF16)
            block_bf16(j, m);
        else
            one_at_a_time(j, m, m + CHAINS <= j->M ? m + CHAINS : j->M);
    }
}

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

/* ---- the tiles path (AVX-512) --------------------------------------------------- */

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define HAVE_TILES 1

enum { TILE = 16, PANEL = 16, TILE_MIN_ROWS = 8 };

/* Bytes of packed x a group of tiles may take, so that the group and one
 * panel of weights stay in a core's L2 (1 MB on Zen 5) while every panel of
 * the task passes over the group. */
#define GROUP_BYTES (512.0 * 1024.0)

/* r[0 .. 15] transposed in place: lane c of r[i] becomes lane i of r[c]. */
__attribute__((target("avx512f"), always_inline))
static inline void transpose16(__m512 *r)
{
    __m512 t[16];
    for (int i = 0; i < 16; i += 2) {   /* within each 128-bit lane: a0 b0 a1 b1, a2 b2 a3 b3 */
        t[i] = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }
    for (int q = 0; q < 4; q++) {       /* r[4q + c]: rows 4q .. 4q + 3 of columns c, 4 + c, 8 + c, 12 + c */
        r[4 * q + 0] = _mm512_shuffle_ps(t[4 * q + 0], t[4 * q + 2], 0x44);
        r[4 * q + 1] = _mm512_shuffle_ps(t[4 * q + 0], t[4 * q + 2], 0xee);
        r[4 * q + 2] = _mm512_shuffle_ps(t[4 * q + 1], t[4 * q + 3], 0x44);
        r[4 * q + 3] = _mm512_shuffle_ps(t[4 * q + 1], t[4 * q + 3], 0xee);
    }
    for (int c = 0; c < 4; c++) {       /* the four row groups of column c, 4 + c, 8 + c, 12 + c */
        const __m512 a = _mm512_shuffle_f32x4(r[c], r[4 + c], 0x88), b = _mm512_shuffle_f32x4(r[c], r[4 + c], 0xdd);
        const __m512 e = _mm512_shuffle_f32x4(r[8 + c], r[12 + c], 0x88);
        const __m512 f = _mm512_shuffle_f32x4(r[8 + c], r[12 + c], 0xdd);
        t[c] = _mm512_shuffle_f32x4(a, e, 0x88);
        t[8 + c] = _mm512_shuffle_f32x4(a, e, 0xdd);
        t[4 + c] = _mm512_shuffle_f32x4(b, f, 0x88);
        t[12 + c] = _mm512_shuffle_f32x4(b, f, 0xdd);
    }
    for (int i = 0; i < 16; i++)
        r[i] = t[i];
}

/* dst[k * 16 + l] = t[row0 + l, k] in fp32 for l < rows, 0 for the rows
 * past them: 16 rows of a [*, K] tensor interleaved by k. Converting bf16
 * to fp32 is exact, so this is a copy. */
__attribute__((target("avx512f")))
static void pack16(const ath_tensor *t, int64_t row0, int64_t rows, int64_t K, float *dst)
{
    const bool bf16 = t->dtype == ATH_DTYPE_BF16;
    int64_t k0 = 0;
    for (; k0 + 16 <= K; k0 += 16) {
        __m512 r[16];
        for (int64_t l = 0; l < 16; l++) {
            const int64_t e = (row0 + l) * K + k0;
            if (l >= rows)
                r[l] = _mm512_setzero_ps();
            else if (bf16)
                r[l] = _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)((const uint16_t *)t->data + e))), 16));
            else
                r[l] = _mm512_loadu_ps((const float *)t->data + e);
        }
        transpose16(r);
        for (int k = 0; k < 16; k++)
            _mm512_store_ps(dst + (k0 + k) * 16, r[k]);
    }
    for (int64_t k = k0; k < K; k++)
        for (int64_t l = 0; l < 16; l++)
            dst[k * 16 + l] = l < rows ? ld(t, (row0 + l) * K + k) : 0.0f;
}

/* Tile t of x: rows 16t .. 16t + 15 as [K][16] fp32, rows past N zero. */
static void pack_x_task(void *ctx, int32_t t, int32_t n)
{
    const job *j = ctx;
    for (int64_t tile = j->tiles * t / n; tile < j->tiles * (t + 1) / n; tile++) {
        const int64_t r0 = tile * TILE;
        pack16(j->x, r0, j->N - r0 < TILE ? j->N - r0 : TILE, j->K, j->xp + (size_t)(tile * j->K * TILE));
    }
}

/* Panel p of the weights: rows 16p .. 16p + 15 as [K][16] fp32. */
static void pack_w_task(void *ctx, int32_t t, int32_t n)
{
    const job *j = ctx;
    for (int64_t p = j->panels * t / n; p < j->panels * (t + 1) / n; p++)
        pack16(j->w, p * PANEL, PANEL, j->K, j->wp + (size_t)(p * j->K * PANEL));
}

/* acc[l], lane i: Σ_k wp[k][i] · xp[k][l], in order of k, for 16 outputs i
 * and 16 rows l: one chain per lane, a rounded product (the reference's
 * x · w: the product does not depend on the order of its factors) and a
 * rounded sum. Lane i of acc[l] is out[row l, output i]: a register is 16
 * consecutive outputs of one row. */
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

/* 16 fp32 values to bf16 at dst, as ath_f32_to_bf16 rounds them: to
 * nearest, ties to even, every NaN to 0x7fc0. */
__attribute__((target("avx512f"), always_inline))
static inline void store_bf16(uint16_t *dst, __m512 v)
{
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i r = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff))), 16);
    const __mmask16 nan = _mm512_cmpgt_epu32_mask(_mm512_and_si512(u, _mm512_set1_epi32(0x7fffffff)),
                                                  _mm512_set1_epi32(0x7f800000));
    r = _mm512_mask_mov_epi32(r, nan, _mm512_set1_epi32(0x7fc0));
    _mm256_storeu_si256((__m256i *)dst, _mm512_cvtepi32_epi16(r));
}

/* Task t of n: a group of tiles of x (they stay in L2) against a range of
 * panels, each panel over every tile of the group. */
__attribute__((target("avx512f")))
static void tiles_task(void *ctx, int32_t t, int32_t n)
{
    (void)n;
    const job *j = ctx;
    const int64_t K = j->K, M = j->M;
    const int64_t g = t % j->groups, pg = t / j->groups;
    const int64_t tile0 = g * j->group_tiles;
    const int64_t tile1 = tile0 + j->group_tiles < j->tiles ? tile0 + j->group_tiles : j->tiles;
    const int64_t p0 = j->panels * pg / j->pgroups, p1 = j->panels * (pg + 1) / j->pgroups;
    for (int64_t p = p0; p < p1; p++) {
        const float *wp = j->wp + (size_t)(p * K * PANEL);
        const int64_t m0 = p * PANEL;
        for (int64_t tile = tile0; tile < tile1; tile++) {
            __m512 acc[TILE];
            tile_16x16(j->xp + (size_t)(tile * K * TILE), wp, K, acc);
            const int64_t r0 = tile * TILE, rows = j->N - r0 < TILE ? j->N - r0 : TILE;
            if (j->out->dtype == ATH_DTYPE_BF16) {
                uint16_t *o = (uint16_t *)j->out->data + r0 * M + m0;
                for (int64_t l = 0; l < rows; l++)
                    store_bf16(o + l * M, acc[l]);
            } else {
                float *o = (float *)j->out->data + r0 * M + m0;
                for (int64_t l = 0; l < rows; l++)
                    _mm512_storeu_ps(o + l * M, acc[l]);
            }
        }
    }
}

static bool tiles_available(void)
{
    static atomic_int avail = -1;   /* computed once: the same answer every time */
    int a = atomic_load_explicit(&avail, memory_order_relaxed);
    if (a < 0) {
        a = __builtin_cpu_supports("avx512f") && !getenv("ATH_NO_AVX512");
        atomic_store_explicit(&avail, a, memory_order_relaxed);
    }
    return a;
}

/* The tiles path, if it applies: true when it ran. */
static bool run_tiles(job *j, ath_pool *pool, ath_arena *scratch)
{
    if (!scratch || j->N < TILE_MIN_ROWS || j->M < PANEL || !tiles_available())
        return false;
    j->tiles = (j->N + TILE - 1) / TILE;
    j->panels = j->M / PANEL;
    j->xp = ath_arena_alloc(scratch, (size_t)(j->tiles * j->K * TILE) * sizeof(float), 64);
    j->wp = ath_arena_alloc(scratch, (size_t)(j->panels * j->K * PANEL) * sizeof(float), 64);
    if (!j->xp || !j->wp)
        return false;
    /* groups of tiles that fit GROUP_BYTES, and enough ranges of panels for
     * TASKS_PER_THREAD tasks per thread */
    const int64_t threads = ath_pool_threads(pool);
    j->group_tiles = (int64_t)(GROUP_BYTES / (double)(j->K * TILE * (int64_t)sizeof(float)));
    j->group_tiles = j->group_tiles < 1 ? 1 : j->group_tiles;
    j->groups = (j->tiles + j->group_tiles - 1) / j->group_tiles;
    const int64_t want = threads > 1 ? threads * TASKS_PER_THREAD : 1;
    j->pgroups = (want + j->groups - 1) / j->groups;
    j->pgroups = j->pgroups > j->panels ? j->panels : j->pgroups;
    ath_pool_run(pool, tasks_for(j, pool, j->tiles), pack_x_task, j);
    ath_pool_run(pool, tasks_for(j, pool, j->panels), pack_w_task, j);
    ath_pool_run(pool, (int32_t)(j->groups * j->pgroups), tiles_task, j);
    if (j->panels * PANEL < j->M)   /* the outputs past the last whole panel */
        one_at_a_time(j, j->panels * PANEL, j->M);
    return true;
}
#endif

ath_status ath_matmul_fast(const ath_tensor *x, const ath_tensor *w, ath_tensor *out, ath_pool *pool,
                           ath_arena *scratch)
{
    job j = {.x = x, .w = w, .out = out};
    ATH_CHECK(check(x, w, out, &j.N, &j.M, &j.K));
#ifdef HAVE_TILES
    if (scratch) {
        const ath_arena_pos mark = ath_arena_mark(scratch);
        const bool ran = run_tiles(&j, pool, scratch);
        ath_arena_reset(scratch, mark);
        if (ran)
            return ATH_OK;
    }
#else
    (void)scratch;
#endif
    j.blocks = (j.M + CHAINS - 1) / CHAINS;
    ath_pool_run(pool, tasks_for(&j, pool, j.blocks), rows_task, &j);
    return ATH_OK;
}
