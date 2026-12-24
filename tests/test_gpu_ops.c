/* test_gpu_ops.c: every GPU kernel of src/ops against its CPU reference, on
 * random inputs (the real inputs are tests/test_golden.c's).
 *
 * Each case builds random host tensors, runs ath_<op>_ref on them and
 * ath_<op>_gpu on device copies, and compares the outputs:
 *
 *   score = max |got − want| / (|want| + rms(want)), the measure of
 *   test_golden: a relative error for elements of typical size, an error
 *   relative to the tensor's RMS near zero.
 *
 *   f32 outputs   against a tolerance per op, about 4 times or more the
 *                 worst error measured (tests/README.md, GPU kernels);
 *   bf16 outputs  against n bf16 ulps (n · 2^-7), as test_golden does: both
 *                 sides round an fp32 value once, so they differ by one ulp
 *                 where the two fp32 values straddle a rounding boundary.
 *                 The largest distance in ulps and the number of elements
 *                 that differ are printed too; near zero a distance of
 *                 several ulps is a tiny error, hence the score.
 *
 * Dtypes: f32 throughout (the math, tightly), bf16 throughout (as the
 * forward pass runs), and the mixes the forward pass uses. Shapes are odd
 * on purpose: rows shorter and longer than a block, sizes that are not
 * multiples of a warp, a misaligned matmul operand. Properties that the
 * engine relies on are checked bit for bit: the convolution and the
 * recurrence fed in pieces equal the same tokens at once, and attention for
 * the last token alone equals the last row of the prompt.
 *
 * ATH_GPU_OPS_DETAIL=1 prints every comparison with its measured error. In
 * a build without a GPU backend only the argument checks run.
 */
#include "test.h"

#include "backend/backend.h"
#include "core/arena.h"
#include "ops/ops.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- the device and memory ------------------------------------------------- */

typedef struct {
    ath_device    d;
    ath_arena     host;
    ath_dev_arena dev;
} gpu;

static ath_status gpu_open(gpu *g)
{
    ath_arena_init(&g->host, 0);
    ath_status s = ath_device_open(&g->d, 0);
    if (s != ATH_OK)
        return s;
    ath_dev_arena_init(&g->dev, &g->d, &g->host, 0);
    return ATH_OK;
}

static void gpu_close(gpu *g)
{
    ath_dev_arena_free(&g->dev);
    ath_device_close(&g->d);
    ath_arena_free(&g->host);
}

#define GPU_OR_SKIP(g)                                                            \
    do {                                                                          \
        if (ath_gpu_count() == 0)                                                 \
            ATH_SKIP(strcmp(ath_gpu_backend(), "none") == 0                       \
                         ? "built without a GPU backend (make cuda test)"         \
                         : "no usable GPU device (ATH_LOG=info shows why)");      \
        ATH_REQUIRE_OK(gpu_open(&(g)));                                           \
    } while (0)

#define SHAPE(...) (int32_t)(sizeof((int64_t[]){__VA_ARGS__}) / sizeof(int64_t)), (const int64_t[]){__VA_ARGS__}

/* A zeroed host tensor. */
static ath_tensor host(gpu *g, ath_dtype dt, int32_t ndim, const int64_t *shape)
{
    ath_tensor t;
    if (ath_tensor_init(&t, dt, ndim, shape, NULL, ATH_TIER_RAM) != ATH_OK)
        abort();
    t.data = ath_arena_zalloc(&g->host, ath_tensor_nbytes(&t) + 16, 64);
    if (!t.data)
        abort();
    return t;
}

static uint64_t rng = 0x2545f4914f6cdd1dull;

/* Uniform in [lo, hi). */
static float rnd(float lo, float hi)
{
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return lo + (hi - lo) * (float)((rng >> 40) & 0xffffff) / (float)(1 << 24);
}

static ath_tensor rand_t(gpu *g, ath_dtype dt, float lo, float hi, int32_t ndim, const int64_t *shape)
{
    ath_tensor t = host(g, dt, ndim, shape);
    for (int64_t i = 0; i < ath_tensor_numel(&t); i++)
        ath_store_f32(t.data, dt, i, rnd(lo, hi));
    return t;
}

/* A device copy of a host tensor, queued on the compute stream like the ops. */
static ath_tensor up(gpu *g, const ath_tensor *h)
{
    ath_tensor t = *h;
    t.tier = ATH_TIER_VRAM;
    t.data = ath_dev_arena_alloc(&g->dev, ath_tensor_nbytes(h) + 16, 0);
    if (!t.data || ath_copy(&g->d, t.data, h->data, ath_tensor_nbytes(h), ATH_STREAM_COMPUTE) != ATH_OK)
        abort();
    return t;
}

/* The device tensor's values on the host, after everything queued before. */
static ath_tensor down(gpu *g, const ath_tensor *dv)
{
    ath_tensor t = host(g, dv->dtype, dv->ndim, dv->shape);
    if (ath_copy(&g->d, t.data, dv->data, ath_tensor_nbytes(dv), ATH_STREAM_COMPUTE) != ATH_OK ||
        ath_stream_sync(&g->d, ATH_STREAM_COMPUTE) != ATH_OK)
        abort();
    return t;
}

/* ---- comparisons ------------------------------------------------------------- */

static int ulp_distance(float a, float b)
{
    int32_t x = ath_f32_to_bf16(a), y = ath_f32_to_bf16(b);   /* bf16 patterns, ordered like their values */
    x = x & 0x8000 ? 0x8000 - x : x;
    y = y & 0x8000 ? 0x8000 - y : y;
    return x > y ? x - y : y - x;
}

/* GPU output `got` (on the device) against the reference's `want` (host):
 * score at most tol for f32 outputs, at most max_ulp bf16 ulps for bf16. */
static void expect_close(ath_test *t_, gpu *g, const char *what, const ath_tensor *got_dev, const ath_tensor *want,
                         double tol, int max_ulp)
{
    ath_tensor got = down(g, got_dev);
    const int64_t n = ath_tensor_numel(want);
    double ss = 0;
    for (int64_t i = 0; i < n; i++) {
        double w = ath_load_f32(want->data, want->dtype, i);
        ss += w * w;
    }
    const double rms = n ? sqrt(ss / (double)n) : 0;
    double score = 0;
    int ulp = 0;
    int64_t worst = 0, differ = 0;
    for (int64_t i = 0; i < n; i++) {
        const float w = ath_load_f32(want->data, want->dtype, i), x = ath_load_f32(got.data, got.dtype, i);
        const double e = fabs((double)x - (double)w);
        const double s = e == 0 ? 0 : e / (fabs((double)w) + rms);
        if (!(s <= score)) {                                    /* NaN too */
            score = isnan(s) ? INFINITY : s;
            worst = i;
        }
        if (want->dtype == ATH_DTYPE_BF16) {
            const int u = ulp_distance(x, w);
            differ += u > 0;
            if (u > ulp)
                ulp = u;
        }
    }
    const bool bf16 = want->dtype == ATH_DTYPE_BF16;
    const bool ok = score <= (bf16 ? max_ulp / 128.0 : tol);
    if (getenv("ATH_GPU_OPS_DETAIL") || !ok) {
        if (bf16)
            printf("    %-44s bf16: score %.2e, tol %d ulp; %d ulp max, %lld of %lld differ\n", what, score, max_ulp,
                   ulp, (long long)differ, (long long)n);
        else
            printf("    %-44s f32:  score %.2e at [%lld], tol %.0e\n", what, score, (long long)worst, tol);
    }
    if (!ok) {
        char msg[160];
        snprintf(msg, sizeof msg, "%s: outside tolerance", what);
        ath_test_fail_(t_, __FILE__, __LINE__, msg);
    }
}

#define EXPECT_CLOSE(g, what, got, want, tol, ulps) expect_close(t_, &(g), (what), &(got), &(want), (tol), (ulps))

static bool same_bits(gpu *g, const ath_tensor *a_dev, const ath_tensor *b_dev)
{
    ath_tensor a = down(g, a_dev), b = down(g, b_dev);
    return ath_tensor_nbytes(&a) == ath_tensor_nbytes(&b) && memcmp(a.data, b.data, ath_tensor_nbytes(&a)) == 0;
}

/* The two dtype configurations every op runs in besides f32 throughout. */
static const char *dt_name(ath_dtype dt) { return dt == ATH_DTYPE_BF16 ? "bf16" : "f32"; }

/* ---- argument checks (both builds) ---------------------------------------------- */

/* A descriptor that claims device memory; never dereferenced, because each
 * call below fails before anything is launched. */
static ath_tensor fake(ath_dtype dt, ath_tier tier, int32_t ndim, const int64_t *shape)
{
    static char byte;
    ath_tensor t;
    if (ath_tensor_init(&t, dt, ndim, shape, &byte, tier) != ATH_OK)
        abort();
    return t;
}

ATH_TEST(gpu_argument_checks)
{
    const ath_device *d = NULL;   /* the checks come before the device is used */
    /* host tensors to a GPU kernel, device tensors to a reference */
    ath_tensor xh = fake(ATH_DTYPE_F32, ATH_TIER_RAM, SHAPE(2, 8)), oh = fake(ATH_DTYPE_F32, ATH_TIER_RAM, SHAPE(2, 8));
    ath_tensor xv = fake(ATH_DTYPE_F32, ATH_TIER_VRAM, SHAPE(2, 8)), ov = fake(ATH_DTYPE_F32, ATH_TIER_VRAM, SHAPE(2, 8));
    ATH_EXPECT_STATUS(ath_l2norm_gpu(d, &xh, 1e-6f, &ov), ATH_ERR_UNSUPPORTED);
    ATH_EXPECT_STATUS(ath_l2norm_gpu(d, &xv, 1e-6f, &oh), ATH_ERR_UNSUPPORTED);
    ATH_EXPECT_STATUS(ath_l2norm_ref(&xv, 1e-6f, &ov), ATH_ERR_UNSUPPORTED);
    ATH_EXPECT_STATUS(ath_add_gpu(d, &xv, &xh, &ov), ATH_ERR_UNSUPPORTED);
    /* shapes are checked as by the reference */
    ath_tensor bad = fake(ATH_DTYPE_F32, ATH_TIER_VRAM, SHAPE(2, 7));
    ATH_EXPECT_STATUS(ath_l2norm_gpu(d, &xv, 1e-6f, &bad), ATH_ERR_INVALID_ARG);
    ath_tensor wv = fake(ATH_DTYPE_BF16, ATH_TIER_VRAM, SHAPE(5, 7));
    ATH_EXPECT_STATUS(ath_matmul_gpu(d, &xv, &wv, &ov), ATH_ERR_INVALID_ARG);
    ath_tensor iv = fake(ATH_DTYPE_I32, ATH_TIER_VRAM, SHAPE(2, 8));
    ATH_EXPECT_STATUS(ath_add_gpu(d, &iv, &xv, &ov), ATH_ERR_TYPE);

    /* limits of the kernels beyond the reference's */
    ath_tensor q = fake(ATH_DTYPE_BF16, ATH_TIER_VRAM, SHAPE(1, 1, ATH_ATTN_MAX_DV + 1));
    ath_tensor v = fake(ATH_DTYPE_BF16, ATH_TIER_VRAM, SHAPE(1, 1, 64)), o = fake(ATH_DTYPE_BF16, ATH_TIER_VRAM, SHAPE(1, 1, 64));
    ATH_EXPECT_STATUS(ath_attn_gpu(d, &q, &q, &v, NULL, 1.0f, NULL, &o), ATH_ERR_UNSUPPORTED);
    ath_tensor gq = fake(ATH_DTYPE_F32, ATH_TIER_VRAM, SHAPE(1, 1, ATH_GDN_MAX_DK + 1));
    ath_tensor gv = fake(ATH_DTYPE_F32, ATH_TIER_VRAM, SHAPE(1, 1, 8)), gg = fake(ATH_DTYPE_F32, ATH_TIER_VRAM, SHAPE(1, 1));
    ath_tensor gs = fake(ATH_DTYPE_F32, ATH_TIER_VRAM, SHAPE(1, ATH_GDN_MAX_DK + 1, 8));
    ATH_EXPECT_STATUS(ath_gdn_gpu(d, &gq, &gq, &gv, &gg, &gg, 1.0f, 1e-6f, false, &gs, NULL, &gv), ATH_ERR_UNSUPPORTED);
    ath_tensor rx = fake(ATH_DTYPE_F32, ATH_TIER_VRAM, SHAPE(1, 1, ATH_ROPE_MAX_DIM + 2));
    ath_tensor rp = fake(ATH_DTYPE_I32, ATH_TIER_VRAM, SHAPE(1));
    ATH_EXPECT_STATUS(ath_rope_gpu(d, &rx, &rp, ATH_ROPE_MAX_DIM + 2, 1e4f, &rx), ATH_ERR_UNSUPPORTED);

    /* without a GPU backend, valid arguments end in the stub */
    if (strcmp(ath_gpu_backend(), "none") == 0)
        ATH_EXPECT_STATUS(ath_l2norm_gpu(d, &xv, 1e-6f, &ov), ATH_ERR_UNSUPPORTED);
}

/* ---- embed ---------------------------------------------------------------------- */

ATH_TEST(gpu_embed)
{
    gpu g;
    GPU_OR_SKIP(g);
    const int32_t id_vals[] = {0, 36, 5, 5, 17, 1, 30, 2, 36};
    ath_tensor ids = host(&g, ATH_DTYPE_I32, SHAPE(9));
    memcpy(ids.data, id_vals, sizeof id_vals);
    const ath_dtype dts[] = {ATH_DTYPE_F32, ATH_DTYPE_BF16};
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) {
            ath_tensor table = rand_t(&g, dts[a], -1, 1, SHAPE(37, 130));
            ath_tensor want = host(&g, dts[b], SHAPE(9, 130));
            ATH_REQUIRE_OK(ath_embed_ref(&table, &ids, &want));
            ath_tensor td = up(&g, &table), idd = up(&g, &ids), out = up(&g, &want);
            ATH_EXPECT_OK(ath_memset(&g.d, out.data, 0xff, ath_tensor_nbytes(&out), ATH_STREAM_COMPUTE));
            ATH_EXPECT_OK(ath_embed_gpu(&g.d, &td, &idd, &out));
            ath_tensor got = down(&g, &out);
            ATH_EXPECT(memcmp(got.data, want.data, ath_tensor_nbytes(&want)) == 0);   /* a copy: exact */
        }
    /* an id outside the table: a row of NaN, the other rows intact */
    ath_tensor table = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(37, 130));
    const int32_t bad_vals[] = {3, 37, -1};
    ath_tensor bad = host(&g, ATH_DTYPE_I32, SHAPE(3));
    memcpy(bad.data, bad_vals, sizeof bad_vals);
    ath_tensor rows = host(&g, ATH_DTYPE_F32, SHAPE(3, 130));
    ath_tensor td = up(&g, &table), bd = up(&g, &bad), out = up(&g, &rows);
    ATH_EXPECT_OK(ath_embed_gpu(&g.d, &td, &bd, &out));
    ath_tensor got = down(&g, &out);
    for (int64_t j = 0; j < 130; j++) {
        ATH_EXPECT(ath_load_f32(got.data, got.dtype, j) == ath_load_f32(table.data, table.dtype, 3 * 130 + j));
        ATH_EXPECT(isnan(ath_load_f32(got.data, got.dtype, 130 + j)));
        ATH_EXPECT(isnan(ath_load_f32(got.data, got.dtype, 260 + j)));
    }
    gpu_close(&g);
}

/* ---- matmul ---------------------------------------------------------------------- */

ATH_TEST(gpu_matmul)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const struct { int64_t N, K, M; } shapes[] = {
        {1, 1024, 3584},   /* one decoded token through an MLP projection */
        {7, 1024, 1000},
        {75, 333, 129},    /* nothing a multiple of anything */
        {3, 64, 5},
    };
    static const struct { ath_dtype x, w, out; const char *path; } kinds[] = {
        {ATH_DTYPE_BF16, ATH_DTYPE_BF16, ATH_DTYPE_BF16, "cuBLASLt"},
        {ATH_DTYPE_BF16, ATH_DTYPE_BF16, ATH_DTYPE_F32,  "cuBLASLt"},
        {ATH_DTYPE_F32,  ATH_DTYPE_F32,  ATH_DTYPE_F32,  "cuBLASLt"},
        {ATH_DTYPE_F32,  ATH_DTYPE_BF16, ATH_DTYPE_F32,  "own kernel"},
        {ATH_DTYPE_F32,  ATH_DTYPE_F32,  ATH_DTYPE_BF16, "own kernel"},
    };
    const ath_dev_arena_pos mark = ath_dev_arena_mark(&g.dev);
    for (size_t s = 0; s < ATH_ARRAY_LEN(shapes); s++)
        for (size_t k = 0; k < ATH_ARRAY_LEN(kinds); k++) {
            const int64_t N = shapes[s].N, K = shapes[s].K, M = shapes[s].M;
            /* x starts one row into a bigger buffer: an operand cuBLASLt cannot assume aligned */
            ath_tensor xbig = rand_t(&g, kinds[k].x, -1, 1, SHAPE(N + 1, K)), x;
            ATH_REQUIRE_OK(ath_tensor_slice(&xbig, 0, 1, N, &x));
            ath_tensor w = rand_t(&g, kinds[k].w, -1, 1, SHAPE(M, K));
            ath_tensor want = host(&g, kinds[k].out, SHAPE(N, M));
            ATH_REQUIRE_OK(ath_matmul_ref(&x, &w, &want));
            ath_tensor xbd = up(&g, &xbig), xd, wd = up(&g, &w), out = up(&g, &want);
            ATH_REQUIRE_OK(ath_tensor_slice(&xbd, 0, 1, N, &xd));
            ATH_EXPECT_OK(ath_matmul_gpu(&g.d, &xd, &wd, &out));
            char what[96];
            /* the GEMV kernel takes a few rows of 16-byte pieces against bf16 weights (step 9) */
            const bool gemv = N <= 8 && kinds[k].w == ATH_DTYPE_BF16 && K % 8 == 0;
            snprintf(what, sizeof what, "matmul %lldx%lldx%lld %s·%s %s", (long long)N, (long long)K, (long long)M,
                     dt_name(kinds[k].x), dt_name(kinds[k].w), gemv ? "GEMV" : kinds[k].path);
            EXPECT_CLOSE(g, what, out, want, 2e-5, 1);
            ath_dev_arena_reset(&g.dev, mark);   /* the comparison has waited for the stream */
        }
    gpu_close(&g);
}

/* ---- Q8_0 (step 12) ------------------------------------------------------------ */

/* A random Q8_0 [M, K] weight on the host: f16 scales between 2^-10 and
 * 2^-6, int8 values in [-127, 127]. */
static ath_tensor rand_q8_0(gpu *g, int64_t M, int64_t K)
{
    ath_tensor t = host(g, ATH_DTYPE_Q8_0, SHAPE(M, K));
    uint8_t *p = (uint8_t *)t.data;
    for (int64_t b = 0; b < M * K / 32; b++, p += 34) {
        const uint16_t h = (uint16_t)(((5 + (b % 5)) << 10) | ((uint16_t)rnd(0, 1023) & 0x3ff));
        p[0] = (uint8_t)h;
        p[1] = (uint8_t)(h >> 8);
        for (int i = 0; i < 32; i++)
            p[2 + i] = (uint8_t)(int8_t)rnd(-127, 128);
    }
    return t;
}

/* The canonical order (src/ops/q8_0.h): every Q8_0 kernel gives the
 * reference's bits, for any number of rows: one row (decode), a few, a
 * prompt in passes of 8; K a multiple of 512 (the staged kernel) or not
 * (the one that reads its own blocks); x in f32 and bf16, out in both; x off
 * a 16-byte boundary. And the embedding lookup of a Q8_0 table. */
ATH_TEST(gpu_matmul_q8_0)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const struct { int64_t N, K, M; } shapes[] = {
        {1, 2048, 512}, {1, 512, 2048}, {3, 4096, 77}, {8, 1024, 33}, {21, 2048, 64}, {1, 96, 5}, {5, 160, 9},
        /* q8_split (few columns, several groups): 16, 8, 4 and 2 half-warps per column, groups that do not
         * fill the last round, the last block short of columns */
        {1, 8192, 4}, {1, 8192, 256}, {2, 8192, 260}, {8, 4096, 17}, {1, 2048, 40}, {3, 1024, 9}, {1, 9216, 3},
    };
    static const ath_dtype dts[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    const ath_dev_arena_pos mark = ath_dev_arena_mark(&g.dev);
    for (size_t s = 0; s < ATH_ARRAY_LEN(shapes); s++)
        for (int c = 0; c < 4; c++) {
            const int64_t N = shapes[s].N, K = shapes[s].K, M = shapes[s].M;
            ath_tensor xbig = rand_t(&g, dts[c & 1], -1, 1, SHAPE(N + 1, K)), x;
            ATH_REQUIRE_OK(ath_tensor_slice(&xbig, 0, c == 3 ? 1 : 0, N, &x));
            ath_tensor w = rand_q8_0(&g, M, K);
            ath_tensor want = host(&g, dts[c >> 1], SHAPE(N, M));
            ATH_REQUIRE_OK(ath_matmul_ref(&x, &w, &want));
            ath_tensor xbd = up(&g, &xbig), xd, wd = up(&g, &w), out = up(&g, &want);
            ATH_REQUIRE_OK(ath_tensor_slice(&xbd, 0, c == 3 ? 1 : 0, N, &xd));
            ATH_EXPECT_OK(ath_memset(&g.d, out.data, 0xff, ath_tensor_nbytes(&out), ATH_STREAM_COMPUTE));
            ATH_EXPECT_OK(ath_matmul_gpu(&g.d, &xd, &wd, &out));
            ath_tensor got = down(&g, &out);
            if (memcmp(got.data, want.data, ath_tensor_nbytes(&want)) != 0) {
                char msg[128];
                snprintf(msg, sizeof msg, "q8_0 matmul %lldx%lldx%lld x %s out %s: not the reference's bits",
                         (long long)N, (long long)K, (long long)M, dt_name(dts[c & 1]), dt_name(dts[c >> 1]));
                ath_test_fail_(t_, __FILE__, __LINE__, msg);
            }
            ath_dev_arena_reset(&g.dev, mark);
        }

    /* embedding rows of a Q8_0 table */
    const int32_t id_vals[] = {0, 36, 5, 5, 17};
    ath_tensor ids = host(&g, ATH_DTYPE_I32, SHAPE(5));
    memcpy(ids.data, id_vals, sizeof id_vals);
    ath_tensor table = rand_q8_0(&g, 37, 96);
    for (int b = 0; b < 2; b++) {
        ath_tensor want = host(&g, dts[b], SHAPE(5, 96));
        ATH_REQUIRE_OK(ath_embed_ref(&table, &ids, &want));
        ath_tensor td = up(&g, &table), idd = up(&g, &ids), out = up(&g, &want);
        ATH_EXPECT_OK(ath_embed_gpu(&g.d, &td, &idd, &out));
        ath_tensor got = down(&g, &out);
        ATH_EXPECT(memcmp(got.data, want.data, ath_tensor_nbytes(&want)) == 0);
    }
    gpu_close(&g);
}

/* Q8_0 prompts on the tensor cores (step 17, q8_mma): bf16 x of 64 rows or
 * more, the products exact, the scale per block, the sums inside a block in
 * the tensor cores' order: within 1e-5 of the reference in f32, 1 bf16 ulp;
 * M and N off the block's 128 × 64, a K of one step and of many; f32 x
 * keeps the canonical kernel (the reference's bits). */
ATH_TEST(gpu_matmul_q8_0_mma)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const struct { int64_t N, K, M; } shapes[] = {
        {64, 512, 128}, {100, 2048, 300}, {257, 1024, 77}, {512, 4096, 1024}, {64, 512, 1},
    };
    static const ath_dtype outs[] = {ATH_DTYPE_F32, ATH_DTYPE_BF16};
    const ath_dev_arena_pos mark = ath_dev_arena_mark(&g.dev);
    for (size_t si = 0; si < ATH_ARRAY_LEN(shapes); si++)
        for (int o = 0; o < 2; o++) {
            const int64_t N = shapes[si].N, K = shapes[si].K, M = shapes[si].M;
            ath_tensor x = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(N, K));
            ath_tensor w = rand_q8_0(&g, M, K);
            ath_tensor want = host(&g, outs[o], SHAPE(N, M));
            ATH_REQUIRE_OK(ath_matmul_ref(&x, &w, &want));
            ath_tensor xd = up(&g, &x), wd = up(&g, &w), out = up(&g, &want);
            ATH_EXPECT_OK(ath_memset(&g.d, out.data, 0xff, ath_tensor_nbytes(&out), ATH_STREAM_COMPUTE));
            ATH_EXPECT_OK(ath_matmul_gpu(&g.d, &xd, &wd, &out));
            char what[96];
            snprintf(what, sizeof what, "q8_mma %lldx%lldx%lld out %s", (long long)N, (long long)K, (long long)M,
                     dt_name(outs[o]));
            EXPECT_CLOSE(g, what, out, want, 1e-5, 1);
            ath_dev_arena_reset(&g.dev, mark);
        }
    /* f32 x: the canonical kernel, the reference's bits */
    ath_tensor x = rand_t(&g, ATH_DTYPE_F32, -1, 1, SHAPE(80, 1024));
    ath_tensor w = rand_q8_0(&g, 96, 1024);
    ath_tensor want = host(&g, ATH_DTYPE_F32, SHAPE(80, 96));
    ATH_REQUIRE_OK(ath_matmul_ref(&x, &w, &want));
    ath_tensor xd = up(&g, &x), wd = up(&g, &w), out = up(&g, &want);
    ATH_EXPECT_OK(ath_matmul_gpu(&g.d, &xd, &wd, &out));
    ath_tensor got = down(&g, &out);
    ATH_EXPECT(memcmp(got.data, want.data, ath_tensor_nbytes(&want)) == 0);
    gpu_close(&g);
}

/* MoE (step 12): the router's choice against the reference (the same
 * experts; weights within 1e-6), the routed experts on the device against
 * ath_moe_expert_ref bit for bit, with every other expert left out of the
 * table (its entries untouched, as the CPU will fill them), and the
 * combination within an ulp (the shared gate's exp is the device's). */
/* The router with the experts in registers (route_reg: n a multiple of 32,
 * at most 256): Qwen4's 256 experts and 8 choices, and 64 with ties,
 * against the reference; and the same bits as the plain kernel, which takes
 * one more expert whose logit is -inf (its exponential adds 0 and it is
 * never chosen). */
static void route_wide(ath_test *t_, gpu *g)
{
    static const struct { int64_t T, E, K; } cs[] = {{3, 256, 8}, {4, 64, 6}};
    for (size_t c = 0; c < ATH_ARRAY_LEN(cs); c++) {
        const int64_t T = cs[c].T, E = cs[c].E, K = cs[c].K;
        ath_tensor logits = rand_t(g, ATH_DTYPE_F32, -3, 3, SHAPE(T, E));
        float *lv = logits.data;
        if (E == 64)
            for (int64_t e = 0; e < E; e += 2)
                lv[e + 1] = lv[e];   /* ties: the lower index first */
        ath_tensor wide = host(g, ATH_DTYPE_F32, SHAPE(T, E + 1));
        for (int64_t t = 0; t < T; t++) {
            memcpy((float *)wide.data + t * (E + 1), lv + t * E, (size_t)E * sizeof(float));
            ((float *)wide.data)[t * (E + 1) + E] = -INFINITY;
        }
        ath_tensor ids = host(g, ATH_DTYPE_I32, SHAPE(T, K)), w = host(g, ATH_DTYPE_F32, SHAPE(T, K));
        ATH_REQUIRE_OK(ath_moe_route_ref(&logits, &ids, &w));
        ath_tensor ld = up(g, &logits), idd = up(g, &ids), wd = up(g, &w);
        ath_tensor ld2 = up(g, &wide), idd2 = up(g, &ids), wd2 = up(g, &w);
        ATH_EXPECT_OK(ath_moe_route_gpu(&g->d, &ld, &idd, &wd));
        ATH_EXPECT_OK(ath_moe_route_gpu(&g->d, &ld2, &idd2, &wd2));
        ath_tensor ids_a = down(g, &idd), w_a = down(g, &wd), ids_b = down(g, &idd2), w_b = down(g, &wd2);
        ATH_EXPECT(memcmp(ids_a.data, ids.data, ath_tensor_nbytes(&ids)) == 0);
        for (int64_t i = 0; i < T * K; i++)
            ATH_EXPECT(fabsf(((float *)w_a.data)[i] - ((float *)w.data)[i]) <= 1e-6f);
        ATH_EXPECT(memcmp(ids_a.data, ids_b.data, ath_tensor_nbytes(&ids)) == 0);
        ATH_EXPECT(memcmp(w_a.data, w_b.data, ath_tensor_nbytes(&w)) == 0);
    }
}

ATH_TEST(gpu_moe)
{
    gpu g;
    GPU_OR_SKIP(g);
    const int64_t T = 5, E = 16, K = 4;
    static const struct { int64_t H, I; } dims[] = {{512, 512}, {64, 96}};   /* staged and plain dot paths */
    for (size_t di = 0; di < ATH_ARRAY_LEN(dims); di++) {
        const int64_t H = dims[di].H, I = dims[di].I;
        ath_tensor logits = rand_t(&g, ATH_DTYPE_F32, -3, 3, SHAPE(T, E));
        ath_tensor ids = host(&g, ATH_DTYPE_I32, SHAPE(T, K)), w = host(&g, ATH_DTYPE_BF16, SHAPE(T, K));
        ATH_REQUIRE_OK(ath_moe_route_ref(&logits, &ids, &w));
        ath_tensor ld = up(&g, &logits), idd = up(&g, &ids), wd = up(&g, &w);
        ATH_EXPECT_OK(ath_moe_route_gpu(&g.d, &ld, &idd, &wd));
        ath_tensor ids2 = down(&g, &idd), w2 = down(&g, &wd);
        ATH_EXPECT(memcmp(ids2.data, ids.data, ath_tensor_nbytes(&ids)) == 0);
        for (int64_t i = 0; i < T * K; i++)
            ATH_EXPECT(fabsf(ath_load_f32(w2.data, w2.dtype, i) - ath_load_f32(w.data, w.dtype, i)) <= 4e-3f);
        if (di == 0)
            route_wide(t_, &g);

        /* experts: even ones on the device, odd ones absent */
        ath_tensor x = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(T, H));
        ath_tensor gw[16], uw[16], dw[16], gd[16], ud[16], ddv[16];
        const void *tab_h[3 * 16];
        for (int64_t e = 0; e < E; e++) {
            gw[e] = rand_q8_0(&g, I, H), uw[e] = rand_q8_0(&g, I, H), dw[e] = rand_q8_0(&g, H, I);
            gd[e] = up(&g, &gw[e]), ud[e] = up(&g, &uw[e]), ddv[e] = up(&g, &dw[e]);
            const bool on = e % 2 == 0;
            tab_h[e] = on ? gd[e].data : NULL;
            tab_h[E + e] = on ? ud[e].data : NULL;
            tab_h[2 * E + e] = on ? ddv[e].data : NULL;
        }
        void *tab = ath_dev_arena_alloc(&g.dev, sizeof tab_h, 0);
        ATH_REQUIRE(tab);
        ATH_REQUIRE_OK(ath_copy(&g.d, tab, tab_h, sizeof tab_h, ATH_STREAM_COMPUTE));
        ath_tensor yh = host(&g, ATH_DTYPE_BF16, SHAPE(T, K, H)), hh = host(&g, ATH_DTYPE_BF16, SHAPE(T, K, I));
        ath_tensor xd = up(&g, &x), hd = up(&g, &hh), yd = up(&g, &yh);
        ATH_EXPECT_OK(ath_memset(&g.d, yd.data, 0xff, ath_tensor_nbytes(&yd), ATH_STREAM_COMPUTE));
        ATH_EXPECT_OK(ath_moe_experts_gpu(&g.d, &xd, &idd, (const void *const *)tab, ATH_DTYPE_Q8_0, E, I, &hd, &yd));
        ath_tensor got = down(&g, &yd);
        int on_dev = 0, bad = 0, kept = 0;
        for (int64_t t = 0; t < T; t++)
            for (int64_t c = 0; c < K; c++) {
                const int32_t e = ((const int32_t *)ids.data)[t * K + c];
                const uint16_t *row = (const uint16_t *)got.data + (t * K + c) * H;
                if (e % 2) {               /* absent: left as it was (0xffff) */
                    for (int64_t r = 0; r < H; r++)
                        kept += row[r] == 0xffff;
                    continue;
                }
                ath_tensor xr, want = host(&g, ATH_DTYPE_BF16, SHAPE(1, H));
                ATH_REQUIRE_OK(ath_tensor_slice(&x, 0, t, 1, &xr));
                ATH_REQUIRE_OK(ath_moe_expert_ref(&xr, &gw[e], &uw[e], &dw[e], &want));
                bad += memcmp(row, want.data, (size_t)H * 2) != 0;
                on_dev++;
            }
        ATH_EXPECT(on_dev > 0 && bad == 0);
        ATH_EXPECT(kept == (T * K - on_dev) * H);

        /* the combination of the device's outputs (absent ones zeroed here) */
        for (int64_t i = 0; i < T * K * H; i++)
            if (((uint16_t *)got.data)[i] == 0xffff)
                ((uint16_t *)got.data)[i] = 0;
        ath_tensor ys = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(T, H)), sg = rand_t(&g, ATH_DTYPE_BF16, -2, 2, SHAPE(T, 1));
        ath_tensor want = host(&g, ATH_DTYPE_F32, SHAPE(T, H));
        ATH_REQUIRE_OK(ath_moe_combine_ref(&got, &w, &ys, &sg, &want));
        ath_tensor gy = up(&g, &got), gys = up(&g, &ys), gsg = up(&g, &sg), out = up(&g, &want);
        ATH_EXPECT_OK(ath_moe_combine_gpu(&g.d, &gy, &wd, &gys, &gsg, &out));
        EXPECT_CLOSE(g, "moe combine", out, want, 1e-6, 1);
    }
    gpu_close(&g);
}

/* Experts split between the GPU and the CPU (step 12, invariant 7): with
 * half the experts on the device and the rest computed by the CPU from
 * their regrouped host copies, every output is ath_moe_expert_ref's bits;
 * the same inside a captured graph, replayed after experts moved between
 * the device and the host (the table on the device and the host's flags
 * changed, the graph not), and with every expert away. */
ATH_TEST(gpu_moe_split)
{
    gpu g;
    GPU_OR_SKIP(g);
    const int64_t T = 3, H = 512, I = 512, E = 8, K = 3;
    ath_tensor gw[8], uw[8], dw[8], gr[8], ur[8], dr[8], gd[8], ud[8], dd[8];
    const void *host_tab[24];
    const void *dev_h[24];
    uint8_t on_dev[8];
    for (int64_t e = 0; e < E; e++) {
        gw[e] = rand_q8_0(&g, I, H), uw[e] = rand_q8_0(&g, I, H), dw[e] = rand_q8_0(&g, H, I);
        gr[e] = host(&g, ATH_DTYPE_Q8_0_R16, SHAPE(I, H)), ur[e] = host(&g, ATH_DTYPE_Q8_0_R16, SHAPE(I, H));
        dr[e] = host(&g, ATH_DTYPE_Q8_0_R16, SHAPE(H, I));
        ATH_REQUIRE_OK(ath_q8_0_repack(&gw[e], &gr[e]));
        ATH_REQUIRE_OK(ath_q8_0_repack(&uw[e], &ur[e]));
        ATH_REQUIRE_OK(ath_q8_0_repack(&dw[e], &dr[e]));
        gd[e] = up(&g, &gw[e]), ud[e] = up(&g, &uw[e]), dd[e] = up(&g, &dw[e]);
        host_tab[e] = gr[e].data, host_tab[E + e] = ur[e].data, host_tab[2 * E + e] = dr[e].data;
    }
    void *dev_tab = ath_dev_arena_alloc(&g.dev, sizeof dev_h, 0);
    ATH_REQUIRE(dev_tab);
    /* place: the experts with place(e) on the device */
#define PLACE(cond)                                                                                     \
    do {                                                                                                \
        for (int64_t e = 0; e < E; e++) {                                                               \
            on_dev[e] = (cond) ? 1 : 0;                                                                 \
            dev_h[e] = on_dev[e] ? gd[e].data : NULL;                                                   \
            dev_h[E + e] = on_dev[e] ? ud[e].data : NULL;                                               \
            dev_h[2 * E + e] = on_dev[e] ? dd[e].data : NULL;                                           \
        }                                                                                               \
        ATH_REQUIRE_OK(ath_copy(&g.d, dev_tab, dev_h, sizeof dev_h, ATH_STREAM_COMPUTE));              \
        ATH_REQUIRE_OK(ath_stream_sync(&g.d, ATH_STREAM_COMPUTE));                                     \
    } while (0)
    ath_moe_experts ex = {.n_experts = E, .inter = I, .hidden = H, .dev_dtype = ATH_DTYPE_Q8_0,
                          .dev_tab = (const void *const *)dev_tab, .host_dtype = ATH_DTYPE_Q8_0_R16,
                          .host_tab = host_tab, .on_dev = on_dev};
    ath_pool pool;
    ATH_REQUIRE_OK(ath_pool_init(&pool, 4, &g.host));
    ath_moe_ws *ws;
    ATH_REQUIRE_OK(ath_moe_ws_create(&ws, &g.d, &pool, 2, K, H, I, &g.host));   /* 2 tokens a time: chunks */

    static const int32_t idv[9] = {0, 3, 6, 1, 2, 7, 4, 5, 6};
    ath_tensor ids = host(&g, ATH_DTYPE_I32, SHAPE(T, K));
    memcpy(ids.data, idv, sizeof idv);
    ath_tensor x = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(T, H));
    ath_tensor want = host(&g, ATH_DTYPE_BF16, SHAPE(T, K, H));
    for (int64_t t = 0; t < T; t++)
        for (int64_t c = 0; c < K; c++) {
            const int e = idv[t * K + c];
            ath_tensor xr, cell;
            ATH_REQUIRE_OK(ath_tensor_slice(&x, 0, t, 1, &xr));
            ATH_REQUIRE_OK(ath_tensor_init(&cell, ATH_DTYPE_BF16, SHAPE(1, H),
                                           (uint16_t *)want.data + (t * K + c) * H, ATH_TIER_RAM));
            ATH_REQUIRE_OK(ath_moe_expert_ref(&xr, &gw[e], &uw[e], &dw[e], &cell));
        }
    ath_tensor hh = host(&g, ATH_DTYPE_BF16, SHAPE(T, K, I));
    ath_tensor xd = up(&g, &x), idd = up(&g, &ids), hd = up(&g, &hh), yd = up(&g, &want);

    /* directly, half the experts away */
    PLACE(e % 2 == 0);
    ATH_EXPECT_OK(ath_memset(&g.d, yd.data, 0, ath_tensor_nbytes(&yd), ATH_STREAM_COMPUTE));
    ATH_EXPECT_OK(ath_moe_experts_split(&g.d, &xd, &idd, &ex, ws, &hd, &yd));
    ath_tensor got = down(&g, &yd);
    ATH_EXPECT(memcmp(got.data, want.data, ath_tensor_nbytes(&want)) == 0);

    /* captured once, replayed with the experts in other places */
    ath_graph gr_;
    memset(&gr_, 0, sizeof gr_);
    ATH_REQUIRE_OK(ath_graph_begin(&g.d, ATH_STREAM_COMPUTE));
    ath_status cap = ath_memset(&g.d, yd.data, 0, ath_tensor_nbytes(&yd), ATH_STREAM_COMPUTE);
    if (cap == ATH_OK)
        cap = ath_moe_experts_split(&g.d, &xd, &idd, &ex, ws, &hd, &yd);
    ATH_REQUIRE_OK(ath_graph_end(&g.d, ATH_STREAM_COMPUTE, &gr_));
    ATH_REQUIRE_OK(cap);
    for (int round = 0; round < 3; round++) {
        if (round == 0)
            PLACE(e % 2 == 1);
        else if (round == 1)
            PLACE(false);                 /* every expert on the CPU */
        else
            PLACE(true);                  /* every expert on the device */
        ATH_EXPECT_OK(ath_graph_launch(&g.d, &gr_, ATH_STREAM_COMPUTE));
        ath_tensor rep = down(&g, &yd);
        ATH_EXPECT(memcmp(rep.data, want.data, ath_tensor_nbytes(&want)) == 0);
    }
    ath_graph_destroy(&g.d, &gr_);

    /* recorded with bells (ath_moe_record_begin): this thread computes the
     * CPU's share of every replay; two chunks, so two bells */
    ath_moe_record rec;
    ATH_REQUIRE_OK(ath_graph_begin(&g.d, ATH_STREAM_COMPUTE));
    ath_moe_record_begin(ws);
    cap = ath_memset(&g.d, yd.data, 0, ath_tensor_nbytes(&yd), ATH_STREAM_COMPUTE);
    if (cap == ATH_OK)
        cap = ath_moe_experts_split(&g.d, &xd, &idd, &ex, ws, &hd, &yd);
    ath_moe_record_end(ws, &rec);
    ATH_REQUIRE_OK(ath_graph_end(&g.d, ATH_STREAM_COMPUTE, &gr_));
    ATH_REQUIRE_OK(cap);
    ATH_EXPECT(rec.n == 2);
    for (int round = 0; round < 40; round++) {
        if (round % 4 == 0)
            PLACE(e % 2 == 1);
        else if (round % 4 == 1)
            PLACE(false);
        else if (round % 4 == 2)
            PLACE(true);
        else
            PLACE(e != 6);                /* one expert away, in both chunks */
        ATH_REQUIRE_OK(ath_graph_launch(&g.d, &gr_, ATH_STREAM_COMPUTE));
        ATH_REQUIRE_OK(ath_moe_serve(ws, &rec));
        ath_tensor rep = down(&g, &yd);
        ATH_EXPECT(memcmp(rep.data, want.data, ath_tensor_nbytes(&want)) == 0);
    }
    ath_graph_destroy(&g.d, &gr_);

    /* device copies regrouped too (Q8_0_R16, the tier's slots): the same bits */
    for (int64_t e = 0; e < E; e++) {
        gd[e] = up(&g, &gr[e]), ud[e] = up(&g, &ur[e]), dd[e] = up(&g, &dr[e]);
    }
    ex.dev_dtype = ATH_DTYPE_Q8_0_R16;
    PLACE(e % 3 != 0);
    ATH_EXPECT_OK(ath_memset(&g.d, yd.data, 0, ath_tensor_nbytes(&yd), ATH_STREAM_COMPUTE));
    ATH_EXPECT_OK(ath_moe_experts_split(&g.d, &xd, &idd, &ex, ws, &hd, &yd));
    ath_tensor r16 = down(&g, &yd);
    ATH_EXPECT(memcmp(r16.data, want.data, ath_tensor_nbytes(&want)) == 0);

    /* step 17: streamed to the device (a ring of 4 experts, chunks of 2;
     * passes of 2 tokens): the experts away copied into the ring and
     * computed there with the others, on the tensor cores (bf16, Q8_0_R16):
     * within tolerance of the reference, and the same bits with some, none
     * and all on the device (invariant 7) */
    const size_t mb = ath_tensor_nbytes(&gr[0]);
    ATH_REQUIRE_OK(ath_moe_ws_stream(ws, E, mb, 3, 4, 1, 2, &g.host));
    static const int places[3] = {0, 1, 2};
    ath_tensor first = host(&g, ATH_DTYPE_BF16, SHAPE(T, K, H));
    for (int pi = 0; pi < 3; pi++) {
        if (places[pi] == 0)
            PLACE(e % 3 != 0);            /* 3 away: two chunks */
        else if (places[pi] == 1)
            PLACE(false);                 /* 8 away: four chunks, each half of the ring twice */
        else
            PLACE(true);
        const uint64_t before = ath_moe_ws_streamed(ws);
        ATH_EXPECT_OK(ath_memset(&g.d, yd.data, 0, ath_tensor_nbytes(&yd), ATH_STREAM_COMPUTE));
        ATH_EXPECT_OK(ath_moe_experts_split(&g.d, &xd, &idd, &ex, ws, &hd, &yd));
        ath_tensor sr = down(&g, &yd);
        const uint64_t moved = ath_moe_ws_streamed(ws) - before;
        printf("    streamed: %llu experts copied\n", (unsigned long long)moved);
        EXPECT_CLOSE(g, "moe streamed, tensor cores", yd, want, 0, 4);
        if (pi == 0)
            memcpy(first.data, sr.data, ath_tensor_nbytes(&sr));
        else
            ATH_EXPECT(memcmp(sr.data, first.data, ath_tensor_nbytes(&sr)) == 0);
        ATH_EXPECT(moved == (places[pi] == 0 ? 2 * 3u : places[pi] == 1 ? 2 * 8u : 0u));   /* two passes */
    }
    /* the next layer's first chunks copied ahead: here the layer itself
     * (next = &ex), so the second call finds them in the ring and copies
     * the rest; then the placement changes in between, and what was copied
     * ahead is not used. The same bits each time. */
    ex.next = &ex;
    PLACE(e % 3 != 0);
    uint64_t moved[3];
    for (int r = 0; r < 3; r++) {
        if (r == 2)
            PLACE(false);
        const uint64_t before = ath_moe_ws_streamed(ws);
        ATH_EXPECT_OK(ath_memset(&g.d, yd.data, 0, ath_tensor_nbytes(&yd), ATH_STREAM_COMPUTE));
        ATH_EXPECT_OK(ath_moe_experts_split(&g.d, &xd, &idd, &ex, ws, &hd, &yd));
        ath_tensor sr = down(&g, &yd);
        moved[r] = ath_moe_ws_streamed(ws) - before;
        ATH_EXPECT(memcmp(sr.data, first.data, ath_tensor_nbytes(&sr)) == 0);
    }
    printf("    copied ahead: %llu, %llu, %llu experts copied\n", (unsigned long long)moved[0],
           (unsigned long long)moved[1], (unsigned long long)moved[2]);
    /* 2 passes of 3, then 3 ahead; 3 (the second pass), 3 ahead; 2 of 8, 4 ahead */
    ATH_EXPECT(moved[0] == 9 && moved[1] == 6 && moved[2] == 20);
    ex.next = NULL;
#undef PLACE
    ath_moe_ws_free(ws);
    ath_pool_free(&pool);
    gpu_close(&g);
}

/* The GEMV kernel (step 9): every row count it takes, K from one 16-byte
 * piece to more than a lane's four, odd M, both activation dtypes into
 * both output dtypes; an x that is not on a 16-byte boundary goes to the
 * other kernels and gives the same answer within the tolerance; and a row
 * gives the same bits alone as among others, since the order of its sum
 * depends on K only. */
ATH_TEST(gpu_gemv)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const int64_t Ks[] = {8, 1024, 1032, 3584};
    static const int64_t Ms[] = {1, 37, 1000};
    static const ath_dtype xs[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    static const ath_dtype outs[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    const ath_dev_arena_pos mark = ath_dev_arena_mark(&g.dev);
    for (size_t ki = 0; ki < ATH_ARRAY_LEN(Ks); ki++)
        for (size_t mi = 0; mi < ATH_ARRAY_LEN(Ms); mi++)
            for (size_t xi = 0; xi < ATH_ARRAY_LEN(xs); xi++)
                for (size_t oi = 0; oi < ATH_ARRAY_LEN(outs); oi++)
                    for (int64_t N = 1; N <= 9; N++) {
                        const int64_t K = Ks[ki], M = Ms[mi];
                        ath_tensor x = rand_t(&g, xs[xi], -1, 1, SHAPE(N, K));
                        ath_tensor w = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(M, K));
                        ath_tensor want = host(&g, outs[oi], SHAPE(N, M));
                        ATH_REQUIRE_OK(ath_matmul_ref(&x, &w, &want));
                        ath_tensor xd = up(&g, &x), wd = up(&g, &w), out = up(&g, &want);
                        ATH_EXPECT_OK(ath_matmul_gpu(&g.d, &xd, &wd, &out));
                        char what[96];
                        snprintf(what, sizeof what, "gemv %lldx%lldx%lld %s→%s%s", (long long)N, (long long)K,
                                 (long long)M, dt_name(xs[xi]), dt_name(outs[oi]), N > 8 ? " (9 rows: not GEMV)" : "");
                        EXPECT_CLOSE(g, what, out, want, 2e-5, 1);
                        if (N > 1 && N <= 8) {   /* the last row alone: the same bits */
                            ath_tensor xl, ol, one = host(&g, outs[oi], SHAPE(1, M));
                            ATH_REQUIRE_OK(ath_tensor_slice(&xd, 0, N - 1, 1, &xl));
                            ath_tensor od = up(&g, &one);
                            ATH_EXPECT_OK(ath_matmul_gpu(&g.d, &xl, &wd, &od));
                            ATH_REQUIRE_OK(ath_tensor_slice(&out, 0, N - 1, 1, &ol));
                            ATH_EXPECT(same_bits(&g, &od, &ol));
                        }
                        ath_dev_arena_reset(&g.dev, mark);
                    }
    /* x four bytes past a 16-byte boundary: not the GEMV kernel, the same answer */
    {
        const int64_t N = 2, K = 1024, M = 333;
        ath_tensor xbig = rand_t(&g, ATH_DTYPE_F32, -1, 1, SHAPE(N * K + 1)), x;
        ath_tensor flat;
        ATH_REQUIRE_OK(ath_tensor_slice(&xbig, 0, 1, N * K, &flat));
        ATH_REQUIRE_OK(ath_tensor_reshape(&flat, 2, (const int64_t[]){N, K}, &x));
        ath_tensor w = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(M, K));
        ath_tensor want = host(&g, ATH_DTYPE_F32, SHAPE(N, M));
        ATH_REQUIRE_OK(ath_matmul_ref(&x, &w, &want));
        ath_tensor xbd = up(&g, &xbig), xfd, xd, wd = up(&g, &w), out = up(&g, &want);
        ATH_REQUIRE_OK(ath_tensor_slice(&xbd, 0, 1, N * K, &xfd));
        ATH_REQUIRE_OK(ath_tensor_reshape(&xfd, 2, (const int64_t[]){N, K}, &xd));
        ATH_EXPECT_OK(ath_matmul_gpu(&g.d, &xd, &wd, &out));
        EXPECT_CLOSE(g, "gemv, x not on a 16-byte boundary (own kernel)", out, want, 2e-5, 1);
        ath_dev_arena_reset(&g.dev, mark);
    }
    gpu_close(&g);
}

/* ---- sampling (step 9) ----------------------------------------------------------------- */

/* GPU sampling against ath_sample_ref on the same logits and u: greedy and
 * top-k samplers with temperature, top-p and min-p, vocabularies from 7
 * tokens to the 0.8B model's, logits with many ties (rounded to a coarse
 * grid) and without, u across [0, 1). */
ATH_TEST(gpu_sample)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const int64_t Vs[] = {7, 1000, 248320};
    static const ath_sampler ps[] = {
        {0, 0, 1, 0, 0},          {1, 1, 1, 0, 0},           {0.7f, 20, 0.8f, 0, 0},
        {0.6f, 20, 0.95f, 0, 0},  {1, 64, 1, 0.05f, 0},      {1.3f, 5, 0.5f, 0.2f, 0},
    };
    static const double us[] = {0, 0.05, 0.25, 0.5, 0.75, 0.9, 0.999, 0.3333, 0.6667, 0.123};
    int64_t cases = 0, differ = 0;
    for (size_t vi = 0; vi < ATH_ARRAY_LEN(Vs); vi++)
        for (int ties = 0; ties < 2; ties++) {
            const int64_t V = Vs[vi];
            ath_tensor lg = rand_t(&g, ATH_DTYPE_F32, -8, 8, SHAPE(1, V));
            for (int64_t i = 0; ties && i < V; i++)   /* a coarse grid: many equal logits */
                ((float *)lg.data)[i] = roundf(((float *)lg.data)[i] * 2) / 2;
            const ath_dev_arena_pos mark = ath_dev_arena_mark(&g.dev);
            ath_tensor ld = up(&g, &lg);
            double *ud = ath_dev_arena_alloc(&g.dev, sizeof(double), 0);
            int32_t *od = ath_dev_arena_alloc(&g.dev, sizeof(int32_t), 0);
            ATH_REQUIRE(ud && od);
            for (size_t pi = 0; pi < ATH_ARRAY_LEN(ps); pi++)
                for (size_t ui = 0; ui < ATH_ARRAY_LEN(us); ui++) {
                    int32_t want = -1, got = -2;
                    ATH_REQUIRE_OK(ath_sample_ref(&lg, &ps[pi], us[ui], &g.host, &want));
                    ATH_REQUIRE_OK(ath_copy(&g.d, ud, &us[ui], sizeof(double), ATH_STREAM_COMPUTE));
                    ATH_EXPECT_OK(ath_sample_gpu(&g.d, &ld, &ps[pi], ud, &g.dev, od));
                    ATH_REQUIRE_OK(ath_copy(&g.d, &got, od, sizeof got, ATH_STREAM_COMPUTE));
                    ATH_REQUIRE_OK(ath_stream_sync(&g.d, ATH_STREAM_COMPUTE));
                    cases++;
                    if (got != want) {
                        differ++;
                        printf("    sample V %lld ties %d sampler %zu u %g: GPU %d, reference %d\n", (long long)V,
                               ties, pi, us[ui], got, want);
                    }
                }
            ath_dev_arena_reset(&g.dev, mark);
        }
    printf("    sampling: %lld cases, %lld differ from the reference\n", (long long)cases, (long long)differ);
    ATH_EXPECT(differ == 0);
    /* every token a candidate: not on the GPU */
    ath_tensor lg = rand_t(&g, ATH_DTYPE_F32, -1, 1, SHAPE(1, 100)), ld = up(&g, &lg);
    double *ud = ath_dev_arena_alloc(&g.dev, sizeof(double), 0);
    int32_t *od = ath_dev_arena_alloc(&g.dev, sizeof(int32_t), 0);
    const ath_sampler all = {0.7f, 0, 0.9f, 0, 0}, big = {0.7f, ATH_SAMPLE_GPU_MAX_K + 1, 1, 0, 0};
    ATH_EXPECT(!ath_sample_gpu_fits(&all) && !ath_sample_gpu_fits(&big));
    ATH_EXPECT_STATUS(ath_sample_gpu(&g.d, &ld, &all, ud, &g.dev, od), ATH_ERR_UNSUPPORTED);
    gpu_close(&g);
}

/* The int8 KV cache (step 14): the GPU stores and reads back the
 * reference's bits, and attention over an int8 cache gives, bit for bit,
 * what attention gives over the cache it reads back as: one token and
 * several, with and without split-K; the 16-byte path (head dim 256,
 * groups of multiples of 8: 32 as the Qwen models, 8, the whole row) and
 * the generic one (head dim 100, groups of 4, 20, 50, the whole row);
 * groups smaller and larger than a warp. (Over groups that are not a
 * multiple of 8 an int8 cache takes the generic kernels, where a float
 * cache of head dim 256 takes the fast ones: the same values, other
 * bits.) */
ATH_TEST(gpu_kv_q8)
{
    gpu g;
    GPU_OR_SKIP(g);
    enum { S = 300, NKV = 2, NH = 8 };
    static const int64_t cfg[][3] = {{256, 32, 32}, {256, 256, 8}, {256, 8, 32}, {100, 100, 20}, {100, 4, 50}};
    for (size_t ci = 0; ci < ATH_ARRAY_LEN(cfg); ci++)
        for (int a = 0; a < 2; a++) {
            const int64_t D = cfg[ci][0], grp[2] = {cfg[ci][1], cfg[ci][2]};
            const ath_dtype act = a ? ATH_DTYPE_F32 : ATH_DTYPE_BF16;
            ath_tensor ph = host(&g, ATH_DTYPE_I32, SHAPE(S));
            for (int i = 0; i < S; i++)
                ((int32_t *)ph.data)[i] = (i * 7) % S;                    /* a permutation: 7 and 300 coprime */
            ath_tensor pd = up(&g, &ph);
            ath_tensor cache[2], scl[2], cd[2], sd[2], back[2], backd[2];
            for (int kv = 0; kv < 2; kv++) {
                ath_tensor x = rand_t(&g, act, -2, 2, SHAPE(S, NKV, D));
                for (int64_t i = 0; i < D; i++)
                    ath_store_f32(x.data, act, (3 * NKV) * D + i, 0.0f);  /* a zero row */
                ath_tensor xd = up(&g, &x);
                cache[kv] = host(&g, ATH_DTYPE_I8, SHAPE(S, NKV, D));
                scl[kv] = host(&g, ATH_DTYPE_F32, SHAPE(S, NKV, D / grp[kv]));
                ATH_REQUIRE_OK(ath_kv_store_ref(&x, &ph, &cache[kv], &scl[kv]));
                cd[kv] = up(&g, &cache[kv]);
                sd[kv] = up(&g, &scl[kv]);
                ATH_REQUIRE_OK(ath_memset(&g.d, cd[kv].data, 0x5a, ath_tensor_nbytes(&cd[kv]), ATH_STREAM_COMPUTE));
                ATH_REQUIRE_OK(ath_memset(&g.d, sd[kv].data, 0, ath_tensor_nbytes(&sd[kv]), ATH_STREAM_COMPUTE));
                ATH_EXPECT_OK(ath_kv_store_gpu(&g.d, &xd, &pd, &cd[kv], &sd[kv]));
                ATH_EXPECT(memcmp(down(&g, &cd[kv]).data, cache[kv].data, ath_tensor_nbytes(&cache[kv])) == 0);
                ATH_EXPECT(memcmp(down(&g, &sd[kv]).data, scl[kv].data, ath_tensor_nbytes(&scl[kv])) == 0);
                back[kv] = host(&g, act, SHAPE(S, NKV, D));
                ATH_REQUIRE_OK(ath_kv_load_ref(&cache[kv], &scl[kv], &back[kv]));
                backd[kv] = up(&g, &back[kv]);
                ath_tensor bg = up(&g, &back[kv]);
                ATH_REQUIRE_OK(ath_memset(&g.d, bg.data, 0, ath_tensor_nbytes(&bg), ATH_STREAM_COMPUTE));
                ATH_EXPECT_OK(ath_kv_load_gpu(&g.d, &cd[kv], &sd[kv], &bg));
                ATH_EXPECT(memcmp(down(&g, &bg).data, back[kv].data, ath_tensor_nbytes(&back[kv])) == 0);
            }
            /* attention: queries at positions, over the int8 cache and over what it reads back as */
            static const int32_t qpos[] = {0, 63, 64, 299, 150};
            for (int64_t T = 1; T <= 5; T += 4)
                for (int split = 0; split < 2; split++) {
                    ath_tensor q = rand_t(&g, act, -1, 1, SHAPE(T, NH, D)), qd = up(&g, &q);
                    ath_tensor qp = host(&g, ATH_DTYPE_I32, SHAPE(T));
                    memcpy(qp.data, qpos, (size_t)T * sizeof(int32_t));
                    ath_tensor qpd = up(&g, &qp), oh = host(&g, act, SHAPE(T, NH, D));
                    ath_tensor o1 = up(&g, &oh), o2 = up(&g, &oh);
                    ath_dev_arena *scr = split ? &g.dev : NULL;
                    ATH_EXPECT_OK(ath_attn_gpu(&g.d, &qd, &backd[0], &backd[1], &qpd, 0.0625f, scr, &o1));
                    ATH_EXPECT_OK(ath_attn_q8_gpu(&g.d, &qd, &cd[0], &sd[0], &cd[1], &sd[1], &qpd, 0.0625f, scr, &o2));
                    if (!same_bits(&g, &o1, &o2))
                        printf("    kv_q8 d %lld groups %lld %lld %s T %lld %s: attention differs from the read-back "
                               "cache's\n",
                               (long long)D, (long long)grp[0], (long long)grp[1], a ? "f32" : "bf16", (long long)T,
                               split ? "split" : "rows");
                    ATH_EXPECT(same_bits(&g, &o1, &o2));
                }
        }
    gpu_close(&g);
}

/* The presence penalty (step 13) on the GPU against the reference: the
 * step's token marked in seen first, then the same bits. */
ATH_TEST(gpu_presence)
{
    gpu g;
    GPU_OR_SKIP(g);
    enum { NV = 248320 };
    const int32_t token = 12345;   /* not marked before */
    ath_tensor lg = rand_t(&g, ATH_DTYPE_F32, -8, 8, SHAPE(1, NV)), ld = up(&g, &lg);
    uint8_t *seen = ath_arena_alloc(&g.host, NV, 1), *back = ath_arena_alloc(&g.host, NV, 1);
    uint8_t *sd = ath_dev_arena_alloc(&g.dev, NV, 0);
    int32_t *td = ath_dev_arena_alloc(&g.dev, sizeof(int32_t), 0);
    ATH_REQUIRE(seen && back && sd && td);
    for (int64_t i = 0; i < NV; i++)
        seen[i] = i % 7 == 0;
    ATH_REQUIRE_OK(ath_copy(&g.d, sd, seen, NV, ATH_STREAM_COMPUTE));
    ATH_REQUIRE_OK(ath_copy(&g.d, td, &token, sizeof token, ATH_STREAM_COMPUTE));
    ATH_EXPECT_OK(ath_presence_gpu(&g.d, &ld, sd, td, 1.5f));
    seen[token] = 1;
    ATH_EXPECT_OK(ath_presence_ref(&lg, seen, 1.5f));
    ath_tensor got = down(&g, &ld);
    ATH_REQUIRE_OK(ath_copy(&g.d, back, sd, NV, ATH_STREAM_COMPUTE));
    ATH_REQUIRE_OK(ath_stream_sync(&g.d, ATH_STREAM_COMPUTE));
    ATH_EXPECT(memcmp(got.data, lg.data, NV * sizeof(float)) == 0);
    ATH_EXPECT(memcmp(back, seen, NV) == 0);
    /* f32 logits only, in device memory */
    ath_tensor lb = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(1, 8)), lbd = up(&g, &lb);
    ATH_EXPECT_STATUS(ath_presence_gpu(&g.d, &lbd, sd, td, 1.0f), ATH_ERR_TYPE);
    ATH_EXPECT_STATUS(ath_presence_gpu(&g.d, &lg, sd, td, 1.0f), ATH_ERR_UNSUPPORTED);
    gpu_close(&g);
}

/* Several weights sharing x (step 9): one GEMV launch, the bits of one
 * call per weight; and with too many rows for the GEMV kernel, the same. */
ATH_TEST(gpu_matmul_n)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const int64_t Ms[] = {6144, 2048, 16, 16};
    static const ath_dtype odts[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32, ATH_DTYPE_BF16, ATH_DTYPE_F32};
    for (int64_t N = 1; N <= 12; N += 11)
        for (int n = 1; n <= ATH_MATMUL_N_MAX; n++) {
            const int64_t K = 1024;
            ath_tensor x = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(N, K)), xd = up(&g, &x);
            ath_tensor wd[ATH_MATMUL_N_MAX], od[ATH_MATMUL_N_MAX], sd[ATH_MATMUL_N_MAX];
            const ath_tensor *wp[ATH_MATMUL_N_MAX];
            ath_tensor *op[ATH_MATMUL_N_MAX];
            for (int i = 0; i < n; i++) {
                ath_tensor w = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(Ms[i], K)), o = host(&g, odts[i], SHAPE(N, Ms[i]));
                wd[i] = up(&g, &w), od[i] = up(&g, &o), sd[i] = up(&g, &o);
                wp[i] = &wd[i], op[i] = &od[i];
                ATH_EXPECT_OK(ath_matmul_gpu(&g.d, &xd, &wd[i], &sd[i]));
            }
            ATH_EXPECT_OK(ath_matmul_n_gpu(&g.d, &xd, n, wp, op));
            for (int i = 0; i < n; i++)
                ATH_EXPECT(same_bits(&g, &od[i], &sd[i]));
        }
    ath_tensor x = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(1, 8)), xd = up(&g, &x);
    ATH_EXPECT_STATUS(ath_matmul_n_gpu(&g.d, &xd, ATH_MATMUL_N_MAX + 1, NULL, NULL), ATH_ERR_INVALID_ARG);
    gpu_close(&g);
}

/* Gate, up and SwiGLU in one launch (step 9): the bits of the two ops. */
ATH_TEST(gpu_matmul_swiglu)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const ath_dtype dts[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    for (size_t i = 0; i < ATH_ARRAY_LEN(dts); i++) {
        const int64_t K = 1024, M = 3584;
        ath_tensor x = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(1, K)), xd = up(&g, &x);
        ath_tensor wg = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(M, K)), wu = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(M, K));
        ath_tensor o = host(&g, dts[i], SHAPE(1, M));
        ath_tensor wgd = up(&g, &wg), wud = up(&g, &wu), gd = up(&g, &o), ud = up(&g, &o), hd = up(&g, &o), fd = up(&g, &o);
        const ath_tensor *wp[] = {&wgd, &wud};
        ath_tensor *op[] = {&gd, &ud};
        ATH_REQUIRE(ath_matmul_swiglu_fits(&xd, &wgd, &wud));
        ATH_EXPECT_OK(ath_matmul_n_gpu(&g.d, &xd, 2, wp, op));
        ATH_EXPECT_OK(ath_swiglu_gpu(&g.d, &gd, &ud, &hd));
        ATH_EXPECT_OK(ath_matmul_swiglu_gpu(&g.d, &xd, &wgd, &wud, &fd));
        ATH_EXPECT(same_bits(&g, &fd, &hd));
    }
    ath_tensor x2 = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(2, 64)), w2 = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(8, 64));
    ath_tensor x2d = up(&g, &x2), w2d = up(&g, &w2);
    ATH_EXPECT(!ath_matmul_swiglu_fits(&x2d, &w2d, &w2d));   /* two rows: not this kernel */
    gpu_close(&g);
}

/* ---- norms ----------------------------------------------------------------------- */

/* The residual add fused into the next norm (step 10): x and out with the
 * bits of ath_add_gpu followed by ath_rmsnorm_gpu, in bf16 and f32, rows of
 * 1024 and of 128 (two rows to a warp), and a row count that leaves a warp
 * half empty. */
ATH_TEST(gpu_add_rmsnorm)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const struct { ath_dtype dt; int64_t rows, D; } cases[] = {
        {ATH_DTYPE_BF16, 37, 1024}, {ATH_DTYPE_F32, 37, 1024}, {ATH_DTYPE_BF16, 33, 128}, {ATH_DTYPE_BF16, 5, 64}};
    for (size_t i = 0; i < ATH_ARRAY_LEN(cases); i++) {
        const ath_dtype dt = cases[i].dt;
        const int64_t R = cases[i].rows, D = cases[i].D;
        ath_tensor x = rand_t(&g, dt, -2, 2, SHAPE(R, D)), y = rand_t(&g, dt, -2, 2, SHAPE(R, D));
        ath_tensor w = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(D)), o = host(&g, dt, SHAPE(R, D));
        ath_tensor x1 = up(&g, &x), x2 = up(&g, &x), yd = up(&g, &y), wd = up(&g, &w), o1 = up(&g, &o), o2 = up(&g, &o);
        ATH_EXPECT(ath_add_rmsnorm_fits(&x1, &yd, &wd));
        ATH_EXPECT_OK(ath_add_gpu(&g.d, &x1, &yd, &x1));
        ATH_EXPECT_OK(ath_rmsnorm_gpu(&g.d, &x1, &wd, 1.0f, 1e-6f, &o1));
        ATH_EXPECT_OK(ath_add_rmsnorm_gpu(&g.d, &x2, &yd, &wd, 1.0f, 1e-6f, &o2));
        ATH_EXPECT(same_bits(&g, &x1, &x2));
        ATH_EXPECT(same_bits(&g, &o1, &o2));
    }
    gpu_close(&g);
}

ATH_TEST(gpu_norms)
{
    gpu g;
    GPU_OR_SKIP(g);
    const ath_dtype cfg[][2] = {{ATH_DTYPE_F32, ATH_DTYPE_F32}, {ATH_DTYPE_BF16, ATH_DTYPE_BF16},
                                {ATH_DTYPE_BF16, ATH_DTYPE_F32}};
    for (int c = 0; c < 3; c++) {
        const ath_dtype in = cfg[c][0], ot = cfg[c][1];
        char what[96];
        for (int offset = 0; offset < 2; offset++) {
            ath_tensor x = rand_t(&g, in, -2, 2, SHAPE(5, 1000)), w = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(1000));
            ath_tensor want = host(&g, ot, SHAPE(5, 1000));
            ATH_REQUIRE_OK(ath_rmsnorm_ref(&x, &w, (float)offset, 1e-6f, &want));
            ath_tensor xd = up(&g, &x), wd = up(&g, &w), out = up(&g, &want);
            ATH_EXPECT_OK(ath_rmsnorm_gpu(&g.d, &xd, &wd, (float)offset, 1e-6f, &out));
            snprintf(what, sizeof what, "rmsnorm w_offset %d, %s in", offset, dt_name(in));
            EXPECT_CLOSE(g, what, out, want, 5e-6, 1);
        }
        {
            ath_tensor x = rand_t(&g, in, -2, 2, SHAPE(17, 128)), z = rand_t(&g, in, -4, 4, SHAPE(17, 128));
            ath_tensor w = rand_t(&g, ATH_DTYPE_F32, 0.5f, 1.5f, SHAPE(128)), want = host(&g, ot, SHAPE(17, 128));
            ATH_REQUIRE_OK(ath_rmsnorm_gated_ref(&x, &z, &w, 1e-6f, &want));
            ath_tensor xd = up(&g, &x), zd = up(&g, &z), wd = up(&g, &w), out = up(&g, &want);
            ATH_EXPECT_OK(ath_rmsnorm_gated_gpu(&g.d, &xd, &zd, &wd, 1e-6f, &out));
            snprintf(what, sizeof what, "rmsnorm_gated, %s in", dt_name(in));
            /* with bf16 x the normalized value is rounded to bf16 first: one
             * flipped rounding there is up to 2^-8 of an output */
            EXPECT_CLOSE(g, what, out, want, in == ATH_DTYPE_BF16 ? 1.0 / 256 : 5e-6, 2);
        }
        {
            ath_tensor x = rand_t(&g, in, -2, 2, SHAPE(9, 7, 100)), want = host(&g, ot, SHAPE(9, 7, 100));
            ATH_REQUIRE_OK(ath_l2norm_ref(&x, 1e-6f, &want));
            ath_tensor xd = up(&g, &x), out = up(&g, &want);
            ATH_EXPECT_OK(ath_l2norm_gpu(&g.d, &xd, 1e-6f, &out));
            snprintf(what, sizeof what, "l2norm, %s in", dt_name(in));
            EXPECT_CLOSE(g, what, out, want, 5e-6, 1);
        }
    }
    gpu_close(&g);
}

/* ---- rope -------------------------------------------------------------------------- */

ATH_TEST(gpu_rope)
{
    gpu g;
    GPU_OR_SKIP(g);
    /* long positions too: the frequencies must be the reference's, bit for bit */
    const int32_t pv[] = {0, 1, 5, 1000, 100000, 262143};
    ath_tensor pos = host(&g, ATH_DTYPE_I32, SHAPE(6));
    memcpy(pos.data, pv, sizeof pv);
    const ath_dtype cfg[][2] = {{ATH_DTYPE_F32, ATH_DTYPE_F32}, {ATH_DTYPE_BF16, ATH_DTYPE_BF16},
                                {ATH_DTYPE_BF16, ATH_DTYPE_F32}};
    const int32_t dims[] = {64, 256};
    for (int c = 0; c < 3; c++)
        for (int r = 0; r < 2; r++) {
            ath_tensor x = rand_t(&g, cfg[c][0], -2, 2, SHAPE(6, 3, 256)), want = host(&g, cfg[c][1], SHAPE(6, 3, 256));
            ATH_REQUIRE_OK(ath_rope_ref(&x, &pos, dims[r], 1e7f, &want));
            ath_tensor xd = up(&g, &x), pd = up(&g, &pos), out = up(&g, &want);
            ATH_EXPECT_OK(ath_rope_gpu(&g.d, &xd, &pd, dims[r], 1e7f, &out));
            char what[96];
            snprintf(what, sizeof what, "rope rope_dim %d, %s in", dims[r], dt_name(cfg[c][0]));
            /* bf16 tables: cos and sin rounded to bf16, a flip there is 2^-8 */
            EXPECT_CLOSE(g, what, out, want, cfg[c][0] == ATH_DTYPE_BF16 ? 1.0 / 256 : 1e-6, 2);
        }
    gpu_close(&g);
}

/* ---- elementwise -------------------------------------------------------------------- */

ATH_TEST(gpu_elementwise)
{
    gpu g;
    GPU_OR_SKIP(g);
    const ath_dtype cfg[][2] = {{ATH_DTYPE_F32, ATH_DTYPE_F32}, {ATH_DTYPE_BF16, ATH_DTYPE_BF16},
                                {ATH_DTYPE_BF16, ATH_DTYPE_F32}};
    for (int c = 0; c < 3; c++) {
        ath_tensor a = rand_t(&g, cfg[c][0], -8, 8, SHAPE(3, 1001)), b = rand_t(&g, cfg[c][0], -8, 8, SHAPE(3, 1001));
        ath_tensor want = host(&g, cfg[c][1], SHAPE(3, 1001));
        ath_tensor ad = up(&g, &a), bd = up(&g, &b), out = up(&g, &want);
        char what[96];
        ATH_REQUIRE_OK(ath_swiglu_ref(&a, &b, &want));
        ATH_EXPECT_OK(ath_swiglu_gpu(&g.d, &ad, &bd, &out));
        snprintf(what, sizeof what, "swiglu, %s in", dt_name(cfg[c][0]));
        EXPECT_CLOSE(g, what, out, want, 1e-6, 1);
        ATH_REQUIRE_OK(ath_sigmoid_mul_ref(&a, &b, &want));
        ATH_EXPECT_OK(ath_sigmoid_mul_gpu(&g.d, &ad, &bd, &out));
        snprintf(what, sizeof what, "sigmoid_mul, %s in", dt_name(cfg[c][0]));
        EXPECT_CLOSE(g, what, out, want, 1e-6, 1);
        ATH_REQUIRE_OK(ath_add_ref(&a, &b, &want));
        ATH_EXPECT_OK(ath_add_gpu(&g.d, &ad, &bd, &out));
        snprintf(what, sizeof what, "add, %s in", dt_name(cfg[c][0]));
        EXPECT_CLOSE(g, what, out, want, 0, 0);   /* one rounding of the same sum */
    }
    /* the residual add in place: out is a */
    ath_tensor a = rand_t(&g, ATH_DTYPE_BF16, -8, 8, SHAPE(4, 999)), b = rand_t(&g, ATH_DTYPE_BF16, -8, 8, SHAPE(4, 999));
    ath_tensor ad = up(&g, &a), bd = up(&g, &b);
    ATH_REQUIRE_OK(ath_add_ref(&a, &b, &a));
    ATH_EXPECT_OK(ath_add_gpu(&g.d, &ad, &bd, &ad));
    EXPECT_CLOSE(g, "add in place", ad, a, 0, 0);
    gpu_close(&g);
}

/* ---- attention ----------------------------------------------------------------------- */

static void attn_case(ath_test *t_, gpu *g, ath_dtype in, ath_dtype ot, int64_t T, int64_t S, int64_t nh, int64_t nkv,
                      int64_t d, int64_t dv)
{
    ath_tensor q = rand_t(g, in, -1, 1, SHAPE(T, nh, d)), k = rand_t(g, in, -1, 1, SHAPE(S, nkv, d));
    ath_tensor v = rand_t(g, in, -1, 1, SHAPE(S, nkv, dv)), want = host(g, ot, SHAPE(T, nh, dv));
    const float scale = 1.0f / sqrtf((float)d);
    ATH_REQUIRE_OK(ath_attn_ref(&q, &k, &v, NULL, scale, &want));
    ath_tensor qd = up(g, &q), kd = up(g, &k), vd = up(g, &v), out = up(g, &want), split = up(g, &want);
    ATH_EXPECT_OK(ath_attn_gpu(&g->d, &qd, &kd, &vd, NULL, scale, NULL, &out));
    char what[96];
    snprintf(what, sizeof what, "attn T %lld S %lld heads %lld/%lld d %lld/%lld, %s in", (long long)T, (long long)S,
             (long long)nh, (long long)nkv, (long long)d, (long long)dv, dt_name(in));
    expect_close(t_, g, what, &out, &want, 1e-5, 1);
    /* with scratch, a few queries go split-K: the same bits as the rows */
    ATH_EXPECT_OK(ath_attn_gpu(&g->d, &qd, &kd, &vd, NULL, scale, &g->dev, &split));
    ATH_EXPECT(same_bits(g, &split, &out));
}

/* Positions (step 9): queries anywhere in a whole cache whose other rows
 * are noise, against the reference with the same positions, rows and
 * split-K alike and with the same bits; a position outside the cache gives
 * a row of NaN on the GPU. */
static void attn_pos_case(ath_test *t_, gpu *g, int64_t T, int64_t S, const int32_t *p)
{
    const int64_t nh = 8, nkv = 2, d = 256;
    ath_tensor q = rand_t(g, ATH_DTYPE_BF16, -1, 1, SHAPE(T, nh, d)), k = rand_t(g, ATH_DTYPE_BF16, -1, 1, SHAPE(S, nkv, d));
    ath_tensor v = rand_t(g, ATH_DTYPE_BF16, -1, 1, SHAPE(S, nkv, d)), want = host(g, ATH_DTYPE_BF16, SHAPE(T, nh, d));
    ath_tensor pos = host(g, ATH_DTYPE_I32, SHAPE(T));
    memcpy(pos.data, p, (size_t)T * sizeof *p);
    ATH_REQUIRE_OK(ath_attn_ref(&q, &k, &v, &pos, 0.0625f, &want));
    ath_tensor qd = up(g, &q), kd = up(g, &k), vd = up(g, &v), pd = up(g, &pos), rows = up(g, &want),
               split = up(g, &want);
    ATH_EXPECT_OK(ath_attn_gpu(&g->d, &qd, &kd, &vd, &pd, 0.0625f, NULL, &rows));
    ATH_EXPECT_OK(ath_attn_gpu(&g->d, &qd, &kd, &vd, &pd, 0.0625f, &g->dev, &split));
    char what[96];
    snprintf(what, sizeof what, "attn with positions, T %lld in a cache of %lld", (long long)T, (long long)S);
    expect_close(t_, g, what, &rows, &want, 1e-5, 1);
    ATH_EXPECT(same_bits(g, &split, &rows));
}

ATH_TEST(gpu_attn)
{
    gpu g;
    GPU_OR_SKIP(g);
    const ath_dtype cfg[][2] = {{ATH_DTYPE_F32, ATH_DTYPE_F32}, {ATH_DTYPE_BF16, ATH_DTYPE_BF16},
                                {ATH_DTYPE_BF16, ATH_DTYPE_F32}};
    for (int c = 0; c < 3; c++) {
        attn_case(t_, &g, cfg[c][0], cfg[c][1], 5, 9, 8, 2, 256, 256);     /* the 0.8B shapes, a short prompt */
        attn_case(t_, &g, cfg[c][0], cfg[c][1], 75, 75, 4, 1, 64, 96);     /* several tiles of keys */
        attn_case(t_, &g, cfg[c][0], cfg[c][1], 1, 300, 6, 3, 100, 1024);  /* one token, a long cache */
        attn_case(t_, &g, cfg[c][0], cfg[c][1], 3, 200, 6, 2, 128, 40);    /* groups of 3: a head per split block */
    }

    /* decode equals the last row of a prompt short enough not to take the
     * tensor cores, bit for bit (the long prompts: gpu_attn_mma) */
    ath_tensor q = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(70, 8, 256)), k = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(70, 2, 256));
    ath_tensor v = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(70, 2, 256)), o = host(&g, ATH_DTYPE_BF16, SHAPE(70, 8, 256));
    ath_tensor qd = up(&g, &q), kd = up(&g, &k), vd = up(&g, &v), od = up(&g, &o), q1, o1, last, qs, os;
    ATH_REQUIRE_OK(ath_tensor_slice(&qd, 0, 70 - (ATH_ATTN_MMA_MIN_T - 1), ATH_ATTN_MMA_MIN_T - 1, &qs));
    ATH_REQUIRE_OK(ath_tensor_slice(&od, 0, 70 - (ATH_ATTN_MMA_MIN_T - 1), ATH_ATTN_MMA_MIN_T - 1, &os));
    ATH_EXPECT_OK(ath_attn_gpu(&g.d, &qs, &kd, &vd, NULL, 0.0625f, NULL, &os));
    ATH_REQUIRE_OK(ath_tensor_slice(&qd, 0, 69, 1, &q1));
    ath_tensor o1h = host(&g, ATH_DTYPE_BF16, SHAPE(1, 8, 256));
    o1 = up(&g, &o1h);
    ATH_EXPECT_OK(ath_attn_gpu(&g.d, &q1, &kd, &vd, NULL, 0.0625f, &g.dev, &o1));   /* split-K */
    ATH_REQUIRE_OK(ath_tensor_slice(&od, 0, 69, 1, &last));
    ATH_EXPECT(same_bits(&g, &o1, &last));
    /* the same token given its position, over the cache as a whole */
    ath_tensor ph = host(&g, ATH_DTYPE_I32, SHAPE(1));
    ((int32_t *)ph.data)[0] = 69;
    ath_tensor pd = up(&g, &ph), o2 = up(&g, &o1h);
    ATH_EXPECT_OK(ath_attn_gpu(&g.d, &q1, &kd, &vd, &pd, 0.0625f, &g.dev, &o2));
    ATH_EXPECT(same_bits(&g, &o2, &last));

    static const int32_t p1[] = {0}, p3[] = {7, 300, 999}, p8[] = {0, 1, 255, 256, 257, 511, 512, 1999};
    attn_pos_case(t_, &g, 1, 1, p1);
    attn_pos_case(t_, &g, 3, 1000, p3);
    attn_pos_case(t_, &g, 8, 2000, p8);

    /* a position outside the cache: NaN, not a read outside it */
    ((int32_t *)ph.data)[0] = 70;
    pd = up(&g, &ph);
    ATH_EXPECT_OK(ath_attn_gpu(&g.d, &q1, &kd, &vd, &pd, 0.0625f, &g.dev, &o2));
    ath_tensor nan_row = down(&g, &o2);
    ATH_EXPECT(isnan(ath_load_f32(nan_row.data, nan_row.dtype, 0)));
    gpu_close(&g);
}

/* Prompts on the tensor cores (step 10). The probabilities are rounded to
 * bf16 before they multiply the values (ops.h), which moves every weight by
 * a relative 2^-8 at most: out = Σ w_j v_j with Σ w_j = 1 moves by at most
 * 2^-8 Σ_j w_j |v_j − out| <= 2^-8 (A + |out|), A the same attention over
 * |v|. Against the reference in fp32, plus the rounding of the output to
 * bf16 (2^-8 |got|) and a little for the fp32 sums. The scale is larger than
 * a model's, so that the softmax is peaked and a key taken or missed by
 * mistake shows. */
static void attn_mma_case(ath_test *t_, gpu *g, int64_t T, int64_t S, int64_t nh, int64_t nkv, int64_t d,
                            const int32_t *p)
{
    ath_tensor q = rand_t(g, ATH_DTYPE_BF16, -1, 1, SHAPE(T, nh, d)), k = rand_t(g, ATH_DTYPE_BF16, -1, 1, SHAPE(S, nkv, d));
    ath_tensor v = rand_t(g, ATH_DTYPE_BF16, -1, 1, SHAPE(S, nkv, d)), va = host(g, ATH_DTYPE_BF16, SHAPE(S, nkv, d));
    for (int64_t i = 0; i < ath_tensor_numel(&v); i++)
        ath_store_f32(va.data, ATH_DTYPE_BF16, i, fabsf(ath_load_f32(v.data, ATH_DTYPE_BF16, i)));
    ath_tensor pos = host(g, ATH_DTYPE_I32, SHAPE(T));
    if (p)
        memcpy(pos.data, p, (size_t)T * sizeof *p);
    ath_tensor want = host(g, ATH_DTYPE_F32, SHAPE(T, nh, d)), wabs = host(g, ATH_DTYPE_F32, SHAPE(T, nh, d));
    const float scale = 0.25f;
    ATH_REQUIRE_OK(ath_attn_ref(&q, &k, &v, p ? &pos : NULL, scale, &want));
    ATH_REQUIRE_OK(ath_attn_ref(&q, &k, &va, p ? &pos : NULL, scale, &wabs));
    ath_tensor oh = host(g, ATH_DTYPE_BF16, SHAPE(T, nh, d));
    ath_tensor qd = up(g, &q), kd = up(g, &k), vd = up(g, &v), pd = up(g, &pos), od = up(g, &oh);
    ATH_EXPECT_OK(ath_attn_gpu(&g->d, &qd, &kd, &vd, p ? &pd : NULL, scale, &g->dev, &od));
    ath_tensor got = down(g, &od);
    double worst = 0;
    for (int64_t i = 0; i < ath_tensor_numel(&want); i++) {
        const double w = ((const float *)want.data)[i], a = ((const float *)wabs.data)[i];
        const double x = ath_load_f32(got.data, ATH_DTYPE_BF16, i);
        const double bound = (a + fabs(w)) / 255 + fabs(x) / 256 + 1e-6;   /* 2^-8 / (1 - 2^-8), 2^-8 */
        const double r = fabs(x - w) / bound;
        if (!(r <= worst))
            worst = isnan(r) ? INFINITY : r;
    }
    char what[96];
    snprintf(what, sizeof what, "attn on tensor cores, T %lld S %lld heads %lld/%lld d %lld", (long long)T,
             (long long)S, (long long)nh, (long long)nkv, (long long)d);
    if (getenv("ATH_GPU_OPS_DETAIL") || worst > 1)
        printf("    %-56s error %.2f of its bound\n", what, worst);
    ATH_EXPECT(worst <= 1);
}

ATH_TEST(gpu_attn_mma)
{
    gpu g;
    GPU_OR_SKIP(g);
    attn_mma_case(t_, &g, 200, 200, 8, 2, 256, NULL);    /* the 0.8B heads, a prompt of 3 + tiles */
    attn_mma_case(t_, &g, 130, 300, 8, 2, 256, NULL);    /* the last 130 of 300 positions        */
    attn_mma_case(t_, &g, 64, 64, 4, 4, 128, NULL);      /* one tile, no grouping, d 128         */
    attn_mma_case(t_, &g, 77, 77, 6, 2, 64, NULL);       /* d 64, rows past T in the last block   */
    int32_t p[40];
    for (int i = 0; i < 40; i++)
        p[i] = (i * 97 + 13) % 1000;                      /* positions anywhere in a cache of 1000 */
    attn_mma_case(t_, &g, 40, 1000, 8, 2, 256, p);

    /* a prompt in pieces of at least ATH_ATTN_MMA_MIN_T queries, each over the
     * whole cache with its positions, gives the bits of the prompt at once;
     * decoding the last token gives the last row within the bound above */
    const int64_t T = 150, nh = 8, nkv = 2, d = 256;
    ath_tensor q = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(T, nh, d)), k = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(T, nkv, d));
    ath_tensor v = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(T, nkv, d)), o = host(&g, ATH_DTYPE_BF16, SHAPE(T, nh, d));
    ath_tensor ph = host(&g, ATH_DTYPE_I32, SHAPE(T));
    for (int64_t t = 0; t < T; t++)
        ((int32_t *)ph.data)[t] = (int32_t)t;
    ath_tensor qd = up(&g, &q), kd = up(&g, &k), vd = up(&g, &v), pd = up(&g, &ph), all = up(&g, &o), parts = up(&g, &o);
    ATH_EXPECT_OK(ath_attn_gpu(&g.d, &qd, &kd, &vd, &pd, 0.0625f, &g.dev, &all));
    const int64_t cuts[] = {0, 16, 90, 150};
    for (int i = 0; i < 3; i++) {
        ath_tensor qp, pp, op;
        ATH_REQUIRE_OK(ath_tensor_slice(&qd, 0, cuts[i], cuts[i + 1] - cuts[i], &qp));
        ATH_REQUIRE_OK(ath_tensor_slice(&pd, 0, cuts[i], cuts[i + 1] - cuts[i], &pp));
        ATH_REQUIRE_OK(ath_tensor_slice(&parts, 0, cuts[i], cuts[i + 1] - cuts[i], &op));
        ATH_EXPECT_OK(ath_attn_gpu(&g.d, &qp, &kd, &vd, &pp, 0.0625f, &g.dev, &op));
    }
    ATH_EXPECT(same_bits(&g, &all, &parts));

    /* a position outside the cache: a row of NaN, the other rows as before */
    ((int32_t *)ph.data)[100] = (int32_t)T;
    ath_tensor pbad = up(&g, &ph), bad = up(&g, &o);
    ATH_EXPECT_OK(ath_attn_gpu(&g.d, &qd, &kd, &vd, &pbad, 0.0625f, &g.dev, &bad));
    ath_tensor bh = down(&g, &bad), ah = down(&g, &all);
    bool nan_row = true, others = true;
    for (int64_t i = 0; i < T * nh * d; i++) {
        const bool in_row = i / (nh * d) == 100;
        const float x = ath_load_f32(bh.data, ATH_DTYPE_BF16, i);
        if (in_row)
            nan_row = nan_row && isnan(x);
        else
            others = others && ((uint16_t *)bh.data)[i] == ((uint16_t *)ah.data)[i];
    }
    ATH_EXPECT(nan_row);
    ATH_EXPECT(others);
    gpu_close(&g);
}

/* Long caches (step 14): keys at positions up to 131,199, the decode and
 * split-K kernels against the reference (the tolerance of short caches),
 * the tensor-core prompt kernel over the last 16 positions of a 131,072-key
 * cache within its bound, and attention over a long int8 cache, bit for
 * bit the attention over what it reads back as. */
ATH_TEST(gpu_attn_long)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const int32_t p4[] = {131071, 131199, 65536, 100};
    attn_pos_case(t_, &g, 4, 131200, p4);
    int32_t p16[16];
    for (int i = 0; i < 16; i++)
        p16[i] = 131072 - 16 + i;
    attn_mma_case(t_, &g, 16, 131072, 2, 1, 256, p16);

    enum { S = 131200, NKV = 2, NH = 8, D = 256 };
    ath_tensor ph = host(&g, ATH_DTYPE_I32, SHAPE(S));
    for (int i = 0; i < S; i++)
        ((int32_t *)ph.data)[i] = i;
    ath_tensor pd = up(&g, &ph), cd[2], sd[2], back[2];
    for (int kv = 0; kv < 2; kv++) {
        ath_tensor x = rand_t(&g, ATH_DTYPE_BF16, -2, 2, SHAPE(S, NKV, D)), xd = up(&g, &x);
        ath_tensor c = host(&g, ATH_DTYPE_I8, SHAPE(S, NKV, D)), sc = host(&g, ATH_DTYPE_F32, SHAPE(S, NKV, D / 32));
        cd[kv] = up(&g, &c);
        sd[kv] = up(&g, &sc);
        ATH_EXPECT_OK(ath_kv_store_gpu(&g.d, &xd, &pd, &cd[kv], &sd[kv]));
        back[kv] = up(&g, &x);
        ATH_EXPECT_OK(ath_kv_load_gpu(&g.d, &cd[kv], &sd[kv], &back[kv]));
    }
    for (int64_t T = 1; T <= 4; T += 3)
        for (int split = 0; split < 2; split++) {
            ath_tensor q = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(T, NH, D)), qd = up(&g, &q);
            ath_tensor qp = host(&g, ATH_DTYPE_I32, SHAPE(T));
            memcpy(qp.data, p4, (size_t)T * sizeof(int32_t));
            ath_tensor qpd = up(&g, &qp), oh = host(&g, ATH_DTYPE_BF16, SHAPE(T, NH, D));
            ath_tensor o1 = up(&g, &oh), o2 = up(&g, &oh);
            ath_dev_arena *scr = split ? &g.dev : NULL;
            ATH_EXPECT_OK(ath_attn_gpu(&g.d, &qd, &back[0], &back[1], &qpd, 0.0625f, scr, &o1));
            ATH_EXPECT_OK(ath_attn_q8_gpu(&g.d, &qd, &cd[0], &sd[0], &cd[1], &sd[1], &qpd, 0.0625f, scr, &o2));
            ATH_EXPECT(same_bits(&g, &o1, &o2));
        }
    gpu_close(&g);
}

/* ---- scatter (step 9) ------------------------------------------------------------------ */

ATH_TEST(gpu_scatter_rows)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const struct { ath_dtype dt; int64_t row; } kinds[] = {{ATH_DTYPE_BF16, 512}, {ATH_DTYPE_F32, 7},
                                                                    {ATH_DTYPE_BF16, 3}};
    for (size_t i = 0; i < ATH_ARRAY_LEN(kinds); i++) {
        ath_tensor src = rand_t(&g, kinds[i].dt, -1, 1, SHAPE(4, kinds[i].row));
        ath_tensor dst = rand_t(&g, kinds[i].dt, -1, 1, SHAPE(10, kinds[i].row));
        ath_tensor idx = host(&g, ATH_DTYPE_I32, SHAPE(4));
        static const int32_t rows[] = {9, 0, 4, 5};
        memcpy(idx.data, rows, sizeof rows);
        ath_tensor sd = up(&g, &src), dd = up(&g, &dst), id = up(&g, &idx);
        ATH_REQUIRE_OK(ath_scatter_rows_ref(&src, &idx, &dst));
        ATH_EXPECT_OK(ath_scatter_rows_gpu(&g.d, &sd, &id, &dd));
        EXPECT_CLOSE(g, "scatter_rows", dd, dst, 0, 0);
    }
    gpu_close(&g);
}

/* ---- convolution ---------------------------------------------------------------------- */

ATH_TEST(gpu_conv)
{
    gpu g;
    GPU_OR_SKIP(g);
    const ath_dtype cfg[][2] = {{ATH_DTYPE_F32, ATH_DTYPE_F32}, {ATH_DTYPE_BF16, ATH_DTYPE_BF16},
                                {ATH_DTYPE_BF16, ATH_DTYPE_F32}};
    for (int c = 0; c < 3; c++)
        for (int act = 0; act < 2; act++) {
            const ath_dtype in = cfg[c][0], ot = cfg[c][1];
            ath_tensor x = rand_t(&g, in, -2, 2, SHAPE(7, 300)), w = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(300, 1, 4));
            ath_tensor state = rand_t(&g, in, -2, 2, SHAPE(3, 300)), want = host(&g, ot, SHAPE(7, 300));
            ath_tensor sd = up(&g, &state);
            ath_tensor xd = up(&g, &x), wd = up(&g, &w), out = up(&g, &want);
            ATH_REQUIRE_OK(ath_conv_ref(&x, &w, &state, act ? ATH_ACT_SILU : ATH_ACT_NONE, &want));
            ATH_EXPECT_OK(ath_conv_gpu(&g.d, &xd, &wd, &sd, act ? ATH_ACT_SILU : ATH_ACT_NONE, &out));
            char what[96];
            snprintf(what, sizeof what, "conv %s, %s in", act ? "silu" : "none", dt_name(in));
            EXPECT_CLOSE(g, what, out, want, 1e-6, 1);
            snprintf(what, sizeof what, "conv state, %s", dt_name(in));
            EXPECT_CLOSE(g, what, sd, state, 0, 0);   /* the state holds inputs */
        }

    /* 10 tokens at once = 4 + 1 + 5, outputs and state bit for bit */
    ath_tensor x = rand_t(&g, ATH_DTYPE_BF16, -2, 2, SHAPE(10, 77)), w = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(77, 4));
    ath_tensor zero = host(&g, ATH_DTYPE_BF16, SHAPE(3, 77)), o = host(&g, ATH_DTYPE_BF16, SHAPE(10, 77));
    ath_tensor xd = up(&g, &x), wd = up(&g, &w), s_all = up(&g, &zero), s_parts = up(&g, &zero);
    ath_tensor o_all = up(&g, &o), o_parts = up(&g, &o);
    ATH_EXPECT_OK(ath_conv_gpu(&g.d, &xd, &wd, &s_all, ATH_ACT_SILU, &o_all));
    const int64_t cuts[] = {0, 4, 5, 10};
    for (int p = 0; p < 3; p++) {
        ath_tensor xp, op;
        ATH_REQUIRE_OK(ath_tensor_slice(&xd, 0, cuts[p], cuts[p + 1] - cuts[p], &xp));
        ATH_REQUIRE_OK(ath_tensor_slice(&o_parts, 0, cuts[p], cuts[p + 1] - cuts[p], &op));
        ATH_EXPECT_OK(ath_conv_gpu(&g.d, &xp, &wd, &s_parts, ATH_ACT_SILU, &op));
    }
    ATH_EXPECT(same_bits(&g, &o_all, &o_parts));
    ATH_EXPECT(same_bits(&g, &s_all, &s_parts));
    gpu_close(&g);
}

/* ---- Gated DeltaNet ------------------------------------------------------------------- */

ATH_TEST(gpu_gdn_gates)
{
    gpu g;
    GPU_OR_SKIP(g);
    const ath_dtype cfg[][2] = {{ATH_DTYPE_F32, ATH_DTYPE_F32}, {ATH_DTYPE_BF16, ATH_DTYPE_BF16},
                                {ATH_DTYPE_BF16, ATH_DTYPE_F32}};
    for (int c = 0; c < 3; c++) {
        /* a spans the softplus threshold (20) */
        ath_tensor a = rand_t(&g, cfg[c][0], -30, 30, SHAPE(9, 16)), b = rand_t(&g, cfg[c][0], -6, 6, SHAPE(9, 16));
        ath_tensor a_log = rand_t(&g, ATH_DTYPE_F32, -2, 2, SHAPE(16)), dt_bias = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(16));
        ath_tensor gw = host(&g, ATH_DTYPE_F32, SHAPE(9, 16)), bw = host(&g, cfg[c][1], SHAPE(9, 16));
        ATH_REQUIRE_OK(ath_gdn_gates_ref(&a, &b, &a_log, false, &dt_bias, &gw, &bw));
        ath_tensor ad = up(&g, &a), bd = up(&g, &b), ld = up(&g, &a_log), dd = up(&g, &dt_bias);
        ath_tensor go = up(&g, &gw), bo = up(&g, &bw);
        ATH_EXPECT_OK(ath_gdn_gates_gpu(&g.d, &ad, &bd, &ld, false, &dd, &go, &bo));
        char what[96];
        snprintf(what, sizeof what, "gdn_gates g, %s in", dt_name(cfg[c][0]));
        EXPECT_CLOSE(g, what, go, gw, 1e-6, 1);
        snprintf(what, sizeof what, "gdn_gates beta, %s in", dt_name(cfg[c][0]));
        EXPECT_CLOSE(g, what, bo, bw, 1e-6, 1);
    }
    gpu_close(&g);
}

/* q and k L2-normalized (in f32, as the forward pass gives them), v, gates. */
typedef struct {
    ath_tensor q, k, v, g, beta, state;
} gdn_in;

/* q and k as the forward pass gives them, not normalized (the op does it,
 * step 10), in the dtype of v; J updates per token (step 19). */
static gdn_in gdn_inputs(gpu *g, ath_dtype vdt, int64_t T, int64_t J, int64_t nk, int64_t dk, int64_t nv, int64_t dv)
{
    gdn_in in;
    in.q = rand_t(g, vdt, -1, 1, SHAPE(T, nk, dk));
    in.k = rand_t(g, vdt, -1, 1, SHAPE(T, nk * J, dk));
    in.v = rand_t(g, vdt, -1, 1, SHAPE(T, nv * J, dv));
    in.g = rand_t(g, ATH_DTYPE_F32, -2, 0, SHAPE(T, nv));
    in.beta = rand_t(g, vdt, 0, 1, SHAPE(T, nv * J));
    in.state = rand_t(g, ATH_DTYPE_F32, -0.5f, 0.5f, SHAPE(nv, dk, dv));
    return in;
}

ATH_TEST(gpu_gdn)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const struct { int64_t T, J, nk, dk, nv, dv; } shapes[] = {
        {6, 1, 2, 128, 4, 128},    /* the 0.8B head dims, two value heads per key head */
        {1, 1, 16, 128, 16, 128},  /* one decoded token, the 0.8B head counts */
        {40, 1, 1, 100, 3, 100},   /* dims that are not multiples of a warp or of a block */
    };
    const ath_dtype dts[] = {ATH_DTYPE_F32, ATH_DTYPE_BF16};
    for (size_t s = 0; s < ATH_ARRAY_LEN(shapes); s++)
        for (int c = 0; c < 2; c++) {
            const int64_t T = shapes[s].T, J = shapes[s].J, nk = shapes[s].nk, dk = shapes[s].dk, nv = shapes[s].nv, dv = shapes[s].dv;
            gdn_in in = gdn_inputs(&g, dts[c], T, J, nk, dk, nv, dv);
            ath_tensor want = host(&g, dts[c], SHAPE(T, nv, dv));
            ath_tensor qd = up(&g, &in.q), kd = up(&g, &in.k), vd = up(&g, &in.v), gd = up(&g, &in.g);
            ath_tensor bd = up(&g, &in.beta), sd = up(&g, &in.state), out = up(&g, &want);
            const float q_scale = 1.0f / sqrtf((float)dk);
            ATH_REQUIRE_OK(ath_gdn_ref(&in.q, &in.k, &in.v, &in.g, &in.beta, q_scale, 1e-6f, false, &in.state, &want));
            ATH_EXPECT_OK(ath_gdn_gpu(&g.d, &qd, &kd, &vd, &gd, &bd, q_scale, 1e-6f, false, &sd, NULL, &out));
            char what[96];
            snprintf(what, sizeof what, "gdn T %lld x %lld heads %lld/%lld dims %lld/%lld, %s", (long long)T, (long long)J, (long long)nk,
                     (long long)nv, (long long)dk, (long long)dv, dt_name(dts[c]));
            EXPECT_CLOSE(g, what, out, want, 1e-5, 1);
            snprintf(what, sizeof what, "gdn state T %lld dims %lld/%lld, %s", (long long)T, (long long)dk,
                     (long long)dv, dt_name(dts[c]));
            EXPECT_CLOSE(g, what, sd, in.state, 1e-5, 0);
        }

    /* 12 tokens at once = 5 + 1 + 6, outputs and state bit for bit */
    for (int64_t J = 1; J <= 3; J += 2) {
        gdn_in in = gdn_inputs(&g, ATH_DTYPE_BF16, 12, J, 2, 128, 4, 128);
        ath_tensor o = host(&g, ATH_DTYPE_BF16, SHAPE(12, 4, 128));
        ath_tensor qd = up(&g, &in.q), kd = up(&g, &in.k), vd = up(&g, &in.v), gd = up(&g, &in.g), bd = up(&g, &in.beta);
        ath_tensor s_all = up(&g, &in.state), s_parts = up(&g, &in.state), o_all = up(&g, &o), o_parts = up(&g, &o);
        ATH_EXPECT_OK(ath_gdn_gpu(&g.d, &qd, &kd, &vd, &gd, &bd, 0.088f, 1e-6f, false, &s_all, NULL, &o_all));
        const int64_t cuts[] = {0, 5, 6, 12};
        for (int p = 0; p < 3; p++) {
            const int64_t t0 = cuts[p], n = cuts[p + 1] - cuts[p];
            ath_tensor a[6];
            ATH_REQUIRE_OK(ath_tensor_slice(&qd, 0, t0, n, &a[0]));
            ATH_REQUIRE_OK(ath_tensor_slice(&kd, 0, t0, n, &a[1]));
            ATH_REQUIRE_OK(ath_tensor_slice(&vd, 0, t0, n, &a[2]));
            ATH_REQUIRE_OK(ath_tensor_slice(&gd, 0, t0, n, &a[3]));
            ATH_REQUIRE_OK(ath_tensor_slice(&bd, 0, t0, n, &a[4]));
            ATH_REQUIRE_OK(ath_tensor_slice(&o_parts, 0, t0, n, &a[5]));
            ATH_EXPECT_OK(ath_gdn_gpu(&g.d, &a[0], &a[1], &a[2], &a[3], &a[4], 0.088f, 1e-6f, false, &s_parts, NULL, &a[5]));
        }
        ATH_EXPECT(same_bits(&g, &o_all, &o_parts));
        ATH_EXPECT(same_bits(&g, &s_all, &s_parts));
    }
    gpu_close(&g);
}

/* The chunked form for prompts (step 10): from ATH_GDN_CHUNK_MIN_T tokens
 * with a scratch arena. It computes the recurrence with another order of
 * operations, in fp32 (tests/README.md, Prompt kernels). */
ATH_TEST(gpu_gdn_chunk)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const struct { int64_t T, J, nk, dk, nv, dv; } shapes[] = {
        {64, 1, 2, 128, 4, 128},     /* one chunk, two value heads per key head */
        {200, 1, 16, 128, 16, 128},  /* the 0.8B head counts, a partial last chunk */
        {2100, 1, 2, 128, 4, 128},   /* more than one round of chunks */
        {100, 1, 1, 100, 3, 100},    /* dims that are not multiples of 32 */
        {70, 1, 1, 64, 2, 96},       /* dk and dv apart */
        {300, 3, 24, 128, 24, 64},   /* Gated DeltaProduct (step 19), chunks that split a token */
        {1000, 3, 2, 128, 4, 64},
    };
    const ath_dtype dts[] = {ATH_DTYPE_F32, ATH_DTYPE_BF16};
    for (size_t s = 0; s < ATH_ARRAY_LEN(shapes); s++)
        for (int c = 0; c < 2; c++) {
            const int64_t T = shapes[s].T, J = shapes[s].J, nk = shapes[s].nk, dk = shapes[s].dk, nv = shapes[s].nv, dv = shapes[s].dv;
            gdn_in in = gdn_inputs(&g, dts[c], T, J, nk, dk, nv, dv);
            ath_tensor want = host(&g, dts[c], SHAPE(T, nv, dv));
            ath_tensor qd = up(&g, &in.q), kd = up(&g, &in.k), vd = up(&g, &in.v), gd = up(&g, &in.g);
            ath_tensor bd = up(&g, &in.beta), sd = up(&g, &in.state), out = up(&g, &want);
            const float q_scale = 1.0f / sqrtf((float)dk);
            ATH_REQUIRE_OK(ath_gdn_ref(&in.q, &in.k, &in.v, &in.g, &in.beta, q_scale, 1e-6f, false, &in.state, &want));
            ATH_EXPECT_OK(ath_gdn_gpu(&g.d, &qd, &kd, &vd, &gd, &bd, q_scale, 1e-6f, false, &sd, &g.dev, &out));
            char what[96];
            snprintf(what, sizeof what, "gdn chunks T %lld x %lld heads %lld/%lld dims %lld/%lld, %s", (long long)T,
                     (long long)J, (long long)nk, (long long)nv, (long long)dk, (long long)dv, dt_name(dts[c]));
            EXPECT_CLOSE(g, what, out, want, 1e-4, 2);
            snprintf(what, sizeof what, "gdn chunks state T %lld dims %lld/%lld, %s", (long long)T, (long long)dk,
                     (long long)dv, dt_name(dts[c]));
            EXPECT_CLOSE(g, what, sd, in.state, 1e-4, 0);
        }

    /* 256 tokens at once = 128 + 64 + 64: pieces of whole chunks, bit for bit */
    for (int64_t J = 1; J <= 3; J += 2) {
        gdn_in in = gdn_inputs(&g, ATH_DTYPE_BF16, 256, J, 2, 128, 4, 128);
        ath_tensor o = host(&g, ATH_DTYPE_BF16, SHAPE(256, 4, 128));
        ath_tensor qd = up(&g, &in.q), kd = up(&g, &in.k), vd = up(&g, &in.v), gd = up(&g, &in.g), bd = up(&g, &in.beta);
        ath_tensor s_all = up(&g, &in.state), s_parts = up(&g, &in.state), o_all = up(&g, &o), o_parts = up(&g, &o);
        ATH_EXPECT_OK(ath_gdn_gpu(&g.d, &qd, &kd, &vd, &gd, &bd, 0.088f, 1e-6f, false, &s_all, &g.dev, &o_all));
        const int64_t cuts[] = {0, 128, 192, 256};
        for (int p = 0; p < 3; p++) {
            const int64_t t0 = cuts[p], n = cuts[p + 1] - cuts[p];
            ath_tensor a[6];
            ATH_REQUIRE_OK(ath_tensor_slice(&qd, 0, t0, n, &a[0]));
            ATH_REQUIRE_OK(ath_tensor_slice(&kd, 0, t0, n, &a[1]));
            ATH_REQUIRE_OK(ath_tensor_slice(&vd, 0, t0, n, &a[2]));
            ATH_REQUIRE_OK(ath_tensor_slice(&gd, 0, t0, n, &a[3]));
            ATH_REQUIRE_OK(ath_tensor_slice(&bd, 0, t0, n, &a[4]));
            ATH_REQUIRE_OK(ath_tensor_slice(&o_parts, 0, t0, n, &a[5]));
            ATH_EXPECT_OK(ath_gdn_gpu(&g.d, &a[0], &a[1], &a[2], &a[3], &a[4], 0.088f, 1e-6f, false, &s_parts, &g.dev, &a[5]));
        }
        ATH_EXPECT(same_bits(&g, &o_all, &o_parts));
        ATH_EXPECT(same_bits(&g, &s_all, &s_parts));
    }
    gpu_close(&g);
}

/* ---- Qwen4's ops (step 16) -------------------------------------------------------- */

ATH_TEST(gpu_qwen4_ops)
{
    gpu g;
    GPU_OR_SKIP(g);
    const ath_dtype cfg[][2] = {{ATH_DTYPE_F32, ATH_DTYPE_F32}, {ATH_DTYPE_BF16, ATH_DTYPE_BF16},
                                {ATH_DTYPE_BF16, ATH_DTYPE_F32}};
    char what[96];
    for (int c = 0; c < 3; c++) {
        const ath_dtype in = cfg[c][0], ot = cfg[c][1];
        {   /* grouped RMSNorm: 4 groups of 2048 (Qwen4's residual) and of 48 */
            static const int64_t D[] = {2048, 48};
            for (int k = 0; k < 2; k++) {
                ath_tensor x = rand_t(&g, in, -2, 2, SHAPE(3, 4 * D[k])), w = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(4 * D[k]));
                ath_tensor want = host(&g, ot, SHAPE(3, 4 * D[k]));
                ATH_REQUIRE_OK(ath_rmsnorm_groups_ref(&x, &w, 4, 1.0f, 1e-6f, &want));
                ath_tensor xd = up(&g, &x), wd = up(&g, &w), out = up(&g, &want);
                ATH_EXPECT_OK(ath_rmsnorm_groups_gpu(&g.d, &xd, &wd, 4, 1.0f, 1e-6f, &out));
                snprintf(what, sizeof what, "rmsnorm_groups D %lld, %s in", (long long)D[k], dt_name(in));
                EXPECT_CLOSE(g, what, out, want, 5e-6, 1);
            }
        }
        {   /* the gated norm with a sigmoid gate: value heads of 128 (the warp kernel) and 384 */
            static const int64_t D[] = {128, 384};
            for (int k = 0; k < 2; k++) {
                ath_tensor x = rand_t(&g, in, -2, 2, SHAPE(17, D[k])), z = rand_t(&g, in, -4, 4, SHAPE(17, D[k]));
                ath_tensor w = rand_t(&g, ATH_DTYPE_F32, 0.5f, 1.5f, SHAPE(D[k])), want = host(&g, ot, SHAPE(17, D[k]));
                ATH_REQUIRE_OK(ath_rmsnorm_gated_act_ref(&x, &z, &w, ATH_ACT_SIGMOID, 1e-6f, &want));
                ath_tensor xd = up(&g, &x), zd = up(&g, &z), wd = up(&g, &w), out = up(&g, &want);
                ATH_EXPECT_OK(ath_rmsnorm_gated_act_gpu(&g.d, &xd, &zd, &wd, ATH_ACT_SIGMOID, 1e-6f, &out));
                snprintf(what, sizeof what, "rmsnorm_gated sigmoid D %lld, %s in", (long long)D[k], dt_name(in));
                EXPECT_CLOSE(g, what, out, want, in == ATH_DTYPE_BF16 ? 1.0 / 256 : 5e-6, 2);
            }
        }
        {   /* the activations */
            static const ath_act acts[] = {ATH_ACT_NONE, ATH_ACT_SILU, ATH_ACT_SIGMOID, ATH_ACT_RELU2};
            ath_tensor x = rand_t(&g, in, -8, 8, SHAPE(3, 1001)), want = host(&g, ot, SHAPE(3, 1001));
            ath_tensor xd = up(&g, &x), out = up(&g, &want);
            for (int a = 0; a < 4; a++) {
                ATH_REQUIRE_OK(ath_act_scaled_ref(&x, acts[a], 0.25f, 2.0f, &want));
                ATH_EXPECT_OK(ath_act_scaled_gpu(&g.d, &xd, acts[a], 0.25f, 2.0f, &out));
                snprintf(what, sizeof what, "act %d, %s in", (int)acts[a], dt_name(in));
                EXPECT_CLOSE(g, what, out, want, 1e-6, 1);
            }
        }
        {   /* mix, inject (in place), ple gate */
            const int64_t T = 5, G = 4, D = 2048;
            ath_tensor m = rand_t(&g, in, -2, 2, SHAPE(T, G * D)), n = rand_t(&g, in, -2, 2, SHAPE(T, G * D));
            ath_tensor y = rand_t(&g, in, -2, 2, SHAPE(T, D)), w = rand_t(&g, in, 0, 2, SHAPE(T, G));
            ath_tensor want = host(&g, ot, SHAPE(T, D));
            ath_tensor md = up(&g, &m), nd = up(&g, &n), yd = up(&g, &y), wd = up(&g, &w), out = up(&g, &want);
            ATH_REQUIRE_OK(ath_hc_mix_ref(&m, &n, G, &want));
            ATH_EXPECT_OK(ath_hc_mix_gpu(&g.d, &md, &nd, G, &out));
            snprintf(what, sizeof what, "hc_mix, %s in", dt_name(in));
            EXPECT_CLOSE(g, what, out, want, 0, 0);   /* the same sums in the same order */
            ath_tensor xi = rand_t(&g, ot, -2, 2, SHAPE(T, G * D));
            ath_tensor xid = up(&g, &xi);
            ATH_REQUIRE_OK(ath_hc_inject_ref(&xi, &y, &w, G, &xi));
            ATH_EXPECT_OK(ath_hc_inject_gpu(&g.d, &xid, &yd, &wd, G, &xid));
            snprintf(what, sizeof what, "hc_inject in place, %s in", dt_name(in));
            EXPECT_CLOSE(g, what, xid, xi, 0, 0);
            const int64_t PG = 8, PD = 128;
            ath_tensor k = rand_t(&g, in, -1, 1, SHAPE(T, PG * PD)), q = rand_t(&g, in, -1, 1, SHAPE(T, PG * PD));
            ath_tensor v = rand_t(&g, in, -2, 2, SHAPE(T, PD)), pw = host(&g, ot, SHAPE(T, PG * PD));
            ath_tensor kd = up(&g, &k), qd = up(&g, &q), vd = up(&g, &v), po = up(&g, &pw);
            ATH_REQUIRE_OK(ath_ple_gate_ref(&k, &q, &v, PG, &pw));
            ATH_EXPECT_OK(ath_ple_gate_gpu(&g.d, &kd, &qd, &vd, PG, &po));
            snprintf(what, sizeof what, "ple_gate, %s in", dt_name(in));
            /* the dot product in a warp's order: with bf16 outputs one flipped
             * rounding of s moves the gate by a bf16 ulp */
            EXPECT_CLOSE(g, what, po, pw, ot == ATH_DTYPE_BF16 ? 1.0 / 64 : 1e-5, 2);
        }
        {   /* the dilated convolution: a prompt, then one token */
            const int64_t C = 256, K = 4, dil = 3;
            for (int64_t T = 7; T >= 1; T -= 6) {
                ath_tensor x = rand_t(&g, in, -2, 2, SHAPE(T, C)), w = rand_t(&g, in, -1, 1, SHAPE(C, K));
                ath_tensor st = rand_t(&g, in, -2, 2, SHAPE((K - 1) * dil, C)), want = host(&g, in, SHAPE(T, C));
                ath_tensor xd = up(&g, &x), wd = up(&g, &w), sd = up(&g, &st), out = up(&g, &want);
                ATH_REQUIRE_OK(ath_conv_dilated_ref(&x, &w, &st, dil, ATH_ACT_SILU, &want));
                ATH_EXPECT_OK(ath_conv_dilated_gpu(&g.d, &xd, &wd, &sd, dil, ATH_ACT_SILU, &out));
                snprintf(what, sizeof what, "conv dilated T %lld, %s", (long long)T, dt_name(in));
                EXPECT_CLOSE(g, what, out, want, 1e-6, 1);
                EXPECT_CLOSE(g, "conv dilated state", sd, st, 0, 0);
            }
        }
        if (in == ot) {   /* the indexer's compressed keys: a prompt of 37 tokens from 5, then one token */
            const int64_t CAP = 64, D = 128, R = 4;
            ath_tensor keys = rand_t(&g, in, -2, 2, SHAPE(CAP, D)), w = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(D));
            ath_tensor want = rand_t(&g, in, -1, 1, SHAPE(CAP / R, D));
            ath_tensor kd = up(&g, &keys), wd = up(&g, &w), out = up(&g, &want);
            const int64_t T0[2] = {5, 43}, TN[2] = {37, 1};
            for (int k = 0; k < 2; k++) {
                ath_tensor pos = host(&g, ATH_DTYPE_I32, SHAPE(TN[k]));
                for (int64_t i = 0; i < TN[k]; i++)
                    ((int32_t *)pos.data)[i] = (int32_t)(T0[k] + i);
                ath_tensor pd = up(&g, &pos);
                ATH_REQUIRE_OK(ath_ix_compress_ref(&keys, &pos, R, &w, 1.0f, 1e-6f, 64, 1e7f, 0, &want));
                ATH_EXPECT_OK(ath_ix_compress_gpu(&g.d, &kd, &pd, R, &wd, 1.0f, 1e-6f, 64, 1e7f, 0, &out));
                snprintf(what, sizeof what, "ix_compress %lld tokens, %s", (long long)TN[k], dt_name(in));
                /* the sum of squares in the block's order */
                EXPECT_CLOSE(g, what, out, want, 1e-5, 1);
            }
        }
    }
    gpu_close(&g);
}

/* Qwen4's sparse attention (step 17): the indexer's picks on the GPU are
 * the reference's, ids and counts alike (the same scores to the bit),
 * with ties among the scores (repeated compressed keys) and queries before
 * and past the budget; attention over the picked keys within tolerance of
 * the reference, split-K with the bits of the rows. The tiny shapes, then
 * Qwen4-35B-A3B's. */
static void sparse_case(ath_test *t_, gpu *g, ath_dtype dt, int64_t R, int64_t GB, int64_t groups, int64_t H,
                        int64_t D, int64_t nh, int64_t nkv, int64_t hd, int64_t T, const int32_t *p, bool weighted)
{
    const int64_t S = groups * R, rs = GB * R + R - 1;
    ath_tensor q = rand_t(g, dt, -1, 1, SHAPE(T, H, D)), comp = rand_t(g, dt, -1, 1, SHAPE(groups, D));
    for (int64_t r = 3; r < groups; r += 7)   /* ties: some keys repeat an earlier one */
        memcpy((char *)comp.data + (size_t)(r * D) * ath_dtype_size(dt),
               (char *)comp.data + (size_t)((r / 3) * D) * ath_dtype_size(dt), (size_t)D * ath_dtype_size(dt));
    ath_tensor w = rand_t(g, dt, -1, 1, SHAPE(T, H)), wd = up(g, &w);   /* the heads' weights (step 19) */
    ath_tensor pos = host(g, ATH_DTYPE_I32, SHAPE(T)), idx = host(g, ATH_DTYPE_I32, SHAPE(T, rs));
    ath_tensor last = host(g, ATH_DTYPE_I32, SHAPE(T));
    memcpy(pos.data, p, (size_t)T * sizeof *p);
    memset(idx.data, 0, ath_tensor_nbytes(&idx));
    ath_arena ha;
    ath_arena_init(&ha, 0);
    ATH_REQUIRE_OK(ath_index_select_ref(&q, weighted ? &w : NULL, &comp, &pos, R, GB, &ha, &idx, &last));
    ath_tensor qd = up(g, &q), cd = up(g, &comp), pd = up(g, &pos), id = up(g, &idx), ld = up(g, &last);
    ATH_EXPECT_OK(ath_index_select_gpu(&g->d, &qd, weighted ? &wd : NULL, &cd, &pd, R, GB, &g->dev, &id, &ld));
    ath_tensor gi = down(g, &id), gl = down(g, &ld);
    int same = 0, sparse = 0;
    for (int64_t t = 0; t < T; t++) {
        const int32_t n = ((int32_t *)last.data)[t] + 1;
        sparse += (p[t] + 1) / R > GB;
        same += ((int32_t *)gl.data)[t] + 1 == n &&
                memcmp((int32_t *)gi.data + t * rs, (int32_t *)idx.data + t * rs, (size_t)n * sizeof(int32_t)) == 0;
    }
    printf("    index_select %s, %lld groups, budget %lld: %d of %lld queries the reference's (%d sparse)\n",
           dt_name(dt), (long long)groups, (long long)GB, same, (long long)T, sparse);
    ATH_EXPECT(same == T);
    ath_tensor qa = rand_t(g, dt, -1, 1, SHAPE(T, nh, hd)), k = rand_t(g, dt, -1, 1, SHAPE(S, nkv, hd));
    ath_tensor v = rand_t(g, dt, -1, 1, SHAPE(S, nkv, hd)), want = host(g, dt, SHAPE(T, nh, hd));
    const float scale = 1.0f / sqrtf((float)hd);
    ATH_REQUIRE_OK(ath_attn_idx_ref(&qa, &k, &v, &idx, &last, scale, &want));
    ath_tensor qad = up(g, &qa), kd = up(g, &k), vd = up(g, &v), out = up(g, &want), split = up(g, &want);
    ATH_EXPECT_OK(ath_attn_idx_gpu(&g->d, &qad, &kd, &vd, &id, &ld, scale, NULL, &out));
    char what[96];
    snprintf(what, sizeof what, "attn_idx %lld queries, %lld keys, %s", (long long)T, (long long)rs, dt_name(dt));
    expect_close(t_, g, what, &out, &want, 1e-5, 1);
    if (T <= ATH_ATTN_SPLIT_MAX_T) {
        ATH_EXPECT_OK(ath_attn_idx_gpu(&g->d, &qad, &kd, &vd, &id, &ld, scale, &g->dev, &split));
        ATH_EXPECT(same_bits(g, &split, &out));
    }
    ath_arena_free(&ha);
}

ATH_TEST(gpu_sparse_attn)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const int32_t tiny[] = {0, 1, 4, 5, 6, 9, 30, 31, 47, 63};
    static int32_t prompt[40];
    for (int i = 0; i < 40; i++)
        prompt[i] = 2000 + 3 * i;
    static const int32_t big[] = {2050, 2051, 3000, 4095};
    for (int c = 0; c < 2; c++) {
        const ath_dtype dt = c ? ATH_DTYPE_BF16 : ATH_DTYPE_F32;
        sparse_case(t_, &g, dt, 2, 2, 32, 2, 8, 2, 1, 8, 10, tiny, c);               /* the tiny model's shapes */
        sparse_case(t_, &g, dt, 4, 16, 1024, 4, 128, 8, 2, 64, 40, prompt, false);     /* a prompt past the budget */
        sparse_case(t_, &g, dt, 4, 512, 1024, 4, 128, 16, 2, 256, 4, big, false);      /* Qwen4-35B-A3B, decode */
        sparse_case(t_, &g, dt, 1, 8, 64, 4, 128, 2, 1, 256, 10, tiny, true);     /* Mistral 5: positions, not groups */
        sparse_case(t_, &g, dt, 1, 2048, 4096, 4, 128, 16, 1, 256, 4, big, true);
    }
    gpu_close(&g);
}

/* The small ops of Mistral 5's blocks (step 19): the quantization with the
 * reference's bits, the router with its choices, the others in tolerance. */
ATH_TEST(gpu_wide_ops)
{
    gpu g;
    GPU_OR_SKIP(g);
    char what[96];
    static const int64_t dims[] = {128, 3072};
    for (int c = 0; c < 2; c++)
        for (int k = 0; k < 2; k++) {
            const ath_dtype dt = c ? ATH_DTYPE_BF16 : ATH_DTYPE_F32;
            const int64_t D = dims[k], T = 21, S = 3;
            for (int64_t block = 32; block <= 128; block *= 2) {
                ath_tensor x = rand_t(&g, dt, -1, 1, SHAPE(T, D)), want = host(&g, dt, SHAPE(T, D));
                for (int64_t i = 0; i < T * D; i++) {        /* blocks of very different sizes, one of zeros */
                    const float v = ath_load_f32(x.data, dt, i);
                    ath_store_f32(x.data, dt, i, i / block == 1 ? 0 : ldexpf(v * v * v, (int)(i / block % 23) - 12));
                }
                ath_tensor xd = up(&g, &x), out = up(&g, &want);
                ATH_REQUIRE_OK(ath_e4m3_quant_ref(&x, block, &want));
                ATH_EXPECT_OK(ath_e4m3_quant_gpu(&g.d, &xd, block, &out));
                ath_tensor wd = up(&g, &want);
                ATH_EXPECT(same_bits(&g, &out, &wd));
            }
            ath_tensor x = rand_t(&g, dt, -2, 2, SHAPE(T, S * D)), l = rand_t(&g, ATH_DTYPE_BF16, -3, 3, SHAPE(S));
            ath_tensor r = rand_t(&g, ATH_DTYPE_BF16, -3, 3, SHAPE(S)), u = rand_t(&g, dt, -1, 1, SHAPE(T, D));
            ath_tensor v = rand_t(&g, dt, -1, 1, SHAPE(T, D)), h = host(&g, dt, SHAPE(T, D));
            ath_tensor xd = up(&g, &x), l_ = up(&g, &l), rd = up(&g, &r), ud = up(&g, &u), vd = up(&g, &v);
            ath_tensor hd = up(&g, &h);
            ATH_REQUIRE_OK(ath_wide_read_ref(&x, &l, &h));
            ATH_EXPECT_OK(ath_wide_read_gpu(&g.d, &xd, &l_, &hd));
            snprintf(what, sizeof what, "wide_read %lld, %s", (long long)D, dt_name(dt));
            EXPECT_CLOSE(g, what, hd, h, 1e-6, 1);
            {   /* 2026-12-23: the read and the norm, in one kernel with bf16 rows: the bits of the two */
                ath_tensor nw = rand_t(&g, k ? ATH_DTYPE_BF16 : ATH_DTYPE_F32, 0.5f, 1.5f, SHAPE(D));
                ath_tensor rr = host(&g, dt, SHAPE(T, D)), o = host(&g, dt, SHAPE(T, D));
                ath_tensor nwd = up(&g, &nw), rrd = up(&g, &rr), od = up(&g, &o), od2 = up(&g, &o);
                ATH_REQUIRE_OK(ath_wide_read_rmsnorm_ref(&x, &l, &nw, 0.0f, 1e-5f, &rr, &o));
                ATH_EXPECT_OK(ath_wide_read_rmsnorm_gpu(&g.d, &xd, &l_, &nwd, 0.0f, 1e-5f, &rrd, &od));
                snprintf(what, sizeof what, "wide_read_rmsnorm %lld, %s, %s weights", (long long)D, dt_name(dt),
                         dt_name(nw.dtype));
                EXPECT_CLOSE(g, what, od, o, 4e-6, 1);
                ATH_EXPECT_OK(ath_wide_read_gpu(&g.d, &xd, &l_, &rrd));
                ATH_EXPECT_OK(ath_rmsnorm_gpu(&g.d, &rrd, &nwd, 0.0f, 1e-5f, &od2));
                ATH_EXPECT(same_bits(&g, &od, &od2));
            }
            for (int two = 0; two < 2; two++) {
                ATH_REQUIRE_OK(ath_wide_write_ref(&u, two ? &v : NULL, &l, &r, 0.1f, &x));
                ATH_EXPECT_OK(ath_wide_write_gpu(&g.d, &ud, two ? &vd : NULL, &l_, &rd, 0.1f, &xd));
                snprintf(what, sizeof what, "wide_write %lld, %s", (long long)D, dt_name(dt));
                EXPECT_CLOSE(g, what, xd, x, 1e-6, 2);     /* two writes: the first one's ulp is carried */
            }
            ath_tensor w = rand_t(&g, ATH_DTYPE_BF16, 0.5f, 1.5f, SHAPE(D)), b = rand_t(&g, ATH_DTYPE_BF16, -1, 1, SHAPE(D));
            ath_tensor wd = up(&g, &w), bd = up(&g, &b);
            ATH_REQUIRE_OK(ath_layernorm_ref(&u, &w, &b, 1e-6f, &h));
            ATH_EXPECT_OK(ath_layernorm_gpu(&g.d, &ud, &wd, &bd, 1e-6f, &hd));
            snprintf(what, sizeof what, "layernorm %lld, %s", (long long)D, dt_name(dt));
            EXPECT_CLOSE(g, what, hd, h, 4e-6, 1);
        }
    static const struct { int64_t T, n, k; } rt[] = {{40, 512, 10}, {5, 16, 3}, {3, 1000, 10}};
    for (size_t i = 0; i < ATH_ARRAY_LEN(rt); i++) {
        ath_tensor lg = rand_t(&g, ATH_DTYPE_BF16, -6, 1, SHAPE(rt[i].T, rt[i].n));   /* bf16: ties happen */
        ath_tensor b = rand_t(&g, ATH_DTYPE_F32, -0.05f, 0.05f, SHAPE(rt[i].n));
        for (int64_t e = 0; e < rt[i].n; e += 2)
            ((float *)b.data)[e] = 0.0f;
        ath_tensor ids = host(&g, ATH_DTYPE_I32, SHAPE(rt[i].T, rt[i].k)), w = host(&g, ATH_DTYPE_F32, SHAPE(rt[i].T, rt[i].k));
        ath_tensor ld = up(&g, &lg), bd = up(&g, &b), id = up(&g, &ids), wd = up(&g, &w);
        ATH_REQUIRE_OK(ath_moe_route_sigmoid_ref(&lg, &b, 3.16f, &ids, &w));
        ATH_EXPECT_OK(ath_moe_route_sigmoid_gpu(&g.d, &ld, &bd, 3.16f, &id, &wd));
        ath_tensor iw = up(&g, &ids);
        ATH_EXPECT(same_bits(&g, &id, &iw));
        EXPECT_CLOSE(g, "route_sigmoid weights", wd, w, 1e-6, 0);
    }
    gpu_close(&g);
}

static const ath_test_case tests[] = {
    ATH_TEST_ENTRY(gpu_wide_ops),
    ATH_TEST_ENTRY(gpu_argument_checks), ATH_TEST_ENTRY(gpu_embed),       ATH_TEST_ENTRY(gpu_matmul),      ATH_TEST_ENTRY(gpu_gemv), ATH_TEST_ENTRY(gpu_matmul_q8_0), ATH_TEST_ENTRY(gpu_matmul_q8_0_mma), ATH_TEST_ENTRY(gpu_moe), ATH_TEST_ENTRY(gpu_moe_split), ATH_TEST_ENTRY(gpu_matmul_n), ATH_TEST_ENTRY(gpu_matmul_swiglu), ATH_TEST_ENTRY(gpu_scatter_rows), ATH_TEST_ENTRY(gpu_sample), ATH_TEST_ENTRY(gpu_presence), ATH_TEST_ENTRY(gpu_kv_q8), ATH_TEST_ENTRY(gpu_attn_long),
    ATH_TEST_ENTRY(gpu_norms),           ATH_TEST_ENTRY(gpu_add_rmsnorm),           ATH_TEST_ENTRY(gpu_rope),        ATH_TEST_ENTRY(gpu_elementwise),
    ATH_TEST_ENTRY(gpu_attn),            ATH_TEST_ENTRY(gpu_attn_mma),    ATH_TEST_ENTRY(gpu_conv),        ATH_TEST_ENTRY(gpu_gdn_gates),
    ATH_TEST_ENTRY(gpu_gdn),             ATH_TEST_ENTRY(gpu_gdn_chunk),
    ATH_TEST_ENTRY(gpu_qwen4_ops),       ATH_TEST_ENTRY(gpu_sparse_attn),
};

int main(int argc, char **argv)
{
    return ath_test_main(tests, ATH_ARRAY_LEN(tests), argc, argv);
}
