/* test_ops.c: the CPU reference ops on hand-computed cases and on properties
 * that must hold exactly (streaming equals all-at-once, causality, head
 * grouping). The comparison against the reference implementation on real
 * weights is tests/test_golden.c.
 */
#include "test.h"

#include "core/arena.h"
#include "ops/ops.h"
#include "ops/simd.h"

#include <float.h>

/* ---- helpers --------------------------------------------------------------- */

static ath_arena arena;
static ath_pool  pool;     /* three threads, for the fast paths */

/* A host tensor of the given dtype and shape, filled from vals (or zeros). */
static ath_tensor mk(ath_dtype dt, int32_t ndim, const int64_t *shape, const float *vals)
{
    ath_tensor t;
    ath_status s = ath_tensor_init(&t, dt, ndim, shape, NULL, ATH_TIER_RAM);
    if (s != ATH_OK)
        abort();
    t.data = ath_arena_zalloc(&arena, ath_tensor_nbytes(&t) + 1, 64);
    if (!t.data)
        abort();
    int64_t n = ath_tensor_numel(&t);
    for (int64_t i = 0; vals && i < n; i++)
        ath_store_f32(t.data, dt, i, vals[i]);
    return t;
}

#define SHAPE(...) (const int64_t[]){__VA_ARGS__}, (int32_t)(sizeof((int64_t[]){__VA_ARGS__}) / sizeof(int64_t))
#define VALS(...) (const float[]){__VA_ARGS__}

static ath_tensor mk2(ath_dtype dt, const int64_t *shape, int32_t ndim, const float *vals)
{
    return mk(dt, ndim, shape, vals);
}

/* f32 tensor: F(SHAPE(2, 3), VALS(...)) */
#define F(shape, vals) mk2(ATH_DTYPE_F32, shape, vals)
#define B(shape, vals) mk2(ATH_DTYPE_BF16, shape, vals)
#define Z(dt, shape) mk2(dt, shape, NULL)

static ath_tensor ids_tensor(int64_t n, const int32_t *v)
{
    ath_tensor t = mk(ATH_DTYPE_I32, 1, (int64_t[]){n}, NULL);
    memcpy(t.data, v, (size_t)n * sizeof *v);
    return t;
}

static float at(const ath_tensor *t, int64_t i)
{
    return ath_load_f32(t->data, t->dtype, i);
}

/* Deterministic values in [-1, 1). */
static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static float rnd(void)
{
    rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((rng_state >> 40) & 0xffffff) / (float)(1 << 23) - 1.0f;
}

static ath_tensor random_tensor(ath_dtype dt, int32_t ndim, const int64_t *shape)
{
    ath_tensor t = mk(dt, ndim, shape, NULL);
    for (int64_t i = 0; i < ath_tensor_numel(&t); i++)
        ath_store_f32(t.data, dt, i, rnd());
    return t;
}

static bool same_bits(const ath_tensor *a, const ath_tensor *b)
{
    return ath_tensor_same_shape(a, b) && a->dtype == b->dtype &&
           memcmp(a->data, b->data, ath_tensor_nbytes(a)) == 0;
}

/* Rows [start, start + len) of a contiguous tensor, as a view. */
static ath_tensor rows(const ath_tensor *t, int64_t start, int64_t len)
{
    ath_tensor v;
    if (ath_tensor_slice(t, 0, start, len, &v) != ATH_OK)
        abort();
    return v;
}

/* ---- bf16 ------------------------------------------------------------------- */

static uint16_t bf16_of_bits(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return ath_f32_to_bf16(f);
}

ATH_TEST(bf16_rounding)
{
    ATH_EXPECT_EQ_INT(ath_f32_to_bf16(1.0f), 0x3f80);
    ATH_EXPECT(ath_bf16_to_f32(0x3f80) == 1.0f);
    ATH_EXPECT(ath_bf16_to_f32(0xc040) == -3.0f);
    /* Halfway cases round to the even mantissa. */
    ATH_EXPECT_EQ_INT(bf16_of_bits(0x3f808000u), 0x3f80);    /* 1 + 2^-8 -> 1           */
    ATH_EXPECT_EQ_INT(bf16_of_bits(0x3f818000u), 0x3f82);    /* 1 + 3 2^-8 -> 1 + 2^-6  */
    ATH_EXPECT_EQ_INT(bf16_of_bits(0x3f808001u), 0x3f81);    /* just above half: up     */
    ATH_EXPECT_EQ_INT(bf16_of_bits(0x3f807fffu), 0x3f80);    /* just below half: down   */
    ATH_EXPECT_EQ_INT(bf16_of_bits(0xbf808000u), 0xbf80);    /* sign does not matter    */
    /* Special values, as torch rounds them. */
    ATH_EXPECT_EQ_INT(ath_f32_to_bf16(NAN), 0x7fc0);
    ATH_EXPECT_EQ_INT(ath_f32_to_bf16(-NAN), 0x7fc0);
    ATH_EXPECT_EQ_INT(ath_f32_to_bf16(INFINITY), 0x7f80);
    ATH_EXPECT_EQ_INT(ath_f32_to_bf16(-INFINITY), 0xff80);
    ATH_EXPECT_EQ_INT(ath_f32_to_bf16(FLT_MAX), 0x7f80);     /* rounds up to infinity   */
    ATH_EXPECT_EQ_INT(bf16_of_bits(0x00010000u), 0x0001);    /* subnormal, exact        */
    ATH_EXPECT(ath_round_to(ATH_DTYPE_F32, 0.1f) == 0.1f);
    ATH_EXPECT(ath_round_to(ATH_DTYPE_BF16, 0.1f) == ath_bf16_to_f32(ath_f32_to_bf16(0.1f)));
    ATH_EXPECT(ath_round_to(ATH_DTYPE_BF16, 0.1f) != 0.1f);
}

/* ---- argument checks (shared by every op) ---------------------------------- */

ATH_TEST(op_argument_checks)
{
    ath_tensor x = F(SHAPE(2, 3), NULL), w = F(SHAPE(4, 3), NULL), out = F(SHAPE(2, 4), NULL);
    ATH_EXPECT_OK(ath_matmul_ref(&x, &w, &out));
    ATH_EXPECT_STATUS(ath_matmul_ref(NULL, &w, &out), ATH_ERR_INVALID_ARG);
    ath_tensor bad = F(SHAPE(4, 2), NULL);
    ATH_EXPECT_STATUS(ath_matmul_ref(&x, &bad, &out), ATH_ERR_INVALID_ARG);
    ath_tensor xi = Z(ATH_DTYPE_I32, SHAPE(2, 3));
    ATH_EXPECT_STATUS(ath_matmul_ref(&xi, &w, &out), ATH_ERR_TYPE);
    ath_tensor xv = x;
    xv.tier = ATH_TIER_VRAM;
    ATH_EXPECT_STATUS(ath_matmul_ref(&xv, &w, &out), ATH_ERR_UNSUPPORTED);
    ath_tensor col, ok = F(SHAPE(4, 2), NULL);        /* a column slice is not contiguous */
    ATH_REQUIRE_OK(ath_tensor_slice(&w, 1, 0, 2, &col));
    ATH_EXPECT_OK(ath_l2norm_ref(&ok, 0.0f, &ok));
    ATH_EXPECT_STATUS(ath_l2norm_ref(&col, 0.0f, &ok), ATH_ERR_INVALID_ARG);
}

/* ---- embed ------------------------------------------------------------------- */

ATH_TEST(embed_rows)
{
    ath_tensor table = B(SHAPE(3, 2), VALS(1, 2, 3, 4, 5, 6.5f));
    ath_tensor ids = ids_tensor(3, (int32_t[]){2, 0, 2});
    ath_tensor out = F(SHAPE(3, 2), NULL);
    ATH_REQUIRE_OK(ath_embed_ref(&table, &ids, &out));
    const float want[] = {5, 6.5f, 1, 2, 5, 6.5f};
    for (int i = 0; i < 6; i++)
        ATH_EXPECT(at(&out, i) == want[i]);

    ath_tensor bad = ids_tensor(2, (int32_t[]){1, 3});
    ath_tensor out2 = F(SHAPE(2, 2), NULL);
    ATH_EXPECT_STATUS(ath_embed_ref(&table, &bad, &out2), ATH_ERR_RANGE);
    ath_tensor neg = ids_tensor(2, (int32_t[]){-1, 0});
    ATH_EXPECT_STATUS(ath_embed_ref(&table, &neg, &out2), ATH_ERR_RANGE);
    ATH_EXPECT_STATUS(ath_embed_ref(&table, &ids, &out2), ATH_ERR_INVALID_ARG);
}

/* ---- matmul ------------------------------------------------------------------ */

ATH_TEST(matmul_small)
{
    /* x [2, 3] · wᵀ, w [2, 3]: out[r][m] = Σ_k x[r][k] w[m][k]. */
    ath_tensor x = B(SHAPE(2, 3), VALS(1, 2, 3, 4, 5, 6));
    ath_tensor w = B(SHAPE(2, 3), VALS(1, 0, -1, 2, 1, 0));
    ath_tensor out = F(SHAPE(2, 2), NULL);
    ATH_REQUIRE_OK(ath_matmul_ref(&x, &w, &out));
    const float want[] = {-2, 4, -2, 13};
    for (int i = 0; i < 4; i++)
        ATH_EXPECT(at(&out, i) == want[i]);

    /* Leading dimensions are kept; bf16 output is one rounding of the sum. */
    ath_tensor x3 = F(SHAPE(2, 1, 2), VALS(1, 1.0f / 3, 2, 0));
    ath_tensor w2 = F(SHAPE(1, 2), VALS(1, 1));
    ath_tensor o3 = B(SHAPE(2, 1, 1), NULL);
    ATH_REQUIRE_OK(ath_matmul_ref(&x3, &w2, &o3));
    ATH_EXPECT(at(&o3, 0) == ath_round_to(ATH_DTYPE_BF16, 1.0f + 1.0f / 3));
    ATH_EXPECT(at(&o3, 1) == 2.0f);
    ath_tensor o2 = B(SHAPE(2, 1), NULL);
    ATH_EXPECT_STATUS(ath_matmul_ref(&x3, &w2, &o2), ATH_ERR_INVALID_ARG);
}

/* The fast paths sum in the reference's order: the same bits for every dtype
 * combination, on one thread or several, with and without a last partial
 * block of outputs or tile of rows. Without a scratch arena the rows path
 * runs; with one, from 8 rows of x on a CPU with AVX-512, the tiles path.
 * f32 inputs would expose a fused multiply-add, whose single rounding
 * differs from the reference's two. */
ATH_TEST(matmul_fast_same_bits)
{
    static const int64_t shapes[][3] = {   /* N, M, K */
        {1, 1, 1},   {1, 7, 5},     {1, 8, 33},     {2, 9, 16},   {5, 64, 64},     {1, 1029, 512},
        {3, 300, 1000}, {8, 16, 7}, {17, 33, 100}, {40, 64, 513}, {16, 48, 1024}, {33, 1029, 64},
        {100, 300, 1000},
        /* step C4: the blocks of 6 rows × 64 outputs from 256 rows, with a
         * partial last block of rows and of panels, K odd, a tail of outputs */
        {256, 64, 32}, {263, 48, 101}, {300, 1029, 64},
        /* step C9: weights of fewer than 16 rows and tails of outputs, 16
         * rows of x per register (Qwen4's injection [4, 8192]) */
        {37, 4, 1000}, {512, 1, 64}, {16, 20, 33}, {48, 4, 8192},
    };
    static const ath_dtype dt[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    for (size_t i = 0; i < ATH_ARRAY_LEN(shapes); i++)
        for (int c = 0; c < 8; c++) {   /* dtypes of x, w and out */
            const int64_t N = shapes[i][0], M = shapes[i][1], K = shapes[i][2];
            ath_tensor x = random_tensor(dt[c & 1], 2, (const int64_t[]){N, K});
            ath_tensor w = random_tensor(dt[(c >> 1) & 1], 2, (const int64_t[]){M, K});
            ath_tensor ref = mk(dt[c >> 2], 2, (const int64_t[]){N, M}, NULL);
            ATH_EXPECT_OK(ath_matmul_ref(&x, &w, &ref));
            for (int v = 0; v < 4; v++) {   /* pool or not, scratch or not */
                ath_tensor out = mk(dt[c >> 2], 2, (const int64_t[]){N, M}, NULL);
                ATH_EXPECT_OK(ath_matmul_fast(&x, &w, &out, v & 1 ? &pool : NULL, v & 2 ? &arena : NULL));
                ATH_EXPECT(same_bits(&ref, &out));
            }
        }

    /* the arguments are checked as in the reference */
    ath_tensor x = F(SHAPE(2, 3), NULL), w = F(SHAPE(4, 3), NULL), out = F(SHAPE(2, 4), NULL);
    ATH_EXPECT_OK(ath_matmul_fast(&x, &w, &out, &pool, &arena));
    ATH_EXPECT_STATUS(ath_matmul_fast(NULL, &w, &out, &pool, &arena), ATH_ERR_INVALID_ARG);
    ath_tensor bad = F(SHAPE(4, 2), NULL);
    ATH_EXPECT_STATUS(ath_matmul_fast(&x, &bad, &out, &pool, &arena), ATH_ERR_INVALID_ARG);
    ath_tensor xi = Z(ATH_DTYPE_I32, SHAPE(2, 3));
    ATH_EXPECT_STATUS(ath_matmul_fast(&xi, &w, &out, &pool, &arena), ATH_ERR_TYPE);
    ath_tensor xv = x;
    xv.tier = ATH_TIER_VRAM;
    ATH_EXPECT_STATUS(ath_matmul_fast(&xv, &w, &out, &pool, &arena), ATH_ERR_UNSUPPORTED);
}

/* A packed weight (step C4) gives the reference's bits: bf16 x and w, rows
 * of decode and of prompts (with and without a scratch arena, a partial last
 * tile), K odd and even; weights that are not packed (f32, M not a multiple
 * of 16) report no packed size and run as before. With ATH_NO_AVX512=1
 * nothing is packed. */
ATH_TEST(matmul_packed_same_bits)
{
    static const int64_t shapes[][3] = {   /* N, M, K */
        {1, 16, 1}, {1, 48, 33}, {3, 32, 100}, {7, 64, 1024}, {8, 16, 7}, {17, 48, 513}, {40, 320, 64},
        {100, 96, 1000}, {256, 16, 9}, {301, 80, 257}, {512, 320, 128},
    };
    for (size_t i = 0; i < ATH_ARRAY_LEN(shapes); i++)
        for (int c = 0; c < 2; c++) {   /* dtype of out */
            const int64_t N = shapes[i][0], M = shapes[i][1], K = shapes[i][2];
            ath_tensor x = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){N, K});
            ath_tensor w = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){M, K});
            const ath_dtype odt = c ? ATH_DTYPE_F32 : ATH_DTYPE_BF16;
            ath_tensor ref = mk(odt, 2, (const int64_t[]){N, M}, NULL);
            ATH_EXPECT_OK(ath_matmul_ref(&x, &w, &ref));
            const size_t bytes = ath_matmul_pack_bytes(&w);
            ATH_EXPECT(bytes == 0 || bytes == (size_t)(M / 16) * (size_t)((K + 1) / 2) * 64);
            void *pairs = bytes ? ath_arena_alloc(&arena, bytes, 64) : NULL;
            if (bytes) {
                ATH_REQUIRE(pairs != NULL);
                ATH_EXPECT_OK(ath_matmul_pack(&w, pairs, i % 2 ? &pool : NULL));
            }
            const ath_mm_weight mw = {.w = &w, .pairs = pairs};
            for (int v = 0; v < 4; v++) {   /* pool or not, scratch or not */
                ath_tensor out = mk(odt, 2, (const int64_t[]){N, M}, NULL);
                ATH_EXPECT_OK(ath_matmul_fast_w(&x, &mw, &out, v & 1 ? &pool : NULL, v & 2 ? &arena : NULL));
                ATH_EXPECT(same_bits(&ref, &out));
            }
        }
    ath_tensor wf = F(SHAPE(16, 8), NULL), w15 = B(SHAPE(15, 8), NULL), w16 = B(SHAPE(16, 8), NULL);
    ATH_EXPECT(ath_matmul_pack_bytes(&wf) == 0);
    ATH_EXPECT(ath_matmul_pack_bytes(&w15) == 0);
    ATH_EXPECT_STATUS(ath_matmul_pack(&wf, NULL, NULL), ATH_ERR_INVALID_ARG);
    if (ath_matmul_pack_bytes(&w16)) {
        char *d = ath_arena_alloc(&arena, ath_matmul_pack_bytes(&w16) + 64, 64);
        ATH_REQUIRE(d != NULL);
        ATH_EXPECT_STATUS(ath_matmul_pack(&w16, d + 4, NULL), ATH_ERR_INVALID_ARG);   /* not aligned */
    }
    ath_tensor x = F(SHAPE(2, 8), NULL), out = F(SHAPE(2, 16), NULL);
    ATH_EXPECT_STATUS(ath_matmul_fast_w(&x, NULL, &out, NULL, NULL), ATH_ERR_INVALID_ARG);
}

/* ath_matmul_rows_fast (step C6.5) gives the bits of the chosen columns of
 * the matmul of one row, and of a packed prefix of the weight's rows: the
 * draft head's guess over part of the vocabulary. */
ATH_TEST(matmul_rows_same_bits)
{
    static const int64_t shapes[][2] = {{48, 33}, {320, 1024}, {64, 7}, {16, 1}};   /* M, K */
    for (size_t i = 0; i < ATH_ARRAY_LEN(shapes); i++) {
        const int64_t M = shapes[i][0], K = shapes[i][1];
        ath_tensor x = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){1, K});
        ath_tensor w = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){M, K});
        ath_tensor ref = mk(ATH_DTYPE_F32, 2, (const int64_t[]){1, M}, NULL);
        ATH_EXPECT_OK(ath_matmul_ref(&x, &w, &ref));
        const float *r = ref.data;
        int32_t rows[64];
        int32_t n = 0;
        for (int64_t m = M - 1; m >= 0 && n < 64; m -= 3)
            rows[n++] = (int32_t)m;
        for (int v = 0; v < 2; v++) {
            float out[64];
            ATH_EXPECT_OK(ath_matmul_rows_fast(&x, &w, rows, n, out, v ? &pool : NULL));
            bool same = true;
            for (int32_t k = 0; k < n; k++)
                same = same && memcmp(&out[k], &r[rows[k]], 4) == 0;
            ATH_EXPECT(same);
        }
        /* the first 16 rows of the packed copy: the prefix of the panels */
        const size_t bytes = ath_matmul_pack_bytes(&w);
        if (bytes) {
            void *pairs = ath_arena_alloc(&arena, bytes, 64);
            ATH_REQUIRE(pairs != NULL);
            ATH_EXPECT_OK(ath_matmul_pack(&w, pairs, NULL));
            ath_tensor w16, o16 = mk(ATH_DTYPE_F32, 2, (const int64_t[]){1, 16}, NULL);
            ATH_EXPECT_OK(ath_tensor_slice(&w, 0, 0, 16, &w16));
            ATH_EXPECT_OK(ath_matmul_fast_w(&x, &(ath_mm_weight){.w = &w16, .pairs = pairs}, &o16, &pool, &arena));
            ATH_EXPECT(memcmp(o16.data, r, 16 * 4) == 0);
        }
    }
    ath_tensor x = B(SHAPE(1, 8), NULL), w = B(SHAPE(16, 8), NULL), wf = F(SHAPE(16, 8), NULL);
    float out[2];
    ATH_EXPECT_STATUS(ath_matmul_rows_fast(&x, &w, (const int32_t[]){3, 16}, 2, out, NULL), ATH_ERR_RANGE);
    ATH_EXPECT_STATUS(ath_matmul_rows_fast(&x, &wf, (const int32_t[]){3}, 1, out, NULL), ATH_ERR_TYPE);
    ATH_EXPECT_OK(ath_matmul_rows_fast(&x, &w, NULL, 0, NULL, NULL));
}

/* ath_matmul_swiglu_fast (step C5) gives the bits of the two matmuls'
 * references into tensors of h's dtype, then swiglu's: in one pass (bf16,
 * at least 256 rows, packed weights or not, partial blocks, K odd) and in
 * three steps otherwise. */
ATH_TEST(matmul_swiglu_same_bits)
{
    static const int64_t shapes[][3] = {   /* N, M, K */
        {3, 48, 100}, {20, 64, 33}, {256, 64, 32}, {263, 48, 101}, {300, 320, 64},
    };
    static const ath_dtype dt[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    for (size_t i = 0; i < ATH_ARRAY_LEN(shapes); i++)
        for (int c = 0; c < 4; c++) {   /* dtype of x and w, dtype of h */
            const int64_t N = shapes[i][0], M = shapes[i][1], K = shapes[i][2];
            ath_tensor x = random_tensor(dt[c & 1], 2, (const int64_t[]){N, K});
            ath_tensor wg = random_tensor(dt[c & 1], 2, (const int64_t[]){M, K});
            ath_tensor wu = random_tensor(dt[c & 1], 2, (const int64_t[]){M, K});
            const ath_dtype hd = dt[c >> 1];
            ath_tensor g = mk(hd, 2, (const int64_t[]){N, M}, NULL), u = mk(hd, 2, (const int64_t[]){N, M}, NULL);
            ath_tensor ref = mk(hd, 2, (const int64_t[]){N, M}, NULL);
            ATH_EXPECT_OK(ath_matmul_ref(&x, &wg, &g));
            ATH_EXPECT_OK(ath_matmul_ref(&x, &wu, &u));
            ATH_EXPECT_OK(ath_swiglu_ref(&g, &u, &ref));
            for (int packed = 0; packed < 2; packed++) {
                ath_mm_weight mg = {.w = &wg}, mu = {.w = &wu};
                const size_t bytes = packed ? ath_matmul_pack_bytes(&wg) : 0;
                if (bytes) {
                    mg.pairs = ath_arena_alloc(&arena, bytes, 64);
                    mu.pairs = ath_arena_alloc(&arena, bytes, 64);
                    ATH_REQUIRE(mg.pairs && mu.pairs);
                    ATH_EXPECT_OK(ath_matmul_pack(&wg, (void *)mg.pairs, &pool));
                    ATH_EXPECT_OK(ath_matmul_pack(&wu, (void *)mu.pairs, &pool));
                }
                ath_tensor h = mk(hd, 2, (const int64_t[]){N, M}, NULL);
                ATH_EXPECT_OK(ath_matmul_swiglu_fast(&x, &mg, &mu, &h, &pool, &arena));
                ATH_EXPECT(same_bits(&ref, &h));
            }
        }
    ath_tensor x = B(SHAPE(2, 8), NULL), w = B(SHAPE(16, 8), NULL), h = B(SHAPE(2, 16), NULL);
    const ath_mm_weight mw = {.w = &w};
    ATH_EXPECT_STATUS(ath_matmul_swiglu_fast(&x, &mw, &mw, &h, &pool, NULL), ATH_ERR_INVALID_ARG);
    ath_tensor bad = B(SHAPE(2, 15), NULL);
    ATH_EXPECT_STATUS(ath_matmul_swiglu_fast(&x, &mw, &mw, &bad, &pool, &arena), ATH_ERR_INVALID_ARG);
}

/* ---- ops_expf (step C2) ---------------------------------------------------------- */

static uint32_t fbits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

static float ffrom(uint32_t u)
{
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

#ifdef OPS_HAVE_AVX512
__attribute__((target("avx512f")))
static uint32_t expf16_bits(float x, int lane)
{
    _Alignas(64) float in[16], out[16];
    for (int l = 0; l < 16; l++)
        in[l] = l == lane ? x : 0.5f;
    _mm512_store_ps(out, ops_expf16(_mm512_load_ps(in)));
    return fbits(out[lane]);
}
#endif

/* ops_expf is glibc's expf algorithm (src/ops/simd.h): known values, the
 * special cases and their boundaries, and on a CPU with AVX-512 the same
 * bits from ops_expf16 for a sample of every 65537th input of the 2^32. On
 * the development machine it was checked against libm on all of them. */
ATH_TEST(expf_same_bits)
{
    ATH_EXPECT(ops_expf(0.0f) == 1.0f);
    ATH_EXPECT(ops_expf(-0.0f) == 1.0f);
    ATH_EXPECT_EQ_INT(fbits(ops_expf(1.0f)), 0x402df854);          /* e, rounded */
    ATH_EXPECT(ops_expf(-INFINITY) == 0.0f);
    ATH_EXPECT(ops_expf(INFINITY) == INFINITY);
    ATH_EXPECT(isnan(ops_expf(NAN)));
    ATH_EXPECT(ops_expf(88.8f) == INFINITY);                       /* above log(2^128) */
    ATH_EXPECT(ops_expf(-104.0f) == 0.0f);                         /* below log(2^-150) */
    ATH_EXPECT(ops_expf(-103.5f) == 0x1p-149f);                    /* the least subnormal */
    ATH_EXPECT(ops_expf(-100.0f) > 0.0f && ops_expf(-100.0f) < 0x1p-126f);
    ATH_EXPECT(ops_expf(88.7f) > 0x1p127f && ops_expf(88.7f) < INFINITY);
#ifdef OPS_HAVE_AVX512
    if (ops_avx512()) {
        static const float edge[] = {0.0f, -0.0f, 1.0f, -1.0f, 88.0f, 88.72f, 88.8f, -88.0f, -103.0f,
                                     -103.5f, -104.0f, INFINITY, -INFINITY, NAN, 1e-30f, -1e-30f};
        for (size_t i = 0; i < ATH_ARRAY_LEN(edge); i++)
            for (int lane = 0; lane < 16; lane += 5)
                ATH_EXPECT_EQ_INT(expf16_bits(edge[i], lane), fbits(ops_expf(edge[i])));
        int64_t bad = 0;
        for (uint64_t u = 0; u < (1ull << 32); u += 65537) {
            const float x = ffrom((uint32_t)u);
            bad += expf16_bits(x, (int)(u % 16)) != fbits(ops_expf(x));
        }
        ATH_EXPECT_EQ_INT(bad, 0);
    }
#endif
}

/* ---- the row-wise fast ops (step C2) ------------------------------------------ */

/* A copy of t in new memory (for ops that update a tensor in place). */
static ath_tensor copy_of(const ath_tensor *t)
{
    ath_tensor c = mk(t->dtype, t->ndim, t->shape, NULL);
    memcpy(c.data, t->data, ath_tensor_nbytes(t));
    return c;
}

/* Every row-wise _fast op runs its reference's function over ranges of rows
 * (or channels): the same bits, on one thread or several, in bf16 and f32,
 * with sizes on both sides of the threshold below which the pool is not
 * woken, a partial rotary dimension, an add in place and a convolution that
 * continues from a state. */
ATH_TEST(rows_fast_same_bits)
{
    static const int64_t sizes[] = {3, 300};   /* rows (tokens) */
    static const ath_dtype dt[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    for (size_t si = 0; si < ATH_ARRAY_LEN(sizes); si++)
        for (int c = 0; c < 2; c++) {
            const int64_t T = sizes[si];
            const ath_dtype a = dt[c];
            ath_pool *pools[2] = {NULL, &pool};
            for (int pi = 0; pi < 2; pi++) {
                ath_pool *p = pools[pi];
                /* norms */
                ath_tensor x = random_tensor(a, 2, (const int64_t[]){T, 1024});
                ath_tensor w = random_tensor(ATH_DTYPE_BF16, 1, (const int64_t[]){1024});
                ath_tensor r = mk(a, 2, (const int64_t[]){T, 1024}, NULL), f = mk(a, 2, (const int64_t[]){T, 1024}, NULL);
                ATH_EXPECT_OK(ath_rmsnorm_ref(&x, &w, 1.0f, 1e-6f, &r));
                ATH_EXPECT_OK(ath_rmsnorm_fast(&x, &w, 1.0f, 1e-6f, &f, p));
                ATH_EXPECT(same_bits(&r, &f));
                ath_tensor x3 = random_tensor(a, 3, (const int64_t[]){T, 16, 128});
                ath_tensor r3 = mk(ATH_DTYPE_F32, 3, (const int64_t[]){T, 16, 128}, NULL);
                ath_tensor f3 = mk(ATH_DTYPE_F32, 3, (const int64_t[]){T, 16, 128}, NULL);
                ATH_EXPECT_OK(ath_l2norm_ref(&x3, 1e-6f, &r3));
                ATH_EXPECT_OK(ath_l2norm_fast(&x3, 1e-6f, &f3, p));
                ATH_EXPECT(same_bits(&r3, &f3));
                ath_tensor xg = random_tensor(a, 2, (const int64_t[]){T * 16, 128});
                ath_tensor zg = random_tensor(a, 2, (const int64_t[]){T * 16, 128});
                ath_tensor wg = random_tensor(ATH_DTYPE_BF16, 1, (const int64_t[]){128});
                ath_tensor rg = mk(a, 2, (const int64_t[]){T * 16, 128}, NULL), fg = mk(a, 2, (const int64_t[]){T * 16, 128}, NULL);
                ATH_EXPECT_OK(ath_rmsnorm_gated_ref(&xg, &zg, &wg, 1e-6f, &rg));
                ATH_EXPECT_OK(ath_rmsnorm_gated_fast(&xg, &zg, &wg, 1e-6f, &fg, p));
                ATH_EXPECT(same_bits(&rg, &fg));
                /* RoPE on a partial rotary dimension, positions after a cache */
                int32_t pos[300];
                for (int64_t t = 0; t < T; t++)
                    pos[t] = (int32_t)(1000 + t);
                ath_tensor pt = ids_tensor(T, pos);
                ath_tensor xr = random_tensor(a, 3, (const int64_t[]){T, 8, 256});
                ath_tensor rr = mk(a, 3, (const int64_t[]){T, 8, 256}, NULL), fr = mk(a, 3, (const int64_t[]){T, 8, 256}, NULL);
                ATH_EXPECT_OK(ath_rope_ref(&xr, &pt, 64, 1e7f, &rr));
                ATH_EXPECT_OK(ath_rope_fast(&xr, &pt, 64, 1e7f, &fr, p));
                ATH_EXPECT(same_bits(&rr, &fr));
                /* elementwise, the add also in place */
                ath_tensor ga = random_tensor(a, 2, (const int64_t[]){T, 3584});
                ath_tensor ub = random_tensor(a, 2, (const int64_t[]){T, 3584});
                ath_tensor re = mk(a, 2, (const int64_t[]){T, 3584}, NULL), fe = mk(a, 2, (const int64_t[]){T, 3584}, NULL);
                ATH_EXPECT_OK(ath_swiglu_ref(&ga, &ub, &re));
                ATH_EXPECT_OK(ath_swiglu_fast(&ga, &ub, &fe, p));
                ATH_EXPECT(same_bits(&re, &fe));
                ATH_EXPECT_OK(ath_sigmoid_mul_ref(&ga, &ub, &re));
                ATH_EXPECT_OK(ath_sigmoid_mul_fast(&ga, &ub, &fe, p));
                ATH_EXPECT(same_bits(&re, &fe));
                ath_tensor ra = copy_of(&ga), fa = copy_of(&ga);
                ATH_EXPECT_OK(ath_add_ref(&ra, &ub, &ra));
                ATH_EXPECT_OK(ath_add_fast(&fa, &ub, &fa, p));
                ATH_EXPECT(same_bits(&ra, &fa));
                /* convolution from a state; outputs and new state */
                ath_tensor xc = random_tensor(a, 2, (const int64_t[]){T, 6144});
                ath_tensor wc = random_tensor(ATH_DTYPE_BF16, 3, (const int64_t[]){6144, 1, 4});
                ath_tensor s0 = random_tensor(a, 2, (const int64_t[]){3, 6144});
                ath_tensor sr = copy_of(&s0), sf = copy_of(&s0);
                ath_tensor rc = mk(a, 2, (const int64_t[]){T, 6144}, NULL), fc = mk(a, 2, (const int64_t[]){T, 6144}, NULL);
                ATH_EXPECT_OK(ath_conv_ref(&xc, &wc, &sr, ATH_ACT_SILU, &rc));
                ATH_EXPECT_OK(ath_conv_fast(&xc, &wc, &sf, ATH_ACT_SILU, &fc, p));
                ATH_EXPECT(same_bits(&rc, &fc));
                ATH_EXPECT(same_bits(&sr, &sf));
            }
        }

    /* the convolution by tokens (step C4): channels past the last block of
     * 16, other tap counts, and weights too large for its stack buffer */
    static const int64_t conv_shapes[][3] = {{20, 50, 3}, {17, 16, 1}, {40, 9000, 4}, {64, 130, 6}};   /* T, C, K */
    for (size_t i = 0; i < ATH_ARRAY_LEN(conv_shapes); i++)
        for (int c = 0; c < 2; c++) {
            const int64_t T = conv_shapes[i][0], C = conv_shapes[i][1], K = conv_shapes[i][2];
            ath_tensor xc = random_tensor(dt[c], 2, (const int64_t[]){T, C});
            ath_tensor wc = random_tensor(dt[1 - c], 3, (const int64_t[]){C, 1, K});
            ath_tensor s0 = random_tensor(dt[c], 2, (const int64_t[]){K - 1, C});
            ath_tensor sr = copy_of(&s0), sf = copy_of(&s0);
            ath_tensor rc = mk(dt[c], 2, (const int64_t[]){T, C}, NULL), fc = mk(dt[c], 2, (const int64_t[]){T, C}, NULL);
            ATH_EXPECT_OK(ath_conv_ref(&xc, &wc, &sr, c ? ATH_ACT_NONE : ATH_ACT_SILU, &rc));
            ATH_EXPECT_OK(ath_conv_fast(&xc, &wc, &sf, c ? ATH_ACT_NONE : ATH_ACT_SILU, &fc, &pool));
            ATH_EXPECT(same_bits(&rc, &fc));
            ATH_EXPECT(same_bits(&sr, &sf));
        }

    /* the convolution with the L2 norms (step C5), against ath_conv_ref into
     * a tensor of rdt, then ath_l2norm_ref per head: outputs and state */
    static const int64_t cl_shapes[][3] = {{20, 2048, 128}, {300, 48, 16}, {3, 64, 32}, {40, 60, 12}, {17, 512, 128}};
    for (size_t i = 0; i < ATH_ARRAY_LEN(cl_shapes); i++)
        for (int c = 0; c < 2; c++) {
            const int64_t T = cl_shapes[i][0], C = cl_shapes[i][1], dh = cl_shapes[i][2];
            ath_tensor xc = random_tensor(dt[c], 2, (const int64_t[]){T, C});
            ath_tensor wc = random_tensor(ATH_DTYPE_BF16, 3, (const int64_t[]){C, 1, 4});
            ath_tensor s0 = random_tensor(dt[c], 2, (const int64_t[]){3, C});
            ath_tensor sr = copy_of(&s0), sf = copy_of(&s0);
            ath_tensor mid = mk(dt[c], 2, (const int64_t[]){T, C}, NULL);
            ath_tensor ref = mk(ATH_DTYPE_F32, 3, (const int64_t[]){T, C / dh, dh}, NULL);
            ath_tensor out = mk(ATH_DTYPE_F32, 2, (const int64_t[]){T, C}, NULL);
            ATH_EXPECT_OK(ath_conv_ref(&xc, &wc, &sr, ATH_ACT_SILU, &mid));
            ath_tensor mid3 = mid;
            ATH_REQUIRE_OK(ath_tensor_init(&mid3, dt[c], 3, (const int64_t[]){T, C / dh, dh}, mid.data, ATH_TIER_RAM));
            ATH_EXPECT_OK(ath_l2norm_ref(&mid3, 1e-6f, &ref));
            ATH_EXPECT_OK(ath_conv_l2norm_fast(&xc, &wc, &sf, ATH_ACT_SILU, dt[c], dh, 1e-6f, &out, &pool, &arena));
            ATH_EXPECT(memcmp(ref.data, out.data, ath_tensor_nbytes(&out)) == 0);
            ATH_EXPECT(same_bits(&sr, &sf));
        }

    /* the arguments are checked as in the references */
    ath_tensor x = F(SHAPE(2, 4), NULL), o = F(SHAPE(2, 3), NULL), w = F(SHAPE(4), NULL);
    ATH_EXPECT_STATUS(ath_rmsnorm_fast(&x, &w, 0.0f, 1e-6f, &o, &pool), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_l2norm_fast(&x, 1e-6f, &o, &pool), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_rmsnorm_gated_fast(&x, &o, &w, 1e-6f, &x, &pool), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_swiglu_fast(&x, &o, &x, &pool), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_sigmoid_mul_fast(&x, &o, &x, &pool), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_add_fast(&x, &o, &x, &pool), ATH_ERR_INVALID_ARG);
    ath_tensor x3 = F(SHAPE(2, 1, 4), NULL), pt = ids_tensor(1, (const int32_t[]){0});
    ATH_EXPECT_STATUS(ath_rope_fast(&x3, &pt, 4, 1e4f, &x3, &pool), ATH_ERR_INVALID_ARG);
    ath_tensor st0 = F(SHAPE(1, 4), NULL), wc = F(SHAPE(4, 3), NULL);   /* state must be [2, 4] */
    ATH_EXPECT_STATUS(ath_conv_fast(&x, &wc, &st0, ATH_ACT_SILU, &x, &pool), ATH_ERR_INVALID_ARG);
}

/* ath_matmul_fast_n gives each matmul's reference bits: one run of the pool
 * in decode (bf16, fewer than 8 rows, several weights of different heights,
 * one not a multiple of 16), one matmul after the other otherwise; its
 * arguments are checked. */
ATH_TEST(matmul_fast_n_same_bits)
{
    static const int64_t rows[] = {1, 3, 7, 20, 260};   /* 260: one run of blocks (step C5) */
    static const int64_t heights[] = {48, 16, 300, 33};
    static const ath_dtype dt[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    for (size_t ri = 0; ri < ATH_ARRAY_LEN(rows); ri++)
        for (int c = 0; c < 2; c++) {
            const int64_t N = rows[ri], K = 100;
            ath_tensor x = random_tensor(dt[c], 2, (const int64_t[]){N, K});
            ath_tensor w[4], r[4], o[4];
            ath_mm_weight wp[4];
            ath_tensor *op[4];
            for (int i = 0; i < 4; i++) {
                w[i] = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){heights[i], K});
                r[i] = mk(ATH_DTYPE_BF16, 2, (const int64_t[]){N, heights[i]}, NULL);
                ATH_EXPECT_OK(ath_matmul_ref(&x, &w[i], &r[i]));
                wp[i] = (ath_mm_weight){.w = &w[i]};
                op[i] = &o[i];
            }
            for (int packed = 0; packed < 2; packed++) {   /* step C4: the packed ones packed */
                for (int i = 0; i < 4; i++) {
                    o[i] = mk(ATH_DTYPE_BF16, 2, (const int64_t[]){N, heights[i]}, NULL);
                    const size_t bytes = packed ? ath_matmul_pack_bytes(&w[i]) : 0;
                    wp[i].pairs = bytes ? ath_arena_alloc(&arena, bytes, 64) : NULL;
                    if (bytes)
                        ATH_EXPECT_OK(ath_matmul_pack(&w[i], (void *)wp[i].pairs, &pool));
                }
                ATH_EXPECT_OK(ath_matmul_fast_n(&x, wp, op, 4, &pool, &arena));
                for (int i = 0; i < 4; i++)
                    ATH_EXPECT(same_bits(&r[i], &o[i]));
            }
        }
    ath_tensor x = B(SHAPE(1, 8), NULL), w = B(SHAPE(16, 8), NULL), o = B(SHAPE(1, 16), NULL), bad = B(SHAPE(1, 5), NULL);
    const ath_mm_weight wp[2] = {{.w = &w}, {.w = &w}};
    ath_tensor *op[2] = {&o, &bad};
    ATH_EXPECT_STATUS(ath_matmul_fast_n(&x, wp, op, 0, &pool, &arena), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_matmul_fast_n(&x, wp, op, 9, &pool, &arena), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_matmul_fast_n(&x, wp, op, 2, &pool, &arena), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_OK(ath_matmul_fast_n(&x, wp, op, 1, &pool, &arena));
}

/* ---- Q8_0 weights (step C11) ---------------------------------------------------- */

/* A Q8_0 tensor of w's shape in layout dt, quantized from w. */
static ath_tensor q8_of(const ath_tensor *w, ath_dtype dt)
{
    ath_tensor q = mk(dt, 2, w->shape, NULL);
    if (ath_q8_0_quantize(w, &q, &pool) != ATH_OK)
        abort();
    return q;
}

/* Value k and the scale of row m, from the layouts as core/tensor.h
 * documents them (written out here, not taken from src/ops). */
static int q8_val(const ath_tensor *q, int64_t m, int64_t k)
{
    const int64_t K = q->shape[1], nb = K / 32, b = k / 32, i = k % 32;
    const int8_t *d = q->data;
    if (q->dtype == ATH_DTYPE_Q8_0)
        return d[(m * nb + b) * 34 + 2 + i];
    return d[((m / 16) * nb + b) * 544 + 32 + 32 * (i / 2) + 2 * (m % 16) + i % 2];
}

static unsigned q8_scale_bits(const ath_tensor *q, int64_t m, int64_t b)
{
    const int64_t nb = q->shape[1] / 32;
    const uint8_t *d = q->data;
    const int64_t o = q->dtype == ATH_DTYPE_Q8_0 ? (m * nb + b) * 34 : ((m / 16) * nb + b) * 544 + 2 * (m % 16);
    return d[o] | (unsigned)d[o + 1] << 8;
}

ATH_TEST(q8_0_quantize_hand)
{
    /* row 0: (i − 16) / 4, amax 4: d = 4 / 127 → f16 0x2808; q = roundf(v · 31.75):
     * −4 → −127, 0.25 → 8 (7.9375), 2 → 64 (63.5, away from zero), 3.75 → 119;
     * row 1: zeros, d = 0 and q = 0 */
    float v[64] = {0};
    for (int i = 0; i < 32; i++)
        v[i] = (float)(i - 16) / 4.0f;
    ath_tensor w = F(SHAPE(2, 32), v), q = Z(ATH_DTYPE_Q8_0, SHAPE(2, 32));
    ATH_REQUIRE_OK(ath_q8_0_quantize(&w, &q, NULL));
    ATH_EXPECT_EQ_INT(q8_scale_bits(&q, 0, 0), 0x2808);
    ATH_EXPECT_EQ_INT(q8_val(&q, 0, 0), -127);
    ATH_EXPECT_EQ_INT(q8_val(&q, 0, 16), 0);
    ATH_EXPECT_EQ_INT(q8_val(&q, 0, 17), 8);
    ATH_EXPECT_EQ_INT(q8_val(&q, 0, 24), 64);
    ATH_EXPECT_EQ_INT(q8_val(&q, 0, 31), 119);
    ATH_EXPECT_EQ_INT(q8_scale_bits(&q, 1, 0), 0);
    for (int i = 0; i < 32; i++)
        ATH_EXPECT_EQ_INT(q8_val(&q, 1, i), 0);
    /* x = ones against d = 0.5, q = i − 16: Σ 0.5 (i − 16) = −8, exactly */
    ath_tensor q2 = Z(ATH_DTYPE_Q8_0, SHAPE(16, 32));
    for (int i = 0; i < 32; i++)
        v[i] = 0.5f * (float)(i - 16);
    v[0] = -63.5f;   /* amax 63.5: d = 0.5 exactly, q[0] = −127 */
    ath_tensor w2 = F(SHAPE(1, 32), v);
    ath_tensor q1 = Z(ATH_DTYPE_Q8_0, SHAPE(1, 32));
    ATH_REQUIRE_OK(ath_q8_0_quantize(&w2, &q1, NULL));
    ATH_EXPECT_EQ_INT(q8_scale_bits(&q1, 0, 0), 0x3800);
    ath_tensor x = B(SHAPE(1, 32), NULL), out = F(SHAPE(1, 1), NULL);
    for (int i = 0; i < 32; i++)
        ath_store_f32(x.data, ATH_DTYPE_BF16, i, 1.0f);
    ATH_REQUIRE_OK(ath_matmul_ref(&x, &q1, &out));
    ATH_EXPECT(at(&out, 0) == 0.5f * (-127.0f + (float)(496 - 512 + 16)));
    (void)q2;
    /* wrong arguments */
    ath_tensor bad = Z(ATH_DTYPE_Q8_0, SHAPE(2, 64));
    ATH_EXPECT_STATUS(ath_q8_0_quantize(&w, &bad, NULL), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_q8_0_quantize(&w, &w, NULL), ATH_ERR_INVALID_ARG);
}

/* The two layouts hold the same values; matmul on either, by every path,
 * gives the reference's bits; so do the chosen rows. */
ATH_TEST(q8_0_matmul_same_bits)
{
    static const int64_t shapes[][3] = {   /* N, M, K */
        {1, 16, 32}, {1, 48, 96}, {3, 160, 64}, {7, 32, 2048}, {8, 16, 32}, {13, 64, 96}, {20, 320, 128},
        {100, 48, 64}, {200, 32, 4096},
    };
    static const ath_dtype dt[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    for (size_t si = 0; si < ATH_ARRAY_LEN(shapes); si++) {
        const int64_t N = shapes[si][0], M = shapes[si][1], K = shapes[si][2];
        ath_tensor w = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){M, K});
        for (int64_t k = 0; k < 32; k++)   /* a block of zeros, and one of tiny values */
            ath_store_f32(w.data, ATH_DTYPE_BF16, k, 0.0f);
        for (int64_t k = 0; k < 32 && M > 1; k++)
            ath_store_f32(w.data, ATH_DTYPE_BF16, K + k, rnd() * 1e-6f);
        ath_tensor q0 = q8_of(&w, ATH_DTYPE_Q8_0), qp = q8_of(&w, ATH_DTYPE_Q8_0_P16);
        bool same = true;
        for (int64_t m = 0; m < M; m++)
            for (int64_t k = 0; k < K; k++)
                same = same && q8_val(&q0, m, k) == q8_val(&qp, m, k) &&
                       (k % 32 || q8_scale_bits(&q0, m, k / 32) == q8_scale_bits(&qp, m, k / 32));
        ATH_EXPECT(same);
        for (int c = 0; c < 4; c++) {   /* dtype of x, dtype of out */
            ath_tensor x = random_tensor(dt[c & 1], 2, (const int64_t[]){N, K});
            const ath_dtype od = dt[c >> 1];
            ath_tensor ref = mk(od, 2, (const int64_t[]){N, M}, NULL), r2 = mk(od, 2, (const int64_t[]){N, M}, NULL);
            ATH_EXPECT_OK(ath_matmul_ref(&x, &q0, &ref));
            ATH_EXPECT_OK(ath_matmul_ref(&x, &qp, &r2));
            ATH_EXPECT(same_bits(&ref, &r2));
            for (int v = 0; v < 4; v++) {   /* layout, pool */
                ath_tensor o = mk(od, 2, (const int64_t[]){N, M}, NULL);
                const ath_mm_weight mw = {.w = v & 1 ? &qp : &q0};
                ATH_EXPECT_OK(ath_matmul_fast_w(&x, &mw, &o, v & 2 ? &pool : NULL, &arena));
                ATH_EXPECT(same_bits(&ref, &o));
            }
        }
        /* the rows of a decode step's guesses (ath_matmul_rows_fast) */
        ath_tensor x1 = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){1, K});
        ath_tensor r1 = mk(ATH_DTYPE_F32, 2, (const int64_t[]){1, M}, NULL);
        ATH_EXPECT_OK(ath_matmul_ref(&x1, &qp, &r1));
        int32_t ids[8];
        int32_t n = 0;
        for (int64_t m = M - 1; m >= 0 && n < 8; m -= 5)
            ids[n++] = (int32_t)m;
        float got[8];
        ATH_EXPECT_OK(ath_matmul_rows_fast(&x1, &qp, ids, n, got, &pool));
        for (int32_t i = 0; i < n; i++)
            ATH_EXPECT(got[i] == ((const float *)r1.data)[ids[i]]);
        /* a slice of rows of the panels, as a family slices a fused weight */
        if (M >= 32) {
            ath_tensor part = rows(&qp, 16, 16), rp = mk(ATH_DTYPE_F32, 2, (const int64_t[]){1, 16}, NULL);
            const ath_mm_weight mw = {.w = &part};
            ATH_EXPECT_OK(ath_matmul_fast_w(&x1, &mw, &rp, &pool, &arena));
            ATH_EXPECT(memcmp(rp.data, (const float *)r1.data + 16, 16 * sizeof(float)) == 0);
        }
    }
}

/* Q8_0 and bf16 weights in one call (a decode step runs them in one run of
 * the pool), and SwiGLU over Q8_0 weights. */
ATH_TEST(q8_0_matmul_n_and_swiglu)
{
    static const int64_t rows_[] = {1, 3, 7, 20, 260};
    for (size_t ri = 0; ri < ATH_ARRAY_LEN(rows_); ri++) {
        const int64_t N = rows_[ri], K = 96;
        ath_tensor x = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){N, K});
        static const int64_t heights[] = {48, 16, 32, 33};
        ath_tensor w[4], r[4], o[4];
        ath_mm_weight wp[4];
        ath_tensor *op[4];
        for (int i = 0; i < 4; i++) {
            w[i] = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){heights[i], K});
            wp[i] = (ath_mm_weight){.w = &w[i]};
            if (i < 2) {   /* two Q8_0 in panels, then a packed bf16 and a bf16 of 33 rows */
                ath_tensor *q = ath_arena_alloc(&arena, sizeof *q, 8);
                *q = q8_of(&w[i], ATH_DTYPE_Q8_0_P16);
                wp[i].w = q;
            } else if (i == 2 && ath_matmul_pack_bytes(&w[i])) {
                wp[i].pairs = ath_arena_alloc(&arena, ath_matmul_pack_bytes(&w[i]), 64);
                ATH_EXPECT_OK(ath_matmul_pack(&w[i], (void *)wp[i].pairs, &pool));
            }
            r[i] = mk(ATH_DTYPE_BF16, 2, (const int64_t[]){N, heights[i]}, NULL);
            o[i] = mk(ATH_DTYPE_BF16, 2, (const int64_t[]){N, heights[i]}, NULL);
            ATH_EXPECT_OK(ath_matmul_ref(&x, wp[i].w, &r[i]));
            op[i] = &o[i];
        }
        ATH_EXPECT_OK(ath_matmul_fast_n(&x, wp, op, 4, &pool, &arena));
        for (int i = 0; i < 4; i++)
            ATH_EXPECT(same_bits(&r[i], &o[i]));
        /* SwiGLU: gate and up in Q8_0, h in bf16 */
        ath_tensor wg = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){64, K});
        ath_tensor wu = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){64, K});
        ath_tensor qg = q8_of(&wg, ATH_DTYPE_Q8_0_P16), qu = q8_of(&wu, ATH_DTYPE_Q8_0_P16);
        ath_tensor g = mk(ATH_DTYPE_BF16, 2, (const int64_t[]){N, 64}, NULL), u = mk(ATH_DTYPE_BF16, 2, (const int64_t[]){N, 64}, NULL);
        ath_tensor ref = mk(ATH_DTYPE_BF16, 2, (const int64_t[]){N, 64}, NULL), h = mk(ATH_DTYPE_BF16, 2, (const int64_t[]){N, 64}, NULL);
        ATH_EXPECT_OK(ath_matmul_ref(&x, &qg, &g));
        ATH_EXPECT_OK(ath_matmul_ref(&x, &qu, &u));
        ATH_EXPECT_OK(ath_swiglu_ref(&g, &u, &ref));
        const ath_mm_weight mg = {.w = &qg}, mu = {.w = &qu};
        ATH_EXPECT_OK(ath_matmul_swiglu_fast(&x, &mg, &mu, &h, &pool, &arena));
        ATH_EXPECT(same_bits(&ref, &h));
    }
}

/* ---- norms ------------------------------------------------------------------- */

ATH_TEST(rmsnorm_hand)
{
    /* x = (3, 4): mean(x²) = 12.5, x / sqrt(12.5) = (0.848528, 1.131371). */
    ath_tensor x = F(SHAPE(2, 2), VALS(3, 4, 0, 0));
    ath_tensor w = F(SHAPE(2), VALS(0, 1));
    ath_tensor out = F(SHAPE(2, 2), NULL);
    const double a = 3 / sqrt(12.5), b = 4 / sqrt(12.5);

    ATH_REQUIRE_OK(ath_rmsnorm_ref(&x, &w, 1.0f, 0.0f, &out));      /* zero-centered: scale 1 + w */
    ATH_EXPECT_NEAR(at(&out, 0), a, 1e-6);
    ATH_EXPECT_NEAR(at(&out, 1), 2 * b, 1e-6);
    ATH_REQUIRE_OK(ath_rmsnorm_ref(&x, &w, 0.0f, 0.0f, &out));      /* plain: scale w */
    ATH_EXPECT(at(&out, 0) == 0.0f);
    ATH_EXPECT_NEAR(at(&out, 1), b, 1e-6);
    /* A zero row stays zero thanks to eps. */
    ATH_REQUIRE_OK(ath_rmsnorm_ref(&x, &w, 1.0f, 1e-6f, &out));
    ATH_EXPECT(at(&out, 2) == 0.0f && at(&out, 3) == 0.0f);
    /* eps enters under the square root: (3, 4) with eps 12.5 gives x / 5. */
    ATH_REQUIRE_OK(ath_rmsnorm_ref(&x, &w, 1.0f, 12.5f, &out));
    ATH_EXPECT_NEAR(at(&out, 0), 0.6, 1e-6);

    ath_tensor w3 = F(SHAPE(3), NULL);
    ATH_EXPECT_STATUS(ath_rmsnorm_ref(&x, &w3, 1.0f, 0.0f, &out), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_rmsnorm_ref(&x, NULL, 1.0f, 0.0f, &out), ATH_ERR_INVALID_ARG);
}

ATH_TEST(rmsnorm_gated_hand)
{
    const double a = 3 / sqrt(12.5), b = 4 / sqrt(12.5);
    ath_tensor x = F(SHAPE(1, 2), VALS(3, 4));
    ath_tensor z = F(SHAPE(1, 2), VALS(0, 2));
    ath_tensor w = F(SHAPE(2), VALS(2, 0.5f));
    ath_tensor out = F(SHAPE(1, 2), NULL);
    ATH_REQUIRE_OK(ath_rmsnorm_gated_ref(&x, &z, &w, 0.0f, &out));
    const double silu2 = 2 / (1 + exp(-2.0));
    ATH_EXPECT(at(&out, 0) == 0.0f);                              /* silu(0) = 0 */
    ATH_EXPECT_NEAR(at(&out, 1), 0.5 * b * silu2, 1e-6);

    /* With bf16 x the normalized value is rounded to bf16 before the weight. */
    ath_tensor xb = B(SHAPE(1, 2), VALS(3, 4));
    ath_tensor z1 = F(SHAPE(1, 2), VALS(30, 30));                   /* silu(30) = 30 in fp32 */
    ath_tensor w1 = F(SHAPE(2), VALS(1, 1));
    ATH_REQUIRE_OK(ath_rmsnorm_gated_ref(&xb, &z1, &w1, 0.0f, &out));
    ATH_EXPECT(at(&out, 0) == ath_round_to(ATH_DTYPE_BF16, (float)a) * 30.0f);
    ATH_EXPECT(at(&out, 1) == ath_round_to(ATH_DTYPE_BF16, (float)b) * 30.0f);
    ATH_EXPECT(at(&out, 0) != (float)a * 30.0f);
}

ATH_TEST(l2norm_hand)
{
    ath_tensor x = F(SHAPE(2, 2), VALS(3, 4, 0, -2));
    ath_tensor out = F(SHAPE(2, 2), NULL);
    ATH_REQUIRE_OK(ath_l2norm_ref(&x, 0.0f, &out));
    ATH_EXPECT_NEAR(at(&out, 0), 0.6, 1e-7);
    ATH_EXPECT_NEAR(at(&out, 1), 0.8, 1e-7);
    ATH_EXPECT(at(&out, 2) == 0.0f);
    ATH_EXPECT_NEAR(at(&out, 3), -1.0, 1e-7);
    ATH_REQUIRE_OK(ath_l2norm_ref(&x, 75.0f, &out));               /* sqrt(25 + 75) = 10 */
    ATH_EXPECT_NEAR(at(&out, 0), 0.3, 1e-7);
}

/* ---- rope -------------------------------------------------------------------- */

ATH_TEST(rope_hand)
{
    /* Position 0 is the identity. */
    ath_tensor x = random_tensor(ATH_DTYPE_BF16, 3, (int64_t[]){2, 3, 8});
    ath_tensor zero = ids_tensor(2, (int32_t[]){0, 0});
    ath_tensor out = B(SHAPE(2, 3, 8), NULL);
    ATH_REQUIRE_OK(ath_rope_ref(&x, &zero, 4, 1e4f, &out));
    ATH_EXPECT(same_bits(&x, &out));

    /* rope_dim 4, theta 100: f_0 = 1, f_1 = 100^(-1/2) = 0.1. Dimension 0
     * pairs with 2 and 1 with 3 (rotate-half); dimensions 4, 5 pass through. */
    ath_tensor e = F(SHAPE(2, 1, 6), VALS(1, 0, 0, 0, 7, 8, 0, 1, 0, 0, 7, 8));
    ath_tensor one = ids_tensor(2, (int32_t[]){1, 1});
    ath_tensor o = F(SHAPE(2, 1, 6), NULL);
    ATH_REQUIRE_OK(ath_rope_ref(&e, &one, 4, 100.0f, &o));
    ATH_EXPECT(at(&o, 0) == cosf(1.0f) && at(&o, 2) == sinf(1.0f));
    ATH_EXPECT(at(&o, 1) == 0.0f && at(&o, 3) == 0.0f);
    ATH_EXPECT_NEAR(at(&o, 7), cos(0.1), 1e-7);
    ATH_EXPECT_NEAR(at(&o, 9), sin(0.1), 1e-7);
    ATH_EXPECT(at(&o, 4) == 7.0f && at(&o, 5) == 8.0f && at(&o, 10) == 7.0f && at(&o, 11) == 8.0f);

    /* Attention scores depend only on the distance between positions. */
    ath_tensor q = random_tensor(ATH_DTYPE_F32, 3, (int64_t[]){1, 1, 16});
    ath_tensor k = random_tensor(ATH_DTYPE_F32, 3, (int64_t[]){1, 1, 16});
    double dots[2];
    for (int shift = 0; shift < 2; shift++) {
        ath_tensor pq = ids_tensor(1, (int32_t[]){7 + 100 * shift});
        ath_tensor pk = ids_tensor(1, (int32_t[]){3 + 100 * shift});
        ath_tensor rq = F(SHAPE(1, 1, 16), NULL), rk = F(SHAPE(1, 1, 16), NULL);
        ATH_REQUIRE_OK(ath_rope_ref(&q, &pq, 16, 1e4f, &rq));
        ATH_REQUIRE_OK(ath_rope_ref(&k, &pk, 16, 1e4f, &rk));
        dots[shift] = 0;
        for (int i = 0; i < 16; i++)
            dots[shift] += (double)at(&rq, i) * at(&rk, i);
    }
    ATH_EXPECT_NEAR(dots[0], dots[1], 1e-4);

    ATH_EXPECT_STATUS(ath_rope_ref(&e, &one, 3, 100.0f, &o), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_rope_ref(&e, &one, 8, 100.0f, &o), ATH_ERR_INVALID_ARG);
}

/* ---- elementwise -------------------------------------------------------------- */

ATH_TEST(act_hand)
{
    const double s1 = 1 / (1 + exp(-1.0));                         /* sigmoid(1) */
    ath_tensor g = F(SHAPE(3), VALS(0, 1, -1)), u = F(SHAPE(3), VALS(5, 2, 2));
    ath_tensor out = F(SHAPE(3), NULL);
    ATH_REQUIRE_OK(ath_swiglu_ref(&g, &u, &out));
    ATH_EXPECT(at(&out, 0) == 0.0f);
    ATH_EXPECT_NEAR(at(&out, 1), 2 * s1, 1e-7);
    ATH_EXPECT_NEAR(at(&out, 2), -2 * (1 - s1), 1e-7);

    ath_tensor x = F(SHAPE(3), VALS(2, 2, 3)), gate = F(SHAPE(3), VALS(0, 100, 1));
    ATH_REQUIRE_OK(ath_sigmoid_mul_ref(&x, &gate, &out));
    ATH_EXPECT(at(&out, 0) == 1.0f && at(&out, 1) == 2.0f);
    ATH_EXPECT_NEAR(at(&out, 2), 3 * s1, 1e-6);

    /* bf16 add is one rounding of the fp32 sum; out may alias an input. */
    ath_tensor a = B(SHAPE(2), VALS(1, 256)), b = B(SHAPE(2), VALS(0.00390625f, 1.5f));
    ATH_REQUIRE_OK(ath_add_ref(&a, &b, &a));
    ATH_EXPECT(at(&a, 0) == 1.0f);                                  /* 1 + 2^-8 ties to 1 */
    ATH_EXPECT(at(&a, 1) == 258.0f);                                /* 257.5 rounds to 258 */
    ath_tensor c = F(SHAPE(3), NULL);
    ATH_EXPECT_STATUS(ath_add_ref(&a, &b, &c), ATH_ERR_INVALID_ARG);
}

/* ---- attention ------------------------------------------------------------------ */

ATH_TEST(attn_hand)
{
    /* q = 0: every visible key scores the same, so each query averages the
     * values it can see: the causal prefix means 1, 1.5, 3. */
    ath_tensor q = F(SHAPE(3, 1, 2), NULL);
    ath_tensor k = random_tensor(ATH_DTYPE_F32, 3, (int64_t[]){3, 1, 2});
    ath_tensor v = F(SHAPE(3, 1, 1), VALS(1, 2, 6));
    ath_tensor out = F(SHAPE(3, 1, 1), NULL);
    ATH_REQUIRE_OK(ath_attn_ref(&q, &k, &v, 1.0f, &out));
    ATH_EXPECT_NEAR(at(&out, 0), 1.0, 1e-6);
    ATH_EXPECT_NEAR(at(&out, 1), 1.5, 1e-6);
    ATH_EXPECT_NEAR(at(&out, 2), 3.0, 1e-6);

    /* Grouped heads: query heads 0, 1 read KV head 0, heads 2, 3 read KV head 1. */
    ath_tensor q4 = random_tensor(ATH_DTYPE_F32, 3, (int64_t[]){1, 4, 2});
    ath_tensor k2 = random_tensor(ATH_DTYPE_F32, 3, (int64_t[]){1, 2, 2});
    ath_tensor v2 = F(SHAPE(1, 2, 1), VALS(10, 20));
    ath_tensor o4 = F(SHAPE(1, 4, 1), NULL);
    ATH_REQUIRE_OK(ath_attn_ref(&q4, &k2, &v2, 1.0f, &o4));
    ATH_EXPECT(at(&o4, 0) == 10.0f && at(&o4, 1) == 10.0f && at(&o4, 2) == 20.0f && at(&o4, 3) == 20.0f);

    /* A large score selects its value. */
    ath_tensor qs = F(SHAPE(1, 1, 2), VALS(1, 0));
    ath_tensor ks = F(SHAPE(2, 1, 2), VALS(0, 1, 50, 0));
    ath_tensor vs = F(SHAPE(2, 1, 2), VALS(1, 2, 3, 4));
    ath_tensor os = F(SHAPE(1, 1, 2), NULL);
    ATH_REQUIRE_OK(ath_attn_ref(&qs, &ks, &vs, 1.0f, &os));
    ATH_EXPECT_NEAR(at(&os, 0), 3.0, 1e-6);
    ATH_EXPECT_NEAR(at(&os, 1), 4.0, 1e-6);

    ath_tensor q3 = F(SHAPE(1, 3, 2), NULL), o3 = F(SHAPE(1, 3, 1), NULL);
    ATH_EXPECT_STATUS(ath_attn_ref(&q3, &k2, &v2, 1.0f, &o3), ATH_ERR_INVALID_ARG);   /* 3 % 2 */
    ath_tensor qlong = F(SHAPE(2, 4, 2), NULL), olong = F(SHAPE(2, 4, 1), NULL);
    ATH_EXPECT_STATUS(ath_attn_ref(&qlong, &k2, &v2, 1.0f, &olong), ATH_ERR_INVALID_ARG);  /* S < T */
}

ATH_TEST(attn_decode_matches_prefill)
{
    /* The last query of a prefill and the same query alone against the same
     * keys (decode with a KV cache) do the same arithmetic. */
    const int64_t S = 6, nh = 4, nkv = 2, d = 8;
    ath_tensor q = random_tensor(ATH_DTYPE_BF16, 3, (int64_t[]){S, nh, d});
    ath_tensor k = random_tensor(ATH_DTYPE_BF16, 3, (int64_t[]){S, nkv, d});
    ath_tensor v = random_tensor(ATH_DTYPE_BF16, 3, (int64_t[]){S, nkv, d});
    ath_tensor full = B(SHAPE(S, nh, d), NULL), one = B(SHAPE(1, nh, d), NULL);
    ATH_REQUIRE_OK(ath_attn_ref(&q, &k, &v, 0.35f, &full));
    ath_tensor qlast = rows(&q, S - 1, 1);
    ATH_REQUIRE_OK(ath_attn_ref(&qlast, &k, &v, 0.35f, &one));
    ath_tensor flast = rows(&full, S - 1, 1);
    ATH_EXPECT(same_bits(&flast, &one));
    /* And a query never sees later keys: changing the last key leaves the
     * first S - 1 outputs unchanged. */
    ath_tensor full2 = B(SHAPE(S, nh, d), NULL);
    ath_store_f32(k.data, k.dtype, (S - 1) * nkv * d, 9.0f);
    ATH_REQUIRE_OK(ath_attn_ref(&q, &k, &v, 0.35f, &full2));
    ath_tensor a = rows(&full, 0, S - 1), b = rows(&full2, 0, S - 1);
    ATH_EXPECT(same_bits(&a, &b));
}

/* ---- conv -------------------------------------------------------------------------- */

ATH_TEST(conv_hand)
{
    /* K = 4. The last tap multiplies the current input, the first the input
     * three steps back. */
    ath_tensor x = F(SHAPE(5, 1), VALS(1, 2, 3, 4, 5));
    ath_tensor ident = F(SHAPE(1, 4), VALS(0, 0, 0, 1)), delay = F(SHAPE(1, 1, 4), VALS(1, 0, 0, 0));
    ath_tensor state = F(SHAPE(3, 1), NULL), out = F(SHAPE(5, 1), NULL);
    ATH_REQUIRE_OK(ath_conv_ref(&x, &ident, &state, ATH_ACT_NONE, &out));
    for (int t = 0; t < 5; t++)
        ATH_EXPECT(at(&out, t) == at(&x, t));
    ATH_EXPECT(at(&state, 0) == 3.0f && at(&state, 1) == 4.0f && at(&state, 2) == 5.0f);

    memset(state.data, 0, ath_tensor_nbytes(&state));
    ATH_REQUIRE_OK(ath_conv_ref(&x, &delay, &state, ATH_ACT_NONE, &out));
    const float want[] = {0, 0, 0, 1, 2};
    for (int t = 0; t < 5; t++)
        ATH_EXPECT(at(&out, t) == want[t]);

    memset(state.data, 0, ath_tensor_nbytes(&state));
    ATH_REQUIRE_OK(ath_conv_ref(&x, &ident, &state, ATH_ACT_SILU, &out));
    ATH_EXPECT_NEAR(at(&out, 0), 1 / (1 + exp(-1.0)), 1e-7);

    ath_tensor bad_state = F(SHAPE(4, 1), NULL);
    ATH_EXPECT_STATUS(ath_conv_ref(&x, &ident, &bad_state, ATH_ACT_NONE, &out), ATH_ERR_INVALID_ARG);
    ath_tensor bad_w = F(SHAPE(2, 4), NULL);
    ATH_EXPECT_STATUS(ath_conv_ref(&x, &bad_w, &state, ATH_ACT_NONE, &out), ATH_ERR_INVALID_ARG);
}

ATH_TEST(conv_streaming)
{
    /* A sequence fed in pieces of 2, 1 and 3 tokens gives the outputs and the
     * final state of the whole sequence at once, bit for bit. */
    const int64_t T = 6, C = 3, K = 4;
    ath_tensor x = random_tensor(ATH_DTYPE_BF16, 2, (int64_t[]){T, C});
    ath_tensor w = random_tensor(ATH_DTYPE_BF16, 2, (int64_t[]){C, K});
    ath_tensor s_all = B(SHAPE(K - 1, C), NULL), s_step = B(SHAPE(K - 1, C), NULL);
    ath_tensor o_all = B(SHAPE(T, C), NULL), o_step = B(SHAPE(T, C), NULL);
    ATH_REQUIRE_OK(ath_conv_ref(&x, &w, &s_all, ATH_ACT_SILU, &o_all));
    const int64_t piece[] = {2, 1, 3};
    for (int64_t i = 0, t = 0; i < 3; t += piece[i++]) {
        ath_tensor xi = rows(&x, t, piece[i]), oi = rows(&o_step, t, piece[i]);
        ATH_REQUIRE_OK(ath_conv_ref(&xi, &w, &s_step, ATH_ACT_SILU, &oi));
    }
    ATH_EXPECT(same_bits(&o_all, &o_step));
    ATH_EXPECT(same_bits(&s_all, &s_step));
}

/* ---- Gated DeltaNet ------------------------------------------------------------------ */

/* The fast paths compute every (query, head) pair with the reference's
 * arithmetic: the same bits for every dtype, on one thread or several, for
 * a prompt, a prompt after a cache, a single query, and grouped heads.
 * Without a scratch arena every pair runs through the reference's function;
 * with one, on a CPU with AVX-512 and d and dv multiples of 16, the tiles
 * path from 16 queries (partial blocks and key tiles, several chunks of
 * keys, the model's head sizes) and the keys path below 16 (decode, a
 * partial tile of keys, the first token). The larger shapes pass the threshold below which the
 * pool is not woken. */
ATH_TEST(attn_fast_same_bits)
{
    static const int64_t shapes[][6] = {   /* T, S, nh, nkv, d, dv */
        {1, 1, 1, 1, 4, 4},      {1, 9, 4, 2, 8, 8},        {5, 5, 4, 1, 8, 6},
        {37, 50, 8, 2, 16, 16},  {70, 70, 8, 2, 64, 64},    {16, 400, 4, 4, 32, 24},
        {33, 300, 8, 2, 256, 256}, {20, 20, 4, 2, 32, 128}, {17, 17, 2, 1, 512, 48},
        {40, 1000, 2, 1, 64, 32}, {1, 300, 8, 2, 256, 256}, {3, 50, 4, 2, 32, 128},
        {1, 17, 2, 1, 16, 16}, {7, 1000, 4, 1, 64, 32}, {1, 1, 8, 2, 256, 256},
        /* step C4, the pairs order: d odd in a prompt; an odd number of keys in decode */
        {20, 33, 4, 2, 15, 32}, {1, 33, 4, 2, 64, 32}, {3, 301, 8, 2, 256, 256},
    };
    static const ath_dtype dt[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    for (size_t i = 0; i < ATH_ARRAY_LEN(shapes); i++)
        for (int c = 0; c < 4; c++) {   /* dtypes of q, k, v and of out */
            const int64_t T = shapes[i][0], S = shapes[i][1], nh = shapes[i][2], nkv = shapes[i][3];
            const int64_t d = shapes[i][4], dv = shapes[i][5];
            ath_tensor q = random_tensor(dt[c & 1], 3, (const int64_t[]){T, nh, d});
            ath_tensor k = random_tensor(dt[c & 1], 3, (const int64_t[]){S, nkv, d});
            ath_tensor v = random_tensor(dt[c & 1], 3, (const int64_t[]){S, nkv, dv});
            ath_tensor ref = mk(dt[c >> 1], 3, (const int64_t[]){T, nh, dv}, NULL);
            ATH_EXPECT_OK(ath_attn_ref(&q, &k, &v, 0.3f, &ref));
            for (int w = 0; w < 4; w++) {   /* pool or not, scratch or not */
                ath_tensor out = mk(dt[c >> 1], 3, (const int64_t[]){T, nh, dv}, NULL);
                ATH_EXPECT_OK(ath_attn_fast(&q, &k, &v, 0.3f, &out, w & 1 ? &pool : NULL, w & 2 ? &arena : NULL));
                ATH_EXPECT(same_bits(&ref, &out));
            }
        }

    /* the arguments are checked as in the reference */
    ath_tensor q = F(SHAPE(2, 2, 4), NULL), k = F(SHAPE(3, 1, 4), NULL), out = F(SHAPE(2, 2, 4), NULL);
    ATH_EXPECT_OK(ath_attn_fast(&q, &k, &k, 1.0f, &out, &pool, &arena));
    ATH_EXPECT_STATUS(ath_attn_fast(NULL, &k, &k, 1.0f, &out, &pool, &arena), ATH_ERR_INVALID_ARG);
    ath_tensor late = F(SHAPE(1, 1, 4), NULL);   /* fewer keys than queries */
    ATH_EXPECT_STATUS(ath_attn_fast(&q, &late, &late, 1.0f, &out, &pool, &arena), ATH_ERR_INVALID_ARG);
}

ATH_TEST(gdn_gates_hand)
{
    ath_tensor a = F(SHAPE(2, 2), VALS(0, 30, 0, -30)), b = F(SHAPE(2, 2), VALS(0, 2, -2, 0));
    ath_tensor a_log = F(SHAPE(2), VALS(0, logf(2.0f))), dt = F(SHAPE(2), VALS(0, 0));
    ath_tensor g = F(SHAPE(2, 2), NULL), beta = F(SHAPE(2, 2), NULL);
    ATH_REQUIRE_OK(ath_gdn_gates_ref(&a, &b, &a_log, &dt, &g, &beta));
    ATH_EXPECT_NEAR(at(&g, 0), -log(2.0), 1e-7);                      /* −1 · softplus(0)      */
    ATH_EXPECT_NEAR(at(&g, 1), -60.0, 1e-5);                          /* above the threshold   */
    ATH_EXPECT_NEAR(at(&g, 3), -2 * log1p(exp(-30.0)), 1e-18);        /* tiny, not zero        */
    ATH_EXPECT(at(&g, 3) < 0.0f);
    ATH_EXPECT(at(&beta, 0) == 0.5f);
    ATH_EXPECT_NEAR(at(&beta, 1), 1 / (1 + exp(-2.0)), 1e-7);
    ATH_EXPECT_NEAR(at(&beta, 2), 1 / (1 + exp(2.0)), 1e-7);

    /* the fast version (step C5): the same bits on a pool, from 1 to 600 tokens */
    for (int64_t T = 1; T <= 600; T *= 5) {
        ath_tensor ra = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){T, 16});
        ath_tensor rb = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){T, 16});
        ath_tensor rl = random_tensor(ATH_DTYPE_F32, 1, (const int64_t[]){16});
        ath_tensor rd = random_tensor(ATH_DTYPE_BF16, 1, (const int64_t[]){16});
        ath_tensor g1 = F(SHAPE(T, 16), NULL), g2 = F(SHAPE(T, 16), NULL);
        ath_tensor b1 = B(SHAPE(T, 16), NULL), b2 = B(SHAPE(T, 16), NULL);
        ATH_EXPECT_OK(ath_gdn_gates_ref(&ra, &rb, &rl, &rd, &g1, &b1));
        ATH_EXPECT_OK(ath_gdn_gates_fast(&ra, &rb, &rl, &rd, &g2, &b2, &pool));
        ATH_EXPECT(same_bits(&g1, &g2) && same_bits(&b1, &b2));
    }
    ATH_EXPECT_STATUS(ath_gdn_gates_fast(&a, &b, &a_log, &dt, &g, &a_log, &pool), ATH_ERR_INVALID_ARG);
}

ATH_TEST(gdn_hand)
{
    /* One head, dk = dv = 2. From the zero state with beta 1 and no decay,
     * one step writes S = k vᵀ and reads out = v (k · q). */
    ath_tensor q = F(SHAPE(1, 1, 2), VALS(0.6f, 0.8f)), k = F(SHAPE(1, 1, 2), VALS(1, 0));
    ath_tensor v = F(SHAPE(1, 1, 2), VALS(3, 5));
    ath_tensor g = F(SHAPE(1, 1), VALS(0)), one = F(SHAPE(1, 1), VALS(1));
    ath_tensor S = F(SHAPE(1, 2, 2), NULL), out = F(SHAPE(1, 1, 2), NULL);
    ATH_REQUIRE_OK(ath_gdn_ref(&q, &k, &v, &g, &one, 1.0f, &S, &out));
    ATH_EXPECT_NEAR(at(&out, 0), 1.8, 1e-6);
    ATH_EXPECT_NEAR(at(&out, 1), 3.0, 1e-6);
    ATH_EXPECT(at(&S, 0) == 3.0f && at(&S, 1) == 5.0f && at(&S, 2) == 0.0f && at(&S, 3) == 0.0f);

    /* The delta rule replaces what the key stored: a second write along the
     * same key leaves S = k v2ᵀ; the query scale multiplies the read. */
    ath_tensor v2 = F(SHAPE(1, 1, 2), VALS(-1, 2));
    ATH_REQUIRE_OK(ath_gdn_ref(&q, &k, &v2, &g, &one, 0.5f, &S, &out));
    ATH_EXPECT(at(&S, 0) == -1.0f && at(&S, 1) == 2.0f);
    ATH_EXPECT_NEAR(at(&out, 0), -0.3, 1e-6);
    ATH_EXPECT_NEAR(at(&out, 1), 0.6, 1e-6);

    /* beta 0 writes nothing; g = log(1/2) halves the state. */
    ath_tensor half = F(SHAPE(1, 1), VALS(logf(0.5f))), zero = F(SHAPE(1, 1), VALS(0));
    ATH_REQUIRE_OK(ath_gdn_ref(&q, &k, &v, &half, &zero, 1.0f, &S, &out));
    ATH_EXPECT_NEAR(at(&S, 0), -0.5, 1e-7);
    ATH_EXPECT_NEAR(at(&S, 1), 1.0, 1e-7);

    ath_tensor Sb = B(SHAPE(1, 2, 2), NULL);
    ATH_EXPECT_STATUS(ath_gdn_ref(&q, &k, &v, &g, &one, 1.0f, &Sb, &out), ATH_ERR_TYPE);
}

ATH_TEST(gdn_heads_and_streaming)
{
    /* nk = 2 query/key heads serve nv = 4 value heads: value heads 0, 1 use
     * q/k head 0 and value heads 2, 3 use head 1. Check it against runs with
     * the q/k heads repeated explicitly, and check that token-by-token equals
     * all at once, bit for bit. */
    const int64_t T = 5, nk = 2, nv = 4, dk = 4, dv = 3;
    ath_tensor q = random_tensor(ATH_DTYPE_F32, 3, (int64_t[]){T, nk, dk});
    ath_tensor k = random_tensor(ATH_DTYPE_F32, 3, (int64_t[]){T, nk, dk});
    ath_tensor v = random_tensor(ATH_DTYPE_BF16, 3, (int64_t[]){T, nv, dv});
    ath_tensor g = random_tensor(ATH_DTYPE_F32, 2, (int64_t[]){T, nv});
    ath_tensor beta = random_tensor(ATH_DTYPE_BF16, 2, (int64_t[]){T, nv});
    for (int64_t i = 0; i < T * nv; i++) {               /* g <= 0, beta in (0, 1) */
        ath_store_f32(g.data, g.dtype, i, -fabsf(at(&g, i)));
        ath_store_f32(beta.data, beta.dtype, i, 0.5f + 0.5f * at(&beta, i));
    }
    ath_tensor S = F(SHAPE(nv, dk, dv), NULL), out = B(SHAPE(T, nv, dv), NULL);
    ATH_REQUIRE_OK(ath_gdn_ref(&q, &k, &v, &g, &beta, 0.5f, &S, &out));

    ath_tensor qr = F(SHAPE(T, nv, dk), NULL), kr = F(SHAPE(T, nv, dk), NULL);
    for (int64_t t = 0; t < T; t++)
        for (int64_t h = 0; h < nv; h++)
            for (int64_t i = 0; i < dk; i++) {
                ath_store_f32(qr.data, qr.dtype, (t * nv + h) * dk + i, at(&q, (t * nk + h / 2) * dk + i));
                ath_store_f32(kr.data, kr.dtype, (t * nv + h) * dk + i, at(&k, (t * nk + h / 2) * dk + i));
            }
    ath_tensor S2 = F(SHAPE(nv, dk, dv), NULL), out2 = B(SHAPE(T, nv, dv), NULL);
    ATH_REQUIRE_OK(ath_gdn_ref(&qr, &kr, &v, &g, &beta, 0.5f, &S2, &out2));
    ATH_EXPECT(same_bits(&out, &out2));
    ATH_EXPECT(same_bits(&S, &S2));

    ath_tensor S3 = F(SHAPE(nv, dk, dv), NULL), out3 = B(SHAPE(T, nv, dv), NULL);
    for (int64_t t = 0; t < T; t++) {
        ath_tensor qt = rows(&q, t, 1), kt = rows(&k, t, 1), vt = rows(&v, t, 1);
        ath_tensor gt = rows(&g, t, 1), bt = rows(&beta, t, 1), ot = rows(&out3, t, 1);
        ATH_REQUIRE_OK(ath_gdn_ref(&qt, &kt, &vt, &gt, &bt, 0.5f, &S3, &ot));
    }
    ATH_EXPECT(same_bits(&out, &out3));
    ATH_EXPECT(same_bits(&S, &S3));
}

/* The fast path runs each value head with the reference's function: the
 * same outputs and the same final state, bit for bit, on one thread or
 * several, from a state that is not zero, with grouped heads. */
ATH_TEST(gdn_fast_same_bits)
{
    static const int64_t shapes[][5] = {   /* T, nk, nv, dk, dv */
        {1, 1, 1, 4, 3}, {5, 2, 4, 4, 3}, {20, 4, 8, 32, 32}, {3, 2, 6, 64, 64}, {1, 16, 16, 128, 128},
        {40, 2, 4, 128, 48},
        /* C4.3: dk not a multiple of 16, in place and on a private copy; 4
         * blocks per task on a copy; dk too large for a copy */
        {7, 2, 4, 20, 64}, {9, 2, 4, 20, 64}, {12, 2, 4, 128, 128}, {10, 1, 2, 160, 64},
    };
    static const ath_dtype dt[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    for (size_t i = 0; i < ATH_ARRAY_LEN(shapes); i++)
        for (int c = 0; c < 2; c++) {   /* dtype of v and out */
            const int64_t T = shapes[i][0], nk = shapes[i][1], nv = shapes[i][2], dk = shapes[i][3];
            const int64_t dv = shapes[i][4];
            ath_tensor q = random_tensor(dt[1 - c], 3, (const int64_t[]){T, nk, dk});   /* both dtypes of q, k */
            ath_tensor k = random_tensor(dt[1 - c], 3, (const int64_t[]){T, nk, dk});
            ath_tensor v = random_tensor(dt[c], 3, (const int64_t[]){T, nv, dv});
            ath_tensor g = random_tensor(ATH_DTYPE_F32, 2, (const int64_t[]){T, nv});
            ath_tensor beta = random_tensor(dt[c], 2, (const int64_t[]){T, nv});
            for (int64_t e = 0; e < T * nv; e++) {               /* g <= 0, beta in (0, 1) */
                ath_store_f32(g.data, g.dtype, e, -fabsf(at(&g, e)));
                ath_store_f32(beta.data, beta.dtype, e, 0.5f + 0.5f * at(&beta, e));
            }
            ath_tensor s_ref = random_tensor(ATH_DTYPE_F32, 3, (const int64_t[]){nv, dk, dv});
            ath_tensor s_one = F(SHAPE(nv, dk, dv), NULL), s_many = F(SHAPE(nv, dk, dv), NULL);
            memcpy(s_one.data, s_ref.data, ath_tensor_nbytes(&s_ref));
            memcpy(s_many.data, s_ref.data, ath_tensor_nbytes(&s_ref));
            ath_tensor ref = mk(dt[c], 3, (const int64_t[]){T, nv, dv}, NULL);
            ath_tensor one = mk(dt[c], 3, (const int64_t[]){T, nv, dv}, NULL);
            ath_tensor many = mk(dt[c], 3, (const int64_t[]){T, nv, dv}, NULL);
            ATH_EXPECT_OK(ath_gdn_ref(&q, &k, &v, &g, &beta, 0.25f, &s_ref, &ref));
            ATH_EXPECT_OK(ath_gdn_fast(&q, &k, &v, &g, &beta, 0.25f, &s_one, &one, NULL));
            ATH_EXPECT_OK(ath_gdn_fast(&q, &k, &v, &g, &beta, 0.25f, &s_many, &many, &pool));
            ATH_EXPECT(same_bits(&ref, &one) && same_bits(&s_ref, &s_one));
            ATH_EXPECT(same_bits(&ref, &many) && same_bits(&s_ref, &s_many));
        }

    /* the arguments are checked as in the reference */
    ath_tensor q = F(SHAPE(1, 1, 2), NULL), v = F(SHAPE(1, 2, 2), NULL), g = F(SHAPE(1, 2), NULL);
    ath_tensor st = F(SHAPE(2, 2, 2), NULL), out = F(SHAPE(1, 2, 2), NULL);
    ATH_EXPECT_OK(ath_gdn_fast(&q, &q, &v, &g, &g, 1.0f, &st, &out, &pool));
    ath_tensor bad = F(SHAPE(3, 2, 2), NULL);   /* one state per value head */
    ATH_EXPECT_STATUS(ath_gdn_fast(&q, &q, &v, &g, &g, 1.0f, &bad, &out, &pool), ATH_ERR_INVALID_ARG);
    ath_tensor sb = B(SHAPE(2, 2, 2), NULL);    /* the state is f32 */
    ATH_EXPECT_STATUS(ath_gdn_fast(&q, &q, &v, &g, &g, 1.0f, &sb, &out, &pool), ATH_ERR_TYPE);
}

/* ath_gdn_steps_fast (step C7): the state after each token but the last,
 * each with the bits of a pass of the tokens up to it, from the same
 * state; the output and the final state as ath_gdn_fast's. Short passes in
 * place, a pass of 9 on a private copy, one block, and dk not a multiple
 * of 16. */
ATH_TEST(gdn_steps_same_bits)
{
    static const int64_t shapes[][5] = {{2, 2, 4, 32, 32}, {4, 2, 4, 128, 64}, {3, 1, 2, 20, 16}, {9, 2, 4, 64, 128}};
    for (size_t i = 0; i < ATH_ARRAY_LEN(shapes); i++) {
        const int64_t T = shapes[i][0], nk = shapes[i][1], nv = shapes[i][2], dk = shapes[i][3], dv = shapes[i][4];
        ath_tensor q = random_tensor(ATH_DTYPE_F32, 3, (const int64_t[]){T, nk, dk});
        ath_tensor k = random_tensor(ATH_DTYPE_F32, 3, (const int64_t[]){T, nk, dk});
        ath_tensor v = random_tensor(ATH_DTYPE_BF16, 3, (const int64_t[]){T, nv, dv});
        ath_tensor g = random_tensor(ATH_DTYPE_F32, 2, (const int64_t[]){T, nv});
        ath_tensor beta = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){T, nv});
        for (int64_t e = 0; e < T * nv; e++) {
            ath_store_f32(g.data, g.dtype, e, -fabsf(at(&g, e)));
            ath_store_f32(beta.data, beta.dtype, e, 0.5f + 0.5f * at(&beta, e));
        }
        ath_tensor s0 = random_tensor(ATH_DTYPE_F32, 3, (const int64_t[]){nv, dk, dv});
        for (int p = 0; p < 2; p++) {   /* pool or not */
            ath_tensor s = F(SHAPE(nv, dk, dv), NULL), s_plain = F(SHAPE(nv, dk, dv), NULL);
            memcpy(s.data, s0.data, ath_tensor_nbytes(&s0));
            memcpy(s_plain.data, s0.data, ath_tensor_nbytes(&s0));
            ath_tensor out = mk(ATH_DTYPE_BF16, 3, (const int64_t[]){T, nv, dv}, NULL);
            ath_tensor out_plain = mk(ATH_DTYPE_BF16, 3, (const int64_t[]){T, nv, dv}, NULL);
            ath_tensor steps = mk(ATH_DTYPE_F32, 4, (const int64_t[]){T - 1, nv, dk, dv}, NULL);
            ATH_EXPECT_OK(ath_gdn_steps_fast(&q, &k, &v, &g, &beta, 0.25f, &s, &out, &steps, p ? &pool : NULL));
            ATH_EXPECT_OK(ath_gdn_fast(&q, &k, &v, &g, &beta, 0.25f, &s_plain, &out_plain, p ? &pool : NULL));
            ATH_EXPECT(same_bits(&out, &out_plain) && same_bits(&s, &s_plain));
            for (int64_t t = 0; t + 1 < T; t++) {   /* tokens 0 .. t alone */
                ath_tensor qt, kt, vt, gt, bt, ot = mk(ATH_DTYPE_BF16, 3, (const int64_t[]){t + 1, nv, dv}, NULL);
                ATH_REQUIRE_OK(ath_tensor_slice(&q, 0, 0, t + 1, &qt));
                ATH_REQUIRE_OK(ath_tensor_slice(&k, 0, 0, t + 1, &kt));
                ATH_REQUIRE_OK(ath_tensor_slice(&v, 0, 0, t + 1, &vt));
                ATH_REQUIRE_OK(ath_tensor_slice(&g, 0, 0, t + 1, &gt));
                ATH_REQUIRE_OK(ath_tensor_slice(&beta, 0, 0, t + 1, &bt));
                ath_tensor st = F(SHAPE(nv, dk, dv), NULL), want;
                memcpy(st.data, s0.data, ath_tensor_nbytes(&s0));
                ATH_EXPECT_OK(ath_gdn_ref(&qt, &kt, &vt, &gt, &bt, 0.25f, &st, &ot));
                ATH_REQUIRE_OK(ath_tensor_slice(&steps, 0, t, 1, &want));
                ATH_EXPECT(memcmp(want.data, st.data, ath_tensor_nbytes(&st)) == 0);
            }
        }
    }
    ath_tensor q = F(SHAPE(2, 1, 2), NULL), v = F(SHAPE(2, 2, 2), NULL), g = F(SHAPE(2, 2), NULL);
    ath_tensor st = F(SHAPE(2, 2, 2), NULL), out = F(SHAPE(2, 2, 2), NULL), bad = F(SHAPE(2, 2, 2, 2), NULL);
    ATH_EXPECT_STATUS(ath_gdn_steps_fast(&q, &q, &v, &g, &g, 1.0f, &st, &out, &bad, NULL), ATH_ERR_INVALID_ARG);
}

/* ---- Qwen4's ops (step C9) ----------------------------------------------------------- */

/* The grouped norm: each group of D normalized alone with its slice of the
 * weight, as ath_rmsnorm_ref on that slice; fast = ref; groups 1 is the
 * plain norm. The gated norm with a sigmoid gate: a hand case, fast = ref. */
ATH_TEST(qwen4_norms)
{
    for (int c = 0; c < 2; c++) {
        const ath_dtype dt = c ? ATH_DTYPE_F32 : ATH_DTYPE_BF16;
        ath_tensor x = random_tensor(dt, 2, (const int64_t[]){5, 4 * 48});
        ath_tensor w = random_tensor(dt, 1, (const int64_t[]){4 * 48});
        ath_tensor r = mk(dt, 2, (const int64_t[]){5, 4 * 48}, NULL), f = mk(dt, 2, (const int64_t[]){5, 4 * 48}, NULL);
        ATH_EXPECT_OK(ath_rmsnorm_groups_ref(&x, &w, 4, 1.0f, 1e-6f, &r));
        for (int v = 0; v < 2; v++) {
            ATH_EXPECT_OK(ath_rmsnorm_groups_fast(&x, &w, 4, 1.0f, 1e-6f, &f, v ? &pool : NULL));
            ATH_EXPECT(same_bits(&r, &f));
        }
        bool same = true;
        for (int64_t t = 0; t < 5; t++)
            for (int64_t g = 0; g < 4; g++) {
                ath_tensor xr = mk(dt, 1, (const int64_t[]){48}, NULL), wr = mk(dt, 1, (const int64_t[]){48}, NULL);
                ath_tensor o = mk(dt, 1, (const int64_t[]){48}, NULL);
                for (int64_t i = 0; i < 48; i++) {
                    ath_store_f32(xr.data, dt, i, at(&x, t * 192 + g * 48 + i));
                    ath_store_f32(wr.data, dt, i, at(&w, g * 48 + i));
                }
                ATH_EXPECT_OK(ath_rmsnorm_ref(&xr, &wr, 1.0f, 1e-6f, &o));
                for (int64_t i = 0; i < 48; i++)
                    same = same && at(&o, i) == at(&r, t * 192 + g * 48 + i);
            }
        ATH_EXPECT(same);
        ath_tensor bad = mk(dt, 1, (const int64_t[]){48}, NULL);
        ATH_EXPECT_STATUS(ath_rmsnorm_groups_ref(&x, &bad, 4, 1.0f, 1e-6f, &r), ATH_ERR_INVALID_ARG);
        ath_tensor z = random_tensor(dt, 2, (const int64_t[]){5, 4 * 48});
        ATH_EXPECT_OK(ath_rmsnorm_gated_act_ref(&x, &z, &w, ATH_ACT_SIGMOID, 1e-6f, &r));
        ATH_EXPECT_OK(ath_rmsnorm_gated_act_fast(&x, &z, &w, ATH_ACT_SIGMOID, 1e-6f, &f, &pool));
        ATH_EXPECT(same_bits(&r, &f));
    }
    /* x = [3, 4]: rms = sqrt(12.5); n = x / rms; w = 1, z = 0: out = n · 1/2 */
    ath_tensor x = F(SHAPE(1, 2), VALS(3, 4)), z = F(SHAPE(1, 2), VALS(0, 0)), w = F(SHAPE(2), VALS(1, 1));
    ath_tensor o = F(SHAPE(1, 2), NULL);
    ATH_REQUIRE_OK(ath_rmsnorm_gated_act_ref(&x, &z, &w, ATH_ACT_SIGMOID, 0.0f, &o));
    ATH_EXPECT_NEAR(at(&o, 0), 3.0 / sqrt(12.5) / 2, 1e-6);
    ATH_EXPECT_NEAR(at(&o, 1), 4.0 / sqrt(12.5) / 2, 1e-6);
    ATH_EXPECT_STATUS(ath_rmsnorm_gated_act_ref(&x, &z, &w, ATH_ACT_NONE, 0.0f, &o), ATH_ERR_INVALID_ARG);
}

/* The dilated convolution: against the formula on a hand case; fed in
 * pieces = at once; fast = ref; dilation 1 = ath_conv_ref. */
ATH_TEST(qwen4_conv_dilated)
{
    /* one channel, K 2, dilation 3: out[t] = w0 x[t − 3] + w1 x[t] */
    ath_tensor x = F(SHAPE(5, 1), VALS(1, 2, 3, 4, 5)), w = F(SHAPE(1, 2), VALS(10, 1));
    ath_tensor s = F(SHAPE(3, 1), VALS(-1, -2, -3)), o = F(SHAPE(5, 1), NULL);
    ATH_REQUIRE_OK(ath_conv_dilated_ref(&x, &w, &s, 3, ATH_ACT_NONE, &o));
    const float want[5] = {-10 + 1, -20 + 2, -30 + 3, 10 + 4, 20 + 5};
    for (int i = 0; i < 5; i++)
        ATH_EXPECT_NEAR(at(&o, i), want[i], 0);
    ATH_EXPECT_NEAR(at(&s, 0), 3, 0);   /* the last 3 inputs */
    ATH_EXPECT_NEAR(at(&s, 2), 5, 0);
    for (int c = 0; c < 2; c++) {
        const ath_dtype dt = c ? ATH_DTYPE_F32 : ATH_DTYPE_BF16;
        const int64_t T = 11, C = 40, K = 4, d = 3;
        ath_tensor xx = random_tensor(dt, 2, (const int64_t[]){T, C}), ww = random_tensor(dt, 2, (const int64_t[]){C, K});
        ath_tensor s0 = random_tensor(dt, 2, (const int64_t[]){(K - 1) * d, C});
        ath_tensor sa = mk(dt, 2, (const int64_t[]){(K - 1) * d, C}, NULL), sp = sa, sf = sa;
        sp = mk(dt, 2, (const int64_t[]){(K - 1) * d, C}, NULL), sf = mk(dt, 2, (const int64_t[]){(K - 1) * d, C}, NULL);
        memcpy(sa.data, s0.data, ath_tensor_nbytes(&s0));
        memcpy(sp.data, s0.data, ath_tensor_nbytes(&s0));
        memcpy(sf.data, s0.data, ath_tensor_nbytes(&s0));
        ath_tensor oa = mk(dt, 2, (const int64_t[]){T, C}, NULL), op = mk(dt, 2, (const int64_t[]){T, C}, NULL);
        ath_tensor of = mk(dt, 2, (const int64_t[]){T, C}, NULL);
        ATH_EXPECT_OK(ath_conv_dilated_ref(&xx, &ww, &sa, d, ATH_ACT_SILU, &oa));
        ATH_EXPECT_OK(ath_conv_dilated_fast(&xx, &ww, &sf, d, ATH_ACT_SILU, &of, &pool));
        ATH_EXPECT(same_bits(&oa, &of) && same_bits(&sa, &sf));
        for (int64_t t0 = 0, n = 0; t0 < T; t0 += n) {   /* pieces of 1, 2, 4, 4 */
            n = t0 == 0 ? 1 : t0 == 1 ? 2 : 4;
            n = t0 + n > T ? T - t0 : n;
            ath_tensor xp = rows(&xx, t0, n), opp = rows(&op, t0, n);
            ATH_EXPECT_OK(ath_conv_dilated_ref(&xp, &ww, &sp, d, ATH_ACT_SILU, &opp));
        }
        ATH_EXPECT(same_bits(&oa, &op) && same_bits(&sa, &sp));
        ath_tensor s1 = mk(dt, 2, (const int64_t[]){K - 1, C}, NULL), s2 = mk(dt, 2, (const int64_t[]){K - 1, C}, NULL);
        ATH_EXPECT_OK(ath_conv_ref(&xx, &ww, &s1, ATH_ACT_SILU, &oa));
        ATH_EXPECT_OK(ath_conv_dilated_ref(&xx, &ww, &s2, 1, ATH_ACT_SILU, &op));
        ATH_EXPECT(same_bits(&oa, &op) && same_bits(&s1, &s2));
        ATH_EXPECT_STATUS(ath_conv_dilated_ref(&xx, &ww, &s1, 2, ATH_ACT_SILU, &oa), ATH_ERR_INVALID_ARG);
    }
}

/* The residual's elementwise ops on hand cases (with bf16 roundings), and
 * fast = ref on random ones. */
ATH_TEST(qwen4_hc_ops)
{
    /* act: silu(x / 4), 2 · sigmoid(x / 4) */
    ath_tensor x = F(SHAPE(3), VALS(4, -8, 0)), o = F(SHAPE(3), NULL);
    ATH_REQUIRE_OK(ath_act_ref(&x, ATH_ACT_SILU, 0.25f, 1.0f, &o));
    ATH_EXPECT_NEAR(at(&o, 0), 1.0 / (1.0 + exp(-1.0)), 1e-6);
    ATH_EXPECT_NEAR(at(&o, 1), -2.0 / (1.0 + exp(2.0)), 1e-6);
    ATH_REQUIRE_OK(ath_act_ref(&x, ATH_ACT_SIGMOID, 0.25f, 2.0f, &o));
    ATH_EXPECT_NEAR(at(&o, 2), 1.0, 0);
    ATH_EXPECT_NEAR(at(&o, 0), 2.0 / (1.0 + exp(-1.0)), 1e-6);
    /* mix of 2 branches of 2: mean of the products */
    ath_tensor m = F(SHAPE(1, 4), VALS(1, 2, 3, 4)), n = F(SHAPE(1, 4), VALS(10, 20, 30, 40));
    ath_tensor mx = F(SHAPE(1, 2), NULL);
    ATH_REQUIRE_OK(ath_hc_mix_ref(&m, &n, 2, &mx));
    ATH_EXPECT_NEAR(at(&mx, 0), (10 + 90) / 2.0, 0);
    ATH_EXPECT_NEAR(at(&mx, 1), (40 + 160) / 2.0, 0);
    /* bf16: the products round before the mean: 1.0078125 · 1.0078125 = 1.01568... → 1.015625 */
    ath_tensor mb = B(SHAPE(1, 2), VALS(1.0078125f, 1.0078125f)), nb = B(SHAPE(1, 2), VALS(1.0078125f, 1.0078125f));
    ath_tensor ob = B(SHAPE(1, 1), NULL);
    ATH_REQUIRE_OK(ath_hc_mix_ref(&mb, &nb, 2, &ob));
    ATH_EXPECT_NEAR(at(&ob, 0), 1.015625, 0);
    /* inject: x + y · w per branch */
    ath_tensor hx = F(SHAPE(1, 4), VALS(1, 1, 1, 1)), y = F(SHAPE(1, 2), VALS(2, 3)), w = F(SHAPE(1, 2), VALS(10, 100));
    ATH_REQUIRE_OK(ath_hc_inject_ref(&hx, &y, &w, 2, &hx));
    ATH_EXPECT_NEAR(at(&hx, 0), 21, 0);
    ATH_EXPECT_NEAR(at(&hx, 1), 31, 0);
    ATH_EXPECT_NEAR(at(&hx, 2), 201, 0);
    ATH_EXPECT_NEAR(at(&hx, 3), 301, 0);
    ATH_EXPECT_STATUS(ath_hc_mix_ref(&m, &n, 3, &mx), ATH_ERR_INVALID_ARG);
    /* ple gate, f32, one group of 2: k · q = 8, / √2: 5.657, √ → 2.378; sigmoid → 0.9151 */
    ath_tensor pk = F(SHAPE(1, 2), VALS(2, 2)), pq = F(SHAPE(1, 2), VALS(2, 2)), pv = F(SHAPE(1, 2), VALS(1, -2));
    ath_tensor po = F(SHAPE(1, 2), NULL);
    ATH_REQUIRE_OK(ath_ple_gate_ref(&pk, &pq, &pv, 1, &po));
    const double sg = 1.0 / (1.0 + exp(-sqrt(8.0 / sqrt(2.0))));
    ATH_EXPECT_NEAR(at(&po, 0), sg, 1e-6);
    ATH_EXPECT_NEAR(at(&po, 1), -2 * sg, 1e-6);
    for (int c = 0; c < 2; c++) {
        const ath_dtype dt = c ? ATH_DTYPE_F32 : ATH_DTYPE_BF16;
        ath_tensor a = random_tensor(dt, 2, (const int64_t[]){7, 4 * 64}), b = random_tensor(dt, 2, (const int64_t[]){7, 4 * 64});
        ath_tensor yy = random_tensor(dt, 2, (const int64_t[]){7, 64}), ww = random_tensor(dt, 2, (const int64_t[]){7, 4});
        ath_tensor r = mk(dt, 2, (const int64_t[]){7, 64}, NULL), f = mk(dt, 2, (const int64_t[]){7, 64}, NULL);
        ATH_EXPECT_OK(ath_hc_mix_ref(&a, &b, 4, &r));
        ATH_EXPECT_OK(ath_hc_mix_fast(&a, &b, 4, &f, &pool));
        ATH_EXPECT(same_bits(&r, &f));
        ath_tensor ri = mk(dt, 2, (const int64_t[]){7, 4 * 64}, NULL), fi = mk(dt, 2, (const int64_t[]){7, 4 * 64}, NULL);
        ATH_EXPECT_OK(ath_hc_inject_ref(&a, &yy, &ww, 4, &ri));
        ATH_EXPECT_OK(ath_hc_inject_fast(&a, &yy, &ww, 4, &fi, &pool));
        ATH_EXPECT(same_bits(&ri, &fi));
        ath_tensor rp = mk(dt, 2, (const int64_t[]){7, 4 * 64}, NULL), fp = mk(dt, 2, (const int64_t[]){7, 4 * 64}, NULL);
        ATH_EXPECT_OK(ath_ple_gate_ref(&a, &b, &yy, 4, &rp));
        ATH_EXPECT_OK(ath_ple_gate_fast(&a, &b, &yy, 4, &fp, &pool));
        ATH_EXPECT(same_bits(&rp, &fp));
        ath_tensor ra = mk(dt, 2, (const int64_t[]){7, 4 * 64}, NULL), fa = mk(dt, 2, (const int64_t[]){7, 4 * 64}, NULL);
        ATH_EXPECT_OK(ath_act_ref(&a, ATH_ACT_SIGMOID, 0.25f, 2.0f, &ra));
        ATH_EXPECT_OK(ath_act_fast(&a, ATH_ACT_SIGMOID, 0.25f, 2.0f, &fa, &pool));
        ATH_EXPECT(same_bits(&ra, &fa));
        /* SiLU and none, and a length that leaves a remainder of 16 */
        ath_tensor o = random_tensor(dt, 1, (const int64_t[]){7 * 37}), ro = mk(dt, 1, (const int64_t[]){7 * 37}, NULL);
        ath_tensor fo = mk(dt, 1, (const int64_t[]){7 * 37}, NULL);
        for (ath_act act = ATH_ACT_NONE; act <= ATH_ACT_SIGMOID; act++) {
            if (act != ATH_ACT_NONE && act != ATH_ACT_SILU && act != ATH_ACT_SIGMOID)
                continue;
            ATH_EXPECT_OK(ath_act_ref(&o, act, 0.5f, 3.0f, &ro));
            ATH_EXPECT_OK(ath_act_fast(&o, act, 0.5f, 3.0f, &fo, &pool));
            ATH_EXPECT(same_bits(&ro, &fo));
        }
    }
}

/* The router on hand cases (softmax, top-k with ties, renormalization),
 * fast = ref; FP8: every code against its value, the dequantization's
 * rounding, fast = ref, and the FP8 matmul = the matmul of the
 * dequantized weight. */
ATH_TEST(qwen4_moe_ops)
{
    /* logits 0, ln 2, ln 2, ln 4: softmax 1/9, 2/9, 2/9, 4/9; top 2 = experts 3, 1 (1 before 2) */
    ath_tensor l = F(SHAPE(1, 4), VALS(0, 0.69314718f, 0.69314718f, 1.38629436f));
    ath_tensor ix = mk(ATH_DTYPE_I32, 2, (const int64_t[]){1, 2}, NULL), wt = F(SHAPE(1, 2), NULL);
    ATH_REQUIRE_OK(ath_moe_route_ref(&l, 2, true, &ix, &wt));
    ATH_EXPECT_EQ_INT(((int32_t *)ix.data)[0], 3);
    ATH_EXPECT_EQ_INT(((int32_t *)ix.data)[1], 1);
    ATH_EXPECT_NEAR(at(&wt, 0), 4.0 / 6, 1e-6);
    ATH_EXPECT_NEAR(at(&wt, 1), 2.0 / 6, 1e-6);
    ATH_REQUIRE_OK(ath_moe_route_ref(&l, 2, false, &ix, &wt));
    ATH_EXPECT_NEAR(at(&wt, 0), 4.0 / 9, 1e-6);
    ath_tensor lr = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){9, 64});
    ath_tensor i1 = mk(ATH_DTYPE_I32, 2, (const int64_t[]){9, 8}, NULL), i2 = mk(ATH_DTYPE_I32, 2, (const int64_t[]){9, 8}, NULL);
    ath_tensor w1 = B(SHAPE(9, 8), NULL), w2 = B(SHAPE(9, 8), NULL);
    ATH_EXPECT_OK(ath_moe_route_ref(&lr, 8, true, &i1, &w1));
    ATH_EXPECT_OK(ath_moe_route_fast(&lr, 8, true, &i2, &w2, &pool));
    ATH_EXPECT(memcmp(i1.data, i2.data, ath_tensor_nbytes(&i1)) == 0 && same_bits(&w1, &w2));
    ATH_EXPECT_STATUS(ath_moe_route_ref(&l, 5, true, &ix, &wt), ATH_ERR_INVALID_ARG);

    /* every e4m3 code: sign, exponent bias 7, subnormals m · 2^−9; 0x7F NaN */
    bool codes = true;
    for (int b = 0; b < 256; b++) {
        const int e = (b >> 3) & 15, m = b & 7;
        const float v = ath_f8e4m3_to_f32((uint8_t)b);
        if (e == 15 && m == 7) {
            codes = codes && v != v;
            continue;
        }
        double want = e ? ldexp(1.0 + m / 8.0, e - 7) : ldexp(m, -9);
        codes = codes && v == (float)((b & 0x80) ? -want : want);
    }
    ATH_EXPECT(codes);
    /* dequant: 0x38 = 1.0, 0x40 = 2.0, 0x3c = 1.5; scale 1 + 2^−10 → f32 products, then bf16 */
    ath_tensor w8 = mk(ATH_DTYPE_F8_E4M3, 2, (const int64_t[]){1, 3}, NULL);
    memcpy(w8.data, (const uint8_t[]){0x38, 0x40, 0x3c}, 3);
    ath_tensor sc = F(SHAPE(1, 1), VALS(1.0f + 0x1p-10f)), dq = B(SHAPE(1, 3), NULL);
    ATH_REQUIRE_OK(ath_fp8_dequant_ref(&w8, &sc, 128, &dq));
    ATH_EXPECT_NEAR(at(&dq, 0), 1.0, 0);   /* 1 + 2^−10 rounds to 1 in bf16 */
    ATH_EXPECT_NEAR(at(&dq, 1), 2.0, 0);
    ATH_EXPECT_NEAR(at(&dq, 2), 1.5, 0);
    for (int64_t K = 256; K <= 260; K += 4) {   /* whole and partial blocks of 128 */
        const int64_t M = 160, blk = 128, SM = (M + blk - 1) / blk, SK = (K + blk - 1) / blk;
        ath_tensor q8 = mk(ATH_DTYPE_F8_E4M3, 2, (const int64_t[]){M, K}, NULL);
        for (int64_t i = 0; i < M * K; i++) {
            uint8_t v = (uint8_t)(rnd() * 127.0f + 128.0f);
            ((uint8_t *)q8.data)[i] = (v & 0x7f) == 0x7f ? 0x7e : v;
        }
        /* the edges of the table (step C11): ±0, the largest and the smallest magnitudes */
        memcpy(q8.data, (const uint8_t[]){0x00, 0x80, 0x7e, 0xfe, 0x01, 0x81, 0x08, 0x88}, 8);
        ath_tensor s8 = F(SHAPE(SM, SK), NULL);
        for (int64_t i = 0; i < SM * SK; i++)
            ath_store_f32(s8.data, ATH_DTYPE_F32, i, 0.001f + 0.01f * (rnd() + 1.0f));
        ath_tensor dr = B(SHAPE(M, K), NULL), df = B(SHAPE(M, K), NULL);
        ATH_EXPECT_OK(ath_fp8_dequant_ref(&q8, &s8, blk, &dr));
        ATH_EXPECT_OK(ath_fp8_dequant_fast(&q8, &s8, blk, &df, &pool));
        ATH_EXPECT(same_bits(&dr, &df));
        static const int64_t ns[] = {1, 3, 8, 9, 13, 30};   /* past 8 rows: the dequantizing path, or panels */
        for (size_t t = 0; t < ATH_ARRAY_LEN(ns); t++)
            for (int od = 0; od < 2; od++) {
                const int64_t N = ns[t];
                const ath_dtype odt = od ? ATH_DTYPE_BF16 : ATH_DTYPE_F32;
                ath_tensor xa = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){N, K});
                ath_tensor want = mk(odt, 2, (const int64_t[]){N, M}, NULL), got = mk(odt, 2, (const int64_t[]){N, M}, NULL);
                ath_tensor gotf = mk(odt, 2, (const int64_t[]){N, M}, NULL);
                ATH_EXPECT_OK(ath_matmul_ref(&xa, &dr, &want));
                ATH_EXPECT_OK(ath_matmul_fp8_ref(&xa, &q8, &s8, blk, &got, &arena));
                ATH_EXPECT_OK(ath_matmul_fp8_fast(&xa, &q8, NULL, &s8, blk, &gotf, &pool, &arena));
                ATH_EXPECT(same_bits(&want, &got) && same_bits(&want, &gotf));
                /* in panels (step C11): the same bits for any number of rows */
                const size_t pb = ath_fp8_pack_bytes(&q8);
                if (pb) {
                    void *pk = ath_arena_alloc(&arena, pb, 64);
                    ATH_REQUIRE(pk);
                    ATH_EXPECT_OK(ath_fp8_pack(&q8, pk, &pool));
                    ath_tensor gotp = mk(odt, 2, (const int64_t[]){N, M}, NULL);
                    ATH_EXPECT_OK(ath_matmul_fp8_fast(&xa, &q8, pk, &s8, blk, &gotp, &pool, &arena));
                    ATH_EXPECT(same_bits(&want, &gotp));
                }
            }
    }
    ath_tensor bad = F(SHAPE(2, 2), NULL);
    ATH_EXPECT_STATUS(ath_fp8_dequant_ref(&w8, &bad, 128, &dq), ATH_ERR_INVALID_ARG);

    /* the indexer: scores relu(q · k) / √2 = 0.71, 1.41, 0, 1.41; the best 2 are groups 1 and 3 */
    ath_tensor iq = F(SHAPE(1, 2), VALS(1, 0)), ik = F(SHAPE(4, 2), VALS(1, 5, 2, 5, -1, 5, 2, 5));
    int32_t sel[4];
    int64_t ns = 0;
    float isc[8];
    ATH_REQUIRE_OK(ath_index_topk_ref(&iq, &ik, 4, 2, sel, &ns, isc));
    ATH_EXPECT(ns == 2 && sel[0] == 1 && sel[1] == 3);
    ATH_EXPECT_NEAR(isc[0], 1.0 / sqrt(2.0), 1e-6);
    ATH_REQUIRE_OK(ath_index_topk_ref(&iq, &ik, 4, 3, sel, &ns, isc));
    ATH_EXPECT(ns == 3 && sel[0] == 0 && sel[1] == 1 && sel[2] == 3);
    ATH_REQUIRE_OK(ath_index_topk_ref(&iq, &ik, 2, 3, sel, &ns, isc));   /* fewer groups than the budget: all */
    ATH_EXPECT(ns == 2 && sel[0] == 0 && sel[1] == 1);
    /* ties: the lowest ids among equals */
    ath_tensor tk = F(SHAPE(4, 2), VALS(1, 0, 1, 0, 1, 0, 1, 0));
    ATH_REQUIRE_OK(ath_index_topk_ref(&iq, &tk, 4, 2, sel, &ns, isc));
    ATH_EXPECT(ns == 2 && sel[0] == 0 && sel[1] == 1);
    /* random: against a full sort */
    enum { RG = 300, RB = 37 };
    ath_tensor rq = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){4, 16});
    ath_tensor rk = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){RG, 16});
    int32_t rsel[RB];
    float rsc[2 * RG];
    ATH_REQUIRE_OK(ath_index_topk_ref(&rq, &rk, RG, RB, rsel, &ns, rsc));
    ATH_EXPECT_EQ_INT(ns, RB);
    bool ok = true;
    for (int64_t g = 0; g < RG; g++) {   /* a group is chosen iff fewer than RB groups beat it (no ties here) */
        int64_t better = 0;
        for (int64_t h = 0; h < RG; h++)
            better += rsc[h] > rsc[g];
        bool chosen = false;
        for (int64_t i = 0; i < ns; i++)
            chosen = chosen || rsel[i] == g;
        ok = ok && chosen == (better < RB);
    }
    for (int64_t i = 1; i < ns; i++)
        ok = ok && rsel[i] > rsel[i - 1];
    ATH_EXPECT(ok);
}

static const ath_test_case tests[] = {
    ATH_TEST_ENTRY(bf16_rounding),
    ATH_TEST_ENTRY(op_argument_checks),
    ATH_TEST_ENTRY(embed_rows),
    ATH_TEST_ENTRY(matmul_small),
    ATH_TEST_ENTRY(matmul_fast_same_bits),
    ATH_TEST_ENTRY(matmul_packed_same_bits),
    ATH_TEST_ENTRY(matmul_rows_same_bits),
    ATH_TEST_ENTRY(gdn_steps_same_bits),
    ATH_TEST_ENTRY(qwen4_norms),
    ATH_TEST_ENTRY(qwen4_conv_dilated),
    ATH_TEST_ENTRY(qwen4_hc_ops),
    ATH_TEST_ENTRY(qwen4_moe_ops),
    ATH_TEST_ENTRY(matmul_swiglu_same_bits),
    ATH_TEST_ENTRY(rmsnorm_hand),
    ATH_TEST_ENTRY(rmsnorm_gated_hand),
    ATH_TEST_ENTRY(l2norm_hand),
    ATH_TEST_ENTRY(rope_hand),
    ATH_TEST_ENTRY(act_hand),
    ATH_TEST_ENTRY(attn_hand),
    ATH_TEST_ENTRY(attn_decode_matches_prefill),
    ATH_TEST_ENTRY(attn_fast_same_bits),
    ATH_TEST_ENTRY(conv_hand),
    ATH_TEST_ENTRY(conv_streaming),
    ATH_TEST_ENTRY(gdn_gates_hand),
    ATH_TEST_ENTRY(gdn_hand),
    ATH_TEST_ENTRY(gdn_heads_and_streaming),
    ATH_TEST_ENTRY(gdn_fast_same_bits),
    ATH_TEST_ENTRY(matmul_fast_n_same_bits),
    ATH_TEST_ENTRY(q8_0_quantize_hand),
    ATH_TEST_ENTRY(q8_0_matmul_same_bits),
    ATH_TEST_ENTRY(q8_0_matmul_n_and_swiglu),
    ATH_TEST_ENTRY(expf_same_bits),
    ATH_TEST_ENTRY(rows_fast_same_bits),
};

int main(int argc, char **argv)
{
    ath_arena_init(&arena, 0);
    if (ath_pool_init(&pool, 3, &arena) != ATH_OK)
        return 1;
    int rc = ath_test_main(tests, ATH_ARRAY_LEN(tests), argc, argv);
    ath_pool_free(&pool);
    ath_arena_free(&arena);
    return rc;
}
