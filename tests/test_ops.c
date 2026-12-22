/* test_ops.c: the CPU reference ops on hand-computed cases and on properties
 * that must hold exactly (streaming equals all-at-once, causality, head
 * grouping). The comparison against the reference implementation on real
 * weights is tests/test_golden.c.
 */
#include "test.h"

#include "core/arena.h"
#include "ops/ops.h"
#include "ops/q8_0.h"

#include <float.h>
#include <stdlib.h>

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

/* The fast path sums in the reference's order: the same bits for every dtype
 * combination, on one thread or several, with and without a last partial
 * block of outputs. f32 inputs would expose a fused multiply-add, whose
 * single rounding differs from the reference's two. */
ATH_TEST(matmul_fast_same_bits)
{
    static const int64_t shapes[][3] = {   /* N, M, K */
        {1, 1, 1}, {1, 7, 5}, {1, 8, 33}, {2, 9, 16}, {5, 64, 64}, {1, 1029, 512}, {3, 300, 1000},
    };
    static const ath_dtype dt[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    for (size_t i = 0; i < ATH_ARRAY_LEN(shapes); i++)
        for (int c = 0; c < 8; c++) {   /* dtypes of x, w and out */
            const int64_t N = shapes[i][0], M = shapes[i][1], K = shapes[i][2];
            ath_tensor x = random_tensor(dt[c & 1], 2, (const int64_t[]){N, K});
            ath_tensor w = random_tensor(dt[(c >> 1) & 1], 2, (const int64_t[]){M, K});
            ath_tensor ref = mk(dt[c >> 2], 2, (const int64_t[]){N, M}, NULL);
            ath_tensor one = mk(dt[c >> 2], 2, (const int64_t[]){N, M}, NULL);
            ath_tensor many = mk(dt[c >> 2], 2, (const int64_t[]){N, M}, NULL);
            ATH_EXPECT_OK(ath_matmul_ref(&x, &w, &ref));
            ATH_EXPECT_OK(ath_matmul_fast(&x, &w, &one, NULL));
            ATH_EXPECT_OK(ath_matmul_fast(&x, &w, &many, &pool));
            ATH_EXPECT(same_bits(&ref, &one));
            ATH_EXPECT(same_bits(&ref, &many));
        }

    /* the arguments are checked as in the reference */
    ath_tensor x = F(SHAPE(2, 3), NULL), w = F(SHAPE(4, 3), NULL), out = F(SHAPE(2, 4), NULL);
    ATH_EXPECT_OK(ath_matmul_fast(&x, &w, &out, &pool));
    ATH_EXPECT_STATUS(ath_matmul_fast(NULL, &w, &out, &pool), ATH_ERR_INVALID_ARG);
    ath_tensor bad = F(SHAPE(4, 2), NULL);
    ATH_EXPECT_STATUS(ath_matmul_fast(&x, &bad, &out, &pool), ATH_ERR_INVALID_ARG);
    ath_tensor xi = Z(ATH_DTYPE_I32, SHAPE(2, 3));
    ATH_EXPECT_STATUS(ath_matmul_fast(&xi, &w, &out, &pool), ATH_ERR_TYPE);
    ath_tensor xv = x;
    xv.tier = ATH_TIER_VRAM;
    ATH_EXPECT_STATUS(ath_matmul_fast(&xv, &w, &out, &pool), ATH_ERR_UNSUPPORTED);
}

/* ---- Q8_0 (step 12) ---------------------------------------------------------- */

/* A random Q8_0 [M, K] weight: per block a scale of about 1/127 times a
 * random magnitude in f16, and int8 values in [-127, 127]. */
static ath_tensor random_q8_0(int64_t M, int64_t K)
{
    ath_tensor t = mk(ATH_DTYPE_Q8_0, 2, (const int64_t[]){M, K}, NULL);
    uint8_t *p = t.data;
    for (int64_t b = 0; b < M * K / 32; b++, p += 34) {
        /* f16 scales between 2^-10 and 2^-6: exponents 5 .. 9, a random mantissa */
        const uint16_t h = (uint16_t)(((5 + (b % 5)) << 10) | ((uint16_t)((rnd() + 1.0f) * 511.0f) & 0x3ff));
        p[0] = (uint8_t)h;
        p[1] = (uint8_t)(h >> 8);
        for (int i = 0; i < 32; i++)
            p[2 + i] = (uint8_t)(int8_t)(rnd() * 127.0f);
    }
    return t;
}

/* Element m, k of a Q8_0 weight, exactly. */
static double q8_0_at(const ath_tensor *w, int64_t m, int64_t k)
{
    const uint8_t *blk = (const uint8_t *)w->data + (m * w->shape[1] + k) / 32 * 34;
    const uint16_t h = (uint16_t)(blk[0] | blk[1] << 8);
    return (double)ath_f16_to_f32(h) * (double)(int8_t)blk[2 + k % 32];
}

ATH_TEST(q8_0_f16_and_exp)
{
    ATH_EXPECT(ath_f16_to_f32(0x3c00) == 1.0f && ath_f16_to_f32(0x3800) == 0.5f);
    ATH_EXPECT(ath_f16_to_f32(0xc000) == -2.0f && ath_f16_to_f32(0x7bff) == 65504.0f);
    ATH_EXPECT(ath_f16_to_f32(0x0001) == ldexpf(1.0f, -24) && ath_f16_to_f32(0x03ff) == ldexpf(1023.0f, -24));
    ATH_EXPECT(isinf(ath_f16_to_f32(0x7c00)) && isnan(ath_f16_to_f32(0x7e00)));
    ATH_EXPECT(signbit(ath_f16_to_f32(0x8000)) && ath_f16_to_f32(0x8000) == 0.0f);

    /* the canonical exponential: within 2 ulp of exp (in double) on [-87, 88] */
    ATH_EXPECT(ath_q8_expf(0.0f) == 1.0f);
    double worst = 0;
    for (int i = 0; i < 175000; i++) {
        const float x = -87.0f + (float)i * 1e-3f;   /* below 88: the clamp starts there */
        const double e = exp((double)x), got = ath_q8_expf(x);
        const double ulp = ldexp(1.0, ilogb(e) - 23);
        const double err = fabs(got - e) / ulp;
        worst = err > worst ? err : worst;
    }
    ATH_EXPECT(worst <= 2.0);
    ATH_EXPECT(ath_q8_expf(-1000.0f) == ath_q8_expf(-87.0f) && ath_q8_expf(1000.0f) == ath_q8_expf(88.0f));
    ATH_EXPECT(isnan(ath_q8_expf(NAN)));
    ATH_EXPECT(ath_q8_silu(0.0f) == 0.0f && fabsf(ath_q8_silu(1.0f) - 0.7310586f) < 1e-6f);
    printf("  canonical expf: worst %.3f ulp of exp on [-87, 88]\n", worst);
}

ATH_TEST(matmul_q8_0)
{
    /* hand case: K = 64, two blocks; the canonical order is exact here */
    ath_tensor w = mk(ATH_DTYPE_Q8_0, 2, (const int64_t[]){1, 64}, NULL);
    uint8_t *p = w.data;
    p[0] = 0x00; p[1] = 0x38;                      /* 0.5  */
    p[34] = 0x00; p[35] = 0x40;                    /* 2.0  */
    for (int i = 0; i < 32; i++) {
        p[2 + i] = (uint8_t)(int8_t)(i - 16);
        p[36 + i] = (uint8_t)(int8_t)(i % 3 - 1);
    }
    ath_tensor x = mk(ATH_DTYPE_F32, 2, (const int64_t[]){1, 64}, NULL);
    double want = 0;
    for (int k = 0; k < 64; k++) {
        ath_store_f32(x.data, ATH_DTYPE_F32, k, (float)(k % 5) - 2.0f);
        want += q8_0_at(&w, 0, k) * ((k % 5) - 2.0);
    }
    ath_tensor out = F(SHAPE(1, 1), NULL);
    ATH_REQUIRE_OK(ath_matmul_ref(&x, &w, &out));
    ATH_EXPECT(at(&out, 0) == (float)want);

    /* random shapes: the reference within its error bound of the exact sum,
     * the fast path the reference's bits with any number of threads */
    static const int64_t shapes[][3] = {{1, 1, 32}, {1, 7, 64}, {2, 9, 512}, {3, 33, 544}, {1, 300, 2048}, {4, 17, 4096}};
    static const ath_dtype dt[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    double worst = 0;
    for (size_t i = 0; i < ATH_ARRAY_LEN(shapes); i++)
        for (int c = 0; c < 4; c++) {
            const int64_t N = shapes[i][0], M = shapes[i][1], K = shapes[i][2];
            ath_tensor xq = random_tensor(dt[c & 1], 2, (const int64_t[]){N, K});
            ath_tensor wq = random_q8_0(M, K);
            ath_tensor ref = mk(dt[c >> 1], 2, (const int64_t[]){N, M}, NULL);
            ath_tensor ref32 = mk(ATH_DTYPE_F32, 2, (const int64_t[]){N, M}, NULL);
            ath_tensor one = mk(dt[c >> 1], 2, (const int64_t[]){N, M}, NULL);
            ath_tensor many = mk(dt[c >> 1], 2, (const int64_t[]){N, M}, NULL);
            ATH_EXPECT_OK(ath_matmul_ref(&xq, &wq, &ref));
            ATH_EXPECT_OK(ath_matmul_ref(&xq, &wq, &ref32));
            ATH_EXPECT_OK(ath_matmul_fast(&xq, &wq, &one, NULL));
            ATH_EXPECT_OK(ath_matmul_fast(&xq, &wq, &many, &pool));
            ATH_EXPECT(same_bits(&ref, &one));
            ATH_EXPECT(same_bits(&ref, &many));
            /* error bound of a sum of K terms in fp32: K · 2^-24 · Σ|w x|
             * (a loose form of the classic bound, enough for a check) */
            for (int64_t r = 0; r < N; r++)
                for (int64_t m = 0; m < M; m++) {
                    double exact = 0, mag = 0;
                    for (int64_t k = 0; k < K; k++) {
                        const double t = q8_0_at(&wq, m, k) * (double)at(&xq, r * K + k);
                        exact += t;
                        mag += fabs(t);
                    }
                    const double err = fabs((double)at(&ref32, r * M + m) - exact);
                    const double bound = (double)K * ldexp(1.0, -24) * mag;
                    ATH_EXPECT(err <= bound);
                    worst = mag > 0 && err / bound > worst ? err / bound : worst;
                }
        }
    printf("  Q8_0 matmul: worst error %.3f of the bound K 2^-24 sum|w x|\n", worst);

    /* rows must be whole blocks: the dtype refuses others; a Q8_0 x is refused */
    ath_tensor xbad = mk(ATH_DTYPE_Q8_0, 2, (const int64_t[]){1, 64}, NULL);
    ATH_EXPECT_STATUS(ath_matmul_ref(&xbad, &w, &out), ATH_ERR_TYPE);
}

/* ---- quantizing (step 16) ------------------------------------------------------- */

static int q8_val(const ath_tensor *q, int64_t m, int64_t k)
{
    return (int8_t)((const uint8_t *)q->data)[(m * q->shape[1] + k) / 32 * 34 + 2 + k % 32];
}

static int q8_scale_bits(const ath_tensor *q, int64_t m, int64_t b)
{
    const uint8_t *blk = (const uint8_t *)q->data + (m * q->shape[1] / 32 + b) * 34;
    return blk[0] | blk[1] << 8;
}

/* f16 rounding against the exact value in double; e4m3 codes against their
 * definition; GGML's Q8_0 on hand cases; FP8 to Q8_0 = dequantize, then
 * quantize, with any number of threads. */
ATH_TEST(q8_0_quantize_and_fp8)
{
    /* f32 → f16: every f16 back to itself; halfway cases to even; overflow and subnormals */
    bool round_trip = true;
    for (uint32_t h = 0; h < 0x10000u; h++) {
        const float f = ath_f16_to_f32((uint16_t)h);
        if (f != f)
            round_trip = round_trip && (ath_f32_to_f16(f) & 0x7fffu) == 0x7e00u;
        else
            round_trip = round_trip && ath_f32_to_f16(f) == h;
    }
    ATH_EXPECT(round_trip);
    ATH_EXPECT_EQ_INT(ath_f32_to_f16(1.0f + 0x1p-11f), 0x3c00);          /* tie: to even (1.0) */
    ATH_EXPECT_EQ_INT(ath_f32_to_f16(1.0f + 3 * 0x1p-11f), 0x3c02);      /* tie: to even (1 + 2^-9) */
    ATH_EXPECT_EQ_INT(ath_f32_to_f16(65519.0f), 0x7bff);
    ATH_EXPECT_EQ_INT(ath_f32_to_f16(65520.0f), 0x7c00);                 /* tie past the largest: inf */
    ATH_EXPECT_EQ_INT(ath_f32_to_f16(0x1p-25f), 0x0000);                 /* tie: to even (0) */
    ATH_EXPECT_EQ_INT(ath_f32_to_f16(3 * 0x1p-25f), 0x0002);             /* tie: to even (2 · 2^-24) */
    ATH_EXPECT_EQ_INT(ath_f32_to_f16(-0x1p-14f), 0x8400);
    /* random values: the nearest f16, in double */
    bool nearest = true;
    for (int i = 0; i < 100000; i++) {
        const float f = ldexpf(rnd(), (int)(rnd() * 14.0f));   /* |f| < 2^13 */
        const double got = ath_f16_to_f32(ath_f32_to_f16(f));
        const uint16_t h = ath_f32_to_f16(f);
        const double lo = ath_f16_to_f32((uint16_t)(h - ((h & 0x7fff) ? 1 : 0))), hi = ath_f16_to_f32((uint16_t)(h + 1));
        nearest = nearest && fabs(got - f) <= fabs(lo - f) && fabs(got - f) <= fabs(hi - f);
    }
    ATH_EXPECT(nearest);

    /* every e4m3 code: sign, exponent bias 7, subnormals m · 2^-9; 0x7F and 0xFF NaN */
    bool codes = true;
    for (int b = 0; b < 256; b++) {
        const int e = (b >> 3) & 15, m = b & 7;
        const float v = ath_f8e4m3_to_f32((uint8_t)b);
        if (e == 15 && m == 7) {
            codes = codes && v != v;
            continue;
        }
        const double want = e ? ldexp(1.0 + m / 8.0, e - 7) : ldexp(m, -9);
        codes = codes && v == (float)((b & 0x80) ? -want : want);
    }
    ATH_EXPECT(codes);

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
    bool zeros = true;
    for (int i = 0; i < 32; i++)
        zeros = zeros && q8_val(&q, 1, i) == 0;
    ATH_EXPECT(zeros);
    /* amax 63.5: d = 0.5 exactly, every value back exactly */
    for (int i = 0; i < 32; i++)
        v[i] = 0.5f * (float)(i - 16);
    v[0] = -63.5f;
    ath_tensor w1 = F(SHAPE(1, 32), v), q1 = Z(ATH_DTYPE_Q8_0, SHAPE(1, 32));
    ATH_REQUIRE_OK(ath_q8_0_quantize(&w1, &q1, NULL));
    ATH_EXPECT_EQ_INT(q8_scale_bits(&q1, 0, 0), 0x3800);
    bool exact = true;
    for (int i = 0; i < 32; i++)
        exact = exact && q8_0_at(&q1, 0, i) == v[i];
    ATH_EXPECT(exact);

    /* FP8: 0x38 = 1.0, 0x40 = 2.0, 0x3c = 1.5; scale 1 + 2^-10: f32 products, then bf16 */
    ath_tensor w8 = mk(ATH_DTYPE_F8_E4M3, 2, (const int64_t[]){1, 3}, NULL);
    memcpy(w8.data, (const uint8_t[]){0x38, 0x40, 0x3c}, 3);
    ath_tensor sc = F(SHAPE(1, 1), VALS(1.0f + 0x1p-10f)), dq = B(SHAPE(1, 3), NULL), df = F(SHAPE(1, 3), NULL);
    ATH_REQUIRE_OK(ath_fp8_dequant_ref(&w8, &sc, 128, &dq));
    ATH_REQUIRE_OK(ath_fp8_dequant_ref(&w8, &sc, 128, &df));
    ATH_EXPECT(at(&dq, 0) == 1.0f && at(&dq, 1) == 2.0f && at(&dq, 2) == 1.5f);   /* 1 + 2^-10 rounds to 1 */
    ATH_EXPECT(at(&df, 0) == 1.0f + 0x1p-10f);
    /* random FP8 weights, whole and partial blocks of 128: Q8_0 straight from
     * FP8 = dequantized to bf16, then quantized; one thread or three */
    for (int64_t K = 256; K <= 288; K += 32) {
        const int64_t M = 160, blk = 128, SM = (M + blk - 1) / blk, SK = (K + blk - 1) / blk;
        ath_tensor f8 = mk(ATH_DTYPE_F8_E4M3, 2, (const int64_t[]){M, K}, NULL);
        for (int64_t i = 0; i < M * K; i++) {
            const uint8_t b = (uint8_t)(rnd() * 127.0f + 128.0f);
            ((uint8_t *)f8.data)[i] = (b & 0x7f) == 0x7f ? 0x7e : b;
        }
        memcpy(f8.data, (const uint8_t[]){0x00, 0x80, 0x7e, 0xfe, 0x01, 0x81, 0x08, 0x88}, 8);   /* the edges */
        ath_tensor s8 = F(SHAPE(SM, SK), NULL);
        for (int64_t i = 0; i < SM * SK; i++)
            ath_store_f32(s8.data, ATH_DTYPE_F32, i, 0.001f + 0.01f * (rnd() + 1.0f));
        ath_tensor wb = B(SHAPE(M, K), NULL), qa = Z(ATH_DTYPE_Q8_0, SHAPE(M, K));
        ath_tensor qb = Z(ATH_DTYPE_Q8_0, SHAPE(M, K)), qc = Z(ATH_DTYPE_Q8_0, SHAPE(M, K));
        ATH_EXPECT_OK(ath_fp8_dequant_ref(&f8, &s8, blk, &wb));
        ATH_EXPECT_OK(ath_q8_0_quantize(&wb, &qa, &pool));
        ATH_EXPECT_OK(ath_q8_0_from_fp8(&f8, &s8, blk, &qb, NULL));
        ATH_EXPECT_OK(ath_q8_0_from_fp8(&f8, &s8, blk, &qc, &pool));
        ATH_EXPECT(same_bits(&qa, &qb) && same_bits(&qa, &qc));
        /* Q8_0's error: half a step of the f32 d, plus 127 times the f16
         * rounding of d (at most d 2^-11): within (1/2 + 127 2^-11) d */
        bool within = true;
        for (int64_t m = 0; m < M; m++)
            for (int64_t k = 0; k < K; k++) {
                const double d = ath_f16_to_f32((uint16_t)q8_scale_bits(&qa, m, k / 32));
                within = within && fabs(q8_0_at(&qa, m, k) - at(&wb, m * K + k)) <= (0.5 + 127 * 0x1p-11) * d * (1 + 1e-6);
            }
        ATH_EXPECT(within);
    }
    /* wrong arguments */
    ath_tensor bad = Z(ATH_DTYPE_Q8_0, SHAPE(2, 64));
    ATH_EXPECT_STATUS(ath_q8_0_quantize(&w, &bad, NULL), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_q8_0_quantize(&w, &w, NULL), ATH_ERR_TYPE);
    ath_tensor bad_scale = F(SHAPE(2, 2), NULL);
    ATH_EXPECT_STATUS(ath_fp8_dequant_ref(&w8, &bad_scale, 128, &dq), ATH_ERR_INVALID_ARG);
}

/* ---- Qwen4's ops (step 16) -------------------------------------------------------- */

/* Grouped RMSNorm = RMSNorm of each group with its slice of the weight; the
 * gated norm with a sigmoid gate by hand; SiLU = ath_rmsnorm_gated_ref. */
ATH_TEST(qwen4_norms)
{
    for (int c = 0; c < 2; c++) {
        const ath_dtype dt = c ? ATH_DTYPE_F32 : ATH_DTYPE_BF16;
        ath_tensor x = random_tensor(dt, 2, (const int64_t[]){5, 4 * 48});
        ath_tensor w = random_tensor(dt, 1, (const int64_t[]){4 * 48});
        ath_tensor r = mk(dt, 2, (const int64_t[]){5, 4 * 48}, NULL);
        ATH_EXPECT_OK(ath_rmsnorm_groups_ref(&x, &w, 4, 1.0f, 1e-6f, &r));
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
        ATH_EXPECT_STATUS(ath_rmsnorm_groups_ref(&x, &w, 5, 1.0f, 1e-6f, &r), ATH_ERR_INVALID_ARG);
        ath_tensor z = random_tensor(dt, 2, (const int64_t[]){5, 4 * 48}), s = mk(dt, 2, (const int64_t[]){5, 4 * 48}, NULL);
        ATH_EXPECT_OK(ath_rmsnorm_gated_act_ref(&x, &z, &w, ATH_ACT_SILU, 1e-6f, &r));
        ATH_EXPECT_OK(ath_rmsnorm_gated_ref(&x, &z, &w, 1e-6f, &s));
        ATH_EXPECT(same_bits(&r, &s));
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
 * pieces = at once; dilation 1 = ath_conv_ref. */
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
        ath_tensor sa = mk(dt, 2, (const int64_t[]){(K - 1) * d, C}, NULL), sp = mk(dt, 2, (const int64_t[]){(K - 1) * d, C}, NULL);
        memcpy(sa.data, s0.data, ath_tensor_nbytes(&s0));
        memcpy(sp.data, s0.data, ath_tensor_nbytes(&s0));
        ath_tensor oa = mk(dt, 2, (const int64_t[]){T, C}, NULL), op = mk(dt, 2, (const int64_t[]){T, C}, NULL);
        ATH_EXPECT_OK(ath_conv_dilated_ref(&xx, &ww, &sa, d, ATH_ACT_SILU, &oa));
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

/* The residual's elementwise ops on hand cases (with bf16 roundings). */
ATH_TEST(qwen4_hc_ops)
{
    /* act: silu(x / 4), 2 · sigmoid(x / 4) */
    ath_tensor x = F(SHAPE(3), VALS(4, -8, 0)), o = F(SHAPE(3), NULL);
    ATH_REQUIRE_OK(ath_act_scaled_ref(&x, ATH_ACT_SILU, 0.25f, 1.0f, &o));
    ATH_EXPECT_NEAR(at(&o, 0), 1.0 / (1.0 + exp(-1.0)), 1e-6);
    ATH_EXPECT_NEAR(at(&o, 1), -2.0 / (1.0 + exp(2.0)), 1e-6);
    ATH_REQUIRE_OK(ath_act_scaled_ref(&x, ATH_ACT_SIGMOID, 0.25f, 2.0f, &o));
    ATH_EXPECT_NEAR(at(&o, 2), 1.0, 0);
    ATH_EXPECT_NEAR(at(&o, 0), 2.0 / (1.0 + exp(-1.0)), 1e-6);
    ATH_REQUIRE_OK(ath_act_scaled_ref(&x, ATH_ACT_NONE, 0.5f, 3.0f, &o));
    ATH_EXPECT_NEAR(at(&o, 1), -12.0, 0);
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
    /* a negative dot: the gate is −√|s| */
    ath_tensor nq = F(SHAPE(1, 2), VALS(-2, -2));
    ATH_REQUIRE_OK(ath_ple_gate_ref(&pk, &nq, &pv, 1, &po));
    ATH_EXPECT_NEAR(at(&po, 0), 1.0 - sg, 1e-6);
}

/* The indexer on hand cases and against a full sort. */
ATH_TEST(qwen4_index_topk)
{
    /* scores relu(q · k) / √2 = 0.71, 1.41, 0, 1.41; the best 2 are groups 1 and 3 */
    ath_tensor iq = F(SHAPE(1, 2), VALS(1, 0)), ik = F(SHAPE(4, 2), VALS(1, 5, 2, 5, -1, 5, 2, 5));
    int32_t sel[4];
    int64_t ns = 0;
    float isc[8];
    ATH_REQUIRE_OK(ath_index_topk_ref(&iq, NULL, &ik, 4, 2, sel, &ns, isc));
    ATH_EXPECT(ns == 2 && sel[0] == 1 && sel[1] == 3);
    ATH_EXPECT_NEAR(isc[0], 1.0 / sqrt(2.0), 1e-6);
    ATH_REQUIRE_OK(ath_index_topk_ref(&iq, NULL, &ik, 4, 3, sel, &ns, isc));
    ATH_EXPECT(ns == 3 && sel[0] == 0 && sel[1] == 1 && sel[2] == 3);
    ATH_REQUIRE_OK(ath_index_topk_ref(&iq, NULL, &ik, 2, 3, sel, &ns, isc));   /* fewer groups than the budget: all */
    ATH_EXPECT(ns == 2 && sel[0] == 0 && sel[1] == 1);
    /* ties: the lowest ids among equals */
    ath_tensor tk = F(SHAPE(4, 2), VALS(1, 0, 1, 0, 1, 0, 1, 0));
    ATH_REQUIRE_OK(ath_index_topk_ref(&iq, NULL, &tk, 4, 2, sel, &ns, isc));
    ATH_EXPECT(ns == 2 && sel[0] == 0 && sel[1] == 1);
    /* two heads with weights 1 and −3 (step 19): 1 − 3 · 0, 1 − 3 · 1, 0 − 3 · 2; / √2 */
    ath_tensor hq = F(SHAPE(2, 2), VALS(1, 0, 0, 1)), hk = F(SHAPE(3, 2), VALS(1, -5, 1, 1, 0, 2));
    ath_tensor hw = F(SHAPE(2), VALS(1, -3));
    ATH_REQUIRE_OK(ath_index_topk_ref(&hq, &hw, &hk, 3, 2, sel, &ns, isc));
    ATH_EXPECT(ns == 2 && sel[0] == 0 && sel[1] == 1);
    ATH_EXPECT_NEAR(isc[2], -6.0 / sqrt(2.0), 1e-6);
    /* random: against a full sort */
    enum { RG = 300, RB = 37 };
    ath_tensor rq = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){4, 16});
    ath_tensor rk = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){RG, 16});
    int32_t rsel[RB];
    float rsc[2 * RG];
    ATH_REQUIRE_OK(ath_index_topk_ref(&rq, NULL, &rk, RG, RB, rsel, &ns, rsc));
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

/* The indexer's compressed keys: the groups completed by the call's tokens,
 * each the mean of its keys, normalized (ath_rmsnorm_ref), then rotated
 * (ath_rope_ref) at its first position; the other rows untouched. */
ATH_TEST(qwen4_ix_compress)
{
    enum { CAP = 16, D = 16, R = 4 };
    ath_tensor keys = random_tensor(ATH_DTYPE_BF16, 2, (const int64_t[]){CAP, D});
    ath_tensor w = random_tensor(ATH_DTYPE_BF16, 1, (const int64_t[]){D});
    ath_tensor comp = Z(ATH_DTYPE_BF16, SHAPE(CAP / R, D));
    ath_tensor pos = Z(ATH_DTYPE_I32, SHAPE(6));
    for (int i = 0; i < 6; i++)
        ((int32_t *)pos.data)[i] = 2 + i;                 /* 2..7: completes groups 0 and 1 */
    for (int64_t i = 0; i < CAP / R * D; i++)
        ath_store_f32(comp.data, ATH_DTYPE_BF16, i, 7.0f);   /* a sentinel */
    const float eps = 1e-6f, theta = 10000.0f;
    ATH_REQUIRE_OK(ath_ix_compress_ref(&keys, &pos, R, &w, 1.0f, eps, 8, theta, 1, &comp));
    bool same = true;
    for (int64_t g = 0; g < 2; g++) {
        ath_tensor m = Z(ATH_DTYPE_BF16, SHAPE(1, D)), n = Z(ATH_DTYPE_BF16, SHAPE(1, D));
        ath_tensor n3, r3 = Z(ATH_DTYPE_BF16, SHAPE(1, 1, D)), p1 = Z(ATH_DTYPE_I32, SHAPE(1));
        for (int64_t i = 0; i < D; i++) {
            float s = 0.0f;
            for (int64_t r = 0; r < R; r++)
                s += ath_load_f32(keys.data, ATH_DTYPE_BF16, (g * R + r) * D + i);
            ath_store_f32(m.data, ATH_DTYPE_BF16, i, s / (float)R);
        }
        ATH_REQUIRE_OK(ath_rmsnorm_ref(&m, &w, 1.0f, eps, &n));
        ATH_REQUIRE_OK(ath_tensor_reshape(&n, 3, (const int64_t[]){1, 1, D}, &n3));
        ((int32_t *)p1.data)[0] = (int32_t)(g * R + 1);
        ATH_REQUIRE_OK(ath_rope_ref(&n3, &p1, 8, theta, &r3));
        for (int64_t i = 0; i < D; i++)
            same = same && ath_load_f32(comp.data, ATH_DTYPE_BF16, g * D + i) == ath_load_f32(r3.data, ATH_DTYPE_BF16, i);
    }
    ATH_EXPECT(same);
    bool untouched = true;
    for (int64_t i = 2 * D; i < CAP / R * D; i++)
        untouched = untouched && ath_load_f32(comp.data, ATH_DTYPE_BF16, i) == 7.0f;
    ATH_EXPECT(untouched);
    /* arguments: odd rope_dim, comp of another dtype, a position past the cache */
    ATH_EXPECT_EQ_INT(ath_ix_compress_ref(&keys, &pos, R, &w, 1.0f, eps, 7, theta, 0, &comp), ATH_ERR_INVALID_ARG);
    ath_tensor cf = Z(ATH_DTYPE_F32, SHAPE(CAP / R, D));
    ATH_EXPECT_EQ_INT(ath_ix_compress_ref(&keys, &pos, R, &w, 1.0f, eps, 8, theta, 0, &cf), ATH_ERR_INVALID_ARG);
    ((int32_t *)pos.data)[5] = CAP + 3;
    ATH_EXPECT_EQ_INT(ath_ix_compress_ref(&keys, &pos, R, &w, 1.0f, eps, 8, theta, 0, &comp), ATH_ERR_RANGE);
}

/* ---- MoE (step 12) -------------------------------------------------------------- */

ATH_TEST(moe_route_hand)
{
    /* 2 tokens, 5 experts, top 2. Token 0: probabilities ∝ e^l; the two
     * largest are experts 3 and 1; token 1 has a tie between 0 and 4 (the
     * lower index wins the second place). */
    ath_tensor logits = F(SHAPE(2, 5), VALS(0.0f, 2.0f, -1.0f, 3.0f, 0.5f,  1.0f, 0.0f, 2.0f, 0.0f, 1.0f));
    ath_tensor ids = Z(ATH_DTYPE_I32, SHAPE(2, 2)), w = F(SHAPE(2, 2), NULL);
    ATH_REQUIRE_OK(ath_moe_route_ref(&logits, &ids, &w));
    const int32_t *id = ids.data;
    ATH_EXPECT(id[0] == 1 && id[1] == 3);                 /* sorted by index */
    const double e1 = exp(2.0), e3 = exp(3.0);
    ATH_EXPECT(fabs(at(&w, 0) - e1 / (e1 + e3)) < 1e-6 && fabs(at(&w, 1) - e3 / (e1 + e3)) < 1e-6);
    ATH_EXPECT(id[2] == 0 && id[3] == 2);                 /* 2 first, then 0 over 4 */
    ATH_EXPECT(fabs(at(&w, 2) + at(&w, 3) - 1.0f) < 1e-6);
    ath_tensor bad = Z(ATH_DTYPE_I32, SHAPE(2, 6));
    ATH_EXPECT_STATUS(ath_moe_route_ref(&logits, &bad, &w), ATH_ERR_INVALID_ARG);
}

ATH_TEST(moe_expert_and_combine)
{
    /* one expert against its definition in double: h = silu(g) · u */
    const int64_t T = 3, H = 64, I = 32;
    ath_tensor x = random_tensor(ATH_DTYPE_F32, 2, (const int64_t[]){T, H});
    ath_tensor g = random_q8_0(I, H), u = random_q8_0(I, H), d = random_q8_0(H, I);
    ath_tensor y = mk(ATH_DTYPE_F32, 2, (const int64_t[]){T, H}, NULL);
    ATH_REQUIRE_OK(ath_moe_expert_ref(&x, &g, &u, &d, &y));
    double worst = 0;
    for (int64_t t = 0; t < T; t++) {
        double hd[32];
        for (int64_t i = 0; i < I; i++) {
            double gs = 0, us = 0;
            for (int64_t k = 0; k < H; k++) {
                gs += q8_0_at(&g, i, k) * at(&x, t * H + k);
                us += q8_0_at(&u, i, k) * at(&x, t * H + k);
            }
            hd[i] = gs / (1.0 + exp(-gs)) * us;
        }
        for (int64_t r = 0; r < H; r++) {
            double ys = 0, mag = 0;
            for (int64_t i = 0; i < I; i++) {
                ys += q8_0_at(&d, r, i) * hd[i];
                mag += fabs(q8_0_at(&d, r, i) * hd[i]);
            }
            const double err = fabs(at(&y, t * H + r) - ys) / (mag + 1e-30);
            worst = err > worst ? err : worst;
        }
    }
    ATH_EXPECT(worst < 1e-5);
    printf("  moe expert: worst error %.2e of sum|terms| against double\n", worst);

    /* combine: the routed sum by fused multiply-adds, then the shared term */
    ath_tensor yk = F(SHAPE(1, 2, 2), VALS(1.0f, 2.0f, 3.0f, 4.0f));
    ath_tensor wk = F(SHAPE(1, 2), VALS(0.25f, 0.75f));
    ath_tensor ys = F(SHAPE(1, 2), VALS(8.0f, -8.0f)), sg = F(SHAPE(1, 1), VALS(0.0f));
    ath_tensor out = F(SHAPE(1, 2), NULL);
    ATH_REQUIRE_OK(ath_moe_combine_ref(&yk, &wk, &ys, &sg, &out));
    ATH_EXPECT(at(&out, 0) == 0.25f + 2.25f + 4.0f && at(&out, 1) == 0.5f + 3.0f - 4.0f);
    ATH_REQUIRE_OK(ath_moe_combine_ref(&yk, &wk, NULL, NULL, &out));
    ATH_EXPECT(at(&out, 0) == 2.5f && at(&out, 1) == 3.5f);
    ATH_EXPECT_STATUS(ath_moe_combine_ref(&yk, &wk, &ys, NULL, &out), ATH_ERR_INVALID_ARG);
}

/* The CPU's experts (step 12): Q8_0 regrouped into Q8_0_R16 keeps every
 * value; ath_moe_experts_cpu gives ath_moe_expert_ref's bits with AVX-512
 * and with the one-lane path, leaves the experts marked on the device
 * alone, and counts every choice. */
ATH_TEST(moe_experts_cpu)
{
    const int64_t T = 3, H = 512, I = 1024, E = 6, K = 2;
    ath_tensor g[6], u[6], d[6], gr[6], ur[6], dr[6];
    const void *tab[18];
    uint8_t on_dev[6] = {0, 1, 0, 0, 1, 0};
    uint32_t uses[6] = {0};
    for (int e = 0; e < E; e++) {
        g[e] = random_q8_0(I, H), u[e] = random_q8_0(I, H), d[e] = random_q8_0(H, I);
        gr[e] = mk(ATH_DTYPE_Q8_0_R16, 2, (const int64_t[]){I, H}, NULL);
        ur[e] = mk(ATH_DTYPE_Q8_0_R16, 2, (const int64_t[]){I, H}, NULL);
        dr[e] = mk(ATH_DTYPE_Q8_0_R16, 2, (const int64_t[]){H, I}, NULL);
        ATH_REQUIRE_OK(ath_q8_0_repack(&g[e], &gr[e]));
        ATH_REQUIRE_OK(ath_q8_0_repack(&u[e], &ur[e]));
        ATH_REQUIRE_OK(ath_q8_0_repack(&d[e], &dr[e]));
        tab[e] = gr[e].data, tab[E + e] = ur[e].data, tab[2 * E + e] = dr[e].data;
    }
    /* the regrouped layout holds the same values */
    const uint8_t *q = g[2].data, *r = gr[2].data;
    ATH_EXPECT(r[2 * 5] == q[5 * 34] && r[2 * 5 + 1] == q[5 * 34 + 1] && r[32 + 16 * 7 + 5] == q[5 * 34 + 2 + 7]);
    ATH_EXPECT(r[544 + 32 + 16 * 31 + 15] == q[(16 + 15) * 34 + 2 + 31]);

    const ath_moe_experts ex = {.n_experts = E, .inter = I, .hidden = H, .dev_dtype = ATH_DTYPE_Q8_0,
                                .host_dtype = ATH_DTYPE_Q8_0_R16, .host_tab = tab, .on_dev = on_dev, .uses = uses};
    static const int32_t idv[6] = {0, 3, 1, 5, 2, 4};
    ath_tensor ids = mk(ATH_DTYPE_I32, 2, (const int64_t[]){T, K}, NULL);
    memcpy(ids.data, idv, sizeof idv);
    for (int pass = 0; pass < 4; pass++) {
        const ath_dtype dt = pass & 1 ? ATH_DTYPE_F32 : ATH_DTYPE_BF16;
        if (pass >= 2)
            setenv("ATH_CPU_NO_AVX512", "1", 1);
        ath_tensor x = random_tensor(dt, 2, (const int64_t[]){T, H});
        ath_tensor y = mk(dt, 3, (const int64_t[]){T, K, H}, NULL);
        memset(y.data, 0xff, ath_tensor_nbytes(&y));
        ATH_REQUIRE_OK(ath_moe_experts_cpu(&x, &ids, &ex, &y, &pool, &arena));
        int bad = 0, kept = 0;
        for (int64_t t = 0; t < T; t++)
            for (int64_t c = 0; c < K; c++) {
                const int e = idv[t * K + c];
                const size_t row = (size_t)H * ath_dtype_size(dt);
                const uint8_t *cell = (const uint8_t *)y.data + (size_t)(t * K + c) * row;
                if (on_dev[e]) {
                    for (size_t b = 0; b < row; b++)
                        kept += cell[b] == 0xff;
                    continue;
                }
                ath_tensor xr = rows(&x, t, 1), want = mk(dt, 2, (const int64_t[]){1, H}, NULL);
                ATH_REQUIRE_OK(ath_moe_expert_ref(&xr, &g[e], &u[e], &d[e], &want));
                bad += memcmp(cell, want.data, row) != 0;
            }
        ATH_EXPECT(bad == 0);
        ATH_EXPECT(kept == 2 * (int)(H * ath_dtype_size(dt)));
    }
    unsetenv("ATH_CPU_NO_AVX512");
    ATH_EXPECT(uses[0] == 4 && uses[3] == 4 && uses[1] == 4 && uses[4] == 4);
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
    ATH_REQUIRE_OK(ath_attn_ref(&q, &k, &v, NULL, 1.0f, &out));
    ATH_EXPECT_NEAR(at(&out, 0), 1.0, 1e-6);
    ATH_EXPECT_NEAR(at(&out, 1), 1.5, 1e-6);
    ATH_EXPECT_NEAR(at(&out, 2), 3.0, 1e-6);

    /* Grouped heads: query heads 0, 1 read KV head 0, heads 2, 3 read KV head 1. */
    ath_tensor q4 = random_tensor(ATH_DTYPE_F32, 3, (int64_t[]){1, 4, 2});
    ath_tensor k2 = random_tensor(ATH_DTYPE_F32, 3, (int64_t[]){1, 2, 2});
    ath_tensor v2 = F(SHAPE(1, 2, 1), VALS(10, 20));
    ath_tensor o4 = F(SHAPE(1, 4, 1), NULL);
    ATH_REQUIRE_OK(ath_attn_ref(&q4, &k2, &v2, NULL, 1.0f, &o4));
    ATH_EXPECT(at(&o4, 0) == 10.0f && at(&o4, 1) == 10.0f && at(&o4, 2) == 20.0f && at(&o4, 3) == 20.0f);

    /* A large score selects its value. */
    ath_tensor qs = F(SHAPE(1, 1, 2), VALS(1, 0));
    ath_tensor ks = F(SHAPE(2, 1, 2), VALS(0, 1, 50, 0));
    ath_tensor vs = F(SHAPE(2, 1, 2), VALS(1, 2, 3, 4));
    ath_tensor os = F(SHAPE(1, 1, 2), NULL);
    ATH_REQUIRE_OK(ath_attn_ref(&qs, &ks, &vs, NULL, 1.0f, &os));
    ATH_EXPECT_NEAR(at(&os, 0), 3.0, 1e-6);
    ATH_EXPECT_NEAR(at(&os, 1), 4.0, 1e-6);

    ath_tensor q3 = F(SHAPE(1, 3, 2), NULL), o3 = F(SHAPE(1, 3, 1), NULL);
    ATH_EXPECT_STATUS(ath_attn_ref(&q3, &k2, &v2, NULL, 1.0f, &o3), ATH_ERR_INVALID_ARG);   /* 3 % 2 */
    ath_tensor qlong = F(SHAPE(2, 4, 2), NULL), olong = F(SHAPE(2, 4, 1), NULL);
    ATH_EXPECT_STATUS(ath_attn_ref(&qlong, &k2, &v2, NULL, 1.0f, &olong), ATH_ERR_INVALID_ARG);  /* S < T */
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
    ATH_REQUIRE_OK(ath_attn_ref(&q, &k, &v, NULL, 0.35f, &full));
    ath_tensor qlast = rows(&q, S - 1, 1);
    ATH_REQUIRE_OK(ath_attn_ref(&qlast, &k, &v, NULL, 0.35f, &one));
    ath_tensor flast = rows(&full, S - 1, 1);
    ATH_EXPECT(same_bits(&flast, &one));
    /* And a query never sees later keys: changing the last key leaves the
     * first S - 1 outputs unchanged. */
    ath_tensor full2 = B(SHAPE(S, nh, d), NULL);
    ath_store_f32(k.data, k.dtype, (S - 1) * nkv * d, 9.0f);
    ATH_REQUIRE_OK(ath_attn_ref(&q, &k, &v, NULL, 0.35f, &full2));
    {
        /* positions (step 9): the same queries over a longer cache, whose
         * other rows are never read, give the same bits */
        const int64_t T = q.shape[0], S2 = S + 5;
        ath_tensor kbig = mk(k.dtype, 3, (int64_t[]){S2, nkv, d}, NULL);
        ath_tensor vbig = mk(v.dtype, 3, (int64_t[]){S2, nkv, d}, NULL);
        memcpy(kbig.data, k.data, ath_tensor_nbytes(&k));
        memcpy(vbig.data, v.data, ath_tensor_nbytes(&v));
        for (int64_t i = ath_tensor_numel(&k); i < ath_tensor_numel(&kbig); i++) {
            ath_store_f32(kbig.data, kbig.dtype, i, 1e30f);
            ath_store_f32(vbig.data, vbig.dtype, i, 1e30f);
        }
        int32_t pv[16];
        for (int64_t t = 0; t < T; t++)
            pv[t] = (int32_t)(S - T + t);
        ath_tensor pos = ids_tensor(T, pv), withpos = B(SHAPE(S, nh, d), NULL);
        ATH_REQUIRE_OK(ath_attn_ref(&q, &kbig, &vbig, &pos, 0.35f, &withpos));
        ATH_EXPECT(same_bits(&withpos, &full2));
        ((int32_t *)pos.data)[0] = (int32_t)S2;
        ATH_EXPECT_STATUS(ath_attn_ref(&q, &kbig, &vbig, &pos, 0.35f, &withpos), ATH_ERR_RANGE);
        ath_tensor pos2 = ids_tensor(2, pv);
        ATH_EXPECT_STATUS(ath_attn_ref(&q, &kbig, &vbig, &pos2, 0.35f, &withpos), ATH_ERR_INVALID_ARG);
    }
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

ATH_TEST(gdn_gates_hand)
{
    ath_tensor a = F(SHAPE(2, 2), VALS(0, 30, 0, -30)), b = F(SHAPE(2, 2), VALS(0, 2, -2, 0));
    ath_tensor a_log = F(SHAPE(2), VALS(0, logf(2.0f))), dt = F(SHAPE(2), VALS(0, 0));
    ath_tensor g = F(SHAPE(2, 2), NULL), beta = F(SHAPE(2, 2), NULL);
    ATH_REQUIRE_OK(ath_gdn_gates_ref(&a, &b, &a_log, false, &dt, &g, &beta));
    ATH_EXPECT_NEAR(at(&g, 0), -log(2.0), 1e-7);                      /* −1 · softplus(0)      */
    ATH_EXPECT_NEAR(at(&g, 1), -60.0, 1e-5);                          /* above the threshold   */
    ATH_EXPECT_NEAR(at(&g, 3), -2 * log1p(exp(-30.0)), 1e-18);        /* tiny, not zero        */
    ATH_EXPECT(at(&g, 3) < 0.0f);
    ATH_EXPECT(at(&beta, 0) == 0.5f);
    ATH_EXPECT_NEAR(at(&beta, 1), 1 / (1 + exp(-2.0)), 1e-7);
    ATH_EXPECT_NEAR(at(&beta, 2), 1 / (1 + exp(2.0)), 1e-7);
}

ATH_TEST(gdn_hand)
{
    /* One head, dk = dv = 2. From the zero state with beta 1 and no decay,
     * one step writes S = k vᵀ and reads out = v (k · q). */
    ath_tensor q = F(SHAPE(1, 1, 2), VALS(0.6f, 0.8f)), k = F(SHAPE(1, 1, 2), VALS(1, 0));
    ath_tensor v = F(SHAPE(1, 1, 2), VALS(3, 5));
    ath_tensor g = F(SHAPE(1, 1), VALS(0)), one = F(SHAPE(1, 1), VALS(1));
    ath_tensor S = F(SHAPE(1, 2, 2), NULL), out = F(SHAPE(1, 1, 2), NULL);
    ATH_REQUIRE_OK(ath_gdn_ref(&q, &k, &v, &g, &one, 1.0f, 0.0f, false, &S, &out));
    ATH_EXPECT_NEAR(at(&out, 0), 1.8, 1e-6);
    ATH_EXPECT_NEAR(at(&out, 1), 3.0, 1e-6);
    ATH_EXPECT(at(&S, 0) == 3.0f && at(&S, 1) == 5.0f && at(&S, 2) == 0.0f && at(&S, 3) == 0.0f);

    /* The delta rule replaces what the key stored: a second write along the
     * same key leaves S = k v2ᵀ; the query scale multiplies the read. */
    ath_tensor v2 = F(SHAPE(1, 1, 2), VALS(-1, 2));
    ATH_REQUIRE_OK(ath_gdn_ref(&q, &k, &v2, &g, &one, 0.5f, 0.0f, false, &S, &out));
    ATH_EXPECT(at(&S, 0) == -1.0f && at(&S, 1) == 2.0f);
    ATH_EXPECT_NEAR(at(&out, 0), -0.3, 1e-6);
    ATH_EXPECT_NEAR(at(&out, 1), 0.6, 1e-6);

    /* beta 0 writes nothing; g = log(1/2) halves the state. */
    ath_tensor half = F(SHAPE(1, 1), VALS(logf(0.5f))), zero = F(SHAPE(1, 1), VALS(0));
    ATH_REQUIRE_OK(ath_gdn_ref(&q, &k, &v, &half, &zero, 1.0f, 0.0f, false, &S, &out));
    ATH_EXPECT_NEAR(at(&S, 0), -0.5, 1e-7);
    ATH_EXPECT_NEAR(at(&S, 1), 1.0, 1e-7);

    ath_tensor Sb = B(SHAPE(1, 2, 2), NULL);
    ATH_EXPECT_STATUS(ath_gdn_ref(&q, &k, &v, &g, &one, 1.0f, 0.0f, false, &Sb, &out), ATH_ERR_TYPE);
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
    ATH_REQUIRE_OK(ath_gdn_ref(&q, &k, &v, &g, &beta, 0.5f, 1e-6f, false, &S, &out));

    ath_tensor qr = F(SHAPE(T, nv, dk), NULL), kr = F(SHAPE(T, nv, dk), NULL);
    for (int64_t t = 0; t < T; t++)
        for (int64_t h = 0; h < nv; h++)
            for (int64_t i = 0; i < dk; i++) {
                ath_store_f32(qr.data, qr.dtype, (t * nv + h) * dk + i, at(&q, (t * nk + h / 2) * dk + i));
                ath_store_f32(kr.data, kr.dtype, (t * nv + h) * dk + i, at(&k, (t * nk + h / 2) * dk + i));
            }
    ath_tensor S2 = F(SHAPE(nv, dk, dv), NULL), out2 = B(SHAPE(T, nv, dv), NULL);
    ATH_REQUIRE_OK(ath_gdn_ref(&qr, &kr, &v, &g, &beta, 0.5f, 1e-6f, false, &S2, &out2));
    ATH_EXPECT(same_bits(&out, &out2));
    ATH_EXPECT(same_bits(&S, &S2));

    ath_tensor S3 = F(SHAPE(nv, dk, dv), NULL), out3 = B(SHAPE(T, nv, dv), NULL);
    for (int64_t t = 0; t < T; t++) {
        ath_tensor qt = rows(&q, t, 1), kt = rows(&k, t, 1), vt = rows(&v, t, 1);
        ath_tensor gt = rows(&g, t, 1), bt = rows(&beta, t, 1), ot = rows(&out3, t, 1);
        ATH_REQUIRE_OK(ath_gdn_ref(&qt, &kt, &vt, &gt, &bt, 0.5f, 1e-6f, false, &S3, &ot));
    }
    ATH_EXPECT(same_bits(&out, &out3));
    ATH_EXPECT(same_bits(&S, &S3));
}

/* Three updates per token (step 19) are three steps of the plain rule of
 * which only the first decays and only the last is read, bit for bit. */
ATH_TEST(gdn_several_updates)
{
    enum { T = 5, J = 3, NK = 2, NV = 4, DK = 4, DV = 3 };
    ath_tensor q = random_tensor(ATH_DTYPE_BF16, 3, (int64_t[]){T, NK, DK});
    ath_tensor k = random_tensor(ATH_DTYPE_BF16, 3, (int64_t[]){T, NK * J, DK});
    ath_tensor v = random_tensor(ATH_DTYPE_BF16, 3, (int64_t[]){T, NV * J, DV});
    ath_tensor g = random_tensor(ATH_DTYPE_F32, 2, (int64_t[]){T, NV});
    ath_tensor b = random_tensor(ATH_DTYPE_BF16, 2, (int64_t[]){T, NV * J});
    ath_tensor q1 = B(SHAPE(T * J, NK, DK), NULL), k1 = B(SHAPE(T * J, NK, DK), NULL);
    ath_tensor v1 = B(SHAPE(T * J, NV, DV), NULL), g1 = F(SHAPE(T * J, NV), NULL), b1 = B(SHAPE(T * J, NV), NULL);
#define PUT(dst, i, src, e) ath_store_f32((dst).data, (dst).dtype, i, at(&(src), e))
    for (int64_t t = 0; t < T; t++)
        for (int64_t j = 0; j < J; j++) {
            const int64_t s = t * J + j;
            for (int64_t h = 0; h < NK; h++)
                for (int64_t i = 0; i < DK; i++) {
                    PUT(q1, (s * NK + h) * DK + i, q, (t * NK + h) * DK + i);
                    PUT(k1, (s * NK + h) * DK + i, k, (t * NK * J + h * J + j) * DK + i);
                }
            for (int64_t h = 0; h < NV; h++) {
                for (int64_t i = 0; i < DV; i++)
                    PUT(v1, (s * NV + h) * DV + i, v, (t * NV * J + h * J + j) * DV + i);
                if (j == 0)
                    PUT(g1, s * NV + h, g, t * NV + h);
                PUT(b1, s * NV + h, b, (t * NV + h) * J + j);
            }
        }
#undef PUT
    ath_tensor S = F(SHAPE(NV, DK, DV), NULL), S1 = F(SHAPE(NV, DK, DV), NULL);
    ath_tensor o = F(SHAPE(T, NV, DV), NULL), o1 = F(SHAPE(T * J, NV, DV), NULL);
    ATH_REQUIRE_OK(ath_gdn_ref(&q, &k, &v, &g, &b, 0.5f, 1e-6f, false, &S, &o));
    ATH_REQUIRE_OK(ath_gdn_ref(&q1, &k1, &v1, &g1, &b1, 0.5f, 1e-6f, false, &S1, &o1));
    ATH_EXPECT(same_bits(&S, &S1));
    for (int64_t t = 0; t < T; t++) {
        ath_tensor a = rows(&o, t, 1), c = rows(&o1, t * J + J - 1, 1);
        ATH_EXPECT(same_bits(&a, &c));
    }
    ath_tensor bad = random_tensor(ATH_DTYPE_BF16, 2, (int64_t[]){T, NV});
    ATH_EXPECT_STATUS(ath_gdn_ref(&q, &k, &v, &g, &bad, 0.5f, 1e-6f, false, &S, &o), ATH_ERR_INVALID_ARG);
}

/* ---- the small ops of Mistral 5's blocks (step 19) ------------------------------ */

ATH_TEST(wide_ops)
{
    /* e4m3: 448 fixes the scale at 1; between 16 and 32 the step is 2, ties to
     * even; under 2^-6 it is 2^-9. A block of 449 has scale 2. */
    ath_tensor x = F(SHAPE(3, 32), NULL), o = B(SHAPE(3, 32), NULL);
    float *p = x.data;
    p[0] = 448, p[1] = 17, p[2] = -19, p[3] = 18.9f, p[4] = 0.0029296875f, p[5] = 0.001f;
    p[64] = -449, p[65] = 17;
    ATH_REQUIRE_OK(ath_e4m3_quant_ref(&x, 32, &o));
    ATH_EXPECT(at(&o, 0) == 448 && at(&o, 1) == 16 && at(&o, 2) == -20 && at(&o, 3) == 18);
    ATH_EXPECT(at(&o, 4) == 0.00390625f && at(&o, 5) == 0.001953125f && at(&o, 6) == 0);   /* 1.5 and 0.512 steps */
    ATH_EXPECT(at(&o, 32) == 0);                                         /* a block of zeros */
    ATH_EXPECT(at(&o, 64) == -448 && at(&o, 65) == 16);
    ath_tensor again = B(SHAPE(3, 32), NULL);
    ATH_REQUIRE_OK(ath_e4m3_quant_ref(&o, 32, &again));                 /* on the grid: unchanged */
    ATH_EXPECT(same_bits(&o, &again));
    ATH_EXPECT_STATUS(ath_e4m3_quant_ref(&x, 128, &o), ATH_ERR_INVALID_ARG);

    /* read: gates 1/2, 1, 0 over three streams of 2 */
    ath_tensor s = F(SHAPE(1, 6), VALS(2, 4, 10, 20, 100, 200)), l = F(SHAPE(3), VALS(0, 40, -200));
    ath_tensor h = F(SHAPE(1, 2), NULL);
    ATH_REQUIRE_OK(ath_wide_read_ref(&s, &l, &h));
    ATH_EXPECT(at(&h, 0) == 11 && at(&h, 1) == 22);
    /* write: 2 sigmoid(0) = 1, 2, 0; retention 1 − 0.5 · sigmoid(−r): 0.75, 1, 0.5 */
    ath_tensor u = F(SHAPE(1, 2), VALS(1, 2)), v = F(SHAPE(1, 2), VALS(3, 4)), r = F(SHAPE(3), VALS(0, 200, -200));
    ATH_REQUIRE_OK(ath_wide_write_ref(&u, &v, &l, &r, 0.5f, &s));
    ATH_EXPECT(at(&s, 0) == 5.5f && at(&s, 1) == 9 && at(&s, 2) == 18 && at(&s, 3) == 32 && at(&s, 4) == 50 &&
               at(&s, 5) == 100);
    ATH_REQUIRE_OK(ath_wide_write_ref(&u, NULL, &l, &r, 0.5f, &s));
    ATH_EXPECT(at(&s, 0) == 0.75f * 5.5f + 1);
    ATH_EXPECT_STATUS(ath_wide_read_ref(&s, &u, &h), ATH_ERR_INVALID_ARG);

    /* LayerNorm: 1, 3 → −1, 1, then · w + b */
    ath_tensor lx = F(SHAPE(1, 2), VALS(1, 3)), w = F(SHAPE(2), VALS(2, 5)), b = F(SHAPE(2), VALS(10, 20));
    ATH_REQUIRE_OK(ath_layernorm_ref(&lx, &w, &b, 0.0f, &h));
    ATH_EXPECT(at(&h, 0) == 8 && at(&h, 1) == 25);
    ATH_REQUIRE_OK(ath_layernorm_ref(&lx, &w, &b, 3.0f, &h));           /* 1 / √(1 + 3) */
    ATH_EXPECT(at(&h, 0) == 9 && at(&h, 1) == 22.5f);

    /* the router: scores 0.5, 0.88, 0.5, 0.27; the bias lifts expert 3 over
     * the others, the tie of 0 and 2 goes to 0; the weights ignore the bias */
    ath_tensor rl = F(SHAPE(1, 4), VALS(0, 2, 0, -1)), rb = F(SHAPE(4), VALS(0, 0, 0, 1)), rw = F(SHAPE(1, 3), NULL);
    ath_tensor id = mk(ATH_DTYPE_I32, 2, (int64_t[]){1, 3}, NULL);
    ATH_REQUIRE_OK(ath_moe_route_sigmoid_ref(&rl, &rb, 3.16f, &id, &rw));
    const int32_t *e = id.data;
    ATH_EXPECT(e[0] == 0 && e[1] == 1 && e[2] == 3);
    const double p1 = 1 / (1 + exp(-2.0)), p3 = 1 / (1 + exp(1.0)), ps = 0.5 + p1 + p3;
    ATH_EXPECT_NEAR(at(&rw, 0), 3.16 * 0.5 / ps, 1e-6);
    ATH_EXPECT_NEAR(at(&rw, 1), 3.16 * p1 / ps, 1e-6);
    ATH_EXPECT_NEAR(at(&rw, 2), 3.16 * p3 / ps, 1e-6);

    /* the FFNs' activation */
    ath_tensor ax = F(SHAPE(3), VALS(-3, 2, 1000)), ao = F(SHAPE(3), NULL);
    ATH_REQUIRE_OK(ath_act_scaled_ref(&ax, ATH_ACT_RELU2, 1.0f, 1.0f, &ao));
    ATH_EXPECT(at(&ao, 0) == 0 && at(&ao, 2) == 256);
    ATH_EXPECT_NEAR(at(&ao, 1), pow(16 * tanh(2 / 16.0), 2), 2e-6);
}

/* ---- scatter (step 9) ---------------------------------------------------- */

ATH_TEST(scatter_rows)
{
    ath_tensor src = F(SHAPE(2, 3), ((float[]){1, 2, 3, 4, 5, 6}));
    ath_tensor dst = F(SHAPE(4, 3), ((float[]){0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
    ath_tensor idx = ids_tensor(2, (int32_t[]){3, 1});
    ATH_REQUIRE_OK(ath_scatter_rows_ref(&src, &idx, &dst));
    static const float want[] = {0, 0, 0, 4, 5, 6, 0, 0, 0, 1, 2, 3};
    for (int i = 0; i < 12; i++)
        ATH_EXPECT(at(&dst, i) == want[i]);
    ath_tensor bad_idx = ids_tensor(2, (int32_t[]){4, 0});
    ATH_EXPECT_STATUS(ath_scatter_rows_ref(&src, &bad_idx, &dst), ATH_ERR_RANGE);
    ath_tensor narrow = F(SHAPE(4, 2), NULL), other = B(SHAPE(4, 3), NULL);
    ATH_EXPECT_STATUS(ath_scatter_rows_ref(&src, &idx, &narrow), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_scatter_rows_ref(&src, &idx, &other), ATH_ERR_TYPE);
}

/* ---- the int8 KV cache (step 14) ------------------------------------------- */

/* Stored groups (g values of a row, a scale each; g = 16 is the whole row):
 * scale max|x| / 127, each value within half a scale step of x, a zero
 * group all zero; read back as q · s in the output's dtype; and attention
 * over the int8 cache equals attention over the cache it reads back as, bit
 * for bit, with the keys and the values in groups of different sizes. */
ATH_TEST(kv_q8)
{
    enum { S = 40, NKV = 2, D = 16, T = 3, NH = 4 };
    static const int64_t groups[] = {16, 8, 4};
    for (int a = 0; a < 2; a++)
        for (int gi = 0; gi < 3; gi++) {
            const ath_dtype act = a ? ATH_DTYPE_F32 : ATH_DTYPE_BF16;
            const int64_t G = groups[gi], NB = D / G, gv = groups[(gi + 1) % 3];
            ath_tensor x = random_tensor(act, 3, (int64_t[]){S, NKV, D});
            for (int64_t i = 0; i < G; i++)
                ath_store_f32(x.data, act, (5 * NKV + 1) * D + i, 0.0f);   /* group (5, 1, 0): zero */
            int32_t pv[S];
            for (int i = 0; i < S; i++)
                pv[i] = S - 1 - i;                                         /* stored in reverse order */
            ath_tensor pos = ids_tensor(S, pv);
            ath_tensor kc = Z(ATH_DTYPE_I8, SHAPE(S, NKV, D)), ks = Z(ATH_DTYPE_F32, SHAPE(S, NKV, NB));
            ATH_REQUIRE_OK(ath_kv_store_ref(&x, &pos, &kc, &ks));
            ath_tensor back = Z(act, SHAPE(S, NKV, D));
            ATH_REQUIRE_OK(ath_kv_load_ref(&kc, &ks, &back));
            int bad = 0;
            for (int64_t t = 0; t < S; t++)
                for (int64_t b = 0; b < NKV * NB; b++) {   /* the groups of token t */
                    const int64_t grp = (int64_t)pv[t] * NKV * NB + b, xb = (t * NKV * NB + b) * G;
                    float amax = 0;
                    for (int64_t i = 0; i < G; i++)
                        amax = fmaxf(amax, fabsf(at(&x, xb + i)));
                    const float sc = ((const float *)ks.data)[grp];
                    const int bad0 = bad;
                    bad += sc != amax / 127.0f;
                    for (int64_t i = 0; i < G; i++) {
                        const float xv = at(&x, xb + i);
                        const int8_t q = ((const int8_t *)kc.data)[grp * G + i];
                        /* half a step, and the rounding of x · (1 / s): two fp32 roundings
                         * of a number up to 127, under 3e-5 of a step */
                        const int far = fabsf(xv - (float)q * sc) > 0.5f * sc * (1 + 1e-4f);
                        const int wrong = at(&back, grp * G + i) != ath_round_to(act, (float)q * sc);
                        if ((far || wrong) && bad == bad0)
                            printf("    kv_q8 %s g %lld: group %lld element %lld: x %.9g q %d scale %.9g (max %.9g) "
                                   "back %.9g%s%s\n",
                                   a ? "f32" : "bf16", (long long)G, (long long)grp, (long long)i, xv, q, sc, amax,
                                   at(&back, grp * G + i), far ? " far" : "", wrong ? " wrong" : "");
                        bad += far + wrong;
                    }
                }
            ATH_EXPECT_EQ_INT(bad, 0);
            ATH_EXPECT(((const float *)ks.data)[((S - 1 - 5) * NKV + 1) * NB] == 0.0f);
            /* attention: the int8 cache against the cache it reads back as */
            ath_tensor v = random_tensor(act, 3, (int64_t[]){S, NKV, D});
            ath_tensor vc = Z(ATH_DTYPE_I8, SHAPE(S, NKV, D)), vs = Z(ATH_DTYPE_F32, SHAPE(S, NKV, D / gv));
            ATH_REQUIRE_OK(ath_kv_store_ref(&v, &pos, &vc, &vs));
            ath_tensor vback = Z(act, SHAPE(S, NKV, D));
            ATH_REQUIRE_OK(ath_kv_load_ref(&vc, &vs, &vback));
            ath_tensor q = random_tensor(act, 3, (int64_t[]){T, NH, D});
            ath_tensor qp = ids_tensor(T, (const int32_t[]){0, 17, S - 1});
            ath_tensor o1 = Z(act, SHAPE(T, NH, D)), o2 = Z(act, SHAPE(T, NH, D));
            ATH_REQUIRE_OK(ath_attn_ref(&q, &back, &vback, &qp, 0.25f, &o1));
            ATH_REQUIRE_OK(ath_attn_q8_ref(&q, &kc, &ks, &vc, &vs, &qp, 0.25f, &o2));
            ATH_EXPECT(same_bits(&o1, &o2));
            /* a smaller output reads the first rows */
            ath_tensor first = Z(act, SHAPE(7, NKV, D));
            ATH_REQUIRE_OK(ath_kv_load_ref(&kc, &ks, &first));
            ATH_EXPECT(memcmp(first.data, back.data, ath_tensor_nbytes(&first)) == 0);
        }
    /* argument checks: a float cache, a position outside it, a row of another
     * length, scales that do not divide the row, scales of two dimensions */
    ath_tensor x = random_tensor(ATH_DTYPE_F32, 3, (int64_t[]){1, 2, 8});
    ath_tensor kc = Z(ATH_DTYPE_I8, SHAPE(4, 2, 8)), ks = Z(ATH_DTYPE_F32, SHAPE(4, 2, 2));
    ath_tensor kf = Z(ATH_DTYPE_F32, SHAPE(4, 2, 8)), k7 = Z(ATH_DTYPE_I8, SHAPE(4, 2, 7));
    ath_tensor ks3 = Z(ATH_DTYPE_F32, SHAPE(4, 2, 3)), ks2 = Z(ATH_DTYPE_F32, SHAPE(4, 2));
    ath_tensor p4 = ids_tensor(1, (const int32_t[]){4}), p0 = ids_tensor(1, (const int32_t[]){0});
    ATH_EXPECT_STATUS(ath_kv_store_ref(&x, &p0, &kf, &ks), ATH_ERR_TYPE);
    ATH_EXPECT_STATUS(ath_kv_store_ref(&x, &p4, &kc, &ks), ATH_ERR_RANGE);
    ATH_EXPECT_STATUS(ath_kv_store_ref(&x, &p0, &k7, &ks), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_kv_store_ref(&x, &p0, &kc, &ks3), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_kv_store_ref(&x, &p0, &kc, &ks2), ATH_ERR_INVALID_ARG);
}

static const ath_test_case tests[] = {
    ATH_TEST_ENTRY(bf16_rounding),
    ATH_TEST_ENTRY(kv_q8),
    ATH_TEST_ENTRY(op_argument_checks),
    ATH_TEST_ENTRY(embed_rows),
    ATH_TEST_ENTRY(matmul_small),
    ATH_TEST_ENTRY(matmul_fast_same_bits),
    ATH_TEST_ENTRY(q8_0_f16_and_exp),
    ATH_TEST_ENTRY(matmul_q8_0),
    ATH_TEST_ENTRY(q8_0_quantize_and_fp8),
    ATH_TEST_ENTRY(qwen4_norms),
    ATH_TEST_ENTRY(qwen4_conv_dilated),
    ATH_TEST_ENTRY(qwen4_hc_ops),
    ATH_TEST_ENTRY(qwen4_index_topk),
    ATH_TEST_ENTRY(qwen4_ix_compress),
    ATH_TEST_ENTRY(moe_route_hand),
    ATH_TEST_ENTRY(moe_expert_and_combine),
    ATH_TEST_ENTRY(moe_experts_cpu),
    ATH_TEST_ENTRY(rmsnorm_hand),
    ATH_TEST_ENTRY(rmsnorm_gated_hand),
    ATH_TEST_ENTRY(l2norm_hand),
    ATH_TEST_ENTRY(rope_hand),
    ATH_TEST_ENTRY(act_hand),
    ATH_TEST_ENTRY(attn_hand),
    ATH_TEST_ENTRY(attn_decode_matches_prefill),
    ATH_TEST_ENTRY(conv_hand),
    ATH_TEST_ENTRY(conv_streaming),
    ATH_TEST_ENTRY(gdn_gates_hand),
    ATH_TEST_ENTRY(gdn_hand),
    ATH_TEST_ENTRY(gdn_heads_and_streaming),
    ATH_TEST_ENTRY(gdn_several_updates),
    ATH_TEST_ENTRY(wide_ops),
    ATH_TEST_ENTRY(scatter_rows),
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
