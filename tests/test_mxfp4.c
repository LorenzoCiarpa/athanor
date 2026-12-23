/* test_mxfp4.c: MXFP4 weights against e4m3 activations (step 19), the
 * experts of Mistral 5: the format, the quantization of the activations and
 * the canonical order of src/ops/mxfp4.h.
 *
 *   - the format and the activation against their definitions, written here
 *     a second time in double (log2, ceil, rint) and shared with nothing;
 *   - ath_matmul_ref within its error bound of the exact sum;
 *   - every other implementation, bit for bit against the reference: the
 *     one-lane path, AVX-512, the experts on the CPU, the GPU's kernels;
 *   - the prompt path on the tensor cores within a tolerance.
 */
#include "test.h"

#include "backend/backend.h"
#include "core/arena.h"
#include "ops/mxfp4.h"
#include "ops/ops.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static ath_arena arena;
static ath_pool  pool;

#define SHAPE(...) (int32_t)(sizeof((int64_t[]){__VA_ARGS__}) / sizeof(int64_t)), (const int64_t[]){__VA_ARGS__}

static ath_tensor mk(ath_dtype dt, int32_t ndim, const int64_t *shape)
{
    ath_tensor t;
    if (ath_tensor_init(&t, dt, ndim, shape, NULL, ATH_TIER_RAM) != ATH_OK)
        abort();
    t.data = ath_arena_zalloc(&arena, ath_tensor_nbytes(&t) + 64, 64);
    if (!t.data)
        abort();
    return t;
}

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd32(void)
{
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(rng >> 32);
}

static float rnd(float lo, float hi)
{
    return lo + (hi - lo) * (float)(rnd32() >> 8) / (float)(1 << 24);
}

/* A random matrix: every nibble, scales between 2^-12 and 2^-5, one block in
 * sixteen with scale byte 0. */
static ath_tensor rand_fp4(int64_t M, int64_t K)
{
    ath_tensor t = mk(ATH_DTYPE_MXFP4, SHAPE(M, K));
    uint8_t *p = t.data;
    for (int64_t i = 0; i < M * K / 2; i++)
        p[i] = (uint8_t)rnd32();
    for (int64_t i = 0; i < M * K / 32; i++)
        p[M * K / 2 + i] = rnd32() % 16 == 0 ? 0 : (uint8_t)(115 + rnd32() % 8);
    return t;
}

/* Activations as a model's: most near zero, blocks of very different
 * magnitudes, some blocks of zeros. */
static ath_tensor rand_x(ath_dtype dt, int64_t N, int64_t K)
{
    ath_tensor t = mk(dt, SHAPE(N, K));
    float mag = 1.0f;
    for (int64_t i = 0; i < N * K; i++) {
        if (i % 32 == 0)
            mag = rnd32() % 11 == 0 ? 0.0f : ldexpf(rnd(0.5f, 1.0f), (int)(rnd32() % 13) - 8);
        const float u = rnd(-1, 1);
        ath_store_f32(t.data, dt, i, u * u * u * mag);
    }
    return t;
}

static bool same(const ath_tensor *a, const ath_tensor *b)
{
    return ath_tensor_nbytes(a) == ath_tensor_nbytes(b) && memcmp(a->data, b->data, ath_tensor_nbytes(a)) == 0;
}

/* ---- the definitions, in double --------------------------------------------------- */

static double weight_at(const ath_tensor *w, int64_t m, int64_t k)
{
    static const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    const int64_t K = w->shape[1];
    const uint8_t *p = w->data, by = p[(m * K + k) / 2];
    const int nib = k % 2 ? by >> 4 : by & 15;
    const int e = p[w->shape[0] * K / 2 + (m * K + k) / 32];
    return e == 0 ? 0.0 : (nib & 8 ? -1 : 1) * mag[nib & 7] * ldexp(1.0, e - 127);
}

/* x quantized to e4m3 with its block's scale, by the contract's text. */
static double e4m3_of(double v)
{
    double a = fabs(v) > 448 ? 448 : fabs(v);
    if (a == 0)
        return 0;
    int e = ilogb(a);
    e = e < -6 ? -6 : e;                       /* the smallest normal is 2^-6 */
    const double ulp = ldexp(1.0, e - 3);
    return copysign(rint(a / ulp) * ulp, v);
}

static void quantize_row(const ath_tensor *x, int64_t r, int64_t K, double *q)
{
    for (int64_t b = 0; b < K; b += 32) {
        double a = 0;
        for (int i = 0; i < 32; i++)
            a = fmax(a, fabs((double)ath_load_f32(x->data, x->dtype, r * K + b + i)));
        const double s = a == 0 ? 0 : exp2(ceil(log2(a / 448)));
        for (int i = 0; i < 32; i++)
            q[b + i] = a == 0 ? 0 : e4m3_of(ath_load_f32(x->data, x->dtype, r * K + b + i) / s) * s;
    }
}

/* ---- the CPU ------------------------------------------------------------------------ */

ATH_TEST(mxfp4_format)
{
    ATH_EXPECT(ath_dtype_is_quant(ATH_DTYPE_MXFP4) && ath_dtype_block(ATH_DTYPE_MXFP4) == 32);
    ATH_EXPECT_EQ_U64(ath_dtype_bytes(ATH_DTYPE_MXFP4, 4096 * 768), 1671168);
    ATH_EXPECT_STR_EQ(ath_dtype_name(ATH_DTYPE_MXFP4), "mxfp4");
    ath_tensor t = mk(ATH_DTYPE_MXFP4, SHAPE(4, 64)), v;
    ATH_EXPECT_STATUS(ath_tensor_slice(&t, 0, 1, 2, &v), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_tensor_slice(&t, 1, 0, 32, &v), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_OK(ath_tensor_slice(&t, 0, 0, 4, &v));

    static const int val[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (uint32_t n = 0; n < 16; n++)
        ATH_EXPECT(ath_fp4_val(n) == (n & 8 ? -val[n & 7] : val[n & 7]));
    ATH_EXPECT(ath_fp4_scale(127) == 1.0f && ath_fp4_scale(117) == ldexpf(1.0f, -10) && ath_fp4_scale(0) == 0.0f);
}

/* Every bf16 magnitude as a block's largest, with the others of the block at
 * random below it: the integers and the scale are the definition's. */
ATH_TEST(mxfp4_activations)
{
    int64_t bad = 0, n = 0;
    for (uint32_t h = 0; h < 0x7f80; h += 7) {
        const float big = ath_bf16_to_f32((uint16_t)h);
        if (big != 0 && (big < 0x1p-90f))
            continue;                          /* the scale stops at 2^-100 */
        uint32_t u;
        memcpy(&u, &big, sizeof u);
        const ath_fp4_sa sa = ath_fp4_block(u);
        const double s = big == 0 ? 0 : exp2(ceil(log2((double)big / 448)));
        bad += (double)sa.d != s * 0x1p-10;
        for (int i = 0; i < 64; i++, n++) {
            const float x = i == 0 ? big : i == 1 ? -big : big * rnd(-1, 1) * (i % 3 ? 1.0f : 0x1p-9f);
            const double want = big == 0 ? 0 : e4m3_of((double)x / s) * 512;
            bad += (double)ath_fp4_act(x, sa.inv) != want;
        }
    }
    ATH_EXPECT(bad == 0);
    printf("  %lld activations as defined\n", (long long)n);
    /* not finite: NaN in the product, zeros as integers */
    const ath_fp4_sa inf = ath_fp4_block(0x7f800000u);
    ATH_EXPECT(isnan(inf.d) && ath_fp4_act(INFINITY, inf.inv) == 0);
}

/* The quantization with AVX-512 against the one-lane one, byte for byte,
 * whole rows and block by block in any order: zeros, ties of both
 * roundings, an infinity, a NaN, a negative zero. */
ATH_TEST(mxfp4_prepare)
{
    static const int64_t Ks[] = {32, 96, 160, 768, 4096};
    static float x[4096];
    static uint8_t one[4 * 4096 + 1024] __attribute__((aligned(64))), all[sizeof one] __attribute__((aligned(64)));
    static uint8_t blk[sizeof one] __attribute__((aligned(64)));
    int64_t blocks = 0;
    for (size_t ki = 0; ki < ATH_ARRAY_LEN(Ks); ki++) {
        const int64_t K = Ks[ki], nb = K / 32;
        for (int64_t b = 0; b < nb; b++) {
            const int e = (int)(b * 37 % 240) - 120;             /* the block's scale, about 2^e */
            for (int i = 0; i < 32; i++) {
                const float sgn = i & 1 ? -1.0f : 1.0f;
                float v;
                switch (b % 6) {
                case 0: v = 0.0f; break;
                case 1: v = ldexpf(rnd(-1, 1), e); break;
                case 2: v = i == 0 ? ldexpf(448.0f, e) : sgn * ldexpf((float)(i % 16) + 0.5f, e - 9); break;
                case 3: v = i == 0 ? ldexpf(448.0f, e) : sgn * ldexpf((float)(17 + 2 * (i % 8)), e - 9 + i % 5); break;
                case 4: v = i == 7 ? (b & 1 ? -INFINITY : NAN) : rnd(-1, 1); break;
                default: v = i == 3 ? -0.0f : ldexpf(rnd(-1, 1), e) * (i % 4 ? 1.0f : 0x1p-12f); break;
                }
                x[32 * b + i] = v;
            }
        }
        const size_t n = ath_fp4_act_bytes(K);
        memset(one, 0x5a, n), memset(all, 0x5a, n), memset(blk, 0x5a, n);
        setenv("ATH_CPU_NO_AVX512", "1", 1);
        ath_fp4_prepare(x, K, one);
        unsetenv("ATH_CPU_NO_AVX512");
        ath_fp4_prepare(x, K, all);
        for (int64_t b = nb - 1; b >= 0; b--)
            ath_fp4_prepare_block(x + 32 * b, K, b, blk, ath_fp4_simd());
        ATH_EXPECT(memcmp(one, all, n) == 0 && memcmp(one, blk, n) == 0);
        blocks += nb;
    }
    printf("  %lld blocks quantized alike by both paths and block by block (AVX-512 %s)\n", (long long)blocks,
           ath_fp4_simd() ? "yes" : "no: one path");
}

ATH_TEST(mxfp4_relu2_tanh)
{
    double worst = 0;
    for (int i = 1; i < 400000; i++) {
        const float x = i < 200000 ? (float)i * 1e-3f : ldexpf(1.0f + (float)(i % 1000) * 1e-3f, -(i % 40));
        const double t = 16 * tanh((double)x / 16), want = t * t;
        const double err = fabs(ath_relu2_tanh(x) - want) / ldexp(1.0, ilogb(want) - 23);
        worst = err > worst ? err : worst;
    }
    ATH_EXPECT(worst < 8);
    ATH_EXPECT(ath_relu2_tanh(0.0f) == 0.0f && ath_relu2_tanh(-3.0f) == 0.0f && ath_relu2_tanh(1e9f) == 256.0f);
    ATH_EXPECT(ath_relu2_tanh(INFINITY) == 256.0f && isnan(ath_relu2_tanh(NAN)));
    printf("  relu(16 tanh(x/16))²: worst %.2f ulp\n", worst);
}

ATH_TEST(mxfp4_matmul)
{
    static const int64_t shapes[][3] = {{1, 1, 32}, {2, 5, 64}, {1, 9, 96}, {3, 33, 544}, {2, 40, 768}, {1, 65, 4096}};
    static const ath_dtype dt[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    double worst = 0;
    for (size_t i = 0; i < ATH_ARRAY_LEN(shapes); i++)
        for (int c = 0; c < 4; c++) {
            const int64_t N = shapes[i][0], M = shapes[i][1], K = shapes[i][2];
            ath_tensor x = rand_x(dt[c & 1], N, K), w = rand_fp4(M, K);
            ath_tensor ref = mk(dt[c >> 1], SHAPE(N, M)), got = mk(dt[c >> 1], SHAPE(N, M));
            ath_tensor r32 = mk(ATH_DTYPE_F32, SHAPE(N, M));
            ATH_REQUIRE_OK(ath_matmul_ref(&x, &w, &ref));
            ATH_REQUIRE_OK(ath_matmul_ref(&x, &w, &r32));
            for (int path = 0; path < 4; path++) {
                if (path >= 2)
                    setenv("ATH_CPU_NO_AVX512", "1", 1);
                ATH_REQUIRE_OK(ath_matmul_fast(&x, &w, &got, path & 1 ? &pool : NULL));
                unsetenv("ATH_CPU_NO_AVX512");
                ATH_EXPECT(same(&ref, &got));
            }
            double q[4096];
            for (int64_t r = 0; r < N; r++) {
                quantize_row(&x, r, K, q);
                for (int64_t m = 0; m < M; m++) {
                    double sum = 0, mag = 0;
                    for (int64_t k = 0; k < K; k++) {
                        sum += q[k] * weight_at(&w, m, k);
                        mag += fabs(q[k] * weight_at(&w, m, k));
                    }
                    /* a conversion and at most K / 512 + 5 additions round */
                    const double err = fabs(ath_load_f32(r32.data, ATH_DTYPE_F32, r * M + m) - sum);
                    const double bound = (double)(K / 512 + 7) * 0x1p-24 * mag;
                    ATH_EXPECT(err <= bound);
                    worst = mag > 0 && err / bound > worst ? err / bound : worst;
                }
            }
        }
    printf("  MXFP4 matmul: worst error %.3f of its bound; AVX-512 %s\n", worst, ath_fp4_simd() ? "yes" : "no");
    /* a NaN in a block reaches every output, an infinity too */
    ath_tensor x = rand_x(ATH_DTYPE_F32, 1, 64), w = rand_fp4(3, 64), a = mk(ATH_DTYPE_BF16, SHAPE(1, 3));
    ath_tensor b = mk(ATH_DTYPE_BF16, SHAPE(1, 3));
    ath_store_f32(x.data, ATH_DTYPE_F32, 40, INFINITY);
    ATH_REQUIRE_OK(ath_matmul_ref(&x, &w, &a));
    ATH_REQUIRE_OK(ath_matmul_fast(&x, &w, &b, NULL));
    ATH_EXPECT(isnan(ath_load_f32(a.data, a.dtype, 0)) && isnan(ath_load_f32(a.data, a.dtype, 2)) && same(&a, &b));
}

/* E experts [I, H], [H, I]; table with n unread pointers, as the ops want. */
typedef struct {
    ath_tensor  up[8], down[8];
    const void *tab[24];
} experts;

static void rand_experts(experts *x, int64_t E, int64_t I, int64_t H)
{
    memset(x, 0, sizeof *x);
    for (int64_t e = 0; e < E; e++) {
        x->up[e] = rand_fp4(I, H), x->down[e] = rand_fp4(H, I);
        x->tab[E + e] = x->up[e].data, x->tab[2 * E + e] = x->down[e].data;
    }
}

/* What every implementation must give: the reference, choice by choice. */
static ath_status experts_ref(const ath_tensor *x, const ath_tensor *ids, const experts *ex, ath_tensor *y)
{
    const int64_t H = x->shape[1], k = ids->shape[1];
    for (int64_t tc = 0; tc < x->shape[0] * k; tc++) {
        const int32_t e = ((const int32_t *)ids->data)[tc];
        ath_tensor xr, cell;
        ATH_CHECK(ath_tensor_slice(x, 0, tc / k, 1, &xr));
        ATH_CHECK(ath_tensor_init(&cell, y->dtype, SHAPE(1, H),
                                  (char *)y->data + (size_t)(tc * H) * ath_dtype_size(y->dtype), ATH_TIER_RAM));
        ATH_CHECK(ath_moe_expert_ref(&xr, NULL, &ex->up[e], &ex->down[e], &cell));
    }
    return ATH_OK;
}

ATH_TEST(mxfp4_experts_cpu)
{
    enum { T = 3, E = 6, K = 2 };
    static const int64_t dims[][2] = {{768, 1024}, {96, 160}};
    static const int32_t idv[T * K] = {0, 3, 1, 5, 3, 4};
    ath_tensor ids = mk(ATH_DTYPE_I32, SHAPE(T, K));
    memcpy(ids.data, idv, sizeof idv);
    for (size_t di = 0; di < ATH_ARRAY_LEN(dims); di++) {
        const int64_t H = dims[di][0], I = dims[di][1];
        experts ex;
        rand_experts(&ex, E, I, H);
        const uint8_t on_dev[E] = {0, 1, 0, 0, 0, 0};
        uint32_t uses[E] = {0};
        const ath_moe_experts tab = {.n_experts = E, .inter = I, .hidden = H, .dev_dtype = ATH_DTYPE_MXFP4,
                                     .host_dtype = ATH_DTYPE_MXFP4, .host_tab = ex.tab, .on_dev = on_dev, .uses = uses};
        for (int pass = 0; pass < 4; pass++) {
            const ath_dtype dt = pass & 1 ? ATH_DTYPE_F32 : ATH_DTYPE_BF16;
            ath_tensor x = rand_x(dt, T, H), y = mk(dt, SHAPE(T, K, H)), want = mk(dt, SHAPE(T, K, H));
            ATH_REQUIRE_OK(experts_ref(&x, &ids, &ex, &want));
            const size_t row = (size_t)H * ath_dtype_size(dt);
            memset(y.data, 0x5a, ath_tensor_nbytes(&y));
            memset((char *)want.data + 2 * row, 0x5a, row);        /* expert 1 is not the CPU's */
            if (pass >= 2)
                setenv("ATH_CPU_NO_AVX512", "1", 1);
            ATH_REQUIRE_OK(ath_moe_experts_cpu(&x, &ids, &tab, &y, &pool, &arena));
            unsetenv("ATH_CPU_NO_AVX512");
            ATH_EXPECT(same(&y, &want));
        }
        ATH_EXPECT(uses[3] == 8 && uses[1] == 4 && uses[2] == 0);
    }
}

/* ---- the GPU ------------------------------------------------------------------------ */

typedef struct {
    ath_device    d;
    ath_dev_arena dev;
} gpu;

#define GPU_OR_SKIP(g)                                                       \
    do {                                                                     \
        if (ath_gpu_count() == 0)                                            \
            ATH_SKIP("no GPU (make cuda test)");                             \
        ATH_REQUIRE_OK(ath_device_open(&(g).d, 0));                          \
        ath_dev_arena_init(&(g).dev, &(g).d, &arena, 0);                     \
    } while (0)

static void gpu_close(gpu *g)
{
    ath_dev_arena_free(&g->dev);
    ath_device_close(&g->d);
}

static ath_tensor up(gpu *g, const ath_tensor *h)
{
    ath_tensor t = *h;
    t.tier = ATH_TIER_VRAM;
    t.data = ath_dev_arena_alloc(&g->dev, ath_tensor_nbytes(h) + 16, 0);
    if (!t.data || ath_copy(&g->d, t.data, h->data, ath_tensor_nbytes(h), ATH_STREAM_COMPUTE) != ATH_OK)
        abort();
    return t;
}

static ath_tensor down(gpu *g, const ath_tensor *dv)
{
    ath_tensor t = mk(dv->dtype, dv->ndim, dv->shape);
    if (ath_copy(&g->d, t.data, dv->data, ath_tensor_nbytes(dv), ATH_STREAM_COMPUTE) != ATH_OK ||
        ath_stream_sync(&g->d, ATH_STREAM_COMPUTE) != ATH_OK)
        abort();
    return t;
}

ATH_TEST(gpu_mxfp4_matmul)
{
    gpu g;
    GPU_OR_SKIP(g);
    static const int64_t shapes[][3] = {{1, 1, 32}, {3, 37, 96}, {2, 64, 544}, {5, 33, 768}, {1, 768, 4096}, {2, 7, 8192}};
    static const ath_dtype dt[] = {ATH_DTYPE_BF16, ATH_DTYPE_F32};
    for (size_t i = 0; i < ATH_ARRAY_LEN(shapes); i++)
        for (int c = 0; c < 4; c++) {
            const int64_t N = shapes[i][0], M = shapes[i][1], K = shapes[i][2];
            ath_tensor x = rand_x(dt[c & 1], N, K), w = rand_fp4(M, K), want = mk(dt[c >> 1], SHAPE(N, M));
            ATH_REQUIRE_OK(ath_matmul_fast(&x, &w, &want, &pool));
            ath_tensor xd = up(&g, &x), wd = up(&g, &w), out = up(&g, &want);
            ATH_REQUIRE_OK(ath_memset(&g.d, out.data, 0xff, ath_tensor_nbytes(&out), ATH_STREAM_COMPUTE));
            ATH_REQUIRE_OK(ath_matmul_gpu(&g.d, &xd, &wd, &out));
            ath_tensor got = down(&g, &out);
            ATH_EXPECT(same(&got, &want));
        }
    /* too many columns, not aligned */
    ath_tensor x = rand_x(ATH_DTYPE_BF16, 1, 8224), w = rand_fp4(1, 8224), o = mk(ATH_DTYPE_BF16, SHAPE(1, 1));
    ath_tensor xd = up(&g, &x), wd = up(&g, &w), od = up(&g, &o);
    ATH_EXPECT_STATUS(ath_matmul_gpu(&g.d, &xd, &wd, &od), ATH_ERR_UNSUPPORTED);
    gpu_close(&g);
}

/* A matrix's values, in floats (exact), to be freed. */
static float *dense(const ath_tensor *w)
{
    const int64_t M = w->shape[0], K = w->shape[1];
    float *d = malloc((size_t)(M * K) * sizeof *d);
    if (!d)
        abort();
    for (int64_t i = 0; i < M * K; i++)
        d[i] = (float)weight_at(w, i / K, i % K);
    return d;
}

/* The relative error allowed to a sum of products in f32, against the sum of
 * their magnitudes, in whatever order it is made. */
#define SUM_EPS 0x1p-20

/* How far two correct evaluations of an expert may lie apart, for token t:
 * bound[H]. No fixed tolerance holds: a sum in another order moves a hidden
 * value by a few f32 steps, and one that lies between two e4m3 values then
 * goes to the other, 1/16 of itself away (all of its block does if its
 * largest value crosses a scale). So: the interval of every hidden value,
 * what it can round to, and |down| times the widths. */
static void expert_bound(const ath_tensor *x, int64_t t, const float *up, const float *down, int64_t I, int64_t H,
                         double *bound)
{
    double *xq = malloc((size_t)H * sizeof *xq), *wd = malloc((size_t)I * sizeof *wd), *qm = malloc((size_t)I * sizeof *qm);
    if (!xq || !wd || !qm)
        abort();
    quantize_row(x, t, H, xq);
    for (int64_t b = 0; b < I; b += 32) {
        double h[2][32], top[2] = {0, 0};
        for (int j = 0; j < 32; j++) {
            double u = 0, a = 0;
            for (int64_t k = 0; k < H; k++) {
                const double p = up[(b + j) * H + k] * xq[k];
                u += p, a += fabs(p);
            }
            for (int s = 0; s < 2; s++) {
                h[s][j] = ath_round_to(ATH_DTYPE_BF16, ath_relu2_tanh((float)(u + (s ? a : -a) * SUM_EPS)));
                top[s] = fmax(top[s], h[s][j]);
            }
        }
        for (int j = 0; j < 32; j++) {
            double lo = INFINITY, hi = 0;
            for (int s = 0; s < 4; s++) {
                const double sc = top[s & 1] == 0 ? 0 : exp2(ceil(log2(top[s & 1] / 448)));
                const double q = sc == 0 ? 0 : e4m3_of(h[s >> 1][j] / sc) * sc;
                lo = fmin(lo, q), hi = fmax(hi, q);
            }
            wd[b + j] = hi - lo, qm[b + j] = hi;
        }
    }
    for (int64_t i = 0; i < H; i++) {
        double e = 0;
        for (int64_t j = 0; j < I; j++)
            e += fabs((double)down[i * I + j]) * (wd[j] + 2 * SUM_EPS * qm[j]);
        bound[i] = e;
    }
    free(xq), free(wd), free(qm);
}

/* The experts wherever they are: on the device, on the CPU, both, in the
 * canonical order: the reference's bits. Then streamed through the ring:
 * the tensor cores within a tolerance of the reference and with the same
 * bits for every placement; and with sizes the tensor cores do not take,
 * the reference's bits again. */
static bool within_bound(const ath_tensor *got, const ath_tensor *want, const ath_tensor *x, const ath_tensor *ids,
                         const experts *ex)
{
    const int64_t T = want->shape[0], K = want->shape[1], H = want->shape[2], I = ex->up[0].shape[0];
    double *bound = malloc((size_t)H * sizeof *bound), worst = 0, sum = 0, mag = 0;
    int64_t differ = 0;
    if (!bound)
        abort();
    for (int32_t e = 0; e < 8; e++) {
        float *up = NULL, *down = NULL;
        for (int64_t r = 0; r < T * K; r++) {
            if (((const int32_t *)ids->data)[r] != e)
                continue;
            if (!up)
                up = dense(&ex->up[e]), down = dense(&ex->down[e]);
            expert_bound(x, r / K, up, down, I, H, bound);
            for (int64_t i = 0; i < H; i++) {
                const double a = ath_load_f32(got->data, got->dtype, r * H + i);
                const double b = ath_load_f32(want->data, want->dtype, r * H + i);
                const double d = fabs(a - b), lim = bound[i] + 0x1p-7 * (fabs(b) + bound[i]);   /* and bf16's step */
                differ += a != b;
                worst = !(d <= worst * lim) && d > 0 ? d / lim : worst;
                sum += bound[i], mag += fabs(b);
            }
        }
        free(up), free(down);
    }
    free(bound);
    printf("  tensor cores: worst error %.3f of its bound (the bounds: %.2e of the values' mean); %.4f%% of the "
           "values differ\n", worst, sum / mag, 100.0 * (double)differ / (double)(T * K * H));
    return worst <= 1.0;
}

ATH_TEST(gpu_mxfp4_experts)
{
    gpu g;
    GPU_OR_SKIP(g);
    enum { T = 40, E = 8, K = 3 };
    static const int64_t dims[][2] = {{768, 4096}, {96, 160}};
    ath_tensor ids = mk(ATH_DTYPE_I32, SHAPE(T, K));
    for (int t = 0; t < T; t++)                          /* expert 5 is chosen by every token, 7 by none */
        for (int c = 0; c < K; c++)
            ((int32_t *)ids.data)[t * K + c] = c == 2 ? 5 : (t * 3 + c * 2) % 5;
    for (size_t di = 0; di < ATH_ARRAY_LEN(dims); di++) {
        const int64_t H = dims[di][0], I = dims[di][1];
        experts ex;
        rand_experts(&ex, E, I, H);
        ath_tensor upd[E], downd[E];
        for (int e = 0; e < E; e++)
            upd[e] = up(&g, &ex.up[e]), downd[e] = up(&g, &ex.down[e]);
        const void *dev_h[3 * E];
        uint8_t on_dev[E];
        void *dev_tab = ath_dev_arena_alloc(&g.dev, sizeof dev_h, 0);
        ATH_REQUIRE(dev_tab);
        const ath_moe_experts tab = {.n_experts = E, .inter = I, .hidden = H, .dev_dtype = ATH_DTYPE_MXFP4,
                                     .dev_tab = (const void *const *)dev_tab, .host_dtype = ATH_DTYPE_MXFP4,
                                     .host_tab = ex.tab, .on_dev = on_dev};
        ath_tensor x = rand_x(ATH_DTYPE_BF16, T, H), want = mk(ATH_DTYPE_BF16, SHAPE(T, K, H));
        const uint8_t none[E] = {0};
        ath_moe_experts cpu = tab;
        cpu.on_dev = none;                               /* mxfp4_experts_cpu ties the CPU to the reference */
        ATH_REQUIRE_OK(ath_moe_experts_cpu(&x, &ids, &cpu, &want, &pool, &arena));
        ath_tensor hh = mk(ATH_DTYPE_BF16, SHAPE(T, K, I));
        ath_tensor xd = up(&g, &x), idd = up(&g, &ids), hd = up(&g, &hh), yd = up(&g, &want);
        ath_moe_ws *ws;
        ATH_REQUIRE_OK(ath_moe_ws_create(&ws, &g.d, &pool, 16, K, H, I, &arena));
        ath_tensor first = {0};
        for (int stream = 0; stream < 2; stream++) {
            if (stream)
                ATH_REQUIRE_OK(ath_moe_ws_stream(ws, E, ath_tensor_nbytes(&ex.up[0]), 2, 4, 1, 32, &arena));
            for (int place = 0; place < 4; place++) {
                memset(dev_h, 0, sizeof dev_h);
                for (int e = 0; e < E; e++) {
                    on_dev[e] = place == 0 ? 1 : place == 1 ? 0 : place == 2 ? e % 2 == 0 : e != 5;
                    if (on_dev[e])
                        dev_h[E + e] = upd[e].data, dev_h[2 * E + e] = downd[e].data;
                }
                ATH_REQUIRE_OK(ath_copy(&g.d, dev_tab, dev_h, sizeof dev_h, ATH_STREAM_COMPUTE));
                ATH_REQUIRE_OK(ath_stream_sync(&g.d, ATH_STREAM_COMPUTE));
                ATH_REQUIRE_OK(ath_memset(&g.d, yd.data, 0xff, ath_tensor_nbytes(&yd), ATH_STREAM_COMPUTE));
                ATH_REQUIRE_OK(ath_moe_experts_split(&g.d, &xd, &idd, &tab, ws, &hd, &yd));
                ath_tensor got = down(&g, &yd);
                if (!stream || di == 1) {
                    ATH_EXPECT(same(&got, &want));
                    continue;
                }
                if (place == 0) {
                    first = got;
                    ATH_EXPECT(within_bound(&got, &want, &x, &ids, &ex));
                }
                ATH_EXPECT(same(&got, &first));
            }
        }
        ath_moe_ws_free(ws);
    }
    gpu_close(&g);
}

static const ath_test_case tests[] = {
    ATH_TEST_ENTRY(mxfp4_format),     ATH_TEST_ENTRY(mxfp4_activations), ATH_TEST_ENTRY(mxfp4_prepare),
    ATH_TEST_ENTRY(mxfp4_relu2_tanh),
    ATH_TEST_ENTRY(mxfp4_matmul),     ATH_TEST_ENTRY(mxfp4_experts_cpu),
    ATH_TEST_ENTRY(gpu_mxfp4_matmul), ATH_TEST_ENTRY(gpu_mxfp4_experts),
};

int main(int argc, char **argv)
{
    ath_arena_init(&arena, 0);
    if (ath_pool_init(&pool, 3, &arena) != ATH_OK)
        return 1;
    const int rc = ath_test_main(tests, ATH_ARRAY_LEN(tests), argc, argv);
    ath_pool_free(&pool);
    ath_arena_free(&arena);
    return rc;
}
