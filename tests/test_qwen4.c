/* test_qwen4.c: the qwen4 family (step 16), from the cpu-only line's tests
 * (step C9).
 *
 * On a tiny synthetic Qwen4 (tests/tiny_qwen4.h: FP8 experts with scales,
 * n-gram tables in FP8 shards, the hash's constants as I64 buffers): the
 * binding (every tensor a param, the scales and the host params flagged,
 * the MTP head ignored), the hash's constants checked against the
 * checkpoint, the state specs, and the forward pass on the CPU all at once =
 * in pieces = token by token, bit for bit, with and without threads, dense
 * and sparse; on a GPU against the CPU (the engine's experts in bf16: too
 * small for Q8_0's groups). On the real checkpoint (ATH_QWEN4_DIR, default
 * models/Qwen4-35B-A3B-FP8; skipped without it): the binding, and against
 * the golden data of the cpu-only line's tests/golden/dump_qwen4.py
 * (ATH_QWEN4_GOLDEN_DIR) the forward pass on the CPU (bf16, FP8 experts
 * dequantized as the reference) and on the GPU (every matmul weight in
 * Q8_0, the experts in the tier's cache). The draft head (step 18): the
 * same bits however its rows are split, speculative decoding's tokens those
 * of plain decoding, and the head against the reference's.
 */
#include "test.h"
#include "tiny_qwen4.h"
#include "util.h"

#include "core/file.h"
#include "core/json.h"
#include "core/safetensors.h"
#include "infer/engine.h"
#include "infer/spec.h"
#include "model/model.h"
#include "models/qwen4/qwen4.h"

#include <math.h>
#include <stdlib.h>
#include <time.h>

enum { NTOK = 12 };
/* eos (31) inside: the n-grams do not cross it */
static const int32_t TOKENS[NTOK] = {3, 17, 5, 9, 31, 2, 2, 26, 11, 7, 30, 4};

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

#define GPU_OR_SKIP()                                                             \
    do {                                                                          \
        if (ath_gpu_count() == 0)                                                 \
            ATH_SKIP(strcmp(ath_gpu_backend(), "none") == 0                       \
                         ? "built without a GPU backend (make cuda test)"         \
                         : "no usable GPU device (ATH_LOG=info shows why)");      \
    } while (0)

ATH_TEST(qwen4_tiny_binding)
{
    ath_arena a;
    ath_arena_init(&a, 0);
    ath_model m;
    tmpdir d;
    ATH_REQUIRE_OK(open_tiny_qwen4(&a, &m, &d, 1, false));
    ATH_EXPECT_STR_EQ(m.family->name, "qwen4");
    ATH_EXPECT_EQ_INT(m.n_layers, Q4_LAYERS);
    ATH_EXPECT_EQ_INT(m.n_bound, m.ckpt.n_tensors);
    uint32_t scales = 0, fp8 = 0, unused = 0, host = 0;
    for (uint32_t i = 0; i < m.n_params; i++) {
        const ath_param *p = &m.params[i];
        scales += (p->flags & ATH_P_SCALE) != 0;
        fp8 += p->t.dtype == ATH_DTYPE_F8_E4M3;
        unused += (p->flags & ATH_P_UNUSED) != 0;
        host += (p->flags & ATH_P_HOST) != 0;
        if ((p->flags & ATH_P_SCALE) && p->expert >= 0)   /* bound right after its weight */
            ATH_EXPECT(i > 0 && m.params[i - 1].t.dtype == ATH_DTYPE_F8_E4M3 && m.params[i - 1].expert == p->expert);
    }
    /* per layer 3 FP8 projections per expert, each with scales; one scale for the n-gram tables */
    ATH_EXPECT_EQ_INT(scales, Q4_LAYERS * Q4_E * 3 + 1);
    ATH_EXPECT_EQ_INT(fp8, Q4_LAYERS * Q4_E * 3 + Q4_NG_PARTS);
    ATH_EXPECT_EQ_INT(unused, 1);                    /* mtp.fc_hidden */
    ATH_EXPECT_EQ_INT(host, Q4_NG_PARTS + 1 + 3);    /* the shards, their scale, the hash's constants */
    uint32_t n[ATH_STATE_KIND_COUNT] = {0};
    for (uint32_t i = 0; i < m.n_states; i++)
        n[m.states[i].kind]++;
    ATH_EXPECT_EQ_INT(n[ATH_STATE_KV], 1);          /* keys and values */
    ATH_EXPECT_EQ_INT(n[ATH_STATE_ROWS], 2);        /* the indexer's keys and compressed keys */
    ATH_EXPECT_EQ_INT(n[ATH_STATE_CONV], 3 + 1);    /* the Gated DeltaNet layers' and the n-grams' */
    ATH_EXPECT_EQ_INT(n[ATH_STATE_RECURRENT], 3);
    ATH_EXPECT_EQ_INT(n[ATH_STATE_IDS], 1);
    ATH_EXPECT_STR_EQ(ath_state_kind_name(ATH_STATE_ROWS), "rows");
    ATH_EXPECT_STR_EQ(ath_state_kind_name(ATH_STATE_IDS), "ids");
    ath_model_close(&m);
    tmpdir_remove(&d);
    /* a hash multiplier that differs from the one config.json implies */
    ATH_EXPECT_STATUS(open_tiny_qwen4(&a, &m, &d, 1, true), ATH_ERR_FORMAT);
    tmpdir_remove(&d);
    ath_arena_free(&a);
}

/* The buffers of two host states: the rows written so far of the per-token
 * ones, all of the others. */
static bool same_state(const ath_state *x, const ath_state *y, const ath_model *m)
{
    for (uint32_t i = 0; i < m->n_states; i++) {
        const ath_state_spec *sp = &m->states[i];
        const size_t es = sp->kind == ATH_STATE_RECURRENT || sp->kind == ATH_STATE_IDS ? 4 : ath_dtype_size(x->act);
        const size_t b = (size_t)(sp->fixed + sp->per_token * x->n_past) * es;
        if (memcmp(x->buf[i], y->buf[i], b))
            return false;
    }
    return x->n_past == y->n_past;
}

/* TOKENS in calls of sizes[i] tokens, every token's logits into out. */
static ath_status run_pieces(const ath_model *m, const int *sizes, int n_sizes, ath_dtype act, ath_arena *a,
                             ath_arena *scratch, const ath_exec *x, ath_engine *e, ath_state *s, float *out)
{
    if (e)
        ATH_CHECK(ath_engine_state(e, s, act, NTOK, a));
    else
        ATH_CHECK(ath_state_init(s, m, act, NTOK, a));
    int done = 0;
    for (int i = 0; i < n_sizes; i++) {
        ath_tensor l;
        ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){sizes[i], Q4_V}, out + (size_t)done * Q4_V,
                                  ATH_TIER_RAM));
        ATH_CHECK(ath_model_forward(m, &(ath_batch){.tokens = TOKENS + done, .n_tokens = sizes[i], .logits = &l}, s,
                                    NULL, scratch, x));
        done += sizes[i];
    }
    return done == NTOK ? ATH_OK : ATH_ERR_INVALID_ARG;
}

static const int whole[] = {NTOK}, split[] = {5, 1, 6}, single[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

ATH_TEST(qwen4_tiny_pieces)
{
    ath_arena a, scratch;
    ath_arena_init(&a, 0);
    ath_arena_init(&scratch, 0);
    ath_model m;
    tmpdir d;
    ATH_REQUIRE_OK(open_tiny_qwen4(&a, &m, &d, 7, false));
    ath_pool pool;
    ATH_REQUIRE_OK(ath_pool_init(&pool, 3, &a));
    const ath_exec px = {.pool = &pool};
    float lw[NTOK * Q4_V], ls[NTOK * Q4_V], l1[NTOK * Q4_V], lp[NTOK * Q4_V];
    ath_state sw, ss, s1, sp;
    ATH_REQUIRE_OK(run_pieces(&m, whole, 1, ATH_DTYPE_BF16, &a, &scratch, NULL, NULL, &sw, lw));
    ATH_REQUIRE_OK(run_pieces(&m, split, 3, ATH_DTYPE_BF16, &a, &scratch, NULL, NULL, &ss, ls));
    ATH_REQUIRE_OK(run_pieces(&m, single, NTOK, ATH_DTYPE_BF16, &a, &scratch, NULL, NULL, &s1, l1));
    ATH_REQUIRE_OK(run_pieces(&m, split, 3, ATH_DTYPE_BF16, &a, &scratch, &px, NULL, &sp, lp));
    ATH_EXPECT(memcmp(lw, ls, sizeof lw) == 0);
    ATH_EXPECT(memcmp(lw, l1, sizeof lw) == 0);
    ATH_EXPECT(memcmp(lw, lp, sizeof lw) == 0);
    ATH_EXPECT(same_state(&sw, &ss, &m) && same_state(&sw, &s1, &m) && same_state(&sw, &sp, &m));
    bool finite = true, varied = false;
    for (int i = 0; i < NTOK * Q4_V; i++) {
        finite = finite && isfinite(lw[i]);
        varied = varied || lw[i] != lw[0];
    }
    ATH_EXPECT(finite && varied);
    ath_pool_free(&pool);
    ath_model_close(&m);
    tmpdir_remove(&d);
    ath_arena_free(&scratch);
    ath_arena_free(&a);
}

/* Sparse attention (an indexer budget of 4 tokens, groups of 2): from
 * position 5 on a query attends to its 2 best groups and its unfinished
 * one. The same bits in pieces and token by token; positions up to 4 as
 * with the dense model, later ones not. On a GPU (step 17) refused. */
ATH_TEST(qwen4_tiny_sparse)
{
    ath_arena a, scratch;
    ath_arena_init(&a, 0);
    ath_arena_init(&scratch, 0);
    ath_model ms, md;
    tmpdir ds, dd;
    ATH_REQUIRE_OK(open_tiny_qwen4_budget(&a, &ms, &ds, 7, false, 4));
    ATH_REQUIRE_OK(open_tiny_qwen4(&a, &md, &dd, 7, false));
    float lw[NTOK * Q4_V], ls[NTOK * Q4_V], l1[NTOK * Q4_V], ld[NTOK * Q4_V];
    ath_state sw, ss, s1, sd;
    ATH_REQUIRE_OK(run_pieces(&ms, whole, 1, ATH_DTYPE_BF16, &a, &scratch, NULL, NULL, &sw, lw));
    ATH_REQUIRE_OK(run_pieces(&ms, split, 3, ATH_DTYPE_BF16, &a, &scratch, NULL, NULL, &ss, ls));
    ATH_REQUIRE_OK(run_pieces(&ms, single, NTOK, ATH_DTYPE_BF16, &a, &scratch, NULL, NULL, &s1, l1));
    ATH_REQUIRE_OK(run_pieces(&md, whole, 1, ATH_DTYPE_BF16, &a, &scratch, NULL, NULL, &sd, ld));
    ATH_EXPECT(memcmp(lw, ls, sizeof lw) == 0 && memcmp(lw, l1, sizeof lw) == 0);
    ATH_EXPECT(same_state(&sw, &ss, &ms) && same_state(&sw, &s1, &ms));
    ATH_EXPECT(memcmp(lw, ld, 5 * Q4_V * sizeof *lw) == 0);   /* positions 0 … 4: dense either way */
    bool differ = false;
    for (int i = 5 * Q4_V; i < NTOK * Q4_V; i++)
        differ = differ || lw[i] != ld[i];
    ATH_EXPECT(differ);
    ath_model_close(&ms);
    ath_model_close(&md);
    tmpdir_remove(&ds);
    tmpdir_remove(&dd);
    ath_arena_free(&scratch);
    ath_arena_free(&a);
}

/* max |got − want| / (|want| + rms(want)), as test_golden scores */
static double score(const float *got, const float *want, int64_t n)
{
    double s = 0, worst = 0;
    for (int64_t i = 0; i < n; i++)
        s += (double)want[i] * want[i];
    const double rms = n ? sqrt(s / (double)n) : 0;
    for (int64_t i = 0; i < n; i++) {
        const double e = fabs(got[i] - want[i]) / (fabs(want[i]) + rms);
        if (!(e <= worst))
            worst = isnan(e) ? INFINITY : e;
    }
    return worst;
}

/* The tiny model on a GPU, in f32 and in bf16, all at once, in pieces and
 * token by token, against the CPU: the experts in device memory in bf16
 * (the CPU's dequantized values), the n-gram rows from the host. Also the
 * sparse model (a budget of 4: sparse attention from position 5, step 17). */
ATH_TEST(qwen4_tiny_gpu)
{
    GPU_OR_SKIP();
    ath_arena a, scratch;
    ath_arena_init(&a, 0);
    ath_arena_init(&scratch, 0);
    for (int sp = 0; sp < 2; sp++) {
        ath_model m;
        tmpdir d;
        if (sp)
            ATH_REQUIRE_OK(open_tiny_qwen4_budget(&a, &m, &d, 7, false, 4));
        else
            ATH_REQUIRE_OK(open_tiny_qwen4(&a, &m, &d, 7, false));
        ath_engine e;
        ATH_REQUIRE_OK(ath_engine_open(&e, &m, 0, &a));
        ATH_REQUIRE(e.tier != NULL);
        ATH_EXPECT(e.tier->slots == Q4_E && e.tier->layers[0].dev_dtype == ATH_DTYPE_BF16);
        static const struct { const int *sizes; int n; const char *name; } runs[] = {
            {whole, 1, "at once"}, {split, 3, "5 + 1 + 6"}, {single, NTOK, "one at a time"}};
        const ath_dtype acts[2] = {ATH_DTYPE_F32, ATH_DTYPE_BF16};
        for (int k = 0; k < 2; k++) {
            float cpu[NTOK * Q4_V], gpu[NTOK * Q4_V];
            ath_state sc, sg;
            ATH_REQUIRE_OK(run_pieces(&m, whole, 1, acts[k], &a, &scratch, NULL, NULL, &sc, cpu));
            for (int r = 0; r < 3; r++) {
                ATH_REQUIRE_OK(run_pieces(&m, runs[r].sizes, runs[r].n, acts[k], &a, &scratch, &e.exec, &e, &sg, gpu));
                const double s = score(gpu, cpu, NTOK * Q4_V);
                printf("    %s%s, GPU %-14s against the CPU %.2e\n", sp ? "sparse, " : "", ath_dtype_name(acts[k]),
                       runs[r].name, s);
                /* f32: the orders of the sums; bf16: a flipped rounding goes
                 * through 4 layers of a random network */
                ATH_EXPECT(s <= (acts[k] == ATH_DTYPE_F32 ? 1e-4 : 0.1));
            }
        }
        ath_engine_close(&e);
        ath_model_close(&m);
        tmpdir_remove(&d);
    }
    ath_arena_free(&scratch);
    ath_arena_free(&a);
}

/* The decoder (step 17): the n-gram rows gathered inside the stream, so a
 * recorded and replayed step gives the logits of the same step run
 * directly, bit for bit, and the same tokens. On the sparse model the
 * recording made before position graph_until is not replayed at it: the
 * step is recorded again, and that recording serves the sparse steps
 * after it. */
ATH_TEST(qwen4_tiny_decoder)
{
    GPU_OR_SKIP();
    enum { NP = 5, NG = NTOK - NP };
    ath_arena a, scratch;
    ath_arena_init(&a, 0);
    ath_arena_init(&scratch, 0);
    ath_model m, ms;
    tmpdir d, ds;
    ATH_REQUIRE_OK(open_tiny_qwen4(&a, &m, &d, 7, false));
    ATH_REQUIRE_OK(open_tiny_qwen4_budget(&a, &ms, &ds, 7, false, 4));
    ATH_EXPECT_EQ_INT(ms.graph_until, 5);   /* groups of 2, a budget of 4: position 5 is the first sparse one */
    const ath_sampler host = {0.8f, 0, 1, 0, 0};   /* sampling on the host: the logits come back */
    double us[NG];
    for (int i = 0; i < NG; i++)
        us[i] = (i + 0.5) / NG;
    for (int k = 0; k < 2; k++) {
        const ath_model *mm = k ? &ms : &m;
        const int np = k ? 2 : NP - 1;   /* the prompt: then steps at positions np, np + 1, ... */
        ath_engine e;
        ATH_REQUIRE_OK(ath_engine_open(&e, mm, 0, &a));
        ATH_REQUIRE(e.family_ws != NULL);
        /* directly: host logits, ath_sample_ref */
        static float want_l[NG][Q4_V];
        int32_t want[NG], tok = TOKENS[np];
        ath_state sd, sg;
        ATH_REQUIRE_OK(ath_engine_state(&e, &sd, ATH_DTYPE_BF16, NTOK, &a));
        ATH_REQUIRE_OK(ath_model_forward(mm, &(ath_batch){.tokens = TOKENS, .n_tokens = np}, &sd, NULL, &scratch,
                                         &e.exec));
        int n_direct = 0;
        for (int i = 0; i < NG; i++) {
            ath_tensor l;
            ATH_REQUIRE_OK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, Q4_V}, want_l[i], ATH_TIER_RAM));
            const ath_status st = ath_model_forward(mm, &(ath_batch){.tokens = &tok, .n_tokens = 1, .logits = &l}, &sd,
                                                    NULL, &scratch, &e.exec);
            ATH_EXPECT_OK(st);
            if (st != ATH_OK)
                break;
            ATH_REQUIRE_OK(ath_sample_ref(&l, &host, us[i], &scratch, &tok));
            want[i] = tok, n_direct++;
        }
        /* the decoder: the first step direct, the second recorded, the rest replayed */
        ATH_REQUIRE_OK(ath_engine_state(&e, &sg, ATH_DTYPE_BF16, NTOK, &a));
        ATH_REQUIRE_OK(ath_model_forward(mm, &(ath_batch){.tokens = TOKENS, .n_tokens = np}, &sg, NULL, &scratch,
                                         &e.exec));
        ath_decoder dc;
        ATH_REQUIRE_OK(ath_decoder_open(&dc, &e, &sg, &host, &a));
        int same_tokens = 0, same_logits = 0;
        tok = TOKENS[np];
        for (int i = 0; i < n_direct; i++) {
            ATH_REQUIRE_OK(ath_decoder_step(&dc, tok, us[i], &tok));
            same_tokens += tok == want[i];
            same_logits += memcmp(dc.hlogits.data, want_l[i], sizeof want_l[i]) == 0;
        }
        printf("    %s: decoder %d of %d tokens and %d of %d logits as directly\n", k ? "sparse" : "dense", same_tokens,
               n_direct, same_logits, n_direct);
        ATH_EXPECT(same_tokens == n_direct && same_logits == n_direct);
        ATH_EXPECT(dc.g.exec != NULL);
        if (k == 1)   /* past graph_until: recorded there again */
            ATH_EXPECT(sg.n_past > ms.graph_until && dc.g_pos >= ms.graph_until);
        ath_decoder_close(&dc);
        ath_engine_close(&e);
    }
    ath_model_close(&m);
    ath_model_close(&ms);
    tmpdir_remove(&d);
    tmpdir_remove(&ds);
    ath_arena_free(&scratch);
    ath_arena_free(&a);
}

/* ---- the draft head (step 18) ----------------------------------------------------- */

/* The branches the main pass leaves at every token of TOKENS, then the
 * draft head on rows 0 … NTOK − 2 in calls of sizes[i], every row's guess
 * into out [NTOK − 1, V]. On the engine's device with e. */
static ath_status run_draft(const ath_model *m, const int *sizes, int n_sizes, ath_dtype act, ath_arena *a,
                            ath_arena *scratch, const ath_exec *x, ath_engine *e, float *out)
{
    ath_state s;
    ATH_CHECK(e ? ath_engine_state(e, &s, act, NTOK, a) : ath_state_init(&s, m, act, NTOK, a));
    const int64_t W = m->draft_width;
    const size_t bytes = (size_t)(NTOK * W) * ath_dtype_size(act);
    void *h = NULL;
    if (e)
        ATH_CHECK(ath_dev_alloc(&e->dev, bytes, &h));
    else if (!(h = ath_arena_alloc(a, bytes, 64)))
        return ATH_ERR_NOMEM;
    ath_tensor hv;
    ath_status st = ath_tensor_init(&hv, act, 2, (int64_t[]){NTOK, W}, h, e ? ATH_TIER_VRAM : ATH_TIER_RAM);
    if (st == ATH_OK)
        st = ath_model_forward(m, &(ath_batch){.tokens = TOKENS, .n_tokens = NTOK, .hidden = &hv}, &s, NULL, scratch, x);
    for (int c = 0, p0 = 0; st == ATH_OK && c < n_sizes; p0 += sizes[c++]) {
        ath_tensor r, l;
        ATH_CHECK(ath_tensor_slice(&hv, 0, p0, sizes[c], &r));
        ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){sizes[c], Q4_V}, out + (size_t)p0 * Q4_V, ATH_TIER_RAM));
        st = ath_model_draft(m, &(ath_draft){.tokens = TOKENS + p0 + 1, .hidden = &r, .n_tokens = sizes[c], .pos0 = p0,
                                             .logits = &l}, &s, scratch, x);
    }
    if (e)
        ath_dev_free(&e->dev, h);
    return st;
}

/* The head's guesses in one call, in two and a row at a time: the same bits
 * on the CPU, dense and sparse, with and without threads; on a GPU against
 * the CPU. */
ATH_TEST(qwen4_tiny_draft)
{
    enum { R = NTOK - 1 };
    static const int all[] = {R}, two[] = {6, R - 6};
    ath_arena a, scratch;
    ath_arena_init(&a, 0);
    ath_arena_init(&scratch, 0);
    ath_pool pool;
    ATH_REQUIRE_OK(ath_pool_init(&pool, 3, &a));
    const ath_exec px = {.pool = &pool};
    for (int sp = 0; sp < 2; sp++) {
        ath_model m;
        tmpdir d;
        ATH_REQUIRE_OK(open_tiny_qwen4_opts(&a, &m, &d, 7, false, sp ? 4 : Q4_IXB, true));
        ATH_EXPECT(m.n_draft_layers == 1 && m.draft_width == Q4_HC * Q4_H && m.n_bound == m.ckpt.n_tensors);
        for (int k = 0; k < 2; k++) {
            const ath_dtype act = k ? ATH_DTYPE_BF16 : ATH_DTYPE_F32;
            float l0[R * Q4_V], l1[R * Q4_V], l2[R * Q4_V];
            ATH_REQUIRE_OK(run_draft(&m, all, 1, act, &a, &scratch, NULL, NULL, l0));
            ATH_REQUIRE_OK(run_draft(&m, two, 2, act, &a, &scratch, &px, NULL, l1));
            ATH_REQUIRE_OK(run_draft(&m, single, R, act, &a, &scratch, NULL, NULL, l2));
            ATH_EXPECT(memcmp(l0, l1, sizeof l0) == 0 && memcmp(l0, l2, sizeof l0) == 0);
            if (ath_gpu_count() == 0)
                continue;
            ath_engine e;
            ATH_REQUIRE_OK(ath_engine_open_tier(&e, &m, 0, &(ath_place_opts){.slots = -1, .draft = true}, &a));
            ATH_REQUIRE_OK(run_draft(&m, all, 1, act, &a, &scratch, &e.exec, &e, l1));
            ATH_REQUIRE_OK(run_draft(&m, single, R, act, &a, &scratch, &e.exec, &e, l2));
            const double s1 = score(l1, l0, R * Q4_V), s2 = score(l2, l0, R * Q4_V);
            printf("    %s%s, GPU at once %.2e, one at a time %.2e against the CPU\n", sp ? "sparse, " : "",
                   ath_dtype_name(act), s1, s2);
            ATH_EXPECT(s1 <= (k ? 0.1 : 1e-4) && s2 <= (k ? 0.1 : 1e-4));
            ath_engine_close(&e);
        }
        ath_model_close(&m);
        tmpdir_remove(&d);
    }
    ath_pool_free(&pool);
    ath_arena_free(&scratch);
    ath_arena_free(&a);
}

/* Speculative decoding gives the tokens of plain decoding, whatever the
 * guesses, greedy and sampled: the states a wrong guess touched (the
 * convolutions, the recurrences, the n-grams' ids and their convolution)
 * are those of the token before it. On the sparse model it goes past
 * graph_until. A random head hardly guesses right, so every pass but a few
 * is undone; with a guess forced right (the token plain decoding chose) on
 * every other step, the other branch runs as often. One decoder gives every
 * answer, the sampler changing from one to the next, as a server's: the
 * recorded step must not keep the first one's (it did until 2026-12-24),
 * nor leave out a presence penalty. */
static void spec_against_plain(ath_test *t_, const ath_model *m, ath_engine *e, ath_pool *pool, const char *where)
{
    enum { NP = 5, NG = 48, CAP = NP + NG + 8 };
    ath_arena a, scratch;
    ath_arena_init(&a, 0);
    ath_arena_init(&scratch, 0);
    const ath_exec cpu = {.pool = pool}, *ex = e ? &e->exec : &cpu;
    static const ath_sampler ps[] = {{0.8f, 20, 0.9f, 0, 0}, {0, 0, 1, 0, 0}, {0.8f, 20, 0.9f, 0, 0.5f}};
    static const char *const names[] = {"sampled", "greedy", "presence"};
    ath_state s;
    ATH_REQUIRE_OK(e ? ath_engine_state(e, &s, ATH_DTYPE_BF16, CAP, &a) : ath_state_init(&s, m, ATH_DTYPE_BF16, CAP, &a));
    float lg[Q4_V];
    ath_tensor l;
    ATH_REQUIRE_OK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, Q4_V}, lg, ATH_TIER_RAM));
    ath_spec sp;
    ATH_REQUIRE_OK(ath_spec_open(&sp, m, &s, ex, &(ath_sampler){0, 0, 1, 0, 0}, 64, &a));
    ATH_EXPECT(sp.rec == (e != NULL));
    for (int k = 0; k < 6; k++) {
        const ath_sampler *p = &ps[k % 3];
        const bool force = k >= 3;
        uint8_t seen[Q4_V] = {0};
        int32_t want[NG + 2], got[NG + 2];
        double u[NG + 2];
        for (int i = 0; i < NG + 2; i++)
            u[i] = fmod(0.37 + 0.61803398875 * i, 1.0);
        ATH_REQUIRE_OK(ath_state_reset(&s, m));
        for (int i = 0; i < NG + 2; i++) {
            const ath_batch b = {.tokens = i ? &want[i - 1] : TOKENS, .n_tokens = i ? 1 : NP, .logits = &l};
            ATH_REQUIRE_OK(ath_model_forward(m, &b, &s, NULL, &scratch, ex));
            if (p->presence != 0)
                ATH_REQUIRE_OK(ath_presence_ref(&l, seen, p->presence));
            ATH_REQUIRE_OK(ath_sample_ref(&l, p, u[i], &scratch, &want[i]));
            seen[want[i]] = 1;
        }
        const uint64_t passes = sp.passes, accepted = sp.accepted;
        ATH_REQUIRE_OK(ath_state_reset(&s, m));
        ath_spec_sampler(&sp, p);
        ATH_REQUIRE_OK(ath_spec_feed(&sp, TOKENS, NP, lg));
        ATH_REQUIRE_OK(ath_sample_ref(&l, p, u[0], &sp.scratch, &got[0]));
        ATH_REQUIRE_OK(ath_spec_begin(&sp, got[0]));
        for (int i = 1, step = 0; i < NG; step++) {
            int32_t out[2], n = 0;
            if (force && step % 2 == 0)
                sp.guess = want[i];
            ATH_REQUIRE_OK(ath_spec_step(&sp, &u[i], out, &n));
            for (int j = 0; j < n; j++)
                got[i++] = out[j];
        }
        const bool same = memcmp(got, want, NG * sizeof *want) == 0;
        printf("    %s, %s%s: %s as plain decoding; %llu passes, %llu guesses kept\n", where, names[k % 3],
               force ? ", half the guesses right" : "", same ? "the same tokens" : "NOT the same tokens",
               (unsigned long long)(sp.passes - passes), (unsigned long long)(sp.accepted - accepted));
        ATH_EXPECT(same && (!force || (sp.accepted - accepted) * 3 >= sp.passes - passes));
    }
    ath_spec_close(&sp);
    ath_arena_free(&scratch);
    ath_arena_free(&a);
}

ATH_TEST(qwen4_tiny_spec)
{
    ath_arena a;
    ath_arena_init(&a, 0);
    ath_pool pool;
    ATH_REQUIRE_OK(ath_pool_init(&pool, 3, &a));
    for (int sparse = 0; sparse < 2; sparse++) {
        ath_model m;
        tmpdir d;
        ATH_REQUIRE_OK(open_tiny_qwen4_opts(&a, &m, &d, 7, false, sparse ? 12 : Q4_IXB, true));
        spec_against_plain(t_, &m, NULL, &pool, sparse ? "CPU, sparse" : "CPU");
        if (ath_gpu_count() > 0) {
            ath_engine e;
            ATH_REQUIRE_OK(ath_engine_open_tier(&e, &m, 0, &(ath_place_opts){.slots = -1, .draft = true}, &a));
            spec_against_plain(t_, &m, &e, NULL, sparse ? "GPU, sparse" : "GPU");
            ath_engine_close(&e);
        }
        ath_model_close(&m);
        tmpdir_remove(&d);
    }
    ath_pool_free(&pool);
    ath_arena_free(&a);
}

/* ---- the real checkpoint -------------------------------------------------------- */

static const char *qwen4_dir(void)
{
    const char *d = getenv("ATH_QWEN4_DIR");
    return d && *d ? d : "models/Qwen4-35B-A3B-FP8";
}

static const char *golden4_dir(void)
{
    const char *d = getenv("ATH_QWEN4_GOLDEN_DIR");
    return d && *d ? d : "tests/golden/data/qwen4-35b-a3b";
}

ATH_TEST(qwen4_real_binding)
{
    char p[1024];
    if (ath_path_join(p, sizeof p, qwen4_dir(), "model.safetensors.index.json") != ATH_OK || !ath_file_exists(p))
        ATH_SKIP("no Qwen4 checkpoint (ATH_QWEN4_DIR)");
    ath_arena a;
    ath_arena_init(&a, 0);
    ath_model m;
    ATH_REQUIRE_OK(ath_model_open(&m, &a, qwen4_dir()));
    ATH_EXPECT_STR_EQ(m.family->name, "qwen4");
    ATH_EXPECT_EQ_INT(m.n_bound, m.ckpt.n_tensors);
    ATH_EXPECT_EQ_INT(m.n_layers, 40);
    /* the dense matmul weights the engine stores in Q8_0 when asked */
    uint32_t q8 = 0;
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < m.n_params; i++)
        if (ath_engine_dense_q8(&m.params[i])) {
            q8++;
            bytes += ath_tensor_nbytes(&m.params[i].t);
        }
    printf("    %u dense weights for Q8_0 (%.2f GB in bf16)\n", q8, (double)bytes / 1e9);
    ATH_EXPECT(q8 > 0);
    ath_model_close(&m);
    ath_arena_free(&a);
}

static double kl_row(const float *p, const float *q, int64_t V)   /* KL(p || q), logits */
{
    double pm = -INFINITY, qm = -INFINITY, ps = 0, qs = 0, kl = 0;
    for (int64_t v = 0; v < V; v++)
        pm = fmax(pm, p[v]), qm = fmax(qm, q[v]);
    for (int64_t v = 0; v < V; v++)
        ps += exp(p[v] - pm), qs += exp(q[v] - qm);
    const double pl = pm + log(ps), ql = qm + log(qs);
    for (int64_t v = 0; v < V; v++)
        kl += exp(p[v] - pl) * ((p[v] - pl) - (q[v] - ql));
    return kl;
}

/* The mean KL of our logits [n, V] against the f32 reference's, at most
 * ratio times the bf16 reference's; printed with how many greedy choices
 * agree. */
static bool kl_gate(const char *what, const float *ours, const float *l32, const float *l16, int64_t n, int64_t V,
                    double ratio)
{
    double ka = 0, kr = 0, kamax = 0;
    int same = 0;
    for (int64_t i = 0; i < n; i++) {
        const float *p32 = l32 + i * V, *p16 = l16 + i * V, *o = ours + i * V;
        const double k1 = kl_row(p32, o, V), k2 = kl_row(p32, p16, V);
        ka += k1, kr += k2, kamax = fmax(kamax, k1);
        int64_t am = 0, ar = 0;
        for (int64_t v = 1; v < V; v++) {
            am = o[v] > o[am] ? v : am;
            ar = p32[v] > p32[ar] ? v : ar;
        }
        same += am == ar;
    }
    printf("    %s mean KL against f32: athanor %.3e (max %.3e), bf16 reference %.3e (ratio %.2f, gate %.0f); greedy "
           "%d of %lld as f32\n", what, ka / (double)n, kamax, kr / (double)n, kr > 0 ? ka / kr : 0.0, ratio, same,
           (long long)n);
    return ka <= ratio * kr;
}

/* The gate of a quantized model (cpu-only test_forward.c, TOL_Q8_KL_RATIO) */
#define TOL_Q8_KL_RATIO 8.0

typedef struct {
    ath_arena                    a, scratch;
    ath_safetensors              g;
    const ath_safetensors_entry *tok, *calls, *lg, *lg32;
    int64_t                      N, nc;
    ath_model                    m;
} golden;

static bool golden_open(golden *x)
{
    char p[1024], gp[1024];
    if (ath_path_join(p, sizeof p, qwen4_dir(), "config.json") != ATH_OK || !ath_file_exists(p) ||
        ath_path_join(gp, sizeof gp, golden4_dir(), "golden.safetensors") != ATH_OK || !ath_file_exists(gp))
        return false;
    ath_arena_init(&x->a, 0);
    ath_arena_init(&x->scratch, 0);
    if (ath_safetensors_open_file(&x->g, &x->a, gp) != ATH_OK || ath_model_open(&x->m, &x->a, qwen4_dir()) != ATH_OK)
        return false;
    x->tok = ath_safetensors_find(&x->g, "tokens"), x->calls = ath_safetensors_find(&x->g, "calls");
    x->lg = ath_safetensors_find(&x->g, "logits"), x->lg32 = ath_safetensors_find(&x->g, "logits32");
    if (!x->tok || !x->calls || !x->lg || !x->lg32)
        return false;
    x->N = x->tok->t.shape[0], x->nc = x->calls->t.shape[0];
    return true;
}

static void golden_close(golden *x)
{
    ath_model_close(&x->m);
    ath_safetensors_close(&x->g);
    ath_arena_free(&x->scratch);
    ath_arena_free(&x->a);
}

/* The golden calls (the prompt in one call, then the decode tokens one call
 * each, teacher forced), every token's logits into out; the prompt's time
 * and the decode tokens' mean time printed (not measurements: a report
 * makes those). */
static ath_status golden_run(golden *x, ath_state *s, const ath_exec *ex, float *out)
{
    const int64_t V = x->m.vocab_size;
    const int32_t *ids = x->tok->t.data, *sizes = x->calls->t.data;
    double tp = 0, td = 0;
    for (int64_t c = 0, done = 0; c < x->nc; done += sizes[c++]) {
        ath_tensor l;
        ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){sizes[c], V}, out + done * V, ATH_TIER_RAM));
        const double t0 = now_s();
        ATH_CHECK(ath_model_forward(&x->m, &(ath_batch){.tokens = ids + done, .n_tokens = sizes[c], .logits = &l}, s,
                                    NULL, &x->scratch, ex));
        *(c ? &td : &tp) += now_s() - t0;
    }
    printf("    prompt %d tokens %.2f s; %lld decode tokens %.1f ms each\n", sizes[0], tp, (long long)(x->nc - 1),
           x->nc > 1 ? 1e3 * td / (double)(x->nc - 1) : 0.0);
    return ATH_OK;
}

/* The draft head on the f32 reference's own rows (final32, the branches
 * before the final mix, rounded to bf16), a row per call: its guesses
 * against the reference's head on the same rows, gated as the model is. */
static bool draft_gate(golden *x, ath_state *s, const ath_exec *ex, ath_engine *e, const char *what, double ratio)
{
    const ath_safetensors_entry *l16 = ath_safetensors_find(&x->g, "mtp_logits"),
                                *l32 = ath_safetensors_find(&x->g, "mtp_logits32"),
                                *rows = ath_safetensors_find(&x->g, "final32");
    const int64_t V = x->m.vocab_size, W = x->m.draft_width, n = x->N - 1;
    if (!l16 || !l32 || !rows || x->m.n_draft_layers != 1 || rows->t.shape[0] < n || l32->t.shape[0] < n)
        return false;
    uint16_t *h = ath_arena_alloc(&x->a, (size_t)(n * W) * sizeof *h, 64);
    float *out = ath_arena_alloc(&x->a, (size_t)(n * V) * sizeof *out, 64);
    void *dev = NULL;
    if (!h || !out || (e && ath_dev_alloc(&e->dev, (size_t)(n * W) * sizeof *h, &dev) != ATH_OK))
        return false;
    for (int64_t i = 0; i < n * W; i++)
        ath_store_f32(h, ATH_DTYPE_BF16, i, ath_load_f32(rows->t.data, rows->t.dtype, i));
    ath_status st = e ? ath_copy(&e->dev, dev, h, (size_t)(n * W) * sizeof *h, ATH_STREAM_COMPUTE) : ATH_OK;
    s->n_past = (int32_t)n;   /* the head's rows are of tokens already run */
    for (int64_t p = 0; st == ATH_OK && p < n; p++) {
        ath_tensor r, l;
        st = ath_tensor_init(&r, ATH_DTYPE_BF16, 2, (int64_t[]){1, W}, (uint16_t *)(e ? dev : h) + p * W,
                             e ? ATH_TIER_VRAM : ATH_TIER_RAM);
        if (st == ATH_OK)
            st = ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, V}, out + p * V, ATH_TIER_RAM);
        if (st == ATH_OK)
            st = ath_model_draft(&x->m, &(ath_draft){.tokens = (const int32_t *)x->tok->t.data + p + 1, .hidden = &r,
                                                     .n_tokens = 1, .pos0 = (int32_t)p, .logits = &l}, s, &x->scratch, ex);
    }
    if (dev)
        ath_dev_free(&e->dev, dev);
    return st == ATH_OK && kl_gate(what, out, l32->t.data, l16->t.data, n, V, ratio);
}

/* On the CPU in bf16, the FP8 experts dequantized as the reference does:
 * the mean KL against the f32 reference no larger than the bf16
 * reference's. */
ATH_TEST(qwen4_real_golden)
{
    golden x;
    if (!golden_open(&x))
        ATH_SKIP("no Qwen4 checkpoint or golden data (ATH_QWEN4_DIR, ATH_QWEN4_GOLDEN_DIR)");
    const int64_t V = x.m.vocab_size;
    ath_pool pool;
    ATH_REQUIRE_OK(ath_pool_init(&pool, ath_pool_default_threads(), &x.a));
    ath_state s;
    ATH_REQUIRE_OK(ath_state_init(&s, &x.m, ATH_DTYPE_BF16, (int32_t)x.N, &x.a));
    float *logits = ath_arena_alloc(&x.a, (size_t)(x.N * V) * sizeof(float), 64);
    ATH_REQUIRE(logits);
    ATH_REQUIRE_OK(golden_run(&x, &s, &(ath_exec){.pool = &pool}, logits));
    ATH_EXPECT(kl_gate("CPU bf16", logits, x.lg32->t.data, x.lg->t.data, x.N, V, 1.0));
    ATH_EXPECT(draft_gate(&x, &s, &(ath_exec){.pool = &pool}, NULL, "CPU bf16, the draft head", 1.0));
    ath_pool_free(&pool);
    golden_close(&x);
}

/* On the GPU: every dense matmul weight the engine takes in Q8_0 and the
 * routed experts in Q8_0 in the tier's cache (as many as fit in device
 * memory, the others computed by the CPU from pinned memory), bf16
 * activations; the golden calls, then everything in one call: the mean KL
 * against the f32 reference within TOL_Q8_KL_RATIO of the bf16
 * reference's, for both. */
ATH_TEST(qwen4_real_golden_gpu)
{
    GPU_OR_SKIP();
    golden x;
    if (!golden_open(&x))
        ATH_SKIP("no Qwen4 checkpoint or golden data (ATH_QWEN4_DIR, ATH_QWEN4_GOLDEN_DIR)");
    const int64_t V = x.m.vocab_size;
    ath_engine e;
    const ath_place_opts po = {.slots = -1, .dense_q8 = true, .draft = true};
    double t0 = now_s();
    ATH_REQUIRE_OK(ath_engine_open_tier(&e, &x.m, 0, &po, &x.a));
    printf("    engine: %u params (%u in Q8_0), %.2f GiB; %d of %d experts per layer in device memory; %.1f s\n",
           e.n_copied, e.n_q8, (double)e.weight_bytes / 1073741824.0, e.tier->slots, e.tier->n_experts,
           now_s() - t0);
    ATH_EXPECT(e.n_q8 > 0 && e.tier->layers[0].dev_dtype == ATH_DTYPE_Q8_0_R16);
    ath_state s1, s2;
    ATH_REQUIRE_OK(ath_engine_state(&e, &s1, ATH_DTYPE_BF16, (int32_t)x.N, &x.a));
    ATH_REQUIRE_OK(ath_engine_state(&e, &s2, ATH_DTYPE_BF16, (int32_t)x.N, &x.a));
    float *l1 = ath_arena_alloc(&x.a, (size_t)(x.N * V) * sizeof(float), 64);
    float *l2 = ath_arena_alloc(&x.a, (size_t)(x.N * V) * sizeof(float), 64);
    ATH_REQUIRE(l1 && l2);
    ATH_REQUIRE_OK(golden_run(&x, &s1, &e.exec, l1));
    ath_tensor all;
    ATH_REQUIRE_OK(ath_tensor_init(&all, ATH_DTYPE_F32, 2, (int64_t[]){x.N, V}, l2, ATH_TIER_RAM));
    ATH_REQUIRE_OK(ath_model_forward(&x.m, &(ath_batch){.tokens = x.tok->t.data, .n_tokens = (int32_t)x.N, .logits = &all},
                                     &s2, NULL, &x.scratch, &e.exec));
    ATH_EXPECT(kl_gate("GPU q8_0, golden calls", l1, x.lg32->t.data, x.lg->t.data, x.N, V, TOL_Q8_KL_RATIO));
    ATH_EXPECT(kl_gate("GPU q8_0, one call", l2, x.lg32->t.data, x.lg->t.data, x.N, V, TOL_Q8_KL_RATIO));

    ATH_EXPECT(draft_gate(&x, &s1, &e.exec, &e, "GPU q8_0, the draft head", TOL_Q8_KL_RATIO));

    /* step 17: the experts of every pass streamed to the device and run on
     * the tensor cores (a prompt's path, here from one token on) */
    ATH_REQUIRE_OK(ath_moe_ws_stream_min(e.tier->ws, 1));
    ATH_REQUIRE_OK(ath_state_reset(&s2, &x.m));
    const uint64_t before = ath_moe_ws_streamed(e.tier->ws);
    ATH_REQUIRE_OK(ath_model_forward(&x.m, &(ath_batch){.tokens = x.tok->t.data, .n_tokens = (int32_t)x.N, .logits = &all},
                                     &s2, NULL, &x.scratch, &e.exec));
    printf("    %llu experts streamed\n", (unsigned long long)(ath_moe_ws_streamed(e.tier->ws) - before));
    ATH_EXPECT(ath_moe_ws_streamed(e.tier->ws) > before);
    ATH_EXPECT(kl_gate("GPU q8_0, experts streamed", l2, x.lg32->t.data, x.lg->t.data, x.N, V, TOL_Q8_KL_RATIO));
    ath_engine_close(&e);
    golden_close(&x);
}

static const ath_test_case tests[] = {
    ATH_TEST_ENTRY(qwen4_tiny_binding), ATH_TEST_ENTRY(qwen4_tiny_pieces),  ATH_TEST_ENTRY(qwen4_tiny_sparse),
    ATH_TEST_ENTRY(qwen4_tiny_gpu),     ATH_TEST_ENTRY(qwen4_tiny_decoder),
    ATH_TEST_ENTRY(qwen4_tiny_draft),   ATH_TEST_ENTRY(qwen4_tiny_spec),
    ATH_TEST_ENTRY(qwen4_real_binding), ATH_TEST_ENTRY(qwen4_real_golden),
    ATH_TEST_ENTRY(qwen4_real_golden_gpu),
};

int main(int argc, char **argv)
{
    return ath_test_main(tests, ATH_ARRAY_LEN(tests), argc, argv);
}
