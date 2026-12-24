/* test_engine.c: the model on a GPU (src/infer/engine.h, step 8).
 *
 * On tiny random checkpoints (tests/tiny.h): the weights the engine copies
 * to the device, the state on the device (reset, copy, which side a pass
 * may run on), and a sequence run all at once, in pieces and one token at a
 * time, against itself and against the CPU.
 *
 * On the real checkpoint, the gate of step 8 (docs/STATUS.md): greedy
 * generation on the GPU in bf16 against the fp32 reference, 50 prompts of
 * 256 tokens (tests/golden/generate.py). At every step the engine is fed
 * the reference's token (teacher forcing) and its own choice is compared
 * with the reference's. Where the reference's top-2 margin exceeds the bf16
 * noise of the prompt, the choices must be equal; below it, rounding alone
 * may flip them. (The largest noise over all prompts, as test_forward uses
 * for its two prompts, would check fewer steps: one prompt's noise is 1.24,
 * the others' 0.17 to 0.62.)
 * As long as the choices agree, teacher forcing is free-running generation,
 * so the report also gives how many tokens the engine generates exactly as
 * the reference before the first difference.
 *
 * The CPU build runs only the check that the engine needs a GPU.
 */
#include "test.h"
#include "tiny.h"
#include "util.h"

#include "core/file.h"
#include "core/json.h"
#include "core/rng.h"
#include "infer/engine.h"
#include "model/model.h"

#include <math.h>
#include <time.h>

#define GPU_OR_SKIP()                                                             \
    do {                                                                          \
        if (ath_gpu_count() == 0)                                                 \
            ATH_SKIP(strcmp(ath_gpu_backend(), "none") == 0                       \
                         ? "built without a GPU backend (make cuda test)"         \
                         : "no usable GPU device (ATH_LOG=info shows why)");      \
    } while (0)

typedef struct {
    tmpdir    d;
    ath_arena a;
    ath_model m;
} tiny_model;

static ath_status tiny_open(tiny_model *t, uint64_t seed)
{
    ath_arena_init(&t->a, 0);
    return open_tiny(&t->a, &t->m, &t->d, &DENSE, (ckpt){.seed = seed, .real_dtypes = true}, NULL);
}

static void tiny_close(tiny_model *t)
{
    ath_model_close(&t->m);
    tmpdir_remove(&t->d);
    ath_arena_free(&t->a);
}

static size_t spec_bytes(const ath_state_spec *sp, ath_dtype act, int32_t capacity)
{
    const size_t es = ath_dtype_size(sp->kind == ATH_STATE_RECURRENT ? ATH_DTYPE_F32 : act);
    return (size_t)(sp->fixed + sp->per_token * capacity) * es;
}

/* A device buffer's bytes on the host, after the work queued before. */
static bool fetch(ath_engine *e, void *dst, const void *src, size_t n)
{
    return ath_copy(&e->dev, dst, src, n, ATH_STREAM_COMPUTE) == ATH_OK &&
           ath_stream_sync(&e->dev, ATH_STREAM_COMPUTE) == ATH_OK;
}

static ath_tensor f32_tensor(float *data, int64_t rows, int64_t cols)
{
    ath_tensor t;
    const int64_t shape[2] = {rows, cols};
    ath_tensor_init(&t, ATH_DTYPE_F32, 2, shape, data, ATH_TIER_RAM);
    return t;
}

static double score(const float *got, const float *want, int64_t n)
{
    double ss = 0, worst = 0;
    for (int64_t i = 0; i < n; i++)
        ss += (double)want[i] * want[i];
    const double rms = n ? sqrt(ss / (double)n) : 0;
    for (int64_t i = 0; i < n; i++) {
        double e = fabs((double)got[i] - want[i]) / (fabs((double)want[i]) + rms);
        if (!(e <= worst))
            worst = isnan(e) ? INFINITY : e;
    }
    return worst;
}

/* ---- without a GPU ------------------------------------------------------------- */

ATH_TEST(engine_without_gpu)
{
    if (strcmp(ath_gpu_backend(), "none") != 0)
        ATH_SKIP("this build has a GPU backend");
    tiny_model t;
    ATH_REQUIRE_OK(tiny_open(&t, 1));
    ath_engine e;
    ATH_EXPECT_STATUS(ath_engine_open(&e, &t.m, 0, &t.a), ATH_ERR_UNSUPPORTED);
    ath_engine_close(&e);   /* safe after a failed open */
    tiny_close(&t);
}

/* ---- the engine on tiny checkpoints ---------------------------------------------- */

ATH_TEST(engine_weights)
{
    GPU_OR_SKIP();
    tiny_model t;
    ATH_REQUIRE_OK(tiny_open(&t, 3));
    ath_engine e;
    ATH_REQUIRE_OK(ath_engine_open(&e, &t.m, 0, &t.a));
    uint32_t used = 0;
    uint64_t bytes = 0;
    bool same = true;
    for (uint32_t i = 0; i < t.m.n_params; i++) {
        const ath_param *p = &t.m.params[i];
        const ath_tensor *w = &e.weights[i];
        if (p->flags & ATH_P_UNUSED) {
            ATH_EXPECT(w->data == NULL);   /* the vision encoder stays on the host */
            continue;
        }
        used++;
        const size_t n = ath_tensor_nbytes(&p->t);
        bytes += n;
        ATH_EXPECT(w->tier == ATH_TIER_VRAM && w->dtype == p->t.dtype && ath_tensor_same_shape(w, &p->t));
        void *h = ath_arena_alloc(&t.a, n + 1, 64);
        ATH_REQUIRE(h && fetch(&e, h, w->data, n));
        same = same && memcmp(h, p->t.data, n) == 0;
    }
    ATH_EXPECT(same);
    ATH_EXPECT_EQ_INT(e.n_copied, used);
    ATH_EXPECT(e.weight_bytes == bytes);
    ATH_EXPECT(e.exec.dev == &e.dev && e.exec.weights == e.weights && e.exec.scratch == &e.scratch);
    ath_engine_close(&e);
    tiny_close(&t);
}

ATH_TEST(engine_state)
{
    GPU_OR_SKIP();
    tiny_model t;
    ATH_REQUIRE_OK(tiny_open(&t, 5));
    const ath_model *m = &t.m;
    ath_engine e;
    ATH_REQUIRE_OK(ath_engine_open(&e, m, 0, &t.a));
    ath_arena scratch;
    ath_arena_init(&scratch, 0);

    /* reset zeroes the fixed-size state on the device */
    ath_state s, c, h;
    ATH_REQUIRE_OK(ath_engine_state(&e, &s, ATH_DTYPE_BF16, 8, &t.a));
    ATH_EXPECT(s.dev == &e.dev);
    for (uint32_t i = 0; i < m->n_states; i++)
        ATH_EXPECT_OK(ath_memset(&e.dev, s.buf[i], 0x5a, spec_bytes(&m->states[i], s.act, s.capacity),
                                 ATH_STREAM_COMPUTE));
    s.n_past = 3;
    ATH_EXPECT_OK(ath_state_reset(&s, m));
    ATH_EXPECT(s.n_past == 0);
    bool zero = true;
    for (uint32_t i = 0; i < m->n_states; i++) {
        if (m->states[i].kind == ATH_STATE_KV)
            continue;
        const size_t n = spec_bytes(&m->states[i], s.act, s.capacity);
        unsigned char *b = ath_arena_alloc(&t.a, n + 1, 64);
        ATH_REQUIRE(b && fetch(&e, b, s.buf[i], n));
        for (size_t j = 0; j < n; j++)
            zero = zero && b[j] == 0;
    }
    ATH_EXPECT(zero);

    /* a copy on the device resumes where the original was */
    const int32_t toks[6] = {3, 15, 0, 7, 7, 2};
    float la[V], lb[V];
    ath_tensor ta = f32_tensor(la, 1, V), tb = f32_tensor(lb, 1, V);
    ATH_REQUIRE_OK(ath_engine_state(&e, &c, ATH_DTYPE_BF16, 8, &t.a));
    ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = toks, .n_tokens = 4, .logits = NULL}, &s, NULL, &scratch, &e.exec));
    ATH_REQUIRE_OK(ath_state_copy(&c, &s, m));
    ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = toks + 4, .n_tokens = 2, .logits = &ta}, &s, NULL, &scratch, &e.exec));
    ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = toks + 4, .n_tokens = 2, .logits = &tb}, &c, NULL, &scratch, &e.exec));
    ATH_EXPECT(c.n_past == 6 && memcmp(la, lb, sizeof la) == 0);

    /* a pass runs where its state is */
    ATH_REQUIRE_OK(ath_state_init(&h, m, ATH_DTYPE_BF16, 8, &t.a));
    ATH_EXPECT_STATUS(ath_model_forward(m, &(ath_batch){.tokens = toks, .n_tokens = 1, .logits = NULL}, &s, NULL, &scratch, NULL), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_model_forward(m, &(ath_batch){.tokens = toks, .n_tokens = 1, .logits = NULL}, &h, NULL, &scratch, &e.exec),
                      ATH_ERR_INVALID_ARG);
    ath_exec half = e.exec;
    half.weights = NULL;
    ATH_EXPECT_STATUS(ath_model_forward(m, &(ath_batch){.tokens = toks, .n_tokens = 1, .logits = NULL}, &s, NULL, &scratch, &half), ATH_ERR_INVALID_ARG);
    ATH_EXPECT_STATUS(ath_state_copy(&h, &s, m), ATH_ERR_INVALID_ARG);

    ath_arena_free(&scratch);
    ath_engine_close(&e);
    tiny_close(&t);
}

/* 12 tokens all at once, as 5 + 1 + 6 and one at a time, on the GPU, with
 * f32 activations: against each other and against the CPU. The kernels sum
 * in an order fixed by the shapes, except cuBLASLt, which chooses its
 * algorithm from the number of rows: a row computed in a prompt and alone
 * may differ in the last bits, so the pieces are held to a tolerance. */
ATH_TEST(engine_pieces)
{
    GPU_OR_SKIP();
    enum { NT = 12 };
    static const int32_t toks[NT] = {3, 15, 0, 7, 7, 2, 11, 9, 4, 14, 1, 8};
    static const int whole[] = {NT}, split[] = {5, 1, 6}, single[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    static const struct { const int *sizes; int n; const char *name; } runs[] = {
        {whole, 1, "at once"}, {split, 3, "5 + 1 + 6"}, {single, NT, "one at a time"}};
    tiny_model t;
    ATH_REQUIRE_OK(tiny_open(&t, 7));
    const ath_model *m = &t.m;
    ath_engine e;
    ATH_REQUIRE_OK(ath_engine_open(&e, m, 0, &t.a));
    ath_arena scratch;
    ath_arena_init(&scratch, 0);

    float cpu[NT * V], gpu[3][NT * V];
    ath_state s;
    ath_tensor lc = f32_tensor(cpu, NT, V);
    ATH_REQUIRE_OK(ath_state_init(&s, m, ATH_DTYPE_F32, NT, &t.a));
    ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = toks, .n_tokens = NT, .logits = &lc}, &s, NULL, &scratch, NULL));
    for (int r = 0; r < 3; r++) {
        ath_state g;
        ATH_REQUIRE_OK(ath_engine_state(&e, &g, ATH_DTYPE_F32, NT, &t.a));
        int done = 0;
        for (int i = 0; i < runs[r].n; i++) {
            const int n = runs[r].sizes[i];
            ath_tensor l = f32_tensor(gpu[r] + done * V, n, V);
            ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = toks + done, .n_tokens = n, .logits = &l}, &g, NULL, &scratch, &e.exec));
            done += n;
        }
        const double vs_cpu = score(gpu[r], cpu, NT * V), vs_whole = score(gpu[r], gpu[0], NT * V);
        printf("    GPU %-14s against the CPU %.2e, against the GPU at once %.2e%s\n", runs[r].name, vs_cpu, vs_whole,
               r && memcmp(gpu[r], gpu[0], sizeof gpu[0]) == 0 ? " (the same bits)" : "");
        /* the random tiny model is ill-conditioned (test_forward.c): 9.8e-6
         * measured against the CPU in step 8. Against the GPU at once,
         * 1.22e-5 since step 9: pieces of up to 8 tokens take the GEMV kernel
         * and the decode fusions, the whole prompt cuBLASLt, and the random
         * network amplifies the difference of their roundings; the real
         * checkpoint's gates are the measure (tests/README.md, Engine) */
        ATH_EXPECT(vs_cpu <= 1e-4);
        ATH_EXPECT(vs_whole <= 5e-5);
    }
    ath_arena_free(&scratch);
    ath_engine_close(&e);
    tiny_close(&t);
}

/* The decoder (step 9): a recorded and replayed decode step gives the logits
 * of the same step run directly, bit for bit, and with the same uniform
 * numbers it chooses the tokens ath_sample_ref chooses on them: on the
 * host (top-k 0), on the GPU (top-k 3) and greedy; with the KV cache in
 * bf16 and in int8 (step 14). A full state is refused. */
ATH_TEST(engine_decoder)
{
    GPU_OR_SKIP();
    enum { NP = 5, NG = 20, CAP = NP + NG };
    static const int32_t prompt[NP] = {3, 15, 0, 7, 7};
    static const ath_sampler ps[] = {{0.8f, 0, 1, 0, 0}, {0.8f, 3, 0.9f, 0, 0}, {0, 0, 1, 0, 0}};
    static const char *names[] = {"host sampling", "GPU sampling", "greedy"};
    tiny_model t;
    ATH_REQUIRE_OK(tiny_open(&t, 11));
    const ath_model *m = &t.m;
    ath_engine e;
    ATH_REQUIRE_OK(ath_engine_open(&e, m, 0, &t.a));
    ath_arena scratch;
    ath_arena_init(&scratch, 0);
    double us[NG];
    ath_rng rng;
    ath_rng_init(&rng, 5);
    for (int i = 0; i < NG; i++)
        us[i] = ath_rng_uniform(&rng);
    static float want_l[NG][V];
    for (size_t kk = 0; kk < 2 * ATH_ARRAY_LEN(ps); kk++) {
        const size_t k = kk % ATH_ARRAY_LEN(ps);
        const ath_dtype kv = kk < ATH_ARRAY_LEN(ps) ? ATH_DTYPE_BF16 : ATH_DTYPE_I8;   /* step 14: int8 KV too */
        /* directly: host logits, ath_sample_ref */
        ath_state d;
        ATH_REQUIRE_OK(ath_engine_state_kv(&e, &d, ATH_DTYPE_BF16, kv, CAP, &t.a));
        ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = prompt, .n_tokens = NP - 1}, &d, NULL, &scratch, &e.exec));
        int32_t want[NG], tok = prompt[NP - 1];
        for (int i = 0; i < NG; i++) {
            ath_tensor l = f32_tensor(want_l[i], 1, V);
            ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = &tok, .n_tokens = 1, .logits = &l}, &d, NULL, &scratch, &e.exec));
            ATH_REQUIRE_OK(ath_sample_ref(&l, &ps[k], us[i], &scratch, &tok));
            want[i] = tok;
        }
        /* the decoder: the first step direct, the second recorded, the rest replayed */
        ath_state g;
        ATH_REQUIRE_OK(ath_engine_state_kv(&e, &g, ATH_DTYPE_BF16, kv, CAP, &t.a));
        ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = prompt, .n_tokens = NP - 1}, &g, NULL, &scratch, &e.exec));
        ath_decoder dc;
        ATH_REQUIRE_OK(ath_decoder_open(&dc, &e, &g, &ps[k], &t.a));
        ATH_EXPECT(dc.gpu_sampling == (k > 0));
        int same_tokens = 0, same_logits = 0;
        tok = prompt[NP - 1];
        for (int i = 0; i < NG; i++) {
            ATH_REQUIRE_OK(ath_decoder_step(&dc, tok, us[i], &tok));
            same_tokens += tok == want[i];
            if (!dc.gpu_sampling)
                same_logits += memcmp(dc.hlogits.data, want_l[i], sizeof want_l[i]) == 0;
        }
        printf("    decoder, %-14s %-8s %d of %d tokens as directly%s\n", names[k],
               kv == ATH_DTYPE_I8 ? "int8 KV" : "", same_tokens, NG,
               dc.gpu_sampling ? "" : same_logits == NG ? ", every logit the same bits" : ", logits DIFFER");
        ATH_EXPECT(same_tokens == NG);
        ATH_EXPECT(dc.gpu_sampling || same_logits == NG);
        ATH_EXPECT(dc.g.exec != NULL);
        ATH_EXPECT_EQ_INT(g.n_past, CAP - 1);
        /* one more fits, then the state is full */
        ATH_EXPECT_OK(ath_decoder_step(&dc, tok, 0.5, &tok));
        ATH_EXPECT_STATUS(ath_decoder_step(&dc, tok, 0.5, &tok), ATH_ERR_RANGE);
        /* a reset state decodes again with the same recording */
        ATH_REQUIRE_OK(ath_state_reset(&g, m));
        ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = prompt, .n_tokens = NP - 1}, &g, NULL, &scratch, &e.exec));
        tok = prompt[NP - 1];
        int again = 0;
        for (int i = 0; i < NG; i++) {
            ATH_REQUIRE_OK(ath_decoder_step(&dc, tok, us[i], &tok));
            again += tok == want[i];
        }
        ATH_EXPECT(again == NG);
        ath_decoder_close(&dc);
    }
    ath_arena_free(&scratch);
    ath_engine_close(&e);
    tiny_close(&t);
}

/* Snapshots of device states (step 14): saved after 20 tokens, loaded into
 * a state of another capacity, the state goes on with the same logits, bit
 * for bit; with the KV cache in bf16 and in int8. The bytes are those of
 * the same state on the CPU (the layout does not depend on the side). */
ATH_TEST(engine_snapshots)
{
    GPU_OR_SKIP();
    enum { N = 20, MORE = 6 };
    static const int32_t ids[N + MORE] = {3, 15, 0, 7, 7, 2, 11, 9, 4, 14, 1, 8, 5, 6, 12, 13,
                                          10, 3, 3, 9, 1, 0, 15, 2, 8, 4};
    tiny_model t;
    ATH_REQUIRE_OK(tiny_open(&t, 13));
    const ath_model *m = &t.m;
    ath_engine e;
    ATH_REQUIRE_OK(ath_engine_open(&e, m, 0, &t.a));
    ath_arena scratch;
    ath_arena_init(&scratch, 0);
    for (int k = 0; k < 2; k++) {
        const ath_dtype kv = k ? ATH_DTYPE_I8 : ATH_DTYPE_BF16;
        ath_state a, b, h;
        ATH_REQUIRE_OK(ath_engine_state_kv(&e, &a, ATH_DTYPE_BF16, kv, 40, &t.a));
        ATH_REQUIRE_OK(ath_engine_state_kv(&e, &b, ATH_DTYPE_BF16, kv, 64, &t.a));
        ATH_REQUIRE_OK(ath_state_init_kv(&h, m, ATH_DTYPE_BF16, kv, 30, &t.a));
        ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = ids, .n_tokens = N}, &a, NULL, &scratch, &e.exec));
        const size_t bytes = ath_state_snap_bytes(m, &a);
        ATH_EXPECT(bytes > 0 && bytes == ath_state_snap_bytes(m, &(ath_state){.act = ATH_DTYPE_BF16, .kv = kv,
                                                                                 .capacity = 30, .n_past = N,
                                                                                 .buf = h.buf}));
        char *snap = malloc(bytes);
        ATH_REQUIRE(snap);
        ATH_REQUIRE_OK(ath_state_snap_save(&a, m, snap, bytes));
        ATH_REQUIRE_OK(ath_state_snap_load(&b, m, N, 0, snap, bytes));
        ATH_REQUIRE_OK(ath_state_snap_load(&h, m, N, 0, snap, bytes));   /* a host state takes it too */
        int same = 0;
        for (int i = N; i < N + MORE; i++) {
            float la[V], lb[V];
            ath_tensor ta = f32_tensor(la, 1, V), tb = f32_tensor(lb, 1, V);
            ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = ids + i, .n_tokens = 1, .logits = &ta}, &a, NULL,
                                             &scratch, &e.exec));
            ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = ids + i, .n_tokens = 1, .logits = &tb}, &b, NULL,
                                             &scratch, &e.exec));
            same += memcmp(la, lb, sizeof la) == 0;
        }
        printf("    %s KV: %zu bytes after %d tokens; %d of %d steps after the load with the same logits\n",
               k ? "int8" : "bf16", bytes, N, same, MORE);
        ATH_EXPECT_EQ_INT(same, MORE);
        free(snap);
    }
    ath_arena_free(&scratch);
    ath_engine_close(&e);
    tiny_close(&t);
}

/* The presence penalty in the decoder (step 13) against its reference: the
 * same steps run directly, the penalty applied on the host with
 * ath_presence_ref to the tokens the steps ran, then ath_sample_ref. Greedy,
 * host and GPU sampling; the same tokens, and with host sampling the same
 * logits. ath_decoder_forget starts an answer over. */
ATH_TEST(engine_decoder_presence)
{
    GPU_OR_SKIP();
    enum { NP = 5, NG = 12, CAP = NP + NG };
    static const int32_t prompt[NP] = {3, 15, 0, 7, 7};
    static const ath_sampler ps[] = {{0, 0, 1, 0, 2.0f}, {0.8f, 0, 1, 0, 0.7f}, {0.8f, 3, 0.9f, 0, -0.5f}};
    static const char *names[] = {"greedy", "host sampling", "GPU sampling"};
    tiny_model t;
    ATH_REQUIRE_OK(tiny_open(&t, 12));
    const ath_model *m = &t.m;
    ath_engine e;
    ATH_REQUIRE_OK(ath_engine_open(&e, m, 0, &t.a));
    ath_arena scratch;
    ath_arena_init(&scratch, 0);
    double us[NG];
    ath_rng rng;
    ath_rng_init(&rng, 9);
    for (int i = 0; i < NG; i++)
        us[i] = ath_rng_uniform(&rng);
    static float want_l[NG][V];
    for (size_t k = 0; k < ATH_ARRAY_LEN(ps); k++) {
        ath_state d;
        ATH_REQUIRE_OK(ath_engine_state(&e, &d, ATH_DTYPE_BF16, CAP, &t.a));
        ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = prompt, .n_tokens = NP - 1}, &d, NULL, &scratch, &e.exec));
        uint8_t seen[V] = {0};
        int32_t want[NG], tok = prompt[NP - 1];
        for (int i = 0; i < NG; i++) {
            ath_tensor l = f32_tensor(want_l[i], 1, V);
            ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = &tok, .n_tokens = 1, .logits = &l}, &d, NULL, &scratch, &e.exec));
            seen[tok] = 1;
            ATH_REQUIRE_OK(ath_presence_ref(&l, seen, ps[k].presence));
            ATH_REQUIRE_OK(ath_sample_ref(&l, &ps[k], us[i], &scratch, &tok));
            want[i] = tok;
        }
        ath_state g;
        ATH_REQUIRE_OK(ath_engine_state(&e, &g, ATH_DTYPE_BF16, CAP, &t.a));
        ath_decoder dc;
        ATH_REQUIRE_OK(ath_decoder_open(&dc, &e, &g, &ps[k], &t.a));
        int same[2] = {0, 0}, same_logits = 0;
        for (int pass = 0; pass < 2; pass++) {
            ATH_REQUIRE_OK(ath_state_reset(&g, m));
            ATH_REQUIRE_OK(ath_decoder_forget(&dc));
            ATH_REQUIRE_OK(ath_model_forward(m, &(ath_batch){.tokens = prompt, .n_tokens = NP - 1}, &g, NULL, &scratch, &e.exec));
            tok = prompt[NP - 1];
            for (int i = 0; i < NG; i++) {
                ATH_REQUIRE_OK(ath_decoder_step(&dc, tok, us[i], &tok));
                same[pass] += tok == want[i];
                if (pass == 0 && !dc.gpu_sampling)
                    same_logits += memcmp(dc.hlogits.data, want_l[i], sizeof want_l[i]) == 0;
            }
        }
        printf("    presence %-5g %-14s %d and %d of %d tokens as the reference%s\n", (double)ps[k].presence, names[k],
               same[0], same[1], NG,
               dc.gpu_sampling ? "" : same_logits == NG ? ", every logit the same bits" : ", logits DIFFER");
        ATH_EXPECT(same[0] == NG && same[1] == NG);
        ATH_EXPECT(dc.gpu_sampling || same_logits == NG);
        ath_decoder_close(&dc);
    }
    ath_arena_free(&scratch);
    ath_engine_close(&e);
    tiny_close(&t);
}

/* ---- invariant 7 on Qwen3.6-35B-A3B (step 12) ------------------------------------ */

/* The prompt's logits and those of 12 decoded steps (the decoder: the
 * first step direct, then a captured graph replayed while the experts move
 * between steps), with `slots` experts per layer in device memory. */
static bool moe_run(ath_test *t_, const ath_model *m, int32_t slots, int32_t bus, float *logits, int32_t *toks,
                    ath_arena *a)
{
    enum { NP = 40, NG = 12 };
    ath_engine e;
    const ath_place_opts po = {.slots = slots, .period = 1, .moves = 4, .bus = bus};
    if (ath_engine_open_tier(&e, m, 0, &po, a) != ATH_OK)
        return false;
    ath_arena scratch;
    ath_arena_init(&scratch, 0);
    int32_t prompt[NP];
    const int64_t ids = m->vocab_size < 151000 ? m->vocab_size : 151000;
    for (int i = 0; i < NP; i++)
        prompt[i] = (int32_t)((i * 7919 + 13) % ids);
    ath_state s;
    bool ok = ath_engine_state(&e, &s, ATH_DTYPE_BF16, NP + NG + 1, a) == ATH_OK;
    ath_tensor l = f32_tensor(logits, NP, m->vocab_size);
    ok = ok && ath_model_forward(m, &(ath_batch){.tokens = prompt, .n_tokens = NP, .logits = &l}, &s, NULL, &scratch,
                                 &e.exec) == ATH_OK;
    static const ath_sampler host_sampled = {0.8f, 0, 1, 0, 0};
    ath_decoder dc;
    ok = ok && ath_decoder_open(&dc, &e, &s, &host_sampled, a) == ATH_OK;
    int32_t tok = 42;
    for (int i = 0; ok && i < NG; i++) {
        ok = ath_decoder_step(&dc, tok, 0.25, &tok) == ATH_OK;
        memcpy(logits + (int64_t)(NP + i) * m->vocab_size, dc.hlogits.data, (size_t)m->vocab_size * sizeof(float));
        toks[i] = tok;
    }
    if (ok)
        printf("    %3d experts per layer in device memory: %llu moved during the steps\n", e.tier->slots,
               (unsigned long long)e.tier->moved);
    ath_decoder_close(&dc);
    ath_arena_free(&scratch);
    ath_engine_close(&e);
    ATH_EXPECT(ok);
    return ok;
}

/* The rule that moves experts into the slots (tier.h), without a device:
 * the experts of an earlier text give way to those of the present one, a
 * score falls to nothing however small it is, and an expert no more used
 * than another does not take its slot. */
ATH_TEST(engine_place_rule)
{
    enum { N = 8, SLOTS = 2 };
    uint32_t score[N] = {0}, uses[N] = {0};
    int32_t slot_of[N], in, out;
    uint8_t on[N];
    for (int e = 0; e < N; e++)
        slot_of[e] = e < SLOTS ? e : -1, on[e] = e < SLOTS;
    ATH_EXPECT(!ath_place_pick(score, slot_of, on, N, &in, &out));   /* nothing used yet */
    for (int i = 0; i < 40; i++) {                                    /* a text on 0 and 1 */
        uses[0]++, uses[1]++;
        ath_place_age(score, uses, N);
        ATH_EXPECT(uses[0] == 0 && !ath_place_pick(score, slot_of, on, N, &in, &out));
    }
    ATH_EXPECT(score[0] == score[1] && score[0] > 16 * ATH_PLACE_USE);
    int moves = 0, last = 0;
    for (int i = 1; i <= 400; i++) {   /* another text: 5 every other pass, 6 every fourth */
        uses[5] += i % 2 == 0, uses[6] += i % 4 == 0;
        ath_place_age(score, uses, N);
        while (ath_place_pick(score, slot_of, on, N, &in, &out)) {
            slot_of[in] = slot_of[out], slot_of[out] = -1;
            on[in] = 1, on[out] = 0;
            moves++, last = i;
        }
    }
    printf("    a new text's experts in the slots after %d passes, %d moves\n", last, moves);
    ATH_EXPECT(on[5] && on[6] && !on[0] && !on[1] && moves == 2 && last < 100);
    ATH_EXPECT(score[0] < ATH_PLACE_USE / 4);      /* 1/8 of a choice is where rounding stops it */
    for (int i = 0; i < 400; i++) {                /* 7 as much as 6, by turns: no exchange */
        uses[5] += i % 2 == 0, uses[6] += i % 4 == 0, uses[7] += i % 4 == 2;
        ath_place_age(score, uses, N);
        ATH_EXPECT(!ath_place_pick(score, slot_of, on, N, &in, &out));
    }
}

/* The same logits, bit for bit, whatever the number of experts in device
 * memory: none (every expert on the CPU), some, as many as fit; the slots
 * change between the decoder's steps. On a MoE checkpoint with Q8_0 experts
 * named by ATH_MOE_DIR (tiering places only those). Until step 15 it ran by
 * default on Qwen3.6-35B-A3B's Q8_0 GGUF, removed from the machine on
 * 2026-12-22. Qwen4-35B-A3B's FP8 checkpoint qualifies (its experts become
 * Q8_0 on the way): 0 of 12,912,640 logits differ with the moves under way
 * between steps (2026-12-22, item B; about 5 minutes, so not by default).
 * The split between CPU and GPU experts keeps its op-level test
 * (test_gpu_ops, gpu_moe_split). */
ATH_TEST(engine_moe_placement)
{
    GPU_OR_SKIP();
    const char *dir = getenv("ATH_MOE_DIR");
    if (!dir || !*dir)
        ATH_SKIP("set ATH_MOE_DIR to a MoE checkpoint with Q8_0 or FP8 experts (models/Qwen4-35B-A3B-FP8)");
    ath_arena a;
    ath_arena_init(&a, 0);
    ath_model m;
    ATH_REQUIRE_OK(ath_model_open(&m, &a, dir));
    ATH_REQUIRE(m.n_experts > 0);
    const int64_t n = (40 + 12) * (int64_t)m.vocab_size;
    float *want = ath_arena_alloc(&a, (size_t)n * sizeof(float), 64), *got = ath_arena_alloc(&a, (size_t)n * sizeof(float), 64);
    ATH_REQUIRE(want && got);
    int32_t wt[12], gt[12];
    /* 2026-12-23: and with half the experts away read over the bus (MXFP4) */
    static const int32_t slots[] = {-1, 0, 24, 24}, bus[] = {-1, -1, -1, 50};
    ATH_REQUIRE(moe_run(t_, &m, slots[0], bus[0], want, wt, &a));
    for (size_t i = 1; i < ATH_ARRAY_LEN(slots); i++) {
        ATH_REQUIRE(moe_run(t_, &m, slots[i], bus[i], got, gt, &a));
        int64_t differ = 0;
        for (int64_t k = 0; k < n; k++)
            differ += memcmp(&got[k], &want[k], sizeof(float)) != 0;
        printf("    %d experts per layer%s against as many as fit: %lld of %lld logits differ\n", slots[i],
               bus[i] > 0 ? ", half the others over the bus" : "", (long long)differ, (long long)n);
        ATH_EXPECT(differ == 0);
        ATH_EXPECT(memcmp(gt, wt, sizeof wt) == 0);
    }
    ath_model_close(&m);
    ath_arena_free(&a);
}

/* The largest logit, the lowest id among equals (the sampler's greedy rule). */
static int32_t argmax(const float *x, int64_t n)
{
    int64_t best = 0;
    for (int64_t i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    return (int32_t)best;
}

/* Step 20: several sequences in one pass (ath_model_forward_seqs) give
 * each the logits it gets alone, bit for bit, whatever the other rows and
 * their order; and the batched decoder (ath_seqdec, recorded and replayed)
 * chooses the tokens a decoder of each sequence alone chooses, with a
 * presence penalty on one of them. One prompt goes past graph_until (Mistral
 * 5: attention over the indexer's picks). On a checkpoint named by
 * ATH_SEQS_DIR whose family has forward_seqs (models/Mistral5-Nano-95B-A7B:
 * about two minutes, so not by default). */
ATH_TEST(engine_seqs)
{
    GPU_OR_SKIP();
    const char *dir = getenv("ATH_SEQS_DIR");
    if (!dir || !*dir)
        ATH_SKIP("set ATH_SEQS_DIR to a checkpoint whose family runs several sequences at once");
    enum { NS = 3, NG = 6, ND = 5 };
    ath_arena a;
    ath_arena_init(&a, 0);
    ath_model m;
    ATH_REQUIRE_OK(ath_model_open(&m, &a, dir));
    if (!m.family->forward_seqs) {
        ath_model_close(&m);
        ath_arena_free(&a);
        ATH_SKIP("the family runs one sequence at a time");
    }
    ath_engine e;
    /* room for the test's states beside the experts: Qwen4's do not fit in the default 2 GiB */
    const ath_place_opts po = {.slots = -1, .dense_q8 = true, .vram_reserve = (uint64_t)5 << 30};
    ATH_REQUIRE_OK(ath_engine_open_tier(&e, &m, 0, m.n_experts ? &po : NULL, &a));
    ath_arena scratch;
    ath_arena_init(&scratch, 0);
    const int64_t V = m.vocab_size, ids = V < 100000 ? V : 100000;
    const int32_t len[NS] = {37, 300, (m.graph_until > 0 ? m.graph_until : 500) + 5};
    ath_state A[NS], B[NS], D[NS], E[NS];
    int32_t tok[NS];
    float *want = ath_arena_alloc(&a, (size_t)(NS * V) * sizeof(float), 64);
    float *got = ath_arena_alloc(&a, (size_t)(NS * V) * sizeof(float), 64);
    int32_t *prompt = ath_arena_alloc(&a, (size_t)len[NS - 1] * sizeof(int32_t), 64);
    ATH_REQUIRE(want && got && prompt);
    for (int i = 0; i < NS; i++) {
        const int32_t cap = len[i] + NG + ND + 4;
        ATH_REQUIRE_OK(ath_engine_state(&e, &A[i], ATH_DTYPE_BF16, cap, &a));
        ATH_REQUIRE_OK(ath_engine_state(&e, &B[i], ATH_DTYPE_BF16, cap, &a));
        ATH_REQUIRE_OK(ath_engine_state(&e, &D[i], ATH_DTYPE_BF16, cap, &a));
        ATH_REQUIRE_OK(ath_engine_state(&e, &E[i], ATH_DTYPE_BF16, cap, &a));
        for (int32_t k = 0; k < len[i]; k++)
            prompt[k] = (int32_t)(((int64_t)k * 7919 + 104729 * (i + 1)) % ids);
        ath_tensor l = f32_tensor(want, 1, V);
        ATH_REQUIRE_OK(ath_model_forward(&m, &(ath_batch){.tokens = prompt, .n_tokens = len[i], .logits = &l}, &A[i],
                                         NULL, &scratch, &e.exec));
        ATH_REQUIRE_OK(ath_state_copy(&B[i], &A[i], &m));
        tok[i] = argmax(want, V);
    }
    /* the rows of each step: every sequence, some, in another order */
    static const int32_t rows[NG][NS + 1] = {{3, 0, 1, 2}, {3, 0, 1, 2}, {2, 2, 0}, {1, 1}, {3, 1, 2, 0}, {3, 0, 1, 2}};
    int64_t differ = 0, total = 0;
    for (int k = 0; k < NG; k++) {
        const int32_t n = rows[k][0];
        ath_state *bs[NS];
        int32_t bt[NS];
        for (int32_t r = 0; r < n; r++) {
            const int32_t i = rows[k][1 + r];
            ath_tensor l = f32_tensor(want + (int64_t)r * V, 1, V);
            ATH_REQUIRE_OK(ath_model_forward(&m, &(ath_batch){.tokens = &tok[i], .n_tokens = 1, .logits = &l}, &A[i],
                                             NULL, &scratch, &e.exec));
            bs[r] = &B[i];
            bt[r] = tok[i];
        }
        ath_tensor l = f32_tensor(got, n, V);
        ATH_REQUIRE_OK(ath_model_forward_seqs(&m, &(ath_batch){.tokens = bt, .n_tokens = n, .logits = &l}, bs,
                                              &scratch, &e.exec));
        for (int32_t r = 0; r < n; r++) {
            const int32_t i = rows[k][1 + r];
            ATH_EXPECT(B[i].n_past == A[i].n_past);
            for (int64_t v = 0; v < V; v++)
                differ += memcmp(&got[r * V + v], &want[r * V + v], sizeof(float)) != 0;
            total += V;
            tok[i] = argmax(want + (int64_t)r * V, V);
        }
    }
    printf("    %d sequences, prompts of %d, %d and %d tokens: %lld of %lld logits differ from each one alone\n", NS,
           len[0], len[1], len[2], (long long)differ, (long long)total);
    ATH_EXPECT(differ == 0);

    /* the batched decoder against a decoder per sequence */
    static const ath_sampler greedy = {0, 0, 1, 0, 0}, penalized = {0, 0, 1, 0, 1.5f};
    int32_t dt[NS][ND], et[NS][ND];
    for (int i = 0; i < NS; i++) {
        ATH_REQUIRE_OK(ath_state_copy(&D[i], &A[i], &m));
        ATH_REQUIRE_OK(ath_state_copy(&E[i], &A[i], &m));
        ath_decoder dc;
        ATH_REQUIRE_OK(ath_decoder_open(&dc, &e, &D[i], i == 1 ? &penalized : &greedy, &a));
        int32_t t = tok[i];
        for (int k = 0; k < ND; k++) {
            ATH_REQUIRE_OK(ath_decoder_step(&dc, t, 0.5, &t));
            dt[i][k] = t;
        }
        ath_decoder_close(&dc);
    }
    ath_seqdec sd;
    ATH_REQUIRE_OK(ath_seqdec_open(&sd, &e, 4, &a));
    ath_seq sq[NS];
    int32_t t[NS];
    double u[NS];
    for (int i = 0; i < NS; i++) {
        sq[i] = (ath_seq){.s = &E[i], .p = i == 1 ? penalized : greedy};
        ATH_REQUIRE_OK(ath_seqdec_seen(&sd, &sq[i].seen));
        t[i] = tok[i];
        u[i] = 0.5;
    }
    for (int k = 0; k < ND; k++) {
        ATH_REQUIRE_OK(ath_seqdec_step(&sd, sq, NS, t, u, t));
        for (int i = 0; i < NS; i++)
            et[i][k] = t[i];
    }
    printf("    the batched decoder: %lld steps, %lld recorded; tokens %s each decoder alone\n", (long long)sd.steps,
           (long long)sd.records, memcmp(dt, et, sizeof dt) == 0 ? "equal to" : "DIFFER from");
    ATH_EXPECT(memcmp(dt, et, sizeof dt) == 0);
    ATH_EXPECT(sd.records == 1);
    for (int i = 0; i < NS; i++)
        ath_seqdec_free_seen(&sd, sq[i].seen);
    ath_seqdec_close(&sd);
    ath_arena_free(&scratch);
    ath_engine_close(&e);
    ath_model_close(&m);
    ath_arena_free(&a);
}

/* ---- the gate: greedy generation on the real checkpoint ------------------------- */

static const char *golden_dir(void)
{
    const char *d = getenv("ATH_GOLDEN_DIR");
    return (d && *d) ? d : "tests/golden/data/qwen35-0.8b";
}

static int64_t env_int(const char *name, int64_t fallback)
{
    const char *v = getenv(name);
    return v && *v ? strtoll(v, NULL, 10) : fallback;
}

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int32_t *json_ints(ath_arena *a, const ath_json *arr, int64_t *n)
{
    *n = (int64_t)ath_json_count(arr);
    int32_t *v = ath_arena_alloc(a, (size_t)(*n ? *n : 1) * sizeof *v, _Alignof(int32_t));
    int64_t i = 0;
    for (const ath_json *x = ath_json_first(arr); v && x; x = x->next, i++) {
        int64_t t = -1;
        ath_json_to_int(x, &t);
        v[i] = (int32_t)t;
    }
    return v;
}

ATH_TEST(generate_golden)
{
    GPU_OR_SKIP();
    char path[ATH_PATH_MAX];
    if (ath_path_join(path, sizeof path, golden_dir(), "generate.json") != ATH_OK || !ath_file_exists(path))
        ATH_SKIP("no generation golden data (make golden-generate, about 20 minutes)");
    if (!model_file(path, sizeof path, "config.json"))
        ATH_SKIP("no checkpoint in $ATH_MODEL_DIR");

    ath_arena a, scratch;
    ath_arena_init(&a, 0);
    ath_arena_init(&scratch, 0);
    ath_file f = {.fd = -1};
    const ath_json *root = NULL;
    ath_model m = {.family = NULL};
    ATH_REQUIRE_OK(ath_path_join(path, sizeof path, golden_dir(), "generate.json"));
    ATH_REQUIRE_OK(ath_file_open(&f, path));
    ATH_REQUIRE_OK(ath_json_parse(&a, f.data, f.size, &root, NULL));
    ATH_REQUIRE_OK(ath_model_open(&m, &a, model_dir()));
    const ath_json *prompts = ath_json_get(root, "prompts");
    int64_t steps = 0;
    ATH_REQUIRE_OK(ath_json_to_int(ath_json_get(root, "steps"), &steps));
    const size_t n_all = ath_json_count(prompts);
    ATH_REQUIRE(n_all > 0 && steps > 0);
#ifdef ATH_DEBUG
    const int64_t n_prompts = env_int("ATH_GENERATE_PROMPTS", 2), n_steps = env_int("ATH_GENERATE_STEPS", 8);
#else
    const int64_t n_prompts = env_int("ATH_GENERATE_PROMPTS", (int64_t)n_all), n_steps = env_int("ATH_GENERATE_STEPS", steps);
#endif
    const int64_t P = n_prompts < (int64_t)n_all ? n_prompts : (int64_t)n_all, S = n_steps < steps ? n_steps : steps;
    const int64_t Vm = m.vocab_size;

    /* the bf16 noise of the greedy decision: each prompt's own is the gate;
     * the largest over every prompt is reported for comparison */
    double noise = 0;
    for (const ath_json *p = ath_json_first(prompts); p; p = p->next) {
        double v = 0;
        ATH_REQUIRE_OK(ath_json_to_double(ath_json_get(p, "noise"), &v));
        noise = fmax(noise, v);
    }

    ath_engine *e = ath_arena_zalloc(&a, sizeof *e, _Alignof(ath_engine));
    ATH_REQUIRE(e);
    ATH_REQUIRE_OK(ath_engine_open(e, &m, 0, &a));
    float *lg = ath_arena_alloc(&a, (size_t)Vm * sizeof *lg, 64);
    ATH_REQUIRE(lg);
    ath_tensor logits = f32_tensor(lg, 1, Vm);
    ath_state s;
    ATH_REQUIRE_OK(ath_engine_state(e, &s, ATH_DTYPE_BF16, 1024, &a));

    int64_t checked = 0, bad = 0, identical_prompts = 0, identical_tokens = 0, differ_below = 0, tokens_run = 0;
    int64_t max_checked = 0, max_bad = 0;   /* with the largest noise instead of each prompt's own */
    double t_decode = 0;
    int64_t i = 0;
    for (const ath_json *p = ath_json_first(prompts); p && i < P; p = p->next, i++) {
        const char *name = "?";
        ath_json_to_str(ath_json_get(p, "name"), &name, NULL);
        int64_t np, nt, nm;
        const int32_t *prompt = json_ints(&a, ath_json_get(p, "prompt_tokens"), &np);
        const int32_t *ref = json_ints(&a, ath_json_get(p, "tokens"), &nt);
        const ath_json *margins = ath_json_get(p, "margins");
        nm = (int64_t)ath_json_count(margins);
        ATH_REQUIRE(prompt && ref && np > 0 && nt >= S && nm >= S && np + S <= s.capacity);
        double own = 0;
        ath_json_to_double(ath_json_get(p, "noise"), &own);

        ATH_REQUIRE_OK(ath_state_reset(&s, &m));
        ATH_REQUIRE_OK(ath_model_forward(&m, &(ath_batch){.tokens = prompt, .n_tokens = (int32_t)np, .logits = &logits}, &s, NULL, &scratch, &e->exec));
        int64_t first_diff = -1;
        const ath_json *mj = ath_json_first(margins);
        for (int64_t k = 0; k < S; k++, mj = mj->next) {
            double margin = 0;
            ath_json_to_double(mj, &margin);
            const int32_t got = argmax(lg, Vm);
            if (margin > own)
                checked++;
            if (margin > noise) {
                max_checked++;
                max_bad += got != ref[k];
            }
            if (got != ref[k]) {
                if (first_diff < 0)
                    first_diff = k;
                if (margin > own) {
                    bad++;
                    char msg[200];
                    snprintf(msg, sizeof msg, "%s step %lld: %d, the reference %d (margin %.3f > noise %.3f)", name,
                             (long long)k, got, ref[k], margin, own);
                    ath_test_fail_(t_, __FILE__, __LINE__, msg);
                } else {
                    differ_below++;
                }
            }
            if (k + 1 < S) {   /* the reference's token: teacher forcing */
                const double t0 = now();
                ATH_REQUIRE_OK(ath_model_forward(&m, &(ath_batch){.tokens = &ref[k], .n_tokens = 1, .logits = &logits}, &s, NULL, &scratch, &e->exec));
                t_decode += now() - t0;
                tokens_run++;
            }
        }
        const int64_t same = first_diff < 0 ? S : first_diff;
        identical_tokens += same;
        identical_prompts += first_diff < 0;
        if (getenv("ATH_GENERATE_DETAIL"))
            printf("    %-20s %3lld prompt tokens, noise %.3f; the first %3lld of %lld generated tokens equal\n", name,
                   (long long)np, own, (long long)same, (long long)S);
    }
    printf("  %lld prompts, %lld steps each, bf16 on %s\n", (long long)P, (long long)S, e->dev.name);
    printf("  greedy token differs from the fp32 reference at %lld of %lld steps whose margin exceeds the prompt's noise,\n"
           "  and at %lld steps below it; generating freely, %lld of %lld prompts equal the reference for all %lld\n"
           "  tokens, %lld of %lld tokens equal before the first difference; %.0f tokens/s decoding (for the record)\n",
           (long long)bad, (long long)checked, (long long)differ_below, (long long)identical_prompts, (long long)P,
           (long long)S, (long long)identical_tokens, (long long)(P * S), tokens_run / (t_decode > 0 ? t_decode : 1));
    printf("  with the largest noise of all prompts (%.3f) instead: %lld of %lld steps above it differ\n", noise,
           (long long)max_bad, (long long)max_checked);
    ATH_EXPECT(bad == 0);
    ATH_EXPECT(checked > 0);

    ath_engine_close(e);
    ath_model_close(&m);
    ath_file_close(&f);
    ath_arena_free(&scratch);
    ath_arena_free(&a);
}

static const ath_test_case tests[] = {
    ATH_TEST_ENTRY(engine_without_gpu), ATH_TEST_ENTRY(engine_weights), ATH_TEST_ENTRY(engine_state),
    ATH_TEST_ENTRY(engine_pieces),     ATH_TEST_ENTRY(engine_decoder),
    ATH_TEST_ENTRY(engine_snapshots), ATH_TEST_ENTRY(engine_decoder_presence),      ATH_TEST_ENTRY(generate_golden),
    ATH_TEST_ENTRY(engine_place_rule), ATH_TEST_ENTRY(engine_moe_placement), ATH_TEST_ENTRY(engine_seqs),
};

int main(int argc, char **argv)
{
    return ath_test_main(tests, ATH_ARRAY_LEN(tests), argc, argv);
}
