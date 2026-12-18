/* test_spec.c: speculative decoding with the draft head on the CPU (step
 * C6, from step 13 on main).
 *
 * The tokens of speculative decoding equal those of plain decoding, one
 * token per pass, with the same sampler and the same uniform numbers,
 * greedy and sampled: on a tiny model with a whole MTP head (its random
 * guesses are often wrong, so every path of a step runs: a guess kept, a
 * guess rejected, a pass of three tokens), with and without threads; and on
 * the real checkpoint (ATH_MODEL_DIR, Qwen3.5-0.8B; skipped without it),
 * with its weights packed as bench and chat run them, where the share of
 * guesses kept is printed. And the binding and the argument checks of the
 * draft head.
 */
#include "test.h"
#include "tiny.h"
#include "util.h"

#include "core/rng.h"
#include "infer/spec.h"
#include "model/model.h"
#include "text/bpe.h"

#include <stdlib.h>
#include <time.h>

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* The uniform numbers of a run, handed out in order. */
typedef struct {
    const double *u;
    int32_t       i, n;
} draws;

static double draw(void *p)
{
    draws *d = p;
    return d->i < d->n ? d->u[d->i++] : 0.5;
}

/* Plain decoding: the prompt, then one token per pass; token i chosen with
 * u[i]. */
static bool plain(ath_test *t_, const ath_model *m, ath_state *s, ath_pool *pool, const int32_t *ids, int32_t n,
                  const ath_sampler *p, const double *u, int32_t ng, int32_t *out)
{
    ath_arena work;
    ath_arena_init(&work, 0);
    float *lg = ath_arena_alloc(&work, (size_t)m->vocab_size * sizeof(float), 64);
    ath_tensor l;
    bool ok = lg && ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, m->vocab_size}, lg, ATH_TIER_RAM) == ATH_OK;
    ath_state_reset(s, m);
    ok = ok && ath_model_forward(m, &(ath_batch){.tokens = ids, .n_tokens = n, .logits = &l}, s, NULL, &work, pool) ==
                   ATH_OK;
    for (int32_t i = 0; ok && i < ng; i++) {
        if (i > 0)
            ok = ath_model_forward(m, &(ath_batch){.tokens = &out[i - 1], .n_tokens = 1, .logits = &l}, s, NULL, &work,
                                   pool) == ATH_OK;
        ok = ok && ath_sample_ref(&l, p, u[i], &work, &out[i]) == ATH_OK;
    }
    ath_arena_free(&work);
    ATH_EXPECT(ok);
    return ok;
}

/* Speculative decoding of the same prompt, the prompt in passes of chunk
 * tokens: the tokens, and the counts in *sp (closed by the caller). */
static bool speculative(ath_test *t_, const ath_model *m, ath_state *s, ath_pool *pool, const int32_t *ids,
                        int32_t n, int32_t chunk, const ath_sampler *p, const double *u, int32_t ng, int32_t *out,
                        ath_spec *sp, ath_arena *a)
{
    float *lg = ath_arena_alloc(a, (size_t)m->vocab_size * sizeof(float), 64);
    ath_tensor l;
    bool ok = lg && ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, m->vocab_size}, lg, ATH_TIER_RAM) == ATH_OK;
    ath_state_reset(s, m);
    ok = ok && ath_spec_open(sp, m, s, pool, p, chunk, a) == ATH_OK;
    draws d = {.u = u, .n = ng};
    ok = ok && ath_spec_feed(sp, ids, n, lg) == ATH_OK;
    ok = ok && ath_sample_ref(&l, p, draw(&d), &sp->scratch, &out[0]) == ATH_OK;
    ok = ok && ath_spec_begin(sp, out[0]) == ATH_OK;
    for (int32_t i = 1; ok && i < ng;) {
        int32_t got[2], k = 0;
        ok = ath_spec_step(sp, draw(&d), draw, &d, got, &k) == ATH_OK;
        for (int32_t j = 0; ok && j < k && i < ng; j++)
            out[i++] = got[j];
    }
    ATH_EXPECT(ok);
    return ok;
}

typedef struct {
    uint64_t passes, accepted, reruns;
} counts;

/* Plain and speculative decoding of ids, greedy then sampled: the same
 * tokens; the counts summed over the two. */
static void compare(ath_test *t_, const ath_model *m, ath_state *s, ath_pool *pool, const int32_t *ids, int32_t n,
                    int32_t chunk, int32_t ng, const char *where, counts *sum)
{
    ath_arena a;
    ath_arena_init(&a, 0);
    double *u = ath_arena_alloc(&a, (size_t)ng * sizeof *u, 64);
    int32_t *want = ath_arena_alloc(&a, (size_t)ng * sizeof *want, 64);
    int32_t *got = ath_arena_alloc(&a, (size_t)ng * sizeof *got, 64);
    ATH_REQUIRE(u && want && got);
    ath_rng rng;
    ath_rng_init(&rng, 2026);
    for (int32_t i = 0; i < ng; i++)
        u[i] = ath_rng_uniform(&rng);
    static const ath_sampler ps[] = {{0, 0, 1, 0}, {0.7f, 20, 0.8f, 0}};
    static const char *names[] = {"greedy", "T 0.7 top-k 20 top-p 0.8"};
    *sum = (counts){0};
    for (size_t k = 0; k < ATH_ARRAY_LEN(ps); k++) {
        const double t0 = now_s();
        if (!plain(t_, m, s, pool, ids, n, &ps[k], u, ng, want))
            break;
        const double t1 = now_s();
        ath_spec sp;
        const bool ok = speculative(t_, m, s, pool, ids, n, chunk, &ps[k], u, ng, got, &sp, &a);
        const double t2 = now_s();
        int32_t same = 0;
        while (ok && same < ng && got[same] == want[same])
            same++;
        if (ok)
            printf("    %s, %-24s %3d of %d tokens as plain decoding; %llu passes, %llu guesses kept (%.0f%%), "
                   "%llu reruns; %.2f s plain, %.2f s speculative\n",
                   where, names[k], same, ng, (unsigned long long)sp.passes, (unsigned long long)sp.accepted,
                   sp.passes ? 100.0 * (double)sp.accepted / (double)sp.passes : 0.0, (unsigned long long)sp.reruns,
                   t1 - t0, t2 - t1);
        ATH_EXPECT_EQ_INT(same, ng);
        if (getenv("ATH_SPEC_SHOW")) {
            for (int32_t i = 0; i < ng && i < 32; i++)
                printf(" %d", want[i]);
            printf("\n");
        }
        sum->passes += sp.passes, sum->accepted += sp.accepted, sum->reruns += sp.reruns;
        ath_spec_close(&sp);
        if (!ok)
            break;
    }
    ath_arena_free(&a);
}

/* ---- a tiny model ------------------------------------------------------------- */

typedef struct {
    tmpdir    d;
    ath_arena a;
    ath_model m;
} tiny_model;

ATH_TEST(draft_binding_tiny)
{
    tiny_model t;
    ath_arena_init(&t.a, 0);
    ATH_REQUIRE_OK(open_tiny(&t.a, &t.m, &t.d, &DRAFT, (ckpt){.seed = 3, .real_dtypes = true}, NULL));
    ATH_EXPECT_EQ_INT(t.m.n_draft_layers, 1);
    uint32_t draft = 0, unused = 0;
    for (uint32_t i = 0; i < t.m.n_params; i++) {
        const ath_param *p = &t.m.params[i];
        draft += (p->flags & ATH_P_DRAFT) != 0;
        unused += (p->flags & ATH_P_UNUSED) != 0;
        if (p->flags & ATH_P_DRAFT)
            ATH_EXPECT_EQ_INT(p->layer, t.m.n_layers);
    }
    ATH_EXPECT_EQ_INT(draft, 15);
    ATH_EXPECT_EQ_INT(unused, 2);         /* the vision tensors */
    ATH_EXPECT_EQ_INT(t.m.n_ignored, 1);  /* "mtp." is no longer ignored */
    uint32_t hidden = 0, kv = 0;
    for (uint32_t i = 0; i < t.m.n_states; i++) {
        hidden += t.m.states[i].kind == ATH_STATE_HIDDEN;
        kv += t.m.states[i].kind == ATH_STATE_KV && t.m.states[i].layer == t.m.n_layers;
    }
    ATH_EXPECT_EQ_INT(hidden, 1);
    ATH_EXPECT_EQ_INT(kv, 1);
    ath_model_close(&t.m);
    tmpdir_remove(&t.d);

    /* without mtp_num_hidden_layers the MTP tensors stay an ignored group */
    ath_model m;
    tmpdir d;
    ATH_REQUIRE_OK(open_tiny(&t.a, &m, &d, &DENSE, (ckpt){.seed = 3, .real_dtypes = true}, NULL));
    ATH_EXPECT_EQ_INT(m.n_draft_layers, 0);
    ATH_EXPECT_EQ_INT(m.n_ignored, 2);
    ath_state s;
    ATH_REQUIRE_OK(ath_state_init(&s, &m, ATH_DTYPE_BF16, 8, &t.a));
    ath_spec sp;
    ATH_EXPECT_STATUS(ath_spec_open(&sp, &m, &s, NULL, &(ath_sampler){0, 0, 1, 0}, 0, &t.a), ATH_ERR_UNSUPPORTED);
    ath_model_close(&m);
    tmpdir_remove(&d);
    ath_arena_free(&t.a);
}

ATH_TEST(spec_matches_plain_tiny)
{
    enum { NP = 9, NG = 60, CAP = 80 };
    static const int32_t prompt[NP] = {3, 1, 4, 1, 5, 9, 2, 6, 5};
    tiny_model t;
    ath_arena_init(&t.a, 0);
    ATH_REQUIRE_OK(open_tiny(&t.a, &t.m, &t.d, &DRAFT, (ckpt){.seed = 6, .real_dtypes = true}, NULL));
    ath_pool pool;
    ATH_REQUIRE_OK(ath_pool_init(&pool, 3, &t.a));
    ath_state s;
    ATH_REQUIRE_OK(ath_state_init(&s, &t.m, ATH_DTYPE_BF16, CAP, &t.a));
    counts c1, c2;
    compare(t_, &t.m, &s, NULL, prompt, NP, 4, NG, "tiny, 1 thread ", &c1);
    ATH_EXPECT_OK(ath_model_prepare(&t.m, &t.a, &pool));
    compare(t_, &t.m, &s, &pool, prompt, NP, 64, NG, "tiny, 3 threads", &c2);
    /* every path of a step ran */
    ATH_EXPECT(c1.accepted > 0 && c1.accepted < c1.passes && c1.reruns > 0);
    ATH_EXPECT(c2.accepted > 0 && c2.accepted < c2.passes && c2.reruns > 0);
    ath_pool_free(&pool);
    ath_model_close(&t.m);
    tmpdir_remove(&t.d);
    ath_arena_free(&t.a);
}

/* ---- the real checkpoint ------------------------------------------------------- */

#ifdef ATH_DEBUG
enum { MODEL_NG = 24, MODEL_CAP = 512 };   /* under ASan, at -O0, the model is slow */
#else
enum { MODEL_NG = 96, MODEL_CAP = 512 };
#endif

static const char PROMPT[] =
    "<|im_start|>user\nWrite a short story about a lighthouse keeper who finds a message in a bottle. "
    "Use simple words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

ATH_TEST(spec_matches_plain_model)
{
    char cfg[1024];
    if (!model_file(cfg, sizeof cfg, "config.json"))
        ATH_SKIP("no checkpoint (ATH_MODEL_DIR)");
    ath_arena a;
    ath_arena_init(&a, 0);
    ath_model m;
    ATH_REQUIRE_OK(ath_model_open(&m, &a, model_dir()));
    if (m.n_draft_layers < 1) {
        ath_model_close(&m);
        ath_arena_free(&a);
        ATH_SKIP("the checkpoint has no draft head");
    }
    ath_pool pool;
    ATH_REQUIRE_OK(ath_pool_init(&pool, ath_pool_default_threads(), &a));
    ATH_REQUIRE_OK(ath_model_prepare(&m, &a, &pool));
    ath_tokenizer tok;
    ATH_REQUIRE_OK(ath_model_tokenizer(&m, model_dir(), &tok, &a));
    ath_tokens ids;
    ath_tokens_init(&ids, &a);
    ath_arena work;
    ath_arena_init(&work, 0);
    ATH_REQUIRE_OK(ath_tokenizer_encode(&tok, PROMPT, sizeof PROMPT - 1, &ids, &work));
    ath_state s;
    ATH_REQUIRE_OK(ath_state_init(&s, &m, ATH_DTYPE_BF16, MODEL_CAP, &a));
    counts c;
    compare(t_, &m, &s, &pool, ids.ids, (int32_t)ids.n, 16, MODEL_NG, "model", &c);
    ATH_EXPECT(c.accepted > c.passes / 2);   /* step 13 on main: 76 % on a story */
    ath_arena_free(&work);
    ath_pool_free(&pool);
    ath_model_close(&m);
    ath_arena_free(&a);
}

ATH_TEST(draft_checks)
{
    char cfg[1024];
    if (!model_file(cfg, sizeof cfg, "config.json"))
        ATH_SKIP("no checkpoint (ATH_MODEL_DIR)");
    ath_arena a;
    ath_arena_init(&a, 0);
    ath_model m;
    ATH_REQUIRE_OK(ath_model_open(&m, &a, model_dir()));
    ATH_EXPECT_EQ_INT(m.n_draft_layers, 1);
    uint32_t draft = 0;
    for (uint32_t i = 0; i < m.n_params; i++)
        draft += (m.params[i].flags & ATH_P_DRAFT) != 0;
    ATH_EXPECT_EQ_INT(draft, 15);
    ath_state s;
    ATH_REQUIRE_OK(ath_state_init(&s, &m, ATH_DTYPE_BF16, 16, &a));
    ath_arena scratch;
    ath_arena_init(&scratch, 0);
    void *hb = ath_arena_zalloc(&a, (size_t)m.hidden_size * 2 * 4, 64);
    ath_tensor h;
    ATH_REQUIRE_OK(ath_tensor_init(&h, ATH_DTYPE_BF16, 2, (int64_t[]){2, m.hidden_size}, hb, ATH_TIER_RAM));
    const int32_t toks[2] = {1, 2};
    /* rows past the position after the ones the main model has run */
    ATH_EXPECT_STATUS(ath_model_draft(&m, &(ath_draft){.tokens = toks, .hidden = &h, .n_tokens = 2, .pos0 = 0}, &s,
                                      &scratch, NULL),
                      ATH_ERR_RANGE);
    s.n_past = 2;
    ATH_EXPECT_OK(ath_model_draft(&m, &(ath_draft){.tokens = toks, .hidden = &h, .n_tokens = 2, .pos0 = 0}, &s,
                                  &scratch, NULL));
    ath_tensor hf;
    ATH_REQUIRE_OK(ath_tensor_init(&hf, ATH_DTYPE_F32, 2, (int64_t[]){2, m.hidden_size}, hb, ATH_TIER_RAM));
    ATH_EXPECT_STATUS(ath_model_draft(&m, &(ath_draft){.tokens = toks, .hidden = &hf, .n_tokens = 2, .pos0 = 0}, &s,
                                      &scratch, NULL),
                      ATH_ERR_TYPE);
    const int32_t bad[2] = {1, 1 << 30};
    ATH_EXPECT_STATUS(ath_model_draft(&m, &(ath_draft){.tokens = bad, .hidden = &h, .n_tokens = 2, .pos0 = 0}, &s,
                                      &scratch, NULL),
                      ATH_ERR_RANGE);
    ath_arena_free(&scratch);
    ath_model_close(&m);
    ath_arena_free(&a);
}

static const ath_test_case tests[] = {
    ATH_TEST_ENTRY(draft_binding_tiny),
    ATH_TEST_ENTRY(spec_matches_plain_tiny),
    ATH_TEST_ENTRY(draft_checks),
    ATH_TEST_ENTRY(spec_matches_plain_model),
};

int main(int argc, char **argv)
{
    return ath_test_main(tests, ATH_ARRAY_LEN(tests), argc, argv);
}
