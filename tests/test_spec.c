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
 * draft head. The same on a tiny Qwen4 with its MTP head (step C10): hidden
 * rows of its branches, the states of its n-gram layer after each token,
 * dense and sparse attention.
 */
#include "test.h"
#include "tiny.h"
#include "tiny_qwen4.h"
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

static double next_u(draws *d)
{
    return d->i < d->n ? d->u[d->i++] : 0.5;
}

static double draw(void *p, int32_t first)
{
    (void)first;
    return next_u(p);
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

/* How a speculative run went: its passes, the guesses they verified and
 * kept, and the passes that kept all, some (not none) and none of their
 * guesses. */
typedef struct {
    uint64_t passes, guesses, accepted, all, some, none;
} counts;

/* The guess over head_rows ids (0: all), chains of up to max_guesses
 * guesses cut below p_min. */
typedef struct {
    int32_t head_rows, max_guesses;
    float   p_min;
} setting;

/* Speculative decoding of the same prompt, the prompt in passes of chunk
 * tokens: the tokens, the counts in *c and the decoder's in *sp (closed by
 * the caller). */
static bool speculative(ath_test *t_, const ath_model *m, ath_state *s, ath_pool *pool, const int32_t *ids,
                        int32_t n, int32_t chunk, const ath_sampler *p, const double *u, int32_t ng, int32_t *out,
                        ath_spec *sp, ath_arena *a, const setting *set, counts *c)
{
    float *lg = ath_arena_alloc(a, (size_t)m->vocab_size * sizeof(float), 64);
    ath_tensor l;
    bool ok = lg && ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, m->vocab_size}, lg, ATH_TIER_RAM) == ATH_OK;
    ath_state_reset(s, m);
    ok = ok && ath_spec_open(sp, m, s, pool, p, chunk, a) == ATH_OK;
    if (ok)
        ath_spec_head(sp, set->head_rows), ath_spec_chain(sp, set->max_guesses, set->p_min);
    draws d = {.u = u, .n = ng};
    ok = ok && ath_spec_feed(sp, ids, n, lg) == ATH_OK;
    ok = ok && ath_sample_ref(&l, p, next_u(&d), &sp->scratch, &out[0]) == ATH_OK;
    ok = ok && ath_spec_begin(sp, out[0]) == ATH_OK;
    for (int32_t i = 1; ok && i < ng;) {
        int32_t got[ATH_SPEC_ROWS], k = 0;
        const int32_t m_guess = sp->n_guess;
        ok = ath_spec_step(sp, next_u(&d), draw, &d, got, &k) == ATH_OK;
        c->all += ok && k == m_guess + 1, c->some += ok && k > 1 && k < m_guess + 1, c->none += ok && k == 1;
        for (int32_t j = 0; ok && j < k && i < ng; j++)
            out[i++] = got[j];
    }
    c->passes += sp->passes, c->guesses += sp->guesses, c->accepted += sp->accepted;
    ATH_EXPECT(ok);
    return ok;
}

/* Plain and speculative decoding of ids, greedy then sampled: the same
 * tokens; the counts summed over the two. */
static void compare(ath_test *t_, const ath_model *m, ath_state *s, ath_pool *pool, const int32_t *ids, int32_t n,
                    int32_t chunk, int32_t ng, const char *where, counts *sum, const setting *set)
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
        counts c = {0};
        const bool ok = speculative(t_, m, s, pool, ids, n, chunk, &ps[k], u, ng, got, &sp, &a, set, &c);
        const double t2 = now_s();
        int32_t same = 0;
        while (ok && same < ng && got[same] == want[same])
            same++;
        if (ok)
            printf("    %s, %-24s %3d of %d tokens as plain decoding; %llu passes, %llu of %llu guesses kept; "
                   "passes keeping all %llu, some %llu, none %llu; %.2f s plain, %.2f s speculative\n",
                   where, names[k], same, ng, (unsigned long long)c.passes, (unsigned long long)c.accepted,
                   (unsigned long long)c.guesses, (unsigned long long)c.all, (unsigned long long)c.some,
                   (unsigned long long)c.none, t1 - t0, t2 - t1);
        ATH_EXPECT_EQ_INT(same, ng);
        if (getenv("ATH_SPEC_SHOW")) {
            for (int32_t i = 0; i < ng && i < 32; i++)
                printf(" %d", want[i]);
            printf("\n");
        }
        sum->passes += c.passes, sum->guesses += c.guesses, sum->accepted += c.accepted;
        sum->all += c.all, sum->some += c.some, sum->none += c.none;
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
    counts c1, c2, c3;
    compare(t_, &t.m, &s, NULL, prompt, NP, 4, NG, "tiny, 1 thread ", &c1, &(setting){0, 1, 0});
    ATH_EXPECT_OK(ath_model_prepare(&t.m, &t.a, &pool));
    compare(t_, &t.m, &s, &pool, prompt, NP, 64, NG, "tiny, 3 threads", &c2, &(setting){0, 1, 0});
    compare(t_, &t.m, &s, &pool, prompt, NP, 64, NG, "tiny, chains of 4", &c3, &(setting){0, 4, 0});
    /* every path of a step ran */
    ATH_EXPECT(c1.all > 0 && c1.none > 0);
    ATH_EXPECT(c2.all > 0 && c2.none > 0);
    ATH_EXPECT(c3.all > 0 && c3.some > 0 && c3.none > 0);
    ath_pool_free(&pool);
    ath_model_close(&t.m);
    tmpdir_remove(&t.d);
    ath_arena_free(&t.a);
}

/* ---- a tiny Qwen4 with its MTP head (step C10) ---------------------------------- */

ATH_TEST(qwen4_draft_binding_tiny)
{
    tiny_model t;
    ath_arena_init(&t.a, 0);
    ATH_REQUIRE_OK(open_tiny_qwen4_opts(&t.a, &t.m, &t.d, 3, false, Q4_IXB, true));
    ATH_EXPECT_EQ_INT(t.m.n_draft_layers, 1);
    ATH_EXPECT_EQ_INT(t.m.draft_width, Q4_HC * Q4_H);
    uint32_t draft = 0;
    for (uint32_t i = 0; i < t.m.n_params; i++) {
        const ath_param *p = &t.m.params[i];
        draft += (p->flags & ATH_P_DRAFT) != 0;
        if (p->flags & ATH_P_DRAFT)
            ATH_EXPECT(p->layer == -1 || p->layer == t.m.n_layers);
    }
    /* 4 inputs, the mix's 3, the layer's 2 × 4 residual, 9 attention, 5 MoE
     * and 6 per expert */
    ATH_EXPECT_EQ_INT(draft, 4 + 3 + 8 + 9 + 5 + 6 * Q4_E);
    ATH_EXPECT_EQ_INT(t.m.n_ignored, 1);   /* the vision encoder's group; "mtp." is not ignored */
    uint32_t hidden = 0, kv = 0;
    for (uint32_t i = 0; i < t.m.n_states; i++) {
        const ath_state_spec *sp = &t.m.states[i];
        hidden += sp->kind == ATH_STATE_HIDDEN && sp->fixed == Q4_HC * Q4_H;
        kv += sp->kind == ATH_STATE_KV && sp->layer == t.m.n_layers;
    }
    ATH_EXPECT_EQ_INT(hidden, 1);
    ATH_EXPECT_EQ_INT(kv, 3);   /* keys and values, the indexer's keys, the compressed keys */
    ath_model_close(&t.m);
    tmpdir_remove(&t.d);

    /* without the MTP tensors there is no draft head */
    ath_model m;
    tmpdir d;
    ATH_REQUIRE_OK(open_tiny_qwen4(&t.a, &m, &d, 3, false));
    ATH_EXPECT_EQ_INT(m.n_draft_layers, 0);
    ATH_EXPECT_EQ_INT(m.n_ignored, 2);
    ath_model_close(&m);
    tmpdir_remove(&d);
    ath_arena_free(&t.a);
}

ATH_TEST(qwen4_spec_matches_plain_tiny)
{
    enum { NP = 9, NG = 60, CAP = 80 };
    static const int32_t prompt[NP] = {3, 1, 4, 1, 5, 9, 2, 6, 5};
    for (int sparse = 0; sparse < 2; sparse++) {
        tiny_model t;
        ath_arena_init(&t.a, 0);
        ATH_REQUIRE_OK(open_tiny_qwen4_opts(&t.a, &t.m, &t.d, 6, false, sparse ? 4 : Q4_IXB, true));
        ath_pool pool;
        ATH_REQUIRE_OK(ath_pool_init(&pool, 3, &t.a));
        ath_state s;
        ATH_REQUIRE_OK(ath_state_init(&s, &t.m, ATH_DTYPE_BF16, CAP, &t.a));
        counts c1, c2, c3;
        const char *w1 = sparse ? "qwen4 sparse, 1 thread " : "qwen4, 1 thread ";
        const char *w2 = sparse ? "qwen4 sparse, 3 threads" : "qwen4, 3 threads";
        const char *w3 = sparse ? "qwen4 sparse, chains of 4" : "qwen4, chains of 4";
        compare(t_, &t.m, &s, NULL, prompt, NP, 4, NG, w1, &c1, &(setting){0, 1, 0});
        ATH_EXPECT_OK(ath_model_prepare(&t.m, &t.a, &pool));
        compare(t_, &t.m, &s, &pool, prompt, NP, 64, NG, w2, &c2, &(setting){0, 1, 0});
        compare(t_, &t.m, &s, &pool, prompt, NP, 64, NG, w3, &c3, &(setting){0, 4, 0});
        /* every path of a step ran (the tiny head's guesses are random: a
         * chain of 4 is rarely kept whole, a single guess sometimes) */
        ATH_EXPECT(c1.all > 0 && c1.none > 0);
        ATH_EXPECT(c3.some > 0 && c3.none > 0);
        ath_pool_free(&pool);
        ath_model_close(&t.m);
        tmpdir_remove(&t.d);
        ath_arena_free(&t.a);
    }
}

/* An answer that ends at a stop token (an end of text), then a second turn:
 * the stop token and a few more tokens, from where the state is, and a
 * second answer. Speculative decoding draws a uniform number only when
 * plain decoding would (ath_spec_step's next), and its state, which may
 * have run the stop token already, continues as plain decoding's: the same
 * tokens in both answers. */
typedef struct {
    draws  *d;
    int32_t stop;
    int32_t left;   /* tokens the answer may take after the pass's first */
} stopper;

static double draw_unless_stop(void *p, int32_t first)
{
    stopper *c = p;
    if (first == c->stop || c->left <= 0)
        return -1;
    c->left--;
    return next_u(c->d);
}

enum { TURN_MAX = 30 };   /* tokens of the first answer at most, as chat's --max-tokens */

/* Plain: one answer (up to the stop token, not run), then the rest of seq
 * from the state's n_past and a second answer of n2 tokens. */
static int32_t plain_turns(const ath_model *m, ath_state *s, ath_pool *pool, int32_t *seq, int32_t n, int32_t stop,
                           const int32_t *more, int32_t n_more, const ath_sampler *p, draws *d, int32_t *ans2,
                           int32_t n2)
{
    ath_arena w;
    ath_arena_init(&w, 0);
    float *lg = ath_arena_alloc(&w, (size_t)m->vocab_size * sizeof(float), 64);
    ath_tensor l;
    ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, m->vocab_size}, lg, ATH_TIER_RAM);
    ath_state_reset(s, m);
    ath_model_forward(m, &(ath_batch){.tokens = seq, .n_tokens = n, .logits = &l}, s, NULL, &w, pool);
    for (int32_t i = 0; i < TURN_MAX; i++) {
        int32_t t;
        ath_sample_ref(&l, p, next_u(d), &w, &t);
        seq[n++] = t;
        if (t == stop)
            break;
        if (i + 1 < TURN_MAX)   /* as chat: the last token of a full answer is not run */
            ath_model_forward(m, &(ath_batch){.tokens = &t, .n_tokens = 1, .logits = &l}, s, NULL, &w, pool);
    }
    memcpy(seq + n, more, (size_t)n_more * sizeof *seq);
    n += n_more;
    ath_model_forward(m, &(ath_batch){.tokens = seq + s->n_past, .n_tokens = n - s->n_past, .logits = &l}, s, NULL,
                      &w, pool);
    for (int32_t i = 0; i < n2; i++) {
        ath_sample_ref(&l, p, next_u(d), &w, &ans2[i]);
        ath_model_forward(m, &(ath_batch){.tokens = &ans2[i], .n_tokens = 1, .logits = &l}, s, NULL, &w, pool);
    }
    ath_arena_free(&w);
    return n;
}

static int32_t spec_turns(const ath_model *m, ath_state *s, ath_pool *pool, int32_t *seq, int32_t n, int32_t stop,
                          const int32_t *more, int32_t n_more, const ath_sampler *p, draws *d, int32_t *ans2,
                          int32_t n2, int32_t guesses, ath_arena *a)
{
    ath_spec sp;
    float *lg = ath_arena_alloc(a, (size_t)m->vocab_size * sizeof(float), 64);
    ath_tensor l;
    ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, m->vocab_size}, lg, ATH_TIER_RAM);
    ath_state_reset(s, m);
    if (ath_spec_open(&sp, m, s, pool, p, 0, a) != ATH_OK)
        return -1;
    ath_spec_chain(&sp, guesses, 0);
    if (ath_spec_feed(&sp, seq, n, lg) != ATH_OK)
        return -1;
    stopper c = {.d = d, .stop = stop};
    int32_t out[ATH_SPEC_ROWS] = {0}, k = 1, got = 0;
    ath_sample_ref(&l, p, next_u(d), &sp.scratch, &out[0]);
    for (bool done = false, begun = false; !done;) {
        for (int32_t j = 0; j < k && !done; j++) {
            seq[n++] = out[j];
            done = out[j] == stop || ++got >= TURN_MAX;
        }
        if (done)
            break;
        c.left = TURN_MAX - got - 1;
        if (!begun && ath_spec_begin(&sp, out[0]) != ATH_OK)
            return -1;
        begun = true;
        if (ath_spec_step(&sp, next_u(d), draw_unless_stop, &c, out, &k) != ATH_OK)
            return -1;
    }
    memcpy(seq + n, more, (size_t)n_more * sizeof *seq);
    n += n_more;
    if (ath_spec_feed(&sp, seq + s->n_past, n - s->n_past, lg) != ATH_OK)
        return -1;
    ath_sample_ref(&l, p, next_u(d), &sp.scratch, &ans2[0]);
    if (ath_spec_begin(&sp, ans2[0]) != ATH_OK)
        return -1;
    c.stop = -1;
    for (int32_t i = 1; i < n2;) {
        c.left = n2 - i - 1;
        if (ath_spec_step(&sp, next_u(d), draw_unless_stop, &c, out, &k) != ATH_OK)
            return -1;
        for (int32_t j = 0; j < k && i < n2; j++)
            ans2[i++] = out[j];
    }
    ath_spec_close(&sp);
    return n;
}

ATH_TEST(spec_stops_like_plain_tiny)
{
    enum { NP = 9, N2 = 24, CAP = 128, U = 256 };
    static const int32_t prompt[NP] = {3, 1, 4, 1, 5, 9, 2, 6, 5}, more[3] = {7, 2, 8};
    tiny_model t;
    ath_arena_init(&t.a, 0);
    ATH_REQUIRE_OK(open_tiny(&t.a, &t.m, &t.d, &DRAFT, (ckpt){.seed = 6, .real_dtypes = true}, NULL));
    ath_pool pool;
    ATH_REQUIRE_OK(ath_pool_init(&pool, 3, &t.a));
    ATH_REQUIRE_OK(ath_model_prepare(&t.m, &t.a, &pool));
    ath_state s;
    ATH_REQUIRE_OK(ath_state_init(&s, &t.m, ATH_DTYPE_BF16, CAP, &t.a));
    double u[U];
    ath_rng rng;
    ath_rng_init(&rng, 11);
    for (int32_t i = 0; i < U; i++)
        u[i] = ath_rng_uniform(&rng);
    static const ath_sampler ps[] = {{0, 0, 1, 0}, {0.7f, 20, 0.8f, 0}};
    int32_t stopped = 0;
    for (int32_t guesses = 1; guesses <= 3; guesses += 2)   /* one guess per pass, chains of 3 */
    for (size_t k = 0; k < ATH_ARRAY_LEN(ps); k++)
        for (int32_t stop = 0; stop < V; stop++) {
            int32_t seq1[CAP], seq2[CAP], a1[N2], a2[N2];
            memcpy(seq1, prompt, sizeof prompt);
            memcpy(seq2, prompt, sizeof prompt);
            draws d1 = {.u = u, .n = U}, d2 = {.u = u, .n = U};
            const int32_t n1 = plain_turns(&t.m, &s, &pool, seq1, NP, stop, more, 3, &ps[k], &d1, a1, N2);
            const int32_t n2 = spec_turns(&t.m, &s, &pool, seq2, NP, stop, more, 3, &ps[k], &d2, a2, N2, guesses, &t.a);
            ATH_EXPECT_EQ_INT(n2, n1);
            ATH_EXPECT(n1 == n2 && memcmp(seq1, seq2, (size_t)n1 * sizeof *seq1) == 0);
            ATH_EXPECT(memcmp(a1, a2, sizeof a1) == 0);
            ATH_EXPECT_EQ_INT(d2.i, d1.i);   /* the same uniform numbers drawn */
            stopped += n1 - 3 - NP < TURN_MAX;
        }
    printf("    %d of %d first answers ended on their stop token\n", stopped, (int)(4 * V));
    ATH_EXPECT(stopped > 0);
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
    compare(t_, &m, &s, &pool, ids.ids, (int32_t)ids.n, 16, MODEL_NG, "model", &c, &(setting){0, 1, 0});
    ATH_EXPECT(c.accepted > c.passes / 2);   /* step 13 on main: 58 % on a story */
    /* the guess over the ids [0, 32768) and those of the sequence (C6.5) */
    compare(t_, &m, &s, &pool, ids.ids, (int32_t)ids.n, 16, MODEL_NG, "model, 32k", &c, &(setting){32768, 1, 0});
    ATH_EXPECT(c.accepted > c.passes / 2);
    /* chains of up to 3 guesses (C7), cut below 0.5 or not */
    compare(t_, &m, &s, &pool, ids.ids, (int32_t)ids.n, 16, MODEL_NG, "model, 32k, chains of 3", &c,
            &(setting){32768, 3, 0});
    ATH_EXPECT(c.all > 0 && c.some > 0 && c.none > 0);
    compare(t_, &m, &s, &pool, ids.ids, (int32_t)ids.n, 16, MODEL_NG, "model, 32k, chains of 3 above 0.5", &c,
            &(setting){32768, 3, 0.5f});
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
    /* rows past the state's capacity (rows past n_past are guesses ahead, C7) */
    ATH_EXPECT_STATUS(ath_model_draft(&m, &(ath_draft){.tokens = toks, .hidden = &h, .n_tokens = 2, .pos0 = 15}, &s,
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
    ATH_TEST_ENTRY(spec_stops_like_plain_tiny),
    ATH_TEST_ENTRY(draft_checks),
    ATH_TEST_ENTRY(qwen4_draft_binding_tiny),
    ATH_TEST_ENTRY(qwen4_spec_matches_plain_tiny),
    ATH_TEST_ENTRY(spec_matches_plain_model),
};

int main(int argc, char **argv)
{
    return ath_test_main(tests, ATH_ARRAY_LEN(tests), argc, argv);
}
