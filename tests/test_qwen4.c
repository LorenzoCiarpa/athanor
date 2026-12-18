/* test_qwen4.c: the qwen4 family (step C9).
 *
 * On a tiny synthetic Qwen4 (tests/tiny_qwen4.h: FP8 experts with scales,
 * n-gram tables in FP8 shards, the hash's constants as I64 buffers): the
 * binding (every tensor a param, the scales flagged, the MTP head ignored),
 * the hash's constants checked against the checkpoint, the state specs, and
 * the forward pass all at once = in pieces = token by token, bit for bit,
 * with and without threads. On the real checkpoint (ATH_QWEN4_DIR, default
 * models/Qwen4-35B-A3B-FP8; skipped without it): the binding and its
 * coverage.
 */
#include "test.h"
#include "tiny_qwen4.h"
#include "util.h"

#include "model/model.h"

#include <math.h>
#include <stdlib.h>

enum { NTOK = 12 };
/* eos (31) inside: the n-grams do not cross it */
static const int32_t TOKENS[NTOK] = {3, 17, 5, 9, 31, 2, 2, 26, 11, 7, 30, 4};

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
    uint32_t scales = 0, fp8 = 0, unused = 0;
    for (uint32_t i = 0; i < m.n_params; i++) {
        const ath_param *p = &m.params[i];
        scales += (p->flags & ATH_P_SCALE) != 0;
        fp8 += p->t.dtype == ATH_DTYPE_F8_E4M3;
        unused += (p->flags & ATH_P_UNUSED) != 0;
        if (p->flags & ATH_P_SCALE)   /* bound right after its weight */
            ATH_EXPECT(i > 0 && m.params[i - 1].t.dtype == ATH_DTYPE_F8_E4M3);
    }
    /* per layer 3 FP8 projections per expert, each with scales; one scale for the n-gram tables */
    ATH_EXPECT_EQ_INT(scales, Q4_LAYERS * Q4_E * 3 + 1);
    ATH_EXPECT_EQ_INT(fp8, Q4_LAYERS * Q4_E * 3 + Q4_NG_PARTS);
    ATH_EXPECT_EQ_INT(unused, 1);   /* mtp.fc_hidden */
    uint32_t n[ATH_STATE_KIND_COUNT] = {0};
    for (uint32_t i = 0; i < m.n_states; i++)
        n[m.states[i].kind]++;
    ATH_EXPECT_EQ_INT(n[ATH_STATE_KV], 3);          /* keys and values, indexer keys, compressed keys */
    ATH_EXPECT_EQ_INT(n[ATH_STATE_CONV], 3 + 1);    /* the Gated DeltaNet layers' and the n-grams' */
    ATH_EXPECT_EQ_INT(n[ATH_STATE_RECURRENT], 3);
    ATH_EXPECT_EQ_INT(n[ATH_STATE_IDS], 1);
    ath_model_close(&m);
    tmpdir_remove(&d);
    /* a hash multiplier that differs from the one config.json implies */
    ATH_EXPECT_STATUS(open_tiny_qwen4(&a, &m, &d, 1, true), ATH_ERR_FORMAT);
    tmpdir_remove(&d);
    ath_arena_free(&a);
}

static bool same_state(const ath_state *x, const ath_state *y, const ath_model *m)
{
    for (uint32_t i = 0; i < m->n_states; i++) {
        size_t b = 0;
        const ath_state_spec *sp = &m->states[i];
        const size_t es = sp->kind == ATH_STATE_RECURRENT || sp->kind == ATH_STATE_IDS ? 4 : ath_dtype_size(x->act);
        b = (size_t)(sp->fixed + sp->per_token * x->n_past) * es;
        if (sp->kind == ATH_STATE_KV) {   /* the rows written so far */
            if (memcmp(x->buf[i], y->buf[i], b))
                return false;
        } else if (memcmp(x->buf[i], y->buf[i], (size_t)(sp->fixed * (int64_t)es)))
            return false;
    }
    return x->n_past == y->n_past;
}

static ath_status run_pieces(const ath_model *m, const int *sizes, int n_sizes, ath_arena *a, ath_arena *scratch,
                             ath_pool *pool, ath_state *s, float *out)
{
    ATH_CHECK(ath_state_init(s, m, ATH_DTYPE_BF16, NTOK, a));
    int done = 0;
    for (int i = 0; i < n_sizes; i++) {
        ath_tensor l;
        ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){sizes[i], Q4_V}, out + (size_t)done * Q4_V,
                                  ATH_TIER_RAM));
        ATH_CHECK(ath_model_forward(m, &(ath_batch){.tokens = TOKENS + done, .n_tokens = sizes[i], .logits = &l}, s,
                                    NULL, scratch, pool));
        done += sizes[i];
    }
    return done == NTOK ? ATH_OK : ATH_ERR_INVALID_ARG;
}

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
    static const int whole[] = {NTOK}, split[] = {5, 1, 6}, single[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    float lw[NTOK * Q4_V], ls[NTOK * Q4_V], l1[NTOK * Q4_V], lp[NTOK * Q4_V];
    ath_state sw, ss, s1, sp;
    ATH_REQUIRE_OK(run_pieces(&m, whole, 1, &a, &scratch, NULL, &sw, lw));
    ATH_REQUIRE_OK(run_pieces(&m, split, 3, &a, &scratch, NULL, &ss, ls));
    ATH_REQUIRE_OK(run_pieces(&m, single, NTOK, &a, &scratch, NULL, &s1, l1));
    ATH_REQUIRE_OK(run_pieces(&m, split, 3, &a, &scratch, &pool, &sp, lp));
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

static const char *qwen4_dir(void)
{
    const char *d = getenv("ATH_QWEN4_DIR");
    return d && *d ? d : "models/Qwen4-35B-A3B-FP8";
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
    ath_model_close(&m);
    ath_arena_free(&a);
}

static const ath_test_case tests[] = {
    ATH_TEST_ENTRY(qwen4_tiny_binding),
    ATH_TEST_ENTRY(qwen4_tiny_pieces),
    ATH_TEST_ENTRY(qwen4_real_binding),
};

int main(int argc, char **argv)
{
    return ath_test_main(tests, ATH_ARRAY_LEN(tests), argc, argv);
}
