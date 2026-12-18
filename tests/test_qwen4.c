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

#include "core/safetensors.h"
#include "model/model.h"
#include "models/qwen4/qwen4.h"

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
    /* the bf16 matmul weights packed (prepare): the same bits */
    float lq[NTOK * Q4_V];
    ath_state sq;
    ATH_EXPECT_OK(ath_model_prepare(&m, &a, &pool));
    ATH_REQUIRE_OK(run_pieces(&m, split, 3, &a, &scratch, &pool, &sq, lq));
    ATH_EXPECT(memcmp(lw, lq, sizeof lw) == 0);
    ATH_EXPECT(same_state(&sw, &sq, &m));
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
 * with the dense model, later ones not. */
ATH_TEST(qwen4_tiny_sparse)
{
    ath_arena a, scratch;
    ath_arena_init(&a, 0);
    ath_arena_init(&scratch, 0);
    ath_model ms, md;
    tmpdir ds, dd;
    ATH_REQUIRE_OK(open_tiny_qwen4_budget(&a, &ms, &ds, 7, false, 4));
    ATH_REQUIRE_OK(open_tiny_qwen4(&a, &md, &dd, 7, false));
    ath_pool pool;
    ATH_REQUIRE_OK(ath_pool_init(&pool, 3, &a));
    static const int whole[] = {NTOK}, split[] = {5, 1, 6}, single[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    float lw[NTOK * Q4_V], ls[NTOK * Q4_V], l1[NTOK * Q4_V], ld[NTOK * Q4_V];
    ath_state sw, ss, s1, sd;
    ATH_REQUIRE_OK(run_pieces(&ms, whole, 1, &a, &scratch, &pool, &sw, lw));
    ATH_REQUIRE_OK(run_pieces(&ms, split, 3, &a, &scratch, NULL, &ss, ls));
    ATH_REQUIRE_OK(run_pieces(&ms, single, NTOK, &a, &scratch, &pool, &s1, l1));
    ATH_REQUIRE_OK(run_pieces(&md, whole, 1, &a, &scratch, &pool, &sd, ld));
    ATH_EXPECT(memcmp(lw, ls, sizeof lw) == 0 && memcmp(lw, l1, sizeof lw) == 0);
    ATH_EXPECT(same_state(&sw, &ss, &ms) && same_state(&sw, &s1, &ms));
    ATH_EXPECT(memcmp(lw, ld, 5 * Q4_V * sizeof *lw) == 0);   /* positions 0 … 4: dense either way */
    bool differ = false;
    for (int i = 5 * Q4_V; i < NTOK * Q4_V; i++)
        differ = differ || lw[i] != ld[i];
    ATH_EXPECT(differ);
    ath_pool_free(&pool);
    ath_model_close(&ms);
    ath_model_close(&md);
    tmpdir_remove(&ds);
    tmpdir_remove(&dd);
    ath_arena_free(&scratch);
    ath_arena_free(&a);
}

/* The draft head (step C10): over the rows 0 … NTOK − 2 (the branches the
 * main pass leaves, the next tokens), all in one call, in two calls and one
 * per call give the same bits (the last row's guess and its branches), with
 * and without threads, dense and sparse. */
ATH_TEST(qwen4_tiny_draft_pieces)
{
    for (int sparse = 0; sparse < 2; sparse++) {
        ath_arena a, scratch;
        ath_arena_init(&a, 0);
        ath_arena_init(&scratch, 0);
        ath_model m;
        tmpdir d;
        ATH_REQUIRE_OK(open_tiny_qwen4_opts(&a, &m, &d, 7, false, sparse ? 4 : Q4_IXB, true));
        ath_pool pool;
        ATH_REQUIRE_OK(ath_pool_init(&pool, 3, &a));
        const int64_t W = m.draft_width;
        ath_state s;
        ATH_REQUIRE_OK(ath_state_init(&s, &m, ATH_DTYPE_BF16, NTOK, &a));
        uint16_t hid[NTOK * Q4_HC * Q4_H];
        ath_tensor hv;
        ATH_REQUIRE_OK(ath_tensor_init(&hv, ATH_DTYPE_BF16, 2, (int64_t[]){NTOK, W}, hid, ATH_TIER_RAM));
        ATH_REQUIRE_OK(ath_model_forward(&m, &(ath_batch){.tokens = TOKENS, .n_tokens = NTOK, .hidden = &hv}, &s, NULL,
                                         &scratch, &pool));
        enum { R = NTOK - 1 };
        static const int whole[] = {R}, split[] = {6, R - 6};
        float lg[3][Q4_V];
        uint16_t out[3][Q4_HC * Q4_H];
        for (int k = 0; k < 3; k++) {
            const int *sizes = k == 0 ? whole : k == 1 ? split : NULL;
            const int n_sizes = k == 0 ? 1 : k == 1 ? 2 : R;
            for (int c = 0, p0 = 0; c < n_sizes; c++) {
                const int rows = sizes ? sizes[c] : 1;
                ath_tensor hr, l, o;
                ATH_REQUIRE_OK(ath_tensor_slice(&hv, 0, p0, rows, &hr));
                ATH_REQUIRE_OK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, Q4_V}, lg[k], ATH_TIER_RAM));
                ATH_REQUIRE_OK(ath_tensor_init(&o, ATH_DTYPE_BF16, 2, (int64_t[]){1, W}, out[k], ATH_TIER_RAM));
                ATH_REQUIRE_OK(ath_model_draft(&m,
                                               &(ath_draft){.tokens = TOKENS + p0 + 1, .hidden = &hr, .n_tokens = rows,
                                                            .pos0 = p0, .logits = &l, .hidden_out = &o},
                                               &s, &scratch, k == 1 ? NULL : &pool));
                p0 += rows;
            }
        }
        ATH_EXPECT(memcmp(lg[0], lg[1], sizeof lg[0]) == 0 && memcmp(lg[0], lg[2], sizeof lg[0]) == 0);
        ATH_EXPECT(memcmp(out[0], out[1], sizeof out[0]) == 0 && memcmp(out[0], out[2], sizeof out[0]) == 0);
        ath_pool_free(&pool);
        ath_model_close(&m);
        tmpdir_remove(&d);
        ath_arena_free(&scratch);
        ath_arena_free(&a);
    }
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


/* ---- against the reference (tests/golden/dump_qwen4.py) ------------------------------ */

static double rms_of(const void *x, ath_dtype dt, int64_t n)
{
    double s = 0;
    for (int64_t i = 0; i < n; i++) {
        const double v = ath_load_f32(x, dt, i);
        s += v * v;
    }
    return n ? sqrt(s / (double)n) : 0;
}

/* max |got − want| / (|want| + rms(want)), as test_golden scores */
static double score(const float *got, const void *want, ath_dtype wdt, int64_t n)
{
    const double rms = rms_of(want, wdt, n);
    double worst = 0;
    for (int64_t i = 0; i < n; i++) {
        const double w = ath_load_f32(want, wdt, i), e = fabs(got[i] - w) / (fabs(w) + rms);
        if (!(e <= worst))
            worst = isnan(e) ? INFINITY : e;
    }
    return worst;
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

typedef struct {
    float  **res;   /* [layers + 1][N × width]: the residual entering each layer, and the final mixer */
    int64_t  row0, width;
} residuals;

static void on_residual(void *u, int32_t layer, const ath_tensor *x)
{
    residuals *r = u;
    const int64_t n = ath_tensor_numel(x);
    for (int64_t i = 0; i < n; i++)
        r->res[layer][r->row0 * r->width + i] = ath_load_f32(x->data, x->dtype, i);
}

static const char *golden4_dir(void)
{
    const char *d = getenv("ATH_QWEN4_GOLDEN_DIR");
    return d && *d ? d : "tests/golden/data/qwen4-35b-a3b";
}

/* The prompt in one call, then the decode tokens one call each (teacher
 * forced), as the reference ran them: the residual entering every layer
 * against the reference's bf16 and f32 runs, and the logits' KL against
 * the f32 run, no larger on the mean than the bf16 reference's. */
/* The mean KL of our logits [n, V] against the f32 reference's, at most the
 * bf16 reference's; printed with how many greedy choices agree. */
static bool kl_gate(const char *what, const float *ours, const float *l32, const float *l16, int64_t n, int64_t V)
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
    printf("    %s mean KL against f32: athanor %.3e (max %.3e), bf16 reference %.3e; greedy %d of %lld as f32\n", what,
           ka / (double)n, kamax, kr / (double)n, same, (long long)n);
    return ka <= kr;
}

ATH_TEST(qwen4_real_golden)
{
    char p[1024], gp[1024];
    if (ath_path_join(p, sizeof p, qwen4_dir(), "config.json") != ATH_OK || !ath_file_exists(p) ||
        ath_path_join(gp, sizeof gp, golden4_dir(), "golden.safetensors") != ATH_OK || !ath_file_exists(gp))
        ATH_SKIP("no Qwen4 checkpoint or golden data (ATH_QWEN4_DIR, ATH_QWEN4_GOLDEN_DIR)");
    ath_arena a, scratch;
    ath_arena_init(&a, 0);
    ath_arena_init(&scratch, 0);
    ath_safetensors g;
    ATH_REQUIRE_OK(ath_safetensors_open_file(&g, &a, gp));
    const ath_safetensors_entry *tok = ath_safetensors_find(&g, "tokens"), *calls = ath_safetensors_find(&g, "calls");
    const ath_safetensors_entry *lg = ath_safetensors_find(&g, "logits"), *lg32 = ath_safetensors_find(&g, "logits32");
    ATH_REQUIRE(tok && calls && lg && lg32);
    const int64_t N = tok->t.shape[0], nc = calls->t.shape[0];
    ath_model m;
    ATH_REQUIRE_OK(ath_model_open(&m, &a, qwen4_dir()));
    const int64_t V = m.vocab_size, L = m.n_layers;
    const ath_qwen4_model *q = m.family_data;
    const int64_t width = (int64_t)q->c.hc * m.hidden_size;
    ath_pool pool;
    ATH_REQUIRE_OK(ath_pool_init(&pool, ath_pool_default_threads(), &a));
    ath_state s;
    ATH_REQUIRE_OK(ath_state_init(&s, &m, ATH_DTYPE_BF16, (int32_t)N, &a));
    residuals r = {.width = width};
    r.res = ath_arena_alloc(&a, (size_t)(L + 1) * sizeof *r.res, 8);
    for (int64_t l = 0; l <= L; l++)
        r.res[l] = ath_arena_alloc(&a, (size_t)(N * width) * sizeof(float), 64);
    float *logits = ath_arena_alloc(&a, (size_t)(N * V) * sizeof(float), 64);
    /* the rows the draft head reads (the branches before the final mix) */
    uint16_t *hid = ath_arena_alloc(&a, (size_t)(N * width) * sizeof *hid, 64);
    ATH_REQUIRE(logits && hid);
    ATH_EXPECT_EQ_INT(m.draft_width, width);
    const int32_t *ids = tok->t.data, *sizes = calls->t.data;
    ath_hooks h = {.on_residual = on_residual, .u = &r};
    for (int64_t c = 0, done = 0; c < nc; done += sizes[c++]) {
        ath_tensor l, hv;
        ATH_REQUIRE_OK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){sizes[c], V}, logits + done * V, ATH_TIER_RAM));
        ATH_REQUIRE_OK(ath_tensor_init(&hv, ATH_DTYPE_BF16, 2, (int64_t[]){sizes[c], width}, hid + done * width,
                                       ATH_TIER_RAM));
        r.row0 = done;
        const double t0 = ath_clock_s();
        ATH_REQUIRE_OK(ath_model_forward(
            &m, &(ath_batch){.tokens = ids + done, .n_tokens = sizes[c], .logits = &l, .hidden = m.n_draft_layers ? &hv : NULL},
            &s, &h, &scratch, &pool));
        printf("    call %lld: %d tokens, %.2f s\n", (long long)c, sizes[c], ath_clock_s() - t0);
    }
    for (int64_t l = 0; l <= L; l++) {
        char n16[64], n32[64];
        snprintf(n16, sizeof n16, l < L ? "residual.%lld" : "final", (long long)l);
        snprintf(n32, sizeof n32, l < L ? "residual32.%lld" : "final32", (long long)l);
        const ath_safetensors_entry *w16 = ath_safetensors_find(&g, n16), *w32 = ath_safetensors_find(&g, n32);
        ATH_REQUIRE(w16 && w32);
        const double s16 = score(r.res[l], w16->t.data, w16->t.dtype, N * width);
        const double s32 = score(r.res[l], w32->t.data, w32->t.dtype, N * width);
        if (l < 4 || l % 8 == 0 || l >= L - 1)
            printf("    %-9s against bf16 %.4f, f32 %.4f\n", l < L ? n16 : "final", s16, s32);
    }
    ATH_EXPECT(kl_gate("model", logits, lg32->t.data, lg->t.data, N, V));

    /* the draft head (step C10): row p reads the branches at p and the token
     * at p + 1, one row per call (all the rows in one call give the same
     * bits: qwen4_tiny_draft_pieces) */
    const ath_safetensors_entry *ml = ath_safetensors_find(&g, "mtp_logits"), *ml32 = ath_safetensors_find(&g, "mtp_logits32");
    if (m.n_draft_layers && ml && ml32) {
        float *guess = ath_arena_alloc(&a, (size_t)(N * V) * sizeof(float), 64);
        float *r16 = ath_arena_alloc(&a, (size_t)(N * V) * sizeof(float), 64);
        float *r32 = ath_arena_alloc(&a, (size_t)(N * V) * sizeof(float), 64);
        ATH_REQUIRE(guess && r16 && r32);
        int64_t n = 0;
        for (int64_t p0 = 0; p0 < N - 1;) {
            const int64_t rows = 1, last = p0;
            ath_tensor hv, l1;
            ATH_REQUIRE_OK(ath_tensor_init(&hv, ATH_DTYPE_BF16, 2, (int64_t[]){rows, width}, hid + p0 * width,
                                           ATH_TIER_RAM));
            ATH_REQUIRE_OK(ath_tensor_init(&l1, ATH_DTYPE_F32, 2, (int64_t[]){1, V}, guess + n * V, ATH_TIER_RAM));
            ATH_REQUIRE_OK(ath_model_draft(&m,
                                           &(ath_draft){.tokens = ids + p0 + 1, .hidden = &hv, .n_tokens = (int32_t)rows,
                                                        .pos0 = (int32_t)p0, .logits = &l1},
                                           &s, &scratch, &pool));
            memcpy(r16 + n * V, (const float *)ml->t.data + last * V, (size_t)V * sizeof(float));
            memcpy(r32 + n * V, (const float *)ml32->t.data + last * V, (size_t)V * sizeof(float));
            n++;
            p0 += rows;
        }
        ATH_EXPECT(kl_gate("draft", guess, r32, r16, n, V));
    }
    ath_pool_free(&pool);
    ath_model_close(&m);
    ath_safetensors_close(&g);
    ath_arena_free(&scratch);
    ath_arena_free(&a);
}

static const ath_test_case tests[] = {
    ATH_TEST_ENTRY(qwen4_tiny_binding),
    ATH_TEST_ENTRY(qwen4_tiny_pieces),
    ATH_TEST_ENTRY(qwen4_tiny_sparse),
    ATH_TEST_ENTRY(qwen4_tiny_draft_pieces),
    ATH_TEST_ENTRY(qwen4_real_binding),
    ATH_TEST_ENTRY(qwen4_real_golden),
};

int main(int argc, char **argv)
{
    return ath_test_main(tests, ATH_ARRAY_LEN(tests), argc, argv);
}
