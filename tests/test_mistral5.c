/* test_mistral5.c: the mistral5 family (step 19).
 *
 * Text, on the checkpoint's tekken.json (ATH_M5_DIR, default
 * models/Mistral5-Nano-95B-A7B) against mistral_common's ids
 * (tests/golden/text_mistral5.py; ATH_M5_GOLDEN_DIR): the tokenizer on texts
 * and every code point, whole conversations; the output parser by hand, its
 * input split at every byte. The binding of the real checkpoint.
 *
 * Forward pass, against the second implementation in torch
 * (tests/golden/dump_mistral5.py). On its tiny model (every kind of block,
 * attention sparse from the ninth token on): the CPU in f32 against the
 * residual streams and the logits, in bf16 by the KL gate, cut in pieces bit
 * for bit, with and without threads; the GPU against the CPU, and the same
 * bits with the experts all in device memory, in part, on the CPU, streamed
 * (invariant 7). On the real checkpoint: the KL gate, CPU and GPU.
 */
#include "test.h"
#include "util.h"

#include "core/file.h"
#include "core/json.h"
#include "core/safetensors.h"
#include "infer/engine.h"
#include "infer/spec.h"
#include "model/model.h"
#include "models/mistral5/mistral5.h"

#include <math.h>
#include <stdlib.h>
#include <time.h>

extern const ath_family ath_family_mistral5;

static const char *env_or(const char *name, const char *def)
{
    const char *s = getenv(name);
    return s && *s ? s : def;
}
static const char *real_dir(void) { return env_or("ATH_M5_DIR", "models/Mistral5-Nano-95B-A7B"); }
static const char *golden_dir(void) { return env_or("ATH_M5_GOLDEN_DIR", "tests/golden/data/mistral5-nano"); }

typedef struct {
    ath_arena       a, scratch;
    ath_file        mf;
    const ath_json *manifest;
    ath_safetensors data;
    ath_model       m;     /* the family alone: enough for text */
    ath_tokenizer   tok;
} text_golden;

static bool text_open(text_golden *g)
{
    memset(g, 0, sizeof *g);
    g->mf.fd = -1;
    g->m.family = &ath_family_mistral5;
    ath_arena_init(&g->a, 0);
    ath_arena_init(&g->scratch, 0);
    char tok[ATH_PATH_MAX], js[ATH_PATH_MAX], st[ATH_PATH_MAX];
    return ath_path_join(tok, sizeof tok, real_dir(), "tekken.json") == ATH_OK && ath_file_exists(tok) &&
           ath_path_join(js, sizeof js, golden_dir(), "text.json") == ATH_OK && ath_file_exists(js) &&
           ath_path_join(st, sizeof st, golden_dir(), "text.safetensors") == ATH_OK &&
           ath_file_open(&g->mf, js) == ATH_OK &&
           ath_json_parse(&g->a, g->mf.data, g->mf.size, &g->manifest, NULL) == ATH_OK &&
           ath_safetensors_open_file(&g->data, &g->a, st) == ATH_OK;
}

static void text_close(text_golden *g)
{
    if (g->data.shards)
        ath_safetensors_close(&g->data);
    if (g->mf.fd >= 0)
        ath_file_close(&g->mf);
    ath_arena_free(&g->scratch);
    ath_arena_free(&g->a);
}

#define TEXT_OR_SKIP(g)                                                                          \
    do {                                                                                         \
        if (!text_open(g)) {                                                                     \
            text_close(g);                                                                       \
            ATH_SKIP("no tekken.json or text golden data (tests/golden/text_mistral5.py)");      \
        }                                                                                        \
    } while (0)

static const void *tensor(const text_golden *g, const char *fmt, size_t i, size_t *n)
{
    char name[64];
    snprintf(name, sizeof name, fmt, i);
    const ath_safetensors_entry *e = ath_safetensors_find(&g->data, name);
    *n = e ? (size_t)ath_tensor_numel(&e->t) : 0;
    return e ? e->t.data : NULL;
}

static const char *str(const ath_json *o, const char *key)
{
    const char *s = NULL;
    ath_json_to_str(ath_json_get(o, key), &s, NULL);
    return s;
}

/* 0 if equal, else 1, with the first difference printed. */
static int differ(const text_golden *g, const char *what, const char *name, const ath_tokens *got, const int32_t *want,
                  size_t n)
{
    size_t k = 0;
    while (k < got->n && k < n && got->ids[k] == want[k])
        k++;
    if (k == n && k == got->n)
        return 0;
    size_t lg = 0, lw = 0;
    const char *tg = k < got->n ? ath_tokenizer_token(&g->tok, got->ids[k], &lg) : "";
    const char *tw = k < n ? ath_tokenizer_token(&g->tok, want[k], &lw) : "";
    printf("  %s '%s': %zu ids, want %zu; at %zu got %d [%.*s], want %d [%.*s]\n", what, name, got->n, n, k,
           k < got->n ? got->ids[k] : -1, (int)lg, tg, k < n ? want[k] : -1, (int)lw, tw);
    return 1;
}

ATH_TEST(mistral5_tokenizer)
{
    text_golden g;
    TEXT_OR_SKIP(&g);
    ATH_REQUIRE_OK(ath_model_tokenizer(&g.m, real_dir(), &g.tok, &g.a));
    ATH_EXPECT_EQ_INT(g.tok.n_tokens, 262144);
    ATH_EXPECT_EQ_INT(ath_tokenizer_added(&g.tok, "[INST]"), 3);
    int32_t eos[2];
    ath_model_stop_tokens(&g.m, &g.tok, eos);
    ATH_EXPECT_EQ_INT(eos[0], 2);
    ATH_EXPECT_EQ_INT(eos[1], -1);

    const ath_json *corpus = ath_json_get(g.manifest, "corpus");
    const size_t n_cases = ath_json_count(corpus);
    size_t i = 0, total = 0;
    int bad = 0;
    for (const ath_json *c = ath_json_first(corpus); c; c = c->next, i++) {
        size_t n_text, n_ids;
        const char *text = tensor(&g, "corpus.%zu.text", i, &n_text);
        const int32_t *ids = tensor(&g, "corpus.%zu.ids", i, &n_ids);
        ATH_REQUIRE(text && ids);
        const ath_arena_pos pos = ath_arena_mark(&g.a);
        ath_tokens out;
        ath_tokens_init(&out, &g.a);
        ATH_EXPECT_OK(ath_tokenizer_encode(&g.tok, text, n_text, &out, &g.scratch));
        if (bad < 8)
            bad += differ(&g, "text", str(c, "name"), &out, ids, n_ids);
        ath_buf back;
        ath_buf_init(&back, &g.a);
        ATH_EXPECT_OK(ath_tokenizer_decode(&g.tok, ids, n_ids, &back));
        ATH_EXPECT(back.len == n_text && (!n_text || memcmp(back.data, text, n_text) == 0));
        total += n_ids;
        ath_arena_reset(&g.a, pos);
    }
    ATH_EXPECT_EQ_INT(bad, 0);
    printf("  %zu texts, %zu tokens identical to mistral_common\n", n_cases, total);
    text_close(&g);
}

ATH_TEST(mistral5_chat)
{
    text_golden g;
    TEXT_OR_SKIP(&g);
    ATH_REQUIRE_OK(ath_model_tokenizer(&g.m, real_dir(), &g.tok, &g.a));
    size_t i = 0;
    int bad = 0, errors = 0;
    for (const ath_json *r = ath_json_first(ath_json_get(g.manifest, "templates")); r; r = r->next, i++) {
        ath_msg msgs[16] = {{0}};
        ath_tool_call calls[16][4] = {{{0}}};
        ath_tool_def tools[4] = {{0}};
        int32_t n = 0, nt = 0;
        for (const ath_json *m = ath_json_first(ath_json_get(r, "messages")); m && n < 16; m = m->next, n++) {
            const char *role = str(m, "role");
            msgs[n] = (ath_msg){.content = str(m, "content"), .reasoning = str(m, "reasoning"),
                                .tool_call_id = str(m, "tool_call_id"), .tool_calls = calls[n],
                                .role = !strcmp(role, "system") ? ATH_MSG_SYSTEM : !strcmp(role, "user") ? ATH_MSG_USER
                                        : !strcmp(role, "tool") ? ATH_MSG_TOOL : ATH_MSG_ASSISTANT};
            for (const ath_json *c = ath_json_first(ath_json_get(m, "tool_calls")); c; c = c->next)
                calls[n][msgs[n].n_tool_calls++] =
                    (ath_tool_call){.id = str(c, "id"), .name = str(c, "name"), .arguments = str(c, "arguments")};
        }
        for (const ath_json *t = ath_json_first(ath_json_get(r, "tools")); t; t = t->next, nt++)
            tools[nt] = (ath_tool_def){.name = str(t, "name"), .description = str(t, "description"),
                                       .json_schema = str(t, "json_schema")};
        const char *effort = str(r, "effort");
        uint32_t opts = ATH_CHAT_GENERATE | ATH_CHAT_THINKING;
        if (effort && !strcmp(effort, "low"))
            opts |= ATH_CHAT_EFFORT_LOW;
        if (effort && !strcmp(effort, "max"))
            opts |= ATH_CHAT_EFFORT_MAX;
        ath_buf b;
        ath_buf_init(&b, &g.a);
        const ath_status s = ath_model_chat(&g.m, msgs, n, tools, nt, opts, &b);
        if (ath_json_get(r, "error")) {
            ATH_EXPECT(s == ATH_ERR_INVALID_ARG);
            errors++;
            continue;
        }
        ATH_EXPECT_OK(s);
        size_t n_ids;
        const int32_t *ids = tensor(&g, "template.%zu.ids", i, &n_ids);
        ATH_REQUIRE(ids);
        ath_tokens out;
        ath_tokens_init(&out, &g.a);
        ATH_EXPECT_OK(ath_tokenizer_encode(&g.tok, b.data, b.len, &out, &g.scratch));
        bad += differ(&g, "conversation", str(r, "name"), &out, ids, n_ids);
    }
    ATH_EXPECT_EQ_INT(bad, 0);
    printf("  %zu conversations with mistral_common's ids, %d errors where it raises\n", i - (size_t)errors, errors);
    text_close(&g);
}

/* Events as text: T(...) text, K(...) thinking, B(name) A(...) E a call. */
static void show(ath_buf *b, const ath_out_event *ev, int32_t n, ath_out_kind *last)
{
    for (int32_t i = 0; i < n; i++) {
        const ath_out_event *e = &ev[i];
        const bool data = e->kind == ATH_OUT_TEXT || e->kind == ATH_OUT_THINKING || e->kind == ATH_OUT_TOOL_CALL_ARGS;
        if (!data || e->kind != *last)
            ath_buf_puts(b, e->kind == ATH_OUT_TEXT ? "|T:" : e->kind == ATH_OUT_THINKING ? "|K:"
                          : e->kind == ATH_OUT_TOOL_CALL_ARGS ? "|A:" : e->kind == ATH_OUT_TOOL_CALL_BEGIN ? "|B:" : "|E");
        if (data)
            ath_buf_append(b, e->data, e->len);
        else if (e->tool_name)
            ath_buf_puts(b, e->tool_name);
        *last = e->kind;
    }
}

ATH_TEST(mistral5_parse)
{
#define C "\xFF"
    static const struct { const char *in, *want; } T[] = {
        {"plain", "|T:plain"},
        {C "[THINK]hm" C "[/THINK]yes [INST] " C "</s>", "|K:hm|T:yes [INST] "},
        {C "[THINK]cut", "|K:cut"},
        {"a" C "[TOOL_CALLS]f" C "[ARGS]{\"x\": [1, \"]\"]}", "|T:a|B:f|A:{\"x\": [1, \"]\"]}|E"},
        {C "[TOOL_CALLS]f" C "[ARGS]{}" C "[TOOL_CALLS]g" C "[ARGS]{\"y\": 2}" C "</s>", "|B:f|A:{}|E|B:g|A:{\"y\": 2}|E"},
        {C "[TOOL_CALLS]f" C "[ARGS]", "|B:f|A:{}|E"},
        {C "[TOOL_CALLS]f" C "[ARGS]{\"x\": ", "|T:[TOOL_CALLS]f[ARGS]{\"x\": "},
        {C "[TOOL_CALLS]f", "|T:[TOOL_CALLS]f"},
        {C "[TOOL_CALLS]f" C "[ARGS][1]" C "[THINK]k", "|T:[TOOL_CALLS]f[ARGS][1]|K:k"},
        {"x" C "[IMG]y" C "[TOO", "|T:xy"},
    };
#undef C
    ath_model m = {.family = &ath_family_mistral5};
    ath_arena a;
    ath_arena_init(&a, 0);
    for (size_t t = 0; t < ATH_ARRAY_LEN(T); t++) {
        const size_t n = strlen(T[t].in);
        for (size_t cut = 0; cut <= n + 1; cut++) {   /* two pieces, and byte by byte */
            ath_parse_state st = {.a = &a, .opts = ATH_CHAT_THINKING};
            ath_buf b;
            ath_buf_init(&b, &a);
            ath_out_kind last = ATH_OUT_TOOL_CALL_END;
            ath_out_event ev[128];
            int32_t ne;
            for (size_t i = 0; i < n;) {
                const size_t k = cut == n + 1 ? 1 : i < cut ? cut - i : n - i;
                ATH_REQUIRE_OK(ath_model_parse(&m, &st, T[t].in + i, k, ev, (int32_t)k + 8, &ne));
                show(&b, ev, ne, &last);
                i += k;
            }
            ATH_REQUIRE_OK(ath_model_parse(&m, &st, NULL, 0, ev, 8, &ne));
            show(&b, ev, ne, &last);
            ATH_EXPECT_STR_EQ(ath_buf_str(&b), T[t].want);
        }
    }
    ath_arena_free(&a);
}

ATH_TEST(mistral5_real_binding)
{
    char p[ATH_PATH_MAX];
    for (int k = 1; k <= 4; k++) {
        char f[64];
        snprintf(f, sizeof f, "consolidated-%05d-of-00004.safetensors", k);
        if (ath_path_join(p, sizeof p, real_dir(), f) != ATH_OK || !ath_file_exists(p))
            ATH_SKIP("no complete checkpoint in $ATH_M5_DIR");
    }
    ath_arena a;
    ath_arena_init(&a, 0);
    ath_model m;
    ATH_REQUIRE_OK(ath_model_open(&m, &a, real_dir()));
    ATH_EXPECT_STR_EQ(m.family->name, "mistral5");
    ATH_EXPECT_EQ_INT(m.n_layers, 40);
    ATH_EXPECT_EQ_INT(m.n_bound, 60861);
    int32_t gdp = 0, att = 0, moe = 0, dense = 0;
    for (int32_t l = 0; l < m.n_layers; l++) {
        gdp += !strcmp(m.layers[l].mixer, "gated_deltaproduct");
        att += !strcmp(m.layers[l].mixer, "sparse_attention");
        moe += m.layers[l].n_experts == 512;
        dense += !strcmp(m.layers[l].ffn, "mlp");
    }
    ATH_EXPECT_EQ_INT(gdp, 32);
    ATH_EXPECT_EQ_INT(att, 8);
    ATH_EXPECT_EQ_INT(moe, 28);
    ATH_EXPECT_EQ_INT(dense, 4);
    ath_model_close(&m);
    ath_arena_free(&a);
}

/* ---- the forward pass ------------------------------------------------------------ */

#define GPU_OR_SKIP()                                                             \
    do {                                                                          \
        if (ath_gpu_count() == 0)                                                 \
            ATH_SKIP(strcmp(ath_gpu_backend(), "none") == 0                       \
                         ? "built without a GPU backend (make cuda test)"         \
                         : "no usable GPU device (ATH_LOG=info shows why)");      \
    } while (0)

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static const char *const PROMPTS[] = {"prose", "chat", "code"};
enum { N_PROMPTS = 3 };

/* The gate of a quantized model (tests/test_qwen4.c, TOL_Q8_KL_RATIO). The
 * reference's bf16 run rounds otherwise than ours, so also the CPU's. */
#define TOL_KL_RATIO 8.0

typedef struct {
    ath_arena       a, scratch;
    ath_safetensors g;
    ath_model       m;
    ath_pool        pool;
    bool            pool_up;
} fwd_golden;

typedef struct {
    const int32_t *ids, *calls;
    const float   *l16, *l32, *r32;   /* r32: [blocks + 1, N, 3 hidden], or NULL */
    int64_t        N, nc;
} prompt;

static bool golden_open(fwd_golden *x, const char *model, const char *golden)
{
    memset(x, 0, sizeof *x);
    char p[ATH_PATH_MAX], gp[ATH_PATH_MAX];
    if (ath_path_join(p, sizeof p, model, "params.json") != ATH_OK || !ath_file_exists(p) ||
        ath_path_join(gp, sizeof gp, golden, "golden.safetensors") != ATH_OK || !ath_file_exists(gp))
        return false;
    ath_arena_init(&x->a, 0);
    ath_arena_init(&x->scratch, 0);
    if (ath_safetensors_open_file(&x->g, &x->a, gp) != ATH_OK || ath_model_open(&x->m, &x->a, model) != ATH_OK)
        return false;
    x->pool_up = ath_pool_init(&x->pool, ath_pool_default_threads(), &x->a) == ATH_OK;
    return x->pool_up;
}

static bool tiny_open(fwd_golden *x)
{
    return golden_open(x, "tests/golden/data/tiny-mistral5/model", "tests/golden/data/tiny-mistral5");
}

static bool real_open(fwd_golden *x)
{
    char p[ATH_PATH_MAX];
    for (int k = 1; k <= 4; k++) {
        char f[64];
        snprintf(f, sizeof f, "consolidated-%05d-of-00004.safetensors", k);
        if (ath_path_join(p, sizeof p, real_dir(), f) != ATH_OK || !ath_file_exists(p))
            return false;
    }
    return golden_open(x, real_dir(), golden_dir());
}

static void golden_close(fwd_golden *x)
{
    ath_pool_free(&x->pool);
    ath_model_close(&x->m);
    ath_safetensors_close(&x->g);
    ath_arena_free(&x->scratch);
    ath_arena_free(&x->a);
}

static const ath_tensor *record(const fwd_golden *x, const char *name, const char *what)
{
    char n[64];
    snprintf(n, sizeof n, "%s.%s", name, what);
    const ath_safetensors_entry *e = ath_safetensors_find(&x->g, n);
    return e ? &e->t : NULL;
}

static bool get_prompt(const fwd_golden *x, const char *name, prompt *p)
{
    const ath_tensor *t = record(x, name, "tokens"), *c = record(x, name, "calls"), *l = record(x, name, "logits"),
                     *l32 = record(x, name, "logits32"), *r = record(x, name, "residual32");
    if (!t || !c || !l || !l32 || t->dtype != ATH_DTYPE_I32 || c->dtype != ATH_DTYPE_I32 ||
        l->dtype != ATH_DTYPE_F32 || l32->dtype != ATH_DTYPE_F32 || (r && r->dtype != ATH_DTYPE_F32) ||
        l->shape[0] != t->shape[0] || l->shape[1] != x->m.vocab_size || l32->shape[0] != t->shape[0] ||
        l32->shape[1] != x->m.vocab_size)
        return false;
    *p = (prompt){.ids = t->data, .calls = c->data, .l16 = l->data, .l32 = l32->data, .r32 = r ? r->data : NULL,
                  .N = t->shape[0], .nc = c->shape[0]};
    return true;
}

/* The tokens in calls of the given sizes, every token's logits into out. */
static ath_status run(fwd_golden *x, const prompt *p, const int32_t *sizes, int64_t nc, ath_state *s,
                      const ath_hooks *h, const ath_exec *ex, float *out, bool timed)
{
    const int64_t V = x->m.vocab_size;
    double tp = 0, td = 0;
    ATH_CHECK(ath_state_reset(s, &x->m));
    for (int64_t c = 0, done = 0; c < nc; done += sizes[c++]) {
        ath_tensor l;
        ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){sizes[c], V}, out + done * V, ATH_TIER_RAM));
        const double t0 = now_s();
        ATH_CHECK(ath_model_forward(&x->m, &(ath_batch){.tokens = p->ids + done, .n_tokens = sizes[c], .logits = &l},
                                    s, h, &x->scratch, ex));
        *(c ? &td : &tp) += now_s() - t0;
    }
    if (timed)
        printf("    first call %d tokens %.2f s; %lld more %.1f ms each\n", sizes[0], tp, (long long)(nc - 1),
               nc > 1 ? 1e3 * td / (double)(nc - 1) : 0.0);
    return ATH_OK;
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

/* The sums over all prompts: one prompt of a few tokens is a noisy gate. */
typedef struct {
    double  ours, ref, max;
    int64_t n, same;
} kl_sum;

static void kl_add(kl_sum *k, const float *ours, const prompt *p, int64_t V)
{
    for (int64_t i = 0; i < p->N; i++) {
        const float *a = p->l32 + i * V, *o = ours + i * V;
        const double d = kl_row(a, o, V);
        k->ours += d, k->ref += kl_row(a, p->l16 + i * V, V), k->max = fmax(k->max, d);
        int64_t am = 0, ar = 0;
        for (int64_t v = 1; v < V; v++) {
            am = o[v] > o[am] ? v : am;
            ar = a[v] > a[ar] ? v : ar;
        }
        k->same += am == ar;
    }
    k->n += p->N;
}

static bool kl_gate(const char *what, const kl_sum *k)
{
    printf("    %s: mean KL against f32 %.3e (max %.3e), bf16 reference %.3e (ratio %.2f, gate %.0f); greedy %lld of "
           "%lld as f32\n", what, k->ours / (double)k->n, k->max, k->ref / (double)k->n, k->ours / k->ref, TOL_KL_RATIO,
           (long long)k->same, (long long)k->n);
    return k->ours <= TOL_KL_RATIO * k->ref;   /* false for a NaN */
}

/* max |a - b| / max |b| */
static double score(const float *a, const float *b, int64_t n)
{
    double d = 0, m = 0;
    for (int64_t i = 0; i < n; i++) {
        const double e = fabs((double)a[i] - b[i]);
        d = e > d || isnan(e) ? e : d;
        m = fmax(m, fabs((double)b[i]));
    }
    return d / (m > 0 ? m : 1);
}

typedef struct {
    const float *want;
    double       worst;
    int32_t      at;
} residual_check;

static void on_residual(void *u, int32_t l, const ath_tensor *x)
{
    residual_check *c = u;
    const int64_t n = ath_tensor_numel(x);
    const double s = score(x->data, c->want + (size_t)l * (size_t)n, n);
    if (!(s <= c->worst))
        c->worst = s, c->at = l;
}

static float *floats(fwd_golden *x, int64_t n) { return ath_arena_alloc(&x->a, (size_t)n * sizeof(float), 64); }

ATH_TEST(mistral5_tiny_f32)
{
    fwd_golden x;
    if (!tiny_open(&x))
        ATH_SKIP("no tiny model (tests/golden/dump_mistral5.py --tiny)");
    const int64_t V = x.m.vocab_size;
    for (int i = 0; i < N_PROMPTS; i++) {
        prompt p;
        ATH_REQUIRE(get_prompt(&x, PROMPTS[i], &p));
        float *l = floats(&x, p.N * V);
        ath_state s;
        ATH_REQUIRE_OK(ath_state_init(&s, &x.m, ATH_DTYPE_F32, (int32_t)p.N, &x.a));
        const int32_t all = (int32_t)p.N;
        residual_check rc = {.want = p.r32};
        const ath_hooks h = {.on_residual = on_residual, .u = &rc};
        ATH_REQUIRE_OK(run(&x, &p, &all, 1, &s, p.r32 ? &h : NULL, &(ath_exec){.pool = &x.pool}, l, false));
        if (p.r32) {
            printf("    %s: residual streams within %.2e (worst before block %d)\n", PROMPTS[i], rc.worst, rc.at);
            ATH_EXPECT(rc.worst <= 1e-4);
        }
        const double e = score(l, p.l32, p.N * V);
        printf("    %s: logits within %.2e of the reference\n", PROMPTS[i], e);
        ATH_EXPECT(e <= 1e-4);
    }
    golden_close(&x);
}

ATH_TEST(mistral5_tiny_bf16)
{
    fwd_golden x;
    if (!tiny_open(&x))
        ATH_SKIP("no tiny model (tests/golden/dump_mistral5.py --tiny)");
    const int64_t V = x.m.vocab_size;
    kl_sum k = {0};
    for (int i = 0; i < N_PROMPTS; i++) {
        prompt p;
        ATH_REQUIRE(get_prompt(&x, PROMPTS[i], &p));
        float *l = floats(&x, p.N * V), *w = floats(&x, p.N * V);
        ath_state s;
        ATH_REQUIRE_OK(ath_state_init(&s, &x.m, ATH_DTYPE_BF16, (int32_t)p.N, &x.a));
        ATH_REQUIRE_OK(run(&x, &p, p.calls, p.nc, &s, NULL, &(ath_exec){.pool = &x.pool}, l, false));
        kl_add(&k, l, &p, V);
        /* other cuts, one across the first sparse token; no threads */
        const int32_t n = (int32_t)p.N, one[1] = {n}, cut[3] = {5, 1, n - 6};
        ATH_REQUIRE_OK(run(&x, &p, one, 1, &s, NULL, &(ath_exec){.pool = &x.pool}, w, false));
        ATH_EXPECT(memcmp(l, w, (size_t)(p.N * V) * sizeof *l) == 0);
        ATH_REQUIRE_OK(run(&x, &p, cut, 3, &s, NULL, &(ath_exec){0}, w, false));
        ATH_EXPECT(memcmp(l, w, (size_t)(p.N * V) * sizeof *l) == 0);
    }
    ATH_EXPECT(kl_gate("CPU bf16", &k));
    golden_close(&x);
}

ATH_TEST(mistral5_tiny_gpu)
{
    GPU_OR_SKIP();
    fwd_golden x;
    if (!tiny_open(&x))
        ATH_SKIP("no tiny model (tests/golden/dump_mistral5.py --tiny)");
    const int64_t V = x.m.vocab_size;
    static const struct { const char *name; int32_t slots; int64_t stream; } P[] = {
        {"all on the device", -1, -1}, {"4 of 16 on the device", 4, -1}, {"none on the device", 0, -1},
        {"4 of 16, the others streamed", 4, 1}};
    float *first[N_PROMPTS] = {0};
    for (size_t k = 0; k < ATH_ARRAY_LEN(P); k++) {
        ath_engine e;
        const ath_place_opts po = {.slots = P[k].slots, .stream_tokens = P[k].stream};
        ATH_REQUIRE_OK(ath_engine_open_tier(&e, &x.m, 0, &po, &x.a));
        ATH_REQUIRE(e.tier != NULL);
        ATH_EXPECT_EQ_INT(e.tier->slots, P[k].slots < 0 ? 16 : P[k].slots);
        kl_sum ks = {0};
        for (int i = 0; i < N_PROMPTS; i++) {
            prompt p;
            ATH_REQUIRE(get_prompt(&x, PROMPTS[i], &p));
            float *l = floats(&x, p.N * V);
            ath_state s;
            if (k == 0) {
                const int32_t all = (int32_t)p.N;
                ATH_REQUIRE_OK(ath_engine_state(&e, &s, ATH_DTYPE_F32, all, &x.a));
                ATH_REQUIRE_OK(run(&x, &p, &all, 1, &s, NULL, &e.exec, l, false));
                const double d = score(l, p.l32, p.N * V);
                printf("    %s, f32: logits within %.2e of the reference\n", PROMPTS[i], d);
                ATH_EXPECT(d <= 1e-4);
            }
            ATH_REQUIRE_OK(ath_engine_state(&e, &s, ATH_DTYPE_BF16, (int32_t)p.N, &x.a));
            ATH_REQUIRE_OK(run(&x, &p, p.calls, p.nc, &s, NULL, &e.exec, l, false));
            kl_add(&ks, l, &p, V);
            if (k == 0)
                first[i] = l;
            else
                ATH_EXPECT(memcmp(l, first[i], (size_t)(p.N * V) * sizeof *l) == 0);   /* invariant 7 */
        }
        if (P[k].stream > 0)
            ATH_EXPECT(ath_moe_ws_streamed(e.tier->ws) > 0);
        ATH_EXPECT(kl_gate(P[k].name, &ks));
        ath_engine_close(&e);
    }
    golden_close(&x);
}

/* The decoder's recorded graph against the same steps launched directly, the
 * logits bit for bit: from before the first sparse position (graph_until: the
 * step is recorded again there) to after it, the experts split. */
ATH_TEST(mistral5_tiny_decoder)
{
    GPU_OR_SKIP();
    fwd_golden x;
    if (!tiny_open(&x))
        ATH_SKIP("no tiny model (tests/golden/dump_mistral5.py --tiny)");
    enum { NP = 4, NG = 20 };
    const int64_t V = x.m.vocab_size;
    prompt p;
    ATH_REQUIRE(get_prompt(&x, "prose", &p) && p.N >= NP + NG);
    ATH_REQUIRE(x.m.graph_until > NP + 2 && x.m.graph_until < NP + NG - 2);
    const ath_sampler host = {0.8f, 0, 1, 0, 0};   /* sampling on the host: the logits come back */
    for (int32_t slots = -1; slots <= 4; slots += 5) {
        ath_engine e;
        ATH_REQUIRE_OK(ath_engine_open_tier(&e, &x.m, 0, &(ath_place_opts){.slots = slots, .stream_tokens = -1}, &x.a));
        ath_state s1, s2;
        ATH_REQUIRE_OK(ath_engine_state(&e, &s1, ATH_DTYPE_BF16, NP + NG, &x.a));
        ATH_REQUIRE_OK(ath_engine_state(&e, &s2, ATH_DTYPE_BF16, NP + NG, &x.a));
        int32_t sizes[NG + 1] = {NP};
        for (int i = 1; i <= NG; i++)
            sizes[i] = 1;
        float *want = floats(&x, (NP + NG) * V);
        ATH_REQUIRE_OK(run(&x, &p, sizes, NG + 1, &s1, NULL, &e.exec, want, false));
        ATH_REQUIRE_OK(ath_model_forward(&x.m, &(ath_batch){.tokens = p.ids, .n_tokens = NP}, &s2, NULL, &x.scratch,
                                         &e.exec));
        ath_decoder dc;
        ATH_REQUIRE_OK(ath_decoder_open(&dc, &e, &s2, &host, &x.a));
        int same = 0;
        for (int i = 0; i < NG; i++) {
            int32_t next;
            ATH_REQUIRE_OK(ath_decoder_step(&dc, p.ids[NP + i], 0.5, &next));
            same += memcmp(dc.hlogits.data, want + (NP + i) * V, (size_t)V * sizeof(float)) == 0;
        }
        printf("    %d of 16 experts on the device: %d of %d recorded steps as directly\n", e.tier->slots, same, NG);
        ATH_EXPECT_EQ_INT(same, NG);
        ATH_EXPECT(dc.g.exec != NULL && dc.g_pos >= x.m.graph_until);
        ath_decoder_close(&dc);
        ath_engine_close(&e);
    }
    golden_close(&x);
}

/* The draft head on every row of a prompt, one row a call, against the
 * reference's logits; on the CPU, or an engine. */
static ath_status draft_rows(fwd_golden *x, const prompt *p, ath_engine *e, ath_dtype act, float *out, float *batch)
{
    const int64_t V = x->m.vocab_size, H = x->m.hidden_size, N = p->N;
    const ath_exec cpu = {.pool = &x->pool}, *ex = e ? &e->exec : &cpu;
    ath_state s;
    ATH_CHECK(e ? ath_engine_state(e, &s, act, (int32_t)N, &x->a) : ath_state_init(&s, &x->m, act, (int32_t)N, &x->a));
    ath_tensor h, l;
    ATH_CHECK(ath_tensor_init(&h, act, 2, (int64_t[]){N, H}, NULL, e ? ATH_TIER_VRAM : ATH_TIER_RAM));
    if (e)
        ATH_CHECK(ath_dev_alloc(&e->dev, ath_tensor_nbytes(&h), &h.data));
    else if (!(h.data = ath_arena_alloc(&x->a, ath_tensor_nbytes(&h), 64)))
        return ATH_ERR_NOMEM;
    ath_status st = ath_model_forward(&x->m, &(ath_batch){.tokens = p->ids, .n_tokens = (int32_t)N, .hidden = &h}, &s,
                                      NULL, &x->scratch, ex);
    for (int64_t t = 0; st == ATH_OK && t + 1 < N; t++) {
        ath_tensor r;
        ATH_CHECK(ath_tensor_slice(&h, 0, t, 1, &r));
        ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, V}, out + t * V, ATH_TIER_RAM));
        st = ath_model_draft(&x->m, &(ath_draft){.tokens = p->ids + t + 1, .hidden = &r, .n_tokens = 1,
                                                 .pos0 = (int32_t)t, .logits = &l}, &s, &x->scratch, ex);
    }
    if (st == ATH_OK) {   /* all in one call: the last row's logits */
        ath_tensor r;
        ATH_CHECK(ath_tensor_slice(&h, 0, 0, N - 1, &r));
        ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, V}, batch, ATH_TIER_RAM));
        st = ath_model_draft(&x->m, &(ath_draft){.tokens = p->ids + 1, .hidden = &r, .n_tokens = (int32_t)N - 1,
                                                 .logits = &l}, &s, &x->scratch, ex);
    }
    if (e)
        ath_dev_free(&e->dev, h.data);
    return st;
}

ATH_TEST(mistral5_tiny_draft)
{
    fwd_golden x;
    if (!tiny_open(&x))
        ATH_SKIP("no tiny model (tests/golden/dump_mistral5.py --tiny)");
    ATH_REQUIRE(x.m.n_draft_layers == 1);
    const int64_t V = x.m.vocab_size;
    ath_engine e;
    const bool gpu = ath_gpu_count() > 0;
    if (gpu)
        ATH_REQUIRE_OK(ath_engine_open_tier(&e, &x.m, 0, &(ath_place_opts){.slots = 4, .draft = true}, &x.a));
    for (int g = 0; g <= gpu; g++)
        for (int i = 0; i < N_PROMPTS; i++) {
            prompt p;
            ATH_REQUIRE(get_prompt(&x, PROMPTS[i], &p));
            const ath_tensor *want = record(&x, PROMPTS[i], "draft32");
            ATH_REQUIRE(want && want->dtype == ATH_DTYPE_F32 && want->shape[0] == p.N - 1 && want->shape[1] == V);
            float *l = floats(&x, p.N * V), *b = floats(&x, V);
            ATH_REQUIRE_OK(draft_rows(&x, &p, g ? &e : NULL, ATH_DTYPE_F32, l, b));
            const double s = score(l, want->data, (p.N - 1) * V), sb = score(b, l + (p.N - 2) * V, V);
            printf("    %s %s, f32: draft logits within %.2e of the reference; the rows in one call %.2e\n",
                   g ? "GPU" : "CPU", PROMPTS[i], s, sb);
            ATH_EXPECT(s <= 1e-4 && sb <= 1e-5);
        }
    if (gpu)
        ath_engine_close(&e);
    golden_close(&x);
}

/* Speculative decoding gives the tokens of plain decoding, whatever the
 * guesses: greedy and sampled, across the first sparse position. */
static void spec_against_plain(ath_test *t_, fwd_golden *x, ath_engine *e, const char *where)
{
    enum { NP = 5, NG = 60 };
    const int64_t V = x->m.vocab_size;
    const ath_exec cpu = {.pool = &x->pool}, *ex = e ? &e->exec : &cpu;
    static const ath_sampler ps[] = {{0, 0, 1, 0, 0}, {0.8f, 20, 0.9f, 0, 0}};
    prompt p;
    ATH_REQUIRE(get_prompt(x, "prose", &p));
    ath_state s;
    ATH_REQUIRE_OK(e ? ath_engine_state(e, &s, ATH_DTYPE_BF16, NP + NG + 8, &x->a)
                     : ath_state_init(&s, &x->m, ATH_DTYPE_BF16, NP + NG + 8, &x->a));
    float *lg = floats(x, V);
    ath_tensor l;
    ATH_REQUIRE_OK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, V}, lg, ATH_TIER_RAM));
    for (size_t k = 0; k < ATH_ARRAY_LEN(ps); k++) {
        int32_t want[NG], got[NG + 1];
        double u[NG + 1];
        for (int i = 0; i <= NG; i++)
            u[i] = fmod(0.37 + 0.61803398875 * i, 1.0);
        ATH_REQUIRE_OK(ath_state_reset(&s, &x->m));
        for (int i = 0; i < NG; i++) {
            const ath_batch b = {.tokens = i ? &want[i - 1] : p.ids, .n_tokens = i ? 1 : NP, .logits = &l};
            ATH_REQUIRE_OK(ath_model_forward(&x->m, &b, &s, NULL, &x->scratch, ex));
            ATH_REQUIRE_OK(ath_sample_ref(&l, &ps[k], u[i], &x->scratch, &want[i]));
        }
        ath_spec sp;
        ATH_REQUIRE_OK(ath_state_reset(&s, &x->m));
        ATH_REQUIRE_OK(ath_spec_open(&sp, &x->m, &s, ex, &ps[k], 64, &x->a));
        ATH_REQUIRE_OK(ath_spec_feed(&sp, p.ids, NP, lg));
        ATH_REQUIRE_OK(ath_sample_ref(&l, &ps[k], u[0], &sp.scratch, &got[0]));
        ATH_REQUIRE_OK(ath_spec_begin(&sp, got[0]));
        for (int i = 1; i < NG;) {
            int32_t out[2], n = 0;
            ATH_REQUIRE_OK(ath_spec_step(&sp, &u[i], out, &n));
            for (int j = 0; j < n; j++)
                got[i++] = out[j];
        }
        const bool same = memcmp(got, want, sizeof want) == 0;
        printf("    %s, %s: %s as plain decoding; %llu passes, %llu of %llu guesses kept, %llu reruns\n", where,
               k ? "sampled" : "greedy", same ? "the same tokens" : "NOT the same tokens", (unsigned long long)sp.passes,
               (unsigned long long)sp.accepted, (unsigned long long)sp.guesses, (unsigned long long)sp.reruns);
        ATH_EXPECT(same);
        ath_spec_close(&sp);
    }
}

ATH_TEST(mistral5_tiny_spec)
{
    fwd_golden x;
    if (!tiny_open(&x))
        ATH_SKIP("no tiny model (tests/golden/dump_mistral5.py --tiny)");
    spec_against_plain(t_, &x, NULL, "CPU");
    if (ath_gpu_count() > 0) {
        ath_engine e;
        ATH_REQUIRE_OK(ath_engine_open_tier(&e, &x.m, 0, &(ath_place_opts){.slots = 4, .draft = true}, &x.a));
        spec_against_plain(t_, &x, &e, "GPU");
        ath_engine_close(&e);
    }
    golden_close(&x);
}

/* Every block of the real model on the reference's own input, in f32 on the
 * CPU: the streams a block leaves are compared, then replaced by the
 * reference's. Without that the two part at 1e-2 after a few blocks, as the
 * reference parts from itself when its embeddings move by 1e-7: a value
 * between two e4m3 values goes to the other. The same flips make some
 * tokens differ here, and a flip in a key or a value every later token of
 * an attention block; an op that computes something else would leave no
 * token of its blocks alone, so the gate is on how many each block keeps. */
typedef struct {
    const float *want;
    double       worst;          /* token, over the blocks                       */
    int64_t      fewest;         /* tokens within 1e-5 that some block keeps     */
    int32_t      at, off;        /* that block; the tokens past 1e-5 in all      */
} forced_check;

static void on_forced(void *u, int32_t l, const ath_tensor *x)
{
    forced_check *c = u;
    const int64_t T = x->shape[0], W = x->shape[1];
    const float *want = c->want + (size_t)l * (size_t)(T * W), *got = x->data;
    int64_t kept = 0;
    for (int64_t t = 0; t < T; t++) {
        double d = 0, m = 0;
        for (int64_t i = 0; i < W; i++)
            d += pow((double)got[t * W + i] - want[t * W + i], 2), m += pow(want[t * W + i], 2);
        const double e = sqrt(d / m);
        kept += e <= 1e-5;
        c->worst = !(e <= c->worst) ? e : c->worst;
    }
    c->off += (int32_t)(T - kept);
    if (kept < c->fewest)
        c->fewest = kept, c->at = l;
    memcpy(x->data, want, (size_t)(T * W) * sizeof(float));   /* the test's liberty: hooks only read */
}

ATH_TEST(mistral5_real_blocks)
{
    fwd_golden x;
    if (!real_open(&x))
        ATH_SKIP("no checkpoint or golden data (ATH_M5_DIR, ATH_M5_GOLDEN_DIR)");
    prompt p;
    ATH_REQUIRE(get_prompt(&x, "chat", &p) && p.r32);
    const int32_t all = (int32_t)p.N;
    ath_state s;
    ATH_REQUIRE_OK(ath_state_init(&s, &x.m, ATH_DTYPE_F32, all, &x.a));
    forced_check c = {.want = p.r32, .fewest = p.N};
    const ath_hooks h = {.on_residual = on_forced, .u = &c};
    float *l = floats(&x, p.N * x.m.vocab_size);
    ATH_REQUIRE_OK(run(&x, &p, &all, 1, &s, &h, &(ath_exec){.pool = &x.pool}, l, true));
    const double e = score(l, p.l32, p.N * x.m.vocab_size);
    const int64_t total = p.N * (x.m.n_layers + 1);
    printf("    %d blocks on the reference's input: %d of %lld tokens past 1e-5 (worst %.2e); every block keeps at "
           "least %lld of %lld (into block %d); logits within %.2e\n", x.m.n_layers, c.off, (long long)total, c.worst,
           (long long)c.fewest, (long long)p.N, c.at, e);
    ATH_EXPECT(c.fewest * 5 >= p.N && c.off * 5 <= total && c.worst <= 0.05);
    ATH_EXPECT(e <= 1e-4);
    golden_close(&x);
}

/* On the CPU in bf16, from the checkpoint's bytes. */
ATH_TEST(mistral5_real_golden)
{
    fwd_golden x;
    if (!real_open(&x))
        ATH_SKIP("no checkpoint or golden data (ATH_M5_DIR, ATH_M5_GOLDEN_DIR)");
    const int64_t V = x.m.vocab_size;
    kl_sum k = {0};
    for (int i = 0; i < N_PROMPTS; i++) {
        prompt p;
        ATH_REQUIRE(get_prompt(&x, PROMPTS[i], &p));
        float *l = floats(&x, p.N * V);
        ath_state s;
        ATH_REQUIRE_OK(ath_state_init(&s, &x.m, ATH_DTYPE_BF16, (int32_t)p.N, &x.a));
        ATH_REQUIRE_OK(run(&x, &p, p.calls, p.nc, &s, NULL, &(ath_exec){.pool = &x.pool}, l, true));
        kl_add(&k, l, &p, V);
    }
    ATH_EXPECT(kl_gate("CPU bf16", &k));
    golden_close(&x);
}

/* On the GPU, the dense weights in Q8_0 and then as published, the experts
 * where they fit; the golden calls, then the prompts streamed. */
ATH_TEST(mistral5_real_golden_gpu)
{
    GPU_OR_SKIP();
    fwd_golden x;
    if (!real_open(&x))
        ATH_SKIP("no checkpoint or golden data (ATH_M5_DIR, ATH_M5_GOLDEN_DIR)");
    const int64_t V = x.m.vocab_size;
    for (int q8 = 1; q8 >= 0; q8--) {
        ath_engine e;
        const ath_place_opts po = {.slots = -1, .dense_q8 = q8};
        const double t0 = now_s();
        ATH_REQUIRE_OK(ath_engine_open_tier(&e, &x.m, 0, &po, &x.a));
        printf("    engine: %u params (%u in Q8_0), %.2f GiB; %d of %d experts per layer in device memory; %.1f s\n",
               e.n_copied, e.n_q8, (double)e.weight_bytes / 1073741824.0, e.tier->slots, e.tier->n_experts,
               now_s() - t0);
        for (int st = 0; st < 2; st++) {
            ATH_REQUIRE_OK(ath_moe_ws_stream_min(e.tier->ws, st ? 1 : 1 << 20));
            kl_sum k = {0};
            for (int i = 0; i < N_PROMPTS; i++) {
                prompt p;
                ATH_REQUIRE(get_prompt(&x, PROMPTS[i], &p));
                float *l = floats(&x, p.N * V);
                ath_state s;
                ATH_REQUIRE_OK(ath_engine_state(&e, &s, ATH_DTYPE_BF16, (int32_t)p.N, &x.a));
                ATH_REQUIRE_OK(run(&x, &p, p.calls, p.nc, &s, NULL, &e.exec, l, true));
                kl_add(&k, l, &p, V);
            }
            ATH_EXPECT(kl_gate(st ? "GPU, experts streamed" : "GPU, experts split", &k));
        }
        ath_engine_close(&e);
    }
    golden_close(&x);
}

static const ath_test_case tests[] = {
    ATH_TEST_ENTRY(mistral5_tokenizer),
    ATH_TEST_ENTRY(mistral5_chat),
    ATH_TEST_ENTRY(mistral5_parse),
    ATH_TEST_ENTRY(mistral5_real_binding),
    ATH_TEST_ENTRY(mistral5_tiny_f32),
    ATH_TEST_ENTRY(mistral5_tiny_bf16),
    ATH_TEST_ENTRY(mistral5_tiny_gpu),
    ATH_TEST_ENTRY(mistral5_tiny_decoder),
    ATH_TEST_ENTRY(mistral5_tiny_draft),
    ATH_TEST_ENTRY(mistral5_tiny_spec),
    ATH_TEST_ENTRY(mistral5_real_blocks),
    ATH_TEST_ENTRY(mistral5_real_golden),
    ATH_TEST_ENTRY(mistral5_real_golden_gpu),
};

int main(int argc, char **argv)
{
    return ath_test_main(tests, ATH_ARRAY_LEN(tests), argc, argv);
}
