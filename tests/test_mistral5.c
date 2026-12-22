/* test_mistral5.c: the mistral5 family (step 19).
 *
 * Text, on the checkpoint's tekken.json (ATH_M5_DIR, default
 * models/Mistral5-Nano-95B-A7B) against mistral_common's ids
 * (tests/golden/text_mistral5.py; ATH_M5_GOLDEN_DIR): the tokenizer on texts
 * and every code point, whole conversations; the output parser by hand, its
 * input split at every byte. The binding of the real checkpoint.
 */
#include "test.h"
#include "util.h"

#include "core/file.h"
#include "core/json.h"
#include "core/safetensors.h"
#include "model/model.h"
#include "models/mistral5/mistral5.h"

#include <stdlib.h>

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

static const ath_test_case tests[] = {
    ATH_TEST_ENTRY(mistral5_tokenizer),
    ATH_TEST_ENTRY(mistral5_chat),
    ATH_TEST_ENTRY(mistral5_parse),
    ATH_TEST_ENTRY(mistral5_real_binding),
};

int main(int argc, char **argv)
{
    return ath_test_main(tests, ATH_ARRAY_LEN(tests), argc, argv);
}
