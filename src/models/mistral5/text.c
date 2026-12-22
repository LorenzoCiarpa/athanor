/* text.c: Mistral 5 text handling (step 19): pre-tokenization, the prompt of
 * a conversation, the output parser.
 *
 * The tokenizer is a tekken.json (src/text/bpe.h): control tokens appear in
 * the rendered prompt and in decoded output as ATH_CONTROL_BYTE and their
 * name, so no message can spell one.
 */
#include "mistral5.h"

#include "core/json.h"
#include "text/unicode.h"

#include <string.h>

/* ---- pre-tokenization ----------------------------------------------------------- */

const char ath_m5_pretokenize_regex[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
    "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|"
    "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

typedef struct {
    const char *s;
    size_t      n;
} text;

/* What a code point is to the pattern. ANY is an uncased letter or a mark:
 * it belongs to both the upper and the lower run. */
typedef enum { C_OTHER, C_SPACE, C_NUMBER, C_UPPER, C_LOWER, C_LETTER, C_MARK } cls;

static cls at(text t, size_t i, uint32_t *cp, size_t *next)
{
    uint32_t c;
    *next = i + ath_utf8_decode(t.s + i, t.n - i, &c);
    if (cp)
        *cp = c;
    if (c == ATH_UTF8_INVALID)
        return C_OTHER;
    switch (ath_unicode_class(c)) {
    case ATH_UC_LETTER: {
        const ath_uc_case k = ath_unicode_case(c);
        return k == ATH_UC_UPPER ? C_UPPER : k == ATH_UC_LOWER ? C_LOWER : C_LETTER;
    }
    case ATH_UC_MARK:   return C_MARK;
    case ATH_UC_NUMBER: return C_NUMBER;
    case ATH_UC_SPACE:  return C_SPACE;
    default:            return C_OTHER;
    }
}

static bool is_crlf(uint32_t c) { return c == '\r' || c == '\n'; }
static bool is_any(cls k) { return k == C_LETTER || k == C_MARK; }

/* With U = upper or any and D = lower or any: U*D+ at i (the end, or i if it
 * does not match), and in *upper the end of U+D* (i if none). U* is greedy:
 * D+ starts after it if the next code point is lower case, else at the last
 * "any" the run gives back. */
static size_t word(text t, size_t i, size_t *upper)
{
    size_t u = i, last_any = i, next;
    cls k = C_OTHER;
    while (u < t.n && ((k = at(t, u, NULL, &next)) == C_UPPER || is_any(k))) {
        if (is_any(k))
            last_any = next;
        u = next;
    }
    size_t d = u;
    while (d < t.n && ((k = at(t, d, NULL, &next)) == C_LOWER || is_any(k)))
        d = next;
    *upper = u > i ? d : i;
    return d > u ? d : last_any;
}

/* The end of the next piece starting at i < n. */
static size_t piece_end(text t, size_t i)
{
    uint32_t c0;
    size_t j, up_with = i, up = i, e;
    const cls k0 = at(t, i, &c0, &j);
    /* the first two alternatives, each with the optional character and then
     * without it */
    const bool prefix = !is_crlf(c0) && k0 != C_NUMBER && (k0 == C_OTHER || k0 == C_SPACE || k0 == C_MARK);
    if (prefix) {
        e = word(t, j, &up_with);
        if (e > j)
            return e;
    }
    e = word(t, i, &up);
    if (e > i)
        return e;
    if (prefix && up_with > j)
        return up_with;
    if (up > i)
        return up;

    /* \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) : groups of three from the right;
     * the first takes what is left, so the fourth alternative never matches */
    if (k0 == C_NUMBER) {
        size_t n = 0, p = i, end[3] = {0};
        while (p < t.n) {
            size_t next;
            if (at(t, p, NULL, &next) != C_NUMBER)
                break;
            if (n < 3)
                end[n] = next;
            n++;
            p = next;
        }
        return end[(n - 1) % 3];
    }

    /* ' ?[^\s\p{L}\p{N}]+[\r\n/]*' */
    size_t q = c0 == ' ' ? j : i;
    const size_t p = q;
    while (q < t.n) {
        size_t next;
        const cls k = at(t, q, NULL, &next);
        if (k != C_OTHER && k != C_MARK)
            break;
        q = next;
    }
    if (q > p) {
        while (q < t.n && (is_crlf((unsigned char)t.s[q]) || t.s[q] == '/'))
            q++;
        return q;
    }

    /* The three white-space alternatives share the run of white space. */
    if (k0 != C_SPACE)
        return j;   /* not reached: every class is handled above */
    size_t run = i, last_crlf = 0, before_last = i;
    while (run < t.n) {
        uint32_t c;
        size_t next;
        if (at(t, run, &c, &next) != C_SPACE)
            break;
        if (is_crlf(c))
            last_crlf = next;
        before_last = run;
        run = next;
    }
    /* \s*[\r\n]+ : up to the last CR or LF of the run */
    if (last_crlf)
        return last_crlf;
    /* \s+(?!\S) : the whole run at the end of the text, else all but its last
     * character, if that leaves one */
    if (run == t.n)
        return run;
    if (before_last > i)
        return before_last;
    /* \s+ */
    return run;
}

ath_status ath_m5_pretokenize(const char *s, size_t n, ath_spans *out)
{
    text t = {s, n};
    for (size_t i = 0; i < n;) {
        i = piece_end(t, i);
        ATH_CHECK(ath_spans_push(out, i));
    }
    return ATH_OK;
}


/* ---- the prompt ----------------------------------------------------------------- *
 *
 * mistral_common's v15 (InstructRequestNormalizerV15, InstructTokenizerV15),
 * for text messages; [NAME] is a control token:
 *
 *   <s>
 *   [SYSTEM_PROMPT]CONTENT[/SYSTEM_PROMPT]                          each system message
 *   [AVAILABLE_TOOLS]JSON[/AVAILABLE_TOOLS]                         before the first user message
 *   [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]   the same
 *   [INST]CONTENT[/INST]                                            user messages in a row joined by \n\n
 *   [THINK]REASONING[/THINK]CONTENT[TOOL_CALLS]NAME[ARGS]JSON…</s>  assistant
 *   [TOOL_RESULTS]CONTENT[/TOOL_RESULTS]                            in the order of the calls
 *
 * Nothing marks the start of an answer: [/INST] or [/TOOL_RESULTS] does. */

static ath_status control(ath_buf *b, const char *name)
{
    const char c = ATH_CONTROL_BYTE;
    ATH_CHECK(ath_buf_append(b, &c, 1));
    return ath_buf_puts(b, name);
}

/* Text of a message. The control byte is not UTF-8, so only a broken client
 * sends one; it becomes U+FFFD, as other decoders do, and never a token. */
static ath_status put_text(ath_buf *b, const char *s, size_t n)
{
    size_t from = 0;
    for (size_t i = 0; i < n; i++)
        if (s[i] == ATH_CONTROL_BYTE) {
            ATH_CHECK(ath_buf_append(b, s + from, i - from));
            ATH_CHECK(ath_buf_puts(b, "\xEF\xBF\xBD"));
            from = i + 1;
        }
    return ath_buf_append(b, s + from, n - from);
}

static bool empty(const char *s) { return !s || !*s; }

static ath_status put_tools(ath_buf *b, const ath_tool_def *tools, int32_t n)
{
    ATH_CHECK(control(b, "[AVAILABLE_TOOLS]"));
    ATH_CHECK(ath_buf_puts(b, "["));
    for (int32_t i = 0; i < n; i++) {
        const ath_tool_def *t = &tools[i];
        const char *d = t->description ? t->description : "";
        ATH_CHECK(ath_buf_puts(b, i ? ", {\"type\": \"function\", \"function\": {\"name\": "
                                    : "{\"type\": \"function\", \"function\": {\"name\": "));
        ATH_CHECK(ath_json_write_str(b, t->name, strlen(t->name)));
        ATH_CHECK(ath_buf_puts(b, ", \"description\": "));
        ATH_CHECK(ath_json_write_str(b, d, strlen(d)));
        ATH_CHECK(ath_buf_puts(b, ", \"parameters\": "));
        const ath_json *j;
        if (empty(t->json_schema)) {
            ATH_CHECK(ath_buf_puts(b, "{}"));
        } else if (ath_json_parse(b->a, t->json_schema, strlen(t->json_schema), &j, NULL) == ATH_OK &&
                   j->type == ATH_JSON_OBJECT) {
            ATH_CHECK(ath_json_write(j, b));
        } else {
            ath_log(ATH_LOG_ERROR, "mistral5: the parameters of tool '%s' are not a JSON object", t->name);
            return ATH_ERR_INVALID_ARG;
        }
        ATH_CHECK(ath_buf_puts(b, "}}"));
    }
    ATH_CHECK(ath_buf_puts(b, "]"));
    return control(b, "[/AVAILABLE_TOOLS]");
}

static ath_status put_settings(ath_buf *b, uint32_t opts)
{
    const char *effort = !(opts & ATH_CHAT_THINKING) || (opts & ATH_CHAT_EFFORT_LOW) ? "low"
                         : opts & ATH_CHAT_EFFORT_MAX                                ? "max"
                                                                                     : "high";
    ATH_CHECK(control(b, "[MODEL_SETTINGS]"));
    ATH_CHECK(ath_buf_puts(b, "{\"reasoning_effort\": \""));
    ATH_CHECK(ath_buf_puts(b, effort));
    ATH_CHECK(ath_buf_puts(b, "\"}"));
    return control(b, "[/MODEL_SETTINGS]");
}

static ath_status put_call(ath_buf *b, const ath_tool_call *tc)
{
    ATH_CHECK(control(b, "[TOOL_CALLS]"));
    ATH_CHECK(put_text(b, tc->name, strlen(tc->name)));
    ATH_CHECK(control(b, "[ARGS]"));
    if (empty(tc->arguments))
        return ath_buf_puts(b, "{}");
    const ath_json *j;
    if (ath_json_parse(b->a, tc->arguments, strlen(tc->arguments), &j, NULL) != ATH_OK || j->type != ATH_JSON_OBJECT) {
        ath_log(ATH_LOG_ERROR, "mistral5: the arguments of a call to '%s' are not a JSON object", tc->name);
        return ATH_ERR_INVALID_ARG;
    }
    return ath_json_write(j, b);
}

/* The assistant messages m[0 .. n), one turn: their texts and thinking in
 * order, then all their calls. Texts in a row are joined by \n\n; a turn
 * without thinking loses the spaces at its end. */
static ath_status put_assistant(ath_buf *b, const ath_msg *m, int32_t n)
{
    bool text_before = false, thought = false, any = false;
    const size_t start = b->len;
    for (int32_t i = 0; i < n; i++) {
        if (!empty(m[i].reasoning)) {
            ATH_CHECK(control(b, "[THINK]"));
            ATH_CHECK(put_text(b, m[i].reasoning, strlen(m[i].reasoning)));
            ATH_CHECK(control(b, "[/THINK]"));
            text_before = false, thought = any = true;
        }
        if (!empty(m[i].content)) {
            if (text_before)
                ATH_CHECK(ath_buf_puts(b, "\n\n"));
            ATH_CHECK(put_text(b, m[i].content, strlen(m[i].content)));
            text_before = any = true;
        }
    }
    while (!thought && b->len > start && b->data[b->len - 1] == ' ')
        b->data[--b->len] = '\0';
    for (int32_t i = 0; i < n; i++)
        for (int32_t k = 0; k < m[i].n_tool_calls; k++) {
            ATH_CHECK(put_call(b, &m[i].tool_calls[k]));
            any = true;
        }
    if (!any) {
        ath_log(ATH_LOG_ERROR, "mistral5: an assistant message has neither content nor tool calls");
        return ATH_ERR_INVALID_ARG;
    }
    return control(b, "</s>");
}

/* The place among the calls of the assistant messages m[0 .. n) of the call
 * id names (of the last one, for a repeated id); INT32_MAX if none. */
static int32_t call_place(const ath_msg *m, int32_t n, const char *id)
{
    int32_t at = INT32_MAX, k = 0;
    for (int32_t i = 0; i < n; i++)
        for (int32_t c = 0; c < m[i].n_tool_calls; c++, k++)
            if (id && m[i].tool_calls[c].id && strcmp(id, m[i].tool_calls[c].id) == 0)
                at = k;
    return at;
}

/* The tool messages m[0 .. n), after the assistant messages asst[0 .. na):
 * in the order of the calls they answer, the others last, as given. */
static ath_status put_results(ath_buf *b, const ath_msg *m, int32_t n, const ath_msg *asst, int32_t na)
{
    int32_t *order = ath_arena_alloc(b->a, 2 * (size_t)n * sizeof *order, _Alignof(int32_t));
    if (!order)
        return ATH_ERR_NOMEM;
    int32_t *place = order + n;
    for (int32_t i = 0; i < n; i++) {
        const int32_t p = call_place(asst, na, m[i].tool_call_id);
        int32_t j = i;
        for (; j > 0 && place[j - 1] > p; j--)
            place[j] = place[j - 1], order[j] = order[j - 1];
        place[j] = p, order[j] = i;
    }
    for (int32_t i = 0; i < n; i++) {
        const char *c = m[order[i]].content;
        ATH_CHECK(control(b, "[TOOL_RESULTS]"));
        ATH_CHECK(put_text(b, c ? c : "", c ? strlen(c) : 0));
        ATH_CHECK(control(b, "[/TOOL_RESULTS]"));
    }
    return ATH_OK;
}

ath_status ath_m5_chat(const ath_msg *msgs, int32_t n, const ath_tool_def *tools, int32_t n_tools, uint32_t opts,
                       ath_buf *b)
{
    if (n < 1) {
        ath_log(ATH_LOG_ERROR, "mistral5: no messages");
        return ATH_ERR_INVALID_ARG;
    }
    bool first_user = true;
    int32_t asst = 0, n_asst = 0;   /* the last run of assistant messages */
    ATH_CHECK(control(b, "<s>"));
    for (int32_t i = 0, end; i < n; i = end) {
        const ath_msg *m = &msgs[i];
        for (end = i + 1; end < n && msgs[end].role == m->role; end++)
            ;
        switch (m->role) {
        case ATH_MSG_SYSTEM:
            for (int32_t k = i; k < end; k++) {
                ATH_CHECK(control(b, "[SYSTEM_PROMPT]"));
                ATH_CHECK(put_text(b, empty(msgs[k].content) ? "" : msgs[k].content,
                                   empty(msgs[k].content) ? 0 : strlen(msgs[k].content)));
                ATH_CHECK(control(b, "[/SYSTEM_PROMPT]"));
            }
            break;
        case ATH_MSG_USER: {
            if (first_user && n_tools > 0)
                ATH_CHECK(put_tools(b, tools, n_tools));
            if (first_user)
                ATH_CHECK(put_settings(b, opts));
            first_user = false;
            ATH_CHECK(control(b, "[INST]"));
            bool before = false;
            for (int32_t k = i; k < end; k++)
                if (!empty(msgs[k].content)) {
                    if (before)
                        ATH_CHECK(ath_buf_puts(b, "\n\n"));
                    ATH_CHECK(put_text(b, msgs[k].content, strlen(msgs[k].content)));
                    before = true;
                }
            ATH_CHECK(control(b, "[/INST]"));
            break;
        }
        case ATH_MSG_ASSISTANT:
            ATH_CHECK(put_assistant(b, m, end - i));
            asst = i, n_asst = end - i;
            break;
        case ATH_MSG_TOOL:
            ATH_CHECK(put_results(b, m, end - i, msgs + asst, n_asst));
            n_asst = 0;
            break;
        }
    }
    return ATH_OK;
}

/* ---- the output parser ------------------------------------------------------------ *
 *
 * Text, with [THINK] … [/THINK] around thinking and [TOOL_CALLS]NAME[ARGS]JSON
 * for each call, up to the next control token or the end. A call comes out
 * whole, once its arguments are known to be a JSON object; one that is not
 * comes out as text. Other control tokens are dropped. */

typedef enum { P_TEXT, P_THINK, P_CALL } pmode;

typedef struct {
    pmode   mode;
    ath_buf in;      /* bytes received and not consumed yet */
    ath_buf call;    /* the current call: NAME, the control byte, "[ARGS]", JSON */
} parser;

typedef struct {
    ath_out_event *ev;
    int32_t        n, cap;
    ath_arena     *a;
} events_out;

/* Append an event with a copy of its bytes; empty text is no event. */
static ath_status emit(events_out *o, ath_out_kind kind, const char *s, size_t n, const char *tool_name)
{
    const bool data = kind == ATH_OUT_TEXT || kind == ATH_OUT_THINKING || kind == ATH_OUT_TOOL_CALL_ARGS;
    if (data && !n)
        return ATH_OK;
    if (o->n == o->cap)
        return ATH_ERR_RANGE;
    const char *copy = data ? ath_arena_strndup(o->a, s, n) : NULL;
    if (data && !copy)
        return ATH_ERR_NOMEM;
    o->ev[o->n++] = (ath_out_event){.kind = kind, .data = copy, .len = data ? n : 0, .tool_name = tool_name};
    return ATH_OK;
}

static ath_status end_call(parser *p, events_out *o)
{
    static const char args[] = "\xFF[ARGS]";
    const size_t la = sizeof args - 1;
    const char *s = ath_buf_str(&p->call);
    const size_t n = p->call.len;
    size_t name = 0;
    while (name + la <= n && memcmp(s + name, args, la) != 0)
        name++;
    const ath_json *j;
    if (name && name + la <= n) {
        const char *v = s + name + la;
        const size_t nv = n - name - la;
        const bool none = nv == 0;
        if (none || (ath_json_parse(o->a, v, nv, &j, NULL) == ATH_OK && j->type == ATH_JSON_OBJECT)) {
            const char *fn = ath_arena_strndup(o->a, s, name);
            if (!fn)
                return ATH_ERR_NOMEM;
            ATH_CHECK(emit(o, ATH_OUT_TOOL_CALL_BEGIN, NULL, 0, fn));
            ATH_CHECK(emit(o, ATH_OUT_TOOL_CALL_ARGS, none ? "{}" : v, none ? 2 : nv, NULL));
            ATH_CHECK(emit(o, ATH_OUT_TOOL_CALL_END, NULL, 0, NULL));
            ath_buf_clear(&p->call);
            return ATH_OK;
        }
    }
    ath_buf t;   /* malformed: the text without its control bytes */
    ath_buf_init(&t, o->a);
    ATH_CHECK(ath_buf_puts(&t, "[TOOL_CALLS]"));
    for (size_t i = 0; i < n; i++)
        if (s[i] != ATH_CONTROL_BYTE)
            ATH_CHECK(ath_buf_append(&t, s + i, 1));
    ath_buf_clear(&p->call);
    return emit(o, ATH_OUT_TEXT, t.data, t.len, NULL);
}

static ath_status put_bytes(parser *p, events_out *o, const char *s, size_t n)
{
    if (p->mode == P_CALL)
        return ath_buf_append(&p->call, s, n);
    return emit(o, p->mode == P_THINK ? ATH_OUT_THINKING : ATH_OUT_TEXT, s, n, NULL);
}

static bool is_name(const char *s, size_t n, const char *name) { return strlen(name) == n && !memcmp(s, name, n); }

/* The control token s[0 .. n), without its control byte. */
static ath_status step_control(parser *p, events_out *o, const char *s, size_t n)
{
    if (p->mode == P_CALL && is_name(s, n, "[ARGS]")) {
        ATH_CHECK(control(&p->call, "[ARGS]"));
        return ATH_OK;
    }
    if (p->mode == P_CALL) {
        ATH_CHECK(end_call(p, o));
        p->mode = P_TEXT;
    }
    if (is_name(s, n, "[THINK]"))
        p->mode = P_THINK;
    else if (is_name(s, n, "[/THINK]"))
        p->mode = P_TEXT;
    else if (is_name(s, n, "[TOOL_CALLS]"))
        p->mode = P_CALL;
    return ATH_OK;
}

ath_status ath_m5_parse(ath_parse_state *st, const char *piece, size_t n, ath_out_event *events, int32_t cap,
                        int32_t *n_events)
{
    parser *p = st->priv;
    if (!p) {
        p = ath_arena_zalloc(st->a, sizeof *p, _Alignof(parser));
        if (!p)
            return ATH_ERR_NOMEM;
        ath_buf_init(&p->in, st->a);
        ath_buf_init(&p->call, st->a);
        st->priv = p;
    }
    events_out o = {.ev = events, .cap = cap, .a = st->a};
    if (n)
        ATH_CHECK(ath_buf_append(&p->in, piece, n));
    const char *s = p->in.data;
    const size_t len = p->in.len;
    size_t i = 0;
    while (i < len) {
        const char *c = memchr(s + i, ATH_CONTROL_BYTE, len - i);
        const size_t at = c ? (size_t)(c - s) : len;
        ATH_CHECK(put_bytes(p, &o, s + i, at - i));
        i = at;
        if (!c)
            break;
        /* names are <...> or [...], without the closing character inside */
        size_t e = at + 1;
        while (e < len && s[e] != ']' && s[e] != '>')
            e++;
        if (e == len)
            break;   /* the rest of the name is still to come */
        ATH_CHECK(step_control(p, &o, s + at + 1, e - at));
        i = e + 1;
    }
    if (!piece) {
        i = len;   /* an unfinished control token is nothing */
        if (p->mode == P_CALL) {
            ATH_CHECK(end_call(p, &o));
            p->mode = P_TEXT;
        }
    }
    if (i) {
        memmove(p->in.data, p->in.data + i, len - i);
        p->in.len = len - i;
    }
    *n_events = o.n;
    return ATH_OK;
}
