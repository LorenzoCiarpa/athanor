/* text.c: Qwen4 text handling (step C9): pre-tokenization, the chat
 * encoding, the output parser.
 *
 * Qwen4 keeps Qwen3.5's BPE vocabulary and pre-tokenizer (README-tokenizer.md;
 * tokenizer-compat/tokenizer.json has the same Split regex): the code below
 * is qwen35/text.c's, as a family does not call another's.
 *
 * The chat encoding is the checkpoint's encoding_qwen4.py (Qwen4ChatEncoder,
 * docs/contract/qwen4-35b-a3b.md, Chat encoding), for text messages:
 *
 *   <|im_start|>system\nReasoning effort is set to high.            (or off; first)
 *     [\n\n# Tools ... with tools]<|im_end|>\n
 *   <|im_start|>system\nCONTENT<|im_end|>\n                         (as given)
 *   <|im_start|>user\nCONTENT<|im_end|>\n
 *   <|im_start|>assistant\n<think>REASONING</think>CONTENT[CALLS]<|im_end|>\n
 *   <|im_start|>tool\nCONTENT\n<|im_end|>\n
 *   <|im_start|>assistant\n<think>                                 (generation; off: <think></think>)
 *
 * The encoder tokenizes the messages' text with control tokens not
 * recognized (data cannot inject them); athanor renders one string and its
 * tokenizer recognizes them everywhere, as the checkpoint's compat template
 * with a Hugging Face tokenizer does: the ids differ only for text that
 * spells a control token (README-tokenizer.md, Compatibility).
 *
 * The parser follows parse_assistant_response_ids: the thinking up to
 * </think>, the answer up to <tool_call>, the calls (the same markup as
 * Qwen3.5's), nothing stripped; a parameter value is the JSON value it
 * parses as, or else a string. Text between or after calls, which the
 * reference drops, comes out as text.
 */
#include "qwen4.h"

#include "core/json.h"
#include "text/unicode.h"

#include <string.h>

/* ---- pre-tokenization ----------------------------------------------------------- */

const char ath_qwen4_pretokenize_regex[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|"
    "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

typedef struct {
    const char *s;
    size_t      n;
} text;

/* The code point at i and its class; *next is the position after it. */
static ath_uc_class at(text t, size_t i, uint32_t *cp, size_t *next)
{
    uint32_t c;
    size_t len = ath_utf8_decode(t.s + i, t.n - i, &c);
    *next = i + len;
    if (cp)
        *cp = c;
    return c == ATH_UTF8_INVALID ? ATH_UC_OTHER : ath_unicode_class(c);
}

static bool is_crlf(uint32_t c) { return c == '\r' || c == '\n'; }

/* Lower-case ASCII letter of the code point at i, as case-insensitive
 * matching sees it ('S' and U+017F LATIN SMALL LETTER LONG S fold to 's');
 * 0 otherwise. */
static char folded(text t, size_t i, size_t *next)
{
    uint32_t c;
    at(t, i, &c, next);
    if (c == 0x17F)
        return 's';
    if (c >= 'A' && c <= 'Z')
        return (char)(c - 'A' + 'a');
    return c >= 'a' && c <= 'z' ? (char)c : 0;
}

/* (?i:'s|'t|'re|'ve|'m|'ll|'d) at i: the end, or 0. */
static size_t contraction(text t, size_t i)
{
    if (t.s[i] != '\'' || i + 1 >= t.n)
        return 0;
    size_t j, k;
    char c = folded(t, i + 1, &j);
    if (c == 's' || c == 't' || c == 'm' || c == 'd')
        return j;
    if (j >= t.n)
        return 0;
    char d = folded(t, j, &k);
    if ((c == 'r' || c == 'v') && d == 'e')
        return k;
    if (c == 'l' && d == 'l')
        return k;
    return 0;
}

/* The end of the run of letters and marks starting at i (i if none). */
static size_t letters(text t, size_t i)
{
    while (i < t.n) {
        size_t next;
        ath_uc_class k = at(t, i, NULL, &next);
        if (k != ATH_UC_LETTER && k != ATH_UC_MARK)
            break;
        i = next;
    }
    return i;
}

/* The end of the next piece starting at i < n. */
static size_t piece_end(text t, size_t i)
{
    size_t e = contraction(t, i);
    if (e)
        return e;

    uint32_t c0;
    size_t   j;
    ath_uc_class k0 = at(t, i, &c0, &j);

    /* [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ : first with the optional character,
     * then without it. */
    if (!is_crlf(c0) && k0 != ATH_UC_LETTER && k0 != ATH_UC_NUMBER) {
        e = letters(t, j);
        if (e > j)
            return e;
    }
    if (k0 == ATH_UC_LETTER || k0 == ATH_UC_MARK)
        return letters(t, i);

    /* \p{N} */
    if (k0 == ATH_UC_NUMBER)
        return j;

    /* ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*' */
    size_t p = c0 == ' ' ? j : i;
    size_t q = p;
    while (q < t.n) {
        size_t next;
        if (at(t, q, NULL, &next) != ATH_UC_OTHER)
            break;
        q = next;
    }
    if (q > p) {
        while (q < t.n && is_crlf((unsigned char)t.s[q]))
            q++;
        return q;
    }

    /* The three white-space alternatives share the run of white space. */
    if (k0 != ATH_UC_SPACE)
        return j;   /* not reached: every class is handled above */
    size_t run = i, last_crlf = 0, before_last = i;
    while (run < t.n) {
        uint32_t c;
        size_t next;
        if (at(t, run, &c, &next) != ATH_UC_SPACE)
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

ath_status ath_qwen4_pretokenize(const char *s, size_t n, ath_spans *out)
{
    text t = {s, n};
    for (size_t i = 0; i < n;) {
        i = piece_end(t, i);
        ATH_CHECK(ath_spans_push(out, i));
    }
    return ATH_OK;
}

/* ---- Python string semantics the template relies on ----------------------------- */

/* str.isspace(): the template's trim filter is Python's str.strip(). */
static bool py_space(uint32_t c)
{
    return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F ||
           c == 0x3000;
}

/* s.strip() */
static text trim(text t)
{
    size_t b = 0, e = t.n;
    while (b < e) {
        uint32_t c;
        size_t len = ath_utf8_decode(t.s + b, e - b, &c);
        if (!py_space(c))
            break;
        b += len;
    }
    while (e > b) {
        /* step back to the start of the last code point */
        size_t s = e - 1;
        while (s > b && ((unsigned char)t.s[s] & 0xC0) == 0x80 && e - s < 4)
            s--;
        uint32_t c;
        if (ath_utf8_decode(t.s + s, e - s, &c) != e - s)
            s = e - 1, c = ATH_UTF8_INVALID;
        if (!py_space(c))
            break;
        e = s;
    }
    return (text){t.s + b, e - b};
}

static text cstr(const char *s) { return (text){s ? s : "", s ? strlen(s) : 0}; }


/* Offset of the first (or last) occurrence of p in t, or -1. */
static ptrdiff_t find(text t, const char *p, bool last)
{
    size_t n = strlen(p);
    ptrdiff_t r = -1;
    for (size_t i = 0; i + n <= t.n; i++)
        if (memcmp(t.s + i, p, n) == 0) {
            r = (ptrdiff_t)i;
            if (!last)
                break;
        }
    return r;
}



/* ---- the chat encoding --------------------------------------------------------- */

static ath_status put(ath_buf *b, text t) { return ath_buf_append(b, t.s, t.n); }

/* json.dumps(tool, ensure_ascii=False) for a tool normalized as the encoder
 * does: {"type": "function", "function": {"name", "description", "parameters"}}. */
static ath_status put_tool(ath_buf *b, const ath_tool_def *t, ath_arena *a)
{
    ATH_CHECK(ath_buf_puts(b, "{\"type\": \"function\", \"function\": {\"name\": "));
    ATH_CHECK(ath_json_write_str(b, t->name, strlen(t->name)));
    if (t->description) {
        ATH_CHECK(ath_buf_puts(b, ", \"description\": "));
        ATH_CHECK(ath_json_write_str(b, t->description, strlen(t->description)));
    }
    if (t->json_schema) {
        const ath_json *schema;
        if (ath_json_parse(a, t->json_schema, strlen(t->json_schema), &schema, NULL) != ATH_OK) {
            ath_log(ATH_LOG_ERROR, "qwen4: the schema of tool '%s' is not valid JSON", t->name);
            return ATH_ERR_INVALID_ARG;
        }
        ATH_CHECK(ath_buf_puts(b, ", \"parameters\": "));
        ATH_CHECK(ath_json_write(schema, b));
    }
    return ath_buf_puts(b, "}}");
}

/* _render_tools_block */
static ath_status put_tools(ath_buf *b, const ath_tool_def *tools, int32_t n, ath_arena *a)
{
    ATH_CHECK(ath_buf_puts(b, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                              "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"));
    for (int32_t i = 0; i < n; i++) {
        ATH_CHECK(put_tool(b, &tools[i], a));
        ATH_CHECK(ath_buf_putc(b, '\n'));
    }
    return ath_buf_puts(b, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n"
                           "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                           "</parameter>\n</function>\n</tool_call>");
}

/* _tool_call_segments: each argument value as a string's text, or else
 * json.dumps of it (null, true, numbers, objects as JSON). */
static ath_status put_tool_calls(ath_buf *b, const ath_msg *m, ath_arena *a)
{
    for (int32_t k = 0; k < m->n_tool_calls; k++) {
        const ath_tool_call *tc = &m->tool_calls[k];
        ATH_CHECK(ath_buf_puts(b, "<tool_call>\n<function="));
        ATH_CHECK(ath_buf_puts(b, tc->name ? tc->name : ""));
        ATH_CHECK(ath_buf_puts(b, ">\n"));
        text args = trim(cstr(tc->arguments));
        if (args.n) {
            const ath_json *j;
            if (ath_json_parse(a, args.s, args.n, &j, NULL) != ATH_OK || j->type != ATH_JSON_OBJECT) {
                ath_log(ATH_LOG_ERROR, "qwen4: the arguments of a call to '%s' are not a JSON object", tc->name);
                return ATH_ERR_INVALID_ARG;
            }
            for (const ath_json *v = ath_json_first(j); v; v = v->next) {
                ATH_CHECK(ath_buf_puts(b, "<parameter="));
                ATH_CHECK(ath_buf_append(b, v->key, v->key_len));
                ATH_CHECK(ath_buf_puts(b, ">\n"));
                if (v->type == ATH_JSON_STRING)
                    ATH_CHECK(ath_buf_append(b, v->u.str.ptr, v->u.str.len));
                else
                    ATH_CHECK(ath_json_write(v, b));
                ATH_CHECK(ath_buf_puts(b, "\n</parameter>\n"));
            }
        }
        ATH_CHECK(ath_buf_puts(b, "</function>\n</tool_call>"));
    }
    return ATH_OK;
}

/* _render_assistant: one tight think block (the reasoning stripped), the
 * content stripped at its ends, the calls right after it. */
static ath_status put_assistant(ath_buf *b, const ath_msg *m, ath_arena *a)
{
    ATH_CHECK(ath_buf_puts(b, "<|im_start|>assistant\n<think>"));
    ATH_CHECK(put(b, trim(cstr(m->reasoning))));
    ATH_CHECK(ath_buf_puts(b, "</think>"));
    ATH_CHECK(put(b, trim(cstr(m->content))));
    ATH_CHECK(put_tool_calls(b, m, a));
    return ath_buf_puts(b, "<|im_end|>\n");
}

/* _reorder_tool_results: the order in which a run of tool messages is
 * rendered: the calls' order in the last assistant message before it when
 * every message of the run names one of them (tool_call_id), else as given. */
static void tool_order(const ath_msg *msgs, int32_t from, int32_t to, int32_t *order)
{
    const ath_msg *asst = NULL;
    for (int32_t i = from - 1; i >= 0 && !asst; i--)
        asst = msgs[i].role == ATH_MSG_ASSISTANT ? &msgs[i] : NULL;
    int32_t pos[64];
    bool resolved = asst && to - from <= 64;
    for (int32_t i = from; i < to && resolved; i++) {
        pos[i - from] = -1;
        for (int32_t k = 0; msgs[i].tool_call_id && k < asst->n_tool_calls && pos[i - from] < 0; k++) {
            const char *id = asst->tool_calls[k].id;
            bool first = id != NULL;   /* a repeated id names its first call */
            for (int32_t q = 0; first && q < k; q++)
                first = !asst->tool_calls[q].id || strcmp(asst->tool_calls[q].id, id) != 0;
            if (first && !strcmp(id, msgs[i].tool_call_id))
                pos[i - from] = k;
        }
        resolved = pos[i - from] >= 0;
    }
    for (int32_t i = from; i < to; i++)
        order[i - from] = i;
    if (!resolved)
        return;
    for (int32_t i = 1; i < to - from; i++)   /* stable: by call position, then as given */
        for (int32_t j = i; j > 0 && pos[order[j] - from] < pos[order[j - 1] - from]; j--) {
            const int32_t t = order[j];
            order[j] = order[j - 1], order[j - 1] = t;
        }
}

ath_status ath_qwen4_chat(const ath_msg *msgs, int32_t n, const ath_tool_def *tools, int32_t n_tools, uint32_t opts,
                          ath_buf *b)
{
    if (n < 1) {
        ath_log(ATH_LOG_ERROR, "qwen4: no messages");
        return ATH_ERR_INVALID_ARG;
    }
    ath_arena *a = b->a;   /* parsed schemas and arguments live until the buffer's arena is reset */
    const bool thinking = opts & ATH_CHAT_THINKING;

    /* the reasoning effort's system message first, with the tools */
    ATH_CHECK(ath_buf_puts(b, thinking ? "<|im_start|>system\nReasoning effort is set to high."
                                       : "<|im_start|>system\nReasoning effort is set to off."));
    if (n_tools > 0) {
        ATH_CHECK(ath_buf_puts(b, "\n\n"));
        ATH_CHECK(put_tools(b, tools, n_tools, a));
    }
    ATH_CHECK(ath_buf_puts(b, "<|im_end|>\n"));

    for (int32_t i = 0; i < n;) {
        const ath_msg *m = &msgs[i];
        switch (m->role) {
        case ATH_MSG_SYSTEM:
        case ATH_MSG_USER:
            ATH_CHECK(ath_buf_puts(b, m->role == ATH_MSG_SYSTEM ? "<|im_start|>system\n" : "<|im_start|>user\n"));
            ATH_CHECK(ath_buf_puts(b, m->content ? m->content : ""));
            ATH_CHECK(ath_buf_puts(b, "<|im_end|>\n"));
            i++;
            break;
        case ATH_MSG_ASSISTANT:
            ATH_CHECK(put_assistant(b, m, a));
            i++;
            break;
        case ATH_MSG_TOOL: {
            int32_t end = i;
            while (end < n && msgs[end].role == ATH_MSG_TOOL)
                end++;
            int32_t *order = ath_arena_alloc(a, (size_t)(end - i) * sizeof *order, _Alignof(int32_t));
            if (!order)
                return ATH_ERR_NOMEM;
            tool_order(msgs, i, end, order);
            for (int32_t k = 0; k < end - i; k++) {
                ATH_CHECK(ath_buf_puts(b, "<|im_start|>tool\n"));
                ATH_CHECK(ath_buf_puts(b, msgs[order[k]].content ? msgs[order[k]].content : ""));
                ATH_CHECK(ath_buf_puts(b, "\n<|im_end|>\n"));
            }
            i = end;
            break;
        }
        default:
            ath_log(ATH_LOG_ERROR, "qwen4: unsupported message role");
            return ATH_ERR_INVALID_ARG;
        }
    }
    if (opts & ATH_CHAT_GENERATE)
        ATH_CHECK(ath_buf_puts(b, thinking ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>"));
    return ATH_OK;
}

/* ---- output parser ------------------------------------------------------------- */

typedef enum {
    P_TEXT,     /* answer text, until <tool_call>                                 */
    P_THINK,    /* thinking, until </think>                                       */
    P_CALL,     /* after <tool_call>, until <function=NAME> is complete           */
    P_FUNC,     /* inside <function=...>, between parameters                      */
    P_VALUE,    /* inside <parameter=...>                                         */
    P_CLOSE,    /* after </function>, until </tool_call>                          */
} pmode;

typedef struct {
    pmode               mode;
    ath_buf             in;         /* bytes received and not consumed yet            */
    ath_buf             out;        /* event bytes of the current call                */
    ath_buf             name;       /* the current parameter's name                    */
    int32_t             n_params;   /* parameters written for the current call        */
    size_t              scanned;    /* bytes of a value already searched for its end   */
    ath_out_event      *ev;
    int32_t             n_ev, cap;
    size_t             *ev_off;     /* event data offsets into out, fixed up at the end */
    int32_t             off_cap;
} parser;

/* Append an event; consecutive events of the same kind with data merge. */
static ath_status emit(parser *p, ath_out_kind kind, const char *data, size_t len, const char *tool_name)
{
    bool has_data = kind == ATH_OUT_TEXT || kind == ATH_OUT_THINKING || kind == ATH_OUT_TOOL_CALL_ARGS;
    if (has_data && !len)
        return ATH_OK;
    if (has_data && p->n_ev > 0 && p->ev[p->n_ev - 1].kind == kind) {
        p->ev[p->n_ev - 1].len += len;
        return ath_buf_append(&p->out, data, len);
    }
    if (p->n_ev == p->cap)
        return ATH_ERR_RANGE;
    p->ev_off[p->n_ev] = p->out.len;
    p->ev[p->n_ev++] = (ath_out_event){.kind = kind, .len = len, .tool_name = tool_name};
    return ath_buf_append(&p->out, data, len);
}

/* Drop the first n bytes of the input. */
static void consume(parser *p, size_t n)
{
    memmove(p->in.data, p->in.data + n, p->in.len - n);
    p->in.len -= n;
    p->in.data[p->in.len] = '\0';
}

/* 1 if s[0 .. n) starts with tag, 0 if it cannot, -1 if it is a proper
 * prefix of tag (more bytes could complete it). */
static int match(const char *s, size_t n, const char *tag)
{
    size_t t = strlen(tag);
    size_t k = n < t ? n : t;
    if (memcmp(s, tag, k) != 0)
        return 0;
    return n >= t ? 1 : -1;
}

/* The finished parameter: , "name": value (the first one opens the
 * object); the value as _parse_parameters reads it: the JSON it parses as
 * (json.loads), or else the string. */
static ath_status put_param(parser *p, ath_arena *a, const char *v, size_t n)
{
    ath_buf b;
    ath_buf_init(&b, a);
    ATH_CHECK(ath_buf_puts(&b, p->n_params ? ", " : "{"));
    ATH_CHECK(ath_json_write_str(&b, p->name.data, p->name.len));
    ATH_CHECK(ath_buf_puts(&b, ": "));
    const ath_json *j;
    if (n && ath_json_parse(a, v, n, &j, NULL) == ATH_OK)
        ATH_CHECK(ath_json_write(j, &b));
    else
        ATH_CHECK(ath_json_write_str(&b, v, n));
    p->n_params++;
    return emit(p, ATH_OUT_TOOL_CALL_ARGS, b.data, b.len, NULL);
}

static ath_status end_call(parser *p)
{
    ATH_CHECK(emit(p, ATH_OUT_TOOL_CALL_ARGS, p->n_params ? "}" : "{}", p->n_params ? 1 : 2, NULL));
    return emit(p, ATH_OUT_TOOL_CALL_END, NULL, 0, NULL);
}

/* Text or thinking, up to its tag (</think> in thinking, <tool_call> in
 * text). A '<' that may start the tag at the end of the input is held until
 * the next piece shows what follows. */
static ath_status step_prose(parser *p, bool final, bool *progress)
{
    const bool think = p->mode == P_THINK;
    const ath_out_kind kind = think ? ATH_OUT_THINKING : ATH_OUT_TEXT;
    const char *tag = think ? "</think>" : "<tool_call>";
    const char *s = p->in.data;
    size_t n = p->in.len, i = 0, hold = n;
    for (; i < n; i++) {
        if (s[i] != '<')
            continue;
        const int r = match(s + i, n - i, tag);
        if (r == -1 && !final) {
            hold = i;
            break;
        }
        if (r != 1)
            continue;
        ATH_CHECK(emit(p, kind, s, i, NULL));
        if (think) {
            consume(p, i + strlen(tag));
            p->mode = P_TEXT;
        } else {
            consume(p, i);   /* the call keeps its tag until it is known to be well formed */
            p->mode = P_CALL;
        }
        *progress = true;
        return ATH_OK;
    }
    ATH_CHECK(emit(p, kind, s, hold, NULL));
    *progress = hold > 0;
    consume(p, hold);
    return ATH_OK;
}

/* "<tool_call>\n<function=NAME>\n" (\r\n too): the call begins once NAME is complete. */
static ath_status step_call(parser *p, ath_parse_state *st, bool final, bool *progress)
{
    const char *s = p->in.data;
    size_t n = p->in.len, i = 11;   /* after <tool_call> */
    if (i < n && s[i] == '\r')
        i++;
    int r = i < n ? (s[i] == '\n' ? 1 : 0) : -1;
    if (r == 1) {
        i++;
        r = i < n ? match(s + i, n - i, "<function=") : -1;
    }
    size_t name = i + 10, end = name;
    if (r == 1) {
        while (end < n && s[end] != '>' && s[end] != '\n' && end - name < 256)
            end++;
        if (end < n && s[end] == '>') {
            char *fn = ath_arena_strndup(st->a, s + name, end - name);
            if (!fn)
                return ATH_ERR_NOMEM;
            ATH_CHECK(emit(p, ATH_OUT_TOOL_CALL_BEGIN, NULL, 0, fn));
            p->n_params = 0;
            consume(p, end + 1);
            p->mode = P_FUNC;
            *progress = true;
            return ATH_OK;
        }
        if (end == n && !final)
            return ATH_OK;   /* the name may continue */
    } else if (r == -1 && !final) {
        return ATH_OK;
    }
    /* Malformed: <tool_call> and what follows are text. */
    ATH_CHECK(emit(p, ATH_OUT_TEXT, s, 11, NULL));
    consume(p, 11);
    p->mode = P_TEXT;
    *progress = true;
    return ATH_OK;
}

/* Between parameters: a newline, then <parameter=NAME>\n, or </function>. */
static ath_status step_func(parser *p, bool final, bool *progress)
{
    const char *s = p->in.data;
    size_t n = p->in.len, i = 0;
    while (i < n && (s[i] == '\n' || s[i] == '\r'))
        i++;
    if (i == n) {
        if (final) {
            ATH_CHECK(end_call(p));
            p->mode = P_TEXT;
        }
        consume(p, i);
        *progress = i > 0 || final;
        return ATH_OK;
    }
    int rp = match(s + i, n - i, "<parameter="), rf = match(s + i, n - i, "</function>");
    if (rp == 1) {
        size_t name = i + 11, end = name;
        while (end < n && s[end] != '>' && s[end] != '\n' && end - name < 256)
            end++;
        if (end < n && s[end] == '>') {
            ath_buf_clear(&p->name);
            ATH_CHECK(ath_buf_append(&p->name, s + name, end - name));
            end++;
            if (end < n && s[end] == '\r')
                end++;
            if (end < n && s[end] == '\n')
                end++;
            else if (end == n && !final)
                return ATH_OK;   /* wait for the newline that follows the tag */
            consume(p, end);
            p->mode = P_VALUE;
            *progress = true;
            return ATH_OK;
        }
        if (end == n && !final)
            return ATH_OK;
    } else if (rf == 1) {
        consume(p, i + 11);
        p->mode = P_CLOSE;
        *progress = true;
        return ATH_OK;
    } else if ((rp == -1 || rf == -1) && !final) {
        return ATH_OK;
    }
    /* Malformed: close the call; the rest is text. */
    ATH_CHECK(end_call(p));
    consume(p, i);
    p->mode = P_TEXT;
    *progress = true;
    return ATH_OK;
}

/* A parameter value, until \n</parameter> (or </function>, if the model
 * forgot to close the parameter). */
static ath_status step_value(parser *p, ath_parse_state *st, bool final, bool *progress)
{
    /* Search only the bytes not searched before (a tag may straddle). */
    size_t from = p->scanned > 12 ? p->scanned - 12 : 0;
    text t = {p->in.data, p->in.len}, rest = {t.s + from, t.n - from};
    ptrdiff_t e = find(rest, "</parameter>", false), f = find(rest, "</function>", false);
    e = e < 0 ? -1 : e + (ptrdiff_t)from;
    f = f < 0 ? -1 : f + (ptrdiff_t)from;
    p->scanned = t.n;
    size_t end, skip;
    if (e >= 0 && (f < 0 || e < f)) {
        end = (size_t)e, skip = 12;
    } else if (f >= 0) {
        end = (size_t)f, skip = 0;   /* </function> stays for step_func */
    } else if (final) {
        end = t.n, skip = 0;
    } else {
        return ATH_OK;   /* the value continues */
    }
    p->scanned = 0;
    size_t len = end;
    if (len && t.s[len - 1] == '\n')
        len--;
    if (len && t.s[len - 1] == '\r')
        len--;
    ATH_CHECK(put_param(p, st->a, t.s, len));
    consume(p, end + skip);
    p->mode = P_FUNC;
    *progress = true;
    return ATH_OK;
}

/* After </function>: a newline, then </tool_call>. Anything else ends the call there. */
static ath_status step_close(parser *p, bool final, bool *progress)
{
    const char *s = p->in.data;
    size_t n = p->in.len, i = 0;
    while (i < n && (s[i] == '\n' || s[i] == '\r'))
        i++;
    int r = i < n ? match(s + i, n - i, "</tool_call>") : -1;
    if (r == -1 && !final)
        return ATH_OK;
    ATH_CHECK(end_call(p));
    consume(p, r == 1 ? i + 12 : i);
    p->mode = P_TEXT;
    *progress = true;
    return ATH_OK;
}

ath_status ath_qwen4_parse(ath_parse_state *st, const char *piece, size_t n, ath_out_event *events, int32_t cap,
                           int32_t *n_events)
{
    parser *p = st->priv;
    if (!p) {
        p = ath_arena_zalloc(st->a, sizeof *p, _Alignof(parser));
        if (!p)
            return ATH_ERR_NOMEM;
        ath_buf_init(&p->in, st->a);
        ath_buf_init(&p->out, st->a);
        ath_buf_init(&p->name, st->a);
        p->mode = st->opts & ATH_CHAT_THINKING ? P_THINK : P_TEXT;
        st->priv = p;
    }
    const bool final = piece == NULL;
    *n_events = 0;
    p->ev = events;
    p->cap = cap;
    p->n_ev = 0;
    if (cap > p->off_cap) {
        p->ev_off = ath_arena_alloc(st->a, (size_t)cap * sizeof *p->ev_off, _Alignof(size_t));
        if (!p->ev_off)
            return ATH_ERR_NOMEM;
        p->off_cap = cap;
    }
    ath_buf_clear(&p->out);
    if (n)
        ATH_CHECK(ath_buf_append(&p->in, piece, n));
    if (!p->in.data)
        ATH_CHECK(ath_buf_append(&p->in, "", 0));

    for (bool progress = true; progress;) {
        progress = false;
        switch (p->mode) {
        case P_TEXT:
        case P_THINK: ATH_CHECK(step_prose(p, final, &progress)); break;
        case P_CALL:  ATH_CHECK(step_call(p, st, final, &progress)); break;
        case P_FUNC:  ATH_CHECK(step_func(p, final, &progress)); break;
        case P_VALUE: ATH_CHECK(step_value(p, st, final, &progress)); break;
        case P_CLOSE: ATH_CHECK(step_close(p, final, &progress)); break;
        }
        if (final && !p->in.len && (p->mode == P_TEXT || p->mode == P_THINK))
            break;
    }
    for (int32_t i = 0; i < p->n_ev; i++)
        events[i].data = events[i].len ? p->out.data + p->ev_off[i] : NULL;
    *n_events = p->n_ev;
    return ATH_OK;
}
