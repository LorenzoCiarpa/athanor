/* spec.c: speculative decoding with the draft head on the CPU. See spec.h. */
#include "infer/spec.h"

#include <string.h>

static size_t buf_bytes(const ath_model *m, const ath_state *s, uint32_t i)
{
    const ath_state_spec *sp = &m->states[i];
    const size_t es = ath_dtype_size(sp->kind == ATH_STATE_RECURRENT ? ATH_DTYPE_F32 : s->act);
    return (size_t)(sp->fixed + sp->per_token * s->capacity) * es;
}

static bool fixed_size(ath_state_kind k)
{
    return k == ATH_STATE_CONV || k == ATH_STATE_RECURRENT || k == ATH_STATE_HIDDEN;
}

static size_t row_bytes(const ath_spec *sp)
{
    return (size_t)sp->m->hidden_size * ath_dtype_size(sp->s->act);
}

static void *row(const ath_spec *sp, const ath_tensor *t, int32_t i)
{
    return (char *)t->data + (size_t)i * row_bytes(sp);
}

/* The first n rows of t (a [rows, hidden] tensor) as a tensor. */
static ath_tensor first_rows(const ath_tensor *t, int32_t n)
{
    ath_tensor v = *t;
    v.shape[0] = n;
    return v;
}

ath_status ath_spec_open(ath_spec *sp, const ath_model *m, ath_state *s, ath_pool *pool, const ath_sampler *p,
                         int32_t chunk, ath_arena *a)
{
    memset(sp, 0, sizeof *sp);
    if (!m || !s || !p || !a)
        return ATH_ERR_INVALID_ARG;
    if (m->n_draft_layers < 1)
        return ATH_ERR_UNSUPPORTED;
    sp->m = m, sp->s = s, sp->pool = pool, sp->p = *p;
    sp->chunk = chunk > 0 ? chunk : 4096;
    sp->hid_state = -1;
    for (uint32_t i = 0; i < m->n_states; i++)
        if (m->states[i].kind == ATH_STATE_HIDDEN)
            sp->hid_state = (int32_t)i;
    if (sp->hid_state < 0)
        return ATH_ERR_INVALID_ARG;
    const int64_t V = m->vocab_size;
    const int64_t shape[2] = {ATH_SPEC_ROWS, m->hidden_size};
    ATH_CHECK(ath_tensor_init(&sp->hid, s->act, 2, shape, ath_arena_alloc(a, ATH_SPEC_ROWS * row_bytes(sp), 64),
                              ATH_TIER_RAM));
    ATH_CHECK(ath_tensor_init(&sp->dhid, s->act, 2, shape, ath_arena_alloc(a, ATH_SPEC_ROWS * row_bytes(sp), 64),
                              ATH_TIER_RAM));
    sp->saved = ath_arena_zalloc(a, (m->n_states ? m->n_states : 1) * sizeof *sp->saved, _Alignof(void *));
    sp->logits = ath_arena_alloc(a, (size_t)(ATH_SPEC_ROWS * V) * sizeof(float), 64);
    sp->dlogits = ath_arena_alloc(a, (size_t)V * sizeof(float), 64);
    sp->in_extra = ath_arena_zalloc(a, (size_t)V, 1);
    sp->extra = ath_arena_alloc(a, (size_t)V * sizeof *sp->extra, 64);
    if (!sp->hid.data || !sp->dhid.data || !sp->saved || !sp->logits || !sp->dlogits || !sp->in_extra || !sp->extra)
        return ATH_ERR_NOMEM;
    for (uint32_t i = 0; i < m->n_states; i++)
        if (fixed_size(m->states[i].kind) && !(sp->saved[i] = ath_arena_alloc(a, buf_bytes(m, s, i), 64)))
            return ATH_ERR_NOMEM;
    ath_arena_init(&sp->scratch, 0);
    return ATH_OK;
}

void ath_spec_close(ath_spec *sp)
{
    if (!sp || !sp->m)
        return;
    ath_arena_free(&sp->scratch);
    sp->m = NULL;
}

void ath_spec_head(ath_spec *sp, int32_t rows)
{
    rows = rows / 16 * 16;
    if (rows <= 0 || rows >= sp->m->vocab_size || sp->s->act != ATH_DTYPE_BF16)
        rows = 0;
    sp->head_rows = rows;
    memset(sp->in_extra, 0, (size_t)sp->m->vocab_size);
    sp->n_extra = 0;
}

/* Note ids of the sequence for the guess over part of the vocabulary. */
static void note(ath_spec *sp, const int32_t *ids, int32_t n)
{
    for (int32_t i = 0; sp->head_rows && i < n; i++)
        if (ids[i] >= sp->head_rows && !sp->in_extra[ids[i]]) {
            sp->in_extra[ids[i]] = 1;
            sp->extra[sp->n_extra++] = ids[i];
        }
}

static ath_status forward(ath_spec *sp, const ath_batch *b)
{
    const double t0 = ath_clock_s();
    const ath_status st = ath_model_forward(sp->m, b, sp->s, NULL, &sp->scratch, sp->pool);
    sp->t_main += ath_clock_s() - t0;
    return st;
}

/* Rows for the draft head: positions pos0 … pos0 + n − 1, the tokens after
 * them, the main model's outputs there (rows); with guess, the guess of the
 * last row (greedy). */
static ath_status draft(ath_spec *sp, const int32_t *tokens, int32_t n, int32_t pos0, const ath_tensor *rows,
                        int32_t *guess)
{
    const double t0 = ath_clock_s();
    ath_tensor l;
    const int64_t cols = sp->head_rows ? (int64_t)sp->head_rows + sp->n_extra : sp->m->vocab_size;
    ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, cols}, sp->dlogits, ATH_TIER_RAM));
    const ath_draft d = {.tokens = tokens, .hidden = rows, .n_tokens = n, .pos0 = pos0, .logits = guess ? &l : NULL,
                         .head_rows = sp->head_rows, .extra = sp->extra, .n_extra = sp->head_rows ? sp->n_extra : 0};
    ath_status st = ath_model_draft(sp->m, &d, sp->s, &sp->scratch, sp->pool);
    if (st == ATH_OK && guess) {
        sp->guesses++;
        static const ath_sampler greedy = {0, 0, 1, 0};
        st = ath_sample_ref(&l, &greedy, 0, &sp->scratch, guess);
        if (st == ATH_OK && *guess >= sp->head_rows && sp->head_rows)
            *guess = sp->extra[*guess - sp->head_rows];
    }
    sp->t_draft += ath_clock_s() - t0;
    return st;
}

ath_status ath_spec_feed(ath_spec *sp, const int32_t *ids, int32_t n, float *logits)
{
    ath_state *s = sp->s;
    sp->n_pend = 0;
    note(sp, ids, n);
    const size_t rb = row_bytes(sp);
    for (int32_t a = 0; a < n;) {
        const int32_t T = n - a > sp->chunk ? sp->chunk : n - a;
        const int32_t P = s->n_past;
        /* a row the draft head ran with the token a previous answer chose
         * (and did not run) is run again with the token that comes */
        if (s->n_draft > P - 1)
            s->n_draft = P > 0 ? P - 1 : 0;
        ath_arena_pos mark = ath_arena_mark(&sp->scratch);
        /* the outputs of the T tokens, then the draft's rows: the one left
         * waiting at P − 1 (its input in the state) and T − 1 more */
        const int32_t r0 = P > 0 ? 1 : 0, nr = r0 + T - 1;
        ath_tensor h, dh, l;
        ATH_CHECK(ath_tensor_init(&h, s->act, 2, (int64_t[]){T, sp->m->hidden_size},
                                  ath_arena_alloc(&sp->scratch, (size_t)T * rb, 64), ATH_TIER_RAM));
        ATH_CHECK(ath_tensor_init(&dh, s->act, 2, (int64_t[]){nr > 0 ? nr : 1, sp->m->hidden_size},
                                  ath_arena_alloc(&sp->scratch, (size_t)(nr > 0 ? nr : 1) * rb, 64), ATH_TIER_RAM));
        if (!h.data || !dh.data)
            return ATH_ERR_NOMEM;
        const bool want = logits && a + T == n;
        ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, sp->m->vocab_size}, logits, ATH_TIER_RAM));
        const ath_batch b = {.tokens = ids + a, .n_tokens = T, .logits = want ? &l : NULL, .hidden = &h};
        ath_status st = ath_model_forward(sp->m, &b, s, NULL, &sp->scratch, sp->pool);
        if (st == ATH_OK && nr > 0) {
            if (r0)
                memcpy(dh.data, s->buf[sp->hid_state], rb);
            if (T > 1)
                memcpy(row(sp, &dh, r0), h.data, (size_t)(T - 1) * rb);
            st = draft(sp, ids + a + (r0 ? 0 : 1), nr, r0 ? P - 1 : 0, &dh, NULL);
        }
        if (st == ATH_OK)
            memcpy(s->buf[sp->hid_state], row(sp, &h, T - 1), rb);
        ath_arena_reset(&sp->scratch, mark);
        ATH_CHECK(st);
        s->n_draft = P + T - 1;
        a += T;
    }
    return ATH_OK;
}

ath_status ath_spec_begin(ath_spec *sp, int32_t first)
{
    ath_state *s = sp->s;
    if (s->n_past < 1 || first < 0 || first >= sp->m->vocab_size)
        return ATH_ERR_INVALID_ARG;
    note(sp, &first, 1);
    const int32_t n = s->n_past;
    memcpy(sp->dhid.data, s->buf[sp->hid_state], row_bytes(sp));
    const ath_tensor rows = first_rows(&sp->dhid, 1);
    ATH_CHECK(draft(sp, &first, 1, n - 1, &rows, &sp->guess));
    s->n_draft = n;
    sp->pend[0] = first;
    sp->n_pend = 1;
    return ATH_OK;
}

/* The token chosen from row i of the last pass's logits, as plain decoding
 * would choose it. */
static ath_status choose(ath_spec *sp, int32_t i, double u, int32_t *tok)
{
    ath_tensor l;
    ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, sp->m->vocab_size},
                              sp->logits + (size_t)i * (size_t)sp->m->vocab_size, ATH_TIER_RAM));
    return ath_sample_ref(&l, &sp->p, u, &sp->scratch, tok);
}

static void save_fixed(ath_spec *sp, bool back)
{
    for (uint32_t i = 0; i < sp->m->n_states; i++)
        if (sp->saved[i]) {
            const size_t b = buf_bytes(sp->m, sp->s, i);
            if (back)
                memcpy(sp->s->buf[i], sp->saved[i], b);
            else
                memcpy(sp->saved[i], sp->s->buf[i], b);
        }
}

ath_status ath_spec_step(ath_spec *sp, double u0, double (*next)(void *u, int32_t first), void *u, int32_t out[2],
                         int32_t *n_out)
{
    ath_state *s = sp->s;
    if (sp->n_pend < 1)
        return ATH_ERR_INVALID_ARG;
    const int32_t n = s->n_past, k = sp->n_pend + 1;
    if (n + k > s->capacity)
        return ATH_ERR_RANGE;
    const size_t rb = row_bytes(sp);
    int32_t toks[ATH_SPEC_ROWS];
    for (int32_t i = 0; i < sp->n_pend; i++)
        toks[i] = sp->pend[i];
    toks[k - 1] = sp->guess;

    /* the pending tokens and the guess in one pass, the fixed-size state
     * copied first */
    save_fixed(sp, false);
    ath_tensor l, h = first_rows(&sp->hid, k);
    ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){k, sp->m->vocab_size}, sp->logits, ATH_TIER_RAM));
    const ath_batch b = {.tokens = toks, .n_tokens = k, .logits = &l, .hidden = &h};
    ATH_CHECK(forward(sp, &b));
    sp->passes++;

    int32_t x;
    ATH_CHECK(choose(sp, k - 2, u0, &x));
    note(sp, &x, 1);
    out[0] = x;
    *n_out = 1;
    int32_t rows_tok[ATH_SPEC_ROWS];
    if (x == sp->guess) {
        /* the guess holds: the next token from the last row, then the draft
         * head on the k positions this pass ran */
        sp->accepted++;
        const double u1 = next ? next(u, x) : 0.0;
        if (u1 < 0) {
            /* the answer ends with x: the draft head runs the k − 1 rows whose
             * next token is known; the last waits in the state */
            if (k > 1) {
                memcpy(sp->dhid.data, sp->hid.data, (size_t)(k - 1) * rb);
                const ath_tensor rows = first_rows(&sp->dhid, k - 1);
                ATH_CHECK(draft(sp, toks + 1, k - 1, n, &rows, NULL));
            }
            memcpy(s->buf[sp->hid_state], row(sp, &sp->hid, k - 1), rb);
            s->n_draft = n + k - 1;
            sp->n_pend = 0;
            return ATH_OK;
        }
        int32_t y;
        ATH_CHECK(choose(sp, k - 1, u1, &y));
        note(sp, &y, 1);
        out[1] = y;
        *n_out = 2;
        for (int32_t i = 1; i < k; i++)
            rows_tok[i - 1] = toks[i];
        rows_tok[k - 1] = y;
        memcpy(sp->dhid.data, sp->hid.data, (size_t)k * rb);
        const ath_tensor rows = first_rows(&sp->dhid, k);
        ATH_CHECK(draft(sp, rows_tok, k, n, &rows, &sp->guess));
        memcpy(s->buf[sp->hid_state], row(sp, &sp->hid, k - 1), rb);
        s->n_draft = n + k;
        sp->pend[0] = y;
        sp->n_pend = 1;
        return ATH_OK;
    }
    /* the guess fails: the pass undone */
    save_fixed(sp, true);
    s->n_past = n;
    if (sp->n_pend == 1) {
        /* the pending token and x wait for the next pass; the draft head
         * guesses from the output at n, which the undone pass computed */
        memcpy(sp->dhid.data, sp->hid.data, rb);
        const ath_tensor rows = first_rows(&sp->dhid, 1);
        ATH_CHECK(draft(sp, &x, 1, n, &rows, &sp->guess));
        s->n_draft = n + 1;
        sp->pend[1] = x;
        sp->n_pend = 2;
        return ATH_OK;
    }
    /* two pending tokens and x: run the two now, so that a pass never
     * holds more than three tokens */
    sp->reruns++;
    ath_tensor h2 = first_rows(&sp->hid, 2);
    const ath_batch b2 = {.tokens = sp->pend, .n_tokens = 2, .hidden = &h2};
    ATH_CHECK(forward(sp, &b2));
    rows_tok[0] = sp->pend[1];
    rows_tok[1] = x;
    memcpy(sp->dhid.data, sp->hid.data, 2 * rb);
    const ath_tensor rows = first_rows(&sp->dhid, 2);
    ATH_CHECK(draft(sp, rows_tok, 2, n, &rows, &sp->guess));
    memcpy(s->buf[sp->hid_state], row(sp, &sp->hid, 1), rb);
    s->n_draft = n + 2;
    sp->pend[0] = x;
    sp->n_pend = 1;
    return ATH_OK;
}
