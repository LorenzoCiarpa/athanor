/* spec.c: speculative decoding with the draft head on the CPU. See spec.h. */
#include "infer/spec.h"

#include <math.h>
#include <string.h>

static size_t buf_bytes(const ath_model *m, const ath_state *s, uint32_t i)
{
    const ath_state_spec *sp = &m->states[i];
    const size_t es = ath_dtype_size(sp->kind == ATH_STATE_RECURRENT ? ATH_DTYPE_F32
                                     : sp->kind == ATH_STATE_IDS     ? ATH_DTYPE_I32
                                                                     : s->act);
    return (size_t)(sp->fixed + sp->per_token * s->capacity) * es;
}

/* The buffers a pass changes and leaves after each token (ath_batch.steps). */
static bool stepped(ath_state_kind k)
{
    return k == ATH_STATE_CONV || k == ATH_STATE_RECURRENT || k == ATH_STATE_IDS;
}

/* A hidden row: draft_width values (hidden_size, or Qwen4's branches). */
static size_t row_bytes(const ath_spec *sp)
{
    return (size_t)sp->m->draft_width * ath_dtype_size(sp->s->act);
}

static void *row(const ath_spec *sp, const ath_tensor *t, int32_t i)
{
    return (char *)t->data + (size_t)i * row_bytes(sp);
}

/* The first n rows of t (a [rows, draft_width] tensor) as a tensor. */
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
    sp->max_guesses = 1;
    sp->hid_state = -1;
    for (uint32_t i = 0; i < m->n_states; i++)
        if (m->states[i].kind == ATH_STATE_HIDDEN)
            sp->hid_state = (int32_t)i;
    if (sp->hid_state < 0)
        return ATH_ERR_INVALID_ARG;
    const int64_t V = m->vocab_size, H = m->draft_width;
    const size_t rb = row_bytes(sp);
    ATH_CHECK(ath_tensor_init(&sp->hid, s->act, 2, (int64_t[]){ATH_SPEC_ROWS, H},
                              ath_arena_alloc(a, ATH_SPEC_ROWS * rb, 64), ATH_TIER_RAM));
    ATH_CHECK(ath_tensor_init(&sp->dhid, s->act, 2, (int64_t[]){ATH_SPEC_ROWS, H},
                              ath_arena_alloc(a, ATH_SPEC_ROWS * rb, 64), ATH_TIER_RAM));
    for (int i = 0; i < 2; i++)
        ATH_CHECK(ath_tensor_init(&sp->dout[i], s->act, 2, (int64_t[]){1, H}, ath_arena_alloc(a, rb, 64),
                                  ATH_TIER_RAM));
    sp->steps = ath_arena_zalloc(a, (m->n_states ? m->n_states : 1) * sizeof *sp->steps, _Alignof(void *));
    sp->logits = ath_arena_alloc(a, (size_t)(ATH_SPEC_ROWS * V) * sizeof(float), 64);
    sp->dlogits = ath_arena_alloc(a, (size_t)V * sizeof(float), 64);
    sp->in_extra = ath_arena_zalloc(a, (size_t)V, 1);
    sp->extra = ath_arena_alloc(a, (size_t)V * sizeof *sp->extra, 64);
    if (!sp->hid.data || !sp->dhid.data || !sp->dout[0].data || !sp->dout[1].data || !sp->steps || !sp->logits ||
        !sp->dlogits || !sp->in_extra || !sp->extra)
        return ATH_ERR_NOMEM;
    for (uint32_t i = 0; i < m->n_states; i++)
        if (stepped(m->states[i].kind) &&
            !(sp->steps[i] = ath_arena_alloc(a, (ATH_SPEC_ROWS - 1) * buf_bytes(m, s, i), 64)))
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

void ath_spec_chain(ath_spec *sp, int32_t max_guesses, float p_min)
{
    sp->max_guesses = max_guesses < 1 ? 1 : max_guesses > ATH_SPEC_MAX_GUESSES ? ATH_SPEC_MAX_GUESSES : max_guesses;
    sp->p_min = p_min;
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
 * them, the hidden rows there (rows). With guess: the guess of the last row
 * (greedy), with prob its probability under the head (NULL: not wanted),
 * and with out the last row's output, a guess further ahead's input. */
static ath_status draft(ath_spec *sp, const int32_t *tokens, int32_t n, int32_t pos0, const ath_tensor *rows,
                        int32_t *guess, float *prob, ath_tensor *out)
{
    const double t0 = ath_clock_s();
    ath_tensor l;
    const int64_t cols = sp->head_rows ? (int64_t)sp->head_rows + sp->n_extra : sp->m->vocab_size;
    ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){1, cols}, sp->dlogits, ATH_TIER_RAM));
    const ath_draft d = {.tokens = tokens, .hidden = rows, .n_tokens = n, .pos0 = pos0, .logits = guess ? &l : NULL,
                         .head_rows = sp->head_rows, .extra = sp->extra, .n_extra = sp->head_rows ? sp->n_extra : 0,
                         .hidden_out = guess ? out : NULL};
    ath_status st = ath_model_draft(sp->m, &d, sp->s, &sp->scratch, sp->pool);
    if (st == ATH_OK && guess) {
        static const ath_sampler greedy = {0, 0, 1, 0};
        int32_t i;
        st = ath_sample_ref(&l, &greedy, 0, &sp->scratch, &i);
        if (st == ATH_OK && prob) {   /* 1 / Σ exp(l − l_max) over the ids scored */
            const float *z = sp->dlogits;
            double sum = 0;
            for (int64_t c = 0; c < cols; c++)
                sum += expf(z[c] - z[i]);
            *prob = (float)(1.0 / sum);
        }
        *guess = sp->head_rows && i >= sp->head_rows ? sp->extra[i - sp->head_rows] : i;
    }
    sp->t_draft += ath_clock_s() - t0;
    return st;
}

/* The draft head's rows (as draft()), the last one at n_past − 1 with the
 * token pending, then the chain of guesses: the first from the last row,
 * each next one from a row one position further with the guess before it
 * and the head's own output, while the chain so far is likely enough (the
 * product of the head's probabilities of its guesses) and the next pass
 * has room. */
static ath_status chain(ath_spec *sp, const int32_t *tokens, int32_t n, int32_t pos0, const ath_tensor *rows)
{
    const bool more = sp->max_guesses > 1;
    const int32_t room = sp->s->capacity - sp->s->n_past - 1;   /* guesses the next pass can hold */
    float p = 1.0f;
    ATH_CHECK(draft(sp, tokens, n, pos0, rows, &sp->guess[0], more ? &p : NULL, more ? &sp->dout[0] : NULL));
    int32_t c = 1;
    float cum = p;
    for (; c < sp->max_guesses && c < room && cum >= sp->p_min; c++) {
        ATH_CHECK(draft(sp, &sp->guess[c - 1], 1, pos0 + n - 1 + c, &sp->dout[(c - 1) & 1], &sp->guess[c],
                        c + 1 < sp->max_guesses ? &p : NULL, &sp->dout[c & 1]));
        cum *= p;
    }
    sp->n_guess = c < room ? c : room > 0 ? room : 0;
    return ATH_OK;
}

ath_status ath_spec_feed(ath_spec *sp, const int32_t *ids, int32_t n, float *logits)
{
    ath_state *s = sp->s;
    sp->n_pend = 0;
    sp->n_guess = 0;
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
        ATH_CHECK(ath_tensor_init(&h, s->act, 2, (int64_t[]){T, sp->m->draft_width},
                                  ath_arena_alloc(&sp->scratch, (size_t)T * rb, 64), ATH_TIER_RAM));
        ATH_CHECK(ath_tensor_init(&dh, s->act, 2, (int64_t[]){nr > 0 ? nr : 1, sp->m->draft_width},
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
            st = draft(sp, ids + a + (r0 ? 0 : 1), nr, r0 ? P - 1 : 0, &dh, NULL, NULL, NULL);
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
    ATH_CHECK(chain(sp, &first, 1, n - 1, &rows));
    s->n_draft = n;
    sp->pend = first;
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
    ATH_CHECK(ath_sample_ref(&l, &sp->p, u, &sp->scratch, tok));
    note(sp, tok, 1);
    return ATH_OK;
}

ath_status ath_spec_step(ath_spec *sp, double u0, double (*next)(void *u, int32_t last), void *u,
                         int32_t out[ATH_SPEC_ROWS], int32_t *n_out)
{
    ath_state *s = sp->s;
    if (sp->n_pend != 1)
        return ATH_ERR_INVALID_ARG;
    const int32_t n = s->n_past, m = sp->n_guess, k = m + 1;
    if (n + k > s->capacity)
        return ATH_ERR_RANGE;
    const size_t rb = row_bytes(sp);
    int32_t toks[ATH_SPEC_ROWS];
    toks[0] = sp->pend;
    for (int32_t i = 0; i < m; i++)
        toks[i + 1] = sp->guess[i];

    /* the pending token and the chain in one pass, the states after each
     * of its tokens kept */
    ath_tensor l, h = first_rows(&sp->hid, k);
    ATH_CHECK(ath_tensor_init(&l, ATH_DTYPE_F32, 2, (int64_t[]){k, sp->m->vocab_size}, sp->logits, ATH_TIER_RAM));
    const ath_batch b = {.tokens = toks, .n_tokens = k, .logits = &l, .hidden = &h, .steps = k > 1 ? sp->steps : NULL};
    ATH_CHECK(forward(sp, &b));
    sp->passes++;
    sp->guesses += (uint64_t)m;

    /* row r's token, while row r − 1's was the guess */
    int32_t r = 0, nout = 0, x;
    bool stop = false;
    ATH_CHECK(choose(sp, 0, u0, &x));
    out[nout++] = x;
    while (r < m && x == sp->guess[r]) {
        sp->accepted++;
        const double ur = next ? next(u, x) : 0.0;
        if (ur < 0) {   /* plain decoding stops after x, which ran as guess r */
            stop = true;
            break;
        }
        ATH_CHECK(choose(sp, ++r, ur, &x));
        out[nout++] = x;
    }
    *n_out = nout;
    sp->tokens += (uint64_t)nout;

    /* the pass's tokens kept: the pending one and the guesses kept (and,
     * when the answer stops, the guess it stops on); the states after the
     * last of them */
    const int32_t kept = stop ? r + 2 : r + 1;
    if (kept < k)
        for (uint32_t i = 0; i < sp->m->n_states; i++)
            if (sp->steps[i]) {
                const size_t bb = buf_bytes(sp->m, s, i);
                memcpy(s->buf[i], (const char *)sp->steps[i] + (size_t)(kept - 1) * bb, bb);
            }
    s->n_past = n + kept;
    memcpy(s->buf[sp->hid_state], row(sp, &sp->hid, kept - 1), rb);

    /* the draft head on positions n … n + r, whose next tokens are out[0 … r] */
    memcpy(sp->dhid.data, sp->hid.data, (size_t)(r + 1) * rb);
    const ath_tensor rows = first_rows(&sp->dhid, r + 1);
    s->n_draft = n + r + 1;
    if (stop) {   /* the answer ends: the row at n + r + 1 waits in the state */
        sp->n_pend = 0;
        sp->n_guess = 0;
        return draft(sp, out, r + 1, n, &rows, NULL, NULL, NULL);
    }
    sp->pend = x;
    return chain(sp, out, r + 1, n, &rows);
}
