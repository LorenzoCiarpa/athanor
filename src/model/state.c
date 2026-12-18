/* state.c: per-sequence state and the forward entry point. See model.h.
 *
 * A model lists its state as specs (kind, layer, element counts); this file
 * turns them into host buffers for one sequence and is the only way into a
 * family's forward pass, so that every family gets the same argument checks
 * and the same bookkeeping of positions and scratch memory.
 */
#include "model/model.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Buffers start on a cache line, which also satisfies every element type. */
#define STATE_ALIGN 64

static const char *const kind_names[] = {"kv", "conv", "recurrent", "hidden", "ids"};
_Static_assert(ATH_ARRAY_LEN(kind_names) == ATH_STATE_KIND_COUNT, "one name per state kind");

const char *ath_state_kind_name(ath_state_kind k)
{
    return (unsigned)k < ATH_STATE_KIND_COUNT ? kind_names[k] : "?";
}

static bool act_ok(ath_dtype act)
{
    return act == ATH_DTYPE_BF16 || act == ATH_DTYPE_F32;
}

/* Bytes of one buffer: the recurrent state is fp32 (it accumulates every
 * token of the sequence), token ids int32, the others hold activations. */
static ath_status spec_bytes(const ath_state_spec *sp, ath_dtype act, int32_t capacity, size_t *out)
{
    const ath_dtype dt = sp->kind == ATH_STATE_RECURRENT ? ATH_DTYPE_F32
                       : sp->kind == ATH_STATE_IDS     ? ATH_DTYPE_I32
                                                       : act;
    if (sp->fixed < 0 || sp->per_token < 0 || capacity < 0)
        return ATH_ERR_RANGE;
    const uint64_t es = ath_dtype_size(dt), cap = (uint64_t)capacity;
    const uint64_t pt = (uint64_t)sp->per_token, fx = (uint64_t)sp->fixed;
    if (fx > SIZE_MAX / es || (pt && cap > (SIZE_MAX / es - fx) / pt))
        return ATH_ERR_RANGE;
    *out = (size_t)((fx + pt * cap) * es);
    return ATH_OK;
}

ath_status ath_state_bytes(const ath_model *m, ath_dtype act, int32_t capacity, size_t *bytes)
{
    if (!m || !bytes || !act_ok(act) || capacity < 0)
        return ATH_ERR_INVALID_ARG;
    size_t total = 0;
    for (uint32_t i = 0; i < m->n_states; i++) {
        size_t b;
        ATH_CHECK(spec_bytes(&m->states[i], act, capacity, &b));
        b = (b + STATE_ALIGN - 1) / STATE_ALIGN * STATE_ALIGN;   /* as allocated */
        if (b > SIZE_MAX - total)
            return ATH_ERR_RANGE;
        total += b;
    }
    *bytes = total;
    return ATH_OK;
}

ath_status ath_state_init(ath_state *s, const ath_model *m, ath_dtype act, int32_t capacity,
                          ath_arena *a)
{
    if (!s || !m || !a)
        return ATH_ERR_INVALID_ARG;
    if (!act_ok(act)) {
        ath_log(ATH_LOG_ERROR, "state: activation dtype %s; expected bf16 or f32", ath_dtype_name(act));
        return ATH_ERR_TYPE;
    }
    if (capacity < 1) {
        ath_log(ATH_LOG_ERROR, "state: capacity %d; expected at least 1 token", capacity);
        return ATH_ERR_INVALID_ARG;
    }
    *s = (ath_state){.act = act, .capacity = capacity};
    s->buf = ath_arena_alloc(a, (m->n_states ? m->n_states : 1) * sizeof *s->buf, _Alignof(void *));
    if (!s->buf)
        return ATH_ERR_NOMEM;
    for (uint32_t i = 0; i < m->n_states; i++) {
        size_t b;
        ath_status st = spec_bytes(&m->states[i], act, capacity, &b);
        if (st != ATH_OK) {
            ath_log(ATH_LOG_ERROR, "state: %s state of layer %d does not fit in memory for %d tokens",
                    ath_state_kind_name(m->states[i].kind), m->states[i].layer, capacity);
            return st;
        }
        s->buf[i] = ath_arena_alloc(a, b ? b : 1, STATE_ALIGN);
        if (!s->buf[i])
            return ATH_ERR_NOMEM;
    }
    ath_state_reset(s, m);
    return ATH_OK;
}

void ath_state_reset(ath_state *s, const ath_model *m)
{
    s->n_past = 0;
    s->n_draft = 0;
    for (uint32_t i = 0; i < m->n_states; i++) {
        const ath_state_spec *sp = &m->states[i];
        if (sp->kind == ATH_STATE_KV)
            continue;
        size_t b = 0;
        if (spec_bytes(sp, s->act, s->capacity, &b) == ATH_OK)
            memset(s->buf[i], 0, b);
    }
}

/* ---- forward ------------------------------------------------------------------ */

ath_status ath_state_copy(ath_state *dst, const ath_state *src, const ath_model *m)
{
    if (!dst || !src || !m || dst->act != src->act || dst->capacity != src->capacity || !dst->buf || !src->buf)
        return ATH_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < m->n_states; i++) {
        size_t b;
        ATH_CHECK(spec_bytes(&m->states[i], src->act, src->capacity, &b));
        memcpy(dst->buf[i], src->buf[i], b);
    }
    dst->n_past = src->n_past;
    dst->n_draft = src->n_draft;
    return ATH_OK;
}

static ath_status bad(ath_status st, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

static ath_status bad(ath_status st, const char *fmt, ...)
{
    char msg[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    ath_log(ATH_LOG_ERROR, "forward: %s", msg);
    return st;
}

static ath_status check_logits(const ath_model *m, const ath_batch *b)
{
    const ath_tensor *l = b->logits;
    if (!l)
        return ATH_OK;
    if (!l->data)
        return bad(ATH_ERR_INVALID_ARG, "logits: no data");
    if (l->dtype != ATH_DTYPE_F32)
        return bad(ATH_ERR_TYPE, "logits: dtype %s; expected f32", ath_dtype_name(l->dtype));
    if (l->tier != ATH_TIER_RAM && l->tier != ATH_TIER_PINNED)
        return bad(ATH_ERR_UNSUPPORTED, "logits: tensor in %s; expected host memory", ath_tier_name(l->tier));
    if (l->ndim != 2 || l->shape[1] != m->vocab_size || (l->shape[0] != b->n_tokens && l->shape[0] != 1) ||
        !ath_tensor_is_contiguous(l))
        return bad(ATH_ERR_INVALID_ARG, "logits: expected a contiguous [%d, %d] or [1, %d] tensor",
                   b->n_tokens, m->vocab_size, m->vocab_size);
    return ATH_OK;
}

ath_status ath_model_prepare(ath_model *m, ath_arena *a, ath_pool *pool)
{
    if (!m || !m->family || !a)
        return bad(ATH_ERR_INVALID_ARG, "missing model or arena");
    return m->family->prepare ? m->family->prepare(m, a, pool) : ATH_OK;
}

/* A [n, draft_width] tensor in the state's activation dtype, contiguous. */
static ath_status check_hidden(const ath_model *m, const ath_state *s, const ath_tensor *t, int32_t n,
                               const char *what)
{
    if (t->dtype != s->act)
        return bad(ATH_ERR_TYPE, "%s hidden rows: %s; the state's activations are %s", what, ath_dtype_name(t->dtype),
                   ath_dtype_name(s->act));
    if (!t->data || t->ndim != 2 || t->shape[0] != n || t->shape[1] != m->draft_width ||
        !ath_tensor_is_contiguous(t))
        return bad(ATH_ERR_INVALID_ARG, "%s hidden rows: expected %s [%d, %d]", what, ath_dtype_name(s->act), n,
                   m->draft_width);
    return ATH_OK;
}

ath_status ath_model_draft(const ath_model *m, const ath_draft *d, ath_state *s, ath_arena *scratch,
                           ath_pool *pool)
{
    if (!m || !m->family || !d || !s || !scratch)
        return bad(ATH_ERR_INVALID_ARG, "missing model, rows, state or scratch arena");
    if (!m->family->draft || m->n_draft_layers < 1)
        return bad(ATH_ERR_UNSUPPORTED, "the model has no draft head");
    if (!s->buf || !act_ok(s->act))
        return bad(ATH_ERR_INVALID_ARG, "state not initialized (ath_state_init)");
    if (d->n_tokens < 1 || !d->tokens || !d->hidden)
        return bad(ATH_ERR_INVALID_ARG, "empty draft rows");
    /* rows past n_past too: guesses further ahead (step C7) */
    if (d->pos0 < 0 || d->n_tokens > s->capacity - d->pos0)
        return bad(ATH_ERR_RANGE, "draft rows at %d to %d in a state of %d", d->pos0, d->pos0 + d->n_tokens - 1,
                   s->capacity);
    for (int32_t i = 0; i < d->n_tokens; i++)
        if (d->tokens[i] < 0 || d->tokens[i] >= m->vocab_size)
            return bad(ATH_ERR_RANGE, "draft token %d at index %d is outside the vocabulary", d->tokens[i], i);
    ATH_CHECK(check_hidden(m, s, d->hidden, d->n_tokens, "draft"));
    if (d->head_rows < 0 || d->head_rows > m->vocab_size || d->head_rows % 16 || d->n_extra < 0 ||
        (d->n_extra && (!d->head_rows || !d->extra)) || d->n_extra > m->vocab_size - d->head_rows)
        return bad(ATH_ERR_INVALID_ARG, "draft: head rows %d (a multiple of 16) and %d extra ids", d->head_rows,
                   d->n_extra);
    for (int32_t i = 0; i < d->n_extra; i++)
        if (d->extra[i] < d->head_rows || d->extra[i] >= m->vocab_size)
            return bad(ATH_ERR_RANGE, "draft: extra id %d outside [%d, %d)", d->extra[i], d->head_rows,
                       m->vocab_size);
    const int64_t cols = d->head_rows ? (int64_t)d->head_rows + d->n_extra : m->vocab_size;
    if (d->logits && (d->logits->dtype != ATH_DTYPE_F32 || d->logits->ndim != 2 || d->logits->shape[0] != 1 ||
                      d->logits->shape[1] != cols || !d->logits->data))
        return bad(ATH_ERR_INVALID_ARG, "draft logits: expected f32 [1, %lld]", (long long)cols);
    if (d->hidden_out)
        ATH_CHECK(check_hidden(m, s, d->hidden_out, 1, "draft output"));
    ath_arena_pos mark = ath_arena_mark(scratch);
    ath_status st = m->family->draft(m, d, s, scratch, pool);
    ath_arena_reset(scratch, mark);
    return st;
}

ath_status ath_model_forward(const ath_model *m, const ath_batch *b, ath_state *s, const ath_hooks *h,
                             ath_arena *scratch, ath_pool *pool)
{
    if (!m || !m->family || !b || !s || !scratch)
        return bad(ATH_ERR_INVALID_ARG, "missing model, batch, state or scratch arena");
    if (!m->family->forward)
        return bad(ATH_ERR_UNSUPPORTED, "family %s has no forward pass", m->family->name);
    if (!s->buf || !act_ok(s->act))
        return bad(ATH_ERR_INVALID_ARG, "state not initialized (ath_state_init)");
    if (b->n_tokens < 1 || !b->tokens)
        return bad(ATH_ERR_INVALID_ARG, "empty batch");
    if (s->n_past < 0 || b->n_tokens > s->capacity - s->n_past)
        return bad(ATH_ERR_RANGE, "%d tokens after %d do not fit in a state of %d", b->n_tokens, s->n_past,
                   s->capacity);
    for (int32_t i = 0; i < b->n_tokens; i++)
        if (b->tokens[i] < 0 || b->tokens[i] >= m->vocab_size)
            return bad(ATH_ERR_RANGE, "token %d at index %d is outside the vocabulary [0, %d)", b->tokens[i], i,
                       m->vocab_size);
    ATH_CHECK(check_logits(m, b));
    if (b->hidden)
        ATH_CHECK(check_hidden(m, s, b->hidden, b->n_tokens, "batch"));

    ath_profile *prof = h ? h->profile : NULL;
    const double t0 = prof ? ath_clock_s() : 0.0;
    /* a prompt's pool runs are short and many: the workers wait busy
     * between them (ath_pool_spin; step C4), yielding their cores now and
     * then (step C5: from 16 tokens, a 128-token prompt +4.5 %); decode
     * keeps them sleeping */
    enum { SPIN_MIN_TOKENS = 16, SPIN_US = 200 };
    const bool spin = b->n_tokens >= SPIN_MIN_TOKENS;
    if (spin)
        ath_pool_spin(pool, SPIN_US);
    ath_arena_pos mark = ath_arena_mark(scratch);
    ath_status st = m->family->forward(m, b, s, h, scratch, pool);
    ath_arena_reset(scratch, mark);
    if (spin)
        ath_pool_spin(pool, 0);
    if (prof) {
        prof->total += ath_clock_s() - t0;
        prof->calls++;
        prof->tokens += b->n_tokens;
    }
    if (st == ATH_OK)
        s->n_past += b->n_tokens;
    return st;
}

const char *ath_prof_kind_name(ath_prof_kind k)
{
    static const char *const names[ATH_PROF_KINDS] = {
        [ATH_PROF_MATMUL]      = "matmul",
        [ATH_PROF_HEAD]        = "head",
        [ATH_PROF_ATTENTION]   = "attention",
        [ATH_PROF_RECURRENCE]  = "recurrence",
        [ATH_PROF_CONV]        = "conv",
        [ATH_PROF_NORM]        = "norm",
        [ATH_PROF_ELEMENTWISE] = "elementwise",
    };
    return (unsigned)k < ATH_PROF_KINDS ? names[k] : "unknown";
}
