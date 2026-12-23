/* state.c: per-sequence state and the forward entry point. See model.h.
 *
 * A model lists its state as specs (kind, layer, element counts); this file
 * turns them into buffers for one sequence, in host memory or on a device
 * (step 8), and is the only way into a family's forward pass, so that every
 * family gets the same argument checks and the same bookkeeping of
 * positions and scratch memory on both.
 */
#include "model/model.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Buffers start on a cache line, which also satisfies every element type. */
#define STATE_ALIGN 64

static const char *const kind_names[] = {"kv", "conv", "recurrent", "hidden", "rows", "ids"};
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
 * token of the sequence), the others hold activations; a KV cache in int8
 * (step 14) holds a byte per element and an f32 scale per group. */
static ath_status spec_bytes(const ath_state_spec *sp, ath_dtype act, ath_dtype kv, int32_t capacity, size_t *out)
{
    if (sp->fixed < 0 || sp->per_token < 0 || capacity < 0)
        return ATH_ERR_RANGE;
    if (sp->kind == ATH_STATE_KV && kv == ATH_DTYPE_I8) {
        if (sp->group <= 0 || sp->per_token % (2 * sp->group))
            return ATH_ERR_UNSUPPORTED;
        const uint64_t cap = (uint64_t)capacity, pt = (uint64_t)sp->per_token, rows = pt / (uint64_t)sp->group;
        if (pt && cap > SIZE_MAX / (pt + 4 * rows))
            return ATH_ERR_RANGE;
        *out = (size_t)(cap * (pt + 4 * rows));
        return ATH_OK;
    }
    const ath_dtype dt = sp->kind == ATH_STATE_RECURRENT ? ATH_DTYPE_F32 : sp->kind == ATH_STATE_IDS ? ATH_DTYPE_I32 : act;
    const uint64_t es = ath_dtype_size(dt), cap = (uint64_t)capacity;
    const uint64_t pt = (uint64_t)sp->per_token, fx = (uint64_t)sp->fixed;
    if (fx > SIZE_MAX / es || (pt && cap > (SIZE_MAX / es - fx) / pt))
        return ATH_ERR_RANGE;
    *out = (size_t)((fx + pt * cap) * es);
    return ATH_OK;
}

static bool kv_ok(ath_dtype act, ath_dtype kv)
{
    return kv == act || kv == ATH_DTYPE_I8;
}

size_t ath_state_buf_bytes(const ath_model *m, const ath_state *s, uint32_t i)
{
    size_t b = 0;
    if (!m || !s || i >= m->n_states || spec_bytes(&m->states[i], s->act, s->kv, s->capacity, &b) != ATH_OK)
        return 0;
    return b;
}

ath_status ath_state_bytes(const ath_model *m, ath_dtype act, int32_t capacity, size_t *bytes)
{
    return ath_state_bytes_kv(m, act, act, capacity, bytes);
}

ath_status ath_state_bytes_kv(const ath_model *m, ath_dtype act, ath_dtype kv, int32_t capacity, size_t *bytes)
{
    if (!m || !bytes || !act_ok(act) || !kv_ok(act, kv) || capacity < 0)
        return ATH_ERR_INVALID_ARG;
    size_t total = 0;
    for (uint32_t i = 0; i < m->n_states; i++) {
        size_t b;
        ATH_CHECK(spec_bytes(&m->states[i], act, kv, capacity, &b));
        b = (b + STATE_ALIGN - 1) / STATE_ALIGN * STATE_ALIGN;   /* as allocated */
        if (b > SIZE_MAX - total)
            return ATH_ERR_RANGE;
        total += b;
    }
    *bytes = total;
    return ATH_OK;
}

/* Whether buffer i is in host memory: every buffer of a host state, and
 * the token ids of any (ATH_STATE_IDS: the CPU reads them). */
static bool host_buf(const ath_state *s, const ath_model *m, uint32_t i)
{
    return !s->dev || m->states[i].kind == ATH_STATE_IDS;
}

/* The buffers of one sequence in host memory (mem NULL) or in device
 * memory (mem set). */
static ath_status init(ath_state *s, const ath_model *m, ath_dtype act, ath_dtype kv, int32_t capacity,
                       const ath_device *d, ath_dev_arena *mem, ath_arena *a)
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
    if (!kv_ok(act, kv)) {
        ath_log(ATH_LOG_ERROR, "state: KV dtype %s; expected the activation dtype or i8", ath_dtype_name(kv));
        return ATH_ERR_TYPE;
    }
    *s = (ath_state){.act = act, .capacity = capacity, .dev = d, .kv = kv};
    s->buf = ath_arena_alloc(a, (m->n_states ? m->n_states : 1) * sizeof *s->buf, _Alignof(void *));
    if (!s->buf)
        return ATH_ERR_NOMEM;
    /* In device memory the buffers are carved from one allocation: one by
     * one, a KV buffer of a long context would leave most of an arena
     * block unused each time (128 MiB buffers in 256 MiB blocks). */
    size_t total = 0;
    for (int pass = mem ? 0 : 1; pass < 2; pass++) {
        char *base = NULL;
        if (mem && pass == 1 && !(base = ath_dev_arena_alloc(mem, total ? total : 1, 0)))
            return ATH_ERR_NOMEM;
        size_t off = 0;
        for (uint32_t i = 0; i < m->n_states; i++) {
            size_t b;
            ath_status st = spec_bytes(&m->states[i], act, kv, capacity, &b);
            if (st == ATH_ERR_UNSUPPORTED) {
                ath_log(ATH_LOG_ERROR, "state: the KV state of layer %d cannot be held in int8",
                        m->states[i].layer);
                return st;
            }
            if (st != ATH_OK) {
                ath_log(ATH_LOG_ERROR, "state: %s state of layer %d does not fit in memory for %d tokens",
                        ath_state_kind_name(m->states[i].kind), m->states[i].layer, capacity);
                return st;
            }
            b = b ? b : 1;
            if (!mem || m->states[i].kind == ATH_STATE_IDS) {
                if (pass == 0)
                    continue;
                if (!(s->buf[i] = ath_arena_alloc(a, b, STATE_ALIGN)))
                    return ATH_ERR_NOMEM;
                continue;
            }
            const size_t sz = (b + ATH_DEV_ALIGN - 1) / ATH_DEV_ALIGN * ATH_DEV_ALIGN;
            if (pass == 0 && sz > SIZE_MAX - total)
                return ATH_ERR_RANGE;
            if (pass == 0)
                total += sz;
            else
                s->buf[i] = base + off;
            off += sz;
        }
    }
    return ath_state_reset(s, m);
}

ath_status ath_state_init(ath_state *s, const ath_model *m, ath_dtype act, int32_t capacity,
                          ath_arena *a)
{
    return init(s, m, act, act, capacity, NULL, NULL, a);
}

ath_status ath_state_init_kv(ath_state *s, const ath_model *m, ath_dtype act, ath_dtype kv, int32_t capacity,
                             ath_arena *a)
{
    return init(s, m, act, kv, capacity, NULL, NULL, a);
}

ath_status ath_state_init_gpu(ath_state *s, const ath_model *m, ath_dtype act, int32_t capacity,
                              const ath_device *d, ath_dev_arena *mem, ath_arena *a)
{
    return ath_state_init_gpu_kv(s, m, act, act, capacity, d, mem, a);
}

ath_status ath_state_init_gpu_kv(ath_state *s, const ath_model *m, ath_dtype act, ath_dtype kv, int32_t capacity,
                                 const ath_device *d, ath_dev_arena *mem, ath_arena *a)
{
    if (!d || !mem)
        return ATH_ERR_INVALID_ARG;
    return init(s, m, act, kv, capacity, d, mem, a);
}

ath_status ath_state_reset(ath_state *s, const ath_model *m)
{
    if (!s || !m || !s->buf)
        return ATH_ERR_INVALID_ARG;
    s->n_past = 0;
    s->n_draft = 0;
    for (uint32_t i = 0; i < m->n_states; i++) {
        const ath_state_spec *sp = &m->states[i];
        if (sp->kind == ATH_STATE_KV || sp->kind == ATH_STATE_ROWS)
            continue;
        size_t b = 0;
        ATH_CHECK(spec_bytes(sp, s->act, s->kv, s->capacity, &b));
        if (!host_buf(s, m, i))
            ATH_CHECK(ath_memset(s->dev, s->buf[i], 0, b, ATH_STREAM_COMPUTE));
        else
            memset(s->buf[i], 0, b);
    }
    return ATH_OK;
}

/* ---- forward ------------------------------------------------------------------ */

ath_status ath_state_copy(ath_state *dst, const ath_state *src, const ath_model *m)
{
    if (!dst || !src || !m || dst->act != src->act || dst->kv != src->kv || dst->capacity != src->capacity ||
        !dst->buf || !src->buf || dst->dev != src->dev)
        return ATH_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < m->n_states; i++) {
        size_t b;
        ATH_CHECK(spec_bytes(&m->states[i], src->act, src->kv, src->capacity, &b));
        if (!host_buf(src, m, i))
            ATH_CHECK(ath_copy(src->dev, dst->buf[i], src->buf[i], b, ATH_STREAM_COMPUTE));
        else
            memcpy(dst->buf[i], src->buf[i], b);
    }
    dst->n_past = src->n_past;
    dst->n_draft = src->n_draft;
    return ATH_OK;
}

/* ---- snapshots (step 14) ---------------------------------------------------------- */

/* The parts of buffer i a snapshot of rows tokens holds, as (offset, bytes)
 * pairs within the buffer: the layout of model.h (keys, values, then in int8
 * their scales), the first rows of each. */
static int snap_parts(const ath_state_spec *sp, const ath_state *s, uint64_t rows, size_t off[4], size_t len[4])
{
    if (sp->kind == ATH_STATE_ROWS) {   /* the first rows of one array */
        size_t b = 0;
        spec_bytes(sp, s->act, s->kv, (int32_t)rows, &b);
        off[0] = 0;
        len[0] = b;
        return 1;
    }
    if (sp->kind != ATH_STATE_KV) {
        size_t b = 0;
        spec_bytes(sp, s->act, s->kv, s->capacity, &b);
        off[0] = 0;
        len[0] = b;
        return 1;
    }
    const uint64_t C = (uint64_t)s->capacity, half = (uint64_t)sp->per_token / 2;
    if (s->kv != ATH_DTYPE_I8) {
        const uint64_t row = half * ath_dtype_size(s->act);
        off[0] = 0, len[0] = rows * row;
        off[1] = C * row, len[1] = rows * row;
        return 2;
    }
    const uint64_t srow = half / (uint64_t)sp->group * sizeof(float);
    off[0] = 0, len[0] = rows * half;
    off[1] = C * half, len[1] = rows * half;
    off[2] = 2 * C * half, len[2] = rows * srow;
    off[3] = 2 * C * half + C * srow, len[3] = rows * srow;
    return 4;
}

static int32_t snap_rows(int32_t n_past, int32_t n_draft)
{
    return n_past > n_draft ? n_past : n_draft;
}

static size_t snap_size(const ath_model *m, const ath_state *s, int32_t rows)
{
    size_t total = 0, off[4], len[4];
    for (uint32_t i = 0; i < m->n_states; i++)
        for (int p = 0, np = snap_parts(&m->states[i], s, (uint64_t)rows, off, len); p < np; p++)
            total += len[p];
    return total;
}

size_t ath_state_snap_bytes(const ath_model *m, const ath_state *s)
{
    if (!m || !s || !s->buf)
        return 0;
    return snap_size(m, s, snap_rows(s->n_past, s->n_draft));
}

/* Copy every part between the state and the snapshot (save: state to
 * snapshot). */
static ath_status snap_copy(ath_state *s, const ath_model *m, int32_t rows, char *snap, bool save)
{
    size_t at = 0, off[4], len[4];
    for (uint32_t i = 0; i < m->n_states; i++)
        for (int p = 0, np = snap_parts(&m->states[i], s, (uint64_t)rows, off, len); p < np; p++) {
            char *b = (char *)s->buf[i] + off[p];
            if (!host_buf(s, m, i))
                ATH_CHECK(ath_copy(s->dev, save ? snap + at : b, save ? b : snap + at, len[p], ATH_STREAM_COMPUTE));
            else
                memcpy(save ? snap + at : b, save ? b : snap + at, len[p]);
            at += len[p];
        }
    return s->dev ? ath_stream_sync(s->dev, ATH_STREAM_COMPUTE) : ATH_OK;
}

ath_status ath_state_snap_save(const ath_state *s, const ath_model *m, void *dst, size_t bytes)
{
    if (!s || !m || !s->buf || !dst || bytes != ath_state_snap_bytes(m, s))
        return ATH_ERR_INVALID_ARG;
    return snap_copy((ath_state *)s, m, snap_rows(s->n_past, s->n_draft), dst, true);
}

ath_status ath_state_snap_load(ath_state *s, const ath_model *m, int32_t n_past, int32_t n_draft, const void *src,
                               size_t bytes)
{
    if (!s || !m || !s->buf || !src || n_past < 0 || n_draft < 0)
        return ATH_ERR_INVALID_ARG;
    const int32_t rows = snap_rows(n_past, n_draft);
    if (rows > s->capacity)
        return ATH_ERR_RANGE;
    if (bytes != snap_size(m, s, rows))
        return ATH_ERR_INVALID_ARG;
    ATH_CHECK(snap_copy(s, m, rows, (char *)src, false));
    s->n_past = n_past;
    s->n_draft = n_draft;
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
    const bool on_dev = b->flags & ATH_BATCH_DEVICE;
    if (on_dev ? l->tier != ATH_TIER_VRAM : l->tier != ATH_TIER_RAM && l->tier != ATH_TIER_PINNED)
        return bad(ATH_ERR_UNSUPPORTED, "logits: tensor in %s; expected %s memory", ath_tier_name(l->tier),
                   on_dev ? "device" : "host");
    if (l->ndim != 2 || l->shape[1] != m->vocab_size || (l->shape[0] != b->n_tokens && l->shape[0] != 1) ||
        !ath_tensor_is_contiguous(l))
        return bad(ATH_ERR_INVALID_ARG, "logits: expected a contiguous [%d, %d] or [1, %d] tensor",
                   b->n_tokens, m->vocab_size, m->vocab_size);
    return ATH_OK;
}

/* An activation tensor [rows, hidden_size] in the state's dtype, where the
 * pass runs. */
static ath_status check_hidden(const ath_model *m, const ath_tensor *t, int32_t rows, const ath_state *s,
                               const char *what)
{
    if (!t->data)
        return bad(ATH_ERR_INVALID_ARG, "%s: no data", what);
    if (t->dtype != s->act)
        return bad(ATH_ERR_TYPE, "%s: dtype %s; the state's is %s", what, ath_dtype_name(t->dtype),
                   ath_dtype_name(s->act));
    if (s->dev ? t->tier != ATH_TIER_VRAM : t->tier != ATH_TIER_RAM && t->tier != ATH_TIER_PINNED)
        return bad(ATH_ERR_UNSUPPORTED, "%s: tensor in %s; expected %s memory", what, ath_tier_name(t->tier),
                   s->dev ? "device" : "host");
    if (t->ndim != 2 || t->shape[0] != rows || t->shape[1] != m->hidden_size || !ath_tensor_is_contiguous(t))
        return bad(ATH_ERR_INVALID_ARG, "%s: expected a contiguous [%d, %d] tensor", what, rows, m->hidden_size);
    return ATH_OK;
}

ath_status ath_model_draft(const ath_model *m, const ath_draft *d, ath_state *s, ath_arena *scratch,
                           const ath_exec *x)
{
    if (!m || !m->family || !d || !s || !scratch)
        return bad(ATH_ERR_INVALID_ARG, "draft: missing model, rows, state or scratch arena");
    if (!m->family->draft || m->n_draft_layers < 1)
        return bad(ATH_ERR_UNSUPPORTED, "draft: the model has no draft head");
    if (!s->buf || !act_ok(s->act))
        return bad(ATH_ERR_INVALID_ARG, "draft: state not initialized (ath_state_init)");
    if (d->n_tokens < 1 || !d->tokens || !d->hidden)
        return bad(ATH_ERR_INVALID_ARG, "draft: empty rows");
    if (d->flags & ~ATH_BATCH_DEVICE)
        return bad(ATH_ERR_INVALID_ARG, "draft: unknown flags 0x%x", d->flags);
    const bool on_dev = d->flags & ATH_BATCH_DEVICE;
    if (on_dev ? !d->pos || !x || !x->dev : d->pos != NULL)
        return bad(ATH_ERR_INVALID_ARG, "draft: positions are given with a device batch, on a GPU, and only then");
    if (!on_dev) {
        if (d->pos0 < 0 || d->pos0 + d->n_tokens > s->n_past + 1 || d->pos0 + d->n_tokens > s->capacity)
            return bad(ATH_ERR_RANGE, "draft: rows at %d to %d with %d tokens run (state of %d)", d->pos0,
                       d->pos0 + d->n_tokens - 1, s->n_past, s->capacity);
        for (int32_t i = 0; i < d->n_tokens; i++)
            if (d->tokens[i] < 0 || d->tokens[i] >= m->vocab_size)
                return bad(ATH_ERR_RANGE, "draft: token %d at index %d is outside the vocabulary", d->tokens[i], i);
    }
    ATH_CHECK(check_hidden(m, d->hidden, d->n_tokens, s, "draft hidden"));
    if (d->logits) {
        const ath_batch lb = {.n_tokens = d->n_tokens, .logits = d->logits, .flags = d->flags};
        ATH_CHECK(check_logits(m, &lb));
    }
    const ath_exec cpu = {.pool = NULL};
    if (!x)
        x = &cpu;
    if (x->dev != s->dev)
        return bad(ATH_ERR_INVALID_ARG, "draft: the state and the pass are not on the same side");
    if (x->dev && (!x->weights || !x->scratch))
        return bad(ATH_ERR_INVALID_ARG, "draft: a GPU pass needs the weights on the device and a device scratch arena");
    ath_arena_pos mark = ath_arena_mark(scratch);
    ath_dev_arena_pos dmark = x->dev ? ath_dev_arena_mark(x->scratch) : (ath_dev_arena_pos){0};
    ath_status st = m->family->draft(m, d, s, scratch, x);
    if (x->dev)
        ath_dev_arena_reset(x->scratch, dmark);
    ath_arena_reset(scratch, mark);
    return st;
}

ath_status ath_model_forward(const ath_model *m, const ath_batch *b, ath_state *s, const ath_hooks *h,
                             ath_arena *scratch, const ath_exec *x)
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
    if (b->flags & ~ATH_BATCH_DEVICE)
        return bad(ATH_ERR_INVALID_ARG, "unknown batch flags 0x%x", b->flags);
    if ((b->flags & ATH_BATCH_DEVICE) ? !b->pos || !x || !x->dev : b->pos != NULL)
        return bad(ATH_ERR_INVALID_ARG, "positions are given with a device batch (ATH_BATCH_DEVICE), on a GPU, "
                                        "and only then");
    for (int32_t i = 0; !(b->flags & ATH_BATCH_DEVICE) && i < b->n_tokens; i++)
        if (b->tokens[i] < 0 || b->tokens[i] >= m->vocab_size)
            return bad(ATH_ERR_RANGE, "token %d at index %d is outside the vocabulary [0, %d)", b->tokens[i], i,
                       m->vocab_size);
    ATH_CHECK(check_logits(m, b));
    if (b->hidden)
        ATH_CHECK(check_hidden(m, b->hidden, b->n_tokens, s, "hidden"));
    if (b->snap && !m->family->snap)
        return bad(ATH_ERR_UNSUPPORTED, "forward: the family does not write the states after the first token");
    const ath_exec cpu = {.pool = NULL};
    if (!x)
        x = &cpu;
    if (x->dev != s->dev)
        return bad(ATH_ERR_INVALID_ARG, "the state is %s, the pass would run %s", s->dev ? "on a device" : "in host memory",
                   x->dev ? "on a device" : "on the CPU");
    if (x->dev && (!x->weights || !x->scratch))
        return bad(ATH_ERR_INVALID_ARG, "a GPU pass needs the weights on the device and a device scratch arena");

    ath_arena_pos mark = ath_arena_mark(scratch);
    ath_dev_arena_pos dmark = x->dev ? ath_dev_arena_mark(x->scratch) : (ath_dev_arena_pos){0};
    ath_status st = m->family->forward(m, b, s, h, scratch, x);
    if (x->dev)
        ath_dev_arena_reset(x->scratch, dmark);   /* later work on the stream reuses it in order */
    ath_arena_reset(scratch, mark);
    if (st == ATH_OK)
        s->n_past += b->n_tokens;
    return st;
}

ath_status ath_model_forward_seqs(const ath_model *m, const ath_batch *b, ath_state *const *states, ath_arena *scratch,
                                  const ath_exec *x)
{
    if (!m || !m->family || !b || !states || !scratch)
        return bad(ATH_ERR_INVALID_ARG, "missing model, batch, states or scratch arena");
    if (!m->family->forward_seqs)
        return bad(ATH_ERR_UNSUPPORTED, "family %s runs one sequence at a time", m->family->name);
    if (b->n_tokens < 1 || !b->tokens)
        return bad(ATH_ERR_INVALID_ARG, "empty batch");
    if (b->hidden || b->snap)
        return bad(ATH_ERR_INVALID_ARG, "seqs: no hidden rows and no snap");
    if (b->flags & ~ATH_BATCH_DEVICE)
        return bad(ATH_ERR_INVALID_ARG, "unknown batch flags 0x%x", b->flags);
    if ((b->flags & ATH_BATCH_DEVICE) ? !b->pos || !x || !x->dev : b->pos != NULL)
        return bad(ATH_ERR_INVALID_ARG, "positions are given with a device batch (ATH_BATCH_DEVICE), on a GPU, "
                                        "and only then");
    if (b->logits && b->logits->shape[0] != b->n_tokens && b->n_tokens > 1)
        return bad(ATH_ERR_INVALID_ARG, "seqs: a row of logits per sequence");
    ATH_CHECK(check_logits(m, b));
    const ath_exec cpu = {.pool = NULL};
    if (!x)
        x = &cpu;
    if (x->dev && (!x->weights || !x->scratch))
        return bad(ATH_ERR_INVALID_ARG, "a GPU pass needs the weights on the device and a device scratch arena");
    for (int32_t i = 0; i < b->n_tokens; i++) {
        const ath_state *s = states[i];
        if (!s || !s->buf || !act_ok(s->act))
            return bad(ATH_ERR_INVALID_ARG, "seqs: state %d not initialized (ath_state_init)", i);
        if (s->act != states[0]->act)
            return bad(ATH_ERR_INVALID_ARG, "seqs: the states' activation dtypes differ");
        if (s->n_past < 0 || s->n_past >= s->capacity)
            return bad(ATH_ERR_RANGE, "seqs: state %d is full (%d of %d)", i, s->n_past, s->capacity);
        if (x->dev != s->dev)
            return bad(ATH_ERR_INVALID_ARG, "seqs: state %d is %s, the pass would run %s", i,
                       s->dev ? "on a device" : "in host memory", x->dev ? "on a device" : "on the CPU");
        if (!(b->flags & ATH_BATCH_DEVICE) && (b->tokens[i] < 0 || b->tokens[i] >= m->vocab_size))
            return bad(ATH_ERR_RANGE, "token %d at index %d is outside the vocabulary [0, %d)", b->tokens[i], i,
                       m->vocab_size);
        for (int32_t j = 0; j < i; j++)
            if (states[j] == s)
                return bad(ATH_ERR_INVALID_ARG, "seqs: state %d is also state %d", i, j);
    }
    ath_arena_pos mark = ath_arena_mark(scratch);
    ath_dev_arena_pos dmark = x->dev ? ath_dev_arena_mark(x->scratch) : (ath_dev_arena_pos){0};
    ath_status st = m->family->forward_seqs(m, b, states, scratch, x);
    if (x->dev)
        ath_dev_arena_reset(x->scratch, dmark);
    ath_arena_reset(scratch, mark);
    for (int32_t i = 0; st == ATH_OK && i < b->n_tokens; i++)
        states[i]->n_past++;
    return st;
}
