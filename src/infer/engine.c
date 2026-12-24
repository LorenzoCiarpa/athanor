/* engine.c: a model on a GPU. See engine.h.
 *
 * Every param the forward pass reads gets a copy in device memory with the
 * same dtype, shape and bytes; the copies are indexed like m->params, which
 * is how a family's forward pass finds them (model.h, ath_exec.weights).
 * The copies are made from the memory-mapped checkpoint (ordinary host
 * memory: the runtime stages each copy, so the pages are read once, in
 * order) on the host-to-device stream, and the engine waits for them before
 * it returns.
 */
#include "infer/engine.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#define ATH_ENGINE_E4M3_BLOCK 32   /* columns per scale of an MXFP8 weight (ATH_P_E4M3) */

bool ath_engine_dense_q8(const ath_param *p)
{
    const ath_role r = p->role;
    const bool dense = r == ATH_ROLE_MIX_IN || r == ATH_ROLE_MIX_OUT || r == ATH_ROLE_MLP_IN || r == ATH_ROLE_MLP_OUT ||
                       r == ATH_ROLE_GATE || r == ATH_ROLE_LM_HEAD;
    const ath_tensor *t = &p->t;
    return dense && p->expert < 0 && !((p->flags & ATH_P_SENSITIVE) && r != ATH_ROLE_LM_HEAD) &&
           !(p->flags & (ATH_P_UNUSED | ATH_P_SCALE | ATH_P_HOST)) && t->dtype == ATH_DTYPE_BF16 && t->ndim == 2 &&
           ath_tensor_is_contiguous(t) && t->shape[1] % ATH_Q8_0_R16_BLOCK == 0;
}

/* Params the engine copies: not ignored, not read in host memory, not the
 * scales of a weight (which has them in its values: ATH_P_E4M3), not the
 * draft head's unless asked, not a routed expert's (the tier's). */
static bool copied(const ath_model *m, const ath_param *p, const ath_place_opts *tier)
{
    if ((p->flags & (ATH_P_UNUSED | ATH_P_HOST | ATH_P_SCALE)) || ((p->flags & ATH_P_DRAFT) && !(tier && tier->draft)))
        return false;
    return !(m->n_experts > 0 && (p->role == ATH_ROLE_EXPERT_IN || p->role == ATH_ROLE_EXPERT_OUT || p->expert >= 0));
}

/* Whether p is the embedding table and goes to pinned host memory: a model
 * with routed experts and an output matrix of its own (a tied one would read
 * the table whole at every token), unless asked to keep it on the device
 * (2026-12-23). */
static bool host_embed(const ath_model *m, const ath_param *p, const ath_place_opts *tier)
{
    if (p->role != ATH_ROLE_EMBED || m->n_experts == 0 || !tier || tier->embed_dev || p->t.ndim != 2)
        return false;
    for (uint32_t i = 0; i < m->n_params; i++)
        if (m->params[i].role == ATH_ROLE_LM_HEAD && !(m->params[i].flags & ATH_P_UNUSED) &&
            m->params[i].t.data != p->t.data)
            return true;
    return false;
}

/* The bytes of p on the device: in Q8_0 when asked and it qualifies. */
static size_t dev_bytes(const ath_param *p, const ath_place_opts *tier)
{
    if (tier && tier->dense_q8 && ath_engine_dense_q8(p))
        return ath_dtype_bytes(ATH_DTYPE_Q8_0, ath_tensor_numel(&p->t));
    return ath_tensor_nbytes(&p->t);
}

ath_status ath_engine_open(ath_engine *e, const ath_model *m, int32_t device, ath_arena *a)
{
    return ath_engine_open_tier(e, m, device, NULL, a);
}

ath_status ath_engine_open_tier(ath_engine *e, const ath_model *m, int32_t device, const ath_place_opts *tier,
                                ath_arena *a)
{
    if (!e || !m || !a)
        return ATH_ERR_INVALID_ARG;
    memset(e, 0, sizeof *e);
    e->m = m;
    ATH_CHECK(ath_device_open(&e->dev, device));
    /* the weights in one allocation of their size: in blocks of 256 MiB the
     * end of each block went unused, 0.8 GiB for Qwen3.5-9B (step 14) */
    size_t total = 0;
    size_t q8_max = 0;   /* the largest param quantized on the way */
    size_t e4_max = 0;   /* and the largest of those put on the e4m3 grid before */
    for (uint32_t i = 0; i < m->n_params; i++) {
        const ath_param *p = &m->params[i];
        if (!copied(m, p, tier) || host_embed(m, p, tier))
            continue;
        const size_t b = dev_bytes(p, tier);
        total += (b ? b : 1) + ATH_DEV_ALIGN;
        if (b != ath_tensor_nbytes(&p->t) && b > q8_max)
            q8_max = b;
        if (b != ath_tensor_nbytes(&p->t) && (p->flags & ATH_P_E4M3) && ath_tensor_nbytes(&p->t) > e4_max)
            e4_max = ath_tensor_nbytes(&p->t);
    }
    ath_dev_arena_init(&e->weights_mem, &e->dev, a, total ? total : 1);
    ath_dev_arena_init(&e->state_mem, &e->dev, a, 0);
    ath_dev_arena_init(&e->scratch, &e->dev, a, 0);
    ath_status st = ATH_OK;
    e->weights = ath_arena_zalloc(a, (m->n_params ? m->n_params : 1) * sizeof *e->weights, _Alignof(ath_tensor));
    if (!e->weights)
        st = ATH_ERR_NOMEM;
    /* the dense weights quantized on the way (step 16): each into one host
     * buffer on the threads of a pool, then copied (a copy from ordinary
     * memory consumes its source before it returns) */
    ath_arena qa;
    ath_arena_init(&qa, 0);
    ath_pool qpool;
    bool qpool_up = false;
    void *qbuf = NULL, *ebuf = NULL;
    if (st == ATH_OK && q8_max) {
        qbuf = ath_arena_alloc(&qa, q8_max, 64);
        ebuf = ath_arena_alloc(&qa, e4_max ? e4_max : 1, 64);
        st = qbuf && ebuf ? ath_pool_init(&qpool, ath_pool_default_threads(), &qa) : ATH_ERR_NOMEM;
        qpool_up = st == ATH_OK;
    }
    for (uint32_t i = 0; st == ATH_OK && i < m->n_params; i++) {
        const ath_param *p = &m->params[i];
        if (!copied(m, p, tier))
            continue;                  /* ignored, host, the draft head unless asked (step 13), experts (the tier) */
        if (!ath_tensor_is_contiguous(&p->t) || (p->t.tier != ATH_TIER_RAM && p->t.tier != ATH_TIER_PINNED)) {
            ath_log(ATH_LOG_ERROR, "engine: param %s is not a contiguous host tensor", p->name);
            st = ATH_ERR_UNSUPPORTED;
            break;
        }
        const size_t bytes = dev_bytes(p, tier);
        const bool q8 = bytes != ath_tensor_nbytes(&p->t);
        ath_tensor *t = &e->weights[i];
        *t = p->t;
        if (host_embed(m, p, tier) && !e->host_embed) {
            /* in pinned memory, which the device reads with the same address */
            st = ath_pinned_alloc(&e->dev, bytes ? bytes : 1, &e->host_embed);
            if (st != ATH_OK)
                break;
            memcpy(e->host_embed, p->t.data, bytes);
            t->data = e->host_embed;
            t->tier = ATH_TIER_PINNED;
            ath_log(ATH_LOG_INFO, "engine: %s in pinned host memory (%.2f GiB)", p->name, (double)bytes / 1073741824.0);
            continue;
        }
        t->tier = ATH_TIER_VRAM;
        t->data = ath_dev_arena_alloc(&e->weights_mem, bytes ? bytes : 1, 0);
        if (!t->data) {
            ath_log(ATH_LOG_ERROR, "engine: %s does not fit on %s (%.2f GiB of weights so far)", p->name,
                    e->dev.name, (double)e->weight_bytes / 1073741824.0);
            st = ATH_ERR_NOMEM;
            break;
        }
        const void *src = p->t.data;
        if (q8) {
            ath_tensor q, v = p->t;
            st = ath_tensor_init(&q, ATH_DTYPE_Q8_0, 2, p->t.shape, qbuf, ATH_TIER_RAM);
            if (st == ATH_OK && (p->flags & ATH_P_E4M3)) {
                v.data = ebuf;
                st = ath_e4m3_quant_ref(&p->t, ATH_ENGINE_E4M3_BLOCK, &v);
            }
            if (st == ATH_OK)
                st = ath_q8_0_quantize(&v, &q, &qpool);
            if (st != ATH_OK)
                break;
            t->dtype = ATH_DTYPE_Q8_0;
            src = qbuf;
            e->n_q8++;
        }
        st = ath_copy(&e->dev, t->data, src, bytes, ATH_STREAM_H2D);
        e->weight_bytes += bytes;
        e->n_copied++;
    }
    if (st == ATH_OK)
        st = ath_stream_sync(&e->dev, ATH_STREAM_H2D);
    for (uint32_t i = 0; st == ATH_OK && i < m->n_params; i++)   /* MXFP8 weights, in place on the device */
        if ((m->params[i].flags & ATH_P_E4M3) && e->weights[i].data && e->weights[i].dtype != ATH_DTYPE_Q8_0)
            st = ath_e4m3_quant_gpu(&e->dev, &e->weights[i], ATH_ENGINE_E4M3_BLOCK, &e->weights[i]);
    if (qpool_up)
        ath_pool_free(&qpool);
    ath_arena_free(&qa);
    if (st == ATH_OK && m->n_experts > 0) {
        e->tier = ath_arena_zalloc(a, sizeof *e->tier, _Alignof(ath_placement));
        st = e->tier ? ath_place_open(e->tier, m, &e->dev, tier, a) : ATH_ERR_NOMEM;
        if (st != ATH_OK)
            e->tier = NULL;
    }
    if (st == ATH_OK && m->family->ws_open)
        st = m->family->ws_open(m, &e->dev, a, &e->family_ws);
    if (st != ATH_OK) {
        ath_engine_close(e);
        return st;
    }
    e->draft = tier && tier->draft && m->n_draft_layers > 0;
    e->exec = (ath_exec){.dev = &e->dev, .weights = e->weights, .scratch = &e->scratch, .family_ws = e->family_ws};
    if (e->tier) {
        e->exec.experts = e->tier->layers;
        e->exec.moe_ws = e->tier->ws;
    }
    ath_log(ATH_LOG_INFO, "engine: %u params (%u in Q8_0), %.2f GiB on %s", e->n_copied, e->n_q8,
            (double)e->weight_bytes / 1073741824.0, e->dev.name);
    return ATH_OK;
}

void ath_engine_close(ath_engine *e)
{
    if (!e)
        return;
    if (e->dev.stream[0])
        ath_device_sync(&e->dev);
    if (e->family_ws && e->m && e->m->family->ws_close)
        e->m->family->ws_close(e->family_ws);
    ath_place_close(e->tier);
    ath_dev_arena_free(&e->scratch);
    ath_dev_arena_free(&e->state_mem);
    ath_dev_arena_free(&e->weights_mem);
    if (e->host_embed)
        ath_pinned_free(&e->dev, e->host_embed);
    ath_device_close(&e->dev);
    memset(e, 0, sizeof *e);
}

ath_status ath_engine_state(ath_engine *e, ath_state *s, ath_dtype act, int32_t capacity, ath_arena *a)
{
    return ath_engine_state_kv(e, s, act, act, capacity, a);
}

ath_status ath_engine_state_kv(ath_engine *e, ath_state *s, ath_dtype act, ath_dtype kv, int32_t capacity,
                               ath_arena *a)
{
    if (!e || !e->m)
        return ATH_ERR_INVALID_ARG;
    return ath_state_init_gpu_kv(s, e->m, act, kv, capacity, &e->dev, &e->state_mem, a);
}

/* ---- decoding ------------------------------------------------------------------- */

ath_status ath_decoder_open(ath_decoder *dc, ath_engine *e, ath_state *s, const ath_sampler *p, ath_arena *a)
{
    if (!dc || !e || !e->m || !s || !p || !a || s->dev != &e->dev)
        return ATH_ERR_INVALID_ARG;
    if (!(p->temperature >= 0) || p->top_k < 0 || !(p->top_p > 0 && p->top_p <= 1) || !(p->min_p >= 0 && p->min_p <= 1) ||
        !isfinite(p->presence))
        return ATH_ERR_INVALID_ARG;
    memset(dc, 0, sizeof *dc);
    dc->e = e;
    dc->s = s;
    dc->p = *p;
    dc->gpu_sampling = ath_sample_gpu_fits(p);
    ath_arena_init(&dc->scratch, 0);
    const int64_t V = e->m->vocab_size;
    const size_t lbytes = (size_t)V * sizeof(float);
    void *io = NULL, *hio = NULL, *lg = NULL, *hlg = NULL;
    ath_status st = ath_dev_alloc(&e->dev, sizeof(ath_decode_io), &io);
    if (st == ATH_OK)
        st = ath_pinned_alloc(&e->dev, sizeof(ath_decode_io), &hio);
    if (st == ATH_OK)
        st = ath_dev_alloc(&e->dev, lbytes, &lg);
    if (st == ATH_OK && !dc->gpu_sampling)
        st = ath_pinned_alloc(&e->dev, lbytes, &hlg);
    void *seen = NULL;
    if (st == ATH_OK && (st = ath_dev_alloc(&e->dev, (size_t)V, &seen)) == ATH_OK) {
        dc->seen = seen;
        st = ath_memset(&e->dev, seen, 0, (size_t)V, ATH_STREAM_COMPUTE);
    }
    dc->io = io, dc->hio = hio;
    if (st == ATH_OK)
        st = ath_tensor_init(&dc->logits, ATH_DTYPE_F32, 2, (int64_t[]){1, V}, lg, ATH_TIER_VRAM);
    else if (lg)
        ath_dev_free(&e->dev, lg);
    if (st == ATH_OK && hlg)
        st = ath_tensor_init(&dc->hlogits, ATH_DTYPE_F32, 2, (int64_t[]){1, V}, hlg, ATH_TIER_PINNED);
    else if (hlg)
        ath_pinned_free(&e->dev, hlg);
    if (st != ATH_OK) {
        ath_decoder_close(dc);
        return st;
    }
    memset(dc->hio, 0, sizeof *dc->hio);
    return ATH_OK;
}

/* The step's work on the compute stream: its inputs from pinned memory, the
 * forward pass as a device batch, the choice, the result to pinned memory.
 * Nothing in it waits, so it can be recorded. */
static ath_status queue_step(ath_decoder *dc)
{
    ath_engine *e = dc->e;
    ATH_CHECK(ath_copy(&e->dev, dc->io, dc->hio, offsetof(ath_decode_io, next), ATH_STREAM_COMPUTE));
    ath_batch b = {.tokens = &dc->io->token, .n_tokens = 1, .logits = &dc->logits, .pos = &dc->io->pos,
                   .flags = ATH_BATCH_DEVICE};
    ATH_CHECK(ath_model_forward(e->m, &b, dc->s, NULL, &dc->scratch, &e->exec));
    if (dc->p.presence != 0)
        ATH_CHECK(ath_presence_gpu(&e->dev, &dc->logits, dc->seen, &dc->io->token, dc->p.presence));
    if (!dc->gpu_sampling)
        return ath_copy(&e->dev, dc->hlogits.data, dc->logits.data, ath_tensor_nbytes(&dc->logits),
                        ATH_STREAM_COMPUTE);
    ATH_CHECK(ath_sample_gpu(&e->dev, &dc->logits, &dc->p, &dc->io->u, e->exec.scratch, &dc->io->next));
    return ath_copy(&e->dev, &dc->hio->next, &dc->io->next, sizeof(int32_t), ATH_STREAM_COMPUTE);
}

ath_status ath_decoder_step(ath_decoder *dc, int32_t token, double u, int32_t *next)
{
    if (!dc || !dc->e || !next || !(u >= 0 && u < 1))
        return ATH_ERR_INVALID_ARG;
    ath_engine *e = dc->e;
    ath_state *s = dc->s;
    if (token < 0 || token >= e->m->vocab_size)
        return ATH_ERR_RANGE;
    if (s->n_past < 0 || s->n_past >= s->capacity)
        return ATH_ERR_RANGE;
    /* the previous step has finished (its result was read), so the pinned
     * inputs can be written */
    dc->hio->token = token;
    dc->hio->pos = s->n_past;
    dc->hio->u = u;
    const int32_t until = e->m->graph_until;
    if (dc->g.exec && until > 0 && dc->g_pos < until && s->n_past >= until)
        ath_graph_destroy(&e->dev, &dc->g);   /* the pass changes here: record it again */
    if (dc->steps >= 1 && !dc->g.exec) {
        /* the second step (or the first past graph_until): record it, then run
         * the recording. ath_model_forward advances n_past while recording,
         * for the work the launch does. */
        dc->g_pos = s->n_past;
        ATH_CHECK(ath_graph_begin(&e->dev, ATH_STREAM_COMPUTE));
        ath_moe_record_begin(e->exec.moe_ws);
        ath_status st = queue_step(dc);
        ath_moe_record_end(e->exec.moe_ws, &dc->cpu);
        ath_status end = ath_graph_end(&e->dev, ATH_STREAM_COMPUTE, &dc->g);
        if (st != ATH_OK || end != ATH_OK) {
            ath_graph_destroy(&e->dev, &dc->g);
            s->n_past = dc->hio->pos;
            return st != ATH_OK ? st : end;
        }
        ATH_CHECK(ath_graph_launch(&e->dev, &dc->g, ATH_STREAM_COMPUTE));
        ATH_CHECK(ath_moe_serve(e->exec.moe_ws, &dc->cpu));
    } else if (dc->g.exec) {
        /* a replay: the work of ath_model_forward without the call, so this
         * keeps the state's count as the call would */
        ATH_CHECK(ath_graph_launch(&e->dev, &dc->g, ATH_STREAM_COMPUTE));
        ATH_CHECK(ath_moe_serve(e->exec.moe_ws, &dc->cpu));
        s->n_past++;
    } else {
        ATH_CHECK(queue_step(dc));    /* the first step, directly */
    }
    ATH_CHECK(ath_stream_sync(&e->dev, ATH_STREAM_COMPUTE));
    dc->steps++;
    if (e->tier)
        ATH_CHECK(ath_place_update(e->tier));   /* experts move between steps, never during one */
    if (dc->gpu_sampling) {
        *next = dc->hio->next;
        return ATH_OK;
    }
    return ath_sample_ref(&dc->hlogits, &dc->p, u, &dc->scratch, next);
}

ath_status ath_decoder_forget(ath_decoder *dc)
{
    if (!dc || !dc->e || !dc->seen)
        return ATH_ERR_INVALID_ARG;
    return ath_memset(&dc->e->dev, dc->seen, 0, (size_t)dc->e->m->vocab_size, ATH_STREAM_COMPUTE);
}

void ath_decoder_close(ath_decoder *dc)
{
    if (!dc || !dc->e)
        return;
    ath_engine *e = dc->e;
    ath_stream_sync(&e->dev, ATH_STREAM_COMPUTE);
    ath_graph_destroy(&e->dev, &dc->g);
    if (dc->io)
        ath_dev_free(&e->dev, dc->io);
    if (dc->hio)
        ath_pinned_free(&e->dev, dc->hio);
    if (dc->logits.data)
        ath_dev_free(&e->dev, dc->logits.data);
    if (dc->hlogits.data)
        ath_pinned_free(&e->dev, dc->hlogits.data);
    if (dc->seen)
        ath_dev_free(&e->dev, dc->seen);
    ath_arena_free(&dc->scratch);
    memset(dc, 0, sizeof *dc);
}

/* ---- several sequences (step 20) -------------------------------------------------- */

ath_status ath_seqdec_open(ath_seqdec *sd, ath_engine *e, int32_t cap, ath_arena *a)
{
    (void)a;
    if (!sd || !e || !e->m || cap < 1 || cap > ATH_SEQS_MAX)
        return ATH_ERR_INVALID_ARG;
    if (!e->m->family->forward_seqs)
        return ATH_ERR_UNSUPPORTED;
    memset(sd, 0, sizeof *sd);
    sd->e = e;
    sd->cap = cap;
    ath_arena_init(&sd->scratch, 0);
    const int64_t V = e->m->vocab_size;
    void *io = NULL, *hio = NULL, *lg = NULL;
    ath_status st = ath_dev_alloc(&e->dev, sizeof(ath_seq_io), &io);
    if (st == ATH_OK)
        st = ath_pinned_alloc(&e->dev, sizeof(ath_seq_io), &hio);
    if (st == ATH_OK)
        st = ath_dev_alloc(&e->dev, (size_t)cap * (size_t)V * sizeof(float), &lg);
    sd->io = io, sd->hio = hio;
    if (st == ATH_OK)
        st = ath_tensor_init(&sd->logits, ATH_DTYPE_F32, 2, (int64_t[]){cap, V}, lg, ATH_TIER_VRAM);
    else if (lg)
        ath_dev_free(&e->dev, lg);
    if (st != ATH_OK) {
        ath_seqdec_close(sd);
        return st;
    }
    memset(sd->hio, 0, sizeof *sd->hio);
    return ATH_OK;
}

ath_status ath_seqdec_seen(ath_seqdec *sd, uint8_t **seen)
{
    if (!sd || !sd->e || !seen)
        return ATH_ERR_INVALID_ARG;
    void *p = NULL;
    const size_t V = (size_t)sd->e->m->vocab_size;
    ATH_CHECK(ath_dev_alloc(&sd->e->dev, V, &p));
    ath_status st = ath_memset(&sd->e->dev, p, 0, V, ATH_STREAM_COMPUTE);
    if (st != ATH_OK) {
        ath_dev_free(&sd->e->dev, p);
        return st;
    }
    *seen = p;
    return ATH_OK;
}

ath_status ath_seqdec_forget(ath_seqdec *sd, uint8_t *seen)
{
    if (!sd || !sd->e || !seen)
        return ATH_ERR_INVALID_ARG;
    return ath_memset(&sd->e->dev, seen, 0, (size_t)sd->e->m->vocab_size, ATH_STREAM_COMPUTE);
}

void ath_seqdec_free_seen(ath_seqdec *sd, uint8_t *seen)
{
    if (sd && sd->e && seen) {
        ath_stream_sync(&sd->e->dev, ATH_STREAM_COMPUTE);
        ath_dev_free(&sd->e->dev, seen);
    }
}

static bool same_sampler(const ath_sampler *a, const ath_sampler *b)
{
    return a->temperature == b->temperature && a->top_k == b->top_k && a->top_p == b->top_p && a->min_p == b->min_p &&
           a->presence == b->presence;
}

/* Whether a step of rows b (past: at graph_until or after) is the work of
 * a step of rows a. */
static bool same_rows(const ath_seq *a, const bool *apast, int32_t an, const ath_seq *b, const bool *bpast, int32_t bn)
{
    if (an != bn)
        return false;
    for (int32_t i = 0; i < an; i++)
        if (a[i].s != b[i].s || a[i].seen != b[i].seen || apast[i] != bpast[i] || !same_sampler(&a[i].p, &b[i].p))
            return false;
    return true;
}

/* The step's work on the compute stream (as queue_step): inputs from
 * pinned memory, the pass, each row's choice, the results back. */
static ath_status seq_queue(ath_seqdec *sd, const ath_seq *rows, int32_t n, ath_state *const *states)
{
    ath_engine *e = sd->e;
    ATH_CHECK(ath_copy(&e->dev, sd->io, sd->hio, offsetof(ath_seq_io, next), ATH_STREAM_COMPUTE));
    ath_tensor lg;
    ATH_CHECK(ath_tensor_slice(&sd->logits, 0, 0, n, &lg));
    ath_batch b = {.tokens = sd->io->tok, .n_tokens = n, .logits = &lg, .pos = sd->io->pos,
                   .flags = ATH_BATCH_DEVICE};
    ATH_CHECK(ath_model_forward_seqs(e->m, &b, states, &sd->scratch, &e->exec));
    for (int32_t i = 0; i < n; i++) {
        ath_tensor row;
        ATH_CHECK(ath_tensor_slice(&sd->logits, 0, i, 1, &row));
        if (rows[i].p.presence != 0)
            ATH_CHECK(ath_presence_gpu(&e->dev, &row, rows[i].seen, &sd->io->tok[i], rows[i].p.presence));
        if (!ath_sample_gpu_fits(&rows[i].p)) {
            ath_tensor hrow;
            ATH_CHECK(ath_tensor_slice(&sd->hlogits, 0, i, 1, &hrow));
            ATH_CHECK(ath_copy(&e->dev, hrow.data, row.data, ath_tensor_nbytes(&row), ATH_STREAM_COMPUTE));
            continue;
        }
        const ath_dev_arena_pos mark = ath_dev_arena_mark(e->exec.scratch);
        ATH_CHECK(ath_sample_gpu(&e->dev, &row, &rows[i].p, &sd->io->u[i], e->exec.scratch, &sd->io->next[i]));
        ath_dev_arena_reset(e->exec.scratch, mark);
    }
    return ath_copy(&e->dev, sd->hio->next, sd->io->next, (size_t)n * sizeof(int32_t), ATH_STREAM_COMPUTE);
}

ath_status ath_seqdec_step(ath_seqdec *sd, const ath_seq *rows, int32_t n, const int32_t *tokens, const double *u,
                           int32_t *next)
{
    if (!sd || !sd->e || !rows || n < 1 || n > sd->cap || !tokens || !u || !next)
        return ATH_ERR_INVALID_ARG;
    ath_engine *e = sd->e;
    const int32_t until = e->m->graph_until;
    ath_state *states[ATH_SEQS_MAX];
    bool past[ATH_SEQS_MAX], host = false;
    for (int32_t i = 0; i < n; i++) {
        ath_state *s = rows[i].s;
        if (!s || s->dev != &e->dev || !rows[i].seen || !(u[i] >= 0 && u[i] < 1))
            return ATH_ERR_INVALID_ARG;
        if (tokens[i] < 0 || tokens[i] >= e->m->vocab_size || s->n_past < 0 || s->n_past >= s->capacity)
            return ATH_ERR_RANGE;
        states[i] = s;
        past[i] = until > 0 && s->n_past >= until;
        host |= !ath_sample_gpu_fits(&rows[i].p);
    }
    if (host && !sd->hlogits.data) {
        void *h = NULL;
        ATH_CHECK(ath_pinned_alloc(&e->dev, ath_tensor_nbytes(&sd->logits), &h));
        ATH_CHECK(ath_tensor_init(&sd->hlogits, ATH_DTYPE_F32, 2, sd->logits.shape, h, ATH_TIER_PINNED));
    }
    /* the previous step has finished: the pinned inputs can be written */
    for (int32_t i = 0; i < n; i++) {
        sd->hio->u[i] = u[i];
        sd->hio->tok[i] = tokens[i];
        sd->hio->pos[i] = states[i]->n_past;
    }
    const bool replay = sd->g.exec && same_rows(sd->g_rows, sd->g_past, sd->g_n, rows, past, n);
    const bool again = !replay && same_rows(sd->last_rows, sd->last_past, sd->last_n, rows, past, n);
    if (replay) {
        /* the work of the pass without the call: each count as the call would keep it */
        ATH_CHECK(ath_graph_launch(&e->dev, &sd->g, ATH_STREAM_COMPUTE));
        ATH_CHECK(ath_moe_serve(e->exec.moe_ws, &sd->cpu));
        for (int32_t i = 0; i < n; i++)
            states[i]->n_past++;
    } else if (again) {
        /* the same rows a second time in a row: record them, then run the recording */
        ath_graph_destroy(&e->dev, &sd->g);
        ATH_CHECK(ath_graph_begin(&e->dev, ATH_STREAM_COMPUTE));
        ath_moe_record_begin(e->exec.moe_ws);
        ath_status st = seq_queue(sd, rows, n, states);
        ath_moe_record_end(e->exec.moe_ws, &sd->cpu);
        ath_status end = ath_graph_end(&e->dev, ATH_STREAM_COMPUTE, &sd->g);
        if (st != ATH_OK || end != ATH_OK) {
            ath_graph_destroy(&e->dev, &sd->g);
            for (int32_t i = 0; i < n; i++)
                states[i]->n_past = sd->hio->pos[i];
            return st != ATH_OK ? st : end;
        }
        sd->g_n = n;
        memcpy(sd->g_rows, rows, (size_t)n * sizeof *rows);
        memcpy(sd->g_past, past, (size_t)n * sizeof *past);
        sd->records++;
        ATH_CHECK(ath_graph_launch(&e->dev, &sd->g, ATH_STREAM_COMPUTE));
        ATH_CHECK(ath_moe_serve(e->exec.moe_ws, &sd->cpu));
    } else {
        ATH_CHECK(seq_queue(sd, rows, n, states));
    }
    sd->last_n = n;
    memcpy(sd->last_rows, rows, (size_t)n * sizeof *rows);
    memcpy(sd->last_past, past, (size_t)n * sizeof *past);
    ATH_CHECK(ath_stream_sync(&e->dev, ATH_STREAM_COMPUTE));
    sd->steps++;
    if (e->tier)
        ATH_CHECK(ath_place_update(e->tier));   /* experts move between steps, never during one */
    for (int32_t i = 0; i < n; i++) {
        if (ath_sample_gpu_fits(&rows[i].p)) {
            next[i] = sd->hio->next[i];
            continue;
        }
        ath_tensor hrow;
        ATH_CHECK(ath_tensor_slice(&sd->hlogits, 0, i, 1, &hrow));
        ath_status st = ath_sample_ref(&hrow, &rows[i].p, u[i], &sd->scratch, &next[i]);
        ath_arena_reset(&sd->scratch, (ath_arena_pos){0});
        ATH_CHECK(st);
    }
    return ATH_OK;
}

void ath_seqdec_close(ath_seqdec *sd)
{
    if (!sd || !sd->e)
        return;
    ath_engine *e = sd->e;
    ath_stream_sync(&e->dev, ATH_STREAM_COMPUTE);
    ath_graph_destroy(&e->dev, &sd->g);
    if (sd->io)
        ath_dev_free(&e->dev, sd->io);
    if (sd->hio)
        ath_pinned_free(&e->dev, sd->hio);
    if (sd->logits.data)
        ath_dev_free(&e->dev, sd->logits.data);
    if (sd->hlogits.data)
        ath_pinned_free(&e->dev, sd->hlogits.data);
    ath_arena_free(&sd->scratch);
    memset(sd, 0, sizeof *sd);
}
