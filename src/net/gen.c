/* gen.c: generation for the server. See gen.h.
 *
 * The turn is the one of tools/chat.c (prefill with the snapshot, the first
 * token from the prompt's logits, then the decoder on a GPU), with what a
 * server adds: the prompt runs in chunks with a call to the sink between
 * them, the output goes through stop strings and reaches the sink in whole
 * UTF-8 characters, and a sink that returns false ends the generation.
 */
#include "net/gen.h"

#include <errno.h>
#include <string.h>
#include <time.h>

static double mono_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

#define DEFAULT_CHUNK 4096

static ath_status par_open(ath_gen *g, int32_t n, ath_dtype kv);
static ath_status par_start(ath_gen *g);
static void       par_close(ath_gen *g);

ath_status ath_gen_open(ath_gen *g, const char *dir, const ath_gen_opts *o, ath_arena *a)
{
    memset(g, 0, sizeof *g);
    g->a = a;
    g->ctx = o->ctx;
    g->seed = o->seed;
    pthread_mutex_init(&g->mu, NULL);
    pthread_mutex_init(&g->serial, NULL);
    pthread_cond_init(&g->work, NULL);
    g->chunk = o->chunk > 0 ? o->chunk : DEFAULT_CHUNK;
    ath_arena_init(&g->scratch, 0);
    ath_rng_init(&g->rng, o->seed);
    const ath_dtype kv = o->kv8 ? ATH_DTYPE_I8 : ATH_DTYPE_BF16;
    ath_status st = ath_model_open(&g->m, a, dir);
    if (st != ATH_OK) {
        ath_arena_free(&g->scratch);
        return st;
    }
    st = ath_model_tokenizer(&g->m, dir, &g->tok, a);
    float *lg = ath_arena_alloc(a, (size_t)g->m.vocab_size * sizeof *lg, _Alignof(float));
    if (st == ATH_OK && !lg)
        st = ATH_ERR_NOMEM;
    if (st == ATH_OK)
        st = ath_tensor_init(&g->logits, ATH_DTYPE_F32, 2, (int64_t[]){1, g->m.vocab_size}, lg, ATH_TIER_RAM);
    if (st == ATH_OK && !(g->generated = ath_arena_zalloc(a, (size_t)g->m.vocab_size, 1)))
        st = ATH_ERR_NOMEM;
    if (st == ATH_OK)
        st = ath_pool_init(&g->pool, o->threads > 0 ? o->threads : ath_pool_default_threads(), a);
    if (st == ATH_OK && !o->cpu && ath_gpu_count() > 0) {
        g->engine = ath_arena_zalloc(a, sizeof *g->engine, _Alignof(ath_engine));
        /* the experts leave room for the state and its snapshot (step 20:
         * for every slot's state), besides the working memory */
        size_t sb = 0;
        ath_state_bytes_kv(&g->m, ATH_DTYPE_BF16, o->kv8 ? ATH_DTYPE_I8 : ATH_DTYPE_BF16, g->ctx, &sb);
        const bool par = o->parallel > 1 && g->m.family->forward_seqs;
        if (o->parallel > 1 && !par)
            ath_log(ATH_LOG_WARN, "serve: %s decodes one sequence at a time; --parallel ignored", g->m.family->name);
        /* a second state on the device holds the snapshot; with routed experts
         * its room is worth more as slots (Qwen4 at 65,536 tokens: 52 experts
         * per layer with it, 65 without), and a snapshot in host memory comes
         * back in some milliseconds */
        const uint64_t states = par ? (uint64_t)o->parallel : g->m.n_experts > 0 ? 1 : 2;
        const ath_place_opts po = {.slots = o->experts, .vram_reserve = ATH_PLACE_RESERVE + states * (uint64_t)sb,
                                   .draft = o->mtp && !par, .dense_q8 = o->dense_q8, .bus = o->bus};
        ath_log(ATH_LOG_INFO, "serve: a state of %d tokens takes %.2f GiB; %s", g->ctx, (double)sb / 1073741824.0,
                par ? "one per slot" : states == 1 ? "snapshots go to host memory" :
                "a second one, when it fits, holds the snapshot");
        st = g->engine ? ath_engine_open_tier(g->engine, &g->m, 0, &po, a) : ATH_ERR_NOMEM;
        if (st != ATH_OK) {
            ath_log(ATH_LOG_WARN, "serve: no GPU (%s); running on the CPU", ath_status_str(st));
            g->engine = NULL;
            st = ATH_OK;
        }
    }
    if (st == ATH_OK && g->engine) {
        uint64_t fr0 = 0, tot0 = 0;
        ath_device_mem(&g->engine->dev, &fr0, &tot0);
        ath_log(ATH_LOG_INFO, "serve: engine open; %.2f GiB of device memory free", (double)fr0 / 1073741824.0);
        g->exec = g->engine->exec;
        if (o->parallel > 1 && g->m.family->forward_seqs) {
            st = par_open(g, o->parallel, kv);
            if (st == ATH_OK) {
                const ath_prefix_opts pfo = {.dir = o->snap_dir, .ram_bytes = o->snap_ram, .disk_bytes = o->snap_disk,
                                             .dense_q8 = o->dense_q8};
                st = ath_prefix_open(&g->store, &g->m, ATH_DTYPE_BF16, kv, &pfo);
                g->snap_persist = o->snap_dir && o->snap_dir[0];
            }
            if (st == ATH_OK)
                ath_model_stop_tokens(&g->m, &g->tok, g->eos);
            if (st == ATH_OK && o->mtp)
                ath_log(ATH_LOG_WARN, "serve: --mtp decodes one sequence; with --parallel the slots decode without "
                                      "the draft head");
            if (st == ATH_OK)
                st = par_start(g);
            if (st != ATH_OK)
                ath_gen_close(g);
            return st;
        }
        st = ath_engine_state_kv(g->engine, &g->state, ATH_DTYPE_BF16, kv, g->ctx, a);
        /* the snapshot on the device, when a second state fits (step 14:
         * otherwise snapshots go to the store only) */
        const ath_placement *tier = g->engine->tier;
        const bool experts_away = tier && tier->slots < tier->n_experts;
        g->has_snap = st == ATH_OK && !experts_away && ath_engine_state_kv(g->engine, &g->snap, ATH_DTYPE_BF16, kv, g->ctx, a) == ATH_OK;
        uint64_t fr = 0, tot = 0;
        ath_device_mem(&g->engine->dev, &fr, &tot);
        ath_log(st == ATH_OK && !g->has_snap && !experts_away ? ATH_LOG_WARN : ATH_LOG_INFO, "serve: %s; %.2f GiB of device memory free",
                st != ATH_OK      ? "the state does not fit"
                : g->has_snap     ? "state and snapshot allocated"
                : experts_away    ? "state allocated, snapshots in host memory"
                                  : "no room on the device for a second state, the snapshot: snapshots go to host memory",
                (double)fr / 1073741824.0);
        /* a prompt piece's working memory grows with its tokens (about a
         * quarter of a GiB per 1024 on Qwen3.5-9B) */
        if (st == ATH_OK && fr < (1ull << 30))
            ath_log(ATH_LOG_WARN, "serve: %.2f GiB of device memory left for prompt pieces of %d tokens; if a long "
                                  "prompt runs out of memory, use a smaller --chunk (about the same speed)",
                    (double)fr / 1073741824.0, g->chunk);
    } else if (st == ATH_OK) {
        g->exec = (ath_exec){.pool = &g->pool};
        st = ath_state_init_kv(&g->state, &g->m, ATH_DTYPE_BF16, kv, g->ctx, a);
        if (st == ATH_OK)
            st = ath_state_init_kv(&g->snap, &g->m, ATH_DTYPE_BF16, kv, g->ctx, a);
        g->has_snap = st == ATH_OK;
    }
    if (st == ATH_OK) {
        const ath_prefix_opts po = {.dir = o->snap_dir, .ram_bytes = o->snap_ram, .disk_bytes = o->snap_disk,
                                    .dense_q8 = o->dense_q8 && g->engine};
        st = ath_prefix_open(&g->store, &g->m, ATH_DTYPE_BF16, kv, &po);
        g->snap_persist = o->snap_dir && o->snap_dir[0];
    }
    if (st == ATH_OK && o->mtp) {
        static const ath_sampler greedy = {0, 0, 1, 0, 0};
        st = ath_spec_open(&g->spec, &g->m, &g->state, &g->exec, &greedy, g->chunk, a);
        g->mtp = st == ATH_OK;
        if (g->mtp && g->engine)
            g->spec.tier = g->engine->tier;   /* the slots follow use between steps */
        if (st == ATH_ERR_UNSUPPORTED) {
            ath_log(ATH_LOG_WARN, "serve: the model has no draft head; decoding without one");
            st = ATH_OK;
        }
    }
    if (st == ATH_OK) {
        ath_tokens_init(&g->seen, a);
        ath_tokens_init(&g->snap_ids, a);
        ath_model_stop_tokens(&g->m, &g->tok, g->eos);
    }
    if (st != ATH_OK)
        ath_gen_close(g);
    return st;
}

void ath_gen_close(ath_gen *g)
{
    par_close(g);   /* the engine's thread first: it uses everything below */
    /* the snapshot on the device outlives the server through the store */
    if (g->store && g->snap_persist && g->has_snap && g->snap_n &&
        ath_prefix_save(g->store, g->snap_ids.ids, &g->snap, false) != ATH_OK)
        ath_log(ATH_LOG_WARN, "serve: the snapshot of %zu tokens could not be stored", g->snap_n);
    ath_prefix_close(g->store);
    g->store = NULL;
    if (g->mtp)
        ath_spec_close(&g->spec);
    g->mtp = false;
    if (g->dec_open)
        ath_decoder_close(&g->dec);
    g->dec_open = false;
    if (g->engine)
        ath_engine_close(g->engine);
    g->engine = NULL;
    ath_pool_free(&g->pool);
    if (g->m.family)
        ath_model_close(&g->m);
    g->m.family = NULL;
    ath_arena_free(&g->scratch);
}

static uint32_t chat_opts(const ath_gen_request *r, bool generate)
{
    return (generate ? ATH_CHAT_GENERATE : 0) | (r->think ? ATH_CHAT_THINKING : 0) | r->effort;
}

ath_status ath_gen_tokens(ath_gen *g, const ath_gen_request *r, ath_tokens *out, ath_arena *a)
{
    ath_buf prompt;
    ath_buf_init(&prompt, a);
    ATH_CHECK(ath_model_chat(&g->m, r->msgs, r->n_msgs, r->tools, r->n_tools, chat_opts(r, true), &prompt));
    ath_tokens_init(out, a);
    ath_arena tmp;   /* any thread: working memory of its own */
    ath_arena_init(&tmp, 0);
    ath_status st = ath_tokenizer_encode(&g->tok, prompt.data, prompt.len, out, &tmp);
    ath_arena_free(&tmp);
    return st;
}

/* ---- the prompt ------------------------------------------------------------------ */

/* Run ids[from .. to) through the model in chunks, logits for the last one
 * if want; the sink's wait between chunks (*cancel when it says stop). */
static ath_status feed(ath_gen *g, const int32_t *ids, size_t from, size_t to, bool want, const ath_gen_sink *sink,
                       bool *cancel)
{
    while (from < to) {
        size_t end = to - from > (size_t)g->chunk ? from + (size_t)g->chunk : to;
        for (size_t i = from; i < end; i++)
            ATH_CHECK(ath_tokens_push(&g->seen, ids[i]));
        ath_batch b = {.tokens = ids + from,
                       .n_tokens = (int32_t)(end - from),
                       .logits = want && end == to ? &g->logits : NULL};
        /* with the draft head, it runs over the prompt too (spec.h) */
        ath_status st = g->mtp ? ath_spec_feed(&g->spec, b.tokens, b.n_tokens, b.logits ? g->logits.data : NULL)
                               : ath_model_forward(&g->m, &b, &g->state, NULL, &g->scratch, &g->exec);
        ath_arena_reset(&g->scratch, (ath_arena_pos){0});
        if (st == ATH_ERR_NOMEM)
            ath_log(ATH_LOG_ERROR, "serve: out of memory in a prompt piece of %d tokens; a smaller --chunk needs less "
                                   "(about the same speed)", b.n_tokens);
        ATH_CHECK(st);
        from = end;
        if (from < to && sink && sink->wait && !sink->wait(sink->u)) {
            *cancel = true;
            return ATH_OK;
        }
    }
    return ATH_OK;
}

static size_t common_prefix(const ath_tokens *a, const ath_tokens *b)
{
    size_t n = 0;
    while (n < a->n && n < b->n && a->ids[n] == b->ids[n])
        n++;
    return n;
}

static ath_status set_tokens(ath_tokens *dst, const int32_t *ids, size_t n)
{
    dst->n = 0;
    for (size_t i = 0; i < n; i++)
        ATH_CHECK(ath_tokens_push(dst, ids[i]));
    return ATH_OK;
}

/* Bring the state to the start of what is new in ids, from the longest
 * prefix of ids at hand: the state itself, the snapshot on the device, a
 * snapshot of the store (step 14), else the start. The tokens kept in
 * *kept. */
static ath_status reuse(ath_gen *g, const ath_tokens *ids, size_t *kept)
{
    const bool snap_fits = g->snap_n && g->snap_n < ids->n && common_prefix(&g->snap_ids, ids) >= g->snap_n;
    /* requests in a row that could not start from the snapshot */
    g->snap_misses = g->snap_n && !snap_fits ? g->snap_misses + 1 : 0;
    const size_t goes_on = g->seen.n < ids->n && common_prefix(&g->seen, ids) == g->seen.n ? g->seen.n : 0;
    const size_t from_snap = snap_fits ? g->snap_n : 0;
    const size_t stored = (size_t)ath_prefix_find(g->store, ids->ids, (int32_t)ids->n);
    if (goes_on && goes_on >= from_snap && goes_on >= stored) {
        /* the state goes on */
    } else if (stored > from_snap && stored > goes_on &&
               ath_prefix_load(g->store, ids->ids, (int32_t)stored, (int32_t)ids->n, &g->state) == ATH_OK) {
        ath_prefix_stats ps;
        ath_prefix_get_stats(g->store, &ps);
        ath_log(ATH_LOG_INFO, "serve: %zu tokens from a stored snapshot (%.0f MiB from %s in %.2f s)", stored,
                (double)ps.load_bytes / 1048576.0, ps.load_disk ? "disk" : "host memory", ps.load_s);
        ATH_CHECK(set_tokens(&g->seen, ids->ids, stored));
    } else if (snap_fits) {
        ATH_CHECK(ath_state_copy(&g->state, &g->snap, &g->m));
        ATH_CHECK(set_tokens(&g->seen, g->snap_ids.ids, g->snap_n));
    } else {
        ATH_CHECK(ath_state_reset(&g->state, &g->m));
        g->seen.n = 0;
    }
    *kept = g->seen.n;
    return ATH_OK;
}

/* Keep the state, which holds ids[0, stable), as the snapshot: on the
 * device, the one there going to the store first unless the new one
 * continues it; without a snapshot on the device, in the store. A store
 * that cannot take it (memory) costs a later prefill, not the request. */
static ath_status keep_snapshot(ath_gen *g, const ath_tokens *ids, size_t stable)
{
    if (!g->has_snap) {
        if (ath_prefix_save(g->store, ids->ids, &g->state, false) != ATH_OK)
            ath_log(ATH_LOG_WARN, "serve: the snapshot of %zu tokens could not be stored", stable);
        g->snap_n = 0;
        return ATH_OK;
    }
    const bool continues = g->snap_n <= stable && common_prefix(&g->snap_ids, ids) >= g->snap_n;
    if (g->snap_n && !continues && ath_prefix_save(g->store, g->snap_ids.ids, &g->snap, false) != ATH_OK)
        ath_log(ATH_LOG_WARN, "serve: the snapshot of %zu tokens could not be stored", g->snap_n);
    ATH_CHECK(ath_state_copy(&g->snap, &g->state, &g->m));
    ATH_CHECK(set_tokens(&g->snap_ids, ids->ids, stable));
    g->snap_n = stable;
    return ATH_OK;
}

/* The rest of the prompt, with a snapshot at stable. A much shorter
 * snapshot (under a quarter) does not replace a longer one: an agent's side
 * request (a title, a summary) must not cost its conversation the next
 * prefill. Unless the snapshot has gone unused twice in a row: another
 * conversation now. Before that, the shared part (the system prompt and
 * tools: step 14) goes to the store as shared, if it is not there yet. */
static ath_status prefill(ath_gen *g, const ath_tokens *ids, size_t shared, size_t stable, const ath_gen_sink *sink,
                          bool *cancel)
{
    size_t start = g->seen.n;
    if (shared > start && shared < ids->n && !ath_prefix_has(g->store, ids->ids, (int32_t)shared)) {
        ATH_CHECK(feed(g, ids->ids, start, shared, false, sink, cancel));
        if (*cancel)
            return ATH_OK;
        if (ath_prefix_save(g->store, ids->ids, &g->state, true) != ATH_OK)
            ath_log(ATH_LOG_WARN, "serve: the snapshot of the shared %zu tokens could not be stored", shared);
        start = shared;
    }
    if (start < stable && 4 * stable < g->snap_n && g->snap_misses < 2)
        stable = start;   /* no new snapshot */
    if (start < stable) {
        /* a template that marks no answer's start (Mistral 5): the stable
         * part is the whole prompt, and its last piece gives the logits */
        const bool whole = stable == ids->n;
        ATH_CHECK(feed(g, ids->ids, start, stable, whole, sink, cancel));
        if (*cancel)
            return ATH_OK;
        ATH_CHECK(keep_snapshot(g, ids, stable));
        g->snap_misses = 0;
        if (whole)
            return ATH_OK;
        if (sink->wait && !sink->wait(sink->u)) {
            *cancel = true;
            return ATH_OK;
        }
    }
    return feed(g, ids->ids, start > stable ? start : stable, ids->n, true, sink, cancel);
}

static bool same_sampler(const ath_sampler *a, const ath_sampler *b)
{
    return a->temperature == b->temperature && a->top_k == b->top_k && a->top_p == b->top_p && a->min_p == b->min_p &&
           a->presence == b->presence;
}

/* The decoder for sampler p: a recorded step includes the choice, so
 * another sampler means another decoder. */
static ath_status decoder_for(ath_gen *g, const ath_sampler *p)
{
    if (!g->engine || g->mtp || (g->dec_open && same_sampler(&g->dec_sampler, p)))
        return ATH_OK;
    if (g->dec_open)
        ath_decoder_close(&g->dec);
    g->dec_open = false;
    ATH_CHECK(ath_decoder_open(&g->dec, g->engine, &g->state, p, g->a));
    g->dec_open = true;
    g->dec_sampler = *p;
    return ATH_OK;
}

/* ---- the output ------------------------------------------------------------------ */

typedef struct {
    const ath_gen_request *r;
    const ath_gen_sink    *sink;
    char                   part[2][4];   /* text, thinking: a character not complete yet */
    int                    n_part[2];
    ath_buf                text;         /* the answer so far, for stop strings          */
    size_t                 sent;         /* of it, the bytes passed on                   */
    size_t                 hold;         /* the longest stop string less one             */
    bool                   any_call;
    bool                   cancel;
    int32_t                stop_hit;     /* the stop string found, or -1                 */
} emitter;

/* The length of the longest prefix of s[0 .. n) that does not end inside a
 * UTF-8 character, looking only at the last few bytes. */
static size_t utf8_whole(const char *s, size_t n)
{
    for (size_t back = 1; back <= 4 && back <= n; back++) {
        unsigned char c = (unsigned char)s[n - back];
        if ((c & 0xC0) == 0x80)
            continue;                                 /* a continuation byte  */
        size_t len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        return back < len ? n - back : n;
    }
    return n;   /* only continuation bytes: not UTF-8, pass them on */
}

/* Answer text after stop strings: a tail that could start a stop string
 * waits for what follows; a stop string ends the answer before it. */
static void out_text(emitter *e, const char *s, size_t n, bool flush)
{
    if (e->cancel || e->stop_hit >= 0)
        return;
    if (n && ath_buf_append(&e->text, s, n) != ATH_OK) {
        e->cancel = true;
        return;
    }
    if (!e->text.data)
        return;
    size_t end = e->text.len;
    for (int32_t i = 0; i < e->r->n_stop; i++) {
        const char *t = e->r->stop[i];
        if (!*t)
            continue;
        const char *hit = memmem(e->text.data + e->sent, e->text.len - e->sent, t, strlen(t));
        if (hit && (size_t)(hit - e->text.data) < end) {
            end = (size_t)(hit - e->text.data);
            e->stop_hit = i;
        }
    }
    size_t upto = end;
    if (e->stop_hit < 0 && !flush)
        upto = utf8_whole(e->text.data, end > e->hold ? end - e->hold : 0);
    if (upto > e->sent) {
        if (!e->sink->text(e->sink->u, e->text.data + e->sent, upto - e->sent))
            e->cancel = true;
        e->sent = upto;
    }
}

/* Text (k 0) or thinking (k 1) bytes: whole characters go on, a broken one
 * at the end waits for the next piece (flush: goes on as it is). */
static void out_chars(emitter *e, int k, const char *s, size_t n, bool flush)
{
    char buf[512];
    do {
        if (e->cancel || e->stop_hit >= 0)
            return;
        size_t take = n < sizeof buf - 4 ? n : sizeof buf - 4;
        memcpy(buf, e->part[k], (size_t)e->n_part[k]);
        if (take)
            memcpy(buf + e->n_part[k], s, take);
        size_t len = (size_t)e->n_part[k] + take;
        s += take, n -= take;
        size_t whole = flush && !n ? len : utf8_whole(buf, len);
        e->n_part[k] = (int)(len - whole);
        memcpy(e->part[k], buf + whole, (size_t)e->n_part[k]);
        if (k == 0)
            out_text(e, buf, whole, flush && !n);
        else if (whole && !e->sink->thinking(e->sink->u, buf, whole))
            e->cancel = true;
    } while (n);
}

static void out_events(emitter *e, const ath_out_event *ev, int32_t n)
{
    const ath_gen_sink *s = e->sink;
    for (int32_t i = 0; i < n && !e->cancel && e->stop_hit < 0; i++) {
        const ath_out_event *x = &ev[i];
        bool ok = true;
        switch (x->kind) {
        case ATH_OUT_TEXT:
            out_chars(e, 0, x->data, x->len, false);
            break;
        case ATH_OUT_THINKING:
            out_chars(e, 1, x->data, x->len, false);
            break;
        case ATH_OUT_TOOL_CALL_BEGIN:
            out_chars(e, 1, NULL, 0, true);
            out_chars(e, 0, NULL, 0, true);
            if (e->cancel || e->stop_hit >= 0)
                return;
            e->any_call = true;
            ok = s->tool_begin(s->u, x->tool_name);
            break;
        case ATH_OUT_TOOL_CALL_ARGS:
            ok = s->tool_args(s->u, x->data, x->len);
            break;
        case ATH_OUT_TOOL_CALL_END:
            ok = s->tool_end(s->u);
            break;
        }
        if (!ok)
            e->cancel = true;
    }
}

/* ---- a request ------------------------------------------------------------------- */


static ath_status run_one(ath_gen *g, const ath_gen_request *r, const ath_gen_sink *sink, ath_gen_result *res,
                          ath_arena *a, const ath_tokens *idsp, size_t stable_n, size_t shared_n);
static ath_status prompt_ids(ath_gen *g, const ath_gen_request *r, ath_gen_result *res, ath_arena *a, ath_arena *tmp,
                             ath_tokens *idsp, size_t *stable_np, size_t *shared_np);
static ath_status run_par(ath_gen *g, const ath_gen_request *r, const ath_gen_sink *sink, ath_gen_result *res,
                          ath_arena *a, const ath_tokens *ids, size_t stable_n, size_t shared_n);

ath_status ath_gen_run(ath_gen *g, const ath_gen_request *r, const ath_gen_sink *sink, ath_gen_result *res,
                       ath_arena *a)
{
    memset(res, 0, sizeof *res);
    res->stop_index = -1;
    /* the prompt, in the caller's thread and memory (tmp: the tokenizer's
     * working memory, apart from the tokens') */
    ath_arena tmp;
    ath_arena_init(&tmp, 0);
    ath_tokens ids;
    size_t stable_n = 0, shared_n = 0;
    ath_status st = prompt_ids(g, r, res, a, &tmp, &ids, &stable_n, &shared_n);
    ath_arena_free(&tmp);
    ATH_CHECK(st);
    if (g->par)
        return run_par(g, r, sink, res, a, &ids, stable_n, shared_n);
    pthread_mutex_lock(&g->serial);   /* the others wait their turn */
    st = run_one(g, r, sink, res, a, &ids, stable_n, shared_n);
    pthread_mutex_unlock(&g->serial);
    return st;
}

/* The prompt's tokens into *idsp (in a), its stable and shared parts. */
static ath_status prompt_ids(ath_gen *g, const ath_gen_request *r, ath_gen_result *res, ath_arena *a, ath_arena *tmp,
                             ath_tokens *idsp, size_t *stable_np, size_t *shared_np)
{
    ath_buf prompt, stable;
    ath_buf_init(&prompt, a);
    ath_buf_init(&stable, a);
    ATH_CHECK(ath_model_chat(&g->m, r->msgs, r->n_msgs, r->tools, r->n_tools, chat_opts(r, true), &prompt));
    ath_tokens ids, stable_ids;
    ath_tokens_init(&ids, a);
    ath_tokens_init(&stable_ids, a);
    ATH_CHECK(ath_tokenizer_encode(&g->tok, prompt.data, prompt.len, &ids, tmp));
    /* the stable part: the conversation up to its last message, without the
     * assistant's header, when its tokens are a prefix of the prompt's */
    size_t stable_n = 0;
    if (ath_model_chat(&g->m, r->msgs, r->n_msgs, r->tools, r->n_tools, chat_opts(r, false), &stable) == ATH_OK &&
        ath_tokenizer_encode(&g->tok, stable.data, stable.len, &stable_ids, tmp) == ATH_OK &&
        stable_ids.n <= ids.n && !memcmp(stable_ids.ids, ids.ids, stable_ids.n * sizeof *ids.ids))
        stable_n = stable_ids.n;
    res->prompt_tokens = (int32_t)ids.n;
    if ((int64_t)ids.n + 1 > g->ctx) {
        ath_log(ATH_LOG_WARN, "serve: a prompt of %zu tokens does not fit in a context of %d", ids.n, g->ctx);
        return ATH_ERR_RANGE;
    }
    /* the shared part (the system prompt and tools), when long enough for a
     * snapshot of its own (step 14) */
    size_t shared_n = ath_model_chat_shared(&g->m, &g->tok, r->msgs, r->n_msgs, r->tools, r->n_tools, chat_opts(r, false),
                                            ids.ids, ids.n, tmp);
    ath_log(ATH_LOG_DEBUG, "serve: the shared part is %zu tokens of %zu", shared_n, ids.n);
    if (shared_n < ATH_PREFIX_SHARED_MIN)
        shared_n = 0;
    *idsp = ids;
    *stable_np = stable_n;
    *shared_np = shared_n;
    return ATH_OK;
}

/* One request at a time (steps 13 and 14). */
static ath_status run_one(ath_gen *g, const ath_gen_request *r, const ath_gen_sink *sink, ath_gen_result *res,
                          ath_arena *a, const ath_tokens *idsp, size_t stable_n, size_t shared_n)
{
    const ath_tokens ids = *idsp;
    size_t kept;
    ATH_CHECK(reuse(g, &ids, &kept));
    res->cached_tokens = (int32_t)kept;
    bool cancel = sink->begin && !sink->begin(sink->u, res);
    if (!cancel)
        ATH_CHECK(prefill(g, &ids, shared_n, stable_n, sink, &cancel));
    if (cancel) {
        res->finish = ATH_GEN_CANCELLED;
        return ATH_OK;
    }
    ATH_CHECK(decoder_for(g, &r->sampler));
    if (g->dec_open)
        ATH_CHECK(ath_decoder_forget(&g->dec));
    memset(g->generated, 0, (size_t)g->m.vocab_size);

    ath_parse_state ps = {.opts = chat_opts(r, true), .tools = r->tools, .n_tools = r->n_tools, .a = a};
    emitter e = {.r = r, .sink = sink, .stop_hit = -1};
    for (int32_t i = 0; i < r->n_stop; i++)
        if (strlen(r->stop[i]) > e.hold + 1)
            e.hold = strlen(r->stop[i]) - 1;
    ath_buf_init(&e.text, a);
    ath_out_event ev[64];
    int32_t ne = 0;
    const int32_t room = g->ctx - (int32_t)g->seen.n;
    const int32_t limit = r->max_tokens > 0 && r->max_tokens < room ? r->max_tokens : room;
    int32_t next = 0, n_gen = 0;
    bool ended = false;
    /* with the draft head: the tokens of a speculative step, one or two, and
     * the uniform number a one-token step left unused */
    ath_tokens emitted;
    ath_tokens_init(&emitted, a);
    const size_t prompt_n = g->seen.n;
    int32_t queue[2], nq = 0, qi = 0;
    double carry = -1;
    if (g->mtp)
        ath_spec_sampler(&g->spec, &r->sampler);
    if (limit > 0) {
        ATH_CHECK(ath_sample_ref(&g->logits, &r->sampler, ath_rng_uniform(&g->rng), &g->scratch, &next));
        res->first_at = mono_s();
    }
    for (; n_gen < limit && !e.cancel && e.stop_hit < 0; n_gen++) {
        if (n_gen > 0 && g->mtp) {
            if (qi == nq) {
                if (g->state.n_past + ATH_SPEC_ROWS > g->ctx)
                    break;   /* no room for a pass: the context is full */
                double u[2];
                u[0] = carry >= 0 ? carry : ath_rng_uniform(&g->rng);
                u[1] = ath_rng_uniform(&g->rng);
                int32_t k = 0;
                ATH_CHECK(ath_spec_step(&g->spec, u, queue, &k));
                nq = k, qi = 0;
                carry = k == 1 ? u[1] : -1;
            }
            next = queue[qi++];
        } else if (n_gen > 0 && !g->engine) {   /* on the GPU the decoder applies the penalty */
            if (r->sampler.presence != 0)
                ATH_CHECK(ath_presence_ref(&g->logits, g->generated, r->sampler.presence));
            ATH_CHECK(ath_sample_ref(&g->logits, &r->sampler, ath_rng_uniform(&g->rng), &g->scratch, &next));
        }
        g->generated[next] = 1;
        ath_arena_reset(&g->scratch, (ath_arena_pos){0});
        if (next == g->eos[0] || next == g->eos[1]) {
            ended = true;
            break;
        }
        ATH_CHECK(ath_tokens_push(&emitted, next));
        size_t len;
        const char *piece = ath_tokenizer_token(&g->tok, next, &len);
        ATH_CHECK(ath_model_parse(&g->m, &ps, piece, len, ev, 64, &ne));
        out_events(&e, ev, ne);
        if (g->mtp) {
            if (n_gen == 0 && n_gen + 1 < limit)
                ATH_CHECK(ath_spec_begin(&g->spec, next));
        } else if (n_gen + 1 < limit && g->engine) {
            ATH_CHECK(ath_tokens_push(&g->seen, next));
            ATH_CHECK(ath_decoder_step(&g->dec, next, ath_rng_uniform(&g->rng), &next));
        } else if (n_gen + 1 < limit) {
            ATH_CHECK(feed(g, &next, 0, 1, true, NULL, &cancel));
        }
    }
    /* what the state holds: the prompt and the answer's tokens up to n_past
     * (a speculative step leaves its last token for the next pass) */
    for (size_t i = g->seen.n - prompt_n; g->mtp && g->seen.n < (size_t)g->state.n_past && i < emitted.n; i++)
        ATH_CHECK(ath_tokens_push(&g->seen, emitted.ids[i]));
    if (!e.cancel && e.stop_hit < 0) {
        ATH_CHECK(ath_model_parse(&g->m, &ps, NULL, 0, ev, 64, &ne));
        out_events(&e, ev, ne);
        out_chars(&e, 1, NULL, 0, true);
        out_chars(&e, 0, NULL, 0, true);
    }
    res->output_tokens = n_gen + (ended ? 1 : 0);
    res->stop_index = e.stop_hit;
    res->finish = e.cancel           ? ATH_GEN_CANCELLED
                  : e.stop_hit >= 0  ? ATH_GEN_STOP
                  : e.any_call       ? ATH_GEN_TOOL_CALLS
                  : ended            ? ATH_GEN_END
                                     : ATH_GEN_LENGTH;
    return ATH_OK;
}

/* ---- several requests at once (step 20) -------------------------------------------
 *
 * A connection's thread renders and tokenizes its request, queues it as a
 * job and turns the tokens that come back into events (the parser, stop
 * strings, the sink), while the engine's thread (sched_main) does all the
 * work on the device: it gives a waiting job a free slot (the one whose
 * state its prompt continues, else the one unused the longest), runs a
 * piece of one slot's prompt per round (up to the chunk), and
 * one step of every decoding slot at once (ath_seqdec). Each user gets the
 * tokens the model gives them alone, whatever the others do. Snapshots go
 * to the store (host memory, disk): the shared part, the stable part.
 * Only the engine's thread touches the slots, the device and the store;
 * the jobs' shared fields are under g->mu. */

struct ath_gen_job {
    /* the request, before it is queued */
    const int32_t *ids;
    size_t         n, stable, shared;
    ath_sampler    sampler;
    int32_t        max_tokens;
    int32_t       *out;          /* [cap]: the tokens chosen, not the end token */
    int32_t        cap;
    uint64_t       seed;
    /* under g->mu */
    int32_t        n_out;
    int32_t        pieces;       /* prompt pieces run: a keep-alive each       */
    size_t         cached;       /* prompt tokens that did not run              */
    double         first_at;     /* when the first token was chosen (mono_s)   */
    bool           begun;        /* cached is known                             */
    bool           ended;        /* the end token                               */
    bool           cancel;       /* the connection asks to stop                 */
    bool           done;         /* the engine is through with the job          */
    ath_status     err;
    pthread_cond_t cv;
    ath_gen_job   *next;
};

struct ath_gen_slot {
    ath_state    s;
    ath_tokens   seen;          /* the tokens s holds                          */
    ath_arena    a;             /* seen's memory                               */
    uint8_t     *pres;          /* device: the answer's tokens (presence)      */
    ath_gen_job *job;           /* NULL: free                                  */
    uint64_t     used, admit;   /* when it last served; when the job came      */
    bool         begun;         /* the job's start is chosen (engine side)     */
    bool         decoding;
    int32_t      next;          /* decoding: the token to run                  */
    int32_t      n_gen, limit;
    ath_rng      rng;
};

static ath_status par_open(ath_gen *g, int32_t n, ath_dtype kv)
{
    if (n > ATH_SEQS_MAX)
        n = ATH_SEQS_MAX;
    g->slots = ath_arena_zalloc(g->a, (size_t)n * sizeof *g->slots, _Alignof(ath_gen_slot));
    if (!g->slots)
        return ATH_ERR_NOMEM;
    ATH_CHECK(ath_seqdec_open(&g->sd, g->engine, n, g->a));
    for (int32_t i = 0; i < n; i++) {
        ath_gen_slot *sl = &g->slots[i];
        ath_status st = ath_engine_state_kv(g->engine, &sl->s, ATH_DTYPE_BF16, kv, g->ctx, g->a);
        if (st == ATH_OK)
            st = ath_seqdec_seen(&g->sd, &sl->pres);
        if (st != ATH_OK) {
            if (st == ATH_ERR_NOMEM)
                ath_log(ATH_LOG_ERROR, "serve: slot %d of %d does not fit in device memory; fewer slots or a shorter "
                                       "--ctx", i + 1, n);
            else
                ath_log(ATH_LOG_ERROR, "serve: slot %d of %d cannot be made (%s)", i + 1, n, ath_status_str(st));
            g->par = i;
            return st;
        }
        ath_arena_init(&sl->a, 0);
        ath_tokens_init(&sl->seen, &sl->a);
        g->par = i + 1;
    }
    uint64_t fr = 0, tot = 0;
    ath_device_mem(&g->engine->dev, &fr, &tot);
    ath_log(ATH_LOG_INFO, "serve: %d slots of %d tokens; %.2f GiB of device memory free", n, g->ctx,
            (double)fr / 1073741824.0);
    return ATH_OK;
}

static void *sched_main(void *arg);

static ath_status par_start(ath_gen *g)
{
    if (pthread_create(&g->sched, NULL, sched_main, g))
        return ATH_ERR_IO;
    g->sched_on = true;
    return ATH_OK;
}

static void par_close(ath_gen *g)
{
    if (g->sched_on) {
        pthread_mutex_lock(&g->mu);
        g->quit = true;
        pthread_cond_broadcast(&g->work);
        pthread_mutex_unlock(&g->mu);
        pthread_join(g->sched, NULL);
        g->sched_on = false;
    }
    for (int32_t i = 0; g->slots && i < g->par; i++) {
        ath_gen_slot *sl = &g->slots[i];
        /* what the slots hold outlives the server through the store */
        if (g->store && g->snap_persist && sl->seen.n && ath_prefix_save(g->store, sl->seen.ids, &sl->s, false) != ATH_OK)
            ath_log(ATH_LOG_WARN, "serve: slot %d's %zu tokens could not be stored", i, sl->seen.n);
        ath_seqdec_free_seen(&g->sd, sl->pres);
        ath_arena_free(&sl->a);
    }
    if (g->sd.e)
        ath_seqdec_close(&g->sd);
    g->slots = NULL;
    g->par = 0;
}

/* Bring slot sl's state to the start of what is new in the job's prompt:
 * the state itself when the prompt continues it, a stored snapshot when
 * longer, else the start. */
static ath_status slot_reuse(ath_gen *g, ath_gen_slot *sl, const ath_gen_job *j)
{
    ath_tokens want = {.ids = (int32_t *)j->ids, .n = j->n};
    const size_t goes_on = sl->seen.n < j->n && common_prefix(&sl->seen, &want) == sl->seen.n ? sl->seen.n : 0;
    const size_t stored = (size_t)ath_prefix_find(g->store, j->ids, (int32_t)j->n);
    if (goes_on && goes_on >= stored)
        return ATH_OK;
    if (stored > goes_on && ath_prefix_load(g->store, j->ids, (int32_t)stored, (int32_t)j->n, &sl->s) == ATH_OK) {
        ath_prefix_stats ps;
        ath_prefix_get_stats(g->store, &ps);
        ath_log(ATH_LOG_INFO, "serve: %zu tokens from a stored snapshot (%.0f MiB from %s in %.2f s)", stored,
                (double)ps.load_bytes / 1048576.0, ps.load_disk ? "disk" : "host memory", ps.load_s);
        return set_tokens(&sl->seen, j->ids, stored);
    }
    ATH_CHECK(ath_state_reset(&sl->s, &g->m));
    sl->seen.n = 0;
    return ATH_OK;
}

/* One piece of the slot's prompt, of at most chunk tokens, up to the next
 * point where a snapshot is kept (the shared part, the stable part) or the
 * end, whose logits come to g->logits. *done at the end. */
static ath_status slot_piece(ath_gen *g, ath_gen_slot *sl, int32_t chunk, bool *done)
{
    const ath_gen_job *j = sl->job;
    const size_t at = sl->seen.n;
    size_t goal = j->n;
    int kind = 0;   /* 1: the shared part, 2: the stable part */
    if (j->shared > at && j->shared < j->n && !ath_prefix_has(g->store, j->ids, (int32_t)j->shared))
        goal = j->shared, kind = 1;
    else if (j->stable > at && j->stable <= j->n)   /* the whole prompt, when nothing marks the answer's start */
        goal = j->stable, kind = 2;
    const size_t end = goal - at > (size_t)chunk ? at + (size_t)chunk : goal;
    for (size_t i = at; i < end; i++)
        ATH_CHECK(ath_tokens_push(&sl->seen, j->ids[i]));
    ath_batch b = {.tokens = j->ids + at, .n_tokens = (int32_t)(end - at), .logits = end == j->n ? &g->logits : NULL};
    ath_status st = ath_model_forward(&g->m, &b, &sl->s, NULL, &g->scratch, &g->exec);
    ath_arena_reset(&g->scratch, (ath_arena_pos){0});
    if (st == ATH_ERR_NOMEM)
        ath_log(ATH_LOG_ERROR, "serve: out of memory in a prompt piece of %d tokens; a smaller --chunk needs less "
                               "(about the same speed)", b.n_tokens);
    ATH_CHECK(st);
    if (end == goal && kind && ath_prefix_save(g->store, j->ids, &sl->s, kind == 1) != ATH_OK)
        ath_log(ATH_LOG_WARN, "serve: the snapshot of %zu tokens could not be stored", end);
    *done = end == j->n;
    return ATH_OK;
}

/* Under g->mu: the engine is through with slot sl's job. */
static void slot_finish(ath_gen *g, ath_gen_slot *sl, ath_status err)
{
    ath_gen_job *j = sl->job;
    if (j) {
        j->err = err;
        j->done = true;
        pthread_cond_signal(&j->cv);
    }
    sl->job = NULL;
    sl->decoding = sl->begun = false;
    sl->used = ++g->clock;
}

/* Under g->mu: token t chosen for slot sl's job; false when the job ends
 * with it (the end token, the limit, a full state). */
static bool slot_token(ath_gen *g, ath_gen_slot *sl, int32_t t)
{
    ath_gen_job *j = sl->job;
    if (!j->first_at)
        j->first_at = mono_s();
    pthread_cond_signal(&j->cv);
    if (t == g->eos[0] || t == g->eos[1]) {
        j->ended = true;
        return false;
    }
    j->out[j->n_out++] = t;
    sl->next = t;
    return ++sl->n_gen < sl->limit && sl->s.n_past < sl->s.capacity;
}

/* Under g->mu: the free slot for job j, or NULL. */
static ath_gen_slot *pick_slot(ath_gen *g, const ath_gen_job *j)
{
    ath_gen_slot *best = NULL;
    size_t best_n = 0;
    ath_tokens want = {.ids = (int32_t *)j->ids, .n = j->n};
    for (int32_t i = 0; i < g->par; i++) {
        ath_gen_slot *sl = &g->slots[i];
        if (sl->job)
            continue;
        const size_t on = sl->seen.n < j->n && common_prefix(&sl->seen, &want) == sl->seen.n ? sl->seen.n : 0;
        if (!best || on > best_n || (on == best_n && sl->used < best->used))
            best = sl, best_n = on;
    }
    return best;
}

static void *sched_main(void *arg)
{
    ath_gen *g = arg;
    ath_seq rows[ATH_SEQS_MAX];
    ath_gen_slot *row_slot[ATH_SEQS_MAX];
    int32_t toks[ATH_SEQS_MAX], nexts[ATH_SEQS_MAX];
    double us[ATH_SEQS_MAX];
    pthread_mutex_lock(&g->mu);
    for (;;) {
        /* the cancelled: in the queue, in a slot */
        for (ath_gen_job **q = &g->queue; *q;) {
            if ((*q)->cancel) {
                ath_gen_job *j = *q;
                *q = j->next;
                j->done = true;
                pthread_cond_signal(&j->cv);
            } else {
                q = &(*q)->next;
            }
        }
        for (int32_t i = 0; i < g->par; i++)
            if (g->slots[i].job && g->slots[i].job->cancel)
                slot_finish(g, &g->slots[i], ATH_OK);
        /* the waiting, into free slots */
        while (g->queue) {
            ath_gen_slot *sl = pick_slot(g, g->queue);
            if (!sl)
                break;
            ath_gen_job *j = g->queue;
            g->queue = j->next;
            sl->job = j;
            sl->admit = ++g->clock;
            sl->begun = sl->decoding = false;
            sl->n_gen = 0;
            ath_rng_init(&sl->rng, j->seed);
        }
        ath_gen_slot *pf = NULL;
        int32_t n = 0;
        for (int32_t i = 0; i < g->par; i++) {
            ath_gen_slot *sl = &g->slots[i];
            if (sl->job && sl->decoding)
                row_slot[n++] = sl;
            else if (sl->job && (!pf || sl->admit < pf->admit))
                pf = sl;   /* the oldest job's prompt first */
        }
        if (!pf && !n) {
            if (g->quit)
                break;
            pthread_cond_wait(&g->work, &g->mu);
            continue;
        }
        pthread_mutex_unlock(&g->mu);

        /* a piece of a prompt */
        ath_status pst = ATH_OK;
        bool pf_done = false;
        int32_t first = -1;
        if (pf) {
            if (!pf->begun) {
                pst = slot_reuse(g, pf, pf->job);
                if (pst == ATH_OK) {   /* the client hears of it before the first piece runs */
                    pf->begun = true;
                    pthread_mutex_lock(&g->mu);
                    pf->job->cached = pf->seen.n;
                    pf->job->begun = true;
                    pthread_cond_signal(&pf->job->cv);
                    pthread_mutex_unlock(&g->mu);
                }
            }
            if (pst == ATH_OK)
                pst = slot_piece(g, pf, g->chunk, &pf_done);
            if (pst == ATH_OK && pf_done) {
                /* the first token, from the prompt's logits (no penalty yet) */
                const ath_gen_job *j = pf->job;
                const int32_t room = g->ctx - (int32_t)pf->seen.n;
                pf->limit = j->max_tokens > 0 && j->max_tokens < room ? j->max_tokens : room;
                pst = ath_sample_ref(&g->logits, &j->sampler, ath_rng_uniform(&pf->rng), &g->scratch, &first);
                ath_arena_reset(&g->scratch, (ath_arena_pos){0});
                if (pst == ATH_OK)
                    pst = ath_seqdec_forget(&g->sd, pf->pres);
            }
        }
        /* a step of every decoding slot */
        ath_status dst = ATH_OK;
        for (int32_t i = 0; i < n; i++) {
            ath_gen_slot *sl = row_slot[i];
            rows[i] = (ath_seq){.s = &sl->s, .p = sl->job->sampler, .seen = sl->pres};
            toks[i] = sl->next;
            us[i] = ath_rng_uniform(&sl->rng);
        }
        if (n) {
            dst = ath_seqdec_step(&g->sd, rows, n, toks, us, nexts);
            for (int32_t i = 0; dst == ATH_OK && i < n; i++)
                dst = ath_tokens_push(&row_slot[i]->seen, toks[i]);   /* the token the step ran */
        }

        pthread_mutex_lock(&g->mu);
        if (pf) {
            ath_gen_job *j = pf->job;
            j->pieces++;
            pthread_cond_signal(&j->cv);
            if (pst != ATH_OK) {
                ath_state_reset(&pf->s, &g->m);
                pf->seen.n = 0;
                slot_finish(g, pf, pst);
            } else if (pf_done) {
                if (pf->limit < 1)
                    slot_finish(g, pf, ATH_OK);
                else if (slot_token(g, pf, first))
                    pf->decoding = true;
                else
                    slot_finish(g, pf, ATH_OK);
            }
        }
        for (int32_t i = 0; i < n; i++) {
            ath_gen_slot *sl = row_slot[i];
            if (dst != ATH_OK) {
                ath_state_reset(&sl->s, &g->m);   /* undefined after a failed step */
                sl->seen.n = 0;
                slot_finish(g, sl, dst);
            } else if (!slot_token(g, sl, nexts[i])) {
                slot_finish(g, sl, ATH_OK);
            }
        }
    }
    pthread_mutex_unlock(&g->mu);
    return NULL;
}

/* The connection's side of a request with slots. */
static ath_status run_par(ath_gen *g, const ath_gen_request *r, const ath_gen_sink *sink, ath_gen_result *res,
                          ath_arena *a, const ath_tokens *ids, size_t stable_n, size_t shared_n)
{
    ath_gen_job *j = ath_arena_zalloc(a, sizeof *j, _Alignof(ath_gen_job));
    const int32_t cap = g->ctx - (int32_t)ids->n + 1;
    int32_t *out = ath_arena_alloc(a, (size_t)cap * sizeof *out, _Alignof(int32_t));
    if (!j || !out)
        return ATH_ERR_NOMEM;
    *j = (ath_gen_job){.ids = ids->ids, .n = ids->n, .stable = stable_n, .shared = shared_n, .sampler = r->sampler,
                       .max_tokens = r->max_tokens, .out = out, .cap = cap};
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
    pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
    pthread_cond_init(&j->cv, &ca);
    pthread_condattr_destroy(&ca);

    pthread_mutex_lock(&g->mu);
    j->seed = g->seed + ++g->n_jobs;
    ath_gen_job **q = &g->queue;
    while (*q)
        q = &(*q)->next;
    *q = j;
    pthread_cond_signal(&g->work);

    ath_parse_state ps = {.opts = chat_opts(r, true), .tools = r->tools, .n_tools = r->n_tools, .a = a};
    emitter e = {.r = r, .sink = sink, .stop_hit = -1};
    for (int32_t i = 0; i < r->n_stop; i++)
        if (strlen(r->stop[i]) > e.hold + 1)
            e.hold = strlen(r->stop[i]) - 1;
    ath_buf_init(&e.text, a);
    ath_out_event ev[64];
    int32_t ne = 0, taken = 0, pieces = 0;
    bool begun = false, stop = false;
    ath_status st = ATH_OK;
    for (;;) {
        /* wait for something new: the start, a piece of the prompt, tokens, the end */
        bool timeout = false;
        while (!j->done && j->begun == begun && j->pieces == pieces && j->n_out == taken && !timeout) {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            ts.tv_sec += 1;
            timeout = pthread_cond_timedwait(&j->cv, &g->mu, &ts) == ETIMEDOUT;
        }
        const bool done = j->done, now_begun = j->begun;
        const int32_t upto = j->n_out, now_pieces = j->pieces;
        if (now_begun && !begun)
            res->cached_tokens = (int32_t)j->cached;
        pthread_mutex_unlock(&g->mu);

        bool keep = true;
        if (now_begun && !begun) {
            begun = true;
            keep = !sink->begin || sink->begin(sink->u, res);
        } else if (!begun && timeout) {
            keep = !sink->alive || sink->alive(sink->u);   /* waiting for a slot */
        }
        if (keep && begun && !upto && (now_pieces != pieces || timeout))
            keep = !sink->wait || sink->wait(sink->u);     /* the prompt runs: a keep-alive */
        pieces = now_pieces;
        for (; keep && taken < upto && !e.cancel && e.stop_hit < 0; taken++) {
            const int32_t t = j->out[taken];
            size_t len;
            const char *piece = ath_tokenizer_token(&g->tok, t, &len);
            st = ath_model_parse(&g->m, &ps, piece, len, ev, 64, &ne);
            if (st != ATH_OK)
                break;
            out_events(&e, ev, ne);
        }
        pthread_mutex_lock(&g->mu);
        if (!keep || e.cancel || e.stop_hit >= 0 || st != ATH_OK) {
            stop = true;
            j->cancel = true;
            pthread_cond_signal(&g->work);
        }
        if (done || stop)
            break;
    }
    while (!j->done)   /* the engine lets go of the job before its memory goes */
        pthread_cond_wait(&j->cv, &g->mu);
    const bool ended = j->ended;
    const ath_status err = j->err;
    res->first_at = j->first_at;
    pthread_mutex_unlock(&g->mu);
    pthread_cond_destroy(&j->cv);
    ATH_CHECK(st);
    ATH_CHECK(err);
    if (!e.cancel && e.stop_hit < 0) {
        ATH_CHECK(ath_model_parse(&g->m, &ps, NULL, 0, ev, 64, &ne));
        out_events(&e, ev, ne);
        out_chars(&e, 1, NULL, 0, true);
        out_chars(&e, 0, NULL, 0, true);
    }
    if (!begun) {
        res->finish = ATH_GEN_CANCELLED;
        return ATH_OK;
    }
    res->output_tokens = taken + (ended && !stop ? 1 : 0);
    res->stop_index = e.stop_hit;
    res->finish = e.cancel || (stop && e.stop_hit < 0) ? ATH_GEN_CANCELLED
                  : e.stop_hit >= 0                    ? ATH_GEN_STOP
                  : e.any_call                         ? ATH_GEN_TOOL_CALLS
                  : ended                              ? ATH_GEN_END
                                                       : ATH_GEN_LENGTH;
    return ATH_OK;
}
