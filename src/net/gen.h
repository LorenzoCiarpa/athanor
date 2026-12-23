/* gen.h: generation for the server (step 13), whatever the API.
 *
 * A request comes in as messages and tool definitions (the API parsers of
 * api.c fill an ath_gen_request); the family renders them into the prompt
 * (model.h, chat), the tokenizer turns it into ids, the model runs them and
 * then decodes, and the family's parser turns the output into events
 * (text, thinking, tool calls), which go to the API's writer through an
 * ath_gen_sink as they come.
 *
 * One sequence at a time, or several (step 20, below). A recurrent state
 * cannot be rolled back, so the
 * state is kept as a snapshot after each prompt's stable part (the
 * conversation up to its last message, as `athanor chat` does); a request
 * whose prompt extends that part starts from the snapshot and runs only
 * the new tokens. Agents send the whole conversation every turn, so most of
 * a long session's prompt is run once. A much shorter prompt (an agent's
 * side request: a title, a summary) does not replace a longer snapshot,
 * unless the snapshot went unused twice in a row.
 *
 * Step 14 adds a store of more snapshots (src/infer/prefix.h): in host
 * memory, and with a folder on disk, kept across restarts. The snapshot
 * on the device goes there when a new one does not continue it (another
 * conversation, a branch) and when the server stops; when two states do
 * not fit in device memory (a long context) there is no snapshot on the
 * device and every one goes to the store. The shared part of a prompt
 * (its system messages and tools, ATH_PREFIX_SHARED_MIN tokens or more)
 * also goes to the store, once, as shared: an agent's next session starts
 * from it. A request starts from the longest prefix of its prompt that
 * the state, the device's snapshot or the store holds.
 */
#ifndef ATH_NET_GEN_H
#define ATH_NET_GEN_H

#include "core/rng.h"
#include "core/threads.h"
#include "infer/engine.h"
#include "infer/prefix.h"
#include "infer/spec.h"
#include "model/model.h"
#include "text/bpe.h"

#define ATH_GEN_MAX_STOP 8

typedef struct {
    const ath_msg      *msgs;
    int32_t             n_msgs;
    const ath_tool_def *tools;
    int32_t             n_tools;
    ath_sampler         sampler;            /* its presence penalty included          */
    int32_t             max_tokens;         /* 0: as many as fit                     */
    bool                think;              /* the model thinks before it answers    */
    uint32_t            effort;             /* ATH_CHAT_EFFORT_LOW or _MAX, or 0   */
    const char         *stop[ATH_GEN_MAX_STOP];
    int32_t             n_stop;
} ath_gen_request;

typedef enum {
    ATH_GEN_END,          /* the model ended its turn                         */
    ATH_GEN_TOOL_CALLS,   /* it ended its turn with tool calls                */
    ATH_GEN_LENGTH,       /* the token limit (or the context) was reached     */
    ATH_GEN_STOP,         /* a stop string                                    */
    ATH_GEN_CANCELLED     /* the sink asked to stop (the client went away)    */
} ath_gen_finish;

typedef struct {
    int32_t        prompt_tokens, cached_tokens, output_tokens;
    ath_gen_finish finish;
    int32_t        stop_index;       /* ATH_GEN_STOP: which stop string        */
    double         first_at;         /* CLOCK_MONOTONIC seconds when the first
                                      * token was chosen (0: none): the end of
                                      * the prompt, though a tool call shows no
                                      * text until it is whole                 */
} ath_gen_result;

/* The writer of one API. begin comes once, after the prompt is tokenized
 * and before it runs (res has the prompt and cached token counts), so a
 * stream can start; wait comes between chunks of a long prompt (a
 * keep-alive, a check that the client is still there). Then events, in
 * the order the model produced them: text and thinking in whole UTF-8
 * characters; a tool call is begin, argument bytes (one JSON object in
 * all), end. Every member returns false to cancel the generation. */
typedef struct {
    bool (*begin)(void *u, const ath_gen_result *res);
    bool (*wait)(void *u);
    bool (*alive)(void *u);   /* before begin: whether the client is still there (step 20:
                               * a request waiting for a free sequence); NULL: it is */
    bool (*text)(void *u, const char *s, size_t n);
    bool (*thinking)(void *u, const char *s, size_t n);
    bool (*tool_begin)(void *u, const char *name);
    bool (*tool_args)(void *u, const char *s, size_t n);
    bool (*tool_end)(void *u);
    void  *u;
} ath_gen_sink;

typedef struct {
    int32_t ctx;             /* tokens a sequence holds                            */
    int32_t experts;         /* MoE: experts per layer in VRAM, -1 as many as fit  */
    int32_t threads;         /* CPU threads, 0: all                                */
    int32_t chunk;           /* prompt tokens per forward call, 0: 4096            */
    uint64_t seed;           /* of the sampling                                    */
    bool    cpu;             /* run on the CPU even with a GPU                     */
    bool    mtp;             /* decode speculatively with the draft head (step 13) */
    bool    kv8;             /* the KV cache in int8 (step 14)                     */
    bool    dense_q8;        /* on a GPU, the dense weights in Q8_0 (step 16)      */
    const char *snap_dir;    /* prefix snapshots on disk (step 14); NULL: none     */
    uint64_t snap_ram;       /* their budget in host memory, 0: the default        */
    uint64_t snap_disk;      /* on disk, 0: the default                            */
    int32_t parallel;        /* sequences decoded at once (step 20); 0 or 1: one at a
                              * time, as before                                     */
    int32_t bus;             /* MoE, MXFP4 experts: the share of those away from the
                              * device the GPU reads over PCIe (ath_place_opts.bus);
                              * 0: the tier's default, -1: none                     */
} ath_gen_opts;

typedef struct ath_gen_slot ath_gen_slot;
typedef struct ath_gen_job  ath_gen_job;

typedef struct {
    ath_model       m;
    ath_tokenizer   tok;
    ath_pool        pool;
    ath_engine     *engine;          /* NULL on the CPU                                 */
    ath_decoder     dec;
    bool            dec_open;
    ath_sampler     dec_sampler;     /* the sampler the decoder was recorded with       */
    ath_exec        exec;
    ath_state       state, snap;
    bool            has_snap;        /* snap exists (a second state fits on the device) */
    ath_prefix_store *store;         /* more snapshots, in host memory and on disk      */
    bool            snap_persist;    /* the store has a folder                          */
    ath_tokens      seen;            /* the tokens the state holds                      */
    ath_tokens      snap_ids;        /* the tokens snap holds                           */
    size_t          snap_n;          /* their number; 0: no snapshot                    */
    int32_t         snap_misses;     /* requests in a row that could not use snap       */
    ath_tensor      logits;
    uint8_t        *generated;       /* [vocab]: tokens of the answer, on the CPU       */
    ath_arena       scratch;
    ath_rng         rng;
    int32_t         eos[2];
    ath_spec        spec;            /* with mtp: the speculative decoder               */
    bool            mtp;
    int32_t         ctx;
    int32_t         chunk;
    ath_arena      *a;
    /* step 20: with parallel > 1, a thread of the engine serves the requests
     * of every connection's thread: par slots, each a state of ctx tokens,
     * decoded together (ath_seqdec) while one runs a piece of its prompt */
    int32_t         par;             /* slots; 0: one request at a time (above)        */
    ath_gen_slot   *slots;
    ath_seqdec      sd;
    pthread_mutex_t mu;              /* the queue and the jobs' shared fields          */
    pthread_cond_t  work;            /* a job queued or cancelled                      */
    pthread_t       sched;
    bool            sched_on, quit;
    ath_gen_job    *queue;           /* waiting for a slot, oldest first               */
    uint64_t        clock;           /* slot use and admission order                   */
    uint64_t        n_jobs;
    uint64_t        seed;
    pthread_mutex_t serial;          /* one request at a time without slots            */
} ath_gen;

/* Open the model in dir with its tokenizer, on the GPU when there is one. */
ath_status ath_gen_open(ath_gen *g, const char *dir, const ath_gen_opts *o, ath_arena *a);
void       ath_gen_close(ath_gen *g);

/* The prompt of r in tokens (for token counts), in a. */
ath_status ath_gen_tokens(ath_gen *g, const ath_gen_request *r, ath_tokens *out, ath_arena *a);

/* Run r: prefill (from the snapshot when it fits), decode, events to sink.
 * Working memory in a. Safe to call from several threads at once (step
 * 20): with slots the requests run together, otherwise one at a time. */
ath_status ath_gen_run(ath_gen *g, const ath_gen_request *r, const ath_gen_sink *sink, ath_gen_result *res,
                       ath_arena *a);

#endif /* ATH_NET_GEN_H */
