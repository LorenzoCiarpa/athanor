/* engine.h: a model on a GPU (step 8).
 *
 * The engine opens a device, copies there every param the forward pass
 * reads (the weights, once, as stored in the checkpoint), and holds what a
 * forward pass on that device needs: the ath_exec of model.h and its
 * working memory. Sequence states are allocated on the same device. A
 * pipeline then runs the model through the contract as on the CPU:
 *
 *   ath_engine e;
 *   ATH_CHECK(ath_engine_open(&e, &model, 0, &arena));
 *   ath_state s;
 *   ATH_CHECK(ath_engine_state(&e, &s, ATH_DTYPE_BF16, 8192));
 *   ATH_CHECK(ath_model_forward(&model, &batch, &s, NULL, &scratch, &e.exec));
 *   ...
 *   ath_engine_close(&e);
 *
 * Batches are one sequence at a time, except for decoding several at once
 * (ath_seqdec, step 20). Decoding one token at a time goes through
 * ath_decoder (below, step 9).
 */
#ifndef ATH_ENGINE_H
#define ATH_ENGINE_H

#include "backend/backend.h"
#include "infer/tier.h"
#include "model/model.h"
#include "ops/ops.h"

/* An open engine must stay where it is: its arenas and exec point at its
 * device. */
typedef struct {
    const ath_model *m;
    ath_device       dev;
    ath_dev_arena    weights_mem;    /* the params' copies, for the engine's life     */
    ath_dev_arena    state_mem;      /* sequence states (ath_engine_state)            */
    ath_dev_arena    scratch;        /* working memory of one forward pass            */
    ath_tensor      *weights;        /* [n_params]: device copies; empty for ignored  */
    void            *host_embed;     /* 2026-12-23: the embedding's pinned copy, or NULL
                                      * (ath_place_opts.embed_dev)                       */
    uint64_t         weight_bytes;   /* bytes copied to the device                    */
    uint32_t         n_copied;       /* params copied                                 */
    uint32_t         n_q8;           /* of them, quantized to Q8_0 on the way (step 16) */
    ath_placement        *tier;           /* the routed experts of a MoE model (step 12)   */
    void            *family_ws;      /* the family's working state (step 17), or NULL */
    bool             draft;          /* the draft head is on the device (step 13)     */
    ath_exec         exec;           /* pass &exec to ath_model_forward               */
} ath_engine;

/* Whether the engine stores param p in Q8_0 when asked to (ath_place_opts
 * .dense_q8, step 16): the matmuls a token reads whole (role mix_in, mix_out,
 * mlp_in, mlp_out, gate or lm_head; not a param flagged ATH_P_SENSITIVE
 * other than the output head), bf16 [M, K] with K a multiple of 512, the
 * group of the fast Q8_0 kernels. Routed experts are the tier's. */
bool ath_engine_dense_q8(const ath_param *p);

/* Open device `device`, copy the model's params to it and prepare the
 * exec. Params flagged ATH_P_UNUSED (the vision encoder, the MTP head) stay
 * on the host. The routed experts of a MoE model are placed by a tier
 * (infer/tier.h, step 12) with options `tier` (NULL: the defaults): in
 * device slots as many as fit, the rest in host memory for the CPU. Host
 * bookkeeping goes into a, which must outlive the engine.
 * ATH_ERR_UNSUPPORTED without a GPU backend, ATH_ERR_NOMEM if the weights
 * do not fit. On failure everything is released. */
ath_status ath_engine_open(ath_engine *e, const ath_model *m, int32_t device, ath_arena *a);
ath_status ath_engine_open_tier(ath_engine *e, const ath_model *m, int32_t device, const ath_place_opts *tier,
                                ath_arena *a);

/* Wait for the device, then free everything (states included). */
void ath_engine_close(ath_engine *e);

/* The state of one sequence on the engine's device (ath_state_init_gpu),
 * reset. The pointer array goes into a. */
ath_status ath_engine_state(ath_engine *e, ath_state *s, ath_dtype act, int32_t capacity, ath_arena *a);
/* The same with the KV cache in kv: act, or ATH_DTYPE_I8 (step 14). */
ath_status ath_engine_state_kv(ath_engine *e, ath_state *s, ath_dtype act, ath_dtype kv, int32_t capacity,
                               ath_arena *a);

/* ---- decoding (step 9) ----------------------------------------------------------
 *
 * One token at a time on the engine's device: the forward pass of a token
 * and the choice of the next one, recorded once in a graph (backend.h) and
 * replayed for every token after. The host writes the token, its position
 * and the uniform number into pinned memory, launches the graph and reads
 * the next token back: one launch and 4 bytes per token, instead of some
 * 500 launches and the logits. The pass runs as a device batch
 * (ATH_BATCH_DEVICE), so nothing in it depends on the position; sampling
 * runs on the GPU when the sampler fits it (ath_sample_gpu_fits), and
 * otherwise the graph ends by copying the logits to pinned memory and the
 * host chooses (ath_sample_ref). The first step runs the work directly,
 * which also sizes the scratch memory; the second records it.
 *
 *   ath_decoder dc;
 *   ATH_CHECK(ath_decoder_open(&dc, &e, &s, &sampler, &arena));
 *   int32_t tok = first;                        // after the prompt
 *   for (...) ATH_CHECK(ath_decoder_step(&dc, tok, ath_rng_uniform(&rng), &tok));
 *   ath_decoder_close(&dc);
 *
 * A decoder serves one state and one sampler; the state may be reset or
 * copied into (its buffers stay where they are), and other forward calls
 * on it may come between steps. A sampler with a presence penalty
 * (step 13) penalizes, at each step, the tokens the steps since the last
 * ath_decoder_forget have run. */
typedef struct {
    int32_t token;     /* the token run by the step               */
    int32_t pos;       /* its position: the state's n_past        */
    double  u;         /* the uniform number of the choice        */
    int32_t next;      /* the token chosen                        */
    int32_t pad;
} ath_decode_io;

typedef struct {
    ath_engine     *e;
    ath_state      *s;
    ath_sampler     p;
    bool            gpu_sampling;    /* the choice on the device                      */
    ath_decode_io  *io;              /* device                                        */
    ath_decode_io  *hio;             /* pinned host mirror                            */
    ath_tensor      logits;          /* device f32 [1, vocab]                         */
    ath_tensor      hlogits;         /* pinned f32 [1, vocab], host sampling only     */
    uint8_t        *seen;            /* device [vocab]: tokens of this answer, for the
                                      * presence penalty (ath_decoder_forget clears it) */
    ath_arena       scratch;         /* host working memory of the forward calls      */
    ath_graph       g;
    ath_moe_record  cpu;          /* g's chunks of experts that the caller serves (ops.h) */
    int32_t         g_pos;           /* the position g was recorded at                */
    int64_t         steps;           /* steps run so far                              */
} ath_decoder;

/* A decoder for state s (on e's device) and sampler p. ATH_ERR_INVALID_ARG
 * for a state on another device or a sampler that is not valid. */
ath_status ath_decoder_open(ath_decoder *dc, ath_engine *e, ath_state *s, const ath_sampler *p, ath_arena *a);
/* Run `token` at position s->n_past and choose the next token with the
 * uniform number u in [0, 1): *next. Advances s->n_past by one;
 * ATH_ERR_RANGE when the state is full. */
ath_status ath_decoder_step(ath_decoder *dc, int32_t token, double u, int32_t *next);
/* A new answer: no token generated yet. With a presence penalty in the
 * sampler, every token a step runs counts as generated (the first step runs
 * the first token of the answer, chosen from the prompt's logits) until
 * this is called. */
ath_status ath_decoder_forget(ath_decoder *dc);
void       ath_decoder_close(ath_decoder *dc);

/* ---- several sequences (step 20) ----
 *
 * A server decodes its users together: a step runs the next token of
 * every sequence in one forward pass (ath_model_forward_seqs), where the
 * weights are read once for all of them, and chooses each one's next token
 * with its own sampler. Each sequence gets the tokens it would get alone,
 * bit for bit. The step is recorded the second time the same sequences come
 * in a row and replayed after that, until the rows change (a sequence ends
 * or starts, another sampler) or one of them crosses graph_until.
 *
 *   ath_seqdec sd;
 *   ATH_CHECK(ath_seqdec_open(&sd, &e, 4, &arena));
 *   ath_seq rows[2] = {{&s0, p0, seen0}, {&s1, p1, seen1}};
 *   for (...) ATH_CHECK(ath_seqdec_step(&sd, rows, 2, tok, u, tok));
 *   ath_seqdec_close(&sd);
 */
#define ATH_SEQS_MAX 16

/* A sequence of a step: its state (on the engine's device), its sampler,
 * and its answer's tokens for the presence penalty: device memory of
 * vocab_size bytes (ath_seqdec_seen), cleared for a new answer. */
typedef struct {
    ath_state  *s;
    ath_sampler p;
    uint8_t    *seen;
} ath_seq;

typedef struct {
    double  u[ATH_SEQS_MAX];      /* the uniform numbers of the choices */
    int32_t tok[ATH_SEQS_MAX];    /* the tokens run                     */
    int32_t pos[ATH_SEQS_MAX];    /* their positions                    */
    int32_t next[ATH_SEQS_MAX];   /* the tokens chosen                  */
} ath_seq_io;

typedef struct {
    ath_engine  *e;
    int32_t      cap;              /* sequences per step at most            */
    ath_seq_io  *io, *hio;         /* device, and its pinned host mirror    */
    ath_tensor   logits;           /* device f32 [cap, vocab]               */
    ath_tensor   hlogits;          /* pinned f32 [cap, vocab]: rows whose
                                    * sampler the device does not run      */
    ath_arena    scratch;
    ath_graph    g;
    ath_moe_record cpu;     /* g's chunks of experts that the caller serves (ops.h) */
    /* the rows of g, and of the last step */
    int32_t      g_n, last_n;
    ath_seq      g_rows[ATH_SEQS_MAX], last_rows[ATH_SEQS_MAX];
    bool         g_past[ATH_SEQS_MAX], last_past[ATH_SEQS_MAX];
    int64_t      steps, records;
} ath_seqdec;

/* A decoder of up to cap (<= ATH_SEQS_MAX) sequences at a time on e. */
ath_status ath_seqdec_open(ath_seqdec *sd, ath_engine *e, int32_t cap, ath_arena *a);
/* The presence buffer of a sequence: vocab_size bytes on e's device,
 * cleared; ath_seqdec_forget clears it for a new answer. Freed with
 * ath_seqdec_free_seen. */
ath_status ath_seqdec_seen(ath_seqdec *sd, uint8_t **seen);
ath_status ath_seqdec_forget(ath_seqdec *sd, uint8_t *seen);
void       ath_seqdec_free_seen(ath_seqdec *sd, uint8_t *seen);
/* One step of rows[0, n), distinct states: row i runs tokens[i] at
 * rows[i].s->n_past and chooses next[i] with the uniform number u[i] in
 * [0, 1). Advances each n_past by one; ATH_ERR_RANGE when a state is full.
 * next may be tokens. */
ath_status ath_seqdec_step(ath_seqdec *sd, const ath_seq *rows, int32_t n, const int32_t *tokens, const double *u,
                           int32_t *next);
void       ath_seqdec_close(ath_seqdec *sd);

#endif /* ATH_ENGINE_H */
