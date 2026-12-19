/* model.h: the contract between pipelines and model families.
 *
 * Pipelines (infer, quant, ablit, train) and tools see a model only through
 * this header. A family (src/models/<family>/) turns a checkpoint into an
 * ath_model: every checkpoint tensor becomes one or more params, each with a
 * role, a layer, an expert index and flags. Tensors the text path does not
 * use (a vision encoder, for example) are params too, flagged ATH_P_UNUSED,
 * and belong to a group that the family declares and explains (an ignored
 * group): bound and ignored explicitly, never silently. Pipelines decide
 * what to do by role and flags, never by tensor name or by family:
 *
 *   quantization   formats by role, higher precision for ATH_P_SENSITIVE
 *   abliteration   orthogonalizes every param flagged ATH_P_WRITES_RESIDUAL
 *   training       LoRA targets by role, hot/cold blocks by layer
 *   MoE placement  experts by layer and expert
 *
 * Step 2 defined roles, params, the layer schedule and loading. Step 4 adds
 * the forward pass: the per-sequence state a model needs (state specs, so
 * that pipelines allocate it without knowing the layer types), batches and
 * hooks. Step 5 adds text: the family's pre-tokenization, its chat template
 * (with tool definitions and the thinking switch) and the parser of its
 * output (thinking, tool calls). The matmul hook (phase 2) and the backward
 * pass (phase 4) join the contract when their first user lands;
 * docs/ARCHITECTURE.md shows the target.
 */
#ifndef ATH_MODEL_H
#define ATH_MODEL_H

#include "core/arena.h"
#include "core/buf.h"
#include "core/json.h"
#include "core/safetensors.h"
#include "core/tensor.h"
#include "core/threads.h"
#include "text/bpe.h"

/* What a param is for. Matmul roles name the direction relative to the
 * residual stream: _IN reads from it, _OUT writes back into it. */
typedef enum {
    ATH_ROLE_EMBED,       /* token embedding table [vocab, hidden]; with tie_embeddings
                           * it is also the output projection                          */
    ATH_ROLE_LM_HEAD,     /* output projection [vocab, hidden], untied models only      */
    ATH_ROLE_NORM,        /* normalization weight; its parameterization is family math  */
    ATH_ROLE_MIX_IN,      /* token mixer (attention or linear attention) input matmuls  */
    ATH_ROLE_MIX_OUT,     /* token mixer output matmul                                  */
    ATH_ROLE_MLP_IN,      /* dense MLP or shared expert input matmuls (gate, up)        */
    ATH_ROLE_MLP_OUT,     /* dense MLP or shared expert output matmul (down)            */
    ATH_ROLE_ROUTER,      /* MoE router [n_experts, hidden]                             */
    ATH_ROLE_EXPERT_IN,   /* routed expert input matmul, one param per expert           */
    ATH_ROLE_EXPERT_OUT,  /* routed expert output matmul, one param per expert          */
    ATH_ROLE_CONV,        /* short causal convolution kernel                            */
    ATH_ROLE_GATE,        /* small matmul that produces per-head or per-token gates     */
    ATH_ROLE_OTHER,       /* any other parameter (decay constants, biases of gates)     */
    ATH_ROLE_COUNT
} ath_role;

/* Lower-case name ("mix_in"); "?" for values out of range. */
const char *ath_role_name(ath_role r);

#define ATH_P_WRITES_RESIDUAL 1u  /* its output is added to the residual stream            */
#define ATH_P_SENSITIVE       2u  /* quantization keeps it at higher precision by default  */
#define ATH_P_SHARED_EXPERT   4u  /* part of the always-active shared expert of a MoE layer */
#define ATH_P_UNUSED          8u  /* present in the checkpoint, unused by the text path
                                   * (e.g. vision encoder): the forward pass never reads it,
                                   * pipelines on the text path skip it, an export copies it
                                   * unchanged. Role other, layer -1, expert -1; it belongs
                                   * to exactly one ignored group                          */
#define ATH_P_SCALE          32u  /* the scales of the quantized param bound just before it
                                   * (an FP8 checkpoint's blocks, step C9): read with that
                                   * param, never a weight on its own; role other            */
#define ATH_P_DRAFT          16u  /* part of the draft head (multi-token prediction, step C6,
                                   * from step 13 on main): read by ath_model_draft, never by
                                   * the forward pass; its layer index counts on from the
                                   * main layers (n_layers + i)                            */

typedef struct {
    ath_tensor  t;        /* contiguous view of checkpoint memory, possibly a slice of a
                           * larger tensor (one expert of a fused expert tensor)       */
    ath_role    role;
    int32_t     layer;    /* -1 for global params (embedding, final norm, output head) */
    int32_t     expert;   /* routed expert index, -1 if not a routed expert           */
    uint32_t    flags;    /* ATH_P_*                                                  */
    const char *name;     /* checkpoint tensor the view belongs to                    */
} ath_param;

/* One entry of the layer schedule. The labels are for people (inspect,
 * logs); pipelines never branch on them: they use roles, flags and, from
 * step 4, state specs. */
typedef struct {
    const char *mixer;      /* token mixer, e.g. "attention", "gated_deltanet" */
    const char *ffn;        /* channel mixer, "mlp" or "moe"                   */
    int32_t     n_experts;  /* routed experts in this layer, 0 if dense        */
} ath_layer;

/* Checkpoint tensors the text path does not use, grouped by name prefix.
 * The family sets prefix and reason and binds every tensor of the group as a
 * param flagged ATH_P_UNUSED; ath_model_open counts the matching tensors and
 * checks that the group and the unused params coincide. */
typedef struct {
    const char *prefix;
    const char *reason;
    uint32_t    n_tensors;
    uint64_t    bytes;
} ath_ignored;

/* ---- per-sequence state (step 4) ---------------------------------------------
 *
 * A model lists the state one sequence needs as specs; pipelines allocate it
 * and decide where it lives by kind and size alone. The element type follows
 * from the kind and from the activation dtype the state is created with. */
typedef enum {
    ATH_STATE_KV,          /* keys and values of an attention layer, per token: grows
                            * with the sequence; activation dtype                    */
    ATH_STATE_CONV,        /* the last inputs of a short causal convolution; fixed
                            * size; activation dtype                                 */
    ATH_STATE_RECURRENT,   /* the recurrent state of a linear-attention layer; fixed
                            * size; always fp32                                      */
    ATH_STATE_HIDDEN,      /* the draft head's input waiting for the next token: the
                            * main model's output at n_past − 1 (step C6); fixed
                            * size (hidden_size); activation dtype                   */
    ATH_STATE_IDS,         /* the last token ids a layer reads (Qwen4's n-grams, step
                            * C9); fixed size; int32                                 */
    ATH_STATE_KIND_COUNT
} ath_state_kind;

/* Lower-case name ("kv"); "?" for values out of range. */
const char *ath_state_kind_name(ath_state_kind k);

typedef struct {
    ath_state_kind kind;
    int32_t        layer;
    int64_t        fixed;       /* elements independent of the sequence length (CONV, RECURRENT) */
    int64_t        per_token;   /* elements per token (KV: keys and values)                      */
} ath_state_spec;

/* ---- text (step 5) ------------------------------------------------------------
 *
 * A conversation goes in as messages and tool definitions; the family
 * renders it into the exact prompt text of the model's chat template. The
 * model's output comes back as text pieces (decoded tokens), and the family
 * parses them into events: answer text, thinking, and tool calls with their
 * arguments as a JSON object. athanor never runs a tool (AGENTS.md,
 * invariant 10): a harness reads the calls through the API and sends the
 * results back as messages with role ATH_MSG_TOOL. */

typedef struct {
    const char *name;
    const char *description;   /* NULL: none                                     */
    const char *json_schema;   /* the parameters, a JSON Schema object as raw
                                * JSON text; NULL: none                         */
} ath_tool_def;

typedef struct {
    const char *id;            /* the harness's id of the call; may be NULL      */
    const char *name;
    const char *arguments;     /* a JSON object as raw text; NULL: none          */
} ath_tool_call;

typedef enum { ATH_MSG_SYSTEM, ATH_MSG_USER, ATH_MSG_ASSISTANT, ATH_MSG_TOOL } ath_msg_role;

typedef struct {
    ath_msg_role         role;
    const char          *content;        /* UTF-8, NUL-terminated; NULL as empty        */
    const char          *reasoning;      /* assistant: its thinking, when given apart
                                          * from content; NULL: none given             */
    const ath_tool_call *tool_calls;     /* assistant: the calls it made                */
    int32_t              n_tool_calls;
    const char          *tool_call_id;   /* tool: the id of the call this answers       */
} ath_msg;

#define ATH_CHAT_GENERATE 1u   /* end with the assistant's header: the model writes next */
#define ATH_CHAT_THINKING 2u   /* the model thinks before it answers                       */

typedef enum {
    ATH_OUT_TEXT,              /* answer text                                              */
    ATH_OUT_THINKING,          /* thinking text                                            */
    ATH_OUT_TOOL_CALL_BEGIN,   /* a tool call starts; tool_name is set                     */
    ATH_OUT_TOOL_CALL_ARGS,    /* bytes of its arguments; the bytes of all the ARGS events
                                * of one call form a JSON object                           */
    ATH_OUT_TOOL_CALL_END
} ath_out_kind;

typedef struct {
    ath_out_kind kind;
    const char  *data;         /* text, thinking or argument bytes                         */
    size_t       len;
    const char  *tool_name;    /* TOOL_CALL_BEGIN: the function's name, NUL-terminated     */
} ath_out_event;

/* The parser of one model output. Zero it, set the fields above priv, and
 * pass it to every parse call of that output. */
typedef struct {
    uint32_t            opts;      /* the ATH_CHAT_* options the prompt was rendered with */
    const ath_tool_def *tools;     /* the prompt's tools: their schemas give the types of
                                    * the arguments                                       */
    int32_t             n_tools;
    ath_arena          *a;         /* the parser's memory and the bytes of its events      */
    void               *priv;      /* the family's state, NULL before the first call       */
} ath_parse_state;

typedef struct ath_family ath_family;

typedef struct {
    const ath_family *family;
    const ath_json   *config;            /* parsed config.json                         */
    const char       *dir;               /* the checkpoint's directory, as opened      */
    ath_safetensors   ckpt;              /* mapped checkpoint; params view its memory  */
    ath_file          cache;             /* a file of weights the family's prepare
                                          * repacked, beside the checkpoint and mapped
                                          * (step C11); closed by ath_model_close; its
                                          * data NULL when there is none              */

    ath_param        *params;            /* global params and each layer's params, in
                                          * forward order; then the ATH_P_UNUSED ones */
    uint32_t          n_params;
    ath_layer        *layers;            /* [n_layers + n_draft_layers]                */
    int32_t           n_layers;
    int32_t           n_draft_layers;    /* the draft head's layers after the main ones
                                          * (step C6); 0 without a draft head          */
    int32_t           draft_width;       /* the width of a hidden row (ath_batch.hidden,
                                          * ath_draft.hidden, hidden_out): hidden_size,
                                          * or more for a head that reads more (Qwen4:
                                          * its branches before the final mix, step
                                          * C10); the registry sets hidden_size when
                                          * the family leaves it 0                    */
    ath_ignored      *ignored;
    uint32_t          n_ignored;
    uint32_t          n_bound;           /* checkpoint tensors viewed by some param:
                                          * all of them once the model is open       */

    int32_t           hidden_size;
    int32_t           vocab_size;
    bool              tie_embeddings;    /* the EMBED param is also the output
                                          * projection; there is no LM_HEAD param    */
    int32_t           n_experts;         /* routed experts per MoE layer, 0 if dense   */
    int32_t           n_experts_active;  /* experts selected per token, 0 if dense     */

    ath_state_spec   *states;            /* per-sequence state, in layer order         */
    uint32_t          n_states;

    void             *family_data;       /* family-private (parsed config); opaque     */
} ath_model;

/* The state of one sequence, in host memory (ath_state_init). The engine of
 * step 8 keeps the same layout on the GPU. */
typedef struct {
    ath_dtype act;          /* activation dtype: ATH_DTYPE_BF16 (the checkpoint's, as the
                             * reference runs) or ATH_DTYPE_F32 (an exact forward pass)   */
    int32_t   capacity;     /* tokens the KV buffers hold                                 */
    int32_t   n_past;       /* tokens processed so far: the position of the next token    */
    int32_t   n_draft;      /* positions the draft head has run: [0, n_draft) (step C6)   */
    void    **buf;          /* [n_states]: buf[i] holds m->states[i]                      */
} ath_state;

/* Tokens appended to the sequence of a state by one forward call. */
typedef struct {
    const int32_t *tokens;  /* [n_tokens] token ids                                      */
    int32_t        n_tokens;
    ath_tensor    *logits;  /* NULL (no output), or f32 [n_tokens, vocab_size] (every
                             * token) or [1, vocab_size] (the last token only)            */
    ath_tensor    *hidden;  /* NULL, or [n_tokens, draft_width] in the state's activation
                             * dtype: every token's output that the draft head reads
                             * (step C6): after the final norm, the input of the output
                             * projection (Qwen3.5), or the branches before the final
                             * mix (Qwen4, step C10)                                     */
    void *const   *steps;   /* NULL, or [n_states]: for a state buffer of fixed size
                             * (CONV, RECURRENT, IDS) NULL or room for n_tokens − 1 copies of
                             * it; copy i is the buffer after token i, the state a pass
                             * of tokens 0 .. i would leave, bit for bit (step C7: a
                             * speculative pass that keeps only its first tokens)        */
} ath_batch;

/* Rows for the draft head (multi-token prediction, step C6, from step 13 on
 * main). Row i is the main model's position pos0 + i: the head reads the
 * token after it, tokens[i], and the main model's output there, hidden row i
 * (ath_batch.hidden), and guesses the token after tokens[i]. It writes its
 * own cache at pos0 + i (the state's draft layers) and reads it at earlier
 * positions, so the rows of a sequence must have been run in order, each
 * position once (or again, to replace it with another next token). A row
 * may be at a position the main model has not run, with the head's own
 * output as its hidden row (hidden_out): a guess further ahead (step C7);
 * the row is replaced when the position is run. */
typedef struct {
    const int32_t    *tokens;  /* [n_tokens]: the token after each row's position          */
    const ath_tensor *hidden;  /* [n_tokens, draft_width], activation dtype                */
    int32_t           n_tokens;
    int32_t           pos0;    /* pos[i] = pos0 + i                                        */
    ath_tensor       *logits;  /* NULL, or f32 [1, vocab_size]: the guess of the last row;
                                * with head_rows, f32 [1, head_rows + n_extra]             */
    /* The guess over part of the vocabulary (step C6.5): head_rows 0, every id;
     * otherwise the ids [0, head_rows) (a multiple of 16), then extra[i] at
     * column head_rows + i (ids from head_rows up, each once) */
    int32_t           head_rows;
    const int32_t    *extra;
    int32_t           n_extra;
    /* NULL, or [1, draft_width] in the activation dtype: the last row's output
     * that a guess one token further takes as its hidden row (step C7): after
     * the head's final norm (Qwen3.5; vLLM feeds it back so), or its branches
     * before its final mix (Qwen4, step C10) */
    ath_tensor       *hidden_out;
} ath_draft;

/* Kinds of work in a forward pass, for a profile. */
typedef enum {
    ATH_PROF_MATMUL,       /* the layers' projections                                  */
    ATH_PROF_HEAD,         /* the output projection (logits)                           */
    ATH_PROF_ATTENTION,    /* softmax attention over the KV cache                      */
    ATH_PROF_RECURRENCE,   /* linear-attention recurrences and their gates             */
    ATH_PROF_CONV,         /* short causal convolutions                                */
    ATH_PROF_NORM,         /* RMS and L2 norms                                         */
    ATH_PROF_ELEMENTWISE,  /* activations, RoPE, gating products, residual additions   */
    ATH_PROF_KINDS
} ath_prof_kind;

/* Time spent in forward passes (step C4). The family adds the seconds of
 * each op it runs to the op's kind; ath_model_forward adds the whole call
 * to total, so total minus the kinds is the rest (embedding, copies,
 * bookkeeping). Zero it before use; it adds up over calls. */
typedef struct {
    double  seconds[ATH_PROF_KINDS];
    double  total;
    int64_t calls, tokens;
} ath_profile;

/* A short name of each kind, as profiles print it ("matmul", "head", ...). */
const char *ath_prof_kind_name(ath_prof_kind k);

/* Callbacks from inside the forward pass. Every member may be NULL; the
 * tensors are valid during the call only and must not be written. */
typedef struct {
    /* The residual stream entering layer `layer` (0 … n_layers − 1); with
     * layer == n_layers, the stream entering the final norm. x is
     * [n_tokens, hidden_size] in the activation dtype. Abliteration captures
     * it (phase 3); the forward tests compare it with the reference. */
    void (*on_residual)(void *u, int32_t layer, const ath_tensor *x);
    void  *u;
    /* If not NULL, the time of the call by kind of op (ath_profile). Timing
     * changes nothing else; without a profile the family reads no clock. */
    ath_profile *profile;
} ath_hooks;

struct ath_family {
    const char *name;
    /* true if this family handles the checkpoint described by config. */
    bool       (*match)(const ath_json *config);
    /* Fill m from m->config and m->ckpt (already open): dimensions, layers,
     * params and ignored groups. Everything is allocated in a. Fails with
     * ATH_ERR_UNSUPPORTED for configs the family does not handle,
     * ATH_ERR_NOT_FOUND for a missing tensor and ATH_ERR_FORMAT for a tensor
     * whose dtype or shape does not follow from the config. */
    ath_status (*load)(ath_model *m, ath_arena *a);
    /* Run b->tokens at positions s->n_past, s->n_past + 1, ...: read and update
     * the state buffers, call the hooks, write the logits. Called only through
     * ath_model_forward, which has checked every argument and advances
     * s->n_past afterwards. Working memory comes from scratch; CPU work may
     * be spread over the threads of pool (NULL: the calling thread only),
     * which never changes a result. NULL if the family cannot run models
     * yet. */
    ath_status (*forward)(const ath_model *m, const ath_batch *b, ath_state *s, const ath_hooks *h,
                          ath_arena *scratch, ath_pool *pool);
    /* Optional (step C4): get the loaded model ready for fast forward passes
     * on this machine, such as weights repacked for the CPU's vector paths,
     * allocated in a, on the threads of pool. Never changes a result: a
     * forward pass gives the same bits with or without it. NULL if the
     * family has nothing to prepare. */
    ath_status (*prepare)(ath_model *m, ath_arena *a, ath_pool *pool);
    /* The draft head's rows (ath_draft), through ath_model_draft, which has
     * checked every argument; the state's n_past and n_draft are the
     * caller's. NULL if the family has no draft head (step C6). */
    ath_status (*draft)(const ath_model *m, const ath_draft *d, ath_state *s, ath_arena *scratch, ath_pool *pool);

    /* ---- text (step 5); NULL if the family has none ---- */

    /* The Split regex of tokenizer.json that pretokenize implements; the
     * tokenizer refuses a file with another one. */
    const char *pretokenize_regex;
    /* Where tokenizer.json is, relative to the checkpoint's directory; NULL:
     * "tokenizer.json" (step C9: Qwen4 keeps it in tokenizer-compat/). */
    const char *tokenizer_json;
    /* Split text into the pieces BPE merges within (src/text/bpe.h). */
    ath_status (*pretokenize)(const char *text, size_t n, ath_spans *out);
    /* Append the prompt for msgs (and the tool definitions, if n_tools > 0)
     * to out, byte for byte as the model's chat template renders it.
     * ATH_ERR_INVALID_ARG where the template raises an error (no messages,
     * a system message after the first, no user message) or for arguments
     * that are not a JSON object. */
    ath_status (*chat)(const ath_msg *msgs, int32_t n_msgs, const ath_tool_def *tools, int32_t n_tools,
                       uint32_t opts, ath_buf *out);
    /* Parse the next piece of output (the decoded bytes of one or more
     * tokens, split anywhere) into events, at most cap. piece == NULL ends
     * the output: whatever was held back is decided. Markup split across
     * pieces is held back until it is complete; malformed markup comes out
     * as text. Event bytes are valid until the next call. cap >= n + 8 is
     * always enough; otherwise ATH_ERR_RANGE, and the state is undefined. */
    ath_status (*parse)(ath_parse_state *st, const char *piece, size_t n, ath_out_event *events, int32_t cap,
                        int32_t *n_events);
};

/* Open the checkpoint in dir: parse config.json, pick the first compiled-in
 * family whose match accepts it, map the safetensors files, load, and check
 * coverage: every checkpoint tensor is viewed by at least one param; the
 * tensors of each ignored group are viewed by ATH_P_UNUSED params only, and
 * every ATH_P_UNUSED param views a tensor of exactly one group; every param
 * lies inside the tensor it names. ATH_ERR_UNSUPPORTED if no family matches,
 * ATH_ERR_FORMAT for an unbound tensor or a broken group. On failure
 * everything is closed. Tables live in a, which must outlive m. */
ath_status ath_model_open(ath_model *m, ath_arena *a, const char *dir);

/* Unmap the checkpoint. Param views become invalid. */
void ath_model_close(ath_model *m);

/* ---- running a model (state.c) ----------------------------------------------- */

/* Bytes of state for one sequence of up to capacity tokens, with activation
 * dtype act (ATH_DTYPE_BF16 or ATH_DTYPE_F32). ATH_ERR_RANGE if it does not
 * fit in size_t. */
ath_status ath_state_bytes(const ath_model *m, ath_dtype act, int32_t capacity, size_t *bytes);

/* Allocate the state of one sequence in a and reset it. capacity >= 1. */
ath_status ath_state_init(ath_state *s, const ath_model *m, ath_dtype act, int32_t capacity,
                          ath_arena *a);

/* Start a new sequence: n_past = 0, conv and recurrent state zeroed. (The
 * KV cache is not cleared: positions at or past n_past are never read.) */
void ath_state_reset(ath_state *s, const ath_model *m);

/* Copy the state of one sequence into another state of the same model,
 * activation dtype and capacity: every buffer and n_past. A copy taken at
 * a point the conversation will come back to (the end of a turn's stable
 * prefix) lets a pipeline resume there, since a recurrent state cannot be
 * rolled back. ATH_ERR_INVALID_ARG if the two states differ in dtype or
 * capacity. */
ath_status ath_state_copy(ath_state *dst, const ath_state *src, const ath_model *m);

/* Get m ready for fast forward passes (the family's prepare; nothing if it
 * has none), allocating in a (the arena m was opened with, or one that lives
 * as long) on the threads of pool. Results are the same bits with or without
 * it; tools that run the model call it once after ath_model_open, tools that
 * only read it (inspect) do not. */
ath_status ath_model_prepare(ath_model *m, ath_arena *a, ath_pool *pool);

/* ---- dense weights in Q8_0 (quantize.c, step C11) ------------------------------ */

/* Quantize m's dense matmul weights: every param of role MIX_IN, MIX_OUT,
 * MLP_IN, MLP_OUT, GATE or LM_HEAD that is a bf16 [M, K] with M a multiple
 * of 16 and K of 32, not ATH_P_UNUSED, and not ATH_P_SENSITIVE unless it is
 * the output head, gets a copy in dt (ATH_DTYPE_Q8_0_P16 only, for now)
 * allocated in a and quantized on the threads of pool as GGML's Q8_0
 * (ath_q8_0_quantize); from then on the param views the copy, so the
 * forward pass and the draft head read it. Sensitive gates, routers, norms,
 * convolutions, embeddings and routed experts keep their dtype. Unlike
 * ath_model_prepare this changes results (it is quantization): tools do it
 * on request only (--weights q8_0). Call after ath_model_open and before
 * ath_model_prepare. *n_params and *bytes (either may be NULL) get the
 * params quantized and the bytes of their copies. ATH_ERR_UNSUPPORTED for
 * another dt. */
ath_status ath_model_quantize(ath_model *m, ath_arena *a, ath_pool *pool, ath_dtype dt, uint32_t *n_params,
                              size_t *bytes);

/* Run the draft head's rows d (ath_draft): its cache at their positions, and
 * the guess of the last row if d->logits (step C6). Checks the arguments as
 * ath_model_forward; ATH_ERR_UNSUPPORTED without a draft head. Leaves n_past
 * and n_draft to the caller. */
ath_status ath_model_draft(const ath_model *m, const ath_draft *d, ath_state *s, ath_arena *scratch,
                           ath_pool *pool);

/* Run one batch through the model. Checks the arguments (ATH_ERR_INVALID_ARG,
 * ATH_ERR_TYPE; ATH_ERR_RANGE for a token id outside the vocabulary or a
 * batch that does not fit in the state; ATH_ERR_UNSUPPORTED if the family
 * has no forward pass), calls the family's forward and, on success, advances
 * s->n_past by b->n_tokens. On failure the state is undefined until
 * ath_state_reset. Working memory is allocated in scratch and released
 * before returning; h may be NULL. pool (may be NULL) lends threads to the
 * CPU work; the results are the same, bit for bit, with any number of
 * threads. */
ath_status ath_model_forward(const ath_model *m, const ath_batch *b, ath_state *s, const ath_hooks *h,
                             ath_arena *scratch, ath_pool *pool);

/* ---- text (text.c) ------------------------------------------------------------- */

/* Load the tokenizer of the checkpoint in dir (tokenizer.json) with the
 * family's pre-tokenization. ATH_ERR_UNSUPPORTED if the family has none. */
ath_status ath_model_tokenizer(const ath_model *m, const char *dir, ath_tokenizer *t, ath_arena *a);

/* The family's chat and parse (ath_family), after checking the arguments;
 * ATH_ERR_UNSUPPORTED if the family has none. */
ath_status ath_model_chat(const ath_model *m, const ath_msg *msgs, int32_t n_msgs, const ath_tool_def *tools,
                          int32_t n_tools, uint32_t opts, ath_buf *out);
ath_status ath_model_parse(const ath_model *m, ath_parse_state *st, const char *piece, size_t n,
                           ath_out_event *events, int32_t cap, int32_t *n_events);

/* Families compiled into this binary (Makefile FAMILIES), in order. */
size_t            ath_family_count(void);
const ath_family *ath_family_at(size_t i);

#endif /* ATH_MODEL_H */
