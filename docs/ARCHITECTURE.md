# Architecture

athanor is organized in layers. Each layer may depend only on the layers below it. Only one layer, `src/models/`, knows anything about a specific model family; everything above it talks to models through a narrow contract.

## Scope: engine versus harness

athanor is an engine plus a server, not an agent harness (decided 2026-11-24, CHANGE-001). It owns everything that depends on the model or on the computation: weights, memory placement, KV and recurrent state (including on disk), prompt rendering, tool-call formatting and parsing, and the OpenAI- and Anthropic-compatible APIs. It never executes tools, runs an agent loop, keeps long-term memory, compacts conversations or ships a UI. Any harness (Claude Code, OpenCode, Codex CLI, a custom one) connects through the API. AGENTS.md, invariant 10.

| Function | Layer | In athanor |
| --- | --- | --- |
| VRAM/RAM/disk placement; KV and recurrent state; on-disk prefix snapshots | engine (`src/infer`) | yes |
| Prompt rendering, tool definitions in the template | family (`text.c`) | yes |
| Parsing text, thinking and tool calls from output | family (`text.c`) | yes |
| OpenAI/Anthropic APIs, streaming, tool-call conversion | server (`src/net`) | yes |
| Tool execution, agent loop, permissions | harness | no |
| Long-term memory, knowledge base, context compaction | harness | no |
| Desktop app, GUI | product | no |

Tool calling is model-specific: how tool definitions enter the prompt and how a tool call, or a thinking block, looks in the output is fixed by the model's chat template. So rendering and parsing belong to the family, and converting the parsed events into API formats belongs to `src/net`.

## Layers

| Layer | Directory | Knows about families? | Role |
| --- | --- | --- | --- |
| Tool | `tools/` | no | the single `athanor` binary and its subcommands |
| Pipelines | `src/infer`, `src/quant`, `src/ablit`, `src/train`, `src/net` | no | the four stages and the HTTP server |
| Contract | `src/model/` | no | `model.h`: the interface every family implements; the static registry |
| Families | `src/models/<family>/` | **yes** | config parsing, tensor naming, forward/backward composition, text handling |
| Ops | `src/ops/` | no | numeric operators, each with a CPU reference and a GPU kernel |
| Text | `src/text/` | no | generic BPE engine and Unicode tables |
| Backend | `src/backend/` | no | CPU and GPU (CUDA and HIP from one source) runtime |
| Core | `src/core/` | no | arenas, tensors, files, JSON, safetensors, threads |

Dependency direction: `tools → pipelines → contract → families → ops/text → backend → core`.

## The contract

`src/model/model.h` is the most important file in the project. Pipelines see a model only through it. This is the header as of step 5 (comments shortened); members marked *later* join it when their first user lands.

```c
typedef enum {
    ATH_ROLE_EMBED, ATH_ROLE_LM_HEAD, ATH_ROLE_NORM,
    ATH_ROLE_MIX_IN, ATH_ROLE_MIX_OUT,        /* token-mixing block: attention or linear attention */
    ATH_ROLE_MLP_IN, ATH_ROLE_MLP_OUT,        /* dense MLP and shared expert                       */
    ATH_ROLE_ROUTER, ATH_ROLE_EXPERT_IN, ATH_ROLE_EXPERT_OUT,
    ATH_ROLE_CONV, ATH_ROLE_GATE, ATH_ROLE_OTHER,
    ATH_ROLE_COUNT
} ath_role;

#define ATH_P_WRITES_RESIDUAL 1u   /* abliteration projects the direction out of these */
#define ATH_P_SENSITIVE       2u   /* quantization keeps these at higher precision by default */
#define ATH_P_SHARED_EXPERT   4u
#define ATH_P_UNUSED          8u   /* present in the checkpoint, unused by the text path (e.g. vision encoder) */

typedef struct {
    ath_tensor t;          /* contiguous view of checkpoint memory (one expert of a fused tensor is a slice) */
    ath_role   role;
    int32_t    layer;      /* -1 for global tensors */
    int32_t    expert;     /* -1 if not an expert   */
    uint32_t   flags;
    const char *name;      /* original checkpoint name */
} ath_param;

typedef struct { const char *mixer, *ffn; int32_t n_experts; } ath_layer;   /* schedule, labels for people */
typedef struct { const char *prefix, *reason; uint32_t n_tensors; uint64_t bytes; } ath_ignored;  /* ATH_P_UNUSED params */

/* per-sequence state (step 4): sizes in elements; KV and CONV hold activations
 * (the state's activation dtype), RECURRENT is always fp32 */
typedef enum { ATH_STATE_KV, ATH_STATE_CONV, ATH_STATE_RECURRENT,
               ATH_STATE_HIDDEN,   /* the draft head's input waiting for the next token (step C6) */
               ATH_STATE_IDS,      /* the last token ids a layer reads, int32 (Qwen4's n-grams, C9) */
               ATH_STATE_KIND_COUNT } ath_state_kind;
typedef struct {
    ath_state_kind kind;
    int32_t        layer;
    int64_t        fixed;       /* CONV, RECURRENT        */
    int64_t        per_token;   /* KV: keys and values    */
} ath_state_spec;

typedef struct {
    const ath_family *family;
    const ath_json   *config;
    const char       *dir;                     /* the checkpoint's directory (step C11) */
    ath_safetensors   ckpt;                    /* params view its memory               */
    ath_file          cache;                   /* weights prepare repacked, in a file beside
                                                * the checkpoint, mapped (step C11)      */
    ath_param        *params;   uint32_t n_params;   /* forward order                  */
    ath_layer        *layers;   int32_t  n_layers;   /* [n_layers + n_draft_layers]   */
    int32_t           n_draft_layers;          /* the draft head's, after the main ones (C6) */
    ath_ignored      *ignored;  uint32_t n_ignored;  /* tensors left unbound on purpose */
    uint32_t          n_bound;
    int32_t           hidden_size, vocab_size;
    bool              tie_embeddings;          /* EMBED is also the output projection   */
    int32_t           n_experts, n_experts_active;
    ath_state_spec   *states;   uint32_t n_states;   /* per-sequence state, layer order */
    void             *family_data;             /* family-private, opaque to pipelines   */
} ath_model;

typedef struct { ath_dtype act; int32_t capacity, n_past, n_draft; void **buf; } ath_state;   /* one sequence */
typedef struct {
    const int32_t *tokens; int32_t n_tokens; ath_tensor *logits;
    ath_tensor *hidden;   /* NULL, or every token's output after the final norm (step C6) */
    void *const *steps;   /* NULL, or room per CONV and RECURRENT buffer: the state after each token (C7) */
} ath_batch;
typedef struct {          /* rows for the draft head (multi-token prediction, step C6) */
    const int32_t *tokens; const ath_tensor *hidden; int32_t n_tokens, pos0;
    ath_tensor *logits;   /* NULL, or the guess's logits of the last row */
    int32_t head_rows; const int32_t *extra; int32_t n_extra;   /* the guess over part of the vocabulary */
    ath_tensor *hidden_out;   /* NULL, or the last row after the head's norm: a guess further on (C7) */
} ath_draft;
typedef enum { ATH_PROF_MATMUL, ATH_PROF_HEAD, ATH_PROF_ATTENTION, ATH_PROF_RECURRENCE, ATH_PROF_CONV,
               ATH_PROF_NORM, ATH_PROF_ELEMENTWISE, ATH_PROF_KINDS } ath_prof_kind;   /* step C4 */
typedef struct { double seconds[ATH_PROF_KINDS], total; int64_t calls, tokens; } ath_profile;
typedef struct {
    void (*on_residual)(void *u, int32_t layer, const ath_tensor *x);   /* stream entering a layer */
    /* later (phase 2): on_matmul_in */
    void *u;
    ath_profile *profile;   /* time per kind of op (step C4, the cpu-only line) */
} ath_hooks;

/* text (step 5) */
typedef struct { const char *name, *description, *json_schema; } ath_tool_def;     /* schema: raw JSON */
typedef struct { const char *id, *name, *arguments; } ath_tool_call;               /* arguments: raw JSON object */
typedef enum { ATH_MSG_SYSTEM, ATH_MSG_USER, ATH_MSG_ASSISTANT, ATH_MSG_TOOL } ath_msg_role;
typedef struct {
    ath_msg_role role;
    const char *content, *reasoning;                 /* reasoning: thinking given apart, or NULL */
    const ath_tool_call *tool_calls; int32_t n_tool_calls;   /* assistant */
    const char *tool_call_id;                        /* tool */
} ath_msg;
#define ATH_CHAT_GENERATE 1u   /* end with the assistant's header */
#define ATH_CHAT_THINKING 2u
typedef enum {
    ATH_OUT_TEXT, ATH_OUT_THINKING,
    ATH_OUT_TOOL_CALL_BEGIN, ATH_OUT_TOOL_CALL_ARGS, ATH_OUT_TOOL_CALL_END
} ath_out_kind;
typedef struct { ath_out_kind kind; const char *data; size_t len; const char *tool_name; } ath_out_event;
typedef struct {
    uint32_t opts; const ath_tool_def *tools; int32_t n_tools;   /* set by the caller */
    ath_arena *a;                                                 /* parser memory, event bytes */
    void *priv;                                                   /* the family's state */
} ath_parse_state;

struct ath_family {
    const char  *name;
    bool        (*match)  (const ath_json *config);
    ath_status  (*load)   (ath_model *m, ath_arena *a);      /* reads m->config, m->ckpt */
    ath_status  (*forward)(const ath_model *m, const ath_batch *b, ath_state *s,
                           const ath_hooks *h, ath_arena *scratch, ath_pool *pool);
    ath_status  (*prepare)(ath_model *m, ath_arena *a, ath_pool *pool);   /* optional (step C4) */
    ath_status  (*draft)(const ath_model *m, const ath_draft *d, ath_state *s,   /* optional (step C6) */
                         ath_arena *scratch, ath_pool *pool);
    const char  *pretokenize_regex;                          /* the tokenizer.json Split regex it implements */
    ath_status  (*pretokenize)(const char *text, size_t n, ath_spans *out);
    ath_status  (*chat) (const ath_msg *msgs, int32_t n_msgs, const ath_tool_def *tools, int32_t n_tools,
                         uint32_t opts, ath_buf *out);
    ath_status  (*parse)(ath_parse_state *st, const char *piece, size_t n,   /* piece NULL: end of output */
                         ath_out_event *events, int32_t cap, int32_t *n_events);
    /* later: backward (phase 4) */
};

ath_status ath_model_open(ath_model *m, ath_arena *a, const char *dir);
ath_status ath_model_prepare(ath_model *m, ath_arena *a, ath_pool *pool);   /* step C4 */
ath_status ath_model_quantize(ath_model *m, ath_arena *a, ath_pool *pool, ath_dtype dt,
                              uint32_t *n_params, size_t *bytes);   /* step C11, before prepare */
void       ath_model_close(ath_model *m);
ath_status ath_state_bytes(const ath_model *m, ath_dtype act, int32_t capacity, size_t *bytes);
ath_status ath_state_init(ath_state *s, const ath_model *m, ath_dtype act, int32_t capacity, ath_arena *a);
void       ath_state_reset(ath_state *s, const ath_model *m);
ath_status ath_state_copy(ath_state *dst, const ath_state *src, const ath_model *m);
ath_status ath_model_forward(const ath_model *m, const ath_batch *b, ath_state *s,
                             const ath_hooks *h, ath_arena *scratch, ath_pool *pool);
ath_status ath_model_draft(const ath_model *m, const ath_draft *d, ath_state *s,   /* step C6 */
                           ath_arena *scratch, ath_pool *pool);
ath_status ath_model_tokenizer(const ath_model *m, const char *dir, ath_tokenizer *t, ath_arena *a);
ath_status ath_model_chat(const ath_model *m, const ath_msg *msgs, int32_t n_msgs,
                          const ath_tool_def *tools, int32_t n_tools, uint32_t opts, ath_buf *out);
ath_status ath_model_parse(const ath_model *m, ath_parse_state *st, const char *piece, size_t n,
                           ath_out_event *events, int32_t cap, int32_t *n_events);
```

Members still to come, as designed:

```c
typedef struct {
    void (*on_residual) (void *u, int32_t layer, const ath_tensor *x);             /* abliteration capture (step 4) */
    void (*on_matmul_in)(void *u, const ath_param *w, const ath_tensor *x);        /* quant calibration (phase 2)   */
    void *u;
} ath_hooks;

    ath_status   (*backward)   (ath_model *m, ath_batch *b, ath_grads *g);     /* NULL until phase 4 */
```

`load` takes the open checkpoint (`ath_safetensors`) rather than the `ath_weights` abstraction of the first design: there is one weight source until the `.ath` container lands in phase 2, which will introduce the abstraction with its second user.

Since CHANGE-001 (2026-11-24) every checkpoint tensor is a param. Tensors the text path does not use, the vision encoder of a vision-language checkpoint and the MTP head of a config without `mtp_num_hidden_layers` (on the `cpu-only` line since step C6, as on `main` since step 13, the MTP head of a config that has it is the draft head: params flagged `ATH_P_DRAFT`, layers from `n_layers` on), are bound as whole-tensor params flagged `ATH_P_UNUSED` (role other, layer −1, after all the other params), and each belongs to an ignored group that the family declares with a prefix and a reason. Pipelines on the text path skip them; an export (quantized container, abliterated checkpoint) copies them unchanged, so the result keeps its vision encoder.

Step 4 departs from the first design of the state in three places. A spec counts elements, not bytes, because the element type depends on the activation dtype the state is created with (bf16, as the reference runs, or f32 for an exact forward pass); the kind fixes the rest (KV and conv state hold activations, the recurrent state is fp32). `forward` takes the model as `const` and a scratch arena for its working tensors, which the contract releases after every call. A batch is one sequence; batches of several sequences arrive with the engine (step 8). Since task 4.7, `forward` also takes the caller's thread pool (`ath_pool`, `src/core/threads.h`; NULL runs on the calling thread). It is passed explicitly because the code has no globals. The CPU matmuls spread over it with the same bits as on one thread, and since step C1 (the `cpu-only` line, `docs/PLAN.md` §11) attention and the Gated DeltaNet recurrence as well.

### Text

The text members joined the contract in step 5, as CHANGE-001 (2026-11-24) specified them, with the details step 5 settled. `ath_spans` and `ath_tokenizer` are the generic byte-level BPE engine of `src/text/bpe.h`; `ath_buf` is a growable buffer in an arena (`src/core/buf.h`).

- `pretokenize` splits text into the pieces BPE merges within: the family's tokenizer regex, written by hand. `pretokenize_regex` is that regex as `tokenizer.json` writes it; `ath_model_tokenizer` loads the tokenizer with the family's split and refuses a file whose regex differs.
- `chat` renders a conversation, with the tool definitions and the thinking switch, into the exact prompt text of the model's chat template, and fails (`ATH_ERR_INVALID_ARG`) where the template raises an error. Tool definitions and arguments are raw JSON; the family serializes them as the template does.
- `parse` turns the decoded output, piece by piece as it streams, into events: text, thinking, and tool calls (name, then argument bytes that form one JSON object, then end). Markup split across pieces is held back until it is complete; malformed markup comes out as text; a NULL piece ends the output and decides what was held back. The caller zeroes an `ath_parse_state`, sets the prompt's options, its tools (their schemas type the arguments) and an arena; the family keeps its state behind `priv`. Event bytes are valid until the next call.
- `ath_state_copy` copies a sequence's state. A pipeline keeps a copy where a conversation will come back to, because a recurrent state cannot be rolled back: `athanor chat` keeps one at the end of each prompt's last message, since the template renders a past assistant turn differently from the prompt that produced it.

### State and the forward pass

A model lists the state one sequence needs as specs: for Qwen3.5, a KV cache per attention layer and a conv state plus a recurrent state per Gated DeltaNet layer. `ath_state_init` allocates one buffer per spec in host memory and `ath_state_reset` starts a new sequence; a pipeline never needs to know which layer types produced the specs. `ath_model_forward` is the only way into a family's `forward`: it checks the batch (token ids in the vocabulary, room in the state, logits f32 `[n_tokens, vocab]` or `[1, vocab]`), runs the family's forward at positions `n_past …`, releases the scratch memory and advances `n_past`. Prefill, a prompt in pieces and decode take the same path, and give the same logits and state bit for bit (`tests/test_forward.c`). `on_residual` sees the residual stream entering every layer and the final norm; abliteration will capture it, and the forward tests compare it with the reference. `profile` (step C4) collects the time of each kind of op, for `athanor bench --profile`; the kinds name ops, not models. `ath_model_prepare` (step C4, the family's optional `prepare`) gets a loaded model ready for fast forward passes on this machine: Qwen3.5 packs its matmul weights for the CPU's vector paths (`ath_mm_weight`, `src/ops/ops.h`) and releases the checkpoint's pages of them. It never changes a result; tools that run the model call it after `ath_model_open`, tools that only read it (`inspect`) do not, so opening a model stays a mapping of the file.

### The draft head (step C6 on the `cpu-only` line)

As step 13 did on `main`, the contract carries a draft head for speculative decoding: a family whose checkpoint has one (Qwen3.5's multi-token prediction head) binds its params flagged `ATH_P_DRAFT`, with layer indices after the main ones (`n_draft_layers`), declares its state (its layers' KV caches and `ATH_STATE_HIDDEN`, its input waiting for the next token) and implements `draft`. A batch can ask for every token's output after the final norm (`ath_batch.hidden`), the draft head's input. Since step C10 the hidden rows are `ath_model.draft_width` wide: `hidden_size` for Qwen3.5, the four branches before the final mix (4 × 2048) for Qwen4, whose MTP head reads them; the registry sets `hidden_size` when a family leaves it 0. `ath_model_draft` runs the head's rows: position p's output and the token after it give a guess at the token after that. The guess decides how many tokens a pass of the main model keeps, never which (`src/infer/spec.h`), so its arithmetic is the family's choice; on the CPU line it can score part of the vocabulary (`head_rows` and `extra`). The speculative decoder is a pipeline over the contract (`src/infer/spec.c`): it knows no family. Since step C7 a pass can leave its fixed-size states after each of its tokens (`ath_batch.steps`; since step C10 also its token ids, `ATH_STATE_IDS`), so the decoder keeps the first tokens of a pass without running them again, and the head's rows can lie past `n_past`, fed with its own output (`ath_draft.hidden_out`): chains of guesses verified in one pass.

### Quantized checkpoints (step C9 on the `cpu-only` line)

A family may bind a checkpoint's quantized weights as they are, each followed by its scales as a param flagged `ATH_P_SCALE` (role other): Qwen4's official FP8 checkpoint stores its routed experts in F8_E4M3 with one f32 scale per block of 128 × 128. The ops take the weight and its scales (`ath_matmul_fp8_*`) and dequantize as the reference's loader does. Such weights are read where they lie, in the checkpoint's mapping: the family's `prepare` maps their pages at once (`ath_safetensors_populate`), so a forward pass does not fault them in one by one. A state buffer of token ids (`ATH_STATE_IDS`, int32) serves layers that read the last tokens of the sequence (Qwen4's n-gram embeddings).

Since step C11 a family's `prepare` may repack such weights into a file beside the checkpoint (`ath_model.cache`, closed with the model): Qwen4 writes its experts in panels, the layout of its kernel, to `athanor-experts-p16.bin` the first time (33 GB), with the checkpoint's identity (`ath_safetensors_stamp`) and the layout's version in a header, and maps it from then on. A mapped file is page cache the kernel can drop and read again; a copy in the process's memory could only go to swap, and on a 64 GB machine the copy of 32 GB did not fit beside the checkpoint's pages. Weights a token reads a few rows of (the n-gram tables, 20 GB) stay in the checkpoint and are asked for before they are read (`ath_safetensors_prefetch`).

### Dense weights in Q8_0 (step C11 on the `cpu-only` line)

`ath_model_quantize` (`src/model/quantize.c`) replaces the dense matmul weights of an open model with Q8_0 copies (`ATH_DTYPE_Q8_0_P16`: GGML's Q8_0 in panels of 16 rows, the layout of the CPU's vector paths), chosen by role and flag only: the mixers, the dense MLP or shared expert, gate matmuls and the output head; a param flagged `ATH_P_SENSITIVE` keeps its dtype unless it is the output head. Unlike `prepare` it changes results, so tools do it on request (`--weights q8_0`), before `prepare`. The ops take Q8_0 weights wherever they take bf16 ones (`ath_matmul_*`), with their own order of the dot product (`src/ops/matmul_q8.c`).

### Loading and the coverage rule

`ath_model_open(dir)` parses `config.json`, asks each compiled-in family whether it `match`es, maps the checkpoint, and calls the family's `load`. Then it checks, independently of the family, that every checkpoint tensor is viewed by at least one param, that the tensors of each ignored group are viewed by `ATH_P_UNUSED` params only and belong to no other group, that every `ATH_P_UNUSED` param views a tensor of some group, and that every param is a contiguous view inside the tensor it names. A tensor nobody accounts for fails the load (`ATH_ERR_FORMAT`): a checkpoint that is not what the family thinks it is must not run, and no tensor is ignored silently. Families report missing tensors (`ATH_ERR_NOT_FOUND`) and shapes or dtypes that do not follow from the config (`ATH_ERR_FORMAT`). `athanor inspect <dir> --roles` prints the result.

The family list is compiled in from the Makefile: `FAMILIES=qwen35` generates `build/gen/families.h` with one `ATH_FAMILY(qwen35)` line, and each family defines `const ath_family ath_family_<name>`. `registry.c` names no family.

### How each pipeline uses it

| Pipeline | Uses |
| --- | --- |
| infer | `states` (the state specs) to allocate KV, recurrent and conv state without knowing the block types; `ath_model_forward`; params with `layer` and `expert` to place MoE experts across tiers |
| quant | params by `role` and `flags` to choose formats; `on_matmul_in` to collect activation statistics for importance-weighted RTN, GPTQ and AWQ; `ATH_P_UNUSED` params copied unchanged into the container |
| ablit | `on_residual` to capture activations; every param with `ATH_P_WRITES_RESIDUAL` is orthogonalized; `ATH_P_UNUSED` params exported unchanged |
| train | `backward`; LoRA targets by `role`; hot/cold blocks by `layer`; `ATH_P_UNUSED` params frozen and never loaded |
| net | `chat` with the request's tool definitions to render the prompt; `parse` to turn the output into text, thinking and tool-call events, which `api.c` converts to OpenAI and Anthropic formats |
| `athanor chat` (step 5) | `ath_model_tokenizer`, `ath_model_chat`, `ath_model_forward`, `ath_sample_ref`, `ath_model_parse`; `ath_state_copy` to resume a conversation |

## Common versus family-specific

| Common (written once) | Family-specific (`src/models/<family>/`) |
| --- | --- |
| core, backend, all ops (kernels parameterized by shape and format) | `config.c`: `config.json` → dimensions and layer schedule |
| BPE engine and Unicode tables | `weights.c`: checkpoint names → params with roles and flags |
| inference engine: states, scheduler, sampling, MoE tiering, speculative decoding | `forward.c` and later `backward.c`: composition of ops per block |
| quantization formats, algorithms, recipes driven by roles | `text.c`: pre-tokenization split, chat template with tool definitions and thinking switch, output parser (thinking blocks, tool calls): tool rendering and output parsing are family-specific |
| abliteration driven by hooks and flags | default quantization recipe (which tensors are sensitive) |
| training: optimizers, LoRA, hot/cold layout, planner, data | optional fused kernels in `fused.cu`, admitted only with a benchmark |
| server (API formats: conversion of output events to OpenAI `tool_calls` and Anthropic `tool_use`), tools, test harness | golden test configuration |

## Adding models

| Case | Example | What you add | What changes in common code |
| --- | --- | --- | --- |
| New size | Qwen3.5-27B | golden test only | nothing |
| New version, same blocks | Qwen3.6-35B-A3B | possibly name or flag handling in `config.c`, `weights.c` | nothing |
| New version, new blocks | Qwen3.8-Flash-Next | new ops (sparse attention, 4-branch gated residual, n-gram table) and an updated forward | `src/ops/` by addition; maybe a new state kind |
| New family | a family with MLA or sliding-window attention | `src/models/<family>/` plus missing ops | `src/ops/` by addition; `src/text/` only if the tokenizer is not byte-level BPE |
| New weight format | a new FP4 variant | format, matmul kernels, algorithm | `src/quant/`, `src/ops/matmul` |
| New hardware | Apple Metal | backend and op ports | `src/backend/`, `src/ops/` |

Common code grows only by addition. Pipelines never change to accommodate a family; if they would, the contract is missing a concept.

## Directory tree

```
athanor/
├── Makefile                     targets: cpu (default), cuda, hip, test, clean; FAMILIES=qwen35
├── include/athanor.h            public C API
├── src/
│   ├── core/      base.c arena.c buf.c tensor.c file.c json.c safetensors.c threads.c rng.c (each with its .h)
│   ├── backend/   backend.h compat.h cpu.c gpu.cu
│   ├── ops/       ops.h, check.h (private); per op a .c reference and a .cu kernel:
│   │              embed matmul norm rope act attn conv gdn (step 3), sample (step 5), moe quant;
│   │              on the cpu-only line also matmul_q8.c and q8_0.h (private; step C11)
│   ├── text/      bpe.c unicode.c, unicode_tables.h (generated, committed)
│   ├── model/     model.h registry.c state.c text.c quantize.c (step C11, cpu-only line)
│   ├── models/
│   │   └── qwen35/  qwen35.h family.c config.c weights.c forward.c text.c [backward.c] [fused.cu]
│   ├── infer/     engine.c state.c sched.c tier.c spec.c
│   ├── quant/     formats.c rtn.c gptq.c awq.c recipe.c container.c gguf.c eval.c
│   ├── ablit/     capture.c direction.c edit.c search.c eval.c
│   ├── train/     loop.c optim.c lora.c hotcold.c data.c planner.c ckpt.c
│   └── net/       http.c api.c
├── tools/         athanor.c (dispatch), one file per subcommand (inspect.c, chat.c, ...), dev/ (development helpers)
├── tests/         test.h (runner) util.h tiny.h test_core.c test_model.c test_ops.c test_golden.c test_forward.c
│                  test_text.c ...; golden/ (dump.py, text.py, requirements.txt; data/ generated, not committed)
└── docs/          ARCHITECTURE.md PLAN.md STATUS.md status_extended.md MODELS.md BENCHMARKS.md
                   CHANGE-*.md (specification changes, applied as recorded in STATUS.md)
                   contract/ program/ proposals/ results/
```

## What athanor writes itself instead of using libraries

| Usually a library | In athanor |
| --- | --- |
| JSON | read-only parser into an arena |
| safetensors, GGUF | direct readers; both are a header plus offsets |
| tokenizer regex | a hand-written split function per family; Unicode category and normalization tables generated once into `src/text/unicode_tables.h` |
| chat template engine (Jinja) | the family's template rendered by hand in C, compared byte for byte with the reference's rendering |
| HTTP server with streaming | minimal HTTP/1.1 with server-sent events over POSIX sockets, localhost only |
| thread pool, async I/O | pthreads and `pread`; io_uring through raw syscalls later |
| test framework | a minimal C runner |
| dense GEMM | cuBLASLt / hipBLASLt behind `ops/matmul` (part of the toolkits); own kernels for GEMV, quantized formats and fused ops |

## Rules that keep the codebase small

1. Families are selected at compile time (`make FAMILIES=qwen35`) and registered in a static table; no plugins.
2. No op without its CPU reference and test.
3. Fused kernels live in the family folder, need a benchmark that shows the gain, and keep the op composition as fallback and reference.
4. No model names outside `src/models/`.
5. A pipeline that needs new information extends the contract, never works around it.
