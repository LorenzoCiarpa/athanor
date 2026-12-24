/* qwen4.h: the qwen4 family (Qwen4-35B-A3B, model_type qwen4_moe), step 16,
 * ported from the cpu-only line (step C9). Private to src/models/qwen4/ and
 * its tests.
 *
 * The layers of Qwen3.6-35B-A3B (Gated DeltaNet and full attention, each
 * followed by a MoE) with four more blocks (docs/contract/qwen4-35b-a3b.md):
 * a residual of hc_count branches mixed before every block and fed by its
 * output (hyper-connections), sparse attention (an indexer picks the keys),
 * hashed n-gram embeddings at the input of one layer, and an MTP head (the
 * draft head, step 18). The weights come from the official FP8
 * checkpoint: the routed experts and the n-gram tables in F8_E4M3 with
 * scales, the rest bf16.
 */
#ifndef ATH_MODELS_QWEN4_H
#define ATH_MODELS_QWEN4_H

#include "model/model.h"
#include "ops/ops.h"

typedef enum { ATH_QWEN4_LINEAR, ATH_QWEN4_ATTENTION } ath_qwen4_mixer;

#define ATH_QWEN4_MAX_PLE 4   /* layers with n-gram embeddings at most */

/* Everything the family reads from config.json. Keys come from text_config
 * for qwen4_moe and from the top level for qwen4_moe_text. */
typedef struct {
    const char *prefix;          /* "model.language_model." or "model."          */
    int32_t     n_layers, hidden, vocab;
    double      rms_eps;
    bool        tie_embeddings;
    int32_t     eos;             /* eos_token_id (the first, if a list)          */

    /* the residual of hc branches (hyper-connections) */
    int32_t     hc, hc_rank;

    /* full attention and its indexer */
    int32_t     n_heads, n_kv_heads, head_dim, rope_dim;
    double      rope_theta;
    int32_t     ix_heads, ix_kv_heads, ix_dim, ix_ratio, ix_budget;

    /* Gated DeltaNet */
    int32_t     lin_k_heads, lin_v_heads, lin_k_dim, lin_v_dim, conv_kernel;

    /* MoE */
    int32_t     n_experts, n_active, expert_inter, shared_inter;
    bool        norm_topk;

    /* n-gram embeddings (PLE) */
    int32_t     n_ple, ple_layer[ATH_QWEN4_MAX_PLE];   /* layer indices, from 0 */
    int32_t     ple_dim, ple_conv, ngram, heads_per_ngram, ngram_divisor, ngram_parts;
    int64_t     ngram_base, seed;

    /* the FP8 checkpoint's block of scales (0 for a bf16 checkpoint) */
    int32_t     fp8_block;

    int32_t     n_draft;         /* mtp_num_hidden_layers (the MTP head)          */

    ath_qwen4_mixer *mixer;      /* [n_layers]                                   */
} ath_qwen4_config;

/* A gated residual (hyper-connection): its norm, the low-rank mix and the
 * injection weights (NULL for the final mixer). */
typedef struct {
    const ath_param *norm, *down, *up, *inject;
} ath_qwen4_hc;

/* One FP8 (or bf16) matmul weight: the weight and, in FP8, its scales
 * [rows / block, cols / block] f32 (the next param, ATH_P_SCALE). */
typedef struct {
    const ath_param *w, *scale;
} ath_qwen4_w;

/* The params of a layer, by what the forward pass does with them, and the
 * indices of its state buffers (-1 when it has none). */
typedef struct {
    ath_qwen4_hc hc_attn, hc_mlp;
    /* Gated DeltaNet */
    const ath_param *qkv_proj, *z_proj, *a_proj, *b_proj, *conv, *a_log, *dt_bias, *norm, *out_proj;
    /* full attention */
    const ath_param *q_proj, *k_proj, *v_proj, *o_proj, *q_norm, *k_norm;
    const ath_param *ix_qk, *ix_q_norm, *ix_k_norm;
    /* MoE */
    const ath_param *router, *shared_gate_proj, *shared_up_proj, *shared_down_proj, *shared_gate;
    ath_qwen4_w     *gate_proj, *up_proj, *down_proj;   /* [n_experts] each */
    /* n-gram embeddings (layers in ple_layer only) */
    int32_t          ple;            /* index into ath_qwen4_model.ple, or -1 */
    int32_t          kv, conv_state, recurrent, ix_keys, ix_tail;
} ath_qwen4_layer;

/* The n-gram embeddings of one layer: the tables (one param per shard, read
 * in host memory: ATH_P_HOST), the hash's constants (computed from the
 * config, checked against the checkpoint's buffers) and the projections. */
typedef struct {
    int32_t           layer;
    const ath_param **shards;          /* [ngram_parts], rows of ple_dim / heads */
    const ath_ckpt   *ckpt;            /* the shards' files, for the rows' prefetch */
    int64_t           shard_rows;      /* rows per shard                         */
    const ath_param  *table_scale;     /* FP8: the tables' scale; NULL in bf16   */
    int64_t           mult[8];         /* [ngram]                                */
    int64_t           size[32], offset[32];   /* [(ngram − 1) · heads_per_ngram] */
    const ath_param  *key_proj, *value_proj, *norm_key, *norm_query, *norm_conv, *conv;
    int32_t           ids_state, conv_state;
} ath_qwen4_ple;

typedef struct {
    ath_qwen4_config  c;
    ath_qwen4_layer  *layer;    /* [n_layers]       */
    ath_qwen4_ple     ple[ATH_QWEN4_MAX_PLE];
    const ath_param  *embed, *head;
    ath_qwen4_hc      mixer;    /* the final mix    */
    /* the draft head (contract, The MTP head), when bound: n_draft layers of
     * attention and MoE after two projections, then a mix of its own */
    int32_t           n_draft;
    ath_qwen4_layer  *draft;    /* [c.n_draft]      */
    const ath_param  *d_enorm, *d_fc_e, *d_hnorm, *d_fc_h;
    ath_qwen4_hc      d_mixer;
    int32_t           hid_state;   /* ATH_STATE_HIDDEN, or -1 */
} ath_qwen4_model;

/* config.c */
bool       ath_qwen4_match(const ath_json *config);
ath_status ath_qwen4_config_parse(ath_qwen4_config *c, ath_arena *a, const ath_json *config);

/* weights.c */
ath_status ath_qwen4_bind(ath_model *m, ath_arena *a, ath_qwen4_model *q);

/* text.c */
extern const char ath_qwen4_pretokenize_regex[];
ath_status ath_qwen4_pretokenize(const char *s, size_t n, ath_spans *out);
ath_status ath_qwen4_chat(const ath_msg *msgs, int32_t n, const ath_tool_def *tools, int32_t n_tools, uint32_t opts,
                          ath_buf *b);
ath_status ath_qwen4_parse(ath_parse_state *st, const char *piece, size_t n, ath_out_event *events, int32_t cap,
                           int32_t *n_events);

/* forward.c */
ath_status ath_qwen4_forward(const ath_model *m, const ath_batch *b, ath_state *s, const ath_hooks *h,
                             ath_arena *scratch, const ath_exec *x);
ath_status ath_qwen4_draft(const ath_model *m, const ath_draft *d, ath_state *s, ath_arena *scratch,
                           const ath_exec *x);
ath_status ath_qwen4_forward_seqs(const ath_model *m, const ath_batch *b, ath_state *const *states,
                                  ath_arena *scratch, const ath_exec *x);
/* The working state of passes on a GPU (ath_family.ws_open, step 17): the
 * pinned memory and the jobs through which the CPU gathers the n-gram rows
 * inside the device's stream. */
ath_status ath_qwen4_ws_open(const ath_model *m, const ath_device *d, ath_arena *a, void **ws);
void       ath_qwen4_ws_close(void *ws);

#endif /* ATH_MODELS_QWEN4_H */
