/* mistral5.h: the mistral5 family (Mistral 5 Nano, "NemoChonk 95B A7B"),
 * step 19. Private to src/models/mistral5/ and its tests.
 *
 * A checkpoint in Mistral's own layout (params.json, consolidated-*
 * shards, tekken.json). Blocks of a mixer and at most one FFN over a
 * residual of three streams: 32 of the 40 mixers are Gated DeltaProduct
 * (Gated DeltaNet with three updates per token), 8 are sparse attention with
 * one KV head and no positions; 28 FFNs are a MoE of 512 experts in a latent
 * space, 4 are dense. docs/contract/mistral5-nano.md has the math.
 */
#ifndef ATH_MODELS_MISTRAL5_H
#define ATH_MODELS_MISTRAL5_H

#include "model/model.h"
#include "ops/ops.h"

#define ATH_M5_STREAMS 3   /* streams of the wide residual */

typedef enum { ATH_M5_GDP, ATH_M5_ATTENTION } ath_m5_mixer;
typedef enum { ATH_M5_NO_FFN, ATH_M5_DENSE, ATH_M5_MOE } ath_m5_ffn;

/* A block of hybrid_layer_pattern: a mixer and the FFN right after it. The
 * names of its tensors keep the pattern's indices: mixer_at for the mixer
 * and for a MoE, ffn_at for a dense FFN. */
typedef struct {
    ath_m5_mixer mixer;
    ath_m5_ffn   ffn;
    int32_t      mixer_at, ffn_at;
} ath_m5_block;

/* Everything the family reads from params.json. */
typedef struct {
    int32_t hidden, vocab, dense_inter;
    double  norm_eps, act_clamp;          /* squared_relu_tanh_clamp_scale       */
    double  max_forget;                   /* of the wide residual's retention    */

    /* attention and its indexer */
    int32_t n_heads, head_dim;
    int32_t ix_heads, ix_dim, ix_topk;
    double  ix_eps;

    /* Gated DeltaProduct */
    int32_t gdp_heads, gdp_k_dim, gdp_v_dim, gdp_conv, gdp_steps;   /* steps: updates per token */

    /* MoE */
    int32_t n_experts, n_active, expert_inter, latent;
    double  routed_scale;

    bool          has_draft;              /* params.json describes a draft head  */
    int32_t       qblock;                 /* columns per scale (FP8 and MXFP4)   */
    int32_t       n_blocks;
    ath_m5_block *block;                  /* [n_blocks]                          */
} ath_m5_config;

/* A matmul weight: bf16, with its scales if it runs in MXFP8 (one per row
 * and qblock columns; qs NULL: plain bf16), or MXFP4 with its scale bytes. */
typedef struct {
    const ath_param *w, *qs;
} ath_m5_w;

/* A read or a write of the wide residual: logits per stream. */
typedef struct {
    const ath_param *read, *write, *retention;
} ath_m5_conn;

/* The params of a block, by what the forward pass does with them, and the
 * indices of its state buffers (-1 when it has none). */
typedef struct {
    ath_m5_conn      mix_conn, ffn_conn;
    const ath_param *mix_norm, *ffn_norm;
    /* Gated DeltaProduct */
    const ath_param *gq, *gk, *gv, *g_gate, *g_out, *g_decay, *g_beta;
    const ath_param *q_conv, *k_conv, *v_conv, *a_log, *dt_bias, *o_norm;
    /* sparse attention */
    ath_m5_w         q, k, v, o, ix_q;
    const ath_param *ix_k, *ix_w, *ix_q_norm, *ix_q_bias, *ix_k_norm, *ix_k_bias;
    /* dense FFN or shared expert */
    ath_m5_w         w1, w2;
    /* MoE */
    const ath_param *moe_read, *moe_norm, *router, *router_bias, *down, *up, *latent_norm;
    ath_m5_w        *ex_w1, *ex_w2;   /* [n_experts] each */
    int32_t          kv, ix_keys, conv_state, recurrent;
    bool             kv_plain;        /* keys and values cached as they are, not in FP8 */
} ath_m5_layer;

typedef struct {
    ath_m5_config    c;
    ath_m5_layer    *layer;   /* [n_blocks] */
    const ath_param *embed, *head, *final_read, *final_norm;
    /* The draft head (multi-token prediction), when the checkpoint has it:
     * x = linear([norm_e(embed(t + 1)), norm_h(h_t)]), h the final norm's
     * output, an attention block with a MoE on an ordinary residual, the
     * routed experts fed from before the attention; norm, the main head */
    int32_t          n_draft;   /* 0 or 1 */
    ath_m5_layer     draft;
    ath_m5_w         d_linear;
    const ath_param *d_enorm, *d_hnorm, *d_norm;
    int32_t          d_hidden;  /* state: its input waiting for the next token */
} ath_m5_model;

/* config.c */
bool       ath_m5_match(const ath_json *config);
ath_status ath_m5_config_parse(ath_m5_config *c, ath_arena *a, const ath_json *config);

/* weights.c */
ath_status ath_m5_bind(ath_model *m, ath_arena *a, ath_m5_model *q);

/* forward.c */
ath_status ath_m5_forward(const ath_model *m, const ath_batch *b, ath_state *s, const ath_hooks *h, ath_arena *scratch,
                          const ath_exec *x);
ath_status ath_m5_forward_seqs(const ath_model *m, const ath_batch *b, ath_state *const *states, ath_arena *scratch,
                               const ath_exec *x);
ath_status ath_m5_draft(const ath_model *m, const ath_draft *d, ath_state *s, ath_arena *scratch, const ath_exec *x);

/* text.c */
extern const char ath_m5_pretokenize_regex[];
ath_status ath_m5_pretokenize(const char *s, size_t n, ath_spans *out);
ath_status ath_m5_chat(const ath_msg *msgs, int32_t n, const ath_tool_def *tools, int32_t n_tools, uint32_t opts,
                       ath_buf *b);
ath_status ath_m5_parse(ath_parse_state *st, const char *piece, size_t n, ath_out_event *events, int32_t cap,
                        int32_t *n_events);

#endif /* ATH_MODELS_MISTRAL5_H */
