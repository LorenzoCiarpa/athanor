/* family.c: the qwen4 entry of the family registry (step 16). load() parses
 * the config, fills the dimensions and the layer schedule, binds the tensors
 * (weights.c) and declares the per-sequence state. The Makefile lists this
 * family in FAMILIES.
 */
#include "qwen4.h"

#include <string.h>

/* The state one sequence needs (contract, The state of a sequence): per
 * Gated DeltaNet layer the convolution's last inputs and the fp32
 * recurrent state; per attention layer the keys and values of every token
 * (KV), the indexer's key of every token and the compressed key of every
 * group (ROWS: one array each); per n-gram layer the last token ids (IDS,
 * in host memory: the CPU hashes them) and its convolution's last rows; the
 * draft head's layers as attention layers, and its input waiting for the
 * next token (HIDDEN: the main model's branches at the last position). */
static ath_status declare_states(ath_model *m, ath_arena *a, ath_qwen4_model *q)
{
    const ath_qwen4_config *c = &q->c;
    uint32_t n = 2u * (uint32_t)c->n_ple + (q->n_draft ? 3u * (uint32_t)q->n_draft + 1 : 0);
    for (int32_t l = 0; l < c->n_layers; l++)
        n += c->mixer[l] == ATH_QWEN4_ATTENTION ? 3 : 2;
    m->states = ath_arena_alloc(a, (n ? n : 1) * sizeof *m->states, _Alignof(ath_state_spec));
    if (!m->states)
        return ATH_ERR_NOMEM;
    const int64_t kv = (int64_t)c->n_kv_heads * c->head_dim;
    const int64_t conv_dim = 2 * (int64_t)c->lin_k_heads * c->lin_k_dim + (int64_t)c->lin_v_heads * c->lin_v_dim;
    if (c->ix_dim % c->ix_ratio)
        return ATH_ERR_UNSUPPORTED;
    m->n_states = 0;
#define STATE(...) (m->states[m->n_states] = (ath_state_spec){__VA_ARGS__}, (int32_t)m->n_states++)
    for (int32_t l = 0; l < c->n_layers; l++) {
        ath_qwen4_layer *L = &q->layer[l];
        if (L->ple >= 0) {
            ath_qwen4_ple *p = &q->ple[L->ple];
            p->ids_state = STATE(.kind = ATH_STATE_IDS, .layer = l, .fixed = c->ngram - 1);
            p->conv_state = STATE(.kind = ATH_STATE_CONV, .layer = l,
                                  .fixed = (int64_t)(c->ple_conv - 1) * c->ngram * c->hc * c->hidden);
        }
        if (c->mixer[l] == ATH_QWEN4_ATTENTION) {
            /* the attention's cache: no int8 (group 0) until the indexer's
             * gathered rows read it (step 17) */
            L->kv = STATE(.kind = ATH_STATE_KV, .layer = l, .per_token = 2 * kv);
            L->ix_keys = STATE(.kind = ATH_STATE_ROWS, .layer = l, .per_token = c->ix_dim);
            /* one compressed key per group of ix_ratio tokens */
            L->ix_tail = STATE(.kind = ATH_STATE_ROWS, .layer = l, .per_token = c->ix_dim / c->ix_ratio);
        } else {
            L->conv_state = STATE(.kind = ATH_STATE_CONV, .layer = l, .fixed = (int64_t)(c->conv_kernel - 1) * conv_dim);
            L->recurrent = STATE(.kind = ATH_STATE_RECURRENT, .layer = l,
                                 .fixed = (int64_t)c->lin_v_heads * c->lin_k_dim * c->lin_v_dim);
        }
    }
    for (int32_t i = 0; i < q->n_draft; i++) {
        const int32_t l = c->n_layers + i;
        ath_qwen4_layer *L = &q->draft[i];
        L->kv = STATE(.kind = ATH_STATE_KV, .layer = l, .per_token = 2 * kv);
        L->ix_keys = STATE(.kind = ATH_STATE_ROWS, .layer = l, .per_token = c->ix_dim);
        L->ix_tail = STATE(.kind = ATH_STATE_ROWS, .layer = l, .per_token = c->ix_dim / c->ix_ratio);
    }
    q->hid_state = -1;
    if (q->n_draft)
        q->hid_state = STATE(.kind = ATH_STATE_HIDDEN, .layer = c->n_layers, .fixed = (int64_t)c->hc * c->hidden);
#undef STATE
    return ATH_OK;
}

static ath_status load(ath_model *m, ath_arena *a)
{
    ath_qwen4_model *q = ath_arena_zalloc(a, sizeof *q, _Alignof(ath_qwen4_model));
    if (!q)
        return ATH_ERR_NOMEM;
    ath_qwen4_config *c = &q->c;
    ATH_CHECK(ath_qwen4_config_parse(c, a, m->config));
    m->family_data = q;
    m->hidden_size = c->hidden;
    m->vocab_size = c->vocab;
    m->tie_embeddings = c->tie_embeddings;
    m->n_experts = c->n_experts;
    m->n_experts_active = c->n_active;
    m->n_layers = c->n_layers;
    m->draft_width = c->hc * c->hidden;   /* the draft head reads the main model's branches */
    /* the draft head's layers after the main ones, when bound */
    const int32_t nd = c->n_draft > 0 ? c->n_draft : 0, nl = c->n_layers + nd;
    m->layers = ath_arena_alloc(a, (size_t)nl * sizeof *m->layers, _Alignof(ath_layer));
    q->layer = ath_arena_zalloc(a, (size_t)c->n_layers * sizeof *q->layer, _Alignof(ath_qwen4_layer));
    q->draft = ath_arena_zalloc(a, (size_t)(nd ? nd : 1) * sizeof *q->draft, _Alignof(ath_qwen4_layer));
    if (!m->layers || !q->layer || !q->draft)
        return ATH_ERR_NOMEM;
    for (int32_t i = 0; i < nl; i++) {
        const bool draft = i >= c->n_layers;
        m->layers[i] = (ath_layer){.mixer = draft || c->mixer[i] == ATH_QWEN4_ATTENTION ? "sparse_attention"
                                                                                       : "gated_deltanet",
                                   .ffn = "moe", .n_experts = c->n_experts};
        ath_qwen4_layer *L = draft ? &q->draft[i - c->n_layers] : &q->layer[i];
        L->ple = L->kv = L->conv_state = L->recurrent = L->ix_keys = L->ix_tail = -1;
    }
    ATH_CHECK(ath_qwen4_bind(m, a, q));
    m->n_draft_layers = q->n_draft;
    /* a token at position P attends densely while (P + 1) / ratio <= budget / ratio
     * (forward.c, attention): the first sparse position */
    m->graph_until = c->ix_ratio * (c->ix_budget / c->ix_ratio + 1) - 1;
    return declare_states(m, a, q);
}

const ath_family ath_family_qwen4 = {
    .name = "qwen4",
    .match = ath_qwen4_match,
    .load = load,
    .forward = ath_qwen4_forward,
    .draft = ath_qwen4_draft,
    .snap = true,
    .forward_seqs = ath_qwen4_forward_seqs,
    .ws_open = ath_qwen4_ws_open,
    .ws_close = ath_qwen4_ws_close,
    .pretokenize_regex = ath_qwen4_pretokenize_regex,
    .tokenizer_json = "tokenizer-compat/tokenizer.json",
    .pretokenize = ath_qwen4_pretokenize,
    .chat = ath_qwen4_chat,
    .parse = ath_qwen4_parse,
};
