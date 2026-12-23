/* family.c: the mistral5 entry of the family registry (step 19). load()
 * parses params.json, fills the dimensions and the layer schedule, binds the
 * tensors (weights.c) and declares the per-sequence state. A layer of the
 * contract is a block: a mixer and its FFN.
 */
#include "mistral5.h"

/* The state one sequence needs (contract, The state of a sequence): per GDP
 * block the convolution's last inputs and the f32 recurrent state; per
 * attention block the keys and values of every token and the indexer's key. */
static ath_status declare_states(ath_model *m, ath_arena *a, ath_m5_model *q)
{
    const ath_m5_config *c = &q->c;
    m->states = ath_arena_alloc(a, (2 * (size_t)c->n_blocks + 3) * sizeof *m->states, _Alignof(ath_state_spec));
    if (!m->states)
        return ATH_ERR_NOMEM;
    const int64_t conv = c->gdp_heads * ((int64_t)c->gdp_k_dim * (1 + c->gdp_steps) + (int64_t)c->gdp_v_dim * c->gdp_steps);
    m->n_states = 0;
#define STATE(...) (m->states[m->n_states] = (ath_state_spec){__VA_ARGS__}, (int32_t)m->n_states++)
    for (int32_t l = 0; l < c->n_blocks; l++) {
        ath_m5_layer *L = &q->layer[l];
        L->kv = L->ix_keys = L->conv_state = L->recurrent = -1;
        if (c->block[l].mixer == ATH_M5_ATTENTION) {
            L->kv = STATE(.kind = ATH_STATE_KV, .layer = l, .per_token = 2 * (int64_t)c->head_dim);
            L->ix_keys = STATE(.kind = ATH_STATE_ROWS, .layer = l, .per_token = c->ix_dim);
        } else {
            L->conv_state = STATE(.kind = ATH_STATE_CONV, .layer = l, .fixed = (c->gdp_conv - 1) * conv);
            L->recurrent = STATE(.kind = ATH_STATE_RECURRENT, .layer = l,
                                 .fixed = (int64_t)c->gdp_heads * c->gdp_k_dim * c->gdp_v_dim);
        }
    }
    if (q->n_draft) {   /* the head's own caches, and its input (the main model's last output) */
        q->draft.conv_state = q->draft.recurrent = -1;
        q->draft.kv_plain = true;
        q->draft.kv = STATE(.kind = ATH_STATE_KV, .layer = c->n_blocks, .per_token = 2 * (int64_t)c->head_dim);
        q->draft.ix_keys = STATE(.kind = ATH_STATE_ROWS, .layer = c->n_blocks, .per_token = c->ix_dim);
        q->d_hidden = STATE(.kind = ATH_STATE_HIDDEN, .layer = c->n_blocks, .fixed = c->hidden);
    }
#undef STATE
    return ATH_OK;
}

static ath_status load(ath_model *m, ath_arena *a)
{
    ath_m5_model *q = ath_arena_zalloc(a, sizeof *q, _Alignof(ath_m5_model));
    if (!q)
        return ATH_ERR_NOMEM;
    ath_m5_config *c = &q->c;
    ATH_CHECK(ath_m5_config_parse(c, a, m->config));
    m->family_data = q;
    m->hidden_size = c->hidden;
    m->vocab_size = c->vocab;
    m->n_experts = c->n_experts;
    m->n_experts_active = c->n_active;
    m->n_layers = c->n_blocks;
    m->layers = ath_arena_alloc(a, ((size_t)c->n_blocks + 1) * sizeof *m->layers, _Alignof(ath_layer));
    q->layer = ath_arena_zalloc(a, (size_t)c->n_blocks * sizeof *q->layer, _Alignof(ath_m5_layer));
    if (!m->layers || !q->layer)
        return ATH_ERR_NOMEM;
    for (int32_t i = 0; i < c->n_blocks; i++) {
        const ath_m5_block *b = &c->block[i];
        m->layers[i] = (ath_layer){.mixer = b->mixer == ATH_M5_ATTENTION ? "sparse_attention" : "gated_deltaproduct",
                                   .ffn = b->ffn == ATH_M5_MOE ? "moe" : b->ffn == ATH_M5_DENSE ? "mlp" : "none",
                                   .n_experts = b->ffn == ATH_M5_MOE ? c->n_experts : 0};
    }
    q->n_draft = m->n_draft_layers = c->has_draft && ath_ckpt_find(&m->ckpt, "mtp_linear.weight") ? 1 : 0;
    if (q->n_draft)
        m->layers[c->n_blocks] = (ath_layer){.mixer = "sparse_attention", .ffn = "moe", .n_experts = c->n_experts};
    m->graph_until = c->ix_topk;   /* attention over picked positions from here on */
    ATH_CHECK(ath_m5_bind(m, a, q));
    return declare_states(m, a, q);
}

static const char *const stop_tokens[] = {"</s>", NULL};

const ath_family ath_family_mistral5 = {
    .name = "mistral5",
    .match = ath_m5_match,
    .load = load,
    .forward = ath_m5_forward,
    .forward_seqs = ath_m5_forward_seqs,
    .draft = ath_m5_draft,
    .snap = true,
    .pretokenize_regex = ath_m5_pretokenize_regex,
    .tokenizer_json = "tekken.json",
    .stop_tokens = stop_tokens,
    .pretokenize = ath_m5_pretokenize,
    .chat = ath_m5_chat,
    .parse = ath_m5_parse,
};
