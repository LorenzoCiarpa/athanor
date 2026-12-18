/* family.c: the qwen35 entry of the family registry. load() parses the
 * config, fills the model's dimensions and layer schedule, binds the tensors
 * (weights.c) and declares the per-sequence state; prepare() packs the
 * matmul weights for the CPU's vector paths (step C4); forward() is in
 * forward.c, the text functions in text.c. The Makefile lists this family
 * in FAMILIES.
 */
#include "qwen35.h"

/* The state one sequence needs (contract, State per layer): per attention
 * layer the keys and values of every token; per Gated DeltaNet layer the last
 * K − 1 inputs of the convolution and the fp32 recurrent state. */
static ath_status declare_states(ath_model *m, ath_arena *a, ath_qwen35_model *q)
{
    const ath_qwen35_config *c = &q->c;
    uint32_t n = 0;
    for (int32_t l = 0; l < c->n_layers; l++)
        n += c->mixer[l] == ATH_QWEN35_ATTENTION ? 1 : 2;
    m->states = ath_arena_alloc(a, (n ? n : 1) * sizeof *m->states, _Alignof(ath_state_spec));
    if (!m->states)
        return ATH_ERR_NOMEM;

    const int64_t kv = (int64_t)c->n_kv_heads * c->head_dim;
    const int64_t conv_dim = 2 * (int64_t)c->lin_k_heads * c->lin_k_dim + (int64_t)c->lin_v_heads * c->lin_v_dim;
    m->n_states = 0;
    for (int32_t l = 0; l < c->n_layers; l++) {
        ath_qwen35_layer *L = &q->layer[l];
        if (c->mixer[l] == ATH_QWEN35_ATTENTION) {
            L->kv = (int32_t)m->n_states;
            m->states[m->n_states++] = (ath_state_spec){.kind = ATH_STATE_KV, .layer = l, .per_token = 2 * kv};
        } else {
            L->conv_state = (int32_t)m->n_states;
            m->states[m->n_states++] = (ath_state_spec){
                .kind = ATH_STATE_CONV, .layer = l, .fixed = (int64_t)(c->conv_kernel - 1) * conv_dim};
            L->recurrent = (int32_t)m->n_states;
            m->states[m->n_states++] = (ath_state_spec){
                .kind = ATH_STATE_RECURRENT, .layer = l,
                .fixed = (int64_t)c->lin_v_heads * c->lin_k_dim * c->lin_v_dim};
        }
    }
    return ATH_OK;
}

/* The layer's matmul weights for ath_matmul_fast_w, not packed yet. */
static ath_status mm_weights(ath_qwen35_layer *L, const ath_qwen35_config *c)
{
    const ath_param *p[ATH_QWEN35_MM_COUNT] = {
        [ATH_QWEN35_MM_Q] = L->q_proj,       [ATH_QWEN35_MM_K] = L->k_proj,
        [ATH_QWEN35_MM_V] = L->v_proj,       [ATH_QWEN35_MM_O] = L->o_proj,
        [ATH_QWEN35_MM_Z] = L->z_proj,
        [ATH_QWEN35_MM_A] = L->a_proj,       [ATH_QWEN35_MM_B] = L->b_proj,
        [ATH_QWEN35_MM_OUT] = L->out_proj,   [ATH_QWEN35_MM_GATE] = L->gate_proj,
        [ATH_QWEN35_MM_UP] = L->up_proj,     [ATH_QWEN35_MM_DOWN] = L->down_proj,
    };
    for (int i = 0; i < ATH_QWEN35_MM_COUNT; i++)
        L->mm[i] = (ath_mm_weight){.w = p[i] ? &p[i]->t : NULL};
    if (!L->qkv_proj || !L->conv)
        return ATH_OK;
    /* q, k, v: rows of qkv_proj and channels of the convolution, in the
     * contract's order (Gated DeltaNet layer, Projections) */
    const int64_t key_dim = (int64_t)c->lin_k_heads * c->lin_k_dim, value_dim = (int64_t)c->lin_v_heads * c->lin_v_dim;
    const int64_t start[3] = {0, key_dim, 2 * key_dim}, len[3] = {key_dim, key_dim, value_dim};
    for (int i = 0; i < 3; i++) {
        ATH_CHECK(ath_tensor_slice(&L->qkv_proj->t, 0, start[i], len[i], &L->qkv_part[i]));
        ATH_CHECK(ath_tensor_slice(&L->conv->t, 0, start[i], len[i], &L->conv_part[i]));
        L->mm[ATH_QWEN35_MM_LQ + i] = (ath_mm_weight){.w = &L->qkv_part[i]};
    }
    return ATH_OK;
}

static ath_status load(ath_model *m, ath_arena *a)
{
    ath_qwen35_model *q = ath_arena_zalloc(a, sizeof *q, _Alignof(ath_qwen35_model));
    if (!q)
        return ATH_ERR_NOMEM;
    ath_qwen35_config *c = &q->c;
    ATH_CHECK(ath_qwen35_config_parse(c, a, m->config));

    m->family_data = q;
    m->hidden_size = c->hidden;
    m->vocab_size = c->vocab;
    m->tie_embeddings = c->tie_embeddings;
    m->n_experts = c->n_experts;
    m->n_experts_active = c->n_experts_active;

    m->n_layers = c->n_layers;
    m->layers = ath_arena_alloc(a, (size_t)c->n_layers * sizeof *m->layers, _Alignof(ath_layer));
    q->layer = ath_arena_zalloc(a, (size_t)c->n_layers * sizeof *q->layer, _Alignof(ath_qwen35_layer));
    if (!m->layers || !q->layer)
        return ATH_ERR_NOMEM;
    for (int32_t i = 0; i < c->n_layers; i++) {
        m->layers[i].mixer = c->mixer[i] == ATH_QWEN35_ATTENTION ? "attention" : "gated_deltanet";
        m->layers[i].ffn = c->moe ? "moe" : "mlp";
        m->layers[i].n_experts = c->n_experts;
        q->layer[i].kv = q->layer[i].conv_state = q->layer[i].recurrent = -1;
    }
    ATH_CHECK(ath_qwen35_bind(m, a, q));
    for (int32_t i = 0; i < c->n_layers; i++)
        ATH_CHECK(mm_weights(&q->layer[i], c));
    q->head_mm = (ath_mm_weight){.w = &q->head->t};
    return declare_states(m, a, q);
}

/* Pack one matmul weight if the matmul has a packed layout for it, then let
 * the checkpoint's pages of it go: only the embedding and the scalar paths
 * read them again, from the file. */
static ath_status pack(const ath_model *m, ath_mm_weight *mw, ath_arena *a, ath_pool *pool)
{
    const size_t n = mw->w ? ath_matmul_pack_bytes(mw->w) : 0;
    if (!n || mw->pairs)
        return ATH_OK;
    void *d = ath_arena_alloc(a, n, 64);
    if (!d)
        return ATH_ERR_NOMEM;
    ATH_CHECK(ath_matmul_pack(mw->w, d, pool));
    mw->pairs = d;
    ath_safetensors_release(&m->ckpt, mw->w);
    return ATH_OK;
}

/* Every dense matmul weight and the output head packed once (step C4): a
 * prompt then skips packing them on every call, and decode reads each panel
 * of 16 outputs as one stream. About the size of the weights (1.5 GB for
 * Qwen3.5-0.8B); the checkpoint stays mapped, its pages of the packed
 * weights released, for the embedding and the scalar paths. */
ath_status ath_qwen35_prepare(ath_model *m, ath_arena *a, ath_pool *pool)
{
    ath_qwen35_model *q = m->family_data;
    for (int32_t l = 0; l < q->c.n_layers; l++)
        for (int i = 0; i < ATH_QWEN35_MM_COUNT; i++)
            ATH_CHECK(pack(m, &q->layer[l].mm[i], a, pool));
    return pack(m, &q->head_mm, a, pool);
}

const ath_family ath_family_qwen35 = {
    .name = "qwen35",
    .match = ath_qwen35_match,
    .load = load,
    .forward = ath_qwen35_forward,
    .prepare = ath_qwen35_prepare,
    .pretokenize_regex = ath_qwen35_pretokenize_regex,
    .pretokenize = ath_qwen35_pretokenize,
    .chat = ath_qwen35_chat,
    .parse = ath_qwen35_parse,
};
