/* family.c: the qwen4 entry of the family registry (step C9). load() parses
 * the config, fills the dimensions and the layer schedule, binds the tensors
 * (weights.c) and declares the per-sequence state. The Makefile lists this
 * family in FAMILIES.
 */
#include "qwen4.h"

/* The state one sequence needs (contract, The state of a sequence): per
 * Gated DeltaNet layer the convolution's last inputs and the fp32
 * recurrent state; per attention layer the keys and values of every token,
 * the indexer's key of every token and the compressed key of every group;
 * per n-gram layer the last token ids and its convolution's last rows. */
static ath_status declare_states(ath_model *m, ath_arena *a, ath_qwen4_model *q)
{
    const ath_qwen4_config *c = &q->c;
    uint32_t n = 2u * (uint32_t)c->n_ple;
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
            L->kv = STATE(.kind = ATH_STATE_KV, .layer = l, .per_token = 2 * kv);
            L->ix_keys = STATE(.kind = ATH_STATE_KV, .layer = l, .per_token = c->ix_dim);
            /* one compressed key per group of ix_ratio tokens */
            L->ix_tail = STATE(.kind = ATH_STATE_KV, .layer = l, .per_token = c->ix_dim / c->ix_ratio);
        } else {
            L->conv_state = STATE(.kind = ATH_STATE_CONV, .layer = l, .fixed = (int64_t)(c->conv_kernel - 1) * conv_dim);
            L->recurrent = STATE(.kind = ATH_STATE_RECURRENT, .layer = l,
                                 .fixed = (int64_t)c->lin_v_heads * c->lin_k_dim * c->lin_v_dim);
        }
    }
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
    m->layers = ath_arena_alloc(a, (size_t)c->n_layers * sizeof *m->layers, _Alignof(ath_layer));
    q->layer = ath_arena_zalloc(a, (size_t)c->n_layers * sizeof *q->layer, _Alignof(ath_qwen4_layer));
    if (!m->layers || !q->layer)
        return ATH_ERR_NOMEM;
    for (int32_t i = 0; i < c->n_layers; i++) {
        m->layers[i] = (ath_layer){.mixer = c->mixer[i] == ATH_QWEN4_ATTENTION ? "sparse_attention" : "gated_deltanet",
                                   .ffn = "moe", .n_experts = c->n_experts};
        ath_qwen4_layer *L = &q->layer[i];
        L->ple = L->kv = L->conv_state = L->recurrent = L->ix_keys = L->ix_tail = -1;
    }
    ATH_CHECK(ath_qwen4_bind(m, a, q));
    return declare_states(m, a, q);
}

/* Every bf16 matmul weight packed once (as Qwen3.5's, step C4): decode then
 * reads each panel of 16 outputs as one stream, and a prompt skips packing
 * them on every call. About 4.6 GB for Qwen4-35B-A3B (the routed experts are
 * FP8 and stay as they are); the checkpoint's pages of the packed weights
 * are released. */
ath_status ath_qwen4_prepare(ath_model *m, ath_arena *a, ath_pool *pool)
{
    ath_qwen4_model *q = m->family_data;
    if (q->packed)
        return ATH_OK;
    const uint32_t **packed = ath_arena_zalloc(a, (size_t)m->n_params * sizeof *packed, _Alignof(void *));
    if (!packed)
        return ATH_ERR_NOMEM;
    for (uint32_t i = 0; i < m->n_params; i++) {
        const ath_param *p = &m->params[i];
        const bool matmul = p->role == ATH_ROLE_MIX_IN || p->role == ATH_ROLE_MIX_OUT || p->role == ATH_ROLE_MLP_IN ||
                            p->role == ATH_ROLE_MLP_OUT || p->role == ATH_ROLE_GATE || p->role == ATH_ROLE_ROUTER ||
                            p->role == ATH_ROLE_LM_HEAD;
        const size_t n = matmul && !(p->flags & (ATH_P_UNUSED | ATH_P_DRAFT | ATH_P_SCALE)) ? ath_matmul_pack_bytes(&p->t)
                                                                                         : 0;
        if (!n)
            continue;
        void *d = ath_arena_alloc(a, n, 64);
        if (!d)
            return ATH_ERR_NOMEM;
        ATH_CHECK(ath_matmul_pack(&p->t, d, pool));
        packed[i] = d;
        ath_safetensors_release(&m->ckpt, &p->t);
    }
    q->packed = packed;
    return ATH_OK;
}

const ath_family ath_family_qwen4 = {
    .name = "qwen4",
    .match = ath_qwen4_match,
    .load = load,
    .forward = ath_qwen4_forward,
    .prepare = ath_qwen4_prepare,
};
