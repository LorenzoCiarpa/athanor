/* weights.c: checkpoint tensors → ath_param, for Mistral 5 (step 19).
 *
 * Driven by the config: every tensor found by name with the dtype and shape
 * the config implies, the first mismatch an error. A weight with a
 * qscale_weight runs in MXFP8 (stored as BF16, one F32 scale per row and
 * qblock columns); a routed expert's are MXFP4, two values per byte in U8
 * with a scale byte per row and qblock columns. Scales are bound right after
 * their weight, flagged ATH_P_SCALE.
 *
 * Roles (docs/contract/mistral5-nano.md): the residual's logits, one per
 * stream, are gates; the latent projections and the experts' tensors carry
 * the roles of the matmuls they are (down: expert input, up: expert output,
 * which writes the residual).
 */
#include "mistral5.h"

#include <stdio.h>
#include <string.h>

enum { RESID = ATH_P_WRITES_RESIDUAL, SENS = ATH_P_SENSITIVE, SHARED = ATH_P_SHARED_EXPERT };

typedef struct {
    ath_model           *m;
    const ath_m5_config *c;
    uint32_t             cap;
    int32_t              layer;     /* the block bound now, -1: global params  */
    char                 stem[32];  /* its tensors' names begin so: "layers.5."; "" global */
    uint32_t             flags;     /* of every param: ATH_P_DRAFT in the draft head       */
} binder;

/* The tensor `name` as a param; rows × cols, or a vector for cols 0. */
static ath_status bind_named(binder *b, const char *name, int64_t rows, int64_t cols, ath_dtype dt, ath_role role,
                             int32_t expert, uint32_t flags, const ath_param **out)
{
    const ath_ckpt_tensor *e = ath_ckpt_find(&b->m->ckpt, name);
    if (!e) {
        ath_log(ATH_LOG_ERROR, "mistral5: missing tensor %s", name);
        return ATH_ERR_NOT_FOUND;
    }
    if (e->t.dtype != dt || e->t.ndim != (cols ? 2 : 1) || e->t.shape[0] != rows || (cols && e->t.shape[1] != cols)) {
        ath_log(ATH_LOG_ERROR, "mistral5: tensor %s is %s [%lld, %lld]; params.json implies %s [%lld, %lld]", name,
                ath_dtype_name(e->t.dtype), (long long)e->t.shape[0], (long long)e->t.shape[1], ath_dtype_name(dt),
                (long long)rows, (long long)cols);
        return ATH_ERR_FORMAT;
    }
    ATH_ASSERT(b->m->n_params < b->cap);
    ath_param *p = &b->m->params[b->m->n_params++];
    *p = (ath_param){.t = e->t, .role = role, .layer = b->layer, .expert = expert, .flags = flags | b->flags,
                      .name = e->name};
    *out = p;
    return ATH_OK;
}

/* A bf16 tensor of the block: <stem><suffix>. */
static ath_status bind(binder *b, const char *suffix, int64_t rows, int64_t cols, ath_role role, uint32_t flags,
                       const ath_param **out)
{
    char name[192];
    snprintf(name, sizeof name, "%s%s", b->stem, suffix);
    return bind_named(b, name, rows, cols, ATH_DTYPE_BF16, role, -1, flags, out);
}

/* A weight that runs in MXFP8: <what>.weight and <what>.qscale_weight. */
static ath_status bind_fp8(binder *b, const char *what, int64_t rows, int64_t cols, ath_role role, uint32_t flags,
                           ath_m5_w *w)
{
    char name[192];
    snprintf(name, sizeof name, "%s%s.weight", b->stem, what);
    ATH_CHECK(bind_named(b, name, rows, cols, ATH_DTYPE_BF16, role, -1, flags | ATH_P_E4M3, &w->w));
    snprintf(name, sizeof name, "%s%s.qscale_weight", b->stem, what);
    return bind_named(b, name, rows, cols / b->c->qblock, ATH_DTYPE_F32, ATH_ROLE_OTHER, -1,
                      (flags & SHARED) | ATH_P_SCALE, &w->qs);
}

/* Weight w<k> of an expert, in MXFP4. */
static ath_status bind_fp4(binder *b, int32_t expert, int k, int64_t rows, int64_t cols, ath_role role, ath_m5_w *w)
{
    char name[192];
    snprintf(name, sizeof name, "%sexperts.%d.w%d.weight", b->stem, expert, k);
    ATH_CHECK(bind_named(b, name, rows, cols / 2, ATH_DTYPE_U8, role, expert, 0, &w->w));
    snprintf(name, sizeof name, "%sexperts.%d.w%d.weight_scale", b->stem, expert, k);
    ATH_CHECK(bind_named(b, name, rows, cols / b->c->qblock, ATH_DTYPE_U8, ATH_ROLE_OTHER, expert, ATH_P_SCALE, &w->qs));
    /* ATH_DTYPE_MXFP4 is the two one after the other, and so are they in the
     * published files: the CPU reads an expert where it lies */
    if ((const char *)w->qs->t.data != (const char *)w->w->t.data + ath_tensor_nbytes(&w->w->t)) {
        ath_log(ATH_LOG_ERROR, "mistral5: %s does not follow its weight in the file", name);
        return ATH_ERR_UNSUPPORTED;
    }
    return ATH_OK;
}

static ath_status bind_conn(binder *b, const char *stem, ath_m5_conn *k)
{
    char s[96];
    snprintf(s, sizeof s, "%s.reader.read_logit", stem);
    ATH_CHECK(bind(b, s, ATH_M5_STREAMS, 0, ATH_ROLE_GATE, SENS, &k->read));
    snprintf(s, sizeof s, "%s.writer.write_logit", stem);
    ATH_CHECK(bind(b, s, ATH_M5_STREAMS, 0, ATH_ROLE_GATE, SENS, &k->write));
    snprintf(s, sizeof s, "%s.writer.discount.retention_logit", stem);
    return bind(b, s, ATH_M5_STREAMS, 0, ATH_ROLE_GATE, SENS, &k->retention);
}

static ath_status bind_gdp(binder *b, ath_m5_layer *L)
{
    const ath_m5_config *c = b->c;
    const int64_t h = c->hidden, H = c->gdp_heads, J = c->gdp_steps;
    const int64_t q = H * c->gdp_k_dim, v = H * c->gdp_v_dim;
    ATH_CHECK(bind(b, "attention.wq.weight", q, h, ATH_ROLE_MIX_IN, 0, &L->gq));
    ATH_CHECK(bind(b, "attention.wk.weight", J * q, h, ATH_ROLE_MIX_IN, 0, &L->gk));
    ATH_CHECK(bind(b, "attention.wv.weight", J * v, h, ATH_ROLE_MIX_IN, 0, &L->gv));
    ATH_CHECK(bind(b, "attention.wo_gate.weight", v, h, ATH_ROLE_MIX_IN, 0, &L->g_gate));
    ATH_CHECK(bind(b, "attention.w_decay.weight", H, h, ATH_ROLE_GATE, SENS, &L->g_decay));
    ATH_CHECK(bind(b, "attention.w_beta.weight", J * H, h, ATH_ROLE_GATE, SENS, &L->g_beta));
    ATH_CHECK(bind(b, "attention.q_conv1d.weight", q, c->gdp_conv, ATH_ROLE_CONV, 0, &L->q_conv));
    ATH_CHECK(bind(b, "attention.k_conv1d.weight", J * q, c->gdp_conv, ATH_ROLE_CONV, 0, &L->k_conv));
    ATH_CHECK(bind(b, "attention.v_conv1d.weight", J * v, c->gdp_conv, ATH_ROLE_CONV, 0, &L->v_conv));
    ATH_CHECK(bind(b, "attention.decay.A_log", H, 0, ATH_ROLE_OTHER, 0, &L->a_log));
    ATH_CHECK(bind(b, "attention.decay.dt_bias", H, 0, ATH_ROLE_OTHER, 0, &L->dt_bias));
    ATH_CHECK(bind(b, "attention.o_norm.weight", v, 0, ATH_ROLE_NORM, 0, &L->o_norm));
    return bind(b, "attention.wo.weight", h, v, ATH_ROLE_MIX_OUT, RESID, &L->g_out);
}

static ath_status bind_attention(binder *b, ath_m5_layer *L)
{
    const ath_m5_config *c = b->c;
    const int64_t h = c->hidden, q = (int64_t)c->n_heads * c->head_dim, ix = c->ix_dim;
    ATH_CHECK(bind_fp8(b, "attention.wq", q, h, ATH_ROLE_MIX_IN, 0, &L->q));
    ATH_CHECK(bind_fp8(b, "attention.wk", c->head_dim, h, ATH_ROLE_MIX_IN, 0, &L->k));
    ATH_CHECK(bind_fp8(b, "attention.wv", c->head_dim, h, ATH_ROLE_MIX_IN, 0, &L->v));
    ATH_CHECK(bind_fp8(b, "attention.wo", h, q, ATH_ROLE_MIX_OUT, RESID, &L->o));
    ATH_CHECK(bind_fp8(b, "attention.indexer.wq_b", c->ix_heads * ix, h, ATH_ROLE_MIX_IN, 0, &L->ix_q));
    ATH_CHECK(bind(b, "attention.indexer.wk.weight", ix, h, ATH_ROLE_MIX_IN, 0, &L->ix_k));
    ATH_CHECK(bind(b, "attention.indexer.weights_proj.weight", c->ix_heads, h, ATH_ROLE_GATE, SENS, &L->ix_w));
    ATH_CHECK(bind(b, "attention.indexer.q_input_norm.weight", h, 0, ATH_ROLE_NORM, 0, &L->ix_q_norm));
    ATH_CHECK(bind(b, "attention.indexer.q_input_norm.bias", h, 0, ATH_ROLE_NORM, 0, &L->ix_q_bias));
    ATH_CHECK(bind(b, "attention.indexer.k_norm.weight", ix, 0, ATH_ROLE_NORM, 0, &L->ix_k_norm));
    return bind(b, "attention.indexer.k_norm.bias", ix, 0, ATH_ROLE_NORM, 0, &L->ix_k_bias);
}

static ath_status bind_moe(binder *b, ath_m5_layer *L, ath_arena *a)
{
    const ath_m5_config *c = b->c;
    const int64_t h = c->hidden, z = c->latent, ie = c->expert_inter;
    char name[96];
    if (!(b->flags & ATH_P_DRAFT))   /* the draft head has one stream */
        ATH_CHECK(bind(b, "shortcut_moe_reader.read_logit", ATH_M5_STREAMS, 0, ATH_ROLE_GATE, SENS, &L->moe_read));
    ATH_CHECK(bind(b, "shortcut_moe_pre_norm.weight", h, 0, ATH_ROLE_NORM, 0, &L->moe_norm));
    ATH_CHECK(bind(b, "gate.weight", c->n_experts, h, ATH_ROLE_ROUTER, SENS, &L->router));
    snprintf(name, sizeof name, "%srouter_biases", b->stem);
    ATH_CHECK(bind_named(b, name, c->n_experts, 0, ATH_DTYPE_F32, ATH_ROLE_OTHER, -1, SENS, &L->router_bias));
    ATH_CHECK(bind(b, "routed_expert_down_proj.weight", z, h, ATH_ROLE_MLP_IN, 0, &L->down));
    L->ex_w1 = ath_arena_zalloc(a, (size_t)c->n_experts * sizeof *L->ex_w1, _Alignof(ath_m5_w));
    L->ex_w2 = ath_arena_zalloc(a, (size_t)c->n_experts * sizeof *L->ex_w2, _Alignof(ath_m5_w));
    if (!L->ex_w1 || !L->ex_w2)
        return ATH_ERR_NOMEM;
    for (int32_t e = 0; e < c->n_experts; e++) {
        ATH_CHECK(bind_fp4(b, e, 1, ie, z, ATH_ROLE_EXPERT_IN, &L->ex_w1[e]));
        ATH_CHECK(bind_fp4(b, e, 2, z, ie, ATH_ROLE_EXPERT_OUT, &L->ex_w2[e]));
    }
    ATH_CHECK(bind(b, "routed_expert_norm.weight", z, 0, ATH_ROLE_NORM, 0, &L->latent_norm));
    ATH_CHECK(bind(b, "routed_expert_up_proj.weight", h, z, ATH_ROLE_MLP_OUT, RESID, &L->up));
    /* The reference gives the shared expert the routed experts' width. */
    ATH_CHECK(bind_fp8(b, "shared_experts.w1", ie, h, ATH_ROLE_MLP_IN, SHARED, &L->w1));
    return bind_fp8(b, "shared_experts.w2", h, ie, ATH_ROLE_MLP_OUT, SHARED | RESID, &L->w2);
}

/* The draft head (mtp_*): one attention block with a MoE on an ordinary
 * residual, its input projection and its norms. */
static ath_status bind_draft(binder *b, ath_m5_model *q, ath_arena *a)
{
    const int64_t h = b->c->hidden;
    b->flags = ATH_P_DRAFT;
    b->layer = b->c->n_blocks;
    b->stem[0] = '\0';
    ATH_CHECK(bind_fp8(b, "mtp_linear", h, 2 * h, ATH_ROLE_MIX_IN, 0, &q->d_linear));
    ATH_CHECK(bind(b, "mtp_norm_e.weight", h, 0, ATH_ROLE_NORM, 0, &q->d_enorm));
    ATH_CHECK(bind(b, "mtp_norm_h.weight", h, 0, ATH_ROLE_NORM, 0, &q->d_hnorm));
    ATH_CHECK(bind(b, "mtp_norm.weight", h, 0, ATH_ROLE_NORM, 0, &q->d_norm));
    snprintf(b->stem, sizeof b->stem, "mtp_layers.0.");
    ATH_CHECK(bind(b, "attention_norm.weight", h, 0, ATH_ROLE_NORM, 0, &q->draft.mix_norm));
    ATH_CHECK(bind_attention(b, &q->draft));
    ATH_CHECK(bind(b, "ffn_norm.weight", h, 0, ATH_ROLE_NORM, 0, &q->draft.ffn_norm));
    return bind_moe(b, &q->draft, a);
}

/* ---- entry point -------------------------------------------------------------- */

static const ath_ignored ignored_groups[] = {
    {.prefix = "vision_encoder.", .reason = "vision encoder: text path only"},
    {.prefix = "patch_merger.", .reason = "vision encoder: text path only"},
    {.prefix = "pre_mm_projector_norm.", .reason = "vision encoder: text path only"},
    {.prefix = "vision_language_adapter.", .reason = "vision encoder: text path only"},
};

static bool has_prefix(const char *s, const char *prefix) { return strncmp(s, prefix, strlen(prefix)) == 0; }

ath_status ath_m5_bind(ath_model *m, ath_arena *a, ath_m5_model *q)
{
    const ath_m5_config *c = &q->c;
    /* every param views a tensor of its own */
    binder b = {.m = m, .c = c, .cap = m->ckpt.n_tensors, .layer = -1};
    m->params = ath_arena_alloc(a, ((size_t)b.cap + 1) * sizeof *m->params, _Alignof(ath_param));
    m->ignored = ath_arena_alloc(a, sizeof ignored_groups, _Alignof(ath_ignored));
    if (!m->params || !m->ignored)
        return ATH_ERR_NOMEM;
    memcpy(m->ignored, ignored_groups, sizeof ignored_groups);
    m->n_ignored = ATH_ARRAY_LEN(ignored_groups);
    m->n_params = 0;

    const int64_t h = c->hidden, v = c->vocab;
    ATH_CHECK(bind(&b, "tok_embeddings.weight", v, h, ATH_ROLE_EMBED, RESID, &q->embed));
    for (int32_t l = 0; l < c->n_blocks; l++) {
        const ath_m5_block *B = &c->block[l];
        ath_m5_layer *L = &q->layer[l];
        b.layer = l;
        snprintf(b.stem, sizeof b.stem, "layers.%d.", B->mixer_at);
        ATH_CHECK(bind_conn(&b, "attention_connection", &L->mix_conn));
        ATH_CHECK(bind(&b, "attention_norm.weight", h, 0, ATH_ROLE_NORM, 0, &L->mix_norm));
        ATH_CHECK(B->mixer == ATH_M5_GDP ? bind_gdp(&b, L) : bind_attention(&b, L));
        if (B->ffn == ATH_M5_NO_FFN)
            continue;
        if (B->ffn == ATH_M5_DENSE)
            snprintf(b.stem, sizeof b.stem, "layers.%d.", B->ffn_at);
        ATH_CHECK(bind_conn(&b, "ffn_connection", &L->ffn_conn));
        ATH_CHECK(bind(&b, "ffn_norm.weight", h, 0, ATH_ROLE_NORM, 0, &L->ffn_norm));
        if (B->ffn == ATH_M5_MOE) {
            ATH_CHECK(bind_moe(&b, L, a));
        } else {
            ATH_CHECK(bind_fp8(&b, "ffn.ffn.w1", c->dense_inter, h, ATH_ROLE_MLP_IN, 0, &L->w1));
            ATH_CHECK(bind_fp8(&b, "ffn.ffn.w2", h, c->dense_inter, ATH_ROLE_MLP_OUT, RESID, &L->w2));
        }
    }
    b.layer = -1;
    b.stem[0] = '\0';
    ATH_CHECK(bind(&b, "wide_residual_readout.read_logit", ATH_M5_STREAMS, 0, ATH_ROLE_GATE, SENS, &q->final_read));
    ATH_CHECK(bind(&b, "norm.weight", h, 0, ATH_ROLE_NORM, 0, &q->final_norm));
    ATH_CHECK(bind(&b, "output.weight", v, h, ATH_ROLE_LM_HEAD, SENS, &q->head));
    if (q->n_draft)
        ATH_CHECK(bind_draft(&b, q, a));

    for (uint32_t i = 0; i < m->ckpt.n_tensors; i++) {
        const ath_ckpt_tensor *e = &m->ckpt.tensors[i];
        for (uint32_t g = 0; g < m->n_ignored; g++)
            if (has_prefix(e->name, ignored_groups[g].prefix)) {
                if (m->n_params == b.cap)
                    return ATH_ERR_FORMAT;
                m->params[m->n_params++] = (ath_param){.t = e->t, .role = ATH_ROLE_OTHER, .layer = -1, .expert = -1,
                                                       .flags = ATH_P_UNUSED, .name = e->name};
            }
    }
    return ATH_OK;
}
