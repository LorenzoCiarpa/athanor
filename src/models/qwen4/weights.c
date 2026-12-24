/* weights.c: checkpoint tensors → ath_param, for Qwen4 (step 16, from the
 * cpu-only line's step C9).
 *
 * As the qwen35 family binds Qwen3.5: driven by the config, every tensor
 * found by name with the dtype and shape the config implies, the first
 * mismatch an error. The official FP8 checkpoint stores the routed experts
 * one tensor per expert and projection, in F8_E4M3, each followed by its
 * scales (weight_scale_inv, one per block of fp8_block × fp8_block) bound as
 * the next param, flagged ATH_P_SCALE; the n-gram tables in shards of rows,
 * F8_E4M3, with one scale for all (weight_scale). A bf16 checkpoint with the
 * same per-expert layout binds too (the tiny test models); the bf16
 * checkpoint as published fuses the experts (gate_up_proj) and is not
 * supported: it does not fit in this machine's memory anyway.
 *
 * Roles (docs/contract/qwen4-35b-a3b.md): the gated residuals' mixes and
 * injection weights produce per-branch weights (gate); their norms are
 * norms; the n-gram tables and the hash's constants are other; the n-gram
 * value projection writes the residual. The n-gram tables, their scale and
 * the hash's constants are read in host memory on a GPU too (ATH_P_HOST):
 * the CPU gathers the rows a call needs. The vision encoder is an ignored
 * group; so is the MTP head, the draft head of step 18.
 */
#include "qwen4.h"

#include <stdio.h>
#include <string.h>

typedef struct {
    int32_t ndim;
    int64_t d[3];
} shape;

#define S1(a)       ((shape){1, {(a), 0, 0}})
#define S2(a, b)    ((shape){2, {(a), (b), 0}})
#define S3(a, b, c) ((shape){3, {(a), (b), (c)}})

enum { RESID = ATH_P_WRITES_RESIDUAL, SENS = ATH_P_SENSITIVE, SHARED = ATH_P_SHARED_EXPERT };

/* the dtypes a tensor may have */
enum { FLOATS = 1, FP8 = 2, INTS = 4 };

typedef struct {
    ath_model               *m;
    const ath_qwen4_config  *c;
    uint32_t                 cap;
    const char              *prefix;  /* of the tensors' names: c->prefix, or "mtp."     */
    int32_t                  l0;      /* first layer of the names: 0, or n_layers (mtp)  */
    bool                     draft;   /* binding the draft head: ATH_P_DRAFT             */
} binder;

static void fmt_shape(char *out, size_t cap, int32_t ndim, const int64_t *d)
{
    size_t n = (size_t)snprintf(out, cap, "[");
    for (int32_t i = 0; i < ndim && n < cap; i++)
        n += (size_t)snprintf(out + n, cap - n, i ? ", %lld" : "%lld", (long long)d[i]);
    if (n < cap)
        snprintf(out + n, cap - n, "]");
}

static bool dtype_ok(ath_dtype dt, int allowed)
{
    if ((allowed & FLOATS) && (dt == ATH_DTYPE_F32 || dt == ATH_DTYPE_F16 || dt == ATH_DTYPE_BF16))
        return true;
    if ((allowed & FP8) && dt == ATH_DTYPE_F8_E4M3)
        return true;
    return (allowed & INTS) && (dt == ATH_DTYPE_I64 || dt == ATH_DTYPE_I32);
}

/* The tensor called name, with an allowed dtype and exactly the shape. */
static ath_status find(const binder *b, const char *name, shape want, int allowed, const ath_ckpt_tensor **out)
{
    const ath_ckpt_tensor *e = ath_ckpt_find(&b->m->ckpt, name);
    if (!e) {
        ath_log(ATH_LOG_ERROR, "qwen4: missing tensor %s", name);
        return ATH_ERR_NOT_FOUND;
    }
    if (!dtype_ok(e->t.dtype, allowed)) {
        ath_log(ATH_LOG_ERROR, "qwen4: tensor %s has dtype %s", name, ath_dtype_name(e->t.dtype));
        return ATH_ERR_FORMAT;
    }
    bool same = e->t.ndim == want.ndim;
    for (int32_t i = 0; same && i < want.ndim; i++)
        same = e->t.shape[i] == want.d[i];
    if (!same) {
        char got[96], exp[96];
        fmt_shape(got, sizeof got, e->t.ndim, e->t.shape);
        fmt_shape(exp, sizeof exp, want.ndim, want.d);
        ath_log(ATH_LOG_ERROR, "qwen4: tensor %s has shape %s; config.json implies %s", name, got, exp);
        return ATH_ERR_FORMAT;
    }
    *out = e;
    return ATH_OK;
}

static const ath_param *add(binder *b, const ath_tensor *t, const char *name, ath_role role, int32_t layer,
                            int32_t expert, uint32_t flags)
{
    ATH_ASSERT(b->m->n_params < b->cap);
    ath_param *p = &b->m->params[b->m->n_params++];
    *p = (ath_param){.t = *t, .role = role, .layer = layer, .expert = expert,
                     .flags = flags | (b->draft ? ATH_P_DRAFT : 0), .name = name};
    return p;
}

/* <prefix>layers.<layer>.<suffix>, or <prefix><suffix> for layer -1 */
static ath_status name_of(char *out, size_t cap, const binder *b, int32_t layer, const char *suffix)
{
    const int n = layer >= 0 ? snprintf(out, cap, "%slayers.%d.%s", b->prefix, layer - b->l0, suffix)
                             : snprintf(out, cap, "%s%s", b->prefix, suffix);
    return n >= 0 && (size_t)n < cap ? ATH_OK : ATH_ERR_RANGE;
}

static ath_status bind_as(binder *b, const char *name, shape want, int allowed, ath_role role, int32_t layer,
                          int32_t expert, uint32_t flags, const ath_param **out)
{
    const ath_ckpt_tensor *e;
    ATH_CHECK(find(b, name, want, allowed, &e));
    const ath_param *p = add(b, &e->t, e->name, role, layer, expert, flags);
    if (out)
        *out = p;
    return ATH_OK;
}

static ath_status bind(binder *b, int32_t layer, const char *suffix, shape want, ath_role role, uint32_t flags,
                       const ath_param **out)
{
    char name[256];
    ATH_CHECK(name_of(name, sizeof name, b, layer, suffix));
    return bind_as(b, name, want, FLOATS, role, layer, -1, flags, out);
}

/* A matmul weight <stem>.weight [rows, cols]: bf16, or F8_E4M3 followed by
 * its scales <stem>.weight_scale_inv [rows / B, cols / B] (rounded up). */
static ath_status bind_w(binder *b, int32_t layer, int32_t expert, const char *stem, int64_t rows, int64_t cols,
                         ath_role role, uint32_t flags, ath_qwen4_w *out)
{
    char name[256], full[288];
    ATH_CHECK(name_of(name, sizeof name, b, layer, stem));
    snprintf(full, sizeof full, "%s.weight", name);
    ATH_CHECK(bind_as(b, full, S2(rows, cols), FLOATS | FP8, role, layer, expert, flags, &out->w));
    out->scale = NULL;
    if (out->w->t.dtype != ATH_DTYPE_F8_E4M3)
        return ATH_OK;
    const int64_t B = b->c->fp8_block;
    if (B < 1) {
        ath_log(ATH_LOG_ERROR, "qwen4: %s is F8_E4M3 but config.json has no FP8 quantization_config", full);
        return ATH_ERR_FORMAT;
    }
    snprintf(full, sizeof full, "%s.weight_scale_inv", name);
    return bind_as(b, full, S2((rows + B - 1) / B, (cols + B - 1) / B), FLOATS, ATH_ROLE_OTHER, layer, expert,
                   ATH_P_SCALE, &out->scale);
}

static ath_status bind_hc(binder *b, int32_t layer, const char *stem, bool inject, ath_qwen4_hc *hc)
{
    const ath_qwen4_config *c = b->c;
    const int64_t H = (int64_t)c->hc * c->hidden;
    char s[128];
    snprintf(s, sizeof s, "%s.hc_norm.weight", stem);
    ATH_CHECK(bind(b, layer, s, S1(H), ATH_ROLE_NORM, 0, &hc->norm));
    snprintf(s, sizeof s, "%s.input_mix_weight_down.weight", stem);
    ATH_CHECK(bind(b, layer, s, S2(c->hc_rank, H), ATH_ROLE_GATE, 0, &hc->down));
    snprintf(s, sizeof s, "%s.input_mix_weight_up.weight", stem);
    ATH_CHECK(bind(b, layer, s, S2(H, c->hc_rank), ATH_ROLE_GATE, 0, &hc->up));
    hc->inject = NULL;
    if (inject) {
        snprintf(s, sizeof s, "%s.block_inject_weight.weight", stem);
        ATH_CHECK(bind(b, layer, s, S2(c->hc, H), ATH_ROLE_GATE, 0, &hc->inject));
    }
    return ATH_OK;
}

static ath_status bind_gated_deltanet(binder *b, int32_t l, ath_qwen4_layer *L)
{
    const ath_qwen4_config *c = b->c;
    const int64_t h = c->hidden, key = (int64_t)c->lin_k_heads * c->lin_k_dim;
    const int64_t value = (int64_t)c->lin_v_heads * c->lin_v_dim, conv = 2 * key + value;
    ATH_CHECK(bind(b, l, "linear_attn.in_proj_qkv.weight", S2(conv, h), ATH_ROLE_MIX_IN, 0, &L->qkv_proj));
    ATH_CHECK(bind(b, l, "linear_attn.in_proj_z.weight", S2(value, h), ATH_ROLE_MIX_IN, 0, &L->z_proj));
    ATH_CHECK(bind(b, l, "linear_attn.in_proj_a.weight", S2(c->lin_v_heads, h), ATH_ROLE_GATE, SENS, &L->a_proj));
    ATH_CHECK(bind(b, l, "linear_attn.in_proj_b.weight", S2(c->lin_v_heads, h), ATH_ROLE_GATE, SENS, &L->b_proj));
    ATH_CHECK(bind(b, l, "linear_attn.conv1d.weight", S3(conv, 1, c->conv_kernel), ATH_ROLE_CONV, 0, &L->conv));
    ATH_CHECK(bind(b, l, "linear_attn.A_log", S1(c->lin_v_heads), ATH_ROLE_OTHER, 0, &L->a_log));
    ATH_CHECK(bind(b, l, "linear_attn.dt_bias", S1(c->lin_v_heads), ATH_ROLE_OTHER, 0, &L->dt_bias));
    ATH_CHECK(bind(b, l, "linear_attn.norm.weight", S1(c->lin_v_dim), ATH_ROLE_NORM, 0, &L->norm));
    return bind(b, l, "linear_attn.out_proj.weight", S2(h, value), ATH_ROLE_MIX_OUT, RESID, &L->out_proj);
}

static ath_status bind_attention(binder *b, int32_t l, ath_qwen4_layer *L)
{
    const ath_qwen4_config *c = b->c;
    const int64_t h = c->hidden, hd = c->head_dim;
    const int64_t q = (int64_t)c->n_heads * hd, kv = (int64_t)c->n_kv_heads * hd;
    ATH_CHECK(bind(b, l, "self_attn.q_proj.weight", S2(2 * q, h), ATH_ROLE_MIX_IN, 0, &L->q_proj));
    ATH_CHECK(bind(b, l, "self_attn.k_proj.weight", S2(kv, h), ATH_ROLE_MIX_IN, 0, &L->k_proj));
    ATH_CHECK(bind(b, l, "self_attn.v_proj.weight", S2(kv, h), ATH_ROLE_MIX_IN, 0, &L->v_proj));
    ATH_CHECK(bind(b, l, "self_attn.q_norm.weight", S1(hd), ATH_ROLE_NORM, 0, &L->q_norm));
    ATH_CHECK(bind(b, l, "self_attn.k_norm.weight", S1(hd), ATH_ROLE_NORM, 0, &L->k_norm));
    ATH_CHECK(bind(b, l, "self_attn.o_proj.weight", S2(h, q), ATH_ROLE_MIX_OUT, RESID, &L->o_proj));
    const int64_t ix = (int64_t)(c->ix_heads + c->ix_kv_heads) * c->ix_dim;
    ATH_CHECK(bind(b, l, "self_attn.indexer.index_qk_proj.weight", S2(ix, h), ATH_ROLE_MIX_IN, 0, &L->ix_qk));
    ATH_CHECK(bind(b, l, "self_attn.indexer.q_layernorm.weight", S1(c->ix_dim), ATH_ROLE_NORM, 0, &L->ix_q_norm));
    return bind(b, l, "self_attn.indexer.k_layernorm.weight", S1(c->ix_dim), ATH_ROLE_NORM, 0, &L->ix_k_norm);
}

static ath_status bind_moe(binder *b, int32_t l, ath_qwen4_layer *L, ath_arena *a)
{
    const ath_qwen4_config *c = b->c;
    const int64_t h = c->hidden, ie = c->expert_inter, is = c->shared_inter, E = c->n_experts;
    ATH_CHECK(bind(b, l, "mlp.gate.weight", S2(E, h), ATH_ROLE_ROUTER, SENS, &L->router));
    L->gate_proj = ath_arena_zalloc(a, (size_t)E * sizeof *L->gate_proj, _Alignof(ath_qwen4_w));
    L->up_proj = ath_arena_zalloc(a, (size_t)E * sizeof *L->up_proj, _Alignof(ath_qwen4_w));
    L->down_proj = ath_arena_zalloc(a, (size_t)E * sizeof *L->down_proj, _Alignof(ath_qwen4_w));
    if (!L->gate_proj || !L->up_proj || !L->down_proj)
        return ATH_ERR_NOMEM;
    char name[256];
    ATH_CHECK(name_of(name, sizeof name, b, l, "mlp.experts.gate_up_proj"));
    if (ath_ckpt_find(&b->m->ckpt, name)) {
        ath_log(ATH_LOG_ERROR, "qwen4: %s: fused experts (the bf16 checkpoint) are not supported; use the FP8 one",
                name);
        return ATH_ERR_UNSUPPORTED;
    }
    for (int32_t e = 0; e < E; e++) {
        char s[96];
        snprintf(s, sizeof s, "mlp.experts.%d.gate_proj", e);
        ATH_CHECK(bind_w(b, l, e, s, ie, h, ATH_ROLE_EXPERT_IN, 0, &L->gate_proj[e]));
        snprintf(s, sizeof s, "mlp.experts.%d.up_proj", e);
        ATH_CHECK(bind_w(b, l, e, s, ie, h, ATH_ROLE_EXPERT_IN, 0, &L->up_proj[e]));
        snprintf(s, sizeof s, "mlp.experts.%d.down_proj", e);
        ATH_CHECK(bind_w(b, l, e, s, h, ie, ATH_ROLE_EXPERT_OUT, RESID, &L->down_proj[e]));
    }
    ATH_CHECK(bind(b, l, "mlp.shared_expert.gate_proj.weight", S2(is, h), ATH_ROLE_MLP_IN, SHARED,
                   &L->shared_gate_proj));
    ATH_CHECK(bind(b, l, "mlp.shared_expert.up_proj.weight", S2(is, h), ATH_ROLE_MLP_IN, SHARED, &L->shared_up_proj));
    ATH_CHECK(bind(b, l, "mlp.shared_expert.down_proj.weight", S2(h, is), ATH_ROLE_MLP_OUT, SHARED | RESID,
                   &L->shared_down_proj));
    return bind(b, l, "mlp.shared_expert_gate.weight", S2(1, h), ATH_ROLE_GATE, SHARED | SENS, &L->shared_gate);
}

/* ---- n-gram embeddings (contract, N-gram embeddings) ------------------------------- */

static uint64_t splitmix64(uint64_t v)
{
    v += 0x9E3779B97F4A7C15ull;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
    return v ^ (v >> 31);
}

static bool is_prime(int64_t v)
{
    if (v < 2)
        return false;
    if (v % 2 == 0)
        return v == 2;
    for (int64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0)
            return false;
    return true;
}

/* The hash's multipliers and the tables' sizes and offsets, as the
 * reference derives them (_build_layer_multipliers, _find_nth_prime_after);
 * index is the layer's place in ple_layer_ids. */
static void ngram_constants(const ath_qwen4_config *c, int32_t index, ath_qwen4_ple *p, int64_t *total)
{
    const int64_t max_long = INT64_MAX, mult_max = max_long / c->vocab, half = mult_max / 2 > 1 ? mult_max / 2 : 1;
    const uint64_t base = (uint64_t)c->seed + 10007ull * (uint64_t)index;
    for (int32_t i = 0; i < c->ngram; i++)
        p->mult[i] = 2 * (int64_t)(splitmix64(base + 0x9E3779B97F4A7C15ull * (uint64_t)(i + 1)) % (uint64_t)half) + 1;
    const int32_t heads = (c->ngram - 1) * c->heads_per_ngram;
    int64_t prime = c->ngram_base - 1, sum = 0;
    for (int32_t h = 0; h < (int32_t)index * heads; h++)   /* the heads of earlier layers */
        for (prime++; !is_prime(prime); prime++)
            ;
    for (int32_t h = 0; h < heads; h++) {
        for (prime++; !is_prime(prime); prime++)
            ;
        p->size[h] = prime;
        p->offset[h] = sum;
        sum += prime;
    }
    *total = sum;
}

/* A [n] I64 buffer of the checkpoint equal to want (the constants athanor
 * computes from the config). */
static ath_status check_i64(const ath_param *p, const int64_t *want, int32_t n)
{
    for (int32_t i = 0; i < n; i++) {
        int64_t got = 0;
        if (p->t.dtype == ATH_DTYPE_I64)
            memcpy(&got, (const char *)p->t.data + 8 * (size_t)i, sizeof got);   /* may be unaligned */
        if (p->t.dtype != ATH_DTYPE_I64 || got != want[i]) {
            ath_log(ATH_LOG_ERROR, "qwen4: %s[%d] differs from the value config.json implies", p->name, i);
            return ATH_ERR_FORMAT;
        }
    }
    return ATH_OK;
}

static ath_status bind_ple(binder *b, int32_t index, ath_qwen4_ple *p, ath_arena *a)
{
    const ath_qwen4_config *c = b->c;
    const int32_t l = c->ple_layer[index], heads = (c->ngram - 1) * c->heads_per_ngram;
    const int64_t H = (int64_t)c->hc * c->hidden, h = c->hidden, d = c->ple_dim, dh = d / heads;
    int64_t total;
    p->layer = l;
    p->ckpt = &b->m->ckpt;
    ngram_constants(c, index, p, &total);
    const int64_t padded = (total + c->ngram_divisor - 1) / c->ngram_divisor * c->ngram_divisor;
    if (padded % c->ngram_parts) {
        ath_log(ATH_LOG_ERROR, "qwen4: %lld n-gram rows do not split into %d shards", (long long)padded,
                c->ngram_parts);
        return ATH_ERR_FORMAT;
    }
    p->shard_rows = padded / c->ngram_parts;
    p->shards = ath_arena_alloc(a, (size_t)c->ngram_parts * sizeof *p->shards, _Alignof(void *));
    if (!p->shards)
        return ATH_ERR_NOMEM;
    for (int32_t s = 0; s < c->ngram_parts; s++) {
        char suffix[96], name[256];
        snprintf(suffix, sizeof suffix, "ple.ple_embedding.ngram_embedding.shard_%d.weight", s);
        ATH_CHECK(name_of(name, sizeof name, b, l, suffix));
        ATH_CHECK(bind_as(b, name, S2(p->shard_rows, dh), FLOATS | FP8, ATH_ROLE_OTHER, l, -1, ATH_P_HOST,
                          &p->shards[s]));
    }
    p->table_scale = NULL;
    if (p->shards[0]->t.dtype == ATH_DTYPE_F8_E4M3) {
        char name[256];
        ATH_CHECK(name_of(name, sizeof name, b, l, "ple.ple_embedding.ngram_embedding.weight_scale"));
        const ath_ckpt_tensor *e = ath_ckpt_find(&b->m->ckpt, name);
        if (!e) {
            ath_log(ATH_LOG_ERROR, "qwen4: missing tensor %s", name);
            return ATH_ERR_NOT_FOUND;
        }
        /* its shape is checked where it is read (the forward pass): see the contract */
        p->table_scale = add(b, &e->t, e->name, ATH_ROLE_OTHER, l, -1, ATH_P_SCALE | ATH_P_HOST);
    }
    const ath_param *mult, *sizes, *offsets;
    char name[256];
    ATH_CHECK(name_of(name, sizeof name, b, l, "ple.ple_embedding.layer_multipliers"));
    ATH_CHECK(bind_as(b, name, S1(c->ngram), INTS, ATH_ROLE_OTHER, l, -1, ATH_P_HOST, &mult));
    ATH_CHECK(name_of(name, sizeof name, b, l, "ple.ple_embedding.ngram_heads_vocab_sizes"));
    ATH_CHECK(bind_as(b, name, S1(heads), INTS, ATH_ROLE_OTHER, l, -1, ATH_P_HOST, &sizes));
    ATH_CHECK(name_of(name, sizeof name, b, l, "ple.ple_embedding.ngram_heads_offsets"));
    ATH_CHECK(bind_as(b, name, S1(heads), INTS, ATH_ROLE_OTHER, l, -1, ATH_P_HOST, &offsets));
    ATH_CHECK(check_i64(mult, p->mult, c->ngram));
    ATH_CHECK(check_i64(sizes, p->size, heads));
    ATH_CHECK(check_i64(offsets, p->offset, heads));
    ATH_CHECK(bind(b, l, "ple.key_proj.weight", S2(H, d), ATH_ROLE_GATE, 0, &p->key_proj));
    ATH_CHECK(bind(b, l, "ple.value_proj.weight", S2(h, d), ATH_ROLE_MIX_OUT, RESID, &p->value_proj));
    ATH_CHECK(bind(b, l, "ple.norm_key.weight", S1(H), ATH_ROLE_NORM, 0, &p->norm_key));
    ATH_CHECK(bind(b, l, "ple.norm_query.weight", S1(H), ATH_ROLE_NORM, 0, &p->norm_query));
    ATH_CHECK(bind(b, l, "ple.norm_conv.weight", S1(H), ATH_ROLE_NORM, 0, &p->norm_conv));
    return bind(b, l, "ple.conv1d.weight", S3(H, 1, c->ple_conv), ATH_ROLE_CONV, 0, &p->conv);
}

/* ---- entry point -------------------------------------------------------------- */

/* "mtp." last: it is ignored only when the draft head is not bound */
static const ath_ignored ignored_groups[] = {
    {.prefix = "model.visual.", .reason = "vision encoder: text path only (docs/MODELS.md)"},
    {.prefix = "mtp.", .reason = "multi-token prediction head: the draft head when config.json has it"},
};

/* The draft head (contract, The MTP head; from the cpu-only line's step
 * C10): mtp.pre_fc_norm_embedding and mtp.fc_embedding (the next token's
 * embedding), mtp.pre_fc_norm_hidden and mtp.fc_hidden (each branch of the
 * main model's output), mtp.layers.<i>.* (a sparse-attention layer and its
 * MoE, with their gated residuals) and mtp.hyper_connection_mixer; their
 * params' layers are n_layers + i, the others' -1. */
static ath_status bind_draft(binder *b, ath_qwen4_model *q, ath_arena *a)
{
    const ath_qwen4_config *c = b->c;
    const int64_t h = c->hidden, HC = (int64_t)c->hc * h;
    b->prefix = "mtp.", b->l0 = c->n_layers, b->draft = true;
    ATH_CHECK(bind(b, -1, "pre_fc_norm_embedding.weight", S1(h), ATH_ROLE_NORM, 0, &q->d_enorm));
    ATH_CHECK(bind(b, -1, "fc_embedding.weight", S2(h, h), ATH_ROLE_MIX_IN, 0, &q->d_fc_e));
    ATH_CHECK(bind(b, -1, "pre_fc_norm_hidden.weight", S1(HC), ATH_ROLE_NORM, 0, &q->d_hnorm));
    ATH_CHECK(bind(b, -1, "fc_hidden.weight", S2(h, h), ATH_ROLE_MIX_IN, 0, &q->d_fc_h));
    for (int32_t i = 0; i < c->n_draft; i++) {
        const int32_t l = c->n_layers + i;
        ath_qwen4_layer *L = &q->draft[i];
        ATH_CHECK(bind_hc(b, l, "attn_hyper_connection", true, &L->hc_attn));
        ATH_CHECK(bind_attention(b, l, L));
        ATH_CHECK(bind_hc(b, l, "mlp_hyper_connection", true, &L->hc_mlp));
        ATH_CHECK(bind_moe(b, l, L, a));
    }
    ATH_CHECK(bind_hc(b, -1, "hyper_connection_mixer", false, &q->d_mixer));
    b->prefix = c->prefix, b->l0 = 0, b->draft = false;
    q->n_draft = c->n_draft;
    return ATH_OK;
}

static uint32_t count_prefix(const ath_ckpt *st, const char *prefix)
{
    uint32_t n = 0;
    for (uint32_t i = 0; i < st->n_tensors; i++)
        n += strncmp(st->tensors[i].name, prefix, strlen(prefix)) == 0;
    return n;
}

static void bind_unused(binder *b, const char *prefix)
{
    const ath_ckpt *st = &b->m->ckpt;
    for (uint32_t i = 0; i < st->n_tensors; i++) {
        const ath_ckpt_tensor *e = &st->tensors[i];
        if (strncmp(e->name, prefix, strlen(prefix)) == 0)
            add(b, &e->t, e->name, ATH_ROLE_OTHER, -1, -1, ATH_P_UNUSED);
    }
}

ath_status ath_qwen4_bind(ath_model *m, ath_arena *a, ath_qwen4_model *q)
{
    const ath_qwen4_config *c = &q->c;
    /* at most: 3 global, the final mixer's 3, per layer 2 × 4 residual
     * params, 9 mixer params, 5 MoE params and 6 per expert, the n-gram
     * layers' shards and 13 more; the draft head's 4 and its mixer's 3 and
     * its layers; then the ignored groups */
    const uint64_t per_layer = 8 + 9 + 5 + 6 * (uint64_t)c->n_experts;
    /* the draft head when the config has it and the checkpoint holds it;
     * otherwise its tensors stay ignored */
    const bool draft = c->n_draft > 0 && ath_ckpt_find(&m->ckpt, "mtp.fc_embedding.weight");
    uint64_t cap = 6 + (uint64_t)c->n_layers * per_layer + (draft ? 7 + (uint64_t)c->n_draft * per_layer : 0);
    cap += (uint64_t)c->n_ple * ((uint64_t)c->ngram_parts + 13);
    for (size_t g = 0; g < ATH_ARRAY_LEN(ignored_groups); g++)
        cap += count_prefix(&m->ckpt, ignored_groups[g].prefix);
    if (cap > UINT32_MAX)
        return ATH_ERR_RANGE;
    m->params = ath_arena_alloc(a, (size_t)cap * sizeof *m->params, _Alignof(ath_param));
    m->ignored = ath_arena_alloc(a, sizeof ignored_groups, _Alignof(ath_ignored));
    if (!m->params || !m->ignored)
        return ATH_ERR_NOMEM;
    memcpy(m->ignored, ignored_groups, sizeof ignored_groups);
    m->n_ignored = ATH_ARRAY_LEN(ignored_groups) - (draft ? 1 : 0);
    m->n_params = 0;

    binder b = {.m = m, .c = c, .cap = (uint32_t)cap, .prefix = c->prefix};
    const int64_t h = c->hidden, v = c->vocab;
    ATH_CHECK(bind(&b, -1, "embed_tokens.weight", S2(v, h), ATH_ROLE_EMBED, RESID | (c->tie_embeddings ? SENS : 0),
                   &q->embed));
    for (int32_t l = 0; l < c->n_layers; l++) {
        ath_qwen4_layer *L = &q->layer[l];
        for (int32_t i = 0; i < c->n_ple; i++)
            if (c->ple_layer[i] == l) {
                ATH_CHECK(bind_ple(&b, i, &q->ple[i], a));
                L->ple = i;
            }
        ATH_CHECK(bind_hc(&b, l, "attn_hyper_connection", true, &L->hc_attn));
        ATH_CHECK(c->mixer[l] == ATH_QWEN4_ATTENTION ? bind_attention(&b, l, L) : bind_gated_deltanet(&b, l, L));
        ATH_CHECK(bind_hc(&b, l, "mlp_hyper_connection", true, &L->hc_mlp));
        ATH_CHECK(bind_moe(&b, l, L, a));
    }
    ATH_CHECK(bind_hc(&b, -1, "hyper_connection_mixer", false, &q->mixer));
    const ath_ckpt_tensor *head = ath_ckpt_find(&m->ckpt, "lm_head.weight");
    if (c->tie_embeddings) {
        if (head) {
            ath_log(ATH_LOG_ERROR, "qwen4: tie_word_embeddings is true but the checkpoint has lm_head.weight");
            return ATH_ERR_FORMAT;
        }
        q->head = q->embed;
    } else {
        ATH_CHECK(bind_as(&b, "lm_head.weight", S2(v, h), FLOATS, ATH_ROLE_LM_HEAD, -1, -1, SENS, &q->head));
    }
    if (draft)
        ATH_CHECK(bind_draft(&b, q, a));
    for (uint32_t g = 0; g < m->n_ignored; g++)
        bind_unused(&b, ignored_groups[g].prefix);
    return ATH_OK;
}
