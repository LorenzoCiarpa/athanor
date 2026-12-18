/* config.c: config.json of a Qwen4 checkpoint → ath_qwen4_config.
 *
 * model_type qwen4_moe keeps the language model's keys under "text_config"
 * and its tensors under "model.language_model."; qwen4_moe_text keeps both
 * at the top level and under "model.". The reference is transformers at
 * commit 71c2a8c1ddbf (docs/contract/qwen4-35b-a3b.md); keys it reads with a
 * value athanor does not implement are rejected, not ignored.
 */
#include "qwen4.h"

#include <stdio.h>
#include <string.h>

static const char *model_type(const ath_json *config)
{
    const char *s = NULL;
    ath_json_to_str(ath_json_get(config, "model_type"), &s, NULL);
    return s;
}

bool ath_qwen4_match(const ath_json *config)
{
    const char *t = model_type(config);
    return t && (strcmp(t, "qwen4_moe") == 0 || strcmp(t, "qwen4_moe_text") == 0);
}

/* ---- typed reads with messages ------------------------------------------------ */

typedef struct {
    const ath_json *obj;
    const char     *where;   /* "text_config." or "" */
} keys;

static const ath_json *get(const keys *k, const char *key, bool required)
{
    const ath_json *v = ath_json_get(k->obj, key);
    if (!v && required)
        ath_log(ATH_LOG_ERROR, "config.json: %s%s is missing", k->where, key);
    return v;
}

static ath_status to_int(const keys *k, const char *key, const ath_json *v, int64_t min, int64_t max, int64_t *out)
{
    if (ath_json_to_int(v, out) != ATH_OK) {
        ath_log(ATH_LOG_ERROR, "config.json: %s%s is not an integer", k->where, key);
        return ATH_ERR_TYPE;
    }
    if (*out < min || *out > max) {
        ath_log(ATH_LOG_ERROR, "config.json: %s%s = %lld is out of range", k->where, key, (long long)*out);
        return ATH_ERR_FORMAT;
    }
    return ATH_OK;
}

static ath_status get_int(const keys *k, const char *key, int32_t min, int32_t *out)
{
    const ath_json *v = get(k, key, true);
    if (!v)
        return ATH_ERR_NOT_FOUND;
    int64_t x;
    ATH_CHECK(to_int(k, key, v, min, INT32_MAX, &x));
    *out = (int32_t)x;
    return ATH_OK;
}

/* An optional integer key: def when absent (the configuration's default). */
static ath_status get_int_or(const keys *k, const char *key, int64_t min, int64_t def, int64_t *out)
{
    const ath_json *v = get(k, key, false);
    if (!v) {
        *out = def;
        return ATH_OK;
    }
    return to_int(k, key, v, min, INT64_MAX, out);
}

static ath_status get_double(const keys *k, const ath_json *obj, const char *key, double *out)
{
    const ath_json *v = ath_json_get(obj, key);
    if (!v) {
        ath_log(ATH_LOG_ERROR, "config.json: %s%s is missing", k->where, key);
        return ATH_ERR_NOT_FOUND;
    }
    if (ath_json_to_double(v, out) != ATH_OK || !(*out > 0)) {
        ath_log(ATH_LOG_ERROR, "config.json: %s%s must be a positive number", k->where, key);
        return ATH_ERR_FORMAT;
    }
    return ATH_OK;
}

/* A string key that, when present (or always, if required), has the value
 * the reference assumes. */
static ath_status expect_str(const keys *k, const char *key, const char *want, bool required)
{
    const ath_json *v = get(k, key, required);
    if (!v)
        return required ? ATH_ERR_NOT_FOUND : ATH_OK;
    const char *s;
    if (ath_json_to_str(v, &s, NULL) != ATH_OK || strcmp(s, want) != 0) {
        ath_log(ATH_LOG_ERROR, "config.json: %s%s is not supported (only '%s')", k->where, key, want);
        return ATH_ERR_UNSUPPORTED;
    }
    return ATH_OK;
}

static ath_status get_bool_or(const keys *k, const char *key, bool def, bool *out)
{
    const ath_json *v = get(k, key, false);
    *out = def;
    if (v && ath_json_to_bool(v, out) != ATH_OK) {
        ath_log(ATH_LOG_ERROR, "config.json: %s%s is not a boolean", k->where, key);
        return ATH_ERR_TYPE;
    }
    return ATH_OK;
}

/* ---- pieces ------------------------------------------------------------------- */

static ath_status parse_schedule(const keys *k, ath_qwen4_config *c, ath_arena *a)
{
    c->mixer = ath_arena_alloc(a, (size_t)c->n_layers * sizeof *c->mixer, _Alignof(ath_qwen4_mixer));
    if (!c->mixer)
        return ATH_ERR_NOMEM;
    const ath_json *types = get(k, "layer_types", true);
    if (!types)
        return ATH_ERR_NOT_FOUND;
    if (ath_json_count(types) != (size_t)c->n_layers) {
        ath_log(ATH_LOG_ERROR, "config.json: %slayer_types has %zu entries for %d layers", k->where,
                ath_json_count(types), c->n_layers);
        return ATH_ERR_FORMAT;
    }
    int32_t i = 0;
    for (const ath_json *t = ath_json_first(types); t; t = t->next, i++) {
        const char *s;
        if (ath_json_to_str(t, &s, NULL) != ATH_OK)
            return ATH_ERR_TYPE;
        if (strcmp(s, "linear_attention") == 0)
            c->mixer[i] = ATH_QWEN4_LINEAR;
        else if (strcmp(s, "full_attention") == 0)
            c->mixer[i] = ATH_QWEN4_ATTENTION;
        else {
            ath_log(ATH_LOG_ERROR, "config.json: %slayer_types[%d] = '%s' is not supported", k->where, i, s);
            return ATH_ERR_UNSUPPORTED;
        }
    }
    return ATH_OK;
}

static ath_status parse_rope(const keys *k, ath_qwen4_config *c)
{
    const ath_json *rp = get(k, "rope_parameters", true);
    if (!rp)
        return ATH_ERR_NOT_FOUND;
    const keys r = {rp, "text_config.rope_parameters."};
    ATH_CHECK(expect_str(&r, "rope_type", "default", false));
    ATH_CHECK(get_double(&r, rp, "rope_theta", &c->rope_theta));
    double f = 1.0;
    if (ath_json_get(rp, "partial_rotary_factor"))
        ATH_CHECK(get_double(&r, rp, "partial_rotary_factor", &f));
    c->rope_dim = (int32_t)(c->head_dim * f);
    if (c->rope_dim < 2 || c->rope_dim % 2 || c->rope_dim > c->head_dim || c->rope_dim > c->ix_dim) {
        ath_log(ATH_LOG_ERROR, "config.json: rotary dimension %d does not fit heads of %d and %d", c->rope_dim,
                c->head_dim, c->ix_dim);
        return ATH_ERR_FORMAT;
    }
    return ATH_OK;
}

static ath_status parse_ple(const keys *k, ath_qwen4_config *c)
{
    const ath_json *ids = get(k, "ple_layer_ids", false);
    c->n_ple = 0;
    for (const ath_json *t = ids ? ath_json_first(ids) : NULL; t; t = t->next) {
        int64_t x;
        ATH_CHECK(to_int(k, "ple_layer_ids", t, 1, c->n_layers, &x));
        if (c->n_ple == ATH_QWEN4_MAX_PLE)
            return ATH_ERR_UNSUPPORTED;
        c->ple_layer[c->n_ple++] = (int32_t)x - 1;   /* the reference counts from 1 */
    }
    if (!c->n_ple)
        return ATH_OK;
    ATH_CHECK(get_int(k, "ple_embed_dim", 1, &c->ple_dim));
    ATH_CHECK(get_int(k, "ple_conv_kernel_size", 1, &c->ple_conv));
    ATH_CHECK(get_int(k, "ngram_size", 2, &c->ngram));
    ATH_CHECK(get_int(k, "heads_per_ngram", 1, &c->heads_per_ngram));
    ATH_CHECK(get_int(k, "make_ngram_vocab_size_divisible_by", 1, &c->ngram_divisor));
    ATH_CHECK(get_int(k, "split_ngram_parts", 1, &c->ngram_parts));
    int64_t x;
    ATH_CHECK(get_int_or(k, "ngram_vocab_size_base", 2, 0, &x));
    c->ngram_base = x;
    ATH_CHECK(get_int_or(k, "seed", 0, 1234, &c->seed));   /* the configuration's default */
    const int32_t heads = (c->ngram - 1) * c->heads_per_ngram;
    if (c->ngram > 8 || heads > 32 || c->ple_dim % heads || !c->ngram_base) {
        ath_log(ATH_LOG_ERROR, "config.json: n-gram embeddings of %d heads over %d dimensions are not supported",
                heads, c->ple_dim);
        return ATH_ERR_UNSUPPORTED;
    }
    return ATH_OK;
}

/* The FP8 checkpoint: quantization_config at the top level. */
static ath_status parse_quant(const ath_json *config, ath_qwen4_config *c)
{
    const ath_json *q = ath_json_get(config, "quantization_config");
    c->fp8_block = 0;
    if (!q)
        return ATH_OK;
    const keys k = {q, "quantization_config."};
    ATH_CHECK(expect_str(&k, "quant_method", "fp8", true));
    const ath_json *bs = get(&k, "weight_block_size", true);
    if (!bs || ath_json_count(bs) != 2)
        return ATH_ERR_FORMAT;
    int64_t b0, b1;
    ATH_CHECK(to_int(&k, "weight_block_size", ath_json_first(bs), 1, 4096, &b0));
    ATH_CHECK(to_int(&k, "weight_block_size", ath_json_first(bs)->next, 1, 4096, &b1));
    if (b0 != b1) {
        ath_log(ATH_LOG_ERROR, "config.json: FP8 blocks of %lld × %lld are not supported", (long long)b0,
                (long long)b1);
        return ATH_ERR_UNSUPPORTED;
    }
    c->fp8_block = (int32_t)b0;
    return ATH_OK;
}

ath_status ath_qwen4_config_parse(ath_qwen4_config *c, ath_arena *a, const ath_json *config)
{
    memset(c, 0, sizeof *c);
    const char *type = model_type(config);
    const ath_json *tc = ath_json_get(config, "text_config");
    const bool vl = type && strcmp(type, "qwen4_moe") == 0;
    if (vl && !tc) {
        ath_log(ATH_LOG_ERROR, "config.json: model_type qwen4_moe without text_config");
        return ATH_ERR_FORMAT;
    }
    const keys k = {vl ? tc : config, vl ? "text_config." : ""};
    c->prefix = vl ? "model.language_model." : "model.";

    ATH_CHECK(get_int(&k, "num_hidden_layers", 1, &c->n_layers));
    ATH_CHECK(get_int(&k, "hidden_size", 1, &c->hidden));
    ATH_CHECK(get_int(&k, "vocab_size", 1, &c->vocab));
    ATH_CHECK(get_double(&k, k.obj, "rms_norm_eps", &c->rms_eps));
    bool tie_top = false;
    ATH_CHECK(get_bool_or(&k, "tie_word_embeddings", false, &c->tie_embeddings));
    if (ath_json_get(config, "tie_word_embeddings"))
        ath_json_to_bool(ath_json_get(config, "tie_word_embeddings"), &tie_top);
    c->tie_embeddings = c->tie_embeddings || tie_top;
    const ath_json *eos = get(&k, "eos_token_id", true);
    if (!eos)
        return ATH_ERR_NOT_FOUND;
    int64_t e;
    ATH_CHECK(to_int(&k, "eos_token_id", ath_json_first(eos) ? ath_json_first(eos) : eos, 0, c->vocab - 1, &e));
    c->eos = (int32_t)e;
    ATH_CHECK(expect_str(&k, "hidden_act", "silu", true));
    ATH_CHECK(expect_str(&k, "output_gate_type", "sigmoid", true));
    ATH_CHECK(expect_str(&k, "mamba_ssm_dtype", "float32", false));
    bool bias = false;
    ATH_CHECK(get_bool_or(&k, "attention_bias", false, &bias));
    if (bias) {
        ath_log(ATH_LOG_ERROR, "config.json: attention_bias = true is not supported");
        return ATH_ERR_UNSUPPORTED;
    }

    ATH_CHECK(get_int(&k, "hc_count", 1, &c->hc));
    ATH_CHECK(get_int(&k, "hc_lowrank", 1, &c->hc_rank));

    ATH_CHECK(get_int(&k, "num_attention_heads", 1, &c->n_heads));
    ATH_CHECK(get_int(&k, "num_key_value_heads", 1, &c->n_kv_heads));
    ATH_CHECK(get_int(&k, "head_dim", 2, &c->head_dim));
    ATH_CHECK(get_int(&k, "indexer_n_heads", 1, &c->ix_heads));
    ATH_CHECK(get_int(&k, "indexer_kv_heads", 1, &c->ix_kv_heads));
    ATH_CHECK(get_int(&k, "indexer_head_dim", 2, &c->ix_dim));
    ATH_CHECK(get_int(&k, "indexer_compress_ratio", 1, &c->ix_ratio));
    ATH_CHECK(get_int(&k, "indexer_budget", 1, &c->ix_budget));
    if (c->n_heads % c->n_kv_heads || c->ix_kv_heads != 1 || c->ix_budget % c->ix_ratio) {
        ath_log(ATH_LOG_ERROR, "config.json: attention heads %d/%d, indexer %d key heads, budget %d of groups of %d",
                c->n_heads, c->n_kv_heads, c->ix_kv_heads, c->ix_budget, c->ix_ratio);
        return ATH_ERR_UNSUPPORTED;
    }
    ATH_CHECK(parse_rope(&k, c));

    ATH_CHECK(get_int(&k, "linear_num_key_heads", 1, &c->lin_k_heads));
    ATH_CHECK(get_int(&k, "linear_num_value_heads", 1, &c->lin_v_heads));
    ATH_CHECK(get_int(&k, "linear_key_head_dim", 1, &c->lin_k_dim));
    ATH_CHECK(get_int(&k, "linear_value_head_dim", 1, &c->lin_v_dim));
    ATH_CHECK(get_int(&k, "linear_conv_kernel_dim", 1, &c->conv_kernel));
    if (c->lin_v_heads % c->lin_k_heads)
        return ATH_ERR_UNSUPPORTED;

    ATH_CHECK(get_int(&k, "num_experts", 1, &c->n_experts));
    ATH_CHECK(get_int(&k, "num_experts_per_tok", 1, &c->n_active));
    ATH_CHECK(get_int(&k, "moe_intermediate_size", 1, &c->expert_inter));
    ATH_CHECK(get_int(&k, "shared_expert_intermediate_size", 1, &c->shared_inter));
    ATH_CHECK(get_bool_or(&k, "norm_topk_prob", true, &c->norm_topk));   /* the configuration's default */
    if (c->n_active > c->n_experts)
        return ATH_ERR_FORMAT;

    ATH_CHECK(parse_ple(&k, c));
    ATH_CHECK(parse_quant(config, c));
    int64_t nd;
    ATH_CHECK(get_int_or(&k, "mtp_num_hidden_layers", 0, 0, &nd));
    c->n_draft = (int32_t)nd;
    return parse_schedule(&k, c, a);
}
