/* config.c: params.json of a Mistral 5 checkpoint → ath_m5_config.
 *
 * Keys the reference reads with a value athanor does not implement are
 * rejected, not ignored (docs/contract/mistral5-nano.md, Config).
 */
#include "mistral5.h"

#include <string.h>

/* The family is the hybrid pattern with Gated DeltaProduct mixers: no other
 * params.json has both. */
bool ath_m5_match(const ath_json *config)
{
    const char *s;
    return ath_json_to_str(ath_json_get(config, "hybrid_layer_pattern"), &s, NULL) == ATH_OK &&
           ath_json_get(config, "gdp") != NULL;
}

/* ---- typed reads with messages; path is dotted ---------------------------------- */

static ath_status fail(const char *path, const char *what)
{
    ath_log(ATH_LOG_ERROR, "params.json: %s %s", path, what);
    return ATH_ERR_UNSUPPORTED;
}

static ath_status get_int(const ath_json *p, const char *path, int32_t *out)
{
    int64_t x;
    if (ath_json_to_int(ath_json_path(p, path), &x) != ATH_OK || x < 1 || x > INT32_MAX)
        return fail(path, "must be a positive integer");
    *out = (int32_t)x;
    return ATH_OK;
}

static ath_status get_double(const ath_json *p, const char *path, double *out)
{
    if (ath_json_to_double(ath_json_path(p, path), out) != ATH_OK || !(*out > 0))
        return fail(path, "must be a positive number");
    return ATH_OK;
}

static ath_status expect_int(const ath_json *p, const char *path, int64_t want)
{
    int64_t x;
    if (ath_json_to_int(ath_json_path(p, path), &x) != ATH_OK || x != want)
        return fail(path, "has a value this family does not implement");
    return ATH_OK;
}

static ath_status expect_str(const ath_json *p, const char *path, const char *want)
{
    const char *s;
    if (ath_json_to_str(ath_json_path(p, path), &s, NULL) != ATH_OK || strcmp(s, want) != 0)
        return fail(path, "has a value this family does not implement");
    return ATH_OK;
}

static ath_status expect_bool(const ath_json *p, const char *path, bool want)
{
    bool b;
    if (ath_json_to_bool(ath_json_path(p, path), &b) != ATH_OK || b != want)
        return fail(path, "has a value this family does not implement");
    return ATH_OK;
}

static ath_status expect_none(const ath_json *p, const char *path)
{
    const ath_json *v = ath_json_path(p, path);
    return !v || v->type == ATH_JSON_NULL ? ATH_OK : fail(path, "is not supported");
}

/* ---- the layer pattern ---------------------------------------------------------- */

static ath_status parse_pattern(const ath_json *p, ath_m5_config *c, ath_arena *a)
{
    const char *s;
    size_t n;
    ATH_CHECK(ath_json_to_str(ath_json_get(p, "hybrid_layer_pattern"), &s, &n));
    ATH_CHECK(expect_int(p, "n_layers", (int64_t)n));
    c->block = ath_arena_alloc(a, n * sizeof *c->block, _Alignof(ath_m5_block));
    if (!c->block)
        return ATH_ERR_NOMEM;
    c->n_blocks = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] == 'M' || s[i] == '*') {
            c->block[c->n_blocks++] = (ath_m5_block){.mixer = s[i] == 'M' ? ATH_M5_GDP : ATH_M5_ATTENTION,
                                                     .mixer_at = (int32_t)i, .ffn_at = -1};
        } else if ((s[i] == 'E' || s[i] == '-') && i && (s[i - 1] == 'M' || s[i - 1] == '*')) {
            c->block[c->n_blocks - 1].ffn = s[i] == 'E' ? ATH_M5_MOE : ATH_M5_DENSE;
            c->block[c->n_blocks - 1].ffn_at = (int32_t)i;
        } else {
            return fail("hybrid_layer_pattern", "must be mixers (M, *), each with at most one FFN (E, -) after it");
        }
    }
    /* dsa.sharing: "full" at every attention sublayer (it has its own
     * indexer), "off" elsewhere; other values share indexers */
    const char *q;
    ATH_CHECK(ath_json_to_str(ath_json_path(p, "dsa.sharing"), &q, NULL));
    for (size_t i = 0; i < n; i++) {
        const char *want = s[i] == '*' ? "full" : "off";
        const size_t l = strlen(want);
        if (strncmp(q, want, l) != 0 || q[l] != (i + 1 < n ? ',' : '\0'))
            return fail("dsa.sharing", "must be 'full' at the attention sublayers and 'off' at the others");
        q += l + 1;
    }
    return ATH_OK;
}

/* The draft head: one layer, shaped as the main attention blocks with a MoE. */
static ath_status parse_draft(const ath_json *p, ath_m5_config *c)
{
    const ath_json *d = ath_json_get(p, "mtp");
    c->has_draft = d && d->type != ATH_JSON_NULL;
    if (!c->has_draft)
        return ATH_OK;
    ATH_CHECK(expect_int(p, "mtp.n_layers", 1));
    ATH_CHECK(expect_bool(p, "mtp.is_moe", true));
    ATH_CHECK(expect_bool(p, "mtp.shortcut_moe", true));
    ATH_CHECK(expect_str(p, "mtp.norm_strategy", "megatron"));
    ATH_CHECK(expect_str(p, "mtp.target_activation_layers", "-1"));
    ATH_CHECK(expect_str(p, "mtp.nope", "nope"));
    ATH_CHECK(expect_none(p, "mtp.ragged_attention"));
    ATH_CHECK(expect_int(p, "mtp.dsa.topk", c->ix_topk));
    ATH_CHECK(expect_int(p, "mtp.dsa.n_heads", c->ix_heads));
    ATH_CHECK(expect_int(p, "mtp.dsa.head_dim", c->ix_dim));
    ATH_CHECK(expect_bool(p, "mtp.dsa.fp8_indexer", true));
    return expect_bool(p, "mtp.dsa.fp8_kv_cache", false);
}

ath_status ath_m5_config_parse(ath_m5_config *c, ath_arena *a, const ath_json *p)
{
    memset(c, 0, sizeof *c);
    ATH_CHECK(get_int(p, "dim", &c->hidden));
    ATH_CHECK(get_int(p, "vocab_size", &c->vocab));
    ATH_CHECK(get_double(p, "norm_eps", &c->norm_eps));
    ATH_CHECK(expect_bool(p, "tied_embeddings", false));
    ATH_CHECK(expect_str(p, "layer_naming_convention", "megatron"));

    ATH_CHECK(get_int(p, "hidden_dim", &c->dense_inter));
    ATH_CHECK(expect_str(p, "ffn_type", "squared_relu"));
    ATH_CHECK(get_double(p, "squared_relu_tanh_clamp_scale", &c->act_clamp));

    ATH_CHECK(get_int(p, "n_heads", &c->n_heads));
    ATH_CHECK(get_int(p, "head_dim", &c->head_dim));
    ATH_CHECK(expect_int(p, "n_kv_heads", 1));
    ATH_CHECK(expect_str(p, "nope", "nope"));
    static const char *const none[] = {"ragged_attention", "softmax_tanh_gating", "llama_4_scaling", "q_lora_rank",
                                       "kv_lora_rank", "yarn", "kv_sharing", "gdp.decay.lower_bound",
                                       "residual.residual_discount"};
    for (size_t i = 0; i < ATH_ARRAY_LEN(none); i++)
        ATH_CHECK(expect_none(p, none[i]));

    ATH_CHECK(get_int(p, "dsa.topk", &c->ix_topk));
    ATH_CHECK(get_int(p, "dsa.n_heads", &c->ix_heads));
    ATH_CHECK(get_int(p, "dsa.head_dim", &c->ix_dim));
    ATH_CHECK(get_double(p, "dsa.norm_eps", &c->ix_eps));
    ATH_CHECK(expect_int(p, "dsa.rope_head_dim", 0));
    ATH_CHECK(expect_bool(p, "dsa.fp8_indexer", true));
    ATH_CHECK(expect_bool(p, "dsa.fp8_kv_cache", true));

    ATH_CHECK(get_int(p, "gdp.n_qk_heads", &c->gdp_heads));
    ATH_CHECK(expect_int(p, "gdp.n_v_heads", c->gdp_heads));
    ATH_CHECK(get_int(p, "gdp.qk_head_dim", &c->gdp_k_dim));
    ATH_CHECK(get_int(p, "gdp.v_head_dim", &c->gdp_v_dim));
    ATH_CHECK(get_int(p, "gdp.conv_kernel_size", &c->gdp_conv));
    ATH_CHECK(get_int(p, "gdp.num_householder", &c->gdp_steps));
    ATH_CHECK(expect_str(p, "gdp.output_gate", "mamba2"));
    ATH_CHECK(expect_str(p, "gdp.decay.activation", "softplus"));

    ATH_CHECK(get_int(p, "moe.num_experts", &c->n_experts));
    ATH_CHECK(get_int(p, "moe.num_experts_per_tok", &c->n_active));
    ATH_CHECK(get_int(p, "moe.expert_hidden_dim", &c->expert_inter));
    ATH_CHECK(get_int(p, "moe.expert_latent_dim", &c->latent));
    ATH_CHECK(get_double(p, "moe.routed_scale", &c->routed_scale));
    ATH_CHECK(expect_int(p, "moe.num_shared_experts", 1));
    ATH_CHECK(expect_int(p, "moe.num_expert_groups", 1));
    ATH_CHECK(expect_bool(p, "moe.expert_latent_rms_norm", true));
    ATH_CHECK(expect_bool(p, "moe.shortcut_moe_pos1", true));
    ATH_CHECK(expect_bool(p, "moe.use_load_balancing_bias", true));
    ATH_CHECK(expect_str(p, "moe.router_bias_space", "score"));
    ATH_CHECK(expect_str(p, "moe.renorm_strategy", "NORMALIZED_SIGMOID"));
    ATH_CHECK(expect_str(p, "moe.experts_fake_quant", "mxfp4"));
    if (c->n_active > c->n_experts)
        return fail("moe.num_experts_per_tok", "exceeds moe.num_experts");

    ATH_CHECK(expect_int(p, "residual.wide_residual.num_residuals", ATH_M5_STREAMS));
    ATH_CHECK(expect_bool(p, "residual.wide_residual.wide_embedding", false));
    ATH_CHECK(get_double(p, "residual.wide_residual.retention.max_forget", &c->max_forget));

    ATH_CHECK(expect_str(p, "quantization.qformat_weight", "fp8_e4m3"));
    ATH_CHECK(expect_str(p, "quantization.qformat_act", "fp8_e4m3"));
    ATH_CHECK(expect_bool(p, "quantization.qdynamic_act", true));
    ATH_CHECK(expect_int(p, "quantization.block_size_out", 1));
    ATH_CHECK(expect_int(p, "quantization.block_size_in", 32));
    c->qblock = 32;
    if (c->hidden % c->qblock || c->dense_inter % c->qblock || c->latent % c->qblock || c->expert_inter % c->qblock ||
        (c->n_heads * (int64_t)c->head_dim) % c->qblock)
        return fail("dim", "or another width is not a multiple of the quantization block");
    ATH_CHECK(parse_draft(p, c));
    return parse_pattern(p, c, a);
}
