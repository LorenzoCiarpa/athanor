/* tiny_qwen4.h: a tiny synthetic Qwen4 checkpoint for the test suites (step
 * C9). A config.json (model_type qwen4_moe, with an FP8 quantization_config)
 * and one model.safetensors with every tensor the config implies, in the
 * layout of the official FP8 checkpoint: routed experts one tensor per
 * expert and projection, F8_E4M3 with f32 scales per block of 4 × 4; the
 * n-gram tables in 2 F8 shards with one f32 scale; the hash's constants as
 * I64 buffers, computed here independently of the family; the rest bf16
 * (A_log and the Gated DeltaNet norm f32, as published). Values are
 * pseudo-random from a seed; header-only, like tiny.h.
 *
 * The dimensions: hidden 16, 2 branches of the residual, 4 layers (3 Gated
 * DeltaNet, 1 attention), attention 2 heads of 8 over 1 KV head (RoPE on 4
 * dimensions), an indexer of 2 heads of 8 with groups of 2 and a budget of
 * 64 tokens (dense for every test), 4 experts of width 8 with 2 chosen, a
 * shared expert of 8, n-gram embeddings at layer 1 (bigrams and trigrams, 2
 * tables each, rows of 4), vocabulary 32 with eos 31. With mtp, an MTP head
 * of one attention layer (the draft head, step C10); without, only one of
 * its tensors (an ignored group).
 */
#ifndef ATH_TEST_TINY_QWEN4_H
#define ATH_TEST_TINY_QWEN4_H

#include "util.h"

#include "model/model.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    Q4_H = 16, Q4_HC = 2, Q4_RANK = 8, Q4_LAYERS = 4, Q4_V = 32, Q4_EOS = 31,
    Q4_NH = 2, Q4_NKV = 1, Q4_HD = 8, Q4_IXH = 2, Q4_IXD = 8, Q4_IXR = 2, Q4_IXB = 64,
    Q4_LK = 2, Q4_LV = 4, Q4_DK = 4, Q4_DV = 4, Q4_K = 4,
    Q4_E = 4, Q4_TOPK = 2, Q4_IE = 8, Q4_IS = 8, Q4_BLOCK = 4,
    Q4_PLE_LAYER = 1, Q4_PLE_DIM = 16, Q4_PLE_CONV = 4, Q4_NGRAM = 3, Q4_HPN = 2, Q4_NG_BASE = 50,
    Q4_NG_DIV = 8, Q4_NG_PARTS = 2, Q4_SEED = 1234
};

typedef enum { Q4_BF16, Q4_F32, Q4_F8, Q4_I64 } q4_dtype;

typedef struct {
    char     hdr[1 << 16];
    size_t   hlen;
    uint64_t data;
    int      n;
    struct { uint64_t offset, n; q4_dtype dt; const int64_t *vals; } region[640];
    int      n_region;
    const char *pre;   /* the names of layers: <pre>layers.<l>. */
} q4_ckpt;

static inline void q4_put(q4_ckpt *k, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static inline void q4_put(q4_ckpt *k, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(k->hdr + k->hlen, sizeof k->hdr - k->hlen, fmt, ap);
    va_end(ap);
    if (n > 0)
        k->hlen = k->hlen + (size_t)n < sizeof k->hdr ? k->hlen + (size_t)n : sizeof k->hdr - 1;
}

static inline void q4_tensor(q4_ckpt *k, q4_dtype dt, const int64_t *vals, const char *name, int ndim, int64_t a,
                             int64_t b, int64_t c)
{
    static const char *const names[] = {"BF16", "F32", "F8_E4M3", "I64"};
    static const int sizes[] = {2, 4, 1, 8};
    const int64_t d[3] = {a, b, c};
    uint64_t n = 1;
    for (int i = 0; i < ndim; i++)
        n *= (uint64_t)d[i];
    k->region[k->n_region].offset = k->data;
    k->region[k->n_region].n = n;
    k->region[k->n_region].dt = dt;
    k->region[k->n_region].vals = vals;
    k->n_region++;
    q4_put(k, "%s\"%s\": {\"dtype\": \"%s\", \"shape\": [", k->n ? ", " : "", name, names[dt]);
    for (int i = 0; i < ndim; i++)
        q4_put(k, i ? ", %lld" : "%lld", (long long)d[i]);
    q4_put(k, "], \"data_offsets\": [%llu, %llu]}", (unsigned long long)k->data,
           (unsigned long long)(k->data + n * (uint64_t)sizes[dt]));
    k->data += n * (uint64_t)sizes[dt];
    k->n++;
}

/* The hash's constants, as the reference derives them (an implementation of
 * its own, not the family's). */
static inline uint64_t q4_splitmix64(uint64_t v)
{
    v += 0x9E3779B97F4A7C15ull;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
    return v ^ (v >> 31);
}

typedef struct {
    int64_t mult[Q4_NGRAM], size[(Q4_NGRAM - 1) * Q4_HPN], offset[(Q4_NGRAM - 1) * Q4_HPN], rows;
} q4_ngram;

static inline q4_ngram q4_ngram_constants(void)
{
    q4_ngram g;
    const uint64_t half = (uint64_t)(INT64_MAX / Q4_V) / 2;
    for (int i = 0; i < Q4_NGRAM; i++)
        g.mult[i] = (int64_t)(2 * (q4_splitmix64((uint64_t)Q4_SEED + 0x9E3779B97F4A7C15ull * (uint64_t)(i + 1)) % half) + 1);
    int64_t p = Q4_NG_BASE - 1, sum = 0;
    for (int h = 0; h < (Q4_NGRAM - 1) * Q4_HPN; h++) {
        for (bool prime = false; !prime;) {
            p++;
            prime = p > 1;
            for (int64_t q = 2; q * q <= p && prime; q++)
                prime = p % q != 0;
        }
        g.size[h] = p;
        g.offset[h] = sum;
        sum += p;
    }
    g.rows = (sum + Q4_NG_DIV - 1) / Q4_NG_DIV * Q4_NG_DIV;
    return g;
}

static inline void q4_layer(q4_ckpt *k, int l, const char *suffix, q4_dtype dt, int ndim, int64_t a, int64_t b,
                            int64_t c)
{
    char name[192];
    snprintf(name, sizeof name, "%slayers.%d.%s", k->pre, l, suffix);
    q4_tensor(k, dt, NULL, name, ndim, a, b, c);
}

static inline void q4_hc(q4_ckpt *k, const char *stem, bool inject)
{
    char name[192];
    const int64_t HCH = (int64_t)Q4_HC * Q4_H;
    snprintf(name, sizeof name, "%s.hc_norm.weight", stem);
    q4_tensor(k, Q4_BF16, NULL, name, 1, HCH, 0, 0);
    snprintf(name, sizeof name, "%s.input_mix_weight_down.weight", stem);
    q4_tensor(k, Q4_BF16, NULL, name, 2, Q4_RANK, HCH, 0);
    snprintf(name, sizeof name, "%s.input_mix_weight_up.weight", stem);
    q4_tensor(k, Q4_BF16, NULL, name, 2, HCH, Q4_RANK, 0);
    if (inject) {
        snprintf(name, sizeof name, "%s.block_inject_weight.weight", stem);
        q4_tensor(k, Q4_BF16, NULL, name, 2, Q4_HC, HCH, 0);
    }
}

static inline void q4_fp8(q4_ckpt *k, int l, const char *stem, int64_t rows, int64_t cols)
{
    char s[128];
    snprintf(s, sizeof s, "%s.weight", stem);
    q4_layer(k, l, s, Q4_F8, 2, rows, cols, 0);
    snprintf(s, sizeof s, "%s.weight_scale_inv", stem);
    q4_layer(k, l, s, Q4_F32, 2, (rows + Q4_BLOCK - 1) / Q4_BLOCK, (cols + Q4_BLOCK - 1) / Q4_BLOCK, 0);
}

/* Layer l's tensors under k->pre: its gated residuals, attention or Gated
 * DeltaNet, the MoE, and with ple its n-gram embeddings. */
static inline void q4_block(q4_ckpt *k, const q4_ngram *g, int l, bool attn, bool ple)
{
    const int64_t HCH = (int64_t)Q4_HC * Q4_H, key = Q4_LK * Q4_DK, val = Q4_LV * Q4_DV, conv = 2 * key + val;
    const int heads = (Q4_NGRAM - 1) * Q4_HPN;
    char stem[128];
    snprintf(stem, sizeof stem, "%slayers.%d.attn_hyper_connection", k->pre, l);
    q4_hc(k, stem, true);
    snprintf(stem, sizeof stem, "%slayers.%d.mlp_hyper_connection", k->pre, l);
    q4_hc(k, stem, true);
    if (attn) {
        q4_layer(k, l, "self_attn.q_proj.weight", Q4_BF16, 2, 2 * Q4_NH * Q4_HD, Q4_H, 0);
        q4_layer(k, l, "self_attn.k_proj.weight", Q4_BF16, 2, Q4_NKV * Q4_HD, Q4_H, 0);
        q4_layer(k, l, "self_attn.v_proj.weight", Q4_BF16, 2, Q4_NKV * Q4_HD, Q4_H, 0);
        q4_layer(k, l, "self_attn.o_proj.weight", Q4_BF16, 2, Q4_H, Q4_NH * Q4_HD, 0);
        q4_layer(k, l, "self_attn.q_norm.weight", Q4_BF16, 1, Q4_HD, 0, 0);
        q4_layer(k, l, "self_attn.k_norm.weight", Q4_BF16, 1, Q4_HD, 0, 0);
        q4_layer(k, l, "self_attn.indexer.index_qk_proj.weight", Q4_BF16, 2, (Q4_IXH + 1) * Q4_IXD, Q4_H, 0);
        q4_layer(k, l, "self_attn.indexer.q_layernorm.weight", Q4_BF16, 1, Q4_IXD, 0, 0);
        q4_layer(k, l, "self_attn.indexer.k_layernorm.weight", Q4_BF16, 1, Q4_IXD, 0, 0);
    } else {
        q4_layer(k, l, "linear_attn.in_proj_qkv.weight", Q4_BF16, 2, conv, Q4_H, 0);
        q4_layer(k, l, "linear_attn.in_proj_z.weight", Q4_BF16, 2, val, Q4_H, 0);
        q4_layer(k, l, "linear_attn.in_proj_a.weight", Q4_BF16, 2, Q4_LV, Q4_H, 0);
        q4_layer(k, l, "linear_attn.in_proj_b.weight", Q4_BF16, 2, Q4_LV, Q4_H, 0);
        q4_layer(k, l, "linear_attn.conv1d.weight", Q4_BF16, 3, conv, 1, Q4_K);
        q4_layer(k, l, "linear_attn.A_log", Q4_F32, 1, Q4_LV, 0, 0);
        q4_layer(k, l, "linear_attn.dt_bias", Q4_BF16, 1, Q4_LV, 0, 0);
        q4_layer(k, l, "linear_attn.norm.weight", Q4_F32, 1, Q4_DV, 0, 0);
        q4_layer(k, l, "linear_attn.out_proj.weight", Q4_BF16, 2, Q4_H, val, 0);
    }
    q4_layer(k, l, "mlp.gate.weight", Q4_BF16, 2, Q4_E, Q4_H, 0);
    for (int e = 0; e < Q4_E; e++) {
        char s[96];
        snprintf(s, sizeof s, "mlp.experts.%d.gate_proj", e);
        q4_fp8(k, l, s, Q4_IE, Q4_H);
        snprintf(s, sizeof s, "mlp.experts.%d.up_proj", e);
        q4_fp8(k, l, s, Q4_IE, Q4_H);
        snprintf(s, sizeof s, "mlp.experts.%d.down_proj", e);
        q4_fp8(k, l, s, Q4_H, Q4_IE);
    }
    q4_layer(k, l, "mlp.shared_expert.gate_proj.weight", Q4_BF16, 2, Q4_IS, Q4_H, 0);
    q4_layer(k, l, "mlp.shared_expert.up_proj.weight", Q4_BF16, 2, Q4_IS, Q4_H, 0);
    q4_layer(k, l, "mlp.shared_expert.down_proj.weight", Q4_BF16, 2, Q4_H, Q4_IS, 0);
    q4_layer(k, l, "mlp.shared_expert_gate.weight", Q4_BF16, 2, 1, Q4_H, 0);
    if (ple) {
        for (int s = 0; s < Q4_NG_PARTS; s++) {
            char name[128];
            snprintf(name, sizeof name, "ple.ple_embedding.ngram_embedding.shard_%d.weight", s);
            q4_layer(k, l, name, Q4_F8, 2, g->rows / Q4_NG_PARTS, Q4_PLE_DIM / heads, 0);
        }
        q4_layer(k, l, "ple.ple_embedding.ngram_embedding.weight_scale", Q4_F32, 1, 1, 0, 0);
        q4_layer(k, l, "ple.key_proj.weight", Q4_BF16, 2, HCH, Q4_PLE_DIM, 0);
        q4_layer(k, l, "ple.value_proj.weight", Q4_BF16, 2, Q4_H, Q4_PLE_DIM, 0);
        q4_layer(k, l, "ple.norm_key.weight", Q4_BF16, 1, HCH, 0, 0);
        q4_layer(k, l, "ple.norm_query.weight", Q4_BF16, 1, HCH, 0, 0);
        q4_layer(k, l, "ple.norm_conv.weight", Q4_BF16, 1, HCH, 0, 0);
        q4_layer(k, l, "ple.conv1d.weight", Q4_BF16, 3, HCH, 1, Q4_PLE_CONV);
    }
}

static inline void q4_tensors(q4_ckpt *k, const q4_ngram *g, bool mtp)
{
    const int64_t HCH = (int64_t)Q4_HC * Q4_H;
    const int heads = (Q4_NGRAM - 1) * Q4_HPN;
    k->pre = "model.language_model.";
    {   /* the I64 buffers first: the data section stays aligned for them */
        const int l = Q4_PLE_LAYER;
        char name[192];
        snprintf(name, sizeof name, "model.language_model.layers.%d.ple.ple_embedding.layer_multipliers", l);
        q4_tensor(k, Q4_I64, g->mult, name, 1, Q4_NGRAM, 0, 0);
        snprintf(name, sizeof name, "model.language_model.layers.%d.ple.ple_embedding.ngram_heads_vocab_sizes", l);
        q4_tensor(k, Q4_I64, g->size, name, 1, heads, 0, 0);
        snprintf(name, sizeof name, "model.language_model.layers.%d.ple.ple_embedding.ngram_heads_offsets", l);
        q4_tensor(k, Q4_I64, g->offset, name, 1, heads, 0, 0);
    }
    q4_tensor(k, Q4_BF16, NULL, "model.language_model.embed_tokens.weight", 2, Q4_V, Q4_H, 0);
    q4_tensor(k, Q4_BF16, NULL, "lm_head.weight", 2, Q4_V, Q4_H, 0);
    q4_hc(k, "model.language_model.hyper_connection_mixer", false);
    for (int l = 0; l < Q4_LAYERS; l++)
        q4_block(k, g, l, l == 3, l == Q4_PLE_LAYER);
    if (!mtp) {
        q4_tensor(k, Q4_BF16, NULL, "mtp.fc_hidden.weight", 2, Q4_H, Q4_H, 0);   /* an ignored group */
        return;
    }
    q4_tensor(k, Q4_BF16, NULL, "mtp.pre_fc_norm_embedding.weight", 1, Q4_H, 0, 0);
    q4_tensor(k, Q4_BF16, NULL, "mtp.fc_embedding.weight", 2, Q4_H, Q4_H, 0);
    q4_tensor(k, Q4_BF16, NULL, "mtp.pre_fc_norm_hidden.weight", 1, HCH, 0, 0);
    q4_tensor(k, Q4_BF16, NULL, "mtp.fc_hidden.weight", 2, Q4_H, Q4_H, 0);
    q4_hc(k, "mtp.hyper_connection_mixer", false);
    k->pre = "mtp.";
    q4_block(k, g, 0, true, false);
}

static inline void q4_fill(const q4_ckpt *k, unsigned char *data, uint64_t seed)
{
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    for (int r = 0; r < k->n_region; r++)
        for (uint64_t i = 0; i < k->region[r].n; i++) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            const float v = (float)(x >> 40) / (float)(1 << 24) - 0.5f;
            unsigned char *at = data + k->region[r].offset;
            uint32_t u;
            switch (k->region[r].dt) {
            case Q4_BF16:
                memcpy(&u, &v, 4);
                memcpy(at + 2 * i, &(uint16_t){(uint16_t)(u >> 16)}, 2);
                break;
            case Q4_F32: {   /* scales and A_log positive-ish: 0.02 … 0.1 for scales */
                const float s = 0.06f + 0.08f * v;
                memcpy(at + 4 * i, &s, 4);
                break;
            }
            case Q4_F8: {
                uint8_t b = (uint8_t)(x >> 32);
                if ((b & 0x7f) == 0x7f)
                    b ^= 1;   /* never NaN */
                at[i] = b;
                break;
            }
            case Q4_I64: {
                int64_t w = k->region[r].vals[i];
                memcpy(at + 8 * i, &w, 8);
                break;
            }
            }
        }
}

static inline void q4_config(char *out, size_t cap, int budget)
{
    snprintf(out, cap,
             "{\"architectures\": [\"Tiny\"], \"model_type\": \"qwen4_moe\", \"tie_word_embeddings\": false, "
             "\"quantization_config\": {\"quant_method\": \"fp8\", \"weight_block_size\": [%d, %d]}, "
             "\"text_config\": {\"model_type\": \"qwen4_moe_text\", \"num_hidden_layers\": %d, \"hidden_size\": %d, "
             "\"vocab_size\": %d, \"rms_norm_eps\": 1e-06, \"eos_token_id\": %d, \"hidden_act\": \"silu\", "
             "\"output_gate_type\": \"sigmoid\", \"tie_word_embeddings\": false, \"hc_count\": %d, \"hc_lowrank\": %d, "
             "\"num_attention_heads\": %d, \"num_key_value_heads\": %d, \"head_dim\": %d, \"attention_bias\": false, "
             "\"rope_parameters\": {\"rope_type\": \"default\", \"rope_theta\": 10000, \"partial_rotary_factor\": 0.5, "
             "\"mrope_section\": [1, 1, 0], \"mrope_interleaved\": true}, "
             "\"indexer_n_heads\": %d, \"indexer_kv_heads\": 1, \"indexer_head_dim\": %d, \"indexer_compress_ratio\": %d, "
             "\"indexer_budget\": %d, \"linear_num_key_heads\": %d, \"linear_num_value_heads\": %d, "
             "\"linear_key_head_dim\": %d, \"linear_value_head_dim\": %d, \"linear_conv_kernel_dim\": %d, "
             "\"num_experts\": %d, \"num_experts_per_tok\": %d, \"moe_intermediate_size\": %d, "
             "\"shared_expert_intermediate_size\": %d, \"ple_layer_ids\": [%d], \"ple_embed_dim\": %d, "
             "\"ple_conv_kernel_size\": %d, \"ngram_size\": %d, \"heads_per_ngram\": %d, \"ngram_vocab_size_base\": %d, "
             "\"make_ngram_vocab_size_divisible_by\": %d, \"split_ngram_parts\": %d, \"mtp_num_hidden_layers\": 1, "
             "\"layer_types\": [\"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\"]}}",
             Q4_BLOCK, Q4_BLOCK, Q4_LAYERS, Q4_H, Q4_V, Q4_EOS, Q4_HC, Q4_RANK, Q4_NH, Q4_NKV, Q4_HD, Q4_IXH, Q4_IXD,
             Q4_IXR, budget, Q4_LK, Q4_LV, Q4_DK, Q4_DV, Q4_K, Q4_E, Q4_TOPK, Q4_IE, Q4_IS, Q4_PLE_LAYER + 1, Q4_PLE_DIM,
             Q4_PLE_CONV, Q4_NGRAM, Q4_HPN, Q4_NG_BASE, Q4_NG_DIV, Q4_NG_PARTS);
}

/* Write the tiny Qwen4 into d and open it; with bad_constants, one of the
 * hash's multipliers off by one (the constants check); budget: the
 * indexer's (Q4_IXB: dense for every test); mtp: with the draft head. */
static inline ath_status open_tiny_qwen4_opts(ath_arena *a, ath_model *m, tmpdir *d, uint64_t seed,
                                              bool bad_constants, int budget, bool mtp)
{
    static q4_ckpt k;   /* 64 KiB of header: not on the stack */
    memset(&k, 0, sizeof k);
    q4_ngram g = q4_ngram_constants();
    if (bad_constants)
        g.mult[1]++;
    q4_put(&k, "{");
    q4_tensors(&k, &g, mtp);
    q4_put(&k, "}");
    const size_t padded = (k.hlen + 7) & ~(size_t)7, total = 8 + padded + (size_t)k.data;
    unsigned char *file = calloc(1, total);
    if (!file || !tmpdir_make(d)) {
        free(file);
        return ATH_ERR_IO;
    }
    for (int i = 0; i < 8; i++)
        file[i] = (unsigned char)((uint64_t)padded >> (8 * i));
    memcpy(file + 8, k.hdr, k.hlen);
    memset(file + 8 + k.hlen, ' ', padded - k.hlen);
    q4_fill(&k, file + 8 + padded, seed);
    char cfg[4096];
    q4_config(cfg, sizeof cfg, budget);
    const bool ok = tmpdir_write(d, "model.safetensors", file, total) && tmpdir_write(d, "config.json", cfg, strlen(cfg));
    free(file);
    return ok ? ath_model_open(m, a, d->path) : ATH_ERR_IO;
}

static inline ath_status open_tiny_qwen4_budget(ath_arena *a, ath_model *m, tmpdir *d, uint64_t seed,
                                                bool bad_constants, int budget)
{
    return open_tiny_qwen4_opts(a, m, d, seed, bad_constants, budget, false);
}

static inline ath_status open_tiny_qwen4(ath_arena *a, ath_model *m, tmpdir *d, uint64_t seed, bool bad_constants)
{
    return open_tiny_qwen4_opts(a, m, d, seed, bad_constants, Q4_IXB, false);
}

#endif /* ATH_TEST_TINY_QWEN4_H */
