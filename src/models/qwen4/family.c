/* family.c: the qwen4 entry of the family registry (step C9). load() parses
 * the config, fills the dimensions and the layer schedule, binds the tensors
 * (weights.c) and declares the per-sequence state. The Makefile lists this
 * family in FAMILIES.
 */
#include "qwen4.h"

#include <string.h>

/* The state one sequence needs (contract, The state of a sequence): per
 * Gated DeltaNet layer the convolution's last inputs and the fp32
 * recurrent state; per attention layer the keys and values of every token,
 * the indexer's key of every token and the compressed key of every group;
 * per n-gram layer the last token ids and its convolution's last rows; the
 * draft head's layers as attention layers, and its input waiting for the
 * next token (the main model's branches at the last position, step C10). */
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
    for (int32_t i = 0; i < q->n_draft; i++) {
        const int32_t l = c->n_layers + i;
        ath_qwen4_layer *L = &q->draft[i];
        L->kv = STATE(.kind = ATH_STATE_KV, .layer = l, .per_token = 2 * kv);
        L->ix_keys = STATE(.kind = ATH_STATE_KV, .layer = l, .per_token = c->ix_dim);
        L->ix_tail = STATE(.kind = ATH_STATE_KV, .layer = l, .per_token = c->ix_dim / c->ix_ratio);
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
    /* the draft head's hidden rows: the main model's branches (step C10) */
    m->draft_width = c->hc * c->hidden;
    /* the draft head's layers (step C10) after the main ones, when bound */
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
    return declare_states(m, a, q);
}

/* ---- the experts in panels, in a file (step C11) ---------------------------- */

/* The routed experts' FP8 weights in panels (ath_fp8_pack): their kernel
 * then reads pair p of 16 rows in one load, with no transposes, for a token
 * and for a prompt alike. They are 32 GB for Qwen4-35B-A3B, so they live in
 * a file beside the checkpoint, written the first time and mapped from then
 * on, not in the process's memory: the kernel can drop the pages of a
 * mapped file under pressure and read them again, as the checkpoint's,
 * while a copy in anonymous memory could only go to swap (on a 64 GB
 * machine the copy and the checkpoint's pages passing through the cache
 * filled it). The file: a header page, then the panels of each packed
 * weight in param order. The header records the checkpoint's identity and
 * the panels' layout; a file that does not match is written again. */
#define PANELS_FILE "athanor-experts-p16.bin"
enum { PANELS_DATA = 4096, PANELS_BATCH = 64 << 20 };

typedef struct {
    char     magic[8];      /* "ath-p16"                                  */
    uint32_t layout;        /* ATH_FP8_PACK_LAYOUT                        */
    uint32_t n_weights;
    uint64_t data_bytes;
    uint64_t stamp;         /* ath_safetensors_stamp of the checkpoint    */
} panels_header;

/* The bytes of p's panels, 0 when it is not a routed expert's FP8 weight
 * that can be packed. */
static size_t panel_bytes(const ath_param *p)
{
    const bool expert = !(p->flags & ATH_P_UNUSED) &&
                        (p->role == ATH_ROLE_EXPERT_IN || p->role == ATH_ROLE_EXPERT_OUT || p->expert >= 0);
    return expert && p->t.dtype == ATH_DTYPE_F8_E4M3 ? ath_fp8_pack_bytes(&p->t) : 0;
}

static bool panels_match(const ath_file *f, const panels_header *h)
{
    return f->data && f->size == PANELS_DATA + h->data_bytes && memcmp(f->data, h, sizeof *h) == 0;
}

/* Write the file: each weight read from the checkpoint once (its pages then
 * dropped from the cache), packed into a batch, the batch appended. */
static ath_status panels_write(const ath_model *m, ath_pool *pool, const char *path, const panels_header *h)
{
    size_t cap = PANELS_BATCH;
    for (uint32_t i = 0; i < m->n_params; i++)
        cap = panel_bytes(&m->params[i]) > cap ? panel_bytes(&m->params[i]) : cap;
    ath_arena tmp;
    ath_arena_init(&tmp, 0);
    uint8_t *buf = ath_arena_alloc(&tmp, cap, 64);
    ath_file_out o = {.fd = -1};
    ath_status s = buf ? ath_file_out_open(&o, path) : ATH_ERR_NOMEM;
    if (s == ATH_OK) {   /* the header page */
        memset(buf, 0, PANELS_DATA);
        memcpy(buf, h, sizeof *h);
    }
    size_t used = PANELS_DATA;
    for (uint32_t i = 0; s == ATH_OK && i < m->n_params; i++) {
        const ath_param *p = &m->params[i];
        const size_t n = panel_bytes(p);
        if (!n)
            continue;
        if (used + n > cap) {
            s = ath_file_out_write(&o, buf, used);
            used = 0;
        }
        ath_safetensors_populate(&m->ckpt, &p->t);   /* its reads in one go */
        if (s == ATH_OK)
            s = ath_fp8_pack(&p->t, buf + used, pool);
        ath_safetensors_release(&m->ckpt, &p->t);
        used += n;
    }
    if (s == ATH_OK && used)
        s = ath_file_out_write(&o, buf, used);
    if (s == ATH_OK)
        s = ath_file_out_commit(&o);
    else
        ath_file_out_abort(&o);
    ath_arena_free(&tmp);
    return s;
}

/* packed8[i] for each routed expert's FP8 weight: its panels in the file,
 * mapped (m->cache) and its pages read now (as the checkpoint's experts
 * were, step C9). Nothing when there is no weight to pack, or when the file
 * can be neither read nor written (a read-only directory, a full disk):
 * then the experts are read from the checkpoint, a warning says so. */
static ath_status experts_in_panels(ath_model *m, ath_pool *pool, const uint8_t **packed8)
{
    panels_header h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, "ath-p16", 8);
    h.layout = ATH_FP8_PACK_LAYOUT;
    h.stamp = ath_safetensors_stamp(&m->ckpt);
    for (uint32_t i = 0; i < m->n_params; i++) {
        const size_t n = panel_bytes(&m->params[i]);
        h.n_weights += n > 0;
        h.data_bytes += n;
    }
    if (!h.n_weights || m->cache.data)
        return ATH_OK;
    char path[ATH_PATH_MAX];
    ATH_CHECK(ath_path_join(path, sizeof path, m->dir, PANELS_FILE));
    if (ath_file_exists(path) && ath_file_open(&m->cache, path) == ATH_OK && !panels_match(&m->cache, &h)) {
        ath_log(ATH_LOG_INFO, "qwen4: %s is from another checkpoint or layout: written again", path);
        ath_file_close(&m->cache);
    }
    if (!m->cache.data) {
        const double t0 = ath_clock_s();
        ath_log(ATH_LOG_INFO, "qwen4: the experts in panels, written once to %s (%.1f GB)", path,
                (double)(PANELS_DATA + h.data_bytes) / 1e9);
        ath_status s = panels_write(m, pool, path, &h);
        if (s == ATH_OK)
            s = ath_file_open(&m->cache, path);
        if (s != ATH_OK || !panels_match(&m->cache, &h)) {
            ath_log(ATH_LOG_WARN, "qwen4: no file of panels at %s: the experts are read from the checkpoint", path);
            ath_file_close(&m->cache);
            return ATH_OK;
        }
        ath_log(ATH_LOG_INFO, "qwen4: %u experts' weights in panels in %.1f s", h.n_weights, ath_clock_s() - t0);
    }
    const uint8_t *d = (const uint8_t *)m->cache.data + PANELS_DATA;
    ath_file_populate(&m->cache, d, h.data_bytes);
    for (uint32_t i = 0; i < m->n_params; i++) {
        const size_t n = panel_bytes(&m->params[i]);
        if (n)
            packed8[i] = d, d += n;
    }
    return ATH_OK;
}

/* Every bf16 matmul weight packed once (as Qwen3.5's, step C4): decode then
 * reads each panel of 16 outputs as one stream, and a prompt skips packing
 * them on every call. About 4.6 GB for Qwen4-35B-A3B (less when the dense
 * weights are in Q8_0, ath_model_quantize: those are in panels already).
 * The routed experts in panels, from their file (step C11, above). The
 * checkpoint's pages of a packed weight are released. Where the experts are
 * not in panels (no AVX512_BF16, no file) they stay in the checkpoint, their
 * pages mapped now: otherwise a decoded token faults in about a quarter of
 * a million of them the first time each is touched. */
ath_status ath_qwen4_prepare(ath_model *m, ath_arena *a, ath_pool *pool)
{
    ath_qwen4_model *q = m->family_data;
    if (q->packed)
        return ATH_OK;
    const uint32_t **packed = ath_arena_zalloc(a, (size_t)m->n_params * sizeof *packed, _Alignof(void *));
    const uint8_t **packed8 = ath_arena_zalloc(a, (size_t)m->n_params * sizeof *packed8, _Alignof(void *));
    if (!packed || !packed8)
        return ATH_ERR_NOMEM;
    ATH_CHECK(experts_in_panels(m, pool, packed8));
    for (uint32_t i = 0; i < m->n_params; i++) {
        const ath_param *p = &m->params[i];
        const bool matmul = p->role == ATH_ROLE_MIX_IN || p->role == ATH_ROLE_MIX_OUT || p->role == ATH_ROLE_MLP_IN ||
                            p->role == ATH_ROLE_MLP_OUT || p->role == ATH_ROLE_GATE || p->role == ATH_ROLE_ROUTER ||
                            p->role == ATH_ROLE_LM_HEAD;
        const bool expert = !(p->flags & ATH_P_UNUSED) && (p->role == ATH_ROLE_EXPERT_IN ||
                                                           p->role == ATH_ROLE_EXPERT_OUT || p->expert >= 0);
        if (packed8[i])   /* read from the file of panels */
            continue;
        if (expert && (p->t.dtype == ATH_DTYPE_F8_E4M3 || (p->flags & ATH_P_SCALE)))
            ath_safetensors_populate(&m->ckpt, &p->t);
        const size_t n = matmul && !(p->flags & (ATH_P_UNUSED | ATH_P_SCALE)) ? ath_matmul_pack_bytes(&p->t) : 0;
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
    q->packed8 = packed8;
    /* each injection weight ([hc_count, ·], a few rows) padded to 16 rows
     * and packed: hc_pre computes it with down in one call, its outputs in
     * the vector kernel's lanes (the same bits as one at a time) */
    const int32_t nl = q->c.n_layers + q->n_draft;
    for (int32_t l = 0; l < nl; l++) {
        ath_qwen4_layer *L = l < q->c.n_layers ? &q->layer[l] : &q->draft[l - q->c.n_layers];
        ath_qwen4_hc *hcs[2] = {&L->hc_attn, &L->hc_mlp};
        for (int i = 0; i < 2; i++) {
            ath_qwen4_hc *hc = hcs[i];
            const ath_tensor *w = hc->inject ? &hc->inject->t : NULL;
            if (!w || w->dtype != ATH_DTYPE_BF16 || w->ndim != 2 || w->shape[0] >= 16 || !ath_tensor_is_contiguous(w))
                continue;
            const int64_t K = w->shape[1];
            uint16_t *pad = ath_arena_zalloc(a, (size_t)(16 * K) * sizeof *pad, 64);
            if (!pad)
                return ATH_ERR_NOMEM;
            memcpy(pad, w->data, ath_tensor_nbytes(w));
            ath_tensor t;
            ATH_CHECK(ath_tensor_init(&t, ATH_DTYPE_BF16, 2, (int64_t[]){16, K}, pad, ATH_TIER_RAM));
            const size_t n = ath_matmul_pack_bytes(&t);
            void *d = n ? ath_arena_alloc(a, n, 64) : NULL;
            if (!n)
                continue;
            if (!d)
                return ATH_ERR_NOMEM;
            ATH_CHECK(ath_matmul_pack(&t, d, pool));
            hc->inject16 = t;
            hc->inject16_pairs = d;
        }
    }
    return ATH_OK;
}

const ath_family ath_family_qwen4 = {
    .name = "qwen4",
    .match = ath_qwen4_match,
    .load = load,
    .forward = ath_qwen4_forward,
    .prepare = ath_qwen4_prepare,
    .draft = ath_qwen4_draft,
    .pretokenize_regex = ath_qwen4_pretokenize_regex,
    .tokenizer_json = "tokenizer-compat/tokenizer.json",
    .pretokenize = ath_qwen4_pretokenize,
    .chat = ath_qwen4_chat,
    .parse = ath_qwen4_parse,
};
