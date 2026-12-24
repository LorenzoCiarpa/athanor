/* gpu_none.c: the kernel launchers (launch.h) in a build without a GPU
 * backend (`make`). Every _gpu op has checked its arguments when it gets
 * here; there is no device to run on.
 */
#include "ops/launch.h"

static ath_status none(const char *op)
{
    ath_log(ATH_LOG_ERROR, "%s: this build has no GPU backend (make cuda)", op);
    return ATH_ERR_UNSUPPORTED;
}

ath_status ath_embed_launch(const ath_device *d, const ath_tensor *table, const ath_tensor *ids, ath_tensor *out)
{
    (void)d, (void)table, (void)ids, (void)out;
    return none("embed");
}

ath_status ath_matmul_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, ath_tensor *out)
{
    (void)d, (void)x, (void)w, (void)out;
    return none("matmul");
}

ath_status ath_matmul_q8_0_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, ath_tensor *out)
{
    (void)d, (void)x, (void)w, (void)out;
    return none("matmul");
}

ath_status ath_norm_launch(const ath_device *d, ath_norm_kind kind, const ath_tensor *x, const ath_tensor *z,
                           const ath_tensor *w, float w_offset, float eps, ath_tensor *out)
{
    (void)d, (void)kind, (void)x, (void)z, (void)w, (void)w_offset, (void)eps, (void)out;
    return none("norm");
}

ath_status ath_rope_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *pos, int32_t rope_dim,
                           const float *freq, ath_tensor *out)
{
    (void)d, (void)x, (void)pos, (void)rope_dim, (void)freq, (void)out;
    return none("rope");
}

ath_status ath_elem_launch(const ath_device *d, ath_elem_kind kind, const ath_tensor *a, const ath_tensor *b,
                           ath_tensor *out)
{
    (void)d, (void)kind, (void)a, (void)b, (void)out;
    return none("elementwise op");
}

ath_status ath_attn_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                           const ath_tensor *pos, float scale, float *part, ath_tensor *out)
{
    (void)d, (void)q, (void)k, (void)v, (void)pos, (void)scale, (void)part, (void)out;
    return none("attn");
}

bool ath_attn_mma_fits(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                       const ath_tensor *out)
{
    (void)d, (void)q, (void)k, (void)v, (void)out;
    return false;
}

ath_status ath_attn_mma_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                               const ath_tensor *pos, float scale, ath_tensor *out)
{
    (void)d, (void)q, (void)k, (void)v, (void)pos, (void)scale, (void)out;
    return none("attn");
}

ath_status ath_conv_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, ath_tensor *state,
                           int64_t dilation, ath_act act, ath_tensor *out)
{
    (void)d, (void)x, (void)w, (void)state, (void)dilation, (void)act, (void)out;
    return none("conv");
}

ath_status ath_norm_groups_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, int64_t groups,
                                  float w_offset, float eps, ath_tensor *out)
{
    (void)d, (void)x, (void)w, (void)groups, (void)w_offset, (void)eps, (void)out;
    return none("rmsnorm_groups");
}

ath_status ath_act_launch(const ath_device *d, const ath_tensor *x, ath_act act, float scale, float mult,
                          ath_tensor *out)
{
    (void)d, (void)x, (void)act, (void)scale, (void)mult, (void)out;
    return none("act");
}

ath_status ath_index_select_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *w, const ath_tensor *comp,
                                   const ath_tensor *pos, int64_t ratio, int64_t budget, int64_t t0, int64_t n,
                                   float *scores, ath_tensor *idx, ath_tensor *last)
{
    (void)d, (void)q, (void)w, (void)comp, (void)pos, (void)ratio, (void)budget, (void)t0, (void)n, (void)scores, (void)idx,
        (void)last;
    return none("index_select");
}

ath_status ath_attn_idx_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                               const ath_tensor *idx, const ath_tensor *last, float scale, float *part,
                               ath_tensor *out)
{
    (void)d, (void)q, (void)k, (void)v, (void)idx, (void)last, (void)scale, (void)part, (void)out;
    return none("attn_idx");
}

ath_status ath_ix_compress_launch(const ath_device *d, const ath_tensor *keys, const ath_tensor *pos, int64_t ratio,
                                  const ath_tensor *w, float w_offset, float eps, int32_t rope_dim, const float *freq,
                                  int32_t rope_off, ath_tensor *comp)
{
    (void)d, (void)keys, (void)pos, (void)ratio, (void)w, (void)w_offset, (void)eps, (void)rope_dim, (void)freq,
        (void)rope_off, (void)comp;
    return none("ix_compress");
}

ath_status ath_hc_launch(const ath_device *d, ath_hc_kind kind, const ath_tensor *a, const ath_tensor *b,
                         const ath_tensor *c, int64_t groups, ath_tensor *out)
{
    (void)d, (void)kind, (void)a, (void)b, (void)c, (void)groups, (void)out;
    return none("hc");
}

ath_status ath_e4m3_quant_launch(const ath_device *d, const ath_tensor *x, int64_t block, ath_tensor *out)
{
    (void)d, (void)x, (void)block, (void)out;
    return none("e4m3_quant");
}

ath_status ath_wide_read_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *logits, ath_tensor *out)
{
    (void)d, (void)x, (void)logits, (void)out;
    return none("wide_read");
}

bool ath_wide_read_norm_fits(const ath_tensor *x, const ath_tensor *w, const ath_tensor *out)
{
    (void)x, (void)w, (void)out;
    return false;
}

ath_status ath_wide_read_norm_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *logits,
                                     const ath_tensor *w, float w_offset, float eps, ath_tensor *out)
{
    (void)d, (void)x, (void)logits, (void)w, (void)w_offset, (void)eps, (void)out;
    return none("wide_read_norm");
}

ath_status ath_wide_write_launch(const ath_device *d, const ath_tensor *u, const ath_tensor *v, const ath_tensor *write,
                          const ath_tensor *retention, float max_forget, ath_tensor *x)
{
    (void)d, (void)u, (void)v, (void)write, (void)retention, (void)max_forget, (void)x;
    return none("wide_write");
}

ath_status ath_layernorm_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, const ath_tensor *b, float eps,
                         ath_tensor *out)
{
    (void)d, (void)x, (void)w, (void)b, (void)eps, (void)out;
    return none("layernorm");
}

ath_status ath_moe_route_sigmoid_launch(const ath_device *d, const ath_tensor *logits, const ath_tensor *bias, float scale,
                                 ath_tensor *ids, ath_tensor *w)
{
    (void)d, (void)logits, (void)bias, (void)scale, (void)ids, (void)w;
    return none("moe_route_sigmoid");
}

ath_status ath_gdn_gates_launch(const ath_device *d, const ath_tensor *a, const ath_tensor *b,
                                const ath_tensor *a_log, bool a_given, const ath_tensor *dt_bias, ath_tensor *g,
                                ath_tensor *beta)
{
    (void)d, (void)a, (void)b, (void)a_log, (void)a_given, (void)dt_bias, (void)g, (void)beta;
    return none("gdn_gates");
}

ath_status ath_gdn_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                          const ath_tensor *g, const ath_tensor *beta, float q_scale, float l2_eps, bool tiled,
                          ath_tensor *state, ath_tensor *out)
{
    (void)d, (void)q, (void)k, (void)v, (void)g, (void)beta, (void)q_scale, (void)l2_eps, (void)tiled, (void)state,
        (void)out;
    return none("gdn");
}

ath_status ath_scatter_rows_launch(const ath_device *d, const ath_tensor *src, const ath_tensor *idx, ath_tensor *dst)
{
    (void)d, (void)src, (void)idx, (void)dst;
    return none("scatter_rows");
}

size_t ath_sample_launch_bytes(int64_t V, int32_t k)
{
    (void)V, (void)k;
    return 0;
}

ath_status ath_sample_launch(const ath_device *d, const ath_tensor *logits, const ath_sampler *p, int32_t k,
                             const double *u, void *work, int32_t *out)
{
    (void)d, (void)logits, (void)p, (void)k, (void)u, (void)work, (void)out;
    return none("sample");
}

ath_status ath_matmul_n_launch(const ath_device *d, const ath_tensor *x, int n, const ath_tensor *const *w,
                               ath_tensor *const *out)
{
    (void)d, (void)x, (void)n, (void)w, (void)out;
    return none("matmul");
}

bool ath_gemv_fits(const ath_tensor *x, const ath_tensor *w)
{
    (void)x, (void)w;
    return false;
}

ath_status ath_matmul_add_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, ath_tensor *out)
{
    (void)d, (void)x, (void)w, (void)out;
    return none("matmul_add");
}

bool ath_gemv_swiglu_fits(const ath_tensor *x, const ath_tensor *wg, const ath_tensor *wu)
{
    (void)x, (void)wg, (void)wu;
    return false;
}

ath_status ath_matmul_swiglu_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *wg,
                                    const ath_tensor *wu, ath_tensor *out)
{
    (void)d, (void)x, (void)wg, (void)wu, (void)out;
    return none("matmul_swiglu");
}

bool ath_gdn_chunk_fits(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                        const ath_tensor *g)
{
    (void)d, (void)q, (void)k, (void)v, (void)g;
    return false;
}

size_t ath_gdn_chunk_bytes(const ath_device *d, int64_t steps, int64_t dk, int64_t nv, int64_t dv)
{
    (void)d, (void)steps, (void)dk, (void)nv, (void)dv;
    return 0;
}

ath_status ath_gdn_chunk_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                                const ath_tensor *g, const ath_tensor *beta, float q_scale, float l2_eps, bool tiled,
                                ath_tensor *state, void *work, ath_tensor *out)
{
    (void)d, (void)q, (void)k, (void)v, (void)g, (void)beta, (void)q_scale, (void)l2_eps, (void)tiled, (void)state,
        (void)work, (void)out;
    return none("gdn");
}

bool ath_add_rmsnorm_fits(const ath_tensor *x, const ath_tensor *y, const ath_tensor *w)
{
    (void)x, (void)y, (void)w;
    return false;
}

ath_status ath_add_rmsnorm_launch(const ath_device *d, ath_tensor *x, const ath_tensor *y, const ath_tensor *w,
                                  float w_offset, float eps, ath_tensor *out)
{
    (void)d, (void)x, (void)y, (void)w, (void)w_offset, (void)eps, (void)out;
    return none("add_rmsnorm");
}

ath_status ath_moe_route_launch(const ath_device *d, const ath_tensor *logits, ath_tensor *ids, ath_tensor *w)
{
    (void)d, (void)logits, (void)ids, (void)w;
    return none("moe_route");
}

ath_status ath_moe_combine_launch(const ath_device *d, const ath_tensor *y, const ath_tensor *w, const ath_tensor *ys,
                                  const ath_tensor *sg, ath_tensor *out)
{
    (void)d, (void)y, (void)w, (void)ys, (void)sg, (void)out;
    return none("moe_combine");
}

ath_status ath_moe_experts_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *ids,
                                  const void *const *tab, ath_dtype wdt, int64_t n_experts, int64_t inter,
                                  ath_tensor *h, ath_tensor *y)
{
    (void)d, (void)x, (void)ids, (void)tab, (void)wdt, (void)n_experts, (void)inter, (void)h, (void)y;
    return none("moe_experts");
}

ath_status ath_moe_sort_launch(const ath_device *d, const ath_tensor *ids, int64_t n_experts, int32_t *count,
                               int32_t *start, int32_t *order)
{
    (void)d, (void)ids, (void)n_experts, (void)count, (void)start, (void)order;
    return none("moe_sort");
}

ath_status ath_moe_experts_list_launch(const ath_device *d, const ath_tensor *x, int64_t k, const int32_t *order,
                                       const int32_t *start, const int32_t *count, const int32_t *gid, int32_t G,
                                       const void *const *tab, const void *ring, size_t mb, ath_dtype wdt,
                                       int64_t n_experts, int64_t inter, ath_tensor *h, ath_tensor *y)
{
    (void)d, (void)x, (void)k, (void)order, (void)start, (void)count, (void)gid, (void)G, (void)tab, (void)ring;
    (void)mb, (void)wdt, (void)n_experts, (void)inter, (void)h, (void)y;
    return none("moe_experts_list");
}

bool ath_moe_experts_mma_fits(const ath_device *d, const ath_tensor *x, const ath_tensor *h, const ath_tensor *y,
                              ath_dtype wdt, int64_t inter)
{
    (void)d, (void)x, (void)h, (void)y, (void)wdt, (void)inter;
    return false;
}

ath_status ath_moe_experts_mma_launch(const ath_device *d, const ath_tensor *x, int64_t k, const int32_t *order,
                                      const int32_t *start, const int32_t *count, const int32_t *gid, int32_t G,
                                      const void *const *tab, const void *ring, size_t mb, int64_t n_experts,
                                      int64_t inter, ath_tensor *h, ath_tensor *y)
{
    (void)d, (void)x, (void)k, (void)order, (void)start, (void)count, (void)gid, (void)G, (void)tab, (void)ring;
    (void)mb, (void)n_experts, (void)inter, (void)h, (void)y;
    return none("moe_experts_mma");
}

ath_status ath_matmul_mxfp4_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, ath_tensor *out)
{
    (void)d, (void)x, (void)w, (void)out;
    return none("matmul_mxfp4");
}

ath_status ath_moe_fp4_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *ids, const void *const *tab,
                              int64_t n_experts, int64_t inter, ath_tensor *h, ath_tensor *y)
{
    (void)d, (void)x, (void)ids, (void)tab, (void)n_experts, (void)inter, (void)h, (void)y;
    return none("moe_fp4");
}

ath_status ath_moe_fp4_list_launch(const ath_device *d, const ath_tensor *x, int64_t k, const int32_t *order,
                                   const int32_t *start, const int32_t *count, const int32_t *gid, int32_t G,
                                   const void *const *tab, const void *ring, size_t mb, int64_t n_experts,
                                   int64_t inter, ath_tensor *h, ath_tensor *y)
{
    (void)d, (void)x, (void)k, (void)order, (void)start, (void)count, (void)gid, (void)G, (void)tab, (void)ring;
    (void)mb, (void)n_experts, (void)inter, (void)h, (void)y;
    return none("moe_fp4_list");
}

bool ath_moe_fp4_mma_fits(const ath_device *d, const ath_tensor *x, const ath_tensor *h, const ath_tensor *y,
                          int64_t inter)
{
    (void)d, (void)x, (void)h, (void)y, (void)inter;
    return false;
}

ath_status ath_moe_fp4_quant_launch(const ath_device *d, const ath_tensor *x, int64_t k, int64_t inter, ath_tensor *h)
{
    (void)d, (void)x, (void)k, (void)inter, (void)h;
    return none("moe_fp4_quant");
}

ath_status ath_moe_fp4_mma_launch(const ath_device *d, const ath_tensor *x, int64_t k, const int32_t *order,
                                  const int32_t *start, const int32_t *count, const int32_t *gid, int32_t G,
                                  const void *const *tab, const void *ring, size_t mb, int64_t n_experts,
                                  int64_t inter, ath_tensor *h, ath_tensor *y)
{
    (void)d, (void)x, (void)k, (void)order, (void)start, (void)count, (void)gid, (void)G, (void)tab, (void)ring;
    (void)mb, (void)n_experts, (void)inter, (void)h, (void)y;
    return none("moe_fp4_mma");
}

ath_status ath_moe_merge_launch(const ath_device *d, const ath_tensor *ids, const void *const *tab,
                                int64_t n_experts, const void *src, const uint32_t *count, const uint32_t *done,
                                ath_tensor *y)
{
    (void)d, (void)ids, (void)tab, (void)n_experts, (void)src, (void)count, (void)done, (void)y;
    return none("moe_merge");
}

ath_status ath_moe_bell_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *ids, const void *const *tab,
                               int64_t n_experts, uint32_t *count, void *x_out, ath_moe_bell *bell)
{
    (void)d, (void)x, (void)ids, (void)tab, (void)n_experts, (void)count, (void)x_out, (void)bell;
    return none("moe_bell");
}

ath_status ath_moe_bus_plan_launch(const ath_device *d, const ath_tensor *ids, const void *const *dev_tab,
                                   const void *const *bus_tab, int64_t n_experts, int32_t bus, const void **pass)
{
    (void)d, (void)ids, (void)dev_tab, (void)bus_tab, (void)n_experts, (void)bus, (void)pass;
    return none("moe_bus_plan");
}

ath_status ath_presence_launch(const ath_device *d, ath_tensor *logits, uint8_t *seen, const int32_t *token,
                               float penalty)
{
    (void)d, (void)logits, (void)seen, (void)token, (void)penalty;
    return none("presence");
}

ath_status ath_attn_q8_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *ks,
                              const ath_tensor *v, const ath_tensor *vs, const ath_tensor *pos, float scale,
                              float *part, ath_tensor *out)
{
    (void)d, (void)q, (void)k, (void)ks, (void)v, (void)vs, (void)pos, (void)scale, (void)part, (void)out;
    return none("attn_q8");
}

ath_status ath_kv_store_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *pos, ath_tensor *cache,
                               ath_tensor *scale)
{
    (void)d, (void)x, (void)pos, (void)cache, (void)scale;
    return none("kv_store");
}

ath_status ath_kv_load_launch(const ath_device *d, const ath_tensor *cache, const ath_tensor *scale, ath_tensor *out)
{
    (void)d, (void)cache, (void)scale, (void)out;
    return none("kv_load");
}
