/* dispatch.c: one entry point per op, which runs it where a forward pass
 * runs. See ops.h.
 *
 * The choice is the caller's: a device, or none for the CPU. Each
 * implementation checks that the tensors are on its side (ops_place), so a
 * tensor left on the wrong side is an error, never a silent copy: the
 * engine moves data before it runs ops (core/tensor.h, ath_tier).
 */
#include "ops/ops.h"

ath_status ath_embed(const ath_device *d, const ath_tensor *table, const ath_tensor *ids, ath_tensor *out)
{
    return d ? ath_embed_gpu(d, table, ids, out) : ath_embed_ref(table, ids, out);
}

ath_status ath_matmul(const ath_device *d, ath_pool *pool, const ath_tensor *x, const ath_tensor *w, ath_tensor *out)
{
    return d ? ath_matmul_gpu(d, x, w, out) : ath_matmul_fast(x, w, out, pool);
}

ath_status ath_rmsnorm(const ath_device *d, const ath_tensor *x, const ath_tensor *w, float w_offset, float eps,
                       ath_tensor *out)
{
    return d ? ath_rmsnorm_gpu(d, x, w, w_offset, eps, out) : ath_rmsnorm_ref(x, w, w_offset, eps, out);
}

ath_status ath_rmsnorm_gated(const ath_device *d, const ath_tensor *x, const ath_tensor *z, const ath_tensor *w,
                             float eps, ath_tensor *out)
{
    return d ? ath_rmsnorm_gated_gpu(d, x, z, w, eps, out) : ath_rmsnorm_gated_ref(x, z, w, eps, out);
}

ath_status ath_l2norm(const ath_device *d, const ath_tensor *x, float eps, ath_tensor *out)
{
    return d ? ath_l2norm_gpu(d, x, eps, out) : ath_l2norm_ref(x, eps, out);
}

ath_status ath_rope(const ath_device *d, const ath_tensor *x, const ath_tensor *pos, int32_t rope_dim, float theta,
                    ath_tensor *out)
{
    return d ? ath_rope_gpu(d, x, pos, rope_dim, theta, out) : ath_rope_ref(x, pos, rope_dim, theta, out);
}

ath_status ath_swiglu(const ath_device *d, const ath_tensor *gate, const ath_tensor *up, ath_tensor *out)
{
    return d ? ath_swiglu_gpu(d, gate, up, out) : ath_swiglu_ref(gate, up, out);
}

ath_status ath_sigmoid_mul(const ath_device *d, const ath_tensor *x, const ath_tensor *gate, ath_tensor *out)
{
    return d ? ath_sigmoid_mul_gpu(d, x, gate, out) : ath_sigmoid_mul_ref(x, gate, out);
}

ath_status ath_add(const ath_device *d, const ath_tensor *a, const ath_tensor *b, ath_tensor *out)
{
    return d ? ath_add_gpu(d, a, b, out) : ath_add_ref(a, b, out);
}

ath_status ath_attn(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                    const ath_tensor *pos, float scale, ath_dev_arena *scratch, ath_tensor *out)
{
    return d ? ath_attn_gpu(d, q, k, v, pos, scale, scratch, out) : ath_attn_ref(q, k, v, pos, scale, out);
}

ath_status ath_attn_idx(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                        const ath_tensor *idx, const ath_tensor *last, float scale, ath_dev_arena *scratch,
                        ath_tensor *out)
{
    return d ? ath_attn_idx_gpu(d, q, k, v, idx, last, scale, scratch, out)
             : ath_attn_idx_ref(q, k, v, idx, last, scale, out);
}

ath_status ath_index_select(const ath_device *d, const ath_tensor *q, const ath_tensor *w, const ath_tensor *comp,
                            const ath_tensor *pos, int64_t ratio, int64_t budget, ath_arena *host, ath_dev_arena *scratch, ath_tensor *idx,
                            ath_tensor *last)
{
    return d ? ath_index_select_gpu(d, q, w, comp, pos, ratio, budget, scratch, idx, last)
             : ath_index_select_ref(q, w, comp, pos, ratio, budget, host, idx, last);
}

ath_status ath_kv_store(const ath_device *d, const ath_tensor *x, const ath_tensor *pos, ath_tensor *cache,
                        ath_tensor *scale)
{
    return d ? ath_kv_store_gpu(d, x, pos, cache, scale) : ath_kv_store_ref(x, pos, cache, scale);
}

ath_status ath_kv_load(const ath_device *d, const ath_tensor *cache, const ath_tensor *scale, ath_tensor *out)
{
    return d ? ath_kv_load_gpu(d, cache, scale, out) : ath_kv_load_ref(cache, scale, out);
}

ath_status ath_attn_q8(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *ks,
                       const ath_tensor *v, const ath_tensor *vs, const ath_tensor *pos, float scale,
                       ath_dev_arena *scratch, ath_tensor *out)
{
    return d ? ath_attn_q8_gpu(d, q, k, ks, v, vs, pos, scale, scratch, out)
             : ath_attn_q8_ref(q, k, ks, v, vs, pos, scale, out);
}

ath_status ath_matmul_n(const ath_device *d, ath_pool *pool, const ath_tensor *x, int n, const ath_tensor *const *w,
                        ath_tensor *const *out)
{
    if (d)
        return ath_matmul_n_gpu(d, x, n, w, out);
    if (n < 1 || n > ATH_MATMUL_N_MAX || !w || !out)
        return ATH_ERR_INVALID_ARG;
    for (int i = 0; i < n; i++)
        ATH_CHECK(ath_matmul_fast(x, w[i], out[i], pool));
    return ATH_OK;
}

ath_status ath_scatter_rows(const ath_device *d, const ath_tensor *src, const ath_tensor *idx, ath_tensor *dst)
{
    return d ? ath_scatter_rows_gpu(d, src, idx, dst) : ath_scatter_rows_ref(src, idx, dst);
}

ath_status ath_conv(const ath_device *d, const ath_tensor *x, const ath_tensor *w, ath_tensor *state, ath_act act,
                    ath_tensor *out)
{
    return d ? ath_conv_gpu(d, x, w, state, act, out) : ath_conv_ref(x, w, state, act, out);
}

ath_status ath_conv_dilated(const ath_device *d, const ath_tensor *x, const ath_tensor *w, ath_tensor *state,
                            int64_t dilation, ath_act act, ath_tensor *out)
{
    return d ? ath_conv_dilated_gpu(d, x, w, state, dilation, act, out)
             : ath_conv_dilated_ref(x, w, state, dilation, act, out);
}

ath_status ath_rmsnorm_gated_act(const ath_device *d, const ath_tensor *x, const ath_tensor *z, const ath_tensor *w,
                                 ath_act act, float eps, ath_tensor *out)
{
    return d ? ath_rmsnorm_gated_act_gpu(d, x, z, w, act, eps, out) : ath_rmsnorm_gated_act_ref(x, z, w, act, eps, out);
}

ath_status ath_rmsnorm_groups(const ath_device *d, const ath_tensor *x, const ath_tensor *w, int64_t groups,
                              float w_offset, float eps, ath_tensor *out)
{
    return d ? ath_rmsnorm_groups_gpu(d, x, w, groups, w_offset, eps, out)
             : ath_rmsnorm_groups_ref(x, w, groups, w_offset, eps, out);
}

ath_status ath_act_scaled(const ath_device *d, const ath_tensor *x, ath_act act, float scale, float mult,
                          ath_tensor *out)
{
    return d ? ath_act_scaled_gpu(d, x, act, scale, mult, out) : ath_act_scaled_ref(x, act, scale, mult, out);
}

ath_status ath_hc_mix(const ath_device *d, const ath_tensor *m, const ath_tensor *n, int64_t groups, ath_tensor *out)
{
    return d ? ath_hc_mix_gpu(d, m, n, groups, out) : ath_hc_mix_ref(m, n, groups, out);
}

ath_status ath_hc_inject(const ath_device *d, const ath_tensor *x, const ath_tensor *y, const ath_tensor *w,
                         int64_t groups, ath_tensor *out)
{
    return d ? ath_hc_inject_gpu(d, x, y, w, groups, out) : ath_hc_inject_ref(x, y, w, groups, out);
}

ath_status ath_ple_gate(const ath_device *d, const ath_tensor *k, const ath_tensor *q, const ath_tensor *v,
                        int64_t groups, ath_tensor *out)
{
    return d ? ath_ple_gate_gpu(d, k, q, v, groups, out) : ath_ple_gate_ref(k, q, v, groups, out);
}

ath_status ath_ix_compress(const ath_device *d, const ath_tensor *keys, const ath_tensor *pos, int64_t ratio,
                           const ath_tensor *w, float w_offset, float eps, int32_t rope_dim, float theta,
                           int32_t rope_off, ath_tensor *comp)
{
    return d ? ath_ix_compress_gpu(d, keys, pos, ratio, w, w_offset, eps, rope_dim, theta, rope_off, comp)
             : ath_ix_compress_ref(keys, pos, ratio, w, w_offset, eps, rope_dim, theta, rope_off, comp);
}

ath_status ath_gdn_gates(const ath_device *d, const ath_tensor *a, const ath_tensor *b, const ath_tensor *a_log,
                         bool a_given, const ath_tensor *dt_bias, ath_tensor *g, ath_tensor *beta)
{
    return d ? ath_gdn_gates_gpu(d, a, b, a_log, a_given, dt_bias, g, beta)
             : ath_gdn_gates_ref(a, b, a_log, a_given, dt_bias, g, beta);
}

ath_status ath_gdn(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                   const ath_tensor *g, const ath_tensor *beta, float q_scale, float l2_eps, bool tiled,
                   ath_tensor *state, ath_dev_arena *scratch, ath_tensor *out)
{
    return d ? ath_gdn_gpu(d, q, k, v, g, beta, q_scale, l2_eps, tiled, state, scratch, out)
             : ath_gdn_ref(q, k, v, g, beta, q_scale, l2_eps, tiled, state, out);
}

ath_status ath_e4m3_quant(const ath_device *d, const ath_tensor *x, int64_t block, ath_tensor *out)
{
    return d ? ath_e4m3_quant_gpu(d, x, block, out) : ath_e4m3_quant_ref(x, block, out);
}

ath_status ath_wide_read(const ath_device *d, const ath_tensor *x, const ath_tensor *logits, ath_tensor *out)
{
    return d ? ath_wide_read_gpu(d, x, logits, out) : ath_wide_read_ref(x, logits, out);
}

ath_status ath_wide_read_rmsnorm(const ath_device *d, const ath_tensor *x, const ath_tensor *logits, const ath_tensor *w,
                                 float w_offset, float eps, ath_tensor *r, ath_tensor *out)
{
    return d ? ath_wide_read_rmsnorm_gpu(d, x, logits, w, w_offset, eps, r, out)
             : ath_wide_read_rmsnorm_ref(x, logits, w, w_offset, eps, r, out);
}

ath_status ath_wide_write(const ath_device *d, const ath_tensor *u, const ath_tensor *v, const ath_tensor *write,
                          const ath_tensor *retention, float max_forget, ath_tensor *x)
{
    return d ? ath_wide_write_gpu(d, u, v, write, retention, max_forget, x) : ath_wide_write_ref(u, v, write, retention, max_forget, x);
}

ath_status ath_layernorm(const ath_device *d, const ath_tensor *x, const ath_tensor *w, const ath_tensor *b, float eps,
                         ath_tensor *out)
{
    return d ? ath_layernorm_gpu(d, x, w, b, eps, out) : ath_layernorm_ref(x, w, b, eps, out);
}

ath_status ath_moe_route_sigmoid(const ath_device *d, const ath_tensor *logits, const ath_tensor *bias, float scale,
                                 ath_tensor *ids, ath_tensor *w)
{
    return d ? ath_moe_route_sigmoid_gpu(d, logits, bias, scale, ids, w) : ath_moe_route_sigmoid_ref(logits, bias, scale, ids, w);
}
