/* launch.h: the kernel launchers, one per GPU op. Private to src/ops/.
 *
 * Each ath_<op>_gpu in ops.h checks its arguments in the op's .c file, with
 * the same code as ath_<op>_ref, then calls the launcher here, defined in
 * the op's .cu file in src/ops/cuda/: it makes the device current, queues
 * the kernels on the device's compute stream and returns. This header is
 * the boundary between the portable C of src/ops/ and the kernels, so it
 * stays at the root of the module. In a build without a GPU backend,
 * src/ops/gpu_none.c defines every launcher as a failure
 * (ATH_ERR_UNSUPPORTED).
 *
 * Launchers trust their arguments: shapes, dtypes and placement were
 * checked by the caller, and the limits below as well.
 */
#ifndef ATH_OPS_LAUNCH_H
#define ATH_OPS_LAUNCH_H

#include "backend/backend.h"
#include "ops/ops.h"

#ifdef __cplusplus
extern "C" {
#endif

ath_status ath_embed_launch(const ath_device *d, const ath_tensor *table, const ath_tensor *ids, ath_tensor *out);
ath_status ath_matmul_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, ath_tensor *out);
ath_status ath_matmul_q8_0_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, ath_tensor *out);
bool       ath_gemv_fits(const ath_tensor *x, const ath_tensor *w);
bool       ath_gemv_swiglu_fits(const ath_tensor *x, const ath_tensor *wg, const ath_tensor *wu);
ath_status ath_matmul_swiglu_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *wg,
                                    const ath_tensor *wu, ath_tensor *out);
ath_status ath_matmul_add_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, ath_tensor *out);
ath_status ath_matmul_n_launch(const ath_device *d, const ath_tensor *x, int n, const ath_tensor *const *w,
                               ath_tensor *const *out);

/* The norms share one kernel (norm.cu); RMS_GATED_SIG is the gated norm
 * with a sigmoid gate (step 16). */
typedef enum { ATH_NORM_RMS, ATH_NORM_RMS_GATED, ATH_NORM_L2, ATH_NORM_RMS_GATED_SIG } ath_norm_kind;
/* RMSNorm over groups of the last dimension, each its slice of w (step 16). */
ath_status ath_norm_groups_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, int64_t groups,
                                  float w_offset, float eps, ath_tensor *out);
bool       ath_add_rmsnorm_fits(const ath_tensor *x, const ath_tensor *y, const ath_tensor *w);
ath_status ath_add_rmsnorm_launch(const ath_device *d, ath_tensor *x, const ath_tensor *y, const ath_tensor *w,
                                  float w_offset, float eps, ath_tensor *out);
ath_status ath_norm_launch(const ath_device *d, ath_norm_kind kind, const ath_tensor *x, const ath_tensor *z,
                           const ath_tensor *w, float w_offset, float eps, ath_tensor *out);

/* freq[i], i < rope_dim / 2: the frequencies, computed on the host by
 * rope.c with the reference's own expression (rope.cu says why). */
ath_status ath_rope_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *pos, int32_t rope_dim,
                           const float *freq, ath_tensor *out);

/* The elementwise ops share one kernel (act.cu). */
typedef enum { ATH_ELEM_SWIGLU, ATH_ELEM_SIGMOID_MUL, ATH_ELEM_ADD } ath_elem_kind;
ath_status ath_elem_launch(const ath_device *d, ath_elem_kind kind, const ath_tensor *a, const ath_tensor *b,
                           ath_tensor *out);

/* part: NULL, or [T, nh, pieces, dv + 2] floats of device scratch for split-K
 * (pieces = ceil(S / ATH_ATTN_SPLIT)); pos may be NULL. */
ath_status ath_attn_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                           const ath_tensor *pos, float scale, float *part, ath_tensor *out);
/* The same over an int8 cache: k and v ATH_DTYPE_I8 with their row scales
 * ks and vs, read back in q's dtype (step 14). */
ath_status ath_attn_q8_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *ks,
                              const ath_tensor *v, const ath_tensor *vs, const ath_tensor *pos, float scale,
                              float *part, ath_tensor *out);
/* The int8 KV cache (kv.c, step 14). */
ath_status ath_kv_store_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *pos, ath_tensor *cache,
                               ath_tensor *scale);
ath_status ath_kv_load_launch(const ath_device *d, const ath_tensor *cache, const ath_tensor *scale,
                              ath_tensor *out);
/* Prompts on the tensor cores (attn_mma.cu, step 10): whether the kernel
 * takes these tensors on d (bf16, d == dv, a multiple of 16 up to 256, an
 * NVIDIA GPU of compute capability 8 or more), and the launch. */
bool       ath_attn_mma_fits(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                             const ath_tensor *out);
ath_status ath_attn_mma_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                               const ath_tensor *pos, float scale, ath_tensor *out);
ath_status ath_scatter_rows_launch(const ath_device *d, const ath_tensor *src, const ath_tensor *idx,
                                   ath_tensor *dst);
/* Sampling: k candidates (1: greedy); work is ath_sample_launch_bytes of
 * device memory. */
size_t     ath_sample_launch_bytes(int64_t V, int32_t k);
ath_status ath_presence_launch(const ath_device *d, ath_tensor *logits, uint8_t *seen, const int32_t *token,
                               float penalty);
ath_status ath_sample_launch(const ath_device *d, const ath_tensor *logits, const ath_sampler *p, int32_t k,
                             const double *u, void *work, int32_t *out);
ath_status ath_conv_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, ath_tensor *state,
                           int64_t dilation, ath_act act, ath_tensor *out);
/* Qwen4's residual (hc.cu, step 16): the scaled activation, and the mix,
 * the injection and the n-gram gate (a, b, c: m, n, -; x, y, w; k, q, v). */
ath_status ath_act_launch(const ath_device *d, const ath_tensor *x, ath_act act, float scale, float mult,
                          ath_tensor *out);
typedef enum { ATH_HC_MIX, ATH_HC_INJECT, ATH_HC_PLE_GATE } ath_hc_kind;
/* The indexer's compressed keys (index.cu, step 16); freq[i], i < rope_dim / 2. */
ath_status ath_ix_compress_launch(const ath_device *d, const ath_tensor *keys, const ath_tensor *pos, int64_t ratio,
                                  const ath_tensor *w, float w_offset, float eps, int32_t rope_dim, const float *freq,
                                  int32_t rope_off, ath_tensor *comp);
/* ath_index_select_gpu over queries [t0, t0 + n): scores [n, groups] floats. */
ath_status ath_index_select_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *w, const ath_tensor *comp,
                                   const ath_tensor *pos, int64_t ratio, int64_t budget, int64_t t0, int64_t n,
                                   float *scores, ath_tensor *idx, ath_tensor *last);
ath_status ath_attn_idx_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                               const ath_tensor *idx, const ath_tensor *last, float scale, float *part,
                               ath_tensor *out);
ath_status ath_hc_launch(const ath_device *d, ath_hc_kind kind, const ath_tensor *a, const ath_tensor *b,
                         const ath_tensor *c, int64_t groups, ath_tensor *out);
/* Mistral 5's small ops (wide.cu, step 19). */
ath_status ath_e4m3_quant_launch(const ath_device *d, const ath_tensor *x, int64_t block, ath_tensor *out);
ath_status ath_wide_read_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *logits, ath_tensor *out);
bool ath_wide_read_norm_fits(const ath_tensor *x, const ath_tensor *w, const ath_tensor *out);
ath_status ath_wide_read_norm_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *logits,
                                     const ath_tensor *w, float w_offset, float eps, ath_tensor *out);
ath_status ath_wide_write_launch(const ath_device *d, const ath_tensor *u, const ath_tensor *v, const ath_tensor *write,
                          const ath_tensor *retention, float max_forget, ath_tensor *x);
ath_status ath_layernorm_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, const ath_tensor *b, float eps,
                         ath_tensor *out);
ath_status ath_moe_route_sigmoid_launch(const ath_device *d, const ath_tensor *logits, const ath_tensor *bias, float scale,
                                 ath_tensor *ids, ath_tensor *w);
ath_status ath_gdn_gates_launch(const ath_device *d, const ath_tensor *a, const ath_tensor *b,
                                const ath_tensor *a_log, bool a_given, const ath_tensor *dt_bias, ath_tensor *g,
                                ath_tensor *beta);
ath_status ath_gdn_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                          const ath_tensor *g, const ath_tensor *beta, float q_scale, float l2_eps, bool tiled,
                          ath_tensor *state, ath_tensor *out);
/* The chunked form (gdn_chunk.cu, step 10): whether it takes these tensors
 * on d, the bytes of device memory it needs as work, and the launch. */
bool       ath_gdn_chunk_fits(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                              const ath_tensor *g);
size_t     ath_gdn_chunk_bytes(const ath_device *d, int64_t steps, int64_t dk, int64_t nv, int64_t dv);
ath_status ath_gdn_chunk_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                                const ath_tensor *g, const ath_tensor *beta, float q_scale, float l2_eps, bool tiled,
                                ath_tensor *state, void *work, ath_tensor *out);

/* MoE (moe.cu, step 12) */
ath_status ath_moe_route_launch(const ath_device *d, const ath_tensor *logits, ath_tensor *ids, ath_tensor *w);
ath_status ath_moe_combine_launch(const ath_device *d, const ath_tensor *y, const ath_tensor *w, const ath_tensor *ys,
                                  const ath_tensor *sg, ath_tensor *out);
ath_status ath_moe_experts_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *ids,
                                  const void *const *tab, ath_dtype wdt, int64_t n_experts, int64_t inter,
                                  ath_tensor *h, ath_tensor *y);
/* Step 17: the choices grouped by expert, and the experts of a group computed
 * over their choices only (src/ops/moe.c, experts streamed to the device). */
ath_status ath_moe_sort_launch(const ath_device *d, const ath_tensor *ids, int64_t n_experts, int32_t *count,
                               int32_t *start, int32_t *order);
ath_status ath_moe_experts_list_launch(const ath_device *d, const ath_tensor *x, int64_t k, const int32_t *order,
                                       const int32_t *start, const int32_t *count, const int32_t *gid, int32_t G,
                                       const void *const *tab, const void *ring, size_t mb, ath_dtype wdt,
                                       int64_t n_experts, int64_t inter, ath_tensor *h, ath_tensor *y);
/* The same on the tensor cores, for Q8_0_R16 experts and bf16 activations
 * (fits): within tolerance of the canonical order. */
bool       ath_moe_experts_mma_fits(const ath_device *d, const ath_tensor *x, const ath_tensor *h, const ath_tensor *y,
                                    ath_dtype wdt, int64_t inter);
ath_status ath_moe_experts_mma_launch(const ath_device *d, const ath_tensor *x, int64_t k, const int32_t *order,
                                      const int32_t *start, const int32_t *count, const int32_t *gid, int32_t G,
                                      const void *const *tab, const void *ring, size_t mb, int64_t n_experts,
                                      int64_t inter, ath_tensor *h, ath_tensor *y);
/* MXFP4 (mxfp4.cu, step 19): the matmul and the experts without a gate in
 * the canonical order; over a group's choices (ring: two matrices per
 * expert, up and down, mb bytes each); and the prompt path on the tensor
 * cores, whose activations ath_moe_fp4_quant_launch first quantizes into h
 * (mma_fits: bf16, whole tiles, h's rows with room, an sm_120 GPU). */
ath_status ath_matmul_mxfp4_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w, ath_tensor *out);
ath_status ath_moe_fp4_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *ids, const void *const *tab,
                              int64_t n_experts, int64_t inter, ath_tensor *h, ath_tensor *y);
ath_status ath_moe_fp4_list_launch(const ath_device *d, const ath_tensor *x, int64_t k, const int32_t *order,
                                   const int32_t *start, const int32_t *count, const int32_t *gid, int32_t G,
                                   const void *const *tab, const void *ring, size_t mb, int64_t n_experts,
                                   int64_t inter, ath_tensor *h, ath_tensor *y);
bool       ath_moe_fp4_mma_fits(const ath_device *d, const ath_tensor *x, const ath_tensor *h, const ath_tensor *y,
                                int64_t inter);
ath_status ath_moe_fp4_quant_launch(const ath_device *d, const ath_tensor *x, int64_t k, int64_t inter, ath_tensor *h);
ath_status ath_moe_fp4_mma_launch(const ath_device *d, const ath_tensor *x, int64_t k, const int32_t *order,
                                  const int32_t *start, const int32_t *count, const int32_t *gid, int32_t G,
                                  const void *const *tab, const void *ring, size_t mb, int64_t n_experts,
                                  int64_t inter, ath_tensor *h, ath_tensor *y);
ath_status ath_moe_merge_launch(const ath_device *d, const ath_tensor *ids, const void *const *tab,
                                int64_t n_experts, const void *src, const uint32_t *count, const uint32_t *done,
                                ath_tensor *y);
/* A chunk's bell (ops.h, ath_moe_record_begin), in pinned memory: rung is
 * the device's count of the steps that rang, written after ids (and x);
 * done the host's of those it answered, written after y. ath_moe_bell_launch
 * adds one to *count (device memory), writes ids, x into x_out when the
 * table lacks one of them, and rung. ath_moe_merge_launch with count and
 * done waits for *done == *count before it reads src; both NULL: no wait. */
typedef struct {
    uint32_t rung, pad0[15];
    uint32_t done, pad1[15];
    int32_t  ids[ATH_MOE_BELL_IDS];
} ath_moe_bell;
ath_status ath_moe_bell_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *ids, const void *const *tab,
                               int64_t n_experts, uint32_t *count, void *x_out, ath_moe_bell *bell);
/* The bus (ops.h, ATH_MOE_BUS_PICK): a pass's table of experts into pass,
 * from dev_tab and bus_tab, for the choices in ids (at most
 * ATH_MOE_BUS_CHOICES). */
ath_status ath_moe_bus_plan_launch(const ath_device *d, const ath_tensor *ids, const void *const *dev_tab,
                                   const void *const *bus_tab, int64_t n_experts, int32_t bus, const void **pass);

#ifdef __cplusplus
}
#endif

#endif /* ATH_OPS_LAUNCH_H */
