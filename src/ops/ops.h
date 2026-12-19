/* ops.h: the numeric operators of athanor.
 *
 * Every op has a CPU reference, <op>_ref, written to be obviously correct and
 * never optimized: scalar loops, arithmetic and accumulation in fp32 (float),
 * one rounding to the output dtype at the end. GPU kernels (step 7) and
 * optional fast CPU paths are tested against these functions, which in turn
 * are tested against the reference implementation on real weights
 * (tests/test_golden.c). The math of each op follows docs/MODELS.md and
 * docs/contract/<model>.md; nothing here knows which model calls it.
 *
 * Conventions shared by every _ref function:
 *
 *   - Tensors are contiguous, row-major and host-addressable (tier RAM or
 *     PINNED). Activations and weights are f32 or bf16, in any combination;
 *     the dtype of each output tensor is the dtype the result is rounded to.
 *     Token ids and positions are i32.
 *   - "Rows" are the leading dimensions flattened: an op over the last
 *     dimension of [T, heads, d] treats it as T * heads rows of length d.
 *   - Where the reference implementation rounds an intermediate value to the
 *     activation dtype and the contract records it, the op does the same and
 *     says so (rmsnorm_gated, rope). Every other intermediate stays in fp32.
 *   - Outputs never alias inputs, except where stated.
 *   - Errors: ATH_ERR_INVALID_ARG for missing tensors or inconsistent shapes,
 *     ATH_ERR_TYPE for unsupported dtypes, ATH_ERR_UNSUPPORTED for tensors
 *     that are not in host memory or limits stated below, ATH_ERR_RANGE for
 *     token ids outside the table. The message is logged at error level.
 *
 * The device-dispatching entry points (one per op, choosing _ref, a fast CPU
 * path or a GPU kernel from where the tensors live) join this header with the
 * second implementation of an op, in step 7.
 */
#ifndef ATH_OPS_H
#define ATH_OPS_H

#include "core/arena.h"
#include "core/tensor.h"
#include "core/threads.h"

/* Activation fused into an op. */
typedef enum {
    ATH_ACT_NONE,
    ATH_ACT_SILU,     /* x * sigmoid(x) */
    ATH_ACT_SIGMOID   /* 1 / (1 + e^−x) (step C9) */
} ath_act;

/* ---- embed.c --------------------------------------------------------------- */

/* out[i, :] = table[ids[i], :].
 * table [V, H]; ids [n] i32, each in [0, V); out [n, H]. */
ath_status ath_embed_ref(const ath_tensor *table, const ath_tensor *ids, ath_tensor *out);

/* ---- matmul.c -------------------------------------------------------------- */

/* out = x · wᵀ: out[r, m] = Σ_k x[r, k] w[m, k], summed in order of k.
 * x [..., K]; w [M, K] (the layout of the checkpoint); out [..., M] with the
 * leading dimensions of x. x and out are f32 or bf16; w is f32, bf16, Q8_0
 * or Q8_0_P16 (step C11). A Q8_0 weight is summed block by block instead:
 * per block of 32 the terms in bf16 pairs (bf16 x) or in order (f32 x),
 * from zero, then acc = fma(scale, block sum, acc) (src/ops/matmul_q8.c);
 * every path and both layouts give the same bits. */
ath_status ath_matmul_ref(const ath_tensor *x, const ath_tensor *w, ath_tensor *out);

/* The same contract and the same bits as ath_matmul_ref, faster: several
 * outputs at a time per thread, spread over the threads of pool (NULL: the
 * calling thread only). With a scratch arena, on a CPU with AVX-512 and at
 * least 8 rows of x, tiles of 16 rows × 16 outputs in vector registers,
 * packed in scratch and released before returning (NULL: never). The CPU
 * forward pass uses it; src/ops/README.md, Fast CPU paths. ATH_NO_AVX512=1
 * in the environment turns the vector path off. */
ath_status ath_matmul_fast(const ath_tensor *x, const ath_tensor *w, ath_tensor *out, ath_pool *pool,
                           ath_arena *scratch);

/* A matmul weight and, if it has one, its copy packed for the vector paths
 * (step C4): the pairs of 16 rows interleaved, [M / 16][ceil(K / 2)][16]
 * 32-bit pairs (k, k + 1), the high half zero past K; the layout the tiles
 * path packs into scratch on every call, so a packed weight saves that, and
 * decode streams it in order. A weight without pairs (NULL) is packed per
 * call as before. */
typedef struct {
    const ath_tensor *w;       /* [M, K], the checkpoint layout */
    const uint32_t   *pairs;   /* NULL, or the packed copy       */
} ath_mm_weight;

/* Bytes of w's packed copy, or 0 if w is not packed: only a bf16 [M, K]
 * with M a multiple of 16, on a CPU with AVX512_BF16 (the packed copy
 * serves the paths that need it). */
size_t ath_matmul_pack_bytes(const ath_tensor *w);

/* Write w's packed copy into dst (ath_matmul_pack_bytes(w) bytes, aligned to
 * 64), on the threads of pool (NULL: the calling thread).
 * ATH_ERR_INVALID_ARG if w is not packed or dst is not aligned. */
ath_status ath_matmul_pack(const ath_tensor *w, void *dst, ath_pool *pool);

/* w (bf16 or f32 [M, K], contiguous) quantized into dst, a Q8_0 or
 * Q8_0_P16 tensor of the same shape (step C11), on the threads of pool: as
 * GGML's quantize_row_q8_0_ref, per block of 32 d = max |x| / 127 stored as
 * f16 and q = roundf(x / d) (0 for a block of zeros), so the bytes of a
 * llama.cpp Q8_0 from the same values. */
ath_status ath_q8_0_quantize(const ath_tensor *w, ath_tensor *dst, ath_pool *pool);

/* ath_matmul_fast on a weight that may be packed: the same bits. A Q8_0
 * weight (step C11) has no packed copy: Q8_0_P16 is the vector paths'
 * layout already, and a Q8_0 weight in GGUF's layout runs in scalar code. */
ath_status ath_matmul_fast_w(const ath_tensor *x, const ath_mm_weight *w, ath_tensor *out, ath_pool *pool,
                             ath_arena *scratch);

/* out[i] = x · w[rows[i]]ᵀ for i < n: x [1, K] and w [M, K], both bf16,
 * out n floats (step C6.5: a guess over part of the vocabulary reads the
 * rows of its extra ids). Each the contract's bf16 dot product, in pairs,
 * so the bits of those columns of ath_matmul_fast. ATH_ERR_TYPE for other
 * dtypes, ATH_ERR_RANGE for a row outside w. */
ath_status ath_matmul_rows_fast(const ath_tensor *x, const ath_tensor *w, const int32_t *rows, int32_t n, float *out,
                                ath_pool *pool);

/* out[i] = x · w[i]ᵀ for i < n (n at most 8), each with the contract and the
 * bits of ath_matmul_fast. In a decode step (bf16, fewer than 8 rows, a CPU
 * with AVX512_BF16) the n matmuls run as one run of the pool, which saves
 * the pool's start and end per matmul; otherwise one after the other
 * (step C3); a bf16 prompt of at least 256 rows runs them in one run too,
 * in blocks, and a bf16 prompt of 8 to 255 rows in tiles with x packed
 * once for all of them (step C5); otherwise one after the other. w[i] may
 * be packed (step C4). */
ath_status ath_matmul_fast_n(const ath_tensor *x, const ath_mm_weight *w, ath_tensor *const *out, int32_t n,
                             ath_pool *pool, ath_arena *scratch);

/* h = swiglu(x · gateᵀ, x · upᵀ): the same bits as ath_matmul_fast_n on
 * gate and up into tensors of h's dtype, then ath_swiglu_fast (step C5).
 * A bf16 prompt of at least 256 rows computes it in one pass, rounding each
 * block's gate and up outputs as they would be stored and writing only h;
 * otherwise in those three steps, with the two outputs in scratch. */
ath_status ath_matmul_swiglu_fast(const ath_tensor *x, const ath_mm_weight *gate, const ath_mm_weight *up,
                                  ath_tensor *h, ath_pool *pool, ath_arena *scratch);

/* ---- norm.c ---------------------------------------------------------------- */

/* RMSNorm over the last dimension:
 *   out = x / sqrt(mean(x²) + eps) · (w_offset + w)
 * w_offset 0 is the plain parameterization, 1 the zero-centered one (the
 * stored weight is w and the scale is 1 + w). x, out [..., D]; w [D]. */
ath_status ath_rmsnorm_ref(const ath_tensor *x, const ath_tensor *w, float w_offset, float eps,
                           ath_tensor *out);

/* Gated RMSNorm over the last dimension, SiLU gate, plain weight:
 *   n   = x / sqrt(mean(x²) + eps), rounded to the dtype of x
 *   out = (w · n) · silu(z)
 * The rounding of n is the reference's (contract, Gated RMSNorm).
 * x, z, out [..., D]; w [D]. */
ath_status ath_rmsnorm_gated_ref(const ath_tensor *x, const ath_tensor *z, const ath_tensor *w,
                                 float eps, ath_tensor *out);

/* RMSNorm over groups of the last dimension (step C9: Qwen4's residual of
 * groups branches): x [..., groups D] is normalized per group of D, group g
 * weighted by (w_offset + w[g D … (g + 1) D)); w [groups D]. groups 1 is
 * ath_rmsnorm_ref. */
ath_status ath_rmsnorm_groups_ref(const ath_tensor *x, const ath_tensor *w, int64_t groups, float w_offset,
                                  float eps, ath_tensor *out);

/* The gated RMSNorm with the gate act(z): ATH_ACT_SILU (Qwen3.5, as
 * ath_rmsnorm_gated_ref) or ATH_ACT_SIGMOID (Qwen4, step C9). */
ath_status ath_rmsnorm_gated_act_ref(const ath_tensor *x, const ath_tensor *z, const ath_tensor *w, ath_act act,
                                     float eps, ath_tensor *out);

/* L2 normalization over the last dimension: out = x / sqrt(Σ x² + eps).
 * x, out [..., D]. */
ath_status ath_l2norm_ref(const ath_tensor *x, float eps, ath_tensor *out);

/* The _fast versions below have the contract and the bits of their _ref
 * versions, with ranges of rows (or of channels, for the convolution) on the
 * threads of pool (NULL: the calling thread only). The CPU forward pass uses
 * them; src/ops/README.md, Fast CPU paths (step C2). */
ath_status ath_rmsnorm_fast(const ath_tensor *x, const ath_tensor *w, float w_offset, float eps,
                            ath_tensor *out, ath_pool *pool);
ath_status ath_rmsnorm_gated_fast(const ath_tensor *x, const ath_tensor *z, const ath_tensor *w,
                                  float eps, ath_tensor *out, ath_pool *pool);
ath_status ath_rmsnorm_groups_fast(const ath_tensor *x, const ath_tensor *w, int64_t groups, float w_offset,
                                   float eps, ath_tensor *out, ath_pool *pool);
ath_status ath_rmsnorm_gated_act_fast(const ath_tensor *x, const ath_tensor *z, const ath_tensor *w, ath_act act,
                                      float eps, ath_tensor *out, ath_pool *pool);
ath_status ath_l2norm_fast(const ath_tensor *x, float eps, ath_tensor *out, ath_pool *pool);

/* ---- rope.c ---------------------------------------------------------------- */

/* Rotary position embedding, rotate-half convention, on the first rope_dim
 * dimensions of every head; the other dimensions are copied. For a head
 * vector x at position p, with h = rope_dim / 2 and i in [0, h):
 *   f_i = 1 / theta^(2i / rope_dim),  c = cos(p f_i),  s = sin(p f_i)
 *   out[i]     = x[i] c − x[i + h] s
 *   out[i + h] = x[i + h] c + x[i] s
 * c and s are computed in fp32 and rounded to the dtype of x, like the
 * reference's cos/sin tables (contract, Full-attention layer).
 * x, out [T, heads, head_dim]; pos [T] i32; rope_dim even, <= head_dim. */
ath_status ath_rope_ref(const ath_tensor *x, const ath_tensor *pos, int32_t rope_dim, float theta,
                        ath_tensor *out);

/* As ath_rope_ref, tokens on the threads of pool (see the norms' _fast). */
ath_status ath_rope_fast(const ath_tensor *x, const ath_tensor *pos, int32_t rope_dim, float theta,
                         ath_tensor *out, ath_pool *pool);

/* ---- act.c ----------------------------------------------------------------- */

/* out = silu(gate) · up, elementwise. gate, up, out of the same shape. */
ath_status ath_swiglu_ref(const ath_tensor *gate, const ath_tensor *up, ath_tensor *out);

/* out = x · sigmoid(gate), elementwise. x, gate, out of the same shape. */
ath_status ath_sigmoid_mul_ref(const ath_tensor *x, const ath_tensor *gate, ath_tensor *out);

/* out = a + b, elementwise. a, b, out of the same shape; out may alias a or b. */
ath_status ath_add_ref(const ath_tensor *a, const ath_tensor *b, ath_tensor *out);

/* As the _ref versions above, elements on the threads of pool (see the
 * norms' _fast). */
ath_status ath_swiglu_fast(const ath_tensor *gate, const ath_tensor *up, ath_tensor *out, ath_pool *pool);
ath_status ath_sigmoid_mul_fast(const ath_tensor *x, const ath_tensor *gate, ath_tensor *out, ath_pool *pool);
ath_status ath_add_fast(const ath_tensor *a, const ath_tensor *b, ath_tensor *out, ath_pool *pool);

/* ---- attn.c ---------------------------------------------------------------- */

/* Causal softmax attention with grouped-query heads.
 *   q [T, nh, d], k [S, nkv, d], v [S, nkv, dv], out [T, nh, dv], S >= T,
 *   nh a multiple of nkv. The T queries are the last T of the S positions:
 *   query t sits at position S − T + t and sees keys 0 … S − T + t.
 *   Query head h reads key/value head h / (nh / nkv).
 *   out = Σ_j exp(s_j − max s) v_j / Σ_j exp(s_j − max s),  s_j = scale (q · k_j)
 * Scores, softmax and the weighted sum are fp32; dv <= ATH_ATTN_MAX_DV. */
#define ATH_ATTN_MAX_DV 1024
ath_status ath_attn_ref(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v, float scale,
                        ath_tensor *out);

/* The same contract and the same bits as ath_attn_ref, with the (query,
 * head) pairs spread over the threads of pool (NULL: the calling thread
 * only). With a scratch arena, on a CPU with AVX-512 and at least 16
 * queries, blocks of 16 queries in the lanes of vector registers, with keys
 * and values converted to fp32 in scratch and released before returning
 * (NULL: never). The CPU forward pass uses it; src/ops/README.md, Fast CPU
 * paths. ATH_NO_AVX512=1 in the environment turns the vector path off. */
ath_status ath_attn_fast(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v, float scale,
                         ath_tensor *out, ath_pool *pool, ath_arena *scratch);

/* ---- conv.c ---------------------------------------------------------------- */

/* Causal depthwise convolution over time, with a running state:
 *   xx = [state; x]   (K − 1 + T rows)
 *   out[t, c] = act(Σ_{j<K} w[c, j] xx[t + j, c])
 * so the last tap w[c, K − 1] multiplies the current input. Afterwards the
 * state holds the last K − 1 rows of xx: the inputs the next call needs.
 * x, out [T, C]; w [C, K] or [C, 1, K] (the checkpoint layout); state
 * [K − 1, C], read and overwritten (zero it at the start of a sequence). */
ath_status ath_conv_ref(const ath_tensor *x, const ath_tensor *w, ath_tensor *state, ath_act act,
                        ath_tensor *out);

/* The convolution with its taps dilation inputs apart (step C9: Qwen4's
 * n-gram layer): out[t, c] = act(Σ_{j<K} w[c, j] xx[t + j · dilation, c]),
 * state [(K − 1) · dilation, C]. dilation 1 is ath_conv_ref. */
ath_status ath_conv_dilated_ref(const ath_tensor *x, const ath_tensor *w, ath_tensor *state, int64_t dilation,
                                ath_act act, ath_tensor *out);
ath_status ath_conv_dilated_fast(const ath_tensor *x, const ath_tensor *w, ath_tensor *state, int64_t dilation,
                                 ath_act act, ath_tensor *out, ath_pool *pool);

/* As ath_conv_ref, channels on the threads of pool (see the norms' _fast). */
ath_status ath_conv_fast(const ath_tensor *x, const ath_tensor *w, ath_tensor *state, ath_act act,
                         ath_tensor *out, ath_pool *pool);

/* The convolution, its outputs rounded to rdt as ath_conv_fast would store
 * them in a tensor of that dtype, then the L2 norm of every head of dh
 * channels into out (f32 [T, C]), as ath_l2norm_ref (step C5): the same
 * bits as those two calls. A prompt on AVX-512 does both per token, the
 * convolution's row kept in a buffer; otherwise the two calls, with the
 * convolution's output in scratch. */
ath_status ath_conv_l2norm_fast(const ath_tensor *x, const ath_tensor *w, ath_tensor *state, ath_act act,
                                ath_dtype rdt, int64_t dh, float eps, ath_tensor *out, ath_pool *pool,
                                ath_arena *scratch);

/* ---- gdn.c ----------------------------------------------------------------- */

/* Gated DeltaNet gates, per token and value head:
 *   g    = −exp(a_log) · softplus(a + dt_bias)     (α = exp(g) is the decay, in (0, 1])
 *   beta = sigmoid(b)                              (the write strength)
 * softplus(x) = log(1 + exp(x)), and x itself above 20 (torch's threshold).
 * a, b, g, beta [T, nv]; a_log, dt_bias [nv]. */
ath_status ath_gdn_gates_ref(const ath_tensor *a, const ath_tensor *b, const ath_tensor *a_log,
                             const ath_tensor *dt_bias, ath_tensor *g, ath_tensor *beta);

/* The same contract and bits, the tokens spread over the threads of pool
 * (step C5: on the calling thread a 4096-token prompt's gates took about
 * 2.6 ms per layer). */
ath_status ath_gdn_gates_fast(const ath_tensor *a, const ath_tensor *b, const ath_tensor *a_log,
                              const ath_tensor *dt_bias, ath_tensor *g, ath_tensor *beta, ath_pool *pool);

/* Gated delta rule, recurrent form. For every token t and value head h, with
 * the state S [dk, dv] of that head:
 *   S ← exp(g_t) S
 *   u = Sᵀ k_t
 *   S ← S + k_t (beta_t (v_t − u))ᵀ
 *   out_t = Sᵀ (q_scale q_t)
 * q, k [T, nk, dk], already L2-normalized; v, out [T, nv, dv]; g, beta [T, nv];
 * state [nv, dk, dv] f32, read and updated in place (zero it at the start of
 * a sequence). Value head h reads query/key head h / (nv / nk). */
ath_status ath_gdn_ref(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                       const ath_tensor *g, const ath_tensor *beta, float q_scale,
                       ath_tensor *state, ath_tensor *out);

/* The same contract and the same bits as ath_gdn_ref, with the value heads
 * spread over the threads of pool (NULL: the calling thread only). The CPU
 * forward pass uses it; src/ops/README.md, Fast CPU paths. */
ath_status ath_gdn_fast(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                        const ath_tensor *g, const ath_tensor *beta, float q_scale,
                        ath_tensor *state, ath_tensor *out, ath_pool *pool);

/* ath_gdn_fast that also leaves the state after each token but the last in
 * steps, f32 [T − 1, nv, dk, dv] (NULL, or ignored for T = 1): the state a
 * pass of tokens 0 .. t would leave, bit for bit (step C7: a speculative
 * pass that keeps only its first tokens). */
ath_status ath_gdn_steps_fast(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                              const ath_tensor *g, const ath_tensor *beta, float q_scale,
                              ath_tensor *state, ath_tensor *out, ath_tensor *steps, ath_pool *pool);

/* ---- hc.c: Qwen4's residual of several branches (step C9) --------------------- */

/* out = act(scale · x) · mult elementwise, act NONE, SILU or SIGMOID, in
 * fp32, rounded once to out's dtype. With scale and mult powers of two this
 * is the reference's act(x / s) · m on bf16 tensors (both exact scalings). */
ath_status ath_act_ref(const ath_tensor *x, ath_act act, float scale, float mult, ath_tensor *out);
ath_status ath_act_fast(const ath_tensor *x, ath_act act, float scale, float mult, ath_tensor *out, ath_pool *pool);

/* The mix of a gated residual: out[r, i] = mean over g < groups of
 * round(m[r, g, i] · n[r, g, i]), the products rounded to bf16 when an
 * input is bf16, the mean in fp32, rounded once. m, n [..., groups D];
 * out [..., D]. */
ath_status ath_hc_mix_ref(const ath_tensor *m, const ath_tensor *n, int64_t groups, ath_tensor *out);
ath_status ath_hc_mix_fast(const ath_tensor *m, const ath_tensor *n, int64_t groups, ath_tensor *out,
                           ath_pool *pool);

/* A block's output into every branch: out[r, g, i] = x[r, g, i] +
 * round(y[r, i] · w[r, g]), the product rounded to bf16 when y or w is
 * bf16, the sum rounded to out's dtype. x, out [..., groups D] (out may be
 * x); y [..., D]; w [..., groups]. */
ath_status ath_hc_inject_ref(const ath_tensor *x, const ath_tensor *y, const ath_tensor *w, int64_t groups,
                             ath_tensor *out);
ath_status ath_hc_inject_fast(const ath_tensor *x, const ath_tensor *y, const ath_tensor *w, int64_t groups,
                              ath_tensor *out, ath_pool *pool);

/* The gate of Qwen4's n-gram embeddings, per row and group g (contract,
 * N-gram embeddings): s = Σ_i round(k_gi · q_gi) in fp32, rounded, divided
 * by √D, rounded; s = sign(s) · round(√max(|s|, 1e-6)); out_g = round(
 * round(sigmoid(s)) · v). k, q, out [..., groups D]; v [..., D]. */
ath_status ath_ple_gate_ref(const ath_tensor *k, const ath_tensor *q, const ath_tensor *v, int64_t groups,
                            ath_tensor *out);
ath_status ath_ple_gate_fast(const ath_tensor *k, const ath_tensor *q, const ath_tensor *v, int64_t groups,
                             ath_tensor *out, ath_pool *pool);

/* ---- moe.c: the router and FP8 weights (step C9) ------------------------------- */

/* The softmax router: per row of logits [T, E], softmax in fp32 over the E
 * experts, the k most likely (the lowest id first among equals) into idx
 * (i32 [T, k], most likely first) and their probabilities into weights
 * ([T, k]), renormalized to sum 1 if norm, rounded to weights' dtype. */
ath_status ath_moe_route_ref(const ath_tensor *logits, int32_t k, bool norm, ath_tensor *idx, ath_tensor *weights);
ath_status ath_moe_route_fast(const ath_tensor *logits, int32_t k, bool norm, ath_tensor *idx, ath_tensor *weights,
                              ath_pool *pool);

/* An FP8 weight w [M, K] (F8_E4M3) with scale [⌈M / block⌉, ⌈K / block⌉]
 * dequantized into out [M, K]: (w → f32) × (scale → f32), rounded to f32
 * then to out's dtype, as the reference loads an FP8 checkpoint on the CPU
 * (docs/contract/qwen4-35b-a3b.md). */
ath_status ath_fp8_dequant_ref(const ath_tensor *w8, const ath_tensor *scale, int64_t block, ath_tensor *out);
ath_status ath_fp8_dequant_fast(const ath_tensor *w8, const ath_tensor *scale, int64_t block, ath_tensor *out,
                                ath_pool *pool);

/* out = x · dequant(w)ᵀ, the weight dequantized to bf16 in scratch: the bits
 * of ath_matmul_ref against the dequantized weight. */
ath_status ath_matmul_fp8_ref(const ath_tensor *x, const ath_tensor *w8, const ath_tensor *scale, int64_t block,
                              ath_tensor *out, ath_arena *scratch);
/* packed (step C11): NULL, or w8's copy in panels (ath_fp8_pack), which the
 * vector path reads instead of w8 for any number of rows of x: the same
 * bits, and w8's pages are not touched. */
ath_status ath_matmul_fp8_fast(const ath_tensor *x, const ath_tensor *w8, const void *packed, const ath_tensor *scale,
                               int64_t block, ath_tensor *out, ath_pool *pool, ath_arena *scratch);

/* n FP8 matmuls out[i] = x[i] · dequant(w8[i])ᵀ (each as ath_matmul_fp8_fast,
 * the same bits), in one run of the pool when every one is a decode shape
 * (x of at most 8 bf16 rows; M a multiple of 16; K and block of 32): a MoE
 * layer's experts at once. Its list of jobs lives in scratch. */
ath_status ath_matmul_fp8_many(int32_t n, const ath_tensor *const *x, const ath_tensor *const *w8,
                               const void *const *packed, const ath_tensor *const *scale, int64_t block,
                               ath_tensor *const *out, ath_pool *pool, ath_arena *scratch);

/* An FP8 weight in panels (step C11), the layout of Q8_0_P16 without the
 * scales: [M / 16][K / 2][16][2], value k of row i of panel b at byte
 * 16 K b + 32 (k / 2) + 2 i + k mod 2, so that pair p of 16 rows is one
 * 32-byte load, the operand of one VDPBF16PS, as the bf16 pairs are
 * packed (ath_matmul_pack). Bytes of the copy (M · K), or 0 when w8 is not
 * packed: F8_E4M3 [M, K], M a multiple of 16 and K of 32, on a CPU with
 * AVX512_BF16. ath_fp8_pack writes it (dst aligned to 64) on the threads of
 * pool. A family's prepare packs its experts once (src/models/qwen4). */
size_t     ath_fp8_pack_bytes(const ath_tensor *w8);
ath_status ath_fp8_pack(const ath_tensor *w8, void *dst, ath_pool *pool);
/* The panels' layout, for a file that keeps them (src/models/qwen4): bump
 * it when the layout above changes, and such files become stale. */
#define ATH_FP8_PACK_LAYOUT 1

/* The indexer of Qwen4's sparse attention, for one query (step C9):
 * scores[g] = Σ_h relu(q_h · k_g) / √D in fp32 for the n_groups complete
 * groups (q [heads, D], k [groups, D]), then the budget groups of the
 * highest scores (all if fewer; the lowest id first among equal scores),
 * their ids into out in ascending order, their count into *n_out. scores
 * holds 2 n_groups floats (the second half is work space). */
ath_status ath_index_topk_ref(const ath_tensor *q, const ath_tensor *k, int64_t n_groups, int64_t budget,
                              int32_t *out, int64_t *n_out, float *scores);

/* ---- sample.c (step 5) ----------------------------------------------------- */

/* How the next token is chosen from the logits. The filters apply in the
 * order of transformers' logits warpers: temperature, top-k, top-p, min-p. */
typedef struct {
    float   temperature;   /* 0: greedy, the largest logit (the lowest id of equals)   */
    int32_t top_k;         /* keep the k most likely tokens; 0: all                   */
    float   top_p;         /* keep the most likely tokens until their probability
                            * reaches top_p (at least one); 1: all                    */
    float   min_p;         /* drop tokens less likely than min_p times the most
                            * likely one; 0: none                                     */
} ath_sampler;

/* One token id from logits [vocab] or [1, vocab] (f32 or bf16). u is a
 * uniform number in [0, 1) from the caller's generator (core/rng.h): the
 * token is where u falls in the cumulative distribution of the kept tokens,
 * ordered from the most likely (the lowest id first among equals), so the
 * op itself is deterministic. Greedy ignores u. Working memory (two arrays
 * of vocab entries) comes from scratch and is released before returning.
 * ATH_ERR_INVALID_ARG for temperature < 0, top_k < 0, top_p outside (0, 1]
 * or min_p outside [0, 1]. */
ath_status ath_sample_ref(const ath_tensor *logits, const ath_sampler *p, double u, ath_arena *scratch,
                          int32_t *out);

#endif /* ATH_OPS_H */
