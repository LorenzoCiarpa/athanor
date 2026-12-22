/* wide.cu: the small ops of Mistral 5's blocks on the GPU (step 19). See
 * ops.h and wide.c, whose expressions the kernels repeat in the same order.
 *
 * e4m3_quant: a thread per element, blocks of 128 threads; the largest
 * magnitude of a group of 32 over its warp, of longer groups over their
 * warps through shared memory: the reference's bits (integers and exact
 * scalings). wide_read, wide_write: a thread per output element of a stream.
 * layernorm: a block per row, the two sums over its threads (k_block_sum).
 * route_sigmoid: a warp per token, the scores of experts l, l + 32, ... in
 * lane l's registers; the choice as the reference's, the lower index first.
 */
#include "ops/cuda/kernel.cuh"
#include "ops/mxfp4.h"
#include "ops/ops.h"

#define WT 128                /* threads per block */

static __device__ __forceinline__ float k_sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

static __global__ void quant_kernel(const void *x, int xdt, int group, void *out, int odt, int64_t n)
{
    __shared__ uint32_t top[WT / ATH_WARP];
    const int warp = threadIdx.x / ATH_WARP, lane = threadIdx.x % ATH_WARP, gw = group / ATH_WARP;
    for (int64_t e = (int64_t)blockIdx.x * WT + threadIdx.x; e - threadIdx.x < n; e += (int64_t)gridDim.x * WT) {
        const float v = e < n ? k_ld(x, xdt, e) : 0.0f;
        uint32_t a = __float_as_uint(v) & 0x7fffffffu;
#pragma unroll
        for (int m = ATH_WARP / 2; m > 0; m >>= 1) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, a, m);
            a = o > a ? o : a;
        }
        if (gw > 1) {
            if (lane == 0)
                top[warp] = a;
            __syncthreads();
            for (int w = warp / gw * gw; w < (warp / gw + 1) * gw; w++)
                a = top[w] > a ? top[w] : a;
            __syncthreads();
        }
        const ath_fp4_sa s = ath_fp4_block(a);
        if (e < n)
            k_st(out, odt, e, (float)ath_fp4_act(v, s.inv) * (s.d * 2.0f));
    }
}

extern "C" ath_status ath_e4m3_quant_launch(const ath_device *d, const ath_tensor *x, int64_t block, ath_tensor *out)
{
    const int64_t n = ath_tensor_numel(x);
    if (n == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    quant_kernel<<<k_blocks(n, WT), WT, 0, k_stream(d)>>>(x->data, x->dtype, (int)block, out->data, out->dtype, n);
    return ath_gpu_launched("quant_kernel");
}

static __global__ void read_kernel(const void *x, int xdt, const void *l, int ldt, void *out, int odt, int64_t D,
                                   int S, int64_t n)
{
    float w[ATH_WIDE_MAX];
#pragma unroll
    for (int s = 0; s < ATH_WIDE_MAX; s++)
        w[s] = s < S ? k_round(xdt, k_sigmoid(k_ld(l, ldt, s))) : 0.0f;
    K_FOR(e, n) {
        const int64_t t = e / D, i = e % D;
        float a = __fmul_rn(w[0], k_ld(x, xdt, t * S * D + i));
#pragma unroll
        for (int s = 1; s < ATH_WIDE_MAX; s++)
            if (s < S)
                a = __fmaf_rn(w[s], k_ld(x, xdt, (t * S + s) * D + i), a);
        k_st(out, odt, e, a);
    }
}

extern "C" ath_status ath_wide_read_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *logits,
                                           ath_tensor *out)
{
    const int64_t n = ath_tensor_numel(out);
    if (n == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    read_kernel<<<k_blocks(n, 256), 256, 0, k_stream(d)>>>(x->data, x->dtype, logits->data, logits->dtype, out->data,
                                                           out->dtype, out->shape[1], (int)logits->shape[0], n);
    return ath_gpu_launched("wide_read");
}

static __global__ void write_kernel(const void *u, int udt, const void *v, const void *wl, int wdt, const void *rl,
                                    int rdt, float forget, void *x, int xdt, int64_t D, int S, int64_t n)
{
    float w[ATH_WIDE_MAX], k[ATH_WIDE_MAX];
#pragma unroll
    for (int s = 0; s < ATH_WIDE_MAX; s++) {
        w[s] = s < S ? __fmul_rn(2.0f, k_sigmoid(k_ld(wl, wdt, s))) : 0.0f;
        k[s] = s < S ? __fsub_rn(1.0f, __fmul_rn(forget, k_sigmoid(-k_ld(rl, rdt, s)))) : 0.0f;
    }
    K_FOR(e, n) {
        const int64_t t = e / D, i = e % D;
        float a = k_ld(u, udt, e);
        if (v)
            a = __fadd_rn(a, k_ld(v, udt, e));
#pragma unroll
        for (int s = 0; s < ATH_WIDE_MAX; s++)
            if (s < S) {
                const int64_t at = (t * S + s) * D + i;
                k_st(x, xdt, at, __fmaf_rn(k[s], k_ld(x, xdt, at), __fmul_rn(w[s], a)));
            }
    }
}

extern "C" ath_status ath_wide_write_launch(const ath_device *d, const ath_tensor *u, const ath_tensor *v,
                                            const ath_tensor *write, const ath_tensor *retention, float max_forget,
                                            ath_tensor *x)
{
    const int64_t n = ath_tensor_numel(u);
    if (n == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    write_kernel<<<k_blocks(n, 256), 256, 0, k_stream(d)>>>(
        u->data, u->dtype, v ? v->data : NULL, write->data, write->dtype, retention->data, retention->dtype,
        max_forget, x->data, x->dtype, u->shape[1], (int)write->shape[0], n);
    return ath_gpu_launched("wide_write");
}

static __global__ void ln_kernel(const void *x, int xdt, const void *w, int wdt, const void *b, int bdt, float eps,
                                 void *out, int odt, int64_t D)
{
    __shared__ float part[ATH_WARP];
    const int64_t base = (int64_t)blockIdx.x * D;
    float m = 0.0f, ss = 0.0f;
    for (int64_t i = threadIdx.x; i < D; i += WT)
        m += k_ld(x, xdt, base + i);
    m = k_block_sum(m, part) / (float)D;
    for (int64_t i = threadIdx.x; i < D; i += WT) {
        const float c = k_ld(x, xdt, base + i) - m;
        ss += c * c;
    }
    const float inv = 1.0f / sqrtf(k_block_sum(ss, part) / (float)D + eps);
    for (int64_t i = threadIdx.x; i < D; i += WT)
        k_st(out, odt, base + i, __fmaf_rn((k_ld(x, xdt, base + i) - m) * inv, k_ld(w, wdt, i), k_ld(b, bdt, i)));
}

extern "C" ath_status ath_layernorm_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w,
                                           const ath_tensor *b, float eps, ath_tensor *out)
{
    const int64_t D = x->shape[x->ndim - 1], rows = ath_tensor_numel(x) / D;
    if (rows == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    ln_kernel<<<(unsigned)rows, WT, 0, k_stream(d)>>>(x->data, x->dtype, w->data, w->dtype, b->data, b->dtype, eps,
                                                      out->data, out->dtype, D);
    return ath_gpu_launched("layernorm");
}

/* n <= 32 PER experts. */
template <int PER>
static __global__ void sroute_kernel(const void *logits, int ldt, const float *bias, float scale, int32_t *ids,
                                     void *w, int wdt, int64_t T, int n, int k)
{
    const int lane = threadIdx.x % ATH_WARP;
    const int64_t t = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / ATH_WARP;
    if (t >= T)
        return;
    float p[PER], key[PER];
#pragma unroll
    for (int q = 0; q < PER; q++) {
        const int e = lane + q * ATH_WARP;
        p[q] = e < n ? k_sigmoid(k_ld(logits, ldt, t * n + e)) : 0.0f;
        key[q] = e < n ? __fadd_rn(p[q], bias[e]) : 0.0f;
    }
    int32_t pick[ATH_MOE_MAX_K];
    float pp[ATH_MOE_MAX_K], ps = 0.0f;
    uint32_t taken = 0;
    for (int j = 0; j < k; j++) {
        float bv = -INFINITY, bp = 0.0f;
        int32_t bi = INT32_MAX;
#pragma unroll
        for (int q = 0; q < PER; q++)
            if (lane + q * ATH_WARP < n && !(taken >> q & 1u) && (bi == INT32_MAX || key[q] > bv)) {
                bv = key[q], bp = p[q];
                bi = lane + q * ATH_WARP;
            }
        for (int m = ATH_WARP / 2; m > 0; m >>= 1) {
            const float ov = ath_shfl_xor(bv, m), op = ath_shfl_xor(bp, m);
            const int32_t oi = ath_shfl_xor(bi, m);
            if (oi != INT32_MAX && (bi == INT32_MAX || ov > bv || (ov == bv && oi < bi)))
                bv = ov, bp = op, bi = oi;
        }
        if (bi % ATH_WARP == lane)
            taken |= 1u << (bi / ATH_WARP);
        pick[j] = bi;
        pp[j] = bp;
        ps = __fadd_rn(ps, bp);
    }
    if (lane != 0)
        return;
    for (int j = 0; j < k; j++) {
        int r = 0;
        for (int i = 0; i < k; i++)
            r += pick[i] < pick[j];
        ids[t * k + r] = pick[j];
        k_st(w, wdt, t * k + r, __fmul_rn(__fdiv_rn(pp[j], ps), scale));
    }
}

extern "C" ath_status ath_moe_route_sigmoid_launch(const ath_device *d, const ath_tensor *logits,
                                                   const ath_tensor *bias, float scale, ath_tensor *ids,
                                                   ath_tensor *w)
{
    const int64_t T = logits->shape[0], n = logits->shape[1];
    if (T == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    (n <= 512 ? sroute_kernel<16> : sroute_kernel<ATH_ROUTE_SIGMOID_MAX / 32>)
        <<<(unsigned)((T * ATH_WARP + 127) / 128), 128, 0, k_stream(d)>>>(
            logits->data, logits->dtype, (const float *)bias->data, scale, (int32_t *)ids->data, w->data, w->dtype, T,
            (int)n, (int)ids->shape[1]);
    return ath_gpu_launched("sroute_kernel");
}
