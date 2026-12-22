/* hc.cu: the elementwise ops of Qwen4's residual on the GPU (step 16): the
 * scaled activation, the mix of the branches, the injection into them, the
 * n-gram gate. See ops.h and hc.c, whose expressions the kernels repeat in
 * the same order (the products rounded where the reference rounds them,
 * the sums over the branches in branch order).
 *
 * The activation, the mix and the injection take one thread per output
 * element. The n-gram gate takes one warp per row and group: its lanes add
 * the products of the group's elements (k_warp_sum: a fixed order, not the
 * reference's sequential one, so the comparison has a tolerance), then all
 * scale the group by the same gate. Products are __fmul_rn: nvcc would
 * otherwise fuse a product and the sum after it into one rounding, and
 * f32 results would no longer be the host's.
 */
#include "ops/cuda/kernel.cuh"
#include "ops/mxfp4.h"

static __device__ __forceinline__ float k_sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

static __global__ void act_kernel(const void *x, int xdt, int act, float scale, float mult, void *out, int odt,
                                  int64_t n)
{
    K_FOR(e, n) {
        const float v = k_ld(x, xdt, e) * scale;
        float y = v;
        if (act == ATH_ACT_SILU)
            y = v / (1.0f + expf(-v));
        else if (act == ATH_ACT_SIGMOID)
            y = k_sigmoid(v);
        else if (act == ATH_ACT_RELU2)
            y = ath_relu2_tanh(v);
        k_st(out, odt, e, y * mult);
    }
}

extern "C" ath_status ath_act_launch(const ath_device *d, const ath_tensor *x, ath_act act, float scale, float mult,
                                     ath_tensor *out)
{
    const int64_t n = ath_tensor_numel(out);
    if (n == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    act_kernel<<<k_blocks(n, 256), 256, 0, k_stream(d)>>>(x->data, x->dtype, (int)act, scale, mult, out->data,
                                                          out->dtype, n);
    return ath_gpu_launched("act_kernel");
}

/* mix: out[r, i] = Σ_g round(m · n) / G over n_out = rows · D elements. */
static __global__ void mix_kernel(const void *m, int mdt, const void *n, int ndt, int pdt, void *out, int odt,
                                  int64_t G, int64_t D, int64_t total)
{
    K_FOR(e, total) {
        const int64_t r = e / D, i = e % D;
        float s = 0.0f;
        for (int64_t g = 0; g < G; g++) {
            const int64_t x = (r * G + g) * D + i;
            s += k_round(pdt, __fmul_rn(k_ld(m, mdt, x), k_ld(n, ndt, x)));
        }
        k_st(out, odt, e, s / (float)G);
    }
}

/* inject: out[r, g, i] = x[r, g, i] + round(y[r, i] · w[r, g]); out may be x. */
static __global__ void inject_kernel(const void *x, int xdt, const void *y, int ydt, const void *w, int wdt, int pdt,
                                     void *out, int odt, int64_t G, int64_t D, int64_t total)
{
    K_FOR(e, total) {
        const int64_t i = e % D, rg = e / D, r = rg / G;
        k_st(out, odt, e, k_ld(x, xdt, e) + k_round(pdt, __fmul_rn(k_ld(y, ydt, r * D + i), k_ld(w, wdt, rg))));
    }
}

/* ple gate: one warp per (row, group). */
static __global__ void ple_kernel(const void *k, int kdt, const void *q, int qdt, const void *v, int vdt, int pdt,
                                  void *out, int odt, int64_t G, int64_t D, int64_t n_rg)
{
    const int64_t rg = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / ATH_WARP;
    const int lane = threadIdx.x % ATH_WARP;
    if (rg >= n_rg)
        return;                                       /* whole warps: blockDim is a multiple of 32 */
    const int64_t r = rg / G, base = rg * D;
    float s = 0.0f;
    for (int64_t i = lane; i < D; i += ATH_WARP)
        s += k_round(pdt, __fmul_rn(k_ld(k, kdt, base + i), k_ld(q, qdt, base + i)));
    s = k_warp_sum(s);
    s = k_round(odt, k_round(odt, s) * (1.0f / sqrtf((float)D)));
    const float mag = k_round(odt, sqrtf(fabsf(s) > 1e-6f ? fabsf(s) : 1e-6f));
    const float gate = s > 0 ? mag : s < 0 ? -mag : 0.0f;
    const float sig = k_round(odt, k_sigmoid(gate));
    for (int64_t i = lane; i < D; i += ATH_WARP)
        k_st(out, odt, base + i, sig * k_ld(v, vdt, r * D + i));
}

static int prod_dt(const ath_tensor *a, const ath_tensor *b)
{
    return a->dtype == ATH_DTYPE_BF16 || b->dtype == ATH_DTYPE_BF16 ? ATH_DTYPE_BF16 : ATH_DTYPE_F32;
}

extern "C" ath_status ath_hc_launch(const ath_device *d, ath_hc_kind kind, const ath_tensor *a, const ath_tensor *b,
                                    const ath_tensor *c, int64_t groups, ath_tensor *out)
{
    const int64_t n = ath_tensor_numel(out);
    if (n == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    const cudaStream_t s = k_stream(d);
    if (kind == ATH_HC_MIX) {
        const int64_t D = out->shape[out->ndim - 1];
        mix_kernel<<<k_blocks(n, 256), 256, 0, s>>>(a->data, a->dtype, b->data, b->dtype, prod_dt(a, b), out->data,
                                                    out->dtype, groups, D, n);
        return ath_gpu_launched("mix_kernel");
    }
    if (kind == ATH_HC_INJECT) {
        const int64_t D = b->shape[b->ndim - 1];
        inject_kernel<<<k_blocks(n, 256), 256, 0, s>>>(a->data, a->dtype, b->data, b->dtype, c->data, c->dtype,
                                                       prod_dt(b, c), out->data, out->dtype, groups, D, n);
        return ath_gpu_launched("inject_kernel");
    }
    const int64_t D = c->shape[c->ndim - 1], n_rg = n / D;
    const unsigned blocks = (unsigned)((n_rg * ATH_WARP + 255) / 256);
    ple_kernel<<<blocks, 256, 0, s>>>(a->data, a->dtype, b->data, b->dtype, c->data, c->dtype, prod_dt(a, b),
                                      out->data, out->dtype, groups, D, n_rg);
    return ath_gpu_launched("ple_kernel");
}
