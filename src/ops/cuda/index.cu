/* index.cu: the indexer of Qwen4's sparse attention on the GPU (step 16):
 * the compressed keys. See ops.h and index.c, whose expressions the kernel
 * repeats.
 *
 * One block per token of the call. The block of a token that does not end
 * its group returns at once, so the kernel needs no decision on the host
 * and a captured decode step compresses a group exactly when its last key
 * arrives. Thread i holds element i (and i + blockDim, ...): the mean over
 * the group's keys in order, the block's sum of squares (k_block_sum, a
 * fixed order: within a tolerance of the reference's sequential sum), the
 * normalized row in shared memory, then RoPE on the pairs as rope.cu.
 */
#include "ops/cuda/kernel.cuh"

#define IX_THREADS 128

typedef struct {
    float f[ATH_IX_MAX_D / 2];
} ix_freqs;

static __global__ void __launch_bounds__(IX_THREADS)
ix_compress_kernel(const void *keys, int kdt, const int32_t *pos, int64_t ratio, int64_t cap, const void *w, int wdt,
                   float w_offset, float eps, int half, ix_freqs fr, int rope_off, void *comp, int64_t D)
{
    __shared__ float n[ATH_IX_MAX_D];
    __shared__ float scratch[32];
    const int64_t p = pos[blockIdx.x];
    if ((p + 1) % ratio)
        return;                                       /* the whole block: not the last token of its group */
    const int64_t g = (p + 1) / ratio - 1;
    if ((g + 1) * ratio > cap)
        return;                                       /* never: positions are below the capacity */
    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
        float s = 0.0f;
        for (int64_t r = 0; r < ratio; r++)
            s += k_ld(keys, kdt, (g * ratio + r) * D + i);
        const float m = k_round(kdt, s / (float)ratio);
        n[i] = m;
        ss += m * m;
    }
    ss = k_block_sum(ss, scratch);
    const float inv = 1.0f / sqrtf(ss / (float)D + eps);
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x)
        n[i] = k_round(kdt, n[i] * inv * (w_offset + k_ld(w, wdt, i)));
    __syncthreads();
    const float gp = (float)(g * ratio + rope_off);
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v;
        if (i < half) {
            const float angle = gp * fr.f[i];
            v = n[i] * k_round(kdt, cosf(angle)) - n[i + half] * k_round(kdt, sinf(angle));
        } else if (i < 2 * half) {
            const float angle = gp * fr.f[i - half];
            v = n[i] * k_round(kdt, cosf(angle)) + n[i - half] * k_round(kdt, sinf(angle));
        } else {
            v = n[i];
        }
        k_st(comp, kdt, g * D + i, v);
    }
}

extern "C" ath_status ath_ix_compress_launch(const ath_device *d, const ath_tensor *keys, const ath_tensor *pos,
                                             int64_t ratio, const ath_tensor *w, float w_offset, float eps,
                                             int32_t rope_dim, const float *freq, int32_t rope_off, ath_tensor *comp)
{
    const int64_t T = pos->shape[0];
    if (T == 0)
        return ATH_OK;
    ix_freqs fr;
    memset(&fr, 0, sizeof fr);
    memcpy(fr.f, freq, (size_t)(rope_dim / 2) * sizeof(float));
    ATH_CHECK(ath_gpu_use(d));
    ix_compress_kernel<<<(unsigned)T, IX_THREADS, 0, k_stream(d)>>>(
        keys->data, keys->dtype, (const int32_t *)pos->data, ratio, keys->shape[0], w->data, w->dtype, w_offset, eps,
        rope_dim / 2, fr, rope_off, comp->data, keys->shape[1]);
    return ath_gpu_launched("ix_compress_kernel");
}
