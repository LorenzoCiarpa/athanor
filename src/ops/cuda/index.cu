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

/* ---- the keys of every query (step 17) ----------------------------------------------
 *
 * ix_scores: a thread per (group, query), the reference's chain: each head's
 * dot product in order of elements with a rounding after every product and
 * every sum (__fmul_rn, __fadd_rn: no fused multiply-add), relu, the heads
 * in order, the division by √D: the reference's bits. The query's rows in
 * shared memory (one address for the whole warp).
 *
 * ix_select: a block per query. The budget-th largest score by radix select
 * over keys that order as the floats do (−0 taken as +0, which compares
 * equal to it), 8 bits at a time from the top: then every group above it and
 * the first ones equal to it in order of ids, as the reference picks them;
 * the ids in ascending order by two scans over the threads' runs of ids. */

#define IXS_THREADS 128
#define IXT_THREADS 256
#define IXT_WARPS (IXT_THREADS / 32)

static __global__ void __launch_bounds__(IXS_THREADS)
ix_scores(const void *q, int qdt, const void *w, int wdt, const void *comp, int cdt, const int32_t *pos, int64_t ratio, int64_t t0,
          int64_t H, int64_t D, int64_t groups, float root, float *scores)
{
    extern __shared__ float qs[];   /* [H][D] */
    const int64_t r = blockIdx.y, t = t0 + r;
    for (int64_t i = threadIdx.x; i < H * D; i += blockDim.x)
        qs[i] = k_ld(q, qdt, t * H * D + i);
    __syncthreads();
    const int64_t g = (int64_t)blockIdx.x * IXS_THREADS + threadIdx.x;
    const int64_t cg = ((int64_t)pos[t] + 1) / ratio;
    if (g >= cg || g >= groups)
        return;
    float dt[ATH_IX_MAX_HEADS];
#pragma unroll
    for (int h = 0; h < ATH_IX_MAX_HEADS; h++)
        dt[h] = 0.0f;
    for (int64_t i = 0; i < D; i++) {
        const float kv = k_ld(comp, cdt, g * D + i);
#pragma unroll
        for (int h = 0; h < ATH_IX_MAX_HEADS; h++)
            if (h < H)
                dt[h] = __fadd_rn(dt[h], __fmul_rn(qs[h * D + i], kv));
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < ATH_IX_MAX_HEADS; h++)
        if (h < H)
        {
            const float r1 = dt[h] > 0.0f ? dt[h] : 0.0f;
            s = __fadd_rn(s, w ? __fmul_rn(k_ld(w, wdt, t * H + h), r1) : r1);
        }
    scores[r * groups + g] = __fdiv_rn(s, root);
}

static __device__ __forceinline__ uint32_t ix_key(float s)
{
    const uint32_t u = __float_as_uint(s == 0.0f ? 0.0f : s);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* The exclusive running sum of v over the block, and the total. */
static __device__ int32_t ix_scan(int32_t v, int32_t *sh, int32_t *total)
{
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int32_t inc = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int32_t n = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o)
            inc += n;
    }
    if (lane == 31)
        sh[w] = inc;
    __syncthreads();
    if (w == 0) {
        const int32_t x = lane < IXT_WARPS ? sh[lane] : 0;
        int32_t xi = x;
        for (int o = 1; o < 32; o <<= 1) {
            const int32_t n = __shfl_up_sync(0xffffffffu, xi, o);
            if (lane >= o)
                xi += n;
        }
        if (lane < IXT_WARPS)
            sh[lane] = xi - x;
        if (lane == IXT_WARPS - 1)
            sh[IXT_WARPS] = xi;
    }
    __syncthreads();
    const int32_t r = sh[w] + inc - v;
    *total = sh[IXT_WARPS];
    __syncthreads();                                  /* sh is used again */
    return r;
}

static __global__ void __launch_bounds__(IXT_THREADS)
ix_select(const float *scores, int64_t groups, const int32_t *pos, int64_t ratio, int64_t budget, int64_t t0,
          int64_t rs, int32_t *idx, int32_t *last)
{
    __shared__ int32_t hist[256], sh[IXT_WARPS + 1], s_want;
    __shared__ uint32_t s_prefix;
    const int tid = threadIdx.x;
    const int64_t r = blockIdx.x, t = t0 + r, p = pos[t], cg = (p + 1) / ratio;
    int32_t *out = idx + t * rs;
    const float *sc = scores + r * groups;
    if (cg <= budget) {                               /* every token up to the query */
        for (int64_t j = tid; j <= p; j += IXT_THREADS)
            out[j] = (int32_t)j;
        if (tid == 0)
            last[t] = (int32_t)p;
        return;
    }
    uint32_t prefix = 0, mask = 0;
    int32_t want = (int32_t)budget;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;                                /* IXT_THREADS == 256 */
        __syncthreads();
        for (int64_t g = tid; g < cg; g += IXT_THREADS) {
            const uint32_t key = ix_key(sc[g]);
            if ((key & mask) == prefix)
                atomicAdd(&hist[(key >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int32_t cum = 0;
            int dsel = 0;
            for (int dd = 255; dd >= 0; dd--) {
                if (cum + hist[dd] >= want) {
                    dsel = dd;
                    break;
                }
                cum += hist[dd];
            }
            s_prefix = prefix | ((uint32_t)dsel << shift);
            s_want = want - cum;
        }
        __syncthreads();
        prefix = s_prefix, want = s_want;
        mask |= 255u << shift;
    }
    /* prefix: the budget-th largest key; want: how many equal to it are taken */
    const int64_t per = (cg + IXT_THREADS - 1) / IXT_THREADS, c0 = tid * per;
    const int64_t c1 = c0 + per < cg ? c0 + per : cg;
    int32_t eq = 0, tot = 0;
    for (int64_t g = c0; g < c1; g++)
        eq += ix_key(sc[g]) == prefix;
    const int32_t eq0 = ix_scan(eq, sh, &tot);
    int32_t sel = 0;
    for (int64_t g = c0, e = eq0; g < c1; g++) {
        const uint32_t key = ix_key(sc[g]);
        sel += key > prefix || (key == prefix && e++ < want);
    }
    int32_t at = ix_scan(sel, sh, &tot);
    for (int64_t g = c0, e = eq0; g < c1; g++) {
        const uint32_t key = ix_key(sc[g]);
        if (key > prefix || (key == prefix && e++ < want)) {
            for (int64_t q = 0; q < ratio; q++)
                out[at * ratio + q] = (int32_t)(g * ratio + q);
            at++;
        }
    }
    const int64_t base = (int64_t)tot * ratio, u0 = cg * ratio;   /* the unfinished group */
    for (int64_t j = u0 + tid; j <= p; j += IXT_THREADS)
        out[base + j - u0] = (int32_t)j;
    if (tid == 0)
        last[t] = (int32_t)(base + p - u0);
}

extern "C" ath_status ath_index_select_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *w,
                                              const ath_tensor *comp,
                                              const ath_tensor *pos, int64_t ratio, int64_t budget, int64_t t0,
                                              int64_t n, float *scores, ath_tensor *idx, ath_tensor *last)
{
    const int64_t H = q->shape[1], D = q->shape[2], groups = comp->shape[0];
    if (n == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    const float root = sqrtf((float)D);
    if (groups > 0) {
        const dim3 grid((unsigned)((groups + IXS_THREADS - 1) / IXS_THREADS), (unsigned)n);
        ix_scores<<<grid, IXS_THREADS, (size_t)(H * D) * sizeof(float), k_stream(d)>>>(
            q->data, q->dtype, w ? w->data : NULL, w ? w->dtype : ATH_DTYPE_F32, comp->data, comp->dtype, (const int32_t *)pos->data, ratio, t0, H, D, groups, root,
            scores);
        ATH_CHECK(ath_gpu_launched("ix_scores"));
    }
    ix_select<<<(unsigned)n, IXT_THREADS, 0, k_stream(d)>>>(scores, groups, (const int32_t *)pos->data, ratio, budget,
                                                            t0, idx->shape[1], (int32_t *)idx->data,
                                                            (int32_t *)last->data);
    return ath_gpu_launched("ix_select");
}
