/* norm.cu: RMSNorm, gated RMSNorm and the L2 norm on the GPU. See ops.h and
 * norm.c, whose expressions the kernel repeats in the same order.
 *
 * Rows of up to NORM_WARP_MAX elements in 16-byte pieces (every row of the
 * 0.8B model) take one warp each (step 9), or half or a quarter of one
 * (step 10): the lanes load the row, its
 * weights and its gate at once into registers, add their squares, the warp
 * adds the 32 sums (k_warp_sum), and the lanes scale the values they hold,
 * with no block barrier and no second read. Longer rows take one block each: the threads add the
 * squares of their elements (every 128th one), the block adds the partial
 * sums (k_block_sum), and every thread scales its elements.
 *
 * ath_add_rmsnorm (step 10) is the warp kernel with the residual added
 * first: x += y, rounded and stored as ath_add does, then the norm of what
 * was stored; the bits of the two ops, one read of x instead of two.
 */
#include "ops/cuda/kernel.cuh"

#define NORM_THREADS 128
#define NORM_WARP_MAX 1024
#define NORM_PIECES (NORM_WARP_MAX / 8 / ATH_WARP)

/* out = the norm of x[i] = v for one element, as norm.c writes it. */
static __device__ __forceinline__ float norm_one(int kind, float v, float inv, const void *z, int zdt, const void *w,
                                                 int wdt, float w_offset, int xdt, int64_t row_base, int64_t i)
{
    if (kind == ATH_NORM_RMS)
        return v * inv * (w_offset + k_ld(w, wdt, i));
    if (kind == ATH_NORM_RMS_GATED || kind == ATH_NORM_RMS_GATED_SIG) {
        const float n = k_round(xdt, v * inv);                      /* the reference's rounding */
        const float g = k_ld(z, zdt, row_base + i);
        return k_ld(w, wdt, i) * n * (kind == ATH_NORM_RMS_GATED ? k_silu(g) : 1.0f / (1.0f + expf(-g)));
    }
    return v * inv;
}

/* One warp per row, the row in 16-byte pieces (8 elements): lane l holds
 * pieces l, l + 32, ..., loaded at once with the weights and the gate, so a
 * row costs one trip to memory. A row of at most 16 or 8 pieces takes 16 or
 * 8 lanes (sub), two or four rows to a warp (step 10: a row of 128 used half
 * the warp); the sum goes over the row's lanes only, the same additions as
 * over the whole warp, whose other lanes added zeros. D % 8 == 0 and every
 * buffer on a 16-byte boundary (the launcher checks). */
static __device__ __forceinline__ void norm_warp_body(int kind, int pmax, const void *x, int xdt, const void *z,
                                                      int zdt, const void *w, int wdt, float w_offset, float eps,
                                                      void *out, int odt, int64_t rows, int64_t D, int lsub,
                                                      const void *y, int ydt, void *xw)
{
    const int sub = 1 << lsub, lane = threadIdx.x & (sub - 1);       /* sub lanes per row */
    const int64_t r = ((int64_t)blockIdx.x * (NORM_THREADS / ATH_WARP) + threadIdx.x / ATH_WARP) * (ATH_WARP >> lsub) +
                      ((threadIdx.x & (ATH_WARP - 1)) >> lsub);
    const bool live = r < rows;                       /* every lane takes part in the sums */
    const int64_t pieces = live ? D / 8 : 0, base = r * D;
    float v[NORM_PIECES][8], wv[NORM_PIECES][8], zv[NORM_PIECES][8], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < NORM_PIECES; j++) {
        const int64_t c = lane + (int64_t)j * sub;
        if (j < pmax && c < pieces) {
            k_ld8(x, xdt, base / 8 + c, v[j]);
            if (y) {
                /* x += y first, rounded to x's dtype as ath_add rounds it,
                 * and stored: the norm then reads what ath_add wrote */
                float yv[8];
                k_ld8(y, ydt, base / 8 + c, yv);
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    v[j][i] = k_round(xdt, v[j][i] + yv[i]);
                    k_st(xw, xdt, base + 8 * c + i, v[j][i]);
                }
            }
            if (kind != ATH_NORM_L2)
                k_ld8(w, wdt, c, wv[j]);
            if (kind == ATH_NORM_RMS_GATED || kind == ATH_NORM_RMS_GATED_SIG)
                k_ld8(z, zdt, base / 8 + c, zv[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < NORM_PIECES; j++)
        if (j < pmax && lane + (int64_t)j * sub < pieces)
#pragma unroll
            for (int i = 0; i < 8; i++)
                ss += v[j][i] * v[j][i];
#pragma unroll
    for (int m = ATH_WARP / 2; m > 0; m >>= 1)        /* the butterfly of k_warp_sum, within the row's lanes */
        if (m < sub)
            ss += ath_shfl_xor(ss, m);
    const float inv = 1.0f / sqrtf(ss / (kind == ATH_NORM_L2 ? 1.0f : (float)D) + eps);
#pragma unroll
    for (int j = 0; j < NORM_PIECES; j++) {
        const int64_t c = lane + (int64_t)j * sub;
        if (j >= pmax || c >= pieces)
            continue;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float y;
            if (kind == ATH_NORM_RMS)
                y = v[j][i] * inv * (w_offset + wv[j][i]);
            else if (kind == ATH_NORM_RMS_GATED)
                y = wv[j][i] * k_round(xdt, v[j][i] * inv) * k_silu(zv[j][i]);   /* as norm_one */
            else if (kind == ATH_NORM_RMS_GATED_SIG)
                y = wv[j][i] * k_round(xdt, v[j][i] * inv) * (1.0f / (1.0f + expf(-zv[j][i])));
            else
                y = v[j][i] * inv;
            k_st(out, odt, base + 8 * c + i, y);
        }
    }
}

/* One kernel per kind, the body inlined with the kind a constant: each
 * holds its own path only. The body with every kind's branches was 7,700
 * instructions, more than the instruction cache holds, and decode launches
 * the norms some 80 times per token between the GEMV kernels (step 10). */
static __global__ void norm_warp_rms(const void *x, int xdt, const void *w, int wdt, float w_offset, float eps,
                                     void *out, int odt, int64_t rows, int64_t D, int lsub, const void *y, int ydt,
                                     void *xw)
{
    norm_warp_body(ATH_NORM_RMS, NORM_PIECES, x, xdt, NULL, ATH_DTYPE_F32, w, wdt, w_offset, eps, out, odt, rows, D, lsub, y, ydt,
                   xw);
}

/* Gated rows of at most 32 pieces (256 elements: a value head), one piece
 * per lane; longer ones take norm_kernel. */
static __global__ void norm_warp_gated(const void *x, int xdt, const void *z, int zdt, const void *w, int wdt,
                                       float eps, void *out, int odt, int64_t rows, int64_t D, int lsub)
{
    norm_warp_body(ATH_NORM_RMS_GATED, 1, x, xdt, z, zdt, w, wdt, 0.0f, eps, out, odt, rows, D, lsub, NULL,
                   ATH_DTYPE_F32, NULL);
}

static __global__ void norm_warp_gated_sig(const void *x, int xdt, const void *z, int zdt, const void *w, int wdt,
                                           float eps, void *out, int odt, int64_t rows, int64_t D, int lsub)
{
    norm_warp_body(ATH_NORM_RMS_GATED_SIG, 1, x, xdt, z, zdt, w, wdt, 0.0f, eps, out, odt, rows, D, lsub, NULL,
                   ATH_DTYPE_F32, NULL);
}

static __global__ void norm_warp_l2(const void *x, int xdt, float eps, void *out, int odt, int64_t rows, int64_t D,
                                    int lsub)
{
    norm_warp_body(ATH_NORM_L2, NORM_PIECES, x, xdt, NULL, ATH_DTYPE_F32, NULL, ATH_DTYPE_F32, 0.0f, eps, out, odt, rows, D, lsub,
                   NULL, ATH_DTYPE_F32, NULL);
}

/* wgroups (step 16): row r takes the weights from element (r mod wgroups) D
 * on, the groups of ath_rmsnorm_groups; 1 for the other norms. */
static __global__ void norm_kernel(int kind, const void *x, int xdt, const void *z, int zdt, const void *w, int wdt,
                                   float w_offset, float eps, void *out, int odt, int64_t rows, int64_t D,
                                   int64_t wgroups)
{
    __shared__ float scratch[32];
    const float div = kind == ATH_NORM_L2 ? 1.0f : (float)D;
    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {       /* the same count for every thread */
        const int64_t base = r * D;
        float ss = 0.0f;
        for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = k_ld(x, xdt, base + i);
            ss += v * v;
        }
        ss = k_block_sum(ss, scratch);
        const float inv = 1.0f / sqrtf(ss / div + eps);
        for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = k_ld(x, xdt, base + i);
            k_st(out, odt, base + i,
                 norm_one(kind, v, inv, z, zdt, w, wdt, w_offset, xdt, base, (r % wgroups) * D + i));
        }
    }
}

/* norm_kernel for rows of at most NORM_REG_MAX elements (2026-12-22): the
 * same sums in the same order (thread t adds the squares of elements t,
 * t + 128, ... in turn, then k_block_sum) and the same expressions as
 * norm_one, so the same bits. One kernel per kind, as the warp kernels
 * (step 10): norm_kernel holds every kind's branches, 6,600 instructions
 * with the calls of expf and the divisions, more than the instruction
 * cache holds, and took 8.6 µs on decode's norms of Qwen4's four branches
 * (4 rows of 2048) between the GEMV kernels. Each thread also loads its
 * elements, weights and gate at once into registers before it writes. */
#define NORM_REG_PER 16
#define NORM_WIDE_THREADS 1024
#define NORM_WIDE_PER 4
#define NORM_REG_MAX (NORM_WIDE_PER * NORM_WIDE_THREADS)

/* 2026-12-23: NT threads of PER elements each: 128 of 16 up to 2048 (as
 * before: Qwen4), 1024 of 4 up to 4096 (Mistral 5's rows of 3072 took
 * norm_kernel at 12 µs each in the decode graph; one block of 128 threads
 * waits on its loads: a row's work is one SM's either way). Thread t adds
 * elements t, t + NT, ... in turn, then k_block_sum. */
template <int kind, int PER, int NT>
static __global__ void __launch_bounds__(NT)
norm_reg(const void *x, int xdt, const void *z, int zdt, const void *w, int wdt, float w_offset, float eps, void *out,
         int odt, int64_t rows, int64_t D, int64_t wgroups)
{
    __shared__ float scratch[32];
    const float div = kind == ATH_NORM_L2 ? 1.0f : (float)D;
    const bool gated = kind == ATH_NORM_RMS_GATED || kind == ATH_NORM_RMS_GATED_SIG;
    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const int64_t base = r * D, wbase = (r % wgroups) * D;
        float v[PER], wv[PER], zv[PER];
#pragma unroll
        for (int k = 0; k < PER; k++) {
            const int64_t i = threadIdx.x + (int64_t)k * NT;
            const bool in = i < D;
            v[k] = in ? k_ld(x, xdt, base + i) : 0.0f;
            wv[k] = in && kind != ATH_NORM_L2 ? k_ld(w, wdt, wbase + i) : 0.0f;
            zv[k] = in && gated ? k_ld(z, zdt, base + i) : 0.0f;
        }
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; k++)
            if (threadIdx.x + (int64_t)k * NT < D)
                ss += v[k] * v[k];
        ss = k_block_sum(ss, scratch);
        const float inv = 1.0f / sqrtf(ss / div + eps);
#pragma unroll
        for (int k = 0; k < PER; k++) {
            const int64_t i = threadIdx.x + (int64_t)k * NT;
            if (i >= D)
                continue;
            float y;
            if (kind == ATH_NORM_RMS)
                y = v[k] * inv * (w_offset + wv[k]);                             /* as norm_one */
            else if (gated) {
                const float n = k_round(xdt, v[k] * inv);
                y = wv[k] * n * (kind == ATH_NORM_RMS_GATED ? k_silu(zv[k]) : 1.0f / (1.0f + expf(-zv[k])));
            } else
                y = v[k] * inv;
            k_st(out, odt, base + i, y);
        }
    }
}

template <int PER, int NT>
static void norm_reg_go(const ath_device *d, int kind, unsigned blocks, const void *x, int xdt, const void *z, int zdt,
                        const void *w, int wdt, float w_offset, float eps, void *out, int odt, int64_t rows, int64_t D,
                        int64_t wgroups)
{
    if (kind == ATH_NORM_RMS)
        norm_reg<ATH_NORM_RMS, PER, NT><<<blocks, NT, 0, k_stream(d)>>>(x, xdt, z, zdt, w, wdt, w_offset, eps,
                                                                               out, odt, rows, D, wgroups);
    else if (kind == ATH_NORM_RMS_GATED)
        norm_reg<ATH_NORM_RMS_GATED, PER, NT><<<blocks, NT, 0, k_stream(d)>>>(x, xdt, z, zdt, w, wdt, w_offset,
                                                                                     eps, out, odt, rows, D, wgroups);
    else if (kind == ATH_NORM_RMS_GATED_SIG)
        norm_reg<ATH_NORM_RMS_GATED_SIG, PER, NT><<<blocks, NT, 0, k_stream(d)>>>(
            x, xdt, z, zdt, w, wdt, w_offset, eps, out, odt, rows, D, wgroups);
    else
        norm_reg<ATH_NORM_L2, PER, NT><<<blocks, NT, 0, k_stream(d)>>>(x, xdt, z, zdt, w, wdt, w_offset, eps,
                                                                              out, odt, rows, D, wgroups);
}

static void norm_reg_launch(const ath_device *d, int kind, unsigned blocks, const void *x, int xdt, const void *z,
                            int zdt, const void *w, int wdt, float w_offset, float eps, void *out, int odt,
                            int64_t rows, int64_t D, int64_t wgroups)
{
    (D <= NORM_REG_PER * NORM_THREADS ? norm_reg_go<NORM_REG_PER, NORM_THREADS>
                                       : norm_reg_go<NORM_WIDE_PER, NORM_WIDE_THREADS>)(
        d, kind, blocks, x, xdt, z, zdt, w, wdt, w_offset, eps, out, odt, rows, D, wgroups);
}

/* The warp kernel over rows of x, after x += y where y is given (the
 * fusion of step 10); false where it does not take the shapes. */
static bool norm_warp_fits(const ath_tensor *x, const ath_tensor *z, const ath_tensor *w, const ath_tensor *y)
{
    const int64_t D = x->ndim > 0 ? x->shape[x->ndim - 1] : 1;
    const int64_t rows = D > 0 ? ath_tensor_numel(x) / D : 0;
    if (z && D > 8 * ATH_WARP)
        return false;                                  /* gated rows: one piece per lane (norm_warp_gated) */
    const bool aligned = (uintptr_t)x->data % 16 == 0 && (!w || (uintptr_t)w->data % 16 == 0) &&
                         (!z || (uintptr_t)z->data % 16 == 0) && (!y || (uintptr_t)y->data % 16 == 0);
    return D <= NORM_WARP_MAX && D % 8 == 0 && aligned && rows <= ((int64_t)1 << 30);
}

static ath_status norm_warp_launch(const ath_device *d, ath_norm_kind kind, ath_tensor *x, const ath_tensor *z,
                                   const ath_tensor *w, float w_offset, float eps, ath_tensor *out,
                                   const ath_tensor *y)
{
    const int64_t D = x->shape[x->ndim - 1], rows = ath_tensor_numel(x) / D;
    const int lsub = D / 8 > 16 ? 5 : D / 8 > 8 ? 4 : 3;           /* 32, 16 or 8 lanes per row */
    const int64_t per_block = (NORM_THREADS / ATH_WARP) * (ATH_WARP >> lsub);
    const unsigned blocks = (unsigned)((rows + per_block - 1) / per_block);
    if (kind == ATH_NORM_RMS)
        norm_warp_rms<<<blocks, NORM_THREADS, 0, k_stream(d)>>>(x->data, x->dtype, w->data, w->dtype, w_offset, eps,
                                                                out->data, out->dtype, rows, D, lsub,
                                                                y ? y->data : NULL, y ? y->dtype : ATH_DTYPE_F32,
                                                                y ? x->data : NULL);
    else if (kind == ATH_NORM_RMS_GATED)
        norm_warp_gated<<<blocks, NORM_THREADS, 0, k_stream(d)>>>(x->data, x->dtype, z->data, z->dtype, w->data,
                                                                  w->dtype, eps, out->data, out->dtype, rows, D, lsub);
    else if (kind == ATH_NORM_RMS_GATED_SIG)
        norm_warp_gated_sig<<<blocks, NORM_THREADS, 0, k_stream(d)>>>(x->data, x->dtype, z->data, z->dtype, w->data,
                                                                      w->dtype, eps, out->data, out->dtype, rows, D,
                                                                      lsub);
    else
        norm_warp_l2<<<blocks, NORM_THREADS, 0, k_stream(d)>>>(x->data, x->dtype, eps, out->data, out->dtype, rows, D,
                                                               lsub);
    return ath_gpu_launched("norm_warp");
}

extern "C" bool ath_add_rmsnorm_fits(const ath_tensor *x, const ath_tensor *y, const ath_tensor *w)
{
    return norm_warp_fits(x, NULL, w, y);
}

extern "C" ath_status ath_add_rmsnorm_launch(const ath_device *d, ath_tensor *x, const ath_tensor *y,
                                             const ath_tensor *w, float w_offset, float eps, ath_tensor *out)
{
    if (ath_tensor_numel(x) == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    return norm_warp_launch(d, ATH_NORM_RMS, x, NULL, w, w_offset, eps, out, y);
}

extern "C" ath_status ath_norm_launch(const ath_device *d, ath_norm_kind kind, const ath_tensor *x,
                                      const ath_tensor *z, const ath_tensor *w, float w_offset, float eps,
                                      ath_tensor *out)
{
    const int64_t D = x->ndim > 0 ? x->shape[x->ndim - 1] : 1;
    const int64_t rows = D > 0 ? ath_tensor_numel(x) / D : 0;
    if (rows == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    if (norm_warp_fits(x, z, w, NULL))
        return norm_warp_launch(d, kind, (ath_tensor *)x, z, w, w_offset, eps, out, NULL);   /* x only read */
    const unsigned blocks = (unsigned)(rows < ((int64_t)1 << 20) ? rows : (int64_t)1 << 20);
    if (D <= NORM_REG_MAX) {
        norm_reg_launch(d, (int)kind, blocks, x->data, x->dtype, z ? z->data : NULL, z ? z->dtype : ATH_DTYPE_F32,
                        w ? w->data : NULL, w ? w->dtype : ATH_DTYPE_F32, w_offset, eps, out->data, out->dtype, rows,
                        D, 1);
        return ath_gpu_launched("norm_reg");
    }
    norm_kernel<<<blocks, NORM_THREADS, 0, k_stream(d)>>>((int)kind, x->data, x->dtype, z ? z->data : NULL,
                                                          z ? z->dtype : ATH_DTYPE_F32, w ? w->data : NULL,
                                                          w ? w->dtype : ATH_DTYPE_F32, w_offset, eps, out->data,
                                                          out->dtype, rows, D, 1);
    return ath_gpu_launched("norm_kernel");
}

extern "C" ath_status ath_norm_groups_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w,
                                             int64_t groups, float w_offset, float eps, ath_tensor *out)
{
    const int64_t D = x->shape[x->ndim - 1] / groups, rows = ath_tensor_numel(x) / D;
    if (rows == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    const unsigned blocks = (unsigned)(rows < ((int64_t)1 << 20) ? rows : (int64_t)1 << 20);
    if (D <= NORM_REG_MAX) {
        norm_reg_launch(d, ATH_NORM_RMS, blocks, x->data, x->dtype, NULL, ATH_DTYPE_F32, w->data, w->dtype, w_offset,
                        eps, out->data, out->dtype, rows, D, groups);
        return ath_gpu_launched("norm_reg");
    }
    norm_kernel<<<blocks, NORM_THREADS, 0, k_stream(d)>>>((int)ATH_NORM_RMS, x->data, x->dtype, NULL, ATH_DTYPE_F32,
                                                          w->data, w->dtype, w_offset, eps, out->data, out->dtype,
                                                          rows, D, groups);
    return ath_gpu_launched("norm_kernel");
}

/* ---- the wide read and the RMSNorm in one kernel (2026-12-23) ------------------------- */

/* ath_wide_read_rmsnorm's rows with bf16 x and out and bf16 or f32 weights:
 * the read's fp32 chain and its rounding to bf16, then norm_reg's sums in
 * norm_reg's order and its expressions, so the bits of the two kernels. The
 * dtypes are known when compiling: a decode's norm is one block on an SM
 * whose instructions are cold, and norm_reg's code for every dtype was 34 KB
 * (8.4 µs in Mistral 5's decode graph, 2.6 µs warm). */
template <typename WT> static __device__ __forceinline__ float rn_w(const WT *w, int64_t i);
template <> __device__ __forceinline__ float rn_w<uint16_t>(const uint16_t *w, int64_t i) { return k_bf16_to_f32(w[i]); }
template <> __device__ __forceinline__ float rn_w<float>(const float *w, int64_t i) { return w[i]; }

template <typename WT, int PER, int NT>
static __global__ void __launch_bounds__(NT)
read_norm_kernel(const uint16_t *x, const void *l, int ldt, int S, const WT *w, float w_offset, float eps, uint16_t *out,
                 int64_t rows, int64_t D)
{
    __shared__ float scratch[32];
    float sw[ATH_WIDE_MAX];
#pragma unroll
    for (int s = 0; s < ATH_WIDE_MAX; s++)
        sw[s] = s < S ? k_round(ATH_DTYPE_BF16, k_sigmoid(k_ld(l, ldt, s))) : 0.0f;   /* as read_kernel */
    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const uint16_t *xr = x + r * S * D;
        float v[PER];
#pragma unroll
        for (int k = 0; k < PER; k++) {
            const int64_t i = threadIdx.x + (int64_t)k * NT;
            float a = 0.0f;
            if (i < D) {
                a = __fmul_rn(sw[0], k_bf16_to_f32(xr[i]));
#pragma unroll
                for (int s = 1; s < ATH_WIDE_MAX; s++)
                    if (s < S)
                        a = __fmaf_rn(sw[s], k_bf16_to_f32(xr[s * D + i]), a);
                a = k_round(ATH_DTYPE_BF16, a);                 /* the read's output, stored as bf16 */
            }
            v[k] = a;
        }
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; k++)
            if (threadIdx.x + (int64_t)k * NT < D)
                ss += v[k] * v[k];
        ss = k_block_sum(ss, scratch);
        const float inv = 1.0f / sqrtf(ss / (float)D + eps);
#pragma unroll
        for (int k = 0; k < PER; k++) {
            const int64_t i = threadIdx.x + (int64_t)k * NT;
            if (i < D)
                out[r * D + i] = k_f32_to_bf16(v[k] * inv * (w_offset + rn_w(w, i)));   /* as norm_one */
        }
    }
}

extern "C" bool ath_wide_read_norm_fits(const ath_tensor *x, const ath_tensor *w, const ath_tensor *out)
{
    const int64_t D = out->ndim == 2 ? out->shape[1] : 0;
    return x->dtype == ATH_DTYPE_BF16 && out->dtype == ATH_DTYPE_BF16 &&
           (w->dtype == ATH_DTYPE_BF16 || w->dtype == ATH_DTYPE_F32) && D > 0 && D <= NORM_REG_MAX;
}

extern "C" ath_status ath_wide_read_norm_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *logits,
                                                const ath_tensor *w, float w_offset, float eps, ath_tensor *out)
{
    const int64_t rows = out->shape[0], D = out->shape[1];
    if (rows == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    const unsigned blocks = (unsigned)(rows < ((int64_t)1 << 20) ? rows : (int64_t)1 << 20);
    const int S = (int)logits->shape[0];
    const uint16_t *xp = (const uint16_t *)x->data;
    uint16_t *op = (uint16_t *)out->data;
#define RN_GO(WT_, PER_, NT_)                                                                            \
    read_norm_kernel<WT_, PER_, NT_><<<blocks, NT_, 0, k_stream(d)>>>(xp, logits->data, logits->dtype, S,         \
                                                                      (const WT_ *)w->data, w_offset, eps, op,     \
                                                                      rows, D)
    const bool f32 = w->dtype == ATH_DTYPE_F32;
    if (D <= NORM_REG_PER * NORM_THREADS) {   /* norm_reg's shapes, so its bits */
        if (f32) RN_GO(float, NORM_REG_PER, NORM_THREADS); else RN_GO(uint16_t, NORM_REG_PER, NORM_THREADS);
    } else {
        if (f32) RN_GO(float, NORM_WIDE_PER, NORM_WIDE_THREADS); else RN_GO(uint16_t, NORM_WIDE_PER, NORM_WIDE_THREADS);
    }
#undef RN_GO
    return ath_gpu_launched("read_norm");
}
