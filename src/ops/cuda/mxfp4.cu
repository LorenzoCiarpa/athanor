/* mxfp4.cu: MXFP4 weights on the GPU (step 19). See ops.h (ath_matmul,
 * ath_moe_experts_gpu) and src/ops/mxfp4.h for the canonical order.
 *
 * fp4_rows, the canonical order (decode): a block of 16 warps computes 32
 * rows of a matrix against one row of activations. It first quantizes the
 * activations into shared memory, as int32, one warp per block of 32 (its
 * largest magnitude is a warp reduction); then each half-warp computes one
 * output: lane j takes the blocks b with b mod 16 = j, 16 bytes of weights
 * each, so that a half-warp reads 256 contiguous bytes in one instruction.
 * Element i of block b sits at xs[b / 16][i][b mod 16], so the lanes read
 * different banks. The bits are the reference's.
 *
 * fp4_mma, prompts: the experts of a group over their choices on the tensor
 * cores, with the instruction made for these products (sm_120 only): mma
 * m16n8k32, kind mxf8f6f4, block_scale, e2m1 by e4m3 with one power of two
 * per 32 elements of a row of A and of a column of B. Products and scales
 * are exact and the sums at least fp32, in the hardware's order: within
 * tolerance of the canonical order, and the same bits wherever an expert is.
 * The activations are quantized beforehand, once per token (ath_moe_fp4_
 * quant_launch) and once per hidden row (by the up kernel), into e4m3 bytes
 * with an exponent byte per block. Both live in h, whose bf16 rows of 2 I
 * bytes have room: row (t, c) holds h's I bytes and I / 32 exponents, and
 * then, in rows (t, 0), x's H bytes and H / 32 exponents.
 */
#include "ops/cuda/mma.cuh"
#include "ops/cuda/moe_list.cuh"
#include "ops/cuda/q8_0.cuh"
#include "ops/mxfp4.h"

/* ---- the canonical order ------------------------------------------------------------ */

#define FR_ROWS 32                        /* outputs per block, a half-warp each */
#define FR_THREADS (FR_ROWS * 16)

static size_t fr_smem(int64_t K)
{
    return (size_t)((K + 511) / 512 * 512) * 4 + (size_t)K / 32 * 4;
}

/* Rows m0 … m0 + 31 (those below M) of the matrix at w against the K
 * activations from element xoff of x; out[ooff + m] = the product, or its
 * activation. Every thread of the block calls it. */
template <bool ACT>
static __device__ __forceinline__ void fp4_rows(const uint8_t *w, int64_t M, int64_t K, int64_t m0, const void *x,
                                                int xdt, int64_t xoff, void *out, int odt, int64_t ooff, int32_t *xs)
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nb = (int)(K / 32);
    float *da = (float *)(xs + (nb + 15) / 16 * 512);
    for (int b = warp; b < nb; b += FR_THREADS / 32) {
        const float v = k_ld(x, xdt, xoff + (int64_t)b * 32 + lane);
        uint32_t amax = __float_as_uint(v) & 0x7fffffffu;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const uint32_t o = ath_shfl_xor(amax, m);
            amax = o > amax ? o : amax;
        }
        const ath_fp4_sa sa = ath_fp4_block(amax);
        xs[(b >> 4) * 512 + lane * 16 + (b & 15)] = ath_fp4_act(v, sa.inv);
        if (lane == 0)
            da[b] = sa.d;
    }
    __syncthreads();
    const int j = tid & 15;
    const int64_t m = m0 + (tid >> 4);
    const bool live = m < M;
    const uint4 *row = (const uint4 *)(w + (live ? m : 0) * K / 2);
    const uint8_t *scale = w + M * K / 2 + (live ? m : 0) * nb;
    const uint4 z = make_uint4(0, 0, 0, 0);
    float P = 0.0f;
    uint4 next = live && j < nb ? k_q8_ld(row + j) : z;
    for (int b = j; b < nb; b += 16) {
        const uint4 u = next;
        next = live && b + 16 < nb ? k_q8_ld(row + b + 16) : z;
        const uint32_t v[4] = {u.x, u.y, u.z, u.w};
        const int32_t *xb = xs + (b >> 4) * 512 + j;
        int32_t S = 0;
#pragma unroll
        for (int i = 0; i < 32; i++)
            S += xb[16 * i] * ath_fp4_val(v[i >> 3] >> (4 * (i & 7)) & 15u);
        P = fmaf((float)S, da[b] * ath_fp4_scale(scale[b]), P);
    }
    const float r = k_q8_tree(P);
    if (live && j == 0)
        k_st(out, odt, ooff + m, ACT ? ath_relu2_tanh(r) : r);
}

static __global__ void __launch_bounds__(FR_THREADS)
fp4_matmul(const uint8_t *w, int64_t M, int64_t K, const void *x, int xdt, void *out, int odt)
{
    extern __shared__ __align__(16) int32_t fr_mem[];
    fp4_rows<false>(w, M, K, (int64_t)blockIdx.x * FR_ROWS, x, xdt, (int64_t)blockIdx.y * K, out, odt,
                    (int64_t)blockIdx.y * M, fr_mem);
}

/* One side (UP: h = act(w1 x); otherwise y = w2 h) of every choice whose
 * expert is on the device; grid (blocks of 32 rows, choices). */
template <bool UP>
static __global__ void __launch_bounds__(FR_THREADS)
fp4_expert(const int32_t *ids, const void *const *tab, int64_t E, const void *in, int idt, void *out, int odt,
           int64_t k, int64_t I, int64_t H)
{
    extern __shared__ __align__(16) int32_t fr_mem[];
    const int64_t tc = blockIdx.y;
    const int32_t e = ids[tc];
    const uint8_t *w = e >= 0 && e < E ? (const uint8_t *)tab[(UP ? 1 : 2) * E + e] : NULL;
    if (!w)
        return;
    const int64_t K = UP ? H : I, M = UP ? I : H;
    fp4_rows<UP>(w, M, K, (int64_t)blockIdx.x * FR_ROWS, in, idt, (UP ? tc / k : tc) * K, out, odt, tc * M, fr_mem);
}

/* The same over the choices of a group of experts. */
template <bool UP>
static __global__ void __launch_bounds__(FR_THREADS)
fp4_expert_list(list_args a, const void *in, int idt, void *out, int odt, int64_t k, int64_t I, int64_t H)
{
    extern __shared__ __align__(16) int32_t fr_mem[];
    __shared__ int32_t pre[LIST_MAX + 1], st[LIST_MAX];
    list_prefix(a, pre, st);
    const int64_t K = UP ? H : I, M = UP ? I : H, per = (M + FR_ROWS - 1) / FR_ROWS, W = (int64_t)pre[a.G] * per;
    for (int64_t wi = blockIdx.x; wi < W; wi += gridDim.x) {
        const int64_t q = wi / per;
        const int g = list_find(pre, a.G, q);
        const int64_t entry = a.order[st[g] + (q - pre[g])];
        fp4_rows<UP>((const uint8_t *)list_w(a, g, UP ? 1 : 2), M, K, wi % per * FR_ROWS, in, idt,
                     (UP ? entry / k : entry) * K, out, odt, entry * M, fr_mem);
        __syncthreads();
    }
}

static ath_status fr_attr(void)
{
    static bool done = false;
    if (done)
        return ATH_OK;
    const int most = (int)fr_smem(ATH_MXFP4_MAX_K);
    const cudaFuncAttribute at = cudaFuncAttributeMaxDynamicSharedMemorySize;
    if (cudaFuncSetAttribute(fp4_matmul, at, most) != cudaSuccess ||
        cudaFuncSetAttribute(fp4_expert<true>, at, most) != cudaSuccess ||
        cudaFuncSetAttribute(fp4_expert<false>, at, most) != cudaSuccess ||
        cudaFuncSetAttribute(fp4_expert_list<true>, at, most) != cudaSuccess ||
        cudaFuncSetAttribute(fp4_expert_list<false>, at, most) != cudaSuccess)
        return ath_gpu_launched("mxfp4 (shared memory)");
    done = true;
    return ATH_OK;
}

#define FR_GRID_Y 65535                   /* the most blocks a grid has in y */

extern "C" ath_status ath_matmul_mxfp4_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w,
                                              ath_tensor *out)
{
    const int64_t K = w->shape[1], M = w->shape[0], N = ath_tensor_numel(x) / K;
    ATH_CHECK(ath_gpu_use(d));
    ATH_CHECK(fr_attr());
    for (int64_t r0 = 0; r0 < N; r0 += FR_GRID_Y) {
        const dim3 grid((unsigned)((M + FR_ROWS - 1) / FR_ROWS), (unsigned)(N - r0 < FR_GRID_Y ? N - r0 : FR_GRID_Y));
        fp4_matmul<<<grid, FR_THREADS, fr_smem(K), k_stream(d)>>>(
            (const uint8_t *)w->data, M, K, (const char *)x->data + (size_t)(r0 * K) * ath_dtype_size(x->dtype),
            x->dtype, (char *)out->data + (size_t)(r0 * M) * ath_dtype_size(out->dtype), out->dtype);
        ATH_CHECK(ath_gpu_launched("fp4_matmul"));
    }
    return ATH_OK;
}

extern "C" ath_status ath_moe_fp4_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *ids,
                                         const void *const *tab, int64_t n_experts, int64_t inter, ath_tensor *h,
                                         ath_tensor *y)
{
    const int64_t T = x->shape[0], H = x->shape[1], k = ids->shape[1], per = FR_GRID_Y / k;
    if (T * k == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    ATH_CHECK(fr_attr());
    const size_t es = ath_dtype_size(x->dtype);
    for (int64_t t0 = 0; t0 < T; t0 += per) {
        const unsigned n = (unsigned)((T - t0 < per ? T - t0 : per) * k);
        const int32_t *id = (const int32_t *)ids->data + t0 * k;
        void *hp = (char *)h->data + (size_t)(t0 * k * inter) * es;
        fp4_expert<true><<<dim3((unsigned)((inter + FR_ROWS - 1) / FR_ROWS), n), FR_THREADS, fr_smem(H), k_stream(d)>>>(
            id, tab, n_experts, (const char *)x->data + (size_t)(t0 * H) * es, x->dtype, hp, h->dtype, k, inter, H);
        ATH_CHECK(ath_gpu_launched("fp4_expert up"));
        fp4_expert<false><<<dim3((unsigned)((H + FR_ROWS - 1) / FR_ROWS), n), FR_THREADS, fr_smem(inter),
                            k_stream(d)>>>(id, tab, n_experts, hp, h->dtype,
                                           (char *)y->data + (size_t)(t0 * k * H) * es, y->dtype, k, inter, H);
        ATH_CHECK(ath_gpu_launched("fp4_expert down"));
    }
    return ATH_OK;
}

extern "C" ath_status ath_moe_fp4_list_launch(const ath_device *d, const ath_tensor *x, int64_t k,
                                              const int32_t *order, const int32_t *start, const int32_t *count,
                                              const int32_t *gid, int32_t G, const void *const *tab, const void *ring,
                                              size_t mb, int64_t n_experts, int64_t inter, ath_tensor *h,
                                              ath_tensor *y)
{
    const int64_t H = x->shape[1];
    if (x->shape[0] * k == 0 || G == 0)
        return ATH_OK;
    if (G > LIST_MAX)
        return ATH_ERR_INVALID_ARG;
    ATH_CHECK(ath_gpu_use(d));
    ATH_CHECK(fr_attr());
    const list_args a = {order, start, count, gid, G, tab, (const char *)ring, mb, 2, n_experts};
    const unsigned blocks = (unsigned)(4 * d->n_sm);
    fp4_expert_list<true><<<blocks, FR_THREADS, fr_smem(H), k_stream(d)>>>(a, x->data, x->dtype, h->data, h->dtype, k,
                                                                           inter, H);
    ATH_CHECK(ath_gpu_launched("fp4_expert_list up"));
    fp4_expert_list<false><<<blocks, FR_THREADS, fr_smem(inter), k_stream(d)>>>(a, h->data, h->dtype, y->data,
                                                                                y->dtype, k, inter, H);
    return ath_gpu_launched("fp4_expert_list down");
}

/* ---- prompts on the tensor cores ---------------------------------------------------- */

#if defined(ATH_HAVE_MMA) && defined(ATH_ARCH_120A)
#define FP4_MMA 1
#endif

#ifdef FP4_MMA
#define FM 128                            /* weight rows per tile                    */
#define FN 32                             /* choices per tile                        */
#define FKS 128                           /* elements per step: 4 blocks             */
#define FWR 80                            /* bytes per row of weights: 64 + 16, so that 8 rows meet no bank twice */
#define FXR 144                           /* bytes per row of activations: 128 + 16  */
#define FM_THREADS 128
#define FM_SMEM (2 * FM * FWR + 2 * FN * FXR + 2 * FM * 4 + 2 * FN * 4)

/* c += (A · 2^(sa - 127)) (B · 2^(sb - 127)): A 16×32 e2m1, each in the
 * middle 4 bits of a byte; B 32×8 e4m3. Byte BLK of a register is the scale
 * of block BLK: sa on the lanes l % 4 = 0 (row l / 4) and 1 (row l / 4 + 8),
 * sb on the lanes l % 4 = 0 (column l / 4). */
template <int BLK>
static __device__ __forceinline__ void k_mma_fp4(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1,
                                                 uint32_t sa, uint32_t sb)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%12, 0}, %11, {%12, 0};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(BLK));
}

/* Four nibbles, the first in the low bits, into the middle of four bytes. */
static __device__ __forceinline__ uint32_t k_e2m1x4(uint32_t v)
{
    v = (v | v << 8) & 0x00ff00ffu;
    return (v << 2 | v << 6) & 0x3c3c3c3cu;
}

/* An activation in units of 2^-9 of its block's scale as an e4m3 byte. */
static __device__ __forceinline__ uint32_t k_e4m3(int32_t a)
{
    const uint32_t m = (uint32_t)(a < 0 ? -a : a);
    return (m < 16 ? m : (__float_as_uint((float)m) >> 20) - (129u << 3)) | (a < 0 ? 0x80u : 0u);
}

/* The exponent byte of a block (127 + log2 s_a); 255, NaN, when a value is not finite. */
static __device__ __forceinline__ uint32_t k_e8m0(uint32_t amax)
{
    return amax >= 0x7f800000u ? 255u : amax == 0 ? 127u : (uint32_t)(ath_fp4_exp(amax) + 127);
}

/* x's rows quantized into the rows (t, 0) of h, after h's own bytes: a warp
 * per block of 32. */
static __global__ void fp4_quant(const uint16_t *x, uint8_t *h, int64_t T, int64_t H, int64_t I, int64_t k)
{
    const int lane = threadIdx.x & 31;
    const int64_t nb = H / 32, warps = (int64_t)gridDim.x * (blockDim.x / 32);
    for (int64_t u = (int64_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); u < T * nb; u += warps) {
        const int64_t t = u / nb, b = u % nb;
        const float v = k_bf16_to_f32(x[t * H + b * 32 + lane]);
        uint32_t amax = __float_as_uint(v) & 0x7fffffffu;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const uint32_t o = ath_shfl_xor(amax, m);
            amax = o > amax ? o : amax;
        }
        uint8_t *dst = h + t * k * I * 2 + I + I / 32;
        dst[b * 32 + lane] = (uint8_t)k_e4m3(ath_fp4_act(v, ath_fp4_block(amax).inv));
        if (lane == 0)
            dst[H + b] = (uint8_t)k_e8m0(amax);
    }
}

/* A block's index within a step as a type: the instruction wants it as an immediate. */
template <int V> struct blk_tag {
    static constexpr int v = V;
};

static __device__ __forceinline__ void k_cp_wait_one_f(void)
{
    asm volatile("cp.async.wait_group 1;\n" ::);
}

/* A block of 4 warps, 2 × 2: 64 weight rows × 16 choices per warp, 4 × 2
 * tiles of the instruction. A step takes 4 blocks of 32 elements; the next
 * step's weights, activations and scales arrive in the other half of the
 * buffers meanwhile. */
template <bool UP>
static __global__ void __launch_bounds__(FM_THREADS)
fp4_mma(list_args a, uint8_t *h, uint16_t *y, int64_t k, int64_t I, int64_t H)
{
    extern __shared__ __align__(16) unsigned char fsm[];
    uint8_t *ws = fsm, *xs = fsm + 2 * FM * FWR;                   /* [2][FM][FWR], [2][FN][FXR] */
    uint32_t *wsc = (uint32_t *)(xs + 2 * FN * FXR), *xsc = wsc + 2 * FM;   /* [2][FM], [2][FN]  */
    __shared__ int32_t pre[LIST_MAX + 1], st[LIST_MAX], cnt[LIST_MAX], ent[FN];
    tile_prefix(a, FN, pre, st, cnt);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wr = warp & 1, wn = warp >> 1, g8 = lane >> 2, c4 = lane & 3;
    const int64_t K = UP ? H : I, M = UP ? I : H, MT = M / FM, steps = K / FKS;
    const int64_t W = (int64_t)pre[a.G] * MT;

    for (int64_t wi = blockIdx.x; wi < W; wi += gridDim.x) {
        const int64_t q = wi / MT, r0 = wi % MT * FM;
        const int gm = list_find(pre, a.G, q);
        const int64_t nt = q - pre[gm];
        __syncthreads();                                           /* the last tile is done */
        if (tid < FN)
            ent[tid] = nt * FN + tid < cnt[gm] ? a.order[st[gm] + nt * FN + tid] : -1;
        __syncthreads();
        const uint8_t *w = (const uint8_t *)list_w(a, gm, UP ? 1 : 2);
        const uint8_t *wrow = w + r0 * K / 2, *srow = w + M * K / 2 + r0 * K / 32;
        /* choice r's activations: K bytes, then K / 32 exponents */
        auto xrow = [&](int r) -> const uint8_t * {
            const int64_t e = ent[r] >= 0 ? ent[r] : 0;
            return UP ? h + e / k * k * I * 2 + I + I / 32 : h + e * I * 2;
        };
        auto load = [&](int64_t s, int buf) {
#pragma unroll
            for (int u = 0; u < FM * 4 / FM_THREADS; u++) {
                const int unit = tid + u * FM_THREADS, r = unit >> 2, p = unit & 3;
                k_cp16(ws + (buf * FM + r) * FWR + p * 16, wrow + r * K / 2 + s * (FKS / 2) + p * 16, true);
            }
#pragma unroll
            for (int u = 0; u < FN * 8 / FM_THREADS; u++) {
                const int unit = tid + u * FM_THREADS, r = unit >> 3, p = unit & 7;
                k_cp16(xs + (buf * FN + r) * FXR + p * 16, xrow(r) + s * FKS + p * 16, ent[r] >= 0);
            }
            k_cp_commit();
            wsc[buf * FM + tid] = *(const uint32_t *)(srow + tid * (K / 32) + s * 4);
            if (tid < FN)
                xsc[buf * FN + tid] = ent[tid] >= 0 ? *(const uint32_t *)(xrow(tid) + K + s * 4) : 0x7f7f7f7fu;
        };

        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 32; i++)
            acc[i >> 3][i >> 2 & 1][i & 3] = 0.0f;
        load(0, 0);
        for (int64_t s = 0; s < steps; s++) {
            const int buf = (int)(s & 1);
            if (s + 1 < steps) {
                /* the other half was last read before the barrier below */
                load(s + 1, buf ^ 1);
                k_cp_wait_one_f();
            } else {
                k_cp_wait_all();
            }
            __syncthreads();
            uint32_t sa[4], sb[2];
#pragma unroll
            for (int t = 0; t < 4; t++)
                sa[t] = wsc[buf * FM + wr * 64 + t * 16 + g8 + (c4 & 1) * 8];
#pragma unroll
            for (int n = 0; n < 2; n++)
                sb[n] = xsc[buf * FN + wn * 16 + n * 8 + g8];
            auto block = [&](auto tag) {
                constexpr int b = decltype(tag)::v;
                uint32_t bb[4];
                /* tiles of 8 choices × 16 bytes: (choices 0-7, bytes 0-15), (0-7, 16-31), (8-15, …) */
                k_ldsm4(bb, xs + (buf * FN + wn * 16 + (lane >> 4) * 8 + (lane & 7)) * FXR + b * 32 +
                                (lane >> 3 & 1) * 16);
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    const uint8_t *p = ws + (buf * FM + wr * 64 + t * 16 + g8) * FWR + b * 16 + c4 * 2;
                    const uint32_t af[4] = {k_e2m1x4(*(const uint16_t *)p), k_e2m1x4(*(const uint16_t *)(p + 8 * FWR)),
                                            k_e2m1x4(*(const uint16_t *)(p + 8)),
                                            k_e2m1x4(*(const uint16_t *)(p + 8 * FWR + 8))};
                    k_mma_fp4<b>(acc[t][0], af, bb[0], bb[1], sa[t], sb[0]);
                    k_mma_fp4<b>(acc[t][1], af, bb[2], bb[3], sa[t], sb[1]);
                }
            };
            block(blk_tag<0>());
            block(blk_tag<1>());
            block(blk_tag<2>());
            block(blk_tag<3>());
            __syncthreads();                                       /* this half may be overwritten */
        }
        if (!UP) {
#pragma unroll
            for (int i = 0; i < 32; i++) {
                const int t = i >> 3, n = i >> 2 & 1, e = i & 3;
                const int32_t en = ent[wn * 16 + n * 8 + c4 * 2 + (e & 1)];
                if (en >= 0)
                    y[(int64_t)en * H + r0 + wr * 64 + t * 16 + g8 + (e >> 1) * 8] = k_f32_to_bf16(acc[t][n][e]);
            }
            continue;
        }
        /* h = act(w1 x) in bf16, through shared memory; then a thread per
         * choice and block of 32 rows quantizes it */
        uint16_t *hs = (uint16_t *)fsm;                            /* [FN][FM + 8] */
#pragma unroll
        for (int i = 0; i < 32; i++) {
            const int t = i >> 3, n = i >> 2 & 1, e = i & 3;
            hs[(wn * 16 + n * 8 + c4 * 2 + (e & 1)) * (FM + 8) + wr * 64 + t * 16 + g8 + (e >> 1) * 8] =
                k_f32_to_bf16(ath_relu2_tanh(acc[t][n][e]));
        }
        __syncthreads();
        const int32_t en = ent[tid >> 2];
        if (en >= 0) {
            const uint16_t *v = hs + (tid >> 2) * (FM + 8) + (tid & 3) * 32;
            uint32_t amax = 0;
#pragma unroll
            for (int i = 0; i < 32; i++)
                amax = v[i] > amax ? v[i] : amax;                  /* h >= 0: bf16 bits are in order */
            amax <<= 16;
            const float inv = ath_fp4_block(amax).inv;
            uint32_t r[8];
#pragma unroll
            for (int i = 0; i < 8; i++)
                r[i] = 0;
#pragma unroll
            for (int i = 0; i < 32; i++)
                r[i >> 2] |= k_e4m3(ath_fp4_act(k_bf16_to_f32(v[i]), inv)) << (8 * (i & 3));
            uint8_t *dst = h + (int64_t)en * I * 2;
            const int64_t b = r0 / 32 + (tid & 3);
            ((uint4 *)(dst + b * 32))[0] = make_uint4(r[0], r[1], r[2], r[3]);
            ((uint4 *)(dst + b * 32))[1] = make_uint4(r[4], r[5], r[6], r[7]);
            dst[I + b] = (uint8_t)k_e8m0(amax);
        }
    }
}
#endif /* FP4_MMA */

extern "C" bool ath_moe_fp4_mma_fits(const ath_device *d, const ath_tensor *x, const ath_tensor *h,
                                     const ath_tensor *y, int64_t inter)
{
#ifdef FP4_MMA
    const int64_t H = x->shape[1];
    return d->cc_major == 12 && d->smem_per_block >= FM_SMEM + 4096 && x->dtype == ATH_DTYPE_BF16 &&
           h->dtype == ATH_DTYPE_BF16 && y->dtype == ATH_DTYPE_BF16 && inter % FM == 0 && H % FM == 0 &&
           inter >= inter / 32 + H + H / 32 && (uintptr_t)h->data % 16 == 0;
#else
    (void)d, (void)x, (void)h, (void)y, (void)inter;
    return false;
#endif
}

extern "C" ath_status ath_moe_fp4_quant_launch(const ath_device *d, const ath_tensor *x, int64_t k, int64_t inter,
                                               ath_tensor *h)
{
#ifdef FP4_MMA
    const int64_t T = x->shape[0], H = x->shape[1];
    if (T * k == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    fp4_quant<<<k_blocks(T * H, 256), 256, 0, k_stream(d)>>>((const uint16_t *)x->data, (uint8_t *)h->data, T, H,
                                                             inter, k);
    return ath_gpu_launched("fp4_quant");
#else
    (void)d, (void)x, (void)k, (void)inter, (void)h;
    return ATH_ERR_UNSUPPORTED;
#endif
}

extern "C" ath_status ath_moe_fp4_mma_launch(const ath_device *d, const ath_tensor *x, int64_t k, const int32_t *order,
                                             const int32_t *start, const int32_t *count, const int32_t *gid, int32_t G,
                                             const void *const *tab, const void *ring, size_t mb, int64_t n_experts,
                                             int64_t inter, ath_tensor *h, ath_tensor *y)
{
#ifdef FP4_MMA
    const int64_t H = x->shape[1];
    if (x->shape[0] * k == 0 || G == 0)
        return ATH_OK;
    if (G > LIST_MAX)
        return ATH_ERR_INVALID_ARG;
    ATH_CHECK(ath_gpu_use(d));
    static bool attr = false;
    if (!attr) {
        if (cudaFuncSetAttribute(fp4_mma<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, FM_SMEM) != cudaSuccess ||
            cudaFuncSetAttribute(fp4_mma<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, FM_SMEM) != cudaSuccess)
            return ath_gpu_launched("fp4_mma (shared memory)");
        attr = true;
    }
    const list_args a = {order, start, count, gid, G, tab, (const char *)ring, mb, 2, n_experts};
    const unsigned blocks = (unsigned)(2 * d->n_sm);
    fp4_mma<true><<<blocks, FM_THREADS, FM_SMEM, k_stream(d)>>>(a, (uint8_t *)h->data, (uint16_t *)y->data, k, inter,
                                                                H);
    ATH_CHECK(ath_gpu_launched("fp4_mma up"));
    fp4_mma<false><<<blocks, FM_THREADS, FM_SMEM, k_stream(d)>>>(a, (uint8_t *)h->data, (uint16_t *)y->data, k, inter,
                                                                 H);
    return ath_gpu_launched("fp4_mma down");
#else
    (void)d, (void)x, (void)k, (void)order, (void)start, (void)count, (void)gid, (void)G, (void)tab, (void)ring;
    (void)mb, (void)n_experts, (void)inter, (void)h, (void)y;
    return ATH_ERR_UNSUPPORTED;
#endif
}
