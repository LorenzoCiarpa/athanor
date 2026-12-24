/* moe.cu: the mixture-of-experts kernels (step 12). See ops.h and moe.c.
 *
 * route: one warp per token. The lanes take the logits in turn; the maximum
 * and the sum of exponentials are warp reductions; the k choices are k warp
 * arg-max reductions over what is left (the larger probability, on ties the
 * lower index, as the reference); lane 0 renormalizes in order of rank and
 * writes the choices sorted by expert index.
 *
 * combine: one thread per output element, the routed sum as a chain of fused
 * multiply-adds in the order of the choices, then the shared term, as
 * moe.c.
 *
 * experts: the routed experts whose weights are on the device. expert_up: a
 * half-warp per (token, choice, row i of the expert's width): g = gate_i · x
 * and u = up_i · x as canonical Q8_0 dot products (k_q8_dot), then
 * h_i = silu(g) · u with the canonical SiLU, each rounded as moe.c rounds
 * them. expert_down: a half-warp per (token, choice, output row): down_r · h.
 * An expert whose pointer in the table is NULL is not on the device: its
 * half-warps skip it (the CPU computes it, with the same bits), and a block
 * whose rows all belong to such experts leaves at once. Weights in f32 or
 * bf16 (a model whose experts are not Q8_0, which tiering does not place)
 * take a plain dot: lane j sums the terms k = j mod 16 in order, then the
 * tree; within tolerance of the reference, not its bits.
 */
#include "ops/cuda/mma.cuh"
#include "ops/cuda/moe_list.cuh"
#include "ops/cuda/q8_0.cuh"
#include "ops/ops.h"

static __global__ void route_kernel(const float *logits, int32_t *ids, void *w, int wdt, int64_t T, int64_t n,
                                    int k)
{
    const int lane = threadIdx.x % ATH_WARP;
    const int64_t t = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / ATH_WARP;
    if (t >= T)
        return;
    const float *l = logits + t * n;
    float mx = -INFINITY;
    for (int64_t e = lane; e < n; e += ATH_WARP)
        mx = fmaxf(mx, l[e]);
    for (int m = ATH_WARP / 2; m > 0; m >>= 1)
        mx = fmaxf(mx, ath_shfl_xor(mx, m));
    float sum = 0.0f;
    for (int64_t e = lane; e < n; e += ATH_WARP)
        sum += expf(l[e] - mx);
    sum = k_warp_sum(sum);

    int32_t pick[ATH_MOE_MAX_K];
    float p[ATH_MOE_MAX_K];
    for (int j = 0; j < k; j++) {
        float bv = -1.0f;
        int32_t bi = INT32_MAX;
        for (int64_t e = lane; e < n; e += ATH_WARP) {
            bool taken = false;
            for (int i = 0; i < j; i++)
                taken |= pick[i] == e;
            const float pe = expf(l[e] - mx) / sum;
            if (!taken && (pe > bv || (pe == bv && e < bi))) {
                bv = pe;
                bi = (int32_t)e;
            }
        }
        for (int m = ATH_WARP / 2; m > 0; m >>= 1) {
            const float ov = ath_shfl_xor(bv, m);
            const int32_t oi = ath_shfl_xor(bi, m);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        pick[j] = bi;
        p[j] = bv;
    }
    if (lane != 0)
        return;
    float ps = 0.0f;
    for (int j = 0; j < k; j++)
        ps += p[j];
    for (int j = 0; j < k; j++) {
        int r = 0;
        for (int i = 0; i < k; i++)
            r += pick[i] < pick[j];
        ids[t * k + r] = pick[j];
        k_st(w, wdt, t * k + r, p[j] / ps);
    }
}

/* route_kernel for n ≤ 32 PER experts, a multiple of 32 (2026-12-22): the
 * same expressions and comparisons in the same order, so the same choices
 * and weights, but lane l computes the probabilities of experts l, l + 32,
 * ... once and keeps them in registers, with a bit per expert taken. The
 * plain kernel recomputed every exponential and walked the choices so far
 * in each of the k rounds: 13.7 µs per token and layer on Qwen4. */
template <int PER>
static __global__ void route_reg(const float *logits, int32_t *ids, void *w, int wdt, int64_t T, int64_t n, int k)
{
    const int lane = threadIdx.x % ATH_WARP;
    const int64_t t = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / ATH_WARP;
    if (t >= T)
        return;
    const float *l = logits + t * n;
    float lv[PER];
#pragma unroll
    for (int q = 0; q < PER; q++)
        lv[q] = q * ATH_WARP < n ? l[lane + q * ATH_WARP] : 0.0f;
    float mx = -INFINITY;
#pragma unroll
    for (int q = 0; q < PER; q++)
        if (q * ATH_WARP < n)
            mx = fmaxf(mx, lv[q]);
    for (int m = ATH_WARP / 2; m > 0; m >>= 1)
        mx = fmaxf(mx, ath_shfl_xor(mx, m));
    float sum = 0.0f;
#pragma unroll
    for (int q = 0; q < PER; q++)
        if (q * ATH_WARP < n)
            sum += expf(lv[q] - mx);
    sum = k_warp_sum(sum);
    float pe[PER];
#pragma unroll
    for (int q = 0; q < PER; q++)
        pe[q] = expf(lv[q] - mx) / sum;

    int32_t pick[ATH_MOE_MAX_K];
    float p[ATH_MOE_MAX_K];
    uint32_t taken = 0;
    for (int j = 0; j < k; j++) {
        float bv = -1.0f;
        int32_t bi = INT32_MAX;
#pragma unroll
        for (int q = 0; q < PER; q++) {
            const int32_t e = lane + q * ATH_WARP;
            if (q * ATH_WARP < n && !(taken >> q & 1u) && (pe[q] > bv || (pe[q] == bv && e < bi))) {
                bv = pe[q];
                bi = e;
            }
        }
        for (int m = ATH_WARP / 2; m > 0; m >>= 1) {
            const float ov = ath_shfl_xor(bv, m);
            const int32_t oi = ath_shfl_xor(bi, m);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        pick[j] = bi;
        p[j] = bv;
        if (bi != INT32_MAX && bi % ATH_WARP == lane)
            taken |= 1u << (bi / ATH_WARP);
    }
    if (lane != 0)
        return;
    float ps = 0.0f;
    for (int j = 0; j < k; j++)
        ps += p[j];
    for (int j = 0; j < k; j++) {
        int r = 0;
        for (int i = 0; i < k; i++)
            r += pick[i] < pick[j];
        ids[t * k + r] = pick[j];
        k_st(w, wdt, t * k + r, p[j] / ps);
    }
}

extern "C" ath_status ath_moe_route_launch(const ath_device *d, const ath_tensor *logits, ath_tensor *ids,
                                           ath_tensor *w)
{
    const int64_t T = logits->shape[0], n = logits->shape[1];
    const int k = (int)ids->shape[1];
    if (T == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    if (n % ATH_WARP == 0 && n <= 8 * ATH_WARP) {
        route_reg<8><<<k_blocks(T * ATH_WARP, 128), 128, 0, k_stream(d)>>>((const float *)logits->data,
                                                                           (int32_t *)ids->data, w->data, w->dtype,
                                                                           T, n, k);
        return ath_gpu_launched("route_reg");
    }
    route_kernel<<<k_blocks(T * ATH_WARP, 128), 128, 0, k_stream(d)>>>((const float *)logits->data,
                                                                       (int32_t *)ids->data, w->data, w->dtype, T, n,
                                                                       k);
    return ath_gpu_launched("route_kernel");
}

static __global__ void combine_kernel(const void *y, int ydt, const void *w, int wdt, const void *ys, int ysdt,
                                      const void *sg, int sgdt, void *out, int odt, int64_t T, int64_t k, int64_t H)
{
    K_FOR(e, T * H) {
        const int64_t t = e / H, h = e % H;
        float acc = 0.0f;
        for (int64_t j = 0; j < k; j++)
            acc = fmaf(k_ld(w, wdt, t * k + j), k_ld(y, ydt, (t * k + j) * H + h), acc);
        if (ys)
            acc = acc + k_ld(ys, ysdt, e) * (1.0f / (1.0f + expf(-k_ld(sg, sgdt, t))));
        k_st(out, odt, e, acc);
    }
}

extern "C" ath_status ath_moe_combine_launch(const ath_device *d, const ath_tensor *y, const ath_tensor *w,
                                             const ath_tensor *ys, const ath_tensor *sg, ath_tensor *out)
{
    const int64_t T = y->shape[0], k = y->shape[1], H = y->shape[2];
    if (T * H == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    combine_kernel<<<k_blocks(T * H, 256), 256, 0, k_stream(d)>>>(
        y->data, y->dtype, w->data, w->dtype, ys ? ys->data : NULL, ys ? ys->dtype : 0, sg ? sg->data : NULL,
        sg ? sg->dtype : 0, out->data, out->dtype, T, k, H);
    return ath_gpu_launched("combine_kernel");
}

/* ---- the routed experts on the device -------------------------------------------- */

#define EX_WARPS 4                    /* 8 rows (half-warps) per block */

/* A dot product of a float row (f32 or bf16) with x, by the half-warp. */
static __device__ __forceinline__ float k_float_dot(const void *row, int wdt, const void *x, int xdt, int64_t xoff,
                                                    int64_t K, int j, bool live)
{
    float acc = 0.0f;
    for (int64_t c = j; live && c < K; c += 16)
        acc = fmaf(k_ld(row, wdt, c), k_ld(x, xdt, xoff + c), acc);
    return k_q8_tree(acc);
}

static __device__ __forceinline__ float k_row_dot(const void *w, int wdt, int64_t row, const void *x, int xdt,
                                                  int64_t xoff, int64_t K, unsigned char *region, int j, bool live)
{
    if (wdt == ATH_DTYPE_Q8_0)
        return k_q8_dot((const uint8_t *)w + (live ? row : 0) * (K / ATH_Q8_0_BLOCK) * ATH_Q8_0_BYTES, x, xdt, xoff,
                        K, region, j, live);
    if (wdt == ATH_DTYPE_Q8_0_R16)
        return k_r16_dot((const uint8_t *)w + (live ? row : 0) * (K / ATH_Q8_0_R16_BLOCK) * ATH_Q8_0_R16_BYTES, x,
                         xdt, xoff, K, region, j, live);
    const size_t es = wdt == ATH_DTYPE_BF16 ? 2 : 4;
    return k_float_dot((const char *)w + (size_t)(live ? row : 0) * (size_t)K * es, wdt, x, xdt, xoff, K, j, live);
}

/* h[t, c, i] = silu(gate_i · x_t) · (up_i · x_t) for the experts on the device. */
static __global__ void __launch_bounds__(EX_WARPS * ATH_WARP)
expert_up(const void *x, int xdt, const int32_t *ids, const void *const *tab, int wdt, int64_t n_experts, void *h,
          int hdt, int64_t T, int64_t k, int64_t I, int64_t H)
{
    __shared__ __align__(16) unsigned char stage[2 * EX_WARPS][Q8_REGION];
    const int j = threadIdx.x & 15, half = threadIdx.x >> 4;
    const int64_t o = (int64_t)blockIdx.x * (2 * EX_WARPS) + half;   /* (t, c, i) */
    const int64_t tc = o / I, i = o % I;
    const void *gw = NULL, *uw = NULL;
    if (o < T * k * I) {
        const int32_t e = ids[tc];
        if (e >= 0 && e < n_experts) {
            gw = tab[e];
            uw = tab[n_experts + e];
        }
    }
    const bool live = gw != NULL && uw != NULL;
    if (!__syncthreads_or(live))
        return;
    const int64_t t = tc / k;
    const float g = k_row_dot(gw, wdt, i, x, xdt, t * H, H, stage[half], j, live);
    const float u = k_row_dot(uw, wdt, i, x, xdt, t * H, H, stage[half], j, live);
    if (live && j == 0)
        k_st(h, hdt, o, ath_q8_silu(k_round(hdt, g)) * k_round(hdt, u));
}

/* y[t, c, r] = down_r · h[t, c] for the experts on the device. */
static __global__ void __launch_bounds__(EX_WARPS * ATH_WARP)
expert_down(const void *h, int hdt, const int32_t *ids, const void *const *tab, int wdt, int64_t n_experts, void *y,
            int ydt, int64_t T, int64_t k, int64_t I, int64_t H)
{
    __shared__ __align__(16) unsigned char stage[2 * EX_WARPS][Q8_REGION];
    const int j = threadIdx.x & 15, half = threadIdx.x >> 4;
    const int64_t o = (int64_t)blockIdx.x * (2 * EX_WARPS) + half;   /* (t, c, r) */
    const int64_t tc = o / H, r = o % H;
    const void *dw = NULL;
    if (o < T * k * H) {
        const int32_t e = ids[tc];
        if (e >= 0 && e < n_experts)
            dw = tab[2 * n_experts + e];
    }
    const bool live = dw != NULL;
    if (!__syncthreads_or(live))
        return;
    const float v = k_row_dot(dw, wdt, r, h, hdt, tc * I, I, stage[half], j, live);
    if (live && j == 0)
        k_st(y, ydt, o, v);
}

extern "C" ath_status ath_moe_experts_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *ids,
                                             const void *const *tab, ath_dtype wdt, int64_t n_experts, int64_t inter,
                                             ath_tensor *h, ath_tensor *y)
{
    const int64_t T = x->shape[0], H = x->shape[1], k = ids->shape[1];
    if (T * k == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    const int per = 2 * EX_WARPS;
    expert_up<<<(unsigned)((T * k * inter + per - 1) / per), EX_WARPS * ATH_WARP, 0, k_stream(d)>>>(
        x->data, x->dtype, (const int32_t *)ids->data, tab, wdt, n_experts, h->data, h->dtype, T, k, inter, H);
    ATH_CHECK(ath_gpu_launched("expert_up"));
    expert_down<<<(unsigned)((T * k * H + per - 1) / per), EX_WARPS * ATH_WARP, 0, k_stream(d)>>>(
        h->data, h->dtype, (const int32_t *)ids->data, tab, wdt, n_experts, y->data, y->dtype, T, k, inter, H);
    return ath_gpu_launched("expert_down");
}

/* ---- experts streamed to the device (step 17) --------------------------------------
 *
 * sort: the choices (t, c) of a pass grouped by expert, in the order of
 * t k + c within each expert. One warp per expert, ballots over the
 * choices: sort_count gives count[e]; sort_place gives start[e] (the
 * choices of the experts before e) and order[start[e] … start[e] +
 * count[e]).
 *
 * expert_up_list, expert_down_list: expert_up and expert_down over the
 * choices of a group of experts only (the ones in slots, or a chunk of the
 * ring), so that a launch costs what its group's choices cost. A block
 * first sums the group's counts in shared memory; then its half-warps
 * stride over the group's rows (choice × row of the expert), each finding
 * its expert by a binary search over the running counts. An expert's
 * weights at tab[e] (slots, ring NULL) or in the ring (the group's expert
 * g at ring + 3 g · mb: gate, up, down). The dot products and roundings
 * are expert_up's and expert_down's: the same bits. */

#define LIST_BLOCKS 1024    /* blocks of a list launch    */

static __global__ void sort_count(const int32_t *ids, int64_t n, int64_t E, int32_t *count)
{
    const int lane = threadIdx.x & 31;
    const int64_t e = (int64_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (e >= E)
        return;
    int32_t c = 0;
    for (int64_t i0 = 0; i0 < n; i0 += 32) {
        const int64_t i = i0 + lane;
        c += __popc(__ballot_sync(0xffffffffu, i < n && ids[i] == e));
    }
    if (lane == 0)
        count[e] = c;
}

static __global__ void sort_place(const int32_t *ids, int64_t n, int64_t E, const int32_t *count, int32_t *start,
                                  int32_t *order)
{
    const int lane = threadIdx.x & 31;
    const int64_t e = (int64_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (e >= E)
        return;
    int32_t s = 0;
    for (int64_t j = lane; j < e; j += 32)
        s += count[j];
    for (int o = 16; o >= 1; o /= 2)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0)
        start[e] = s;
    for (int64_t i0 = 0; i0 < n; i0 += 32) {
        const int64_t i = i0 + lane;
        const bool hit = i < n && ids[i] == e;
        const unsigned m = __ballot_sync(0xffffffffu, hit);
        if (hit)
            order[s + __popc(m & ((1u << lane) - 1u))] = (int32_t)i;
        s += __popc(m);
    }
}

static __global__ void __launch_bounds__(EX_WARPS * ATH_WARP)
expert_up_list(list_args a, const void *x, int xdt, int wdt, void *h, int hdt, int64_t k, int64_t I, int64_t H)
{
    __shared__ __align__(16) unsigned char stage[2 * EX_WARPS][Q8_REGION];
    __shared__ int32_t pre[LIST_MAX + 1], st[LIST_MAX];
    list_prefix(a, pre, st);
    const int j = threadIdx.x & 15, hw = threadIdx.x >> 4;
    const int64_t W = (int64_t)pre[a.G] * I;
    for (int64_t base = ((int64_t)blockIdx.x * EX_WARPS + (threadIdx.x >> 5)) * 2; base < W;
         base += (int64_t)gridDim.x * EX_WARPS * 2) {
        const int64_t o = base + (hw & 1);
        const bool live = o < W;
        int64_t entry = 0, i = 0;
        const void *gw = NULL, *uw = NULL;
        if (live) {
            const int64_t q = o / I;
            i = o % I;
            const int g = list_find(pre, a.G, q);
            entry = a.order[st[g] + (q - pre[g])];
            gw = list_w(a, g, 0);
            uw = list_w(a, g, 1);
        }
        const int64_t t = entry / k;
        const float gv = k_row_dot(gw, wdt, i, x, xdt, t * H, H, stage[hw], j, live);
        const float uv = k_row_dot(uw, wdt, i, x, xdt, t * H, H, stage[hw], j, live);
        if (live && j == 0)
            k_st(h, hdt, entry * I + i, ath_q8_silu(k_round(hdt, gv)) * k_round(hdt, uv));
    }
}

static __global__ void __launch_bounds__(EX_WARPS * ATH_WARP)
expert_down_list(list_args a, const void *h, int hdt, int wdt, void *y, int ydt, int64_t I, int64_t H)
{
    __shared__ __align__(16) unsigned char stage[2 * EX_WARPS][Q8_REGION];
    __shared__ int32_t pre[LIST_MAX + 1], st[LIST_MAX];
    list_prefix(a, pre, st);
    const int j = threadIdx.x & 15, hw = threadIdx.x >> 4;
    const int64_t W = (int64_t)pre[a.G] * H;
    for (int64_t base = ((int64_t)blockIdx.x * EX_WARPS + (threadIdx.x >> 5)) * 2; base < W;
         base += (int64_t)gridDim.x * EX_WARPS * 2) {
        const int64_t o = base + (hw & 1);
        const bool live = o < W;
        int64_t entry = 0, r = 0;
        const void *dw = NULL;
        if (live) {
            const int64_t q = o / H;
            r = o % H;
            const int g = list_find(pre, a.G, q);
            entry = a.order[st[g] + (q - pre[g])];
            dw = list_w(a, g, 2);
        }
        const float v = k_row_dot(dw, wdt, r, h, hdt, entry * I, I, stage[hw], j, live);
        if (live && j == 0)
            k_st(y, ydt, entry * H + r, v);
    }
}

/* ---- streamed experts on the tensor cores (step 17) ---------------------------------
 *
 * ex_mma: the experts of a group (as the list kernels) over their choices,
 * in tiles of EN choices × EM weight rows, on the tensor cores; Q8_0_R16
 * weights, bf16 activations. UP: gate and up of 64 rows i together (EM =
 * 128 rows of A), h = silu(g) · u with expert_up's roundings; DOWN: 128
 * rows of down. Persistent: a block takes tile after tile (group member,
 * choice tile, row tile), found by a binary search over the group's running
 * tile counts. 4 warps as 2 × 2: 64 rows of A × 16 choices, 4 × 2 tiles of
 * mma.m16n8k16, the weights as A, the choices' activations as B.
 *
 * A step takes 128 elements: blocks j0 … j0 + 3 of an R16 group, where
 * element i of block j is byte 32 + 16 i + j. Each thread loads the next
 * step's words into registers (4 bytes: the 4 blocks at one element) while
 * the step computes, then regroups them with byte permutes into the
 * canonical order in shared memory (4 consecutive elements of a block per
 * word), with the 4 blocks' scales as floats. The A fragments are then
 * 16-bit loads of two int8 values, exact in bf16; per block the two k16
 * products go into a fresh fp32 tile, then acc += d · tile, as q8_mma (the
 * sums inside a block in the tensor cores' order: within tolerance of the
 * canonical order, and the same for every expert of a pass wherever it
 * is). */

#define EM 128         /* rows of A per tile                       */
#define EN 32          /* choices per tile                         */
#define EKS 128        /* elements per step: 4 blocks of an R16 group */
#define ECR 136        /* bytes per row of regrouped weights: 128 + 8 */
#define EXR 136        /* bf16 per row of activations: 128 + 8     */
#define E_THREADS 128
#define E_SMEM (EM * ECR + EM * 4 * 4 + 2 * EN * EXR * 2)

#ifdef ATH_HAVE_MMA
static __device__ __forceinline__ void k_cp_wait_one_e(void)
{
#ifdef ATH_MMA_ARCH
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

static __device__ __forceinline__ uint32_t k_i8x2_bf16e(uint32_t v)
{
    return k_pack_bf16_finite((float)(int8_t)(v & 0xffu), (float)(int8_t)((v >> 8) & 0xffu));
}

template <bool UP>
static __global__ void __launch_bounds__(E_THREADS)
ex_mma(list_args a, const uint16_t *x, uint16_t *out, int64_t k, int64_t I, int64_t H)
{
    extern __shared__ __align__(16) unsigned char esm[];
    uint8_t *cw = esm;                                          /* [EM][ECR]     */
    float *sc = (float *)(esm + EM * ECR);                      /* [EM][4]       */
    uint16_t *xs = (uint16_t *)(esm + EM * ECR + EM * 16);      /* [2][EN][EXR]  */
    __shared__ int32_t pre[LIST_MAX + 1], st[LIST_MAX], cnt[LIST_MAX], ent[EN];
    tile_prefix(a, EN, pre, st, cnt);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wr = warp & 1, wn = warp >> 1, g8 = lane >> 2, c2 = (lane & 3) * 2;
    const int64_t K = UP ? H : I, MT = UP ? I / 64 : H / EM, steps = K / EKS;
    const size_t rowb = (size_t)(K / ATH_Q8_0_R16_BLOCK) * ATH_Q8_0_R16_BYTES;
    const int64_t W = (int64_t)pre[a.G] * MT;

    for (int64_t wi = blockIdx.x; wi < W; wi += gridDim.x) {
        const int64_t q = wi / MT;
        const int64_t mt = wi % MT;
        const int gm = list_find(pre, a.G, q);
        const int64_t nt = q - pre[gm];
        const int64_t nrows = cnt[gm] - nt * EN < EN ? cnt[gm] - nt * EN : EN;
        __syncthreads();                                        /* the last tile is done */
        if (tid < EN)
            ent[tid] = tid < nrows ? a.order[st[gm] + nt * EN + tid] : -1;
        __syncthreads();
        const uint8_t *w0 = (const uint8_t *)list_w(a, gm, UP ? 0 : 2);
        const uint8_t *w1 = UP ? (const uint8_t *)list_w(a, gm, 1) : w0;
        const int64_t r0 = UP ? mt * 64 : mt * EM;
        /* row r of A: gate (r < 64) or up rows r0 + r % 64, or down rows r0 + r */
        auto arow = [&](int r) -> const uint8_t * {
            if (UP)
                return (r < 64 ? w0 : w1) + (size_t)(r0 + (r & 63)) * rowb;
            return w0 + (size_t)(r0 + r) * rowb;
        };

        uint32_t rw[8][4], rs[2];
        auto load_w = [&](int64_t s) {
            const int64_t grp = s >> 2;
            const int j0 = (int)(s & 3) * 4;
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int unit = tid + u * E_THREADS, r = unit >> 3, i4 = unit & 7;
                const uint8_t *row = arow(r) + grp * ATH_Q8_0_R16_BYTES + 32 + j0;
#pragma unroll
                for (int v = 0; v < 4; v++)
                    rw[u][v] = __ldg((const uint32_t *)(row + 16 * (4 * i4 + v)));
            }
            const uint8_t *row = arow(tid) + grp * ATH_Q8_0_R16_BYTES + 2 * j0;
            rs[0] = __ldg((const uint32_t *)row);
            rs[1] = __ldg((const uint32_t *)row + 1);
        };
        auto store_w = [&]() {
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int unit = tid + u * E_THREADS, r = unit >> 3, i4 = unit & 7;
                const uint32_t lo01 = __byte_perm(rw[u][0], rw[u][1], 0x5140);
                const uint32_t hi01 = __byte_perm(rw[u][0], rw[u][1], 0x7362);
                const uint32_t lo23 = __byte_perm(rw[u][2], rw[u][3], 0x5140);
                const uint32_t hi23 = __byte_perm(rw[u][2], rw[u][3], 0x7362);
                uint32_t *dst = (uint32_t *)(cw + r * ECR) + i4;
                dst[0] = __byte_perm(lo01, lo23, 0x5410);
                dst[8] = __byte_perm(lo01, lo23, 0x7632);
                dst[16] = __byte_perm(hi01, hi23, 0x5410);
                dst[24] = __byte_perm(hi01, hi23, 0x7632);
            }
            float *d = sc + tid * 4;
            d[0] = ath_f16_to_f32((uint16_t)(rs[0] & 0xffffu));
            d[1] = ath_f16_to_f32((uint16_t)(rs[0] >> 16));
            d[2] = ath_f16_to_f32((uint16_t)(rs[1] & 0xffffu));
            d[3] = ath_f16_to_f32((uint16_t)(rs[1] >> 16));
        };
        auto load_x = [&](int64_t s, int buf) {
#pragma unroll
            for (int u = 0; u < (EN * 16) / E_THREADS; u++) {
                const int unit = tid + u * E_THREADS, r = unit >> 4, qq = unit & 15;
                const int32_t e = ent[r];
                const bool ok = e >= 0;
                const int64_t src = ok ? (UP ? e / k : e) : 0;
                k_cp16(xs + (buf * EN + r) * EXR + qq * 8, x + src * K + s * EKS + qq * 8, ok);
            }
            k_cp_commit();
        };

        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
                for (int e = 0; e < 4; e++)
                    acc[i][j][e] = 0.0f;
        /* rows of A of the warp's tile t */
        auto crow = [&](int t) -> int { return UP ? (t >> 1) * 64 + wr * 32 + (t & 1) * 16 : wr * 64 + t * 16; };

        load_w(0);
        load_x(0, 0);
        store_w();
        for (int64_t s = 0; s < steps; s++) {
            const int buf = (int)(s & 1);
            const bool more = s + 1 < steps;
            if (more) {
                load_w(s + 1);
                load_x(s + 1, buf ^ 1);
                k_cp_wait_one_e();
            } else {
                k_cp_wait_all();
            }
            __syncthreads();
            const uint16_t *xb = xs + buf * EN * EXR;
#pragma unroll
            for (int b = 0; b < 4; b++) {
                float tmp[4][2][4];
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int j = 0; j < 2; j++)
#pragma unroll
                        for (int e = 0; e < 4; e++)
                            tmp[i][j][e] = 0.0f;
#pragma unroll
                for (int kk = 0; kk < ATH_Q8_0_BLOCK; kk += 16) {
                    const int mat = lane >> 3, rr = lane & 7;
                    uint32_t bb[4];
                    k_ldsm4(bb, xb + (wn * 16 + (mat >> 1) * 8 + rr) * EXR + b * 32 + kk + (mat & 1) * 8);
#pragma unroll
                    for (int t = 0; t < 4; t++) {
                        const uint8_t *p0 = cw + (crow(t) + g8) * ECR + b * 32 + kk + c2;
                        const uint8_t *p8 = p0 + 8 * ECR;
                        uint32_t af[4];
                        af[0] = k_i8x2_bf16e(*(const uint16_t *)p0);
                        af[1] = k_i8x2_bf16e(*(const uint16_t *)p8);
                        af[2] = k_i8x2_bf16e(*(const uint16_t *)(p0 + 8));
                        af[3] = k_i8x2_bf16e(*(const uint16_t *)(p8 + 8));
                        k_mma_bf16(tmp[t][0], af, bb[0], bb[1]);
                        k_mma_bf16(tmp[t][1], af, bb[2], bb[3]);
                    }
                }
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    const float d0 = sc[(crow(t) + g8) * 4 + b], d8 = sc[(crow(t) + g8 + 8) * 4 + b];
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        acc[t][j][0] = fmaf(d0, tmp[t][j][0], acc[t][j][0]);
                        acc[t][j][1] = fmaf(d0, tmp[t][j][1], acc[t][j][1]);
                        acc[t][j][2] = fmaf(d8, tmp[t][j][2], acc[t][j][2]);
                        acc[t][j][3] = fmaf(d8, tmp[t][j][3], acc[t][j][3]);
                    }
                }
            }
            __syncthreads();                                    /* done with this step's weights */
            if (more)
                store_w();
        }
        /* the tile's outputs */
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int32_t en = ent[wn * 16 + j * 8 + c2 + (e & 1)];
                if (en < 0)
                    continue;
                if (UP) {
#pragma unroll
                    for (int t = 0; t < 2; t++) {
                        const int64_t i = r0 + wr * 32 + t * 16 + g8 + (e >> 1) * 8;
                        const float gv = acc[t][j][e], uv = acc[t + 2][j][e];
                        k_st(out, ATH_DTYPE_BF16, (int64_t)en * I + i,
                             ath_q8_silu(k_round(ATH_DTYPE_BF16, gv)) * k_round(ATH_DTYPE_BF16, uv));
                    }
                } else {
#pragma unroll
                    for (int t = 0; t < 4; t++) {
                        const int64_t r = r0 + wr * 64 + t * 16 + g8 + (e >> 1) * 8;
                        k_st(out, ATH_DTYPE_BF16, (int64_t)en * H + r, acc[t][j][e]);
                    }
                }
            }
    }
}
#endif /* ATH_HAVE_MMA */

extern "C" bool ath_moe_experts_mma_fits(const ath_device *d, const ath_tensor *x, const ath_tensor *h,
                                         const ath_tensor *y, ath_dtype wdt, int64_t inter)
{
#ifdef ATH_HAVE_MMA
    const int64_t H = x->shape[1];
    return d->cc_major >= 8 && d->smem_per_block >= E_SMEM + 4096 && wdt == ATH_DTYPE_Q8_0_R16 &&
           x->dtype == ATH_DTYPE_BF16 && h->dtype == ATH_DTYPE_BF16 && y->dtype == ATH_DTYPE_BF16 &&
           inter % 512 == 0 && H % 512 == 0 && (uintptr_t)x->data % 16 == 0 && (uintptr_t)h->data % 16 == 0;
#else
    (void)d, (void)x, (void)h, (void)y, (void)wdt, (void)inter;
    return false;
#endif
}

extern "C" ath_status ath_moe_experts_mma_launch(const ath_device *d, const ath_tensor *x, int64_t k,
                                                 const int32_t *order, const int32_t *start, const int32_t *count,
                                                 const int32_t *gid, int32_t G, const void *const *tab,
                                                 const void *ring, size_t mb, int64_t n_experts, int64_t inter,
                                                 ath_tensor *h, ath_tensor *y)
{
#ifdef ATH_HAVE_MMA
    const int64_t T = x->shape[0], H = x->shape[1];
    if (T * k == 0 || G == 0)
        return ATH_OK;
    if (G > LIST_MAX)
        return ATH_ERR_INVALID_ARG;
    ATH_CHECK(ath_gpu_use(d));
    static bool attr = false;
    if (!attr) {
        if (cudaFuncSetAttribute(ex_mma<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, E_SMEM) != cudaSuccess ||
            cudaFuncSetAttribute(ex_mma<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, E_SMEM) != cudaSuccess)
            return ath_gpu_launched("ex_mma (shared memory)");
        attr = true;
    }
    const list_args a = {order, start, count, gid, G, tab, (const char *)ring, mb, 3, n_experts};
    const unsigned blocks = (unsigned)(2 * d->n_sm);
    ex_mma<true><<<blocks, E_THREADS, E_SMEM, k_stream(d)>>>(a, (const uint16_t *)x->data, (uint16_t *)h->data, k,
                                                             inter, H);
    ATH_CHECK(ath_gpu_launched("ex_mma up"));
    ex_mma<false><<<blocks, E_THREADS, E_SMEM, k_stream(d)>>>(a, (const uint16_t *)h->data, (uint16_t *)y->data, k,
                                                              inter, H);
    return ath_gpu_launched("ex_mma down");
#else
    (void)d, (void)x, (void)k, (void)order, (void)start, (void)count, (void)gid, (void)G, (void)tab, (void)ring;
    (void)mb, (void)n_experts, (void)inter, (void)h, (void)y;
    return ATH_ERR_UNSUPPORTED;
#endif
}

extern "C" ath_status ath_moe_sort_launch(const ath_device *d, const ath_tensor *ids, int64_t n_experts,
                                          int32_t *count, int32_t *start, int32_t *order)
{
    const int64_t n = ath_tensor_numel(ids);
    if (n_experts == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    const unsigned blocks = (unsigned)((n_experts + 7) / 8);   /* 8 warps per block */
    sort_count<<<blocks, 256, 0, k_stream(d)>>>((const int32_t *)ids->data, n, n_experts, count);
    ATH_CHECK(ath_gpu_launched("sort_count"));
    sort_place<<<blocks, 256, 0, k_stream(d)>>>((const int32_t *)ids->data, n, n_experts, count, start, order);
    return ath_gpu_launched("sort_place");
}

extern "C" ath_status ath_moe_experts_list_launch(const ath_device *d, const ath_tensor *x, int64_t k,
                                                  const int32_t *order, const int32_t *start, const int32_t *count,
                                                  const int32_t *gid, int32_t G, const void *const *tab,
                                                  const void *ring, size_t mb, ath_dtype wdt, int64_t n_experts,
                                                  int64_t inter, ath_tensor *h, ath_tensor *y)
{
    const int64_t T = x->shape[0], H = x->shape[1];
    if (T * k == 0 || G == 0)
        return ATH_OK;
    if (G > LIST_MAX)
        return ATH_ERR_INVALID_ARG;
    ATH_CHECK(ath_gpu_use(d));
    const list_args a = {order, start, count, gid, G, tab, (const char *)ring, mb, 3, n_experts};
    const int64_t most = (T * k * (inter > H ? inter : H) + 2 * EX_WARPS - 1) / (2 * EX_WARPS);
    const unsigned blocks = (unsigned)(most < LIST_BLOCKS ? most : LIST_BLOCKS);
    expert_up_list<<<blocks, EX_WARPS * ATH_WARP, 0, k_stream(d)>>>(a, x->data, x->dtype, wdt, h->data, h->dtype, k,
                                                                    inter, H);
    ATH_CHECK(ath_gpu_launched("expert_up_list"));
    expert_down_list<<<blocks, EX_WARPS * ATH_WARP, 0, k_stream(d)>>>(a, h->data, h->dtype, wdt, y->data, y->dtype,
                                                                      inter, H);
    return ath_gpu_launched("expert_down_list");
}

/* A clock of the device in nanoseconds, for a bound on waiting. */
static __device__ __forceinline__ uint64_t k_now_ns(void)
{
#if defined(__HIP_PLATFORM_AMD__)
    return wall_clock64() * 10ull;   /* 100 MHz */
#else
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}
#define BELL_TIMEOUT_NS 20000000000ull   /* the host gave up after 10 s (ath_moe_serve) */

/* launch.h: the choices and, with an expert away, x to pinned memory, then
 * the count. What a thread writes before __threadfence_system() is seen by
 * the host before what is written after it; the barrier makes the count's
 * write come after every thread's fence. */
static __global__ void bell_kernel(const uint32_t *x, int64_t words, const int32_t *ids, int n, const void *const *tab,
                                   int64_t E, uint32_t *count, uint32_t *x_out, ath_moe_bell *b)
{
    const int i = threadIdx.x;
    int away = 0;
    if (i < n) {
        const int32_t e = ids[i];
        b->ids[i] = e;
        away = e >= 0 && e < E && tab[2 * E + e] == NULL;
    }
    if (__syncthreads_or(away))
        for (int64_t w = i; w < words; w += blockDim.x)
            x_out[w] = x[w];
    __threadfence_system();
    __syncthreads();
    if (i == 0) {
        const uint32_t c = *count + 1;
        *count = c;
        *(volatile uint32_t *)&b->rung = c;
        __threadfence_system();
    }
}

extern "C" ath_status ath_moe_bell_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *ids,
                                          const void *const *tab, int64_t n_experts, uint32_t *count, void *x_out,
                                          ath_moe_bell *bell)
{
    const int64_t n = ath_tensor_numel(ids), bytes = (int64_t)ath_tensor_nbytes(x);
    if (n < 1 || n > ATH_MOE_BELL_IDS || bytes % 4)
        return ATH_ERR_INVALID_ARG;
    ATH_CHECK(ath_gpu_use(d));
    bell_kernel<<<1, ATH_MOE_BELL_IDS, 0, k_stream(d)>>>((const uint32_t *)x->data, bytes / 4, (const int32_t *)ids->data,
                                                         (int)n, tab, n_experts, count, (uint32_t *)x_out, bell);
    return ath_gpu_launched("bell_kernel");
}

/* The CPU's outputs (in pinned host memory, which the device reads over the
 * bus: unified addressing) copied into y where the expert is not on the
 * device: only those rows cross the bus. */
static __global__ void merge_kernel(const int32_t *ids, const void *const *tab, int64_t n_experts, const void *src,
                                    const uint32_t *count, const uint32_t *done, void *y, int64_t T, int64_t k,
                                    int64_t H, size_t es)
{
    if (done) {   /* the CPU's answer, if this block's choices need it (at least 2 us of the bus per look) */
        int away = 0;
        K_FOR(e, T * k * H) {
            const int32_t x = ids[e / H];
            away |= x >= 0 && x < n_experts && tab[2 * n_experts + x] == NULL;
        }
        if (__syncthreads_or(away)) {
            if (threadIdx.x == 0) {
                const uint32_t want = *count;
                const uint64_t t0 = k_now_ns();
                while (*(const volatile uint32_t *)done != want && k_now_ns() - t0 < BELL_TIMEOUT_NS)
                    ;
            }
            __threadfence_system();
            __syncthreads();
        }
    }
    K_FOR(e, T * k * H) {
        const int64_t tc = e / H;
        const int32_t x = ids[tc];
        if (x >= 0 && x < n_experts && tab[2 * n_experts + x] == NULL) {     /* the down projection: every format has one */
            if (es == 2)
                ((uint16_t *)y)[e] = ((const uint16_t *)src)[e];
            else
                ((float *)y)[e] = ((const float *)src)[e];
        }
    }
}

/* The bus (ops.h, ATH_MOE_BUS_PICK): a pass's table, for the experts its n
 * choices name: dev_tab's pointer for an expert on the device, the host
 * copy's for one that goes over the bus, NULL for the CPU's. One block; the
 * entries of the experts not named keep what they had (no kernel reads
 * them). n at most ATH_MOE_BUS_CHOICES. */
static __global__ void bus_plan_kernel(const int32_t *ids, int n, const void *const *dev_tab,
                                       const void *const *bus_tab, int64_t E, int bus, const void **pass)
{
    __shared__ int32_t first[ATH_MOE_BUS_CHOICES], away[ATH_MOE_BUS_CHOICES];
    const int i = threadIdx.x;
    int32_t e = -1;
    if (i < n) {
        e = ids[i];
        e = e >= 0 && e < E ? e : -1;
        int f = 1;   /* the first choice to name e */
        for (int j = 0; j < i && f; j++)
            f = ids[j] != e;
        first[i] = e >= 0 && f;
        away[i] = first[i] && dev_tab[2 * E + e] == NULL;
    }
    __syncthreads();
    if (i >= n || !first[i])
        return;
    int64_t j = 0;   /* e's number among the experts away */
    for (int q = 0; q < i; q++)
        j += away[q];
    const bool over = away[i] && ATH_MOE_BUS_PICK(j, bus);
    for (int mx = 0; mx < 3; mx++) {
        const int64_t at = (int64_t)mx * E + e;
        pass[at] = over ? bus_tab[at] : dev_tab[at];
    }
}

extern "C" ath_status ath_moe_bus_plan_launch(const ath_device *d, const ath_tensor *ids, const void *const *dev_tab,
                                              const void *const *bus_tab, int64_t n_experts, int32_t bus,
                                              const void **pass)
{
    const int64_t n = ath_tensor_numel(ids);
    if (n > ATH_MOE_BUS_CHOICES)
        return ATH_ERR_INVALID_ARG;
    if (n == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    bus_plan_kernel<<<1, ATH_MOE_BUS_CHOICES, 0, k_stream(d)>>>((const int32_t *)ids->data, (int)n, dev_tab, bus_tab,
                                                               n_experts, bus, pass);
    return ath_gpu_launched("bus_plan_kernel");
}

extern "C" ath_status ath_moe_merge_launch(const ath_device *d, const ath_tensor *ids, const void *const *tab,
                                           int64_t n_experts, const void *src, const uint32_t *count,
                                           const uint32_t *done, ath_tensor *y)
{
    const int64_t T = y->shape[0], k = y->shape[1], H = y->shape[2];
    if (T * k * H == 0)
        return ATH_OK;
    ATH_CHECK(ath_gpu_use(d));
    merge_kernel<<<k_blocks(T * k * H, 256), 256, 0, k_stream(d)>>>((const int32_t *)ids->data, tab, n_experts, src,
                                                                    count, done, y->data, T, k, H,
                                                                    ath_dtype_size(y->dtype));
    return ath_gpu_launched("merge_kernel");
}
