/* moe_list.cuh: a group of experts and the choices of a pass that fall on
 * them, as the streamed kernels walk them (step 17; moe.cu, mxfp4.cu).
 * Private to the .cu files of src/ops/cuda/.
 *
 * The choices of a pass are sorted by expert (sort_count, sort_place in
 * moe.cu). A block of a list kernel first sums its group's counts in shared
 * memory, then finds the expert of a row or tile by a binary search.
 */
#ifndef ATH_OPS_MOE_LIST_CUH
#define ATH_OPS_MOE_LIST_CUH

#include "ops/cuda/kernel.cuh"

#define LIST_MAX 256        /* experts in a group at most */

typedef struct {
    const int32_t     *order, *start, *count, *gid;   /* gid [G]: the group's experts */
    int32_t            G;
    const void *const *tab;                           /* slots: 3 n pointers          */
    const char        *ring;                          /* or the ring: mats G matrices */
    size_t             mb;                            /* bytes of one matrix          */
    int                mats;                          /* matrices per ring expert: 3, or 2 (up, down: MXFP4) */
    int64_t            n_experts;
} list_args;

/* The group's running counts pre[0 … G] and first choices st[0 … G) in
 * shared memory (warp 0: eight experts per lane, then a scan of the lanes). */
static __device__ void list_prefix(const list_args &a, int32_t *pre, int32_t *st)
{
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        int32_t c[LIST_MAX / 32], tot = 0;
#pragma unroll
        for (int u = 0; u < LIST_MAX / 32; u++) {
            const int g = lane * (LIST_MAX / 32) + u;
            const int32_t e = g < a.G ? a.gid[g] : -1;
            c[u] = e >= 0 && e < a.n_experts ? a.count[e] : 0;
            if (g < a.G)
                st[g] = e >= 0 && e < a.n_experts ? a.start[e] : 0;
            tot += c[u];
        }
        int32_t inc = tot;
        for (int o = 1; o < 32; o *= 2) {
            const int32_t v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o)
                inc += v;
        }
        int32_t run = inc - tot;
#pragma unroll
        for (int u = 0; u < LIST_MAX / 32; u++) {
            const int g = lane * (LIST_MAX / 32) + u;
            if (g <= a.G)
                pre[g] = run;
            run += c[u];
        }
        if (lane == 31)
            pre[a.G] = inc;
    }
    __syncthreads();
}

/* The choice and the group index of row q of the group's choices. */
static __device__ __forceinline__ int list_find(const int32_t *pre, int32_t G, int64_t q)
{
    int lo = 0, hi = G;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (pre[mid] <= q)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

static __device__ __forceinline__ const void *list_w(const list_args &a, int g, int mx)
{
    if (a.ring)
        return a.ring + ((size_t)(g * a.mats) + (size_t)(mx - (3 - a.mats))) * a.mb;
    return a.tab[(int64_t)mx * a.n_experts + a.gid[g]];
}

/* The group's running tile counts pre[0 … G], first choices st[] and choice
 * counts cnt[], in tiles of EN choices (warp 0, as list_prefix). */
static __device__ void tile_prefix(const list_args &a, int EN, int32_t *pre, int32_t *st, int32_t *cnt)
{
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        int32_t c[LIST_MAX / 32], tot = 0;
#pragma unroll
        for (int u = 0; u < LIST_MAX / 32; u++) {
            const int g = lane * (LIST_MAX / 32) + u;
            const int32_t e = g < a.G ? a.gid[g] : -1;
            const int32_t n = e >= 0 && e < a.n_experts ? a.count[e] : 0;
            c[u] = (n + EN - 1) / EN;
            if (g < a.G) {
                st[g] = e >= 0 && e < a.n_experts ? a.start[e] : 0;
                cnt[g] = n;
            }
            tot += c[u];
        }
        int32_t inc = tot;
        for (int o = 1; o < 32; o *= 2) {
            const int32_t v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o)
                inc += v;
        }
        int32_t run = inc - tot;
#pragma unroll
        for (int u = 0; u < LIST_MAX / 32; u++) {
            const int g = lane * (LIST_MAX / 32) + u;
            if (g <= a.G)
                pre[g] = run;
            run += c[u];
        }
        if (lane == 31)
            pre[a.G] = inc;
    }
    __syncthreads();
}

#endif /* ATH_OPS_MOE_LIST_CUH */
