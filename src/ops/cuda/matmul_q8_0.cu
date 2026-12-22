/* matmul_q8_0.cu: the matmul with Q8_0 weights on the GPU (step 12). See
 * ops.h (ath_matmul) and src/ops/q8_0.h for the canonical order, which every
 * kernel here follows: their results are ath_matmul_ref's, bit for bit, for
 * any number of rows and any launch.
 *
 * q8_gemv: a few rows of x (decode). A block of Q8_WARPS warps computes
 * 2 · Q8_WARPS output columns, one per half-warp (q8_0.cuh). Per group of 16
 * blocks the half-warp stages the weights in shared memory, each lane runs
 * the chains of its block against the same 32 activations of every row of
 * x, and the next group's weights are already loading. It needs K a
 * multiple of 512 (whole groups) and 16-byte aligned weights and x; q8_any
 * takes the rest (one lane reads its own block, 2 bytes at a time: slower,
 * the same arithmetic).
 *
 * q8_tile: a prompt (more rows than Q8_ROWS). A block computes a tile of
 * TM output columns × TN rows of x. Per group of 16 blocks it stages the
 * weights of its TM columns (as q8_gemv) and the TN rows' 512 activations
 * in shared memory, transposed so that element 32 j + i of the group sits at
 * xs[i][t][j] (a padded row per i: the stores of consecutive i fall in
 * different banks, the loads of consecutive j too). Thread (j, column group,
 * row group) runs the chains of block j for 4 columns × 4 rows at once: per
 * element i, 4 activations from shared memory and 4 values from registers
 * give 16 fused multiply-adds. The canonical order holds per output, so the
 * bits are q8_gemv's and the reference's.
 */
#include "ops/cuda/q8_0.cuh"
#include "ops/cuda/mma.cuh"

#define Q8_ROWS 8       /* the most rows of x one q8_gemv launch takes */
#define Q8_WARPS 4      /* warps per block: 8 output columns           */

template <int ROWS>
static __global__ void __launch_bounds__(Q8_WARPS * ATH_WARP)
q8_gemv(const void *x, int xdt, const uint8_t *w, void *out, int odt, int N, int64_t M, int64_t K)
{
    __shared__ __align__(16) unsigned char stage[2 * Q8_WARPS][Q8_REGION];
    const int j = threadIdx.x & 15, half = threadIdx.x >> 4;
    const int64_t m = (int64_t)blockIdx.x * (2 * Q8_WARPS) + half;
    const bool live = m < M;
    const int64_t nb = K / ATH_Q8_0_BLOCK, groups = nb / 16;
    const uint4 *row = (const uint4 *)(w + (live ? m : 0) * nb * ATH_Q8_0_BYTES);
    unsigned char *region = stage[half];

    float P[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; r++)
        P[r] = 0.0f;
    q8_pieces next = k_q8_fetch(row, j, live && groups > 0);
    for (int64_t g = 0; g < groups; g++) {
        __syncwarp();                         /* the previous group is read */
        k_q8_stage(region, j, next);
        __syncwarp();
        if (g + 1 < groups)
            next = k_q8_fetch(row + (g + 1) * (Q8_GROUP_BYTES / 16), j, live);
        uint32_t nw[9];
        k_q8_words(region, j, nw);
        const float d = k_q8_scale(nw);
        const int64_t b = g * 16 + j;
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            if (r < N) {
                float xf[32];
                k_q8_x(x, xdt, (int64_t)r * K, b, xf);
                P[r] = fmaf(d, k_q8_chain(nw, xf), P[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        if (r < N) {
            const float v = k_q8_tree(P[r]);
            if (live && j == 0)
                k_st(out, odt, (int64_t)r * M + m, v);
        }
    }
}

/* Any K that is a multiple of 32 and 2-byte aligned weights: lane j reads
 * its own blocks, 2 bytes at a time; activations one at a time. */
static __global__ void q8_any(const void *x, int xdt, const uint8_t *w, void *out, int odt, int64_t N, int64_t M,
                              int64_t K)
{
    const int j = threadIdx.x & 15, half = (threadIdx.x >> 4) & 1;
    const int64_t warps = (int64_t)gridDim.x * blockDim.x / ATH_WARP;
    const int64_t nb = K / ATH_Q8_0_BLOCK;
    /* a warp takes two outputs per round, both halves together, so that the
     * shuffles of the tree see every lane; a half past the end computes
     * nothing */
    for (int64_t base = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / ATH_WARP * 2; base < N * M;
         base += 2 * warps) {
        const int64_t o0 = base + half;
        const bool live = o0 < N * M;
        const int64_t o = live ? o0 : 0, r = o / M, m = o % M;
        const uint16_t *row = (const uint16_t *)(w + m * nb * ATH_Q8_0_BYTES);
        float P = 0.0f;
        for (int64_t b = j; live && b < nb; b += 16) {
            uint32_t nw[9];
            const uint16_t *blk = row + b * (ATH_Q8_0_BYTES / 2);
#pragma unroll
            for (int i = 0; i < 8; i++)
                nw[i] = (uint32_t)blk[2 * i] | (uint32_t)blk[2 * i + 1] << 16;
            nw[8] = blk[16];
            float xf[32];
#pragma unroll
            for (int i = 0; i < 32; i++)
                xf[i] = k_ld(x, xdt, r * K + b * ATH_Q8_0_BLOCK + i);
            P = fmaf(k_q8_scale(nw), k_q8_chain(nw, xf), P);
        }
        const float v = k_q8_tree(P);
        if (live && j == 0)
            k_st(out, odt, o, v);
    }
}

/* q8_split: a few rows of x and few output columns (decode, 2026-12-22).
 * q8_gemv gives each column one half-warp, which walks the column's groups
 * one after the other: with 256 columns that is 32 blocks on 84
 * multiprocessors, each waiting 16 times on memory. Here HPC half-warps
 * share a column: half-warp h computes the block chains s_b and scales d_b
 * of groups h, h + HPC, ... at once and leaves them in shared memory; then
 * one half-warp per column runs the canonical chain P[j] = fma(d_b, s_b,
 * P[j]) over the blocks in order and the tree. The same operations in the
 * same order as q8_gemv, so the same bits; only who computes s_b changes.
 * A block has Q8S_HW half-warps and takes Q8S_HW / HPC columns. Shared
 * memory: the staging regions, then d [cpb][nb], then s [ROWS][cpb][nb]. */
#define Q8S_HW 16

template <int ROWS>
static __global__ void __launch_bounds__(Q8S_HW * 16)
q8_split(const void *x, int xdt, const uint8_t *w, void *out, int odt, int N, int64_t M, int64_t K, int hpc)
{
    extern __shared__ __align__(16) unsigned char q8s_mem[];
    const int j = threadIdx.x & 15, hw = threadIdx.x >> 4, cpb = Q8S_HW / hpc;
    const int c = hw / hpc, h = hw % hpc;
    const int64_t nb = K / ATH_Q8_0_BLOCK, groups = nb / 16, rounds = (groups + hpc - 1) / hpc;
    unsigned char *region = q8s_mem + hw * Q8_REGION;
    float *dv = (float *)(q8s_mem + Q8S_HW * Q8_REGION), *sv = dv + cpb * nb;
    const int64_t m = (int64_t)blockIdx.x * cpb + c;
    const bool live = m < M;
    const uint4 *row = (const uint4 *)(w + (live ? m : 0) * nb * ATH_Q8_0_BYTES);

    /* every half-warp runs the same number of rounds, so that the warp's
     * barriers see both halves; a group past the end computes nothing */
    q8_pieces next = k_q8_fetch(row + (int64_t)h * (Q8_GROUP_BYTES / 16), j, live && h < groups);
    for (int64_t it = 0; it < rounds; it++) {
        const int64_t g = h + it * hpc;
        const bool on = live && g < groups;
        __syncwarp();
        k_q8_stage(region, j, next);
        __syncwarp();
        if (it + 1 < rounds)
            next = k_q8_fetch(row + (g + hpc) * (Q8_GROUP_BYTES / 16), j, live && g + hpc < groups);
        if (!on)
            continue;
        uint32_t nw[9];
        k_q8_words(region, j, nw);
        const int64_t b = g * 16 + j;
        dv[c * nb + b] = k_q8_scale(nw);
#pragma unroll
        for (int r = 0; r < ROWS; r++)
            if (r < N) {
                float xf[32];
                k_q8_x(x, xdt, (int64_t)r * K, b, xf);
                sv[((int64_t)r * cpb + c) * nb + b] = k_q8_chain(nw, xf);
            }
    }
    __syncthreads();

    /* half-warp hw < cpb runs column hw's chains; a warp with no column
     * leaves, a half past the last column computes zeros for the tree */
    if (2 * (hw >> 1) >= cpb)
        return;
    const int64_t m2 = (int64_t)blockIdx.x * cpb + hw;
    const bool live2 = hw < cpb && m2 < M;
    float P[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; r++)
        P[r] = 0.0f;
    if (live2)
        for (int64_t g = 0; g < groups; g++) {
            const int64_t b = g * 16 + j;
            const float d = dv[hw * nb + b];
#pragma unroll
            for (int r = 0; r < ROWS; r++)
                if (r < N)
                    P[r] = fmaf(d, sv[((int64_t)r * cpb + hw) * nb + b], P[r]);
        }
#pragma unroll
    for (int r = 0; r < ROWS; r++)
        if (r < N) {
            const float v = k_q8_tree(P[r]);
            if (live2 && j == 0)
                k_st(out, odt, (int64_t)r * M + m2, v);
        }
}

/* Half-warps per column for q8_split: the largest power of two up to 16
 * that the groups fill. */
static int q8s_hpc(int64_t groups)
{
    int hpc = 16;
    while (hpc > 1 && hpc > groups)
        hpc >>= 1;
    return hpc;
}

static size_t q8s_smem(int64_t K, int hpc, int rows)
{
    const int64_t nb = K / ATH_Q8_0_BLOCK;
    return (size_t)Q8S_HW * Q8_REGION + (size_t)(Q8S_HW / hpc) * (size_t)nb * (size_t)(1 + rows) * sizeof(float);
}

/* ---- prompts -------------------------------------------------------------------- */

#define TM 32                          /* output columns per block               */
#define TN 16                          /* rows of x per block                    */
#define TILE_THREADS (16 * (TM / 4) * (TN / 4))
#define XS_STRIDE (TN * 16 + 1)        /* floats per element i of a group        */
#define TILE_SMEM (TM * Q8_REGION + 32 * XS_STRIDE * 4)

static __global__ void __launch_bounds__(TILE_THREADS, 1)
q8_tile(const void *x, int xdt, const uint8_t *w, void *out, int odt, int64_t N, int64_t M, int64_t K)
{
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char *ws = smem;                                  /* TM regions of Q8_REGION */
    float *xs = (float *)(smem + TM * Q8_REGION);              /* [32][XS_STRIDE]         */
    const int tid = threadIdx.x, j = tid & 15;
    const int cg = (tid >> 4) % (TM / 4), rg = (tid >> 4) / (TM / 4);
    const int64_t m0 = (int64_t)blockIdx.x * TM, t0 = (int64_t)blockIdx.y * TN;
    const int64_t nb = K / ATH_Q8_0_BLOCK, groups = nb / 16;
    const size_t rowb = (size_t)nb * ATH_Q8_0_BYTES;

    float P[4][4];
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
        for (int r = 0; r < 4; r++)
            P[c][r] = 0.0f;

    for (int64_t g = 0; g < groups; g++) {
        __syncthreads();                                       /* the previous group is read */
        /* weights: TM columns × 34 pieces of 16 bytes */
        for (int p = tid; p < TM * 34; p += TILE_THREADS) {
            const int c = p / 34, piece = p % 34;
            const int64_t m = m0 + c;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m < M)
                v = k_q8_ld((const uint4 *)(w + (size_t)m * rowb + (size_t)g * Q8_GROUP_BYTES) + piece);
            ((uint4 *)(ws + c * Q8_REGION))[piece] = v;
        }
        /* activations: TN rows × 512, 8 at a time, transposed */
        for (int p = tid; p < TN * 64; p += TILE_THREADS) {
            const int t = p / 64, e8 = p % 64;
            float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (t0 + t < N)
                k_ld8(x, xdt, ((t0 + t) * K + g * 512) / 8 + e8, f);
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int k = e8 * 8 + u;                      /* 32 jj + i */
                xs[(k & 31) * XS_STRIDE + t * 16 + (k >> 5)] = f[u];
            }
        }
        __syncthreads();

        uint32_t nw[4][9];
#pragma unroll
        for (int c = 0; c < 4; c++)
            k_q8_words(ws + (cg * 4 + c) * Q8_REGION, j, nw[c]);
        float s[4][4];
#pragma unroll
        for (int i = 0; i < ATH_Q8_0_BLOCK; i++) {
            float xv[4];
#pragma unroll
            for (int r = 0; r < 4; r++)
                xv[r] = xs[i * XS_STRIDE + (rg * 4 + r) * 16 + j];
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const float q = k_q8_val(nw[c], i);
#pragma unroll
                for (int r = 0; r < 4; r++)
                    s[c][r] = i == 0 ? q * xv[r] : fmaf(q, xv[r], s[c][r]);
            }
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const float d = k_q8_scale(nw[c]);
#pragma unroll
            for (int r = 0; r < 4; r++)
                P[c][r] = fmaf(d, s[c][r], P[c][r]);
        }
    }
#pragma unroll
    for (int c = 0; c < 4; c++)
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const float v = k_q8_tree(P[c][r]);
            const int64_t m = m0 + cg * 4 + c, t = t0 + rg * 4 + r;
            if (j == 0 && m < M && t < N)
                k_st(out, odt, t * M + m, v);
        }
}

/* ---- prompts on the tensor cores (step 17) ------------------------------------------
 *
 * q8_mma: bf16 x of at least Q8_MMA_ROWS rows. A block computes MM weight
 * rows × MN rows of x with 8 warps as 4 × 2, each 32 × 32: 2 × 4 tiles of
 * mma.m16n8k16, the weights as A and x as B. A step takes 64 elements, two
 * Q8_0 blocks: the weights' 68 bytes per row (4-byte aligned) load into
 * registers while the previous step computes, then go to shared memory;
 * x's rows go by cp.async into the other buffer. A lane builds its A
 * fragments from the shared bytes, two int8 values per 16-bit word, exact
 * in bf16. Per Q8_0 block the two k16 products of a tile go into a fresh
 * fp32 tile, then acc += d · tile with the block's f16 scale for the weight
 * row: the products are exact and the scale is applied per block as in the
 * canonical order, but the sums inside a block are the tensor cores', so
 * the bits are within tolerance of the reference, not its own (a prompt's
 * pieces of fewer rows take the canonical kernels: docs/STATUS.md,
 * decisions of step 17). */

#define Q8_MMA_ROWS 64       /* x rows from which a matmul takes q8_mma */

#ifdef ATH_HAVE_MMA
#define MM 128               /* weight rows per block                    */
#define MN 64                /* rows of x per block                      */
#define MK 64                /* elements per step: two Q8_0 blocks       */
#define MW_BYTES 68          /* weight bytes per row and step (17 words) */
#define MX_ROW 72            /* bf16 per row of x in shared memory: 64 + 8, so that
                              * the 8 rows of an ldmatrix tile fall in different banks */
#define MMA_THREADS 256
#define MW_WORDS (MM * 17)
#define MW_PER ((MW_WORDS + MMA_THREADS - 1) / MMA_THREADS)

static __device__ __forceinline__ uint32_t k_i8x2_bf16(uint32_t v)
{
    return k_pack_bf16_finite((float)(int8_t)(v & 0xffu), (float)(int8_t)((v >> 8) & 0xffu));
}

static __device__ __forceinline__ void k_cp_wait_one(void)
{
#ifdef ATH_MMA_ARCH
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

static __global__ void __launch_bounds__(MMA_THREADS)
q8_mma(const uint16_t *x, const uint8_t *w, void *out, int odt, int64_t N, int64_t M, int64_t K)
{
    __shared__ __align__(16) uint8_t ws[2][MM * MW_BYTES];
    __shared__ __align__(16) uint16_t xs[2][MN * MX_ROW];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 3, wn = warp >> 2;
    const int g = lane >> 2, c2 = (lane & 3) * 2;
    const int64_t m0 = (int64_t)blockIdx.x * MM, n0 = (int64_t)blockIdx.y * MN;
    const size_t rowb = (size_t)(K / ATH_Q8_0_BLOCK) * ATH_Q8_0_BYTES;
    const int64_t steps = K / MK;

    uint32_t wreg[MW_PER];
    auto load_w = [&](int64_t s) {
#pragma unroll
        for (int u = 0; u < MW_PER; u++) {
            const int p = tid + u * MMA_THREADS;
            uint32_t v = 0;
            if (p < MW_WORDS) {
                const int64_t m = m0 + p / 17;
                if (m < M)
                    v = __ldg((const uint32_t *)(w + (size_t)m * rowb + (size_t)s * MW_BYTES) + p % 17);
            }
            wreg[u] = v;
        }
    };
    auto store_w = [&](int buf) {
#pragma unroll
        for (int u = 0; u < MW_PER; u++) {
            const int p = tid + u * MMA_THREADS;
            if (p < MW_WORDS)
                ((uint32_t *)ws[buf])[p] = wreg[u];   /* row p / 17 at 68 (p / 17): word p */
        }
    };
    auto load_x = [&](int64_t s, int buf) {
#pragma unroll
        for (int u = 0; u < (MN * 8) / MMA_THREADS; u++) {
            const int p = tid + u * MMA_THREADS, r = p >> 3, q = p & 7;
            const int64_t t = n0 + r;
            const bool ok = t < N;
            k_cp16(&xs[buf][r * MX_ROW + q * 8], x + (ok ? t : 0) * K + s * MK + q * 8, ok);
        }
        k_cp_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++)
                acc[i][j][e] = 0.0f;

    load_w(0);
    load_x(0, 0);
    store_w(0);
    for (int64_t s = 0; s < steps; s++) {
        const int buf = (int)(s & 1);
        const bool more = s + 1 < steps;
        if (more) {
            load_w(s + 1);
            load_x(s + 1, buf ^ 1);
            k_cp_wait_one();
        } else {
            k_cp_wait_all();
        }
        __syncthreads();
        const uint8_t *wb = ws[buf];
        const uint16_t *xb = xs[buf];
#pragma unroll
        for (int b = 0; b < 2; b++) {
            float tmp[2][4][4];
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 4; j++)
#pragma unroll
                    for (int e = 0; e < 4; e++)
                        tmp[i][j][e] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < ATH_Q8_0_BLOCK; kk += 16) {
                uint32_t a[2][4];
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const uint8_t *r0 = wb + (wm * 32 + i * 16 + g) * MW_BYTES + b * ATH_Q8_0_BYTES + 2 + kk + c2;
                    const uint8_t *r8 = r0 + 8 * MW_BYTES;
                    a[i][0] = k_i8x2_bf16(*(const uint16_t *)r0);
                    a[i][1] = k_i8x2_bf16(*(const uint16_t *)r8);
                    a[i][2] = k_i8x2_bf16(*(const uint16_t *)(r0 + 8));
                    a[i][3] = k_i8x2_bf16(*(const uint16_t *)(r8 + 8));
                }
#pragma unroll
                for (int jp = 0; jp < 2; jp++) {
                    const int mat = lane >> 3, rr = lane & 7;
                    const int nrow = wn * 32 + (2 * jp + (mat >> 1)) * 8 + rr;
                    uint32_t bb[4];
                    k_ldsm4(bb, xb + nrow * MX_ROW + b * ATH_Q8_0_BLOCK + kk + (mat & 1) * 8);
#pragma unroll
                    for (int i = 0; i < 2; i++) {
                        k_mma_bf16(tmp[i][2 * jp], a[i], bb[0], bb[1]);
                        k_mma_bf16(tmp[i][2 * jp + 1], a[i], bb[2], bb[3]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint8_t *r0 = wb + (wm * 32 + i * 16 + g) * MW_BYTES + b * ATH_Q8_0_BYTES;
                const float d0 = ath_f16_to_f32(*(const uint16_t *)r0);
                const float d8 = ath_f16_to_f32(*(const uint16_t *)(r0 + 8 * MW_BYTES));
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    acc[i][j][0] = fmaf(d0, tmp[i][j][0], acc[i][j][0]);
                    acc[i][j][1] = fmaf(d0, tmp[i][j][1], acc[i][j][1]);
                    acc[i][j][2] = fmaf(d8, tmp[i][j][2], acc[i][j][2]);
                    acc[i][j][3] = fmaf(d8, tmp[i][j][3], acc[i][j][3]);
                }
            }
        }
        __syncthreads();   /* every warp is done with this step's buffers */
        if (more)
            store_w(buf ^ 1);
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int64_t m = m0 + wm * 32 + i * 16 + g, t = n0 + wn * 32 + j * 8 + c2;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int64_t mm = m + (e >> 1) * 8, tt = t + (e & 1);
                if (mm < M && tt < N)
                    k_st(out, odt, tt * M + mm, acc[i][j][e]);
            }
        }
}
#endif /* ATH_HAVE_MMA */

static bool gemv_fits(const ath_tensor *x, const ath_tensor *w, int64_t K)
{
    return K % 512 == 0 && (uintptr_t)w->data % 16 == 0 && (uintptr_t)x->data % 16 == 0;
}

extern "C" ath_status ath_matmul_q8_0_launch(const ath_device *d, const ath_tensor *x, const ath_tensor *w,
                                             ath_tensor *out)
{
    const int64_t K = x->shape[x->ndim - 1], M = w->shape[0];
    const int64_t N = K > 0 ? ath_tensor_numel(x) / K : ath_tensor_numel(out) / (M > 0 ? M : 1);
    if (N * M == 0)
        return ATH_OK;
    if (K == 0)
        return ath_memset(d, out->data, 0, ath_tensor_nbytes(out), ATH_STREAM_COMPUTE);
    ATH_CHECK(ath_gpu_use(d));
    const uint8_t *wd = (const uint8_t *)w->data;
    if (!gemv_fits(x, w, K)) {
        q8_any<<<k_blocks(N * M * 16, 256), 256, 0, k_stream(d)>>>(x->data, x->dtype, wd, out->data, out->dtype, N, M,
                                                                    K);
        return ath_gpu_launched("q8_any");
    }
#ifdef ATH_HAVE_MMA
    if (N >= Q8_MMA_ROWS && x->dtype == ATH_DTYPE_BF16 && d->cc_major >= 8) {
        const dim3 grid((unsigned)((M + MM - 1) / MM), (unsigned)((N + MN - 1) / MN));
        q8_mma<<<grid, MMA_THREADS, 0, k_stream(d)>>>((const uint16_t *)x->data, wd, out->data, out->dtype, N, M, K);
        return ath_gpu_launched("q8_mma");
    }
#endif
    if (N > Q8_ROWS) {
        if (cudaFuncSetAttribute(q8_tile, cudaFuncAttributeMaxDynamicSharedMemorySize, TILE_SMEM) != cudaSuccess)
            return ath_gpu_launched("q8_tile (shared memory)");
        const dim3 grid((unsigned)((M + TM - 1) / TM), (unsigned)((N + TN - 1) / TN));
        q8_tile<<<grid, TILE_THREADS, TILE_SMEM, k_stream(d)>>>(x->data, x->dtype, wd, out->data, out->dtype, N, M, K);
        return ath_gpu_launched("q8_tile");
    }
    const unsigned blocks = (unsigned)((M + 2 * Q8_WARPS - 1) / (2 * Q8_WARPS));
    const size_t xes = ath_dtype_size(x->dtype), oes = ath_dtype_size(out->dtype);
    /* fewer blocks than multiprocessors and several groups per column:
     * q8_split spreads the groups over more warps (the same bits) */
    const int64_t groups = K / 512;
    const int hpc = q8s_hpc(groups);
    if ((int64_t)blocks < d->n_sm && groups >= 2 && q8s_smem(K, hpc, Q8_ROWS) <= 48 * 1024) {
        const int cpb = Q8S_HW / hpc;
        const unsigned sblocks = (unsigned)((M + cpb - 1) / cpb);
        for (int64_t r0 = 0; r0 < N; r0 += Q8_ROWS) {
            const int n = (int)(N - r0 < Q8_ROWS ? N - r0 : Q8_ROWS);
            const void *xr = (const char *)x->data + (size_t)(r0 * K) * xes;
            void *orow = (char *)out->data + (size_t)(r0 * M) * oes;
            if (n == 1)
                q8_split<1><<<sblocks, Q8S_HW * 16, q8s_smem(K, hpc, 1), k_stream(d)>>>(xr, x->dtype, wd, orow,
                                                                                        out->dtype, 1, M, K, hpc);
            else
                q8_split<Q8_ROWS><<<sblocks, Q8S_HW * 16, q8s_smem(K, hpc, Q8_ROWS), k_stream(d)>>>(
                    xr, x->dtype, wd, orow, out->dtype, n, M, K, hpc);
            ATH_CHECK(ath_gpu_launched("q8_split"));
        }
        return ATH_OK;
    }
    for (int64_t r0 = 0; r0 < N; r0 += Q8_ROWS) {
        const int n = (int)(N - r0 < Q8_ROWS ? N - r0 : Q8_ROWS);
        const void *xr = (const char *)x->data + (size_t)(r0 * K) * xes;
        void *orow = (char *)out->data + (size_t)(r0 * M) * oes;
        if (n == 1)
            q8_gemv<1><<<blocks, Q8_WARPS * ATH_WARP, 0, k_stream(d)>>>(xr, x->dtype, wd, orow, out->dtype, 1, M, K);
        else
            q8_gemv<Q8_ROWS><<<blocks, Q8_WARPS * ATH_WARP, 0, k_stream(d)>>>(xr, x->dtype, wd, orow, out->dtype, n, M,
                                                                            K);
        ATH_CHECK(ath_gpu_launched("q8_gemv"));
    }
    return ATH_OK;
}
