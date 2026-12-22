/* attn.cu: causal softmax attention with grouped-query heads on the GPU.
 * See ops.h and attn.c.
 *
 * The keys a query sees are taken in pieces of ATH_ATTN_SPLIT (64). Each
 * piece is reduced to a partial softmax, the recurrence at the heart of
 * FlashAttention:
 *
 *   m  the largest score of the piece, l = Σ exp(s_j − m), acc = Σ exp(s_j − m) v_j
 *
 * computed over tiles of ATTN_TILE keys with a running maximum. The pieces
 * are then combined in order,
 *
 *   m' = max(m, m_p),  l = l e^(m − m') + l_p e^(m_p − m'),  acc likewise,
 *
 * and out = acc / l, which equals the reference's two passes (first the
 * maximum, then the sums) up to rounding. Two ways to run it (step 9):
 *
 *   rows   one block per query and head walks its pieces one after the
 *          other (prompts: plenty of blocks already);
 *   split  one block per piece and key head computes the partials of the
 *          query heads that read that key head, reading each key once, and
 *          a second kernel combines them (decode: one query would otherwise
 *          be a handful of blocks walking a long cache alone).
 *
 * Both call the same device functions with the same order of operations,
 * written with explicit rounding intrinsics (__fmaf_rn, __fmul_rn, ...) so
 * that the compiler cannot contract them differently in the two kernels:
 * a query gives the same bits either way, and decoding a token gives the
 * bits of the last row of a prompt that ends with it.
 *
 * The number of pieces comes from S, the rows of k and v, not from the
 * positions: with a whole cache as k and v and the positions in device
 * memory, the launch does not depend on how many tokens the sequence has,
 * which is what lets a decode step be captured once and replayed (step 9).
 * Pieces past a query's position are skipped. Scores, softmax and sums are
 * fp32, as in the reference op.
 */
#include "ops/cuda/kernel.cuh"

#define ATTN_THREADS 128
#define ATTN_TILE 32
#define ATTN_PER_THREAD ((ATH_ATTN_MAX_DV + ATTN_THREADS - 1) / ATTN_THREADS)
#define ATTN_MAX_GROUP 4         /* query heads one split block serves      */
#define ATTN_VKEYS 4             /* keys whose values are loaded at once    */
#define ATTN_KREG (ATH_ATTN_MAX_DV / ATH_WARP)

/* Keys or values as the kernels read them: f32 or bf16, or (step 14) an
 * int8 cache with a scale per group of g values (of one token and one KV
 * head) read back as q · s rounded to rnd, the queries' dtype; the
 * arithmetic after the load is the same either way, so attention over an
 * int8 cache gives the bits it gives over the cache those values make. */
typedef struct {
    const void    *p;
    int            dt;   /* ATH_DTYPE_F32, ATH_DTYPE_BF16 or ATH_DTYPE_I8 */
    const float   *s;    /* I8: the group scales                          */
    int            rnd;  /* I8: the dtype the values round to             */
    int64_t        g;    /* I8: values per scale                          */
    const int32_t *idx;  /* step 17 (fast kernels): key j of query t is   */
    int64_t        rs;   /* row idx[t · rs + j]; NULL: row j              */
} kvsrc;

/* The row of key j (idx already at the query's own list). */
static __device__ __forceinline__ int64_t kv_row(const kvsrc &a, int64_t j)
{
    return a.idx ? (int64_t)__ldg(a.idx + j) : j;
}

/* The keys and values of query t: its own list of rows, if any. */
static __device__ __forceinline__ void kv_query(kvsrc &k, kvsrc &v, int64_t t)
{
    if (k.idx)
        k.idx += t * k.rs, v.idx += t * v.rs;
}

/* Element i of a [S, nkv, n] buffer. */
static __device__ __forceinline__ float kv_ld(kvsrc a, int64_t i)
{
    if (a.dt == ATH_DTYPE_I8)
        return k_round(a.rnd, __fmul_rn((float)((const int8_t *)a.p)[i], a.s[i / a.g]));
    return k_ld(a.p, a.dt, i);
}

/* The position of query t, or -1 if it is outside [0, S). */
static __device__ __forceinline__ int64_t attn_last(const int32_t *pos, int64_t S, int64_t T, int64_t t)
{
    const int64_t p = pos ? (int64_t)pos[t] : S - T + t;
    return p >= 0 && p < S ? p : -1;
}

/* The partial softmax of keys [j0, j1) of key head kh for G query heads,
 * whose queries are in qs [G][d] (shared). Each thread owns the output
 * elements tid, tid + ATTN_THREADS, ... of each head; m and l are the same
 * on every thread. sc is shared [G][ATTN_TILE]. */
static __device__ __forceinline__ void attn_piece(const float *qs, float *sc, int G, kvsrc k, kvsrc v,
                                                  int64_t nkv, int64_t kh, int64_t d,
                                                  int64_t dv, float scale, int64_t j0, int64_t j1,
                                                  float m[ATTN_MAX_GROUP], float l[ATTN_MAX_GROUP],
                                                  float acc[ATTN_MAX_GROUP][ATTN_PER_THREAD])
{
    const int tid = threadIdx.x, lane = tid % ATH_WARP, warp = tid / ATH_WARP;
#pragma unroll
    for (int g = 0; g < ATTN_MAX_GROUP; g++) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
#pragma unroll
        for (int r = 0; r < ATTN_PER_THREAD; r++)
            acc[g][r] = 0.0f;
    }
    for (int64_t t0 = j0; t0 < j1; t0 += ATTN_TILE) {
        const int n = (int)(j1 - t0 < ATTN_TILE ? j1 - t0 : ATTN_TILE);
        /* scores: a warp per key, the lanes split the head dimension */
        for (int jj = warp; jj < n; jj += ATTN_THREADS / ATH_WARP) {
            const int64_t kb = ((t0 + jj) * nkv + kh) * d;
            float kr[ATTN_KREG];
#pragma unroll
            for (int i = 0; i < ATTN_KREG; i++)
                kr[i] = lane + (int64_t)i * ATH_WARP < d ? kv_ld(k, kb + lane + (int64_t)i * ATH_WARP) : 0.0f;
            for (int g = 0; g < G; g++) {
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < ATTN_KREG; i++)
                    if (lane + (int64_t)i * ATH_WARP < d)
                        s = __fmaf_rn(qs[g * d + lane + i * ATH_WARP], kr[i], s);
                s = k_warp_sum(s);
                if (lane == 0)
                    sc[g * ATTN_TILE + jj] = __fmul_rn(s, scale);
            }
        }
        __syncthreads();
        /* the running softmax of the piece, per head */
#pragma unroll
        for (int g = 0; g < ATTN_MAX_GROUP; g++) {
            if (g >= G)
                break;
            float mt = m[g];
            for (int jj = 0; jj < n; jj++)
                mt = fmaxf(mt, sc[g * ATTN_TILE + jj]);
            const float corr = expf(__fsub_rn(m[g], mt));   /* 0 on the first tile, where m = −inf */
            l[g] = __fmul_rn(l[g], corr);
#pragma unroll
            for (int r = 0; r < ATTN_PER_THREAD; r++)
                acc[g][r] = __fmul_rn(acc[g][r], corr);
            m[g] = mt;
        }
        /* the values of ATTN_VKEYS keys are loaded before any is used, so
         * their loads are in flight together; the sums still go key by key */
        for (int j0 = 0; j0 < n; j0 += ATTN_VKEYS) {
            float vv[ATTN_VKEYS][ATTN_PER_THREAD];
#pragma unroll
            for (int q = 0; q < ATTN_VKEYS; q++) {
                const int64_t vb = ((t0 + j0 + q) * nkv + kh) * dv;
#pragma unroll
                for (int r = 0; r < ATTN_PER_THREAD; r++) {
                    const int64_t i = tid + (int64_t)r * ATTN_THREADS;
                    vv[q][r] = j0 + q < n && i < dv ? kv_ld(v, vb + i) : 0.0f;
                }
            }
#pragma unroll
            for (int q = 0; q < ATTN_VKEYS; q++) {
                if (j0 + q >= n)
                    break;
#pragma unroll
                for (int g = 0; g < ATTN_MAX_GROUP; g++) {
                    if (g >= G)
                        break;
                    const float p = expf(__fsub_rn(sc[g * ATTN_TILE + j0 + q], m[g]));
                    l[g] = __fadd_rn(l[g], p);
#pragma unroll
                    for (int r = 0; r < ATTN_PER_THREAD; r++)
                        acc[g][r] = __fmaf_rn(p, vv[q][r], acc[g][r]);
                }
            }
        }
        __syncthreads();                    /* the next tile overwrites sc */
    }
}

/* (m, l, acc) ← (m, l, acc) combined with a piece's (mp, lp, accp). The
 * running state starts empty (m = −inf, l = 0) and every piece combined
 * has at least one key. */
static __device__ __forceinline__ void attn_combine(float *m, float *l, float acc[ATTN_PER_THREAD], float mp,
                                                    float lp, const float accp[ATTN_PER_THREAD])
{
    const float mn = fmaxf(*m, mp);
    const float a = expf(__fsub_rn(*m, mn)), b = expf(__fsub_rn(mp, mn));
    *l = __fadd_rn(__fmul_rn(*l, a), __fmul_rn(lp, b));
#pragma unroll
    for (int r = 0; r < ATTN_PER_THREAD; r++)
        acc[r] = __fadd_rn(__fmul_rn(acc[r], a), __fmul_rn(accp[r], b));
    *m = mn;
}

static __device__ __forceinline__ void attn_store(void *out, int odt, int64_t row, int64_t dv, float l,
                                                  const float acc[ATTN_PER_THREAD], bool valid)
{
#pragma unroll
    for (int r = 0; r < ATTN_PER_THREAD; r++) {
        const int64_t i = threadIdx.x + (int64_t)r * ATTN_THREADS;
        if (i < dv)
            k_st(out, odt, row * dv + i, valid ? __fdiv_rn(acc[r], l) : NAN);
    }
}

/* rows: one block per (query, head), its pieces in order. */
static __global__ void __launch_bounds__(ATTN_THREADS)
attn_rows(const void *q, int qdt, kvsrc k, kvsrc v, const int32_t *pos, void *out,
          int odt, int64_t T, int64_t S, int64_t nh, int64_t nkv, int64_t d, int64_t dv, float scale)
{
    extern __shared__ float sh[];
    float *qs = sh, *sc = sh + d;
    const int64_t th = blockIdx.x, t = th / nh, kh = th % nh / (nh / nkv);
    const int64_t last = attn_last(pos, S, T, t);
    for (int64_t i = threadIdx.x; i < d; i += ATTN_THREADS)
        qs[i] = k_ld(q, qdt, th * d + i);
    __syncthreads();
    float m = -INFINITY, l = 0.0f, acc[ATTN_PER_THREAD];
#pragma unroll
    for (int r = 0; r < ATTN_PER_THREAD; r++)
        acc[r] = 0.0f;
    for (int64_t j0 = 0; j0 <= last; j0 += ATH_ATTN_SPLIT) {
        const int64_t j1 = j0 + ATH_ATTN_SPLIT < last + 1 ? j0 + ATH_ATTN_SPLIT : last + 1;
        float mp[ATTN_MAX_GROUP], lp[ATTN_MAX_GROUP], ap[ATTN_MAX_GROUP][ATTN_PER_THREAD];
        attn_piece(qs, sc, 1, k, v, nkv, kh, d, dv, scale, j0, j1, mp, lp, ap);
        attn_combine(&m, &l, acc, mp[0], lp[0], ap[0]);
    }
    attn_store(out, odt, th, dv, l, acc, last >= 0);
}

/* split, first kernel: block (piece, group of G query heads, query) writes
 * the partials of those heads to part [T, nh, pieces, dv + 2] as m, l,
 * acc[0 .. dv). */
static __global__ void __launch_bounds__(ATTN_THREADS)
attn_split(const void *q, int qdt, kvsrc k, kvsrc v, const int32_t *pos,
           float *part, int64_t T, int64_t S, int64_t nh, int64_t nkv, int64_t d, int64_t dv, float scale, int G)
{
    extern __shared__ float sh[];
    float *qs = sh, *sc = sh + (int64_t)G * d;
    const int64_t pieces = gridDim.x, p = blockIdx.x, t = blockIdx.z, h0 = (int64_t)blockIdx.y * G;
    const int64_t kh = h0 / (nh / nkv);
    const int64_t last = attn_last(pos, S, T, t), j0 = p * ATH_ATTN_SPLIT;
    if (j0 > last)
        return;                          /* the combine reads pieces up to the position only */
    const int64_t j1 = j0 + ATH_ATTN_SPLIT < last + 1 ? j0 + ATH_ATTN_SPLIT : last + 1;
    for (int64_t i = threadIdx.x; i < G * d; i += ATTN_THREADS)
        qs[i] = k_ld(q, qdt, (t * nh + h0) * d + i);
    __syncthreads();
    float m[ATTN_MAX_GROUP], l[ATTN_MAX_GROUP], acc[ATTN_MAX_GROUP][ATTN_PER_THREAD];
    attn_piece(qs, sc, G, k, v, nkv, kh, d, dv, scale, j0, j1, m, l, acc);
#pragma unroll
    for (int g = 0; g < ATTN_MAX_GROUP; g++) {
        if (g >= G)
            break;
        float *o = part + ((t * nh + h0 + g) * pieces + p) * (dv + 2);
        if (threadIdx.x == 0)
            o[0] = m[g], o[1] = l[g];
#pragma unroll
        for (int r = 0; r < ATTN_PER_THREAD; r++) {
            const int64_t i = threadIdx.x + (int64_t)r * ATTN_THREADS;
            if (i < dv)
                o[2 + i] = acc[g][r];
        }
    }
}

/* split, second kernel: the pieces of a (query, head), combined in order,
 * as rows does. A decode step has one such walk per query head, over every
 * piece of a long cache: 8 heads × 512 pieces × 258 floats at depth 32,768
 * on Qwen3.5-0.8B, 4.2 MB. One block per head, each thread holding the
 * loads of 16 pieces (step 15's first change), still waited on memory: 8
 * blocks kept 130 kB in flight, 28 µs per layer. So a block takes a slice
 * of MERGE_SLICE elements of a head, and its four warps load MERGE_CHUNK
 * pieces of the slice into shared memory while warp 0 combines the previous
 * chunk, lane e element e: the same combines in the same order, the same
 * bits. Each slice repeats the combines of m and l, which give the same
 * values in every block. */
#define MERGE_SLICE ATH_WARP     /* elements of a head per block */
#define MERGE_CHUNK 64           /* pieces a block loads at once */
#define MERGE_WARPS (ATTN_THREADS / ATH_WARP)
static_assert(MERGE_CHUNK % MERGE_WARPS == 0 && MERGE_CHUNK <= ATTN_THREADS, "the merge's loads");

static __global__ void __launch_bounds__(ATTN_THREADS)
attn_merge(const float *part, const int32_t *pos, void *out, int odt, int64_t T, int64_t S, int64_t nh,
           int64_t dv, int64_t pieces)
{
    constexpr int U = MERGE_CHUNK / MERGE_WARPS;             /* pieces per thread of a chunk */
    __shared__ float sa[2][MERGE_CHUNK][MERGE_SLICE], sml[2][MERGE_CHUNK][2];
    const int lane = threadIdx.x % ATH_WARP, warp = threadIdx.x / ATH_WARP;
    const int64_t th = blockIdx.x, t = th / nh, e = (int64_t)blockIdx.y * MERGE_SLICE + lane;
    const int64_t last = attn_last(pos, S, T, t);
    const int64_t n = last >= 0 ? last / ATH_ATTN_SPLIT + 1 : 0;   /* the pieces up to the query */
    const float *o = part + th * pieces * (dv + 2);
    float ra[U], rm = -INFINITY, rl = 0.0f;
    auto load = [&](int64_t p0) {                           /* piece p0 + warp + 4u, element e */
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int64_t q = p0 + warp + MERGE_WARPS * u;
            ra[u] = q < n && e < dv ? o[q * (dv + 2) + 2 + e] : 0.0f;
        }
        if (threadIdx.x < MERGE_CHUNK && p0 + threadIdx.x < n)
            rm = o[(p0 + threadIdx.x) * (dv + 2)], rl = o[(p0 + threadIdx.x) * (dv + 2) + 1];
    };
    auto store = [&](int b) {
#pragma unroll
        for (int u = 0; u < U; u++)
            sa[b][warp + MERGE_WARPS * u][lane] = ra[u];
        if (threadIdx.x < MERGE_CHUNK)
            sml[b][threadIdx.x][0] = rm, sml[b][threadIdx.x][1] = rl;
    };
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    load(0);
    store(0);
    __syncthreads();
    int b = 0;
    for (int64_t p0 = 0; p0 < n; p0 += MERGE_CHUNK, b ^= 1) {
        const bool more = p0 + MERGE_CHUNK < n;
        if (more)
            load(p0 + MERGE_CHUNK);
        if (warp == 0) {
            const int c = (int)(n - p0 < MERGE_CHUNK ? n - p0 : MERGE_CHUNK);
#pragma unroll 8
            for (int u = 0; u < c; u++) {                   /* attn_combine, one element */
                const float mp = sml[b][u][0], lp = sml[b][u][1];
                const float mn = fmaxf(m, mp);
                const float x = expf(__fsub_rn(m, mn)), y = expf(__fsub_rn(mp, mn));
                l = __fadd_rn(__fmul_rn(l, x), __fmul_rn(lp, y));
                acc = __fadd_rn(__fmul_rn(acc, x), __fmul_rn(sa[b][u][lane], y));
                m = mn;
            }
        }
        if (more)
            store(b ^ 1);                                   /* the buffer warp 0 read last time */
        __syncthreads();
    }
    if (warp == 0 && e < dv)
        k_st(out, odt, th * dv + e, last >= 0 ? __fdiv_rn(acc, l) : NAN);
}

/* ---- the fast path: head dims up to 256 in 16-byte pieces (steps 9 and 15) ----------
 *
 * Lane l of a warp owns the 8 elements 8l … 8l + 7 of a head, so a warp
 * loads a row of keys or values of up to 256 elements in one 16-byte load
 * per lane. A piece of keys goes to the four warps of a block in groups of
 * FAST_KEYS (8), group i to warp i mod 4, and each warp keeps its own
 * softmax over its groups, as FlashAttention does over tiles: the block
 * meets once, at the end of the piece, where the four warps' states are
 * combined in warp order. For a group each lane computes its parts of the
 * 8G dots (G query heads, 8 keys), and one reduction gives each lane the
 * score of one head and key (k_warp_sumn). The values' loads go out before
 * that reduction, so their trip to memory overlaps it and the softmax. The
 * kernels are compiled for each dtype of the cache (kvrow; a bf16 row holds
 * 4 registers until it is used) and for G. Keys and values are loaded with
 * the streaming hint (__ldcs): read once per token, they would otherwise
 * push the small state of the other layers (norms, Gated DeltaNet, conv)
 * out of L2, and those kernels took some 80 µs more per token at depth
 * 32,768 than at depth 0.
 *
 * A head's arithmetic is the same whatever G is, so rows (G = FAST_ROWS_G
 * or 1: prompts; 1 before step 17) and split (G = FAST_SPLIT_G: decode)
 * give the same bits, and decoding a
 * token gives the bits of the last row of a prompt that ends with it. Step
 * 15 replaced step 9's layout: a softmax per tile of 32 keys over the whole
 * block, three barriers per tile, the values loaded after the scores, 4
 * heads per block, 168 registers. At depth 32,768 on Qwen3.5-0.8B that read
 * the cache at 37% of the bandwidth, 185 µs per layer; this layout takes 91
 * µs (docs/results/2026-12-22-vs-llamacpp/). */
#define FAST_DIM 256
#define FAST_KEYS 8                                   /* keys of a group */
#define FAST_WARPS (ATTN_THREADS / ATH_WARP)
#define FAST_WSP (ATH_WARP + 2 * ATTN_MAX_GROUP)      /* a warp's scratch: probabilities, corrections, maxima */
#define FAST_SPLIT_G 2       /* query heads per block of fast_split: 140 registers (4: 187, and slower) */
#ifndef FAST_ROWS_G
#define FAST_ROWS_G 4        /* query heads per block of fast_rows (step 17) */
#endif
static_assert(ATTN_MAX_GROUP * FAST_KEYS == ATH_WARP, "a group's scores: one per lane");

/* 8 elements of a row of keys or values, as loaded (streaming: see above). */
template <int DT> struct kvrow;
template <> struct kvrow<ATH_DTYPE_BF16> { static constexpr int dt = ATH_DTYPE_BF16; uint4 u; };
template <> struct kvrow<ATH_DTYPE_F32> { static constexpr int dt = ATH_DTYPE_F32; float4 a, b; };
template <> struct kvrow<ATH_DTYPE_I8> { static constexpr int dt = ATH_DTYPE_I8; uint2 u; float s; };

static __device__ __forceinline__ void kvrow_ld(const kvsrc &a, int64_t e, kvrow<ATH_DTYPE_BF16> &r)
{
    r.u = __ldcs((const uint4 *)a.p + e);
}
static __device__ __forceinline__ void kvrow_ld(const kvsrc &a, int64_t e, kvrow<ATH_DTYPE_F32> &r)
{
    r.a = __ldcs((const float4 *)a.p + 2 * e), r.b = __ldcs((const float4 *)a.p + 2 * e + 1);
}
static __device__ __forceinline__ void kvrow_ld(const kvsrc &a, int64_t e, kvrow<ATH_DTYPE_I8> &r)
{
    r.u = __ldcs((const uint2 *)a.p + e), r.s = a.s[8 * e / a.g];
}
static __device__ __forceinline__ void kvrow_zero(kvrow<ATH_DTYPE_BF16> &r) { r.u = make_uint4(0, 0, 0, 0); }
static __device__ __forceinline__ void kvrow_zero(kvrow<ATH_DTYPE_F32> &r)
{
    r.a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), r.b = r.a;
}
static __device__ __forceinline__ void kvrow_zero(kvrow<ATH_DTYPE_I8> &r) { r.u = make_uint2(0, 0), r.s = 0.0f; }

/* The 8 values of a row, those kv_ld gives one by one (8 elements of a row
 * share an I8 scale: the callers check g % 8). */
static __device__ __forceinline__ void kvrow_get(const kvsrc &, const kvrow<ATH_DTYPE_BF16> &r, float f[8])
{
    k_unpack_bf16x8(r.u, f);
}
static __device__ __forceinline__ void kvrow_get(const kvsrc &, const kvrow<ATH_DTYPE_F32> &r, float f[8])
{
    f[0] = r.a.x, f[1] = r.a.y, f[2] = r.a.z, f[3] = r.a.w, f[4] = r.b.x, f[5] = r.b.y, f[6] = r.b.z, f[7] = r.b.w;
}
static __device__ __forceinline__ void kvrow_get(const kvsrc &a, const kvrow<ATH_DTYPE_I8> &r, float f[8])
{
    const uint32_t w[2] = {r.u.x, r.u.y};
#pragma unroll
    for (int i = 0; i < 8; i++)
        f[i] = k_round(a.rnd, __fmul_rn((float)(int8_t)(w[i / 4] >> (8 * (i % 4))), r.s));
}

/* The N sums (N = 8, 16 or 32) of v[0] … v[N − 1] over the warp, lane x
 * getting the sum of v[x >> (5 − log2 N)]: the values halve at each step
 * while more than one is left (N/2 exchanged, then N/4, …), then plain
 * butterfly steps, the masks always 16, 8, 4, 2, 1. Each sum is the one
 * k_warp_sum gives, to the bit: the same pairs added at each step, and IEEE
 * addition is commutative. N = 32 takes 31 shuffles instead of 32 × 5. */
template <int N>
static __device__ __forceinline__ float k_warp_sumn(float v[N])
{
    const int lane = threadIdx.x % ATH_WARP;
#pragma unroll
    for (int m = ATH_WARP / 2; m > 0; m >>= 1) {
        const int h = N * m / ATH_WARP;           /* values kept by each lane of a pair */
        if (h >= 1) {
            const bool up = lane & m;
#pragma unroll
            for (int i = 0; i < h; i++) {
                const float keep = up ? v[i + h] : v[i], send = up ? v[i] : v[i + h];
                v[i] = keep + ath_shfl_xor(send, m);
            }
        } else
            v[0] += ath_shfl_xor(v[0], m);
    }
    return v[0];
}

/* The partial softmax of keys [j0, j1) of key head kh for G query heads,
 * whose queries are in qs [G][d] (shared): m, l and, for the 8 elements
 * lane l owns, accp, on warp 0. Shared scratch: wsp [FAST_WARPS][FAST_WSP],
 * xst [FAST_WARPS − 1][G][2], xch [FAST_WARPS − 1][G][FAST_DIM]. */
template <int DT, int G>
static __device__ __forceinline__ void fast_piece(const float *qs, float *wsp, float *xst, float *xch,
                                                  const kvsrc &k, const kvsrc &v, int64_t nkv, int64_t kh,
                                                  int64_t d, int64_t dv, float scale, int64_t j0, int64_t j1,
                                                  float m[ATTN_MAX_GROUP], float l[ATTN_MAX_GROUP],
                                                  float accp[ATTN_MAX_GROUP][8])
{
    static_assert(G == 1 || G == 2 || G == 4, "heads per block");
    constexpr int SH = G == 4 ? 0 : G == 2 ? 1 : 2;           /* lanes 2^SH · i … share score i */
    const int lane = threadIdx.x % ATH_WARP, warp = threadIdx.x / ATH_WARP;
    const int gj = (lane >> SH) / FAST_KEYS, qj = (lane >> SH) % FAST_KEYS;   /* the score this lane gets */
    float *sp = wsp + warp * FAST_WSP;
    float mw[ATTN_MAX_GROUP], lw[ATTN_MAX_GROUP], acc[ATTN_MAX_GROUP][8];
#pragma unroll
    for (int g = 0; g < ATTN_MAX_GROUP; g++) {
        mw[g] = -INFINITY;
        lw[g] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++)
            acc[g][i] = 0.0f;
    }
    const bool kq = lane < d / 8, vq = lane < dv / 8;
    for (int64_t t0 = j0 + FAST_KEYS * warp; t0 < j1; t0 += FAST_KEYS * FAST_WARPS) {
        const int n = (int)(j1 - t0 < FAST_KEYS ? j1 - t0 : FAST_KEYS);
        kvrow<DT> kr[FAST_KEYS], vr[FAST_KEYS];
        int64_t row[FAST_KEYS];
#pragma unroll
        for (int q = 0; q < FAST_KEYS; q++)
            row[q] = q < n ? kv_row(k, t0 + q) : 0;
#pragma unroll
        for (int q = 0; q < FAST_KEYS; q++)
            if (q < n && kq)
                kvrow_ld(k, ((row[q] * nkv + kh) * d) / 8 + lane, kr[q]);
            else
                kvrow_zero(kr[q]);
        /* each lane's parts of the group's 8G dots */
        float sn[FAST_KEYS * G];
#pragma unroll
        for (int q = 0; q < FAST_KEYS; q++) {
            float kf[8];
            kvrow_get(k, kr[q], kf);
#pragma unroll
            for (int g = 0; g < G; g++) {
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++)
                    s = kq ? __fmaf_rn(qs[g * d + 8 * lane + i], kf[i], s) : s;
                sn[g * FAST_KEYS + q] = s;
            }
        }
#pragma unroll
        for (int q = 0; q < FAST_KEYS; q++)
            if (q < n && vq)
                kvrow_ld(v, ((row[q] * nkv + kh) * dv) / 8 + lane, vr[q]);
            else
                kvrow_zero(vr[q]);
        /* the score of head gj and key qj on this lane; the group's softmax:
         * the probabilities and, per head, the correction of the old
         * maximum and the new one, in the warp's scratch */
        const float sum = k_warp_sumn<FAST_KEYS * G>(sn);
        const bool live = qj < n;
        const float sc = live ? __fmul_rn(sum, scale) : -INFINITY;
        float mx = sc;
#pragma unroll
        for (int o = 1; o < FAST_KEYS; o <<= 1)
            mx = fmaxf(mx, ath_shfl_xor(mx, o << SH));
        float mo = mw[0];
#pragma unroll
        for (int g = 1; g < G; g++)
            mo = gj == g ? mw[g] : mo;
        const float mn = fmaxf(mo, mx);
        const bool first = (lane & ((1 << SH) - 1)) == 0;       /* one lane per score writes */
        if (first)
            sp[gj * FAST_KEYS + qj] = live ? expf(__fsub_rn(sc, mn)) : 0.0f;
        if (first && qj == 0) {
            sp[ATH_WARP + gj] = expf(__fsub_rn(mo, mn));     /* 0 on the warp's first group, where mo = −inf */
            sp[ATH_WARP + ATTN_MAX_GROUP + gj] = mn;
        }
        __syncwarp();
#pragma unroll
        for (int g = 0; g < G; g++) {
            const float corr = sp[ATH_WARP + g];
            float ts = 0.0f;
#pragma unroll
            for (int q = 0; q < FAST_KEYS; q++)
                ts = __fadd_rn(ts, sp[g * FAST_KEYS + q]);
            lw[g] = __fadd_rn(__fmul_rn(lw[g], corr), ts);
            mw[g] = sp[ATH_WARP + ATTN_MAX_GROUP + g];
#pragma unroll
            for (int i = 0; i < 8; i++)
                acc[g][i] = __fmul_rn(acc[g][i], corr);
        }
#pragma unroll
        for (int q = 0; q < FAST_KEYS; q++) {
            if (q >= n)
                break;
            float vf[8];
            kvrow_get(v, vr[q], vf);
#pragma unroll
            for (int g = 0; g < G; g++) {
                const float p = sp[g * FAST_KEYS + q];           /* the probability */
#pragma unroll
                for (int i = 0; i < 8; i++)
                    acc[g][i] = __fmaf_rn(p, vf[i], acc[g][i]);
            }
        }
        __syncwarp();                                    /* the next group overwrites sp */
    }
    /* the four warps' states, in warp order, on warp 0; a warp without keys
     * (m = −inf, l = 0) adds nothing, and warp 0 always has some */
    if (warp > 0)
#pragma unroll
        for (int g = 0; g < G; g++) {
            const int x = (warp - 1) * G + g;
            if (lane == 0)
                xst[2 * x] = mw[g], xst[2 * x + 1] = lw[g];
#pragma unroll
            for (int i = 0; i < 8; i++)
                xch[x * FAST_DIM + 8 * lane + i] = acc[g][i];
        }
    __syncthreads();
    if (warp == 0)
#pragma unroll
        for (int g = 0; g < G; g++) {
            float mg = mw[g], lg = lw[g];
            for (int w = 1; w < FAST_WARPS; w++) {
                const int x = (w - 1) * G + g;
                const float mq = xst[2 * x], lq = xst[2 * x + 1], mn = fmaxf(mg, mq);
                const float a = expf(__fsub_rn(mg, mn)), b = expf(__fsub_rn(mq, mn));
                lg = __fadd_rn(__fmul_rn(lg, a), __fmul_rn(lq, b));
#pragma unroll
                for (int i = 0; i < 8; i++)
                    acc[g][i] = __fadd_rn(__fmul_rn(acc[g][i], a), __fmul_rn(xch[x * FAST_DIM + 8 * lane + i], b));
                mg = mn;
            }
            m[g] = mg, l[g] = lg;
#pragma unroll
            for (int i = 0; i < 8; i++)
                accp[g][i] = acc[g][i];
        }
    __syncthreads();                                     /* the next piece overwrites xst and xch */
}

/* rows: a block per query and group of G query heads (step 17: G > 1, the
 * heads that share a key head read its keys once), the pieces in order;
 * each head's arithmetic is G = 1's. */
template <int DT, int G>
static __global__ void __launch_bounds__(ATTN_THREADS)
fast_rows(const void *q, int qdt, kvsrc k, kvsrc v, const int32_t *pos, void *out,
          int odt, int64_t T, int64_t S, int64_t nh, int64_t nkv, int64_t d, int64_t dv, float scale)
{
    __shared__ float qs[G * FAST_DIM], wsp[FAST_WARPS * FAST_WSP], xst[(FAST_WARPS - 1) * G * 2],
        xch[(FAST_WARPS - 1) * G * FAST_DIM];
    const int lane = threadIdx.x % ATH_WARP, warp = threadIdx.x / ATH_WARP;
    const int64_t hg = nh / G, t = blockIdx.x / hg, h0 = (int64_t)(blockIdx.x % hg) * G;
    const int64_t kh = h0 / (nh / nkv);
    const int64_t last = attn_last(pos, S, T, t);
    kv_query(k, v, t);
#pragma unroll
    for (int r = 0; r < G * FAST_DIM / ATTN_THREADS; r++) {
        const int64_t i = threadIdx.x + (int64_t)r * ATTN_THREADS;
        if (i < G * d)
            qs[i] = k_ld(q, qdt, (t * nh + h0) * d + i);
    }
    __syncthreads();
    float m[G], l[G], acc[G][ATTN_PER_THREAD];
#pragma unroll
    for (int g = 0; g < G; g++) {
        m[g] = -INFINITY, l[g] = 0.0f;
#pragma unroll
        for (int r = 0; r < ATTN_PER_THREAD; r++)
            acc[g][r] = 0.0f;
    }
    for (int64_t j0 = 0; j0 <= last; j0 += ATH_ATTN_SPLIT) {
        const int64_t j1 = j0 + ATH_ATTN_SPLIT < last + 1 ? j0 + ATH_ATTN_SPLIT : last + 1;
        float mp[ATTN_MAX_GROUP], lp[ATTN_MAX_GROUP], ap[ATTN_MAX_GROUP][8];
        fast_piece<DT, G>(qs, wsp, xst, xch, k, v, nkv, kh, d, dv, scale, j0, j1, mp, lp, ap);
        if (warp == 0)
#pragma unroll
            for (int g = 0; g < G; g++)
                attn_combine(&m[g], &l[g], acc[g], mp[g], lp[g], ap[g]);
    }
    if (warp == 0)
#pragma unroll
        for (int g = 0; g < G; g++)
#pragma unroll
            for (int i = 0; i < 8; i++)
                if (8 * lane + i < dv)
                    k_st(out, odt, (t * nh + h0 + g) * dv + 8 * lane + i,
                         last >= 0 ? __fdiv_rn(acc[g][i], l[g]) : NAN);
}

/* Block (group of G query heads, piece, query): the head groups vary
 * fastest, so the blocks that read the same keys and values run together
 * and the later ones find them in L2. */
template <int DT, int G>
static __global__ void __launch_bounds__(ATTN_THREADS)
fast_split(const void *q, int qdt, kvsrc k, kvsrc v, const int32_t *pos, float *part,
           int64_t T, int64_t S, int64_t nh, int64_t nkv, int64_t d, int64_t dv, float scale)
{
    __shared__ float qs[G * FAST_DIM], wsp[FAST_WARPS * FAST_WSP], xst[(FAST_WARPS - 1) * G * 2],
        xch[(FAST_WARPS - 1) * G * FAST_DIM];
    const int lane = threadIdx.x % ATH_WARP, warp = threadIdx.x / ATH_WARP;
    const int64_t pieces = gridDim.y, p = blockIdx.y, t = blockIdx.z, h0 = (int64_t)blockIdx.x * G;
    const int64_t kh = h0 / (nh / nkv);
    const int64_t last = attn_last(pos, S, T, t), j0 = p * ATH_ATTN_SPLIT;
    if (j0 > last)
        return;
    const int64_t j1 = j0 + ATH_ATTN_SPLIT < last + 1 ? j0 + ATH_ATTN_SPLIT : last + 1;
    kv_query(k, v, t);
#pragma unroll
    for (int r = 0; r < G * FAST_DIM / ATTN_THREADS; r++) {   /* the loads at once */
        const int64_t i = threadIdx.x + (int64_t)r * ATTN_THREADS;
        if (i < G * d)
            qs[i] = k_ld(q, qdt, (t * nh + h0) * d + i);
    }
    __syncthreads();
    float m[ATTN_MAX_GROUP], l[ATTN_MAX_GROUP], ap[ATTN_MAX_GROUP][8];
    fast_piece<DT, G>(qs, wsp, xst, xch, k, v, nkv, kh, d, dv, scale, j0, j1, m, l, ap);
    if (warp != 0)
        return;
#pragma unroll
    for (int g = 0; g < G; g++) {
        float *o = part + ((t * nh + h0 + g) * pieces + p) * (dv + 2);
        if (lane == 0)
            o[0] = m[g], o[1] = l[g];
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (8 * lane + i < dv)
                o[2 + 8 * lane + i] = ap[g][i];
    }
}

/* The fast kernels for the cache's dtype. */
template <typename F>
static void fast_dispatch(int dt, F f)
{
    switch (dt) {
    case ATH_DTYPE_BF16: f(kvrow<ATH_DTYPE_BF16>{}); break;
    case ATH_DTYPE_I8: f(kvrow<ATH_DTYPE_I8>{}); break;
    default: f(kvrow<ATH_DTYPE_F32>{}); break;
    }
}

/* The launches, over keys and values as kvsrc. */
static ath_status attn_run(const ath_device *d, const ath_tensor *q, kvsrc k, kvsrc v, int64_t S, int64_t nkv,
                           int64_t dv, bool aligned, const ath_tensor *pos, float scale, float *part, ath_tensor *out)
{
    const int64_t T = q->shape[0], nh = q->shape[1], hd = q->shape[2];
    const int32_t *p = pos ? (const int32_t *)pos->data : NULL;
    if (T * nh == 0 || dv == 0)
        return ATH_OK;
    if (T * nh > INT32_MAX) {
        ath_log(ATH_LOG_ERROR, "attn: %lld queries × heads, more than one launch holds", (long long)(T * nh));
        return ATH_ERR_UNSUPPORTED;
    }
    ATH_CHECK(ath_gpu_use(d));
    const bool kvdt = k.dt == v.dt && (k.dt == ATH_DTYPE_BF16 || k.dt == ATH_DTYPE_F32 || k.dt == ATH_DTYPE_I8);
    const bool fast = hd <= FAST_DIM && dv <= FAST_DIM && hd % 8 == 0 && dv % 8 == 0 && aligned && kvdt;
    if (k.idx && !fast)
        return ATH_ERR_UNSUPPORTED;                  /* picked keys: the fast kernels only */
    if (fast && !part) {
        /* FAST_ROWS_G heads per block where the group size is a multiple */
        const bool many = (nh / nkv) % FAST_ROWS_G == 0;
        fast_dispatch(k.dt, [&](auto r) {
            constexpr int DT = decltype(r)::dt;
            if (many)
                fast_rows<DT, FAST_ROWS_G><<<(unsigned)(T * nh / FAST_ROWS_G), ATTN_THREADS, 0, k_stream(d)>>>(
                    q->data, q->dtype, k, v, p, out->data, out->dtype, T, S, nh, nkv, hd, dv, scale);
            else
                fast_rows<DT, 1><<<(unsigned)(T * nh), ATTN_THREADS, 0, k_stream(d)>>>(
                    q->data, q->dtype, k, v, p, out->data, out->dtype, T, S, nh, nkv, hd, dv, scale);
        });
        return ath_gpu_launched("attn fast_rows");
    }
    if (!part) {
        const size_t smem = (size_t)(hd + ATTN_TILE) * sizeof(float);
        attn_rows<<<(unsigned)(T * nh), ATTN_THREADS, smem, k_stream(d)>>>(q->data, q->dtype, k, v, p, out->data,
                                                                          out->dtype, T, S, nh, nkv, hd, dv, scale);
        return ath_gpu_launched("attn_rows");
    }
    /* G: the largest divisor of the group size up to ATTN_MAX_GROUP */
    const int64_t group = nh / nkv;
    int G = (int)(group < ATTN_MAX_GROUP ? group : ATTN_MAX_GROUP);
    while (group % G)
        G--;
    const int64_t pieces = (S + ATH_ATTN_SPLIT - 1) / ATH_ATTN_SPLIT;
    const dim3 grid((unsigned)pieces, (unsigned)(nh / G), (unsigned)T);
    const size_t smem = (size_t)G * (hd + ATTN_TILE) * sizeof(float);
    if (fast) {
        /* FAST_SPLIT_G heads per block, or one when the group size is not a multiple */
        const bool pair = group % FAST_SPLIT_G == 0;
        const dim3 gridf((unsigned)(pair ? nh / FAST_SPLIT_G : nh), (unsigned)pieces, (unsigned)T);
        fast_dispatch(k.dt, [&](auto r) {
            constexpr int DT = decltype(r)::dt;
            if (pair)
                fast_split<DT, FAST_SPLIT_G><<<gridf, ATTN_THREADS, 0, k_stream(d)>>>(
                    q->data, q->dtype, k, v, p, part, T, S, nh, nkv, hd, dv, scale);
            else
                fast_split<DT, 1><<<gridf, ATTN_THREADS, 0, k_stream(d)>>>(q->data, q->dtype, k, v, p, part, T, S, nh,
                                                                           nkv, hd, dv, scale);
        });
    } else
        attn_split<<<grid, ATTN_THREADS, smem, k_stream(d)>>>(q->data, q->dtype, k, v, p, part, T, S, nh, nkv, hd,
                                                             dv, scale, G);
    ATH_CHECK(ath_gpu_launched("attn_split"));
    const dim3 mgrid((unsigned)(T * nh), (unsigned)((dv + MERGE_SLICE - 1) / MERGE_SLICE));
    attn_merge<<<mgrid, ATTN_THREADS, 0, k_stream(d)>>>(part, p, out->data, out->dtype, T, S, nh, dv, pieces);
    return ath_gpu_launched("attn_merge");
}

extern "C" ath_status ath_attn_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k,
                                      const ath_tensor *v, const ath_tensor *pos, float scale, float *part,
                                      ath_tensor *out)
{
    const kvsrc ks = {k->data, k->dtype, NULL, 0, 1, NULL, 0}, vs = {v->data, v->dtype, NULL, 0, 1, NULL, 0};
    const bool aligned = (uintptr_t)k->data % 16 == 0 && (uintptr_t)v->data % 16 == 0;
    return attn_run(d, q, ks, vs, k->shape[0], k->shape[1], v->shape[2], aligned, pos, scale, part, out);
}

extern "C" ath_status ath_attn_idx_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k,
                                          const ath_tensor *v, const ath_tensor *idx, const ath_tensor *last,
                                          float scale, float *part, ath_tensor *out)
{
    const int64_t rs = idx->shape[1];
    const kvsrc ks = {k->data, k->dtype, NULL, 0, 1, (const int32_t *)idx->data, rs};
    const kvsrc vs = {v->data, v->dtype, NULL, 0, 1, (const int32_t *)idx->data, rs};
    const bool aligned = (uintptr_t)k->data % 16 == 0 && (uintptr_t)v->data % 16 == 0;
    return attn_run(d, q, ks, vs, rs, k->shape[1], v->shape[2], aligned, last, scale, part, out);
}

extern "C" ath_status ath_attn_q8_launch(const ath_device *d, const ath_tensor *q, const ath_tensor *k,
                                         const ath_tensor *ks, const ath_tensor *v, const ath_tensor *vs,
                                         const ath_tensor *pos, float scale, float *part, ath_tensor *out)
{
    const int64_t gk = k->shape[2] / ks->shape[2], gv = v->shape[2] / vs->shape[2];
    const kvsrc kq = {k->data, ATH_DTYPE_I8, (const float *)ks->data, q->dtype, gk, NULL, 0};
    const kvsrc vq = {v->data, ATH_DTYPE_I8, (const float *)vs->data, q->dtype, gv, NULL, 0};
    /* the 8-value loads of the fast kernels need 8 values under one scale */
    const bool aligned = (uintptr_t)k->data % 8 == 0 && (uintptr_t)v->data % 8 == 0 && gk % 8 == 0 && gv % 8 == 0;
    return attn_run(d, q, kq, vq, k->shape[0], k->shape[1], v->shape[2], aligned, pos, scale, part, out);
}
