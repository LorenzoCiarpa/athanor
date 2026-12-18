/* attn.c: causal softmax attention with grouped-query heads. See ops.h.
 *
 * Naive and exact: for each query and head, one pass for the largest score,
 * one pass that accumulates exp(s_j − max) and exp(s_j − max) · v_j, and a
 * final division. Scores are recomputed in the second pass instead of being
 * stored, so the function needs no memory beyond the dv accumulators.
 * The reference (eager_attention_forward) rounds the scores and the
 * probabilities to bf16; this function keeps both in fp32 (docs/MODELS.md:
 * softmax is an fp32 island).
 *
 * With bf16 inputs (the bf16 forward pass) two sums take the order of the
 * CPU's bf16 dot product, VDPBF16PS (step C4, invariant 6; the matmul has
 * it since step C2): a score q·k when q and k are bf16 runs over pairs of
 * dimensions (ops_dot_pairs), and the weighted values when v is bf16 run
 * over pairs of keys (2m, 2m + 1), counted from key 0, with each e rounded
 * to bf16 (the reference rounds its probabilities to bf16 too): per value
 * dimension, ops_dp_pair(acc, e(2m+1), v(2m+1), e(2m), v(2m)), e(2m+1) = 0
 * past the last key the query sees. The maximum, exp and the sum of e stay
 * fp32 and in order of keys. The pairs are fixed by the keys' positions, so
 * a query gives the same bits in a prompt and in decode.
 *
 * Every (query, head) pair reads only its query and the keys and values of
 * its group, and writes only its own output row, so the pairs are
 * independent. ath_attn_fast hands them to the threads of a pool; both
 * versions compute a pair with the same function, attend(), so their
 * results are the same bits whatever the number of threads.
 */
#include "ops/check.h"
#include "ops/ops.h"
#include "ops/simd.h"

#include <math.h>

static const char op[] = "attn";

typedef struct {
    const ath_tensor *q, *k, *v, *out;
    float             scale;
    int64_t           T, S, nh, nkv, d, dv;
    int64_t           blocks;   /* ath_attn_fast: ceil(T / QBLOCK)                         */
    float            *kt;       /* tiles path: keys, [nkv][ceil(S / 16)][d][16], fp32       */
    float            *v32;      /* tiles path: values, [nkv][S][dv], fp32                   */
    float            *sb;       /* tiles path: per thread, the scaled scores, then e, [S][16];
                                 * keys path: per pair, the scaled scores, then e, [S]      */
    int64_t           sb_n;     /* floats per thread (tiles) or per pair (keys) in sb      */
    float            *sums;     /* keys path: per pair, the sum of e                       */
    float            *qf;       /* keys path: the queries in fp32                          */
    /* the pairs order (step C4): q, k and v bf16 */
    bool              pairs;
    int64_t           dp, S2;   /* pairs of dimensions ceil(d / 2), of keys ceil(S / 2)    */
    uint32_t         *kp;       /* tiles path: keys, [nkv][ceil(S / 16)][dp][16] pairs     */
    uint32_t         *vp;       /* tiles path: values, [nkv][S2][dv] pairs of keys         */
} job;

static ath_status check(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v, float scale,
                        const ath_tensor *out, job *j)
{
    ATH_CHECK(ops_float(q, op, "q"));
    ATH_CHECK(ops_float(k, op, "k"));
    ATH_CHECK(ops_float(v, op, "v"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (q->ndim != 3 || k->ndim != 3 || v->ndim != 3 || out->ndim != 3)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "q, k, v and out must be [tokens, heads, dim]");
    const int64_t T = q->shape[0], nh = q->shape[1], d = q->shape[2];
    const int64_t S = k->shape[0], nkv = k->shape[1], dv = v->shape[2];
    if (k->shape[2] != d || v->shape[0] != S || v->shape[1] != nkv || out->shape[0] != T ||
        out->shape[1] != nh || out->shape[2] != dv || S < T || nkv <= 0 || nh % nkv != 0)
        return ops_fail(ATH_ERR_INVALID_ARG, op,
                        "q [T, nh, d], k [S, nkv, d], v [S, nkv, dv], out [T, nh, dv], S >= T, "
                        "nh a multiple of nkv");
    if (dv > ATH_ATTN_MAX_DV)
        return ops_fail(ATH_ERR_UNSUPPORTED, op, "value head dim %lld > %d", (long long)dv,
                        ATH_ATTN_MAX_DV);
    *j = (job){.q = q, .k = k, .v = v, .out = out, .scale = scale,
               .T = T, .S = S, .nh = nh, .nkv = nkv, .d = d, .dv = dv,
               .pairs = q->dtype == ATH_DTYPE_BF16 && k->dtype == ATH_DTYPE_BF16 && v->dtype == ATH_DTYPE_BF16,
               .dp = (d + 1) / 2, .S2 = (S + 1) / 2};
    return ATH_OK;
}

/* The score of query row qb and key row kb, before the scale: in pairs
 * of dimensions when q and k are bf16, else in order of dimensions. */
static float score(const job *j, int64_t qb, int64_t kb)
{
    if (j->q->dtype == ATH_DTYPE_BF16 && j->k->dtype == ATH_DTYPE_BF16)
        return ops_dot_pairs((const uint16_t *)j->q->data + qb, (const uint16_t *)j->k->data + kb, j->d);
    float s = 0.0f;
    for (int64_t i = 0; i < j->d; i++)
        s += ld(j->q, qb + i) * ld(j->k, kb + i);
    return s;
}

/* Query t, head h: out[t, h, :]. */
static void attend(const job *j, int64_t t, int64_t h)
{
    const ath_tensor *v = j->v, *out = j->out;
    const int64_t nh = j->nh, nkv = j->nkv, d = j->d, dv = j->dv;
    const int64_t last = j->S - j->T + t;               /* last key this query sees */
    const int64_t kh = h / (nh / nkv);
    const int64_t qb = (t * nh + h) * d;
    float acc[ATH_ATTN_MAX_DV];
    float max = -INFINITY;
    for (int64_t key = 0; key <= last; key++) {
        float s = score(j, qb, (key * nkv + kh) * d);
        s *= j->scale;
        if (s > max)
            max = s;
    }
    float sum = 0.0f;
    for (int64_t i = 0; i < dv; i++)
        acc[i] = 0.0f;
    if (v->dtype != ATH_DTYPE_BF16) {
        for (int64_t key = 0; key <= last; key++) {
            float s = score(j, qb, (key * nkv + kh) * d);
            float e = ops_expf(s * j->scale - max);
            sum += e;
            for (int64_t i = 0; i < dv; i++)
                acc[i] += e * ld(v, (key * nkv + kh) * dv + i);
        }
    } else {   /* pairs of keys, e in bf16 */
        const uint16_t *vb = v->data;
        for (int64_t k0 = 0; k0 <= last; k0 += 2) {
            const bool two = k0 + 1 <= last;
            const float e0 = ops_expf(score(j, qb, (k0 * nkv + kh) * d) * j->scale - max);
            const float e1 = two ? ops_expf(score(j, qb, ((k0 + 1) * nkv + kh) * d) * j->scale - max) : 0.0f;
            sum += e0;
            if (two)
                sum += e1;
            const uint16_t b0 = ath_f32_to_bf16(e0), b1 = two ? ath_f32_to_bf16(e1) : 0;
            for (int64_t i = 0; i < dv; i++) {
                const uint16_t v0 = vb[(k0 * nkv + kh) * dv + i], v1 = two ? vb[((k0 + 1) * nkv + kh) * dv + i] : 0;
                acc[i] = ops_dp_pair(acc[i], b1, v1, b0, v0);
            }
        }
    }
    for (int64_t i = 0; i < dv; i++)
        st(out, (t * nh + h) * dv + i, acc[i] / sum);
}

ath_status ath_attn_ref(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v, float scale,
                        ath_tensor *out)
{
    job j;
    ATH_CHECK(check(q, k, v, scale, out, &j));
    for (int64_t t = 0; t < j.T; t++)
        for (int64_t h = 0; h < j.nh; h++)
            attend(&j, t, h);
    return ATH_OK;
}

/* ---- ath_attn_fast -----------------------------------------------------------
 *
 * A task is one head over a block of QBLOCK consecutive queries. With the
 * causal mask query t sees S − T + t + 1 keys, so in a prompt the last
 * blocks cost the most: a static split into equal blocks would leave the
 * threads with the first blocks waiting for the one with the last. The pool
 * hands tasks out in order of index to whichever thread is free, and the
 * index runs from the last block to the first, so the long tasks start first
 * and the short ones fill the gaps at the end. Within a block the heads are
 * consecutive tasks, so the heads of one group, which read the same keys and
 * values, tend to run at the same time.
 */
enum { QBLOCK = 16 };

/* Multiply-adds below which waking the pool costs more than it saves (the
 * threshold of ath_matmul_fast). */
#define MIN_WORK_PER_RUN 262144.0

static void task(void *ctx, int32_t i, int32_t n)
{
    (void)n;
    const job *j = ctx;
    const int64_t b = j->blocks - 1 - i / j->nh, h = i % j->nh;
    const int64_t t1 = (b + 1) * QBLOCK < j->T ? (b + 1) * QBLOCK : j->T;
    for (int64_t t = b * QBLOCK; t < t1; t++)
        attend(j, t, h);
}

/* ---- the tiles path (AVX-512, step C2) ------------------------------------------
 *
 * The same tasks, a head over a block of 16 queries, with the 16 queries in
 * the lanes of a register. A score is Σ_i q[i] k[i] in order of i, then
 * times the scale, as in attend(); a tile of 16 keys × 16 queries keeps 16
 * scores per register and 16 registers, each lane one chain, like the
 * matmul's tiles. The two passes are attend()'s: the largest score per
 * query (compare and blend, which is `if (s > max) max = s`), then per key
 * in order e = exp(s · scale − max) with ops_expf (simd.h), one lane at a time,
 * sum += e and acc += e · v. The second pass runs in chunks of 256 keys:
 * the chunk's scores again, their e, then each query's acc over the chunk
 * (dv / 16 registers). A lane sees only the keys of its query (causal), and
 * a lane past the last query sees none.
 *
 * Keys and values are converted to fp32 once per call, in scratch: the keys
 * as tiles of 16 keys interleaved by i (a key tile's value of i is one
 * 64-byte line, so a register multiplies by a broadcast of each), the
 * values as rows per kv head. A call with fewer than 16 queries (decode)
 * takes the path above: its conversion would cost more than its scores.
 *
 * The weighted values run 4 queries at a time (step C4, pv_block4) over the
 * keys all 4 see, 4 registers of values each, then each query's keys of the
 * causal diagonal alone: every query still adds its keys in order. One query
 * at a time read a chunk's values from L2 once per query (16 × 256 KiB per
 * chunk of 256 keys at dv = 256), twice what L2 delivers in the time of the
 * arithmetic; at 4096 tokens attention went from 417 to 250 ms.
 */
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define HAVE_TILES 1

enum { KTILE = 16, KCHUNK = 256, TILES_MAX_D = 512, TILES_MAX_DV = 256 };

static void pack_kv_task(void *ctx, int32_t t, int32_t n)
{
    const job *j = ctx;
    const int64_t d = j->d, dv = j->dv, nkv = j->nkv, S = j->S;
    const int64_t ktiles = (S + KTILE - 1) / KTILE, units = nkv * ktiles;
    for (int64_t u = units * t / n; u < units * (t + 1) / n; u++) {
        const int64_t kh = u / ktiles, k0 = (u % ktiles) * KTILE;
        float *dst = j->kt + (size_t)(u * d * KTILE);
        for (int64_t jj = 0; jj < KTILE; jj++) {
            const int64_t key = k0 + jj;
            for (int64_t i = 0; i < d; i++)
                dst[i * KTILE + jj] = key < S ? ld(j->k, (key * nkv + kh) * d + i) : 0.0f;
            if (key < S)
                for (int64_t i = 0; i < dv; i++)
                    j->v32[(size_t)((kh * S + key) * dv + i)] = ld(j->v, (key * nkv + kh) * dv + i);
        }
    }
}

/* acc[jj], lane l: Σ_i qp[i][l] · kt[i][jj], in order of i. */
__attribute__((target("avx512f"), always_inline))
static inline void score_tile(const float *qp, const float *kt, int64_t d, __m512 *acc)
{
#pragma GCC unroll 16
    for (int jj = 0; jj < KTILE; jj++)
        acc[jj] = _mm512_setzero_ps();
    for (int64_t i = 0; i < d; i++) {
        const __m512 qv = _mm512_load_ps(qp + i * QBLOCK);
        const float *ki = kt + i * KTILE;
#pragma GCC unroll 16
        for (int jj = 0; jj < KTILE; jj++)
            acc[jj] = _mm512_add_ps(acc[jj], _mm512_mul_ps(qv, _mm512_set1_ps(ki[jj])));
    }
}

/* Lanes that see key: queries t0 + l with l >= key − first (first: the last
 * key of query t0), and l < nq. */
static inline __mmask16 sees(int64_t key, int64_t first, uint32_t nqmask)
{
    const int64_t off = key - first;
    return (__mmask16)(off <= 0 ? nqmask : off >= 16 ? 0u : (0xffffu << off) & nqmask);
}

/* acc_l += e · v over keys k0 .. k1 (inclusive) for one query; nvec = dv / 16
 * registers, a constant where it is called so that acc stays in registers. */
__attribute__((target("avx512f"), always_inline))
static inline void pv_lane(float *acc_l, const float *e, int64_t l, const float *v, int64_t dv, int64_t k0,
                           int64_t k1, int64_t key0, const int nvec)
{
    __m512 a[TILES_MAX_DV / 16];
    for (int vi = 0; vi < nvec; vi++)
        a[vi] = _mm512_load_ps(acc_l + vi * 16);
    for (int64_t key = k0; key <= k1; key++) {
        const __m512 ev = _mm512_set1_ps(e[(key - key0) * QBLOCK + l]);
        const float *vr = v + key * dv;
        for (int vi = 0; vi < nvec; vi++)
            a[vi] = _mm512_add_ps(a[vi], _mm512_mul_ps(ev, _mm512_loadu_ps(vr + vi * 16)));
    }
    for (int vi = 0; vi < nvec; vi++)
        _mm512_store_ps(acc_l + vi * 16, a[vi]);
}

/* The same sums for 4 queries at once (step C4): the accumulators of
 * queries l0 … l0 + 3 for dimensions vi … vi + 16 nvec − 1, over keys
 * k0 .. k1 (inclusive), which all 4 queries see. Each value read serves the
 * 4 queries: one query at a time (pv_lane) read the chunk's values from L2
 * once per query, and that traffic, not the arithmetic, set the time. */
__attribute__((target("avx512f"), always_inline))
static inline void pv_block4(float *acc, int64_t dv, const float *e, int64_t l0, const float *v, int64_t k0,
                             int64_t k1, int64_t key0, int64_t vi, const int nvec)
{
    __m512 a[4][4];
    _Pragma("GCC unroll 4") for (int qq = 0; qq < 4; qq++)
        _Pragma("GCC unroll 4") for (int c = 0; c < nvec; c++)
            a[qq][c] = _mm512_load_ps(acc + qq * dv + vi + 16 * c);
    for (int64_t key = k0; key <= k1; key++) {
        const float *er = e + (key - key0) * QBLOCK + l0;
        const float *vr = v + key * dv + vi;
        __m512 vv[4];
        _Pragma("GCC unroll 4") for (int c = 0; c < nvec; c++)
            vv[c] = _mm512_loadu_ps(vr + 16 * c);
        _Pragma("GCC unroll 4") for (int qq = 0; qq < 4; qq++) {
            const __m512 ev = _mm512_set1_ps(er[qq]);
            _Pragma("GCC unroll 4") for (int c = 0; c < nvec; c++)
                a[qq][c] = _mm512_add_ps(a[qq][c], _mm512_mul_ps(ev, vv[c]));
        }
    }
    _Pragma("GCC unroll 4") for (int qq = 0; qq < 4; qq++)
        _Pragma("GCC unroll 4") for (int c = 0; c < nvec; c++)
            _mm512_store_ps(acc + qq * dv + vi + 16 * c, a[qq][c]);
}

/* acc += e · v for one query over keys k0 .. k1, with nvec a constant. */
__attribute__((target("avx512f"), always_inline))
static inline void pv_query(float *acc_l, const float *e, int64_t l, const float *v, int64_t dv, int64_t k0,
                            int64_t k1, int64_t key0)
{
    if (dv == 256)
        pv_lane(acc_l, e, l, v, dv, k0, k1, key0, 16);
    else if (dv == 128)
        pv_lane(acc_l, e, l, v, dv, k0, k1, key0, 8);
    else
        pv_lane(acc_l, e, l, v, dv, k0, k1, key0, (int)(dv / 16));
}

__attribute__((target("avx512f")))
static void attend_tiles(const job *j, int64_t b, int64_t h)
{
    const int64_t d = j->d, dv = j->dv, nh = j->nh, kh = h / (nh / j->nkv);
    const int64_t t0 = b * QBLOCK, nq = j->T - t0 < QBLOCK ? j->T - t0 : QBLOCK;
    const int64_t first = j->S - j->T + t0, last_max = first + nq - 1;
    const uint32_t nqmask = (1u << nq) - 1u;
    const float *kt = j->kt + (size_t)(kh * ((j->S + KTILE - 1) / KTILE) * d * KTILE);
    const float *v = j->v32 + (size_t)(kh * j->S * dv);
    float *sb = j->sb + (size_t)ath_pool_self() * (size_t)j->sb_n;   /* [key][16] */
    _Alignas(64) float qp[TILES_MAX_D * QBLOCK];
    _Alignas(64) float acc[QBLOCK * TILES_MAX_DV];
    _Alignas(64) float x[QBLOCK], sum[QBLOCK];
    for (int64_t i = 0; i < d; i++)
        for (int64_t l = 0; l < QBLOCK; l++)
            qp[i * QBLOCK + l] = l < nq ? ld(j->q, ((t0 + l) * nh + h) * d + i) : 0.0f;
    const __m512 scale = _mm512_set1_ps(j->scale);

    /* the scores times the scale, kept, and the largest of each query */
    __m512 maxv = _mm512_set1_ps(-INFINITY);
    for (int64_t k0 = 0; k0 <= last_max; k0 += KTILE) {
        __m512 s[KTILE];
        score_tile(qp, kt + k0 * d, d, s);
#pragma GCC unroll 16
        for (int jj = 0; jj < KTILE; jj++) {
            const __m512 sv = _mm512_mul_ps(s[jj], scale);
            _mm512_store_ps(sb + (k0 + jj) * QBLOCK, sv);
            const __mmask16 gt = _mm512_mask_cmp_ps_mask(sees(k0 + jj, first, nqmask), sv, maxv, _CMP_GT_OQ);
            maxv = _mm512_mask_mov_ps(maxv, gt, sv);
        }
    }

    /* per chunk of keys: e = exp(s · scale − max) in place of the scores
     * (lanes that do not see a key get exp(0), never read), their sum, and
     * each query's weighted sum of the chunk's values */
    __m512 sumv = _mm512_setzero_ps();
    for (int64_t i = 0; i < nq * dv; i++)
        acc[i] = 0.0f;
    for (int64_t key0 = 0; key0 <= last_max; key0 += KCHUNK) {
        const int64_t kend = key0 + KCHUNK - 1 < last_max ? key0 + KCHUNK - 1 : last_max;
        for (int64_t key = key0; key <= kend; key++) {
            const __mmask16 m = sees(key, first, nqmask);
            const __m512 xv = _mm512_maskz_sub_ps(m, _mm512_load_ps(sb + key * QBLOCK), maxv);
            const __m512 ev = ops_expf16(xv);
            sumv = _mm512_mask_add_ps(sumv, m, sumv, ev);
            _mm512_store_ps(sb + key * QBLOCK, ev);
        }
        /* groups of 4 queries: the keys all 4 see together, then each
         * query's keys past them (the causal diagonal), in order of keys */
        const float *e = sb + key0 * QBLOCK;
        int64_t l = 0;
        for (; l + 4 <= nq; l += 4) {
            const int64_t kc = first + l < kend ? first + l : kend;   /* query l sees the fewest */
            if (kc >= key0) {
                int64_t vi = 0;
                for (; vi + 64 <= dv; vi += 64)
                    pv_block4(acc + l * dv, dv, e, l, v, key0, kc, key0, vi, 4);
                for (; vi < dv; vi += 16)
                    pv_block4(acc + l * dv, dv, e, l, v, key0, kc, key0, vi, 1);
            }
            for (int64_t qq = 1; qq < 4; qq++) {
                const int64_t k0 = kc + 1 > key0 ? kc + 1 : key0;
                const int64_t k1 = first + l + qq < kend ? first + l + qq : kend;
                if (k1 >= k0)
                    pv_query(acc + (l + qq) * dv, e, l + qq, v, dv, k0, k1, key0);
            }
        }
        for (; l < nq; l++) {
            const int64_t k1 = first + l < kend ? first + l : kend;
            if (k1 >= key0)
                pv_query(acc + l * dv, e, l, v, dv, key0, k1, key0);
        }
    }
    _mm512_store_ps(sum, sumv);
    for (int64_t l = 0; l < nq; l++)
        for (int64_t vi = 0; vi < dv; vi += 16) {
            _mm512_store_ps(x, _mm512_div_ps(_mm512_load_ps(acc + l * dv + vi), _mm512_set1_ps(sum[l])));
            for (int ii = 0; ii < 16; ii++)
                st(j->out, ((t0 + l) * nh + h) * dv + vi + ii, x[ii]);
        }
}

static void tiles_task(void *ctx, int32_t i, int32_t n)
{
    (void)n;
    const job *j = ctx;
    attend_tiles(j, j->blocks - 1 - i / j->nh, i % j->nh);
}

/* -- the tiles path in the pairs order (step C4) --
 *
 * The same tasks and passes as attend_tiles, with VDPBF16PS for both sums:
 * a score tile holds 16 queries (lanes) × 16 keys (registers), one
 * instruction per key and pair of dimensions, the queries' pairs the vector
 * and the key's pair a broadcast; the weighted values hold 4 queries × up
 * to 64 dimensions, one instruction per pair of keys, the values' pairs of
 * keys the vector and the query's pair of e (bf16) a broadcast. A lane that
 * does not see a key gets e = 0, and a zero product leaves a sum unchanged
 * (it is never −0 and never below 2^-126), so a group of queries runs over
 * the pairs of keys its last query sees. */

/* The pair (a[i], a[i + 1]) of a bf16 row of n values as 32 bits, zero past n. */
static inline uint32_t bf16_pair(const uint16_t *a, int64_t i, int64_t n)
{
    return (uint32_t)a[i] | (i + 1 < n ? (uint32_t)a[i + 1] << 16 : 0u);
}

static void pack_kv_pairs_task(void *ctx, int32_t t, int32_t n)
{
    const job *j = ctx;
    const int64_t d = j->d, dv = j->dv, nkv = j->nkv, S = j->S, dp = j->dp;
    const int64_t ktiles = (S + KTILE - 1) / KTILE, units = nkv * ktiles;
    const uint16_t *k = j->k->data, *v = j->v->data;
    for (int64_t u = units * t / n; u < units * (t + 1) / n; u++) {
        const int64_t kh = u / ktiles, k0 = (u % ktiles) * KTILE;
        uint32_t *dst = j->kp + (size_t)(u * dp * KTILE);
        for (int64_t jj = 0; jj < KTILE; jj++) {
            const int64_t key = k0 + jj;
            for (int64_t p = 0; p < dp; p++)
                dst[p * KTILE + jj] = key < S ? bf16_pair(k + (key * nkv + kh) * d, 2 * p, d) : 0u;
        }
        /* the values' pairs of keys (2m, 2m + 1) for the keys of this tile */
        for (int64_t key = k0; key < k0 + KTILE && key < S; key += 2)
            for (int64_t i = 0; i < dv; i++) {
                const uint32_t lo = v[(key * nkv + kh) * dv + i];
                const uint32_t hi = key + 1 < S ? v[((key + 1) * nkv + kh) * dv + i] : 0u;
                j->vp[(size_t)((kh * j->S2 + key / 2) * dv + i)] = lo | hi << 16;
            }
    }
}

/* acc[jj], lane l: the score of query l and key jj, in pairs of dimensions. */
__attribute__((target("avx512f,avx512bf16"), always_inline))
static inline void score_tile_pairs(const uint32_t *qp, const uint32_t *kt, int64_t dp, __m512 *acc)
{
#pragma GCC unroll 16
    for (int jj = 0; jj < KTILE; jj++)
        acc[jj] = _mm512_setzero_ps();
    for (int64_t p = 0; p < dp; p++) {
        const __m512bh qv = (__m512bh)_mm512_load_si512(qp + p * QBLOCK);
        const uint32_t *kk = kt + p * KTILE;
#pragma GCC unroll 16
        for (int jj = 0; jj < KTILE; jj++)
            acc[jj] = _mm512_dpbf16_ps(acc[jj], qv, (__m512bh)_mm512_set1_epi32((int)kk[jj]));
    }
}

/* The weighted values of R queries (l0 …) for dimensions vi … vi + 16 V − 1
 * over pairs of keys m0 … m1 (inclusive): ep [pair][16] the queries' pairs
 * of e, vp the head's values in pairs of keys. */
__attribute__((target("avx512f,avx512bf16"), always_inline))
static inline void pv_pairs(float *acc, int64_t dv, const uint32_t *ep, int64_t l0, const uint32_t *vp, int64_t m0,
                            int64_t m1, int64_t mbase, int64_t vi, const int R, const int V)
{
    __m512 a[4][4];
    _Pragma("GCC unroll 4") for (int qq = 0; qq < R; qq++)
        _Pragma("GCC unroll 4") for (int c = 0; c < V; c++)
            a[qq][c] = _mm512_load_ps(acc + qq * dv + vi + 16 * c);
    for (int64_t m = m0; m <= m1; m++) {
        const uint32_t *er = ep + (m - mbase) * QBLOCK + l0;
        __m512bh vv[4];
        _Pragma("GCC unroll 4") for (int c = 0; c < V; c++)
            vv[c] = (__m512bh)_mm512_loadu_si512(vp + m * dv + vi + 16 * c);
        _Pragma("GCC unroll 4") for (int qq = 0; qq < R; qq++) {
            const __m512bh ev = (__m512bh)_mm512_set1_epi32((int)er[qq]);
            _Pragma("GCC unroll 4") for (int c = 0; c < V; c++)
                a[qq][c] = _mm512_dpbf16_ps(a[qq][c], vv[c], ev);
        }
    }
    _Pragma("GCC unroll 4") for (int qq = 0; qq < R; qq++)
        _Pragma("GCC unroll 4") for (int c = 0; c < V; c++)
            _mm512_store_ps(acc + qq * dv + vi + 16 * c, a[qq][c]);
}

/* pv_pairs with R (1 to 4) and V (1 to 4) constants. */
__attribute__((target("avx512f,avx512bf16")))
static void pv_pairs_any(float *acc, int64_t dv, const uint32_t *ep, int64_t l0, const uint32_t *vp, int64_t m0,
                         int64_t m1, int64_t mbase, int64_t vi, int R, int V)
{
#define PV_CASE(r, v) \
    case (r) * 8 + (v): \
        pv_pairs(acc, dv, ep, l0, vp, m0, m1, mbase, vi, r, v); \
        break;
#define PV_ROW(r) PV_CASE(r, 1) PV_CASE(r, 2) PV_CASE(r, 3) PV_CASE(r, 4)
    switch (R * 8 + V) {
        PV_ROW(1) PV_ROW(2) PV_ROW(3) PV_ROW(4)
    default:
        break;
    }
#undef PV_ROW
#undef PV_CASE
}

__attribute__((target("avx512f,avx512bf16")))
static void attend_tiles_pairs(const job *j, int64_t b, int64_t h)
{
    const int64_t dp = j->dp, dv = j->dv, nh = j->nh, kh = h / (nh / j->nkv), d = j->d;
    const int64_t t0 = b * QBLOCK, nq = j->T - t0 < QBLOCK ? j->T - t0 : QBLOCK;
    const int64_t first = j->S - j->T + t0, last_max = first + nq - 1;
    const uint32_t nqmask = (1u << nq) - 1u;
    const uint32_t *kt = j->kp + (size_t)(kh * ((j->S + KTILE - 1) / KTILE) * dp * KTILE);
    const uint32_t *vp = j->vp + (size_t)(kh * j->S2 * dv);
    float *sb = j->sb + (size_t)ath_pool_self() * (size_t)j->sb_n;   /* [key][16] */
    _Alignas(64) uint32_t qp[TILES_MAX_D / 2 * QBLOCK];
    _Alignas(64) uint32_t ep[KCHUNK / 2 * QBLOCK];
    _Alignas(64) float acc[QBLOCK * TILES_MAX_DV];
    _Alignas(64) float x[QBLOCK], sum[QBLOCK];
    const uint16_t *q = j->q->data;
    for (int64_t p = 0; p < dp; p++)
        for (int64_t l = 0; l < QBLOCK; l++)
            qp[p * QBLOCK + l] = l < nq ? bf16_pair(q + ((t0 + l) * nh + h) * d, 2 * p, d) : 0u;
    const __m512 scale = _mm512_set1_ps(j->scale);

    /* the scores times the scale, kept, and the largest of each query */
    __m512 maxv = _mm512_set1_ps(-INFINITY);
    for (int64_t k0 = 0; k0 <= last_max; k0 += KTILE) {
        __m512 s[KTILE];
        score_tile_pairs(qp, kt + k0 * dp, dp, s);
#pragma GCC unroll 16
        for (int jj = 0; jj < KTILE; jj++) {
            const __m512 sv = _mm512_mul_ps(s[jj], scale);
            _mm512_store_ps(sb + (k0 + jj) * QBLOCK, sv);
            const __mmask16 gt = _mm512_mask_cmp_ps_mask(sees(k0 + jj, first, nqmask), sv, maxv, _CMP_GT_OQ);
            maxv = _mm512_mask_mov_ps(maxv, gt, sv);
        }
    }

    /* per chunk of keys (an even number, so pairs never straddle two):
     * e = exp(s · scale − max) where a lane sees the key, 0 elsewhere; the
     * sums in order of keys; then the pairs of e in bf16 and the values */
    __m512 sumv = _mm512_setzero_ps();
    for (int64_t i = 0; i < nq * dv; i++)
        acc[i] = 0.0f;
    for (int64_t key0 = 0; key0 <= last_max; key0 += KCHUNK) {
        const int64_t kend = key0 + KCHUNK - 1 < last_max ? key0 + KCHUNK - 1 : last_max;
        for (int64_t key = key0; key <= kend; key++) {
            const __mmask16 m = sees(key, first, nqmask);
            const __m512 ev = _mm512_maskz_mov_ps(m, ops_expf16(_mm512_maskz_sub_ps(m, _mm512_load_ps(sb + key * QBLOCK), maxv)));
            sumv = _mm512_mask_add_ps(sumv, m, sumv, ev);
            _mm512_store_ps(sb + key * QBLOCK, ev);
        }
        const int64_t m0 = key0 / 2, m1 = kend / 2;
        for (int64_t m = m0; m <= m1; m++) {
            const __m512i lo = _mm512_srli_epi32(_mm512_castps_si512(ops_round_bf16(_mm512_load_ps(sb + 2 * m * QBLOCK))), 16);
            const __m512i hi = 2 * m + 1 <= kend
                                   ? _mm512_castps_si512(ops_round_bf16(_mm512_load_ps(sb + (2 * m + 1) * QBLOCK)))
                                   : _mm512_setzero_si512();
            _mm512_store_si512(ep + (m - m0) * QBLOCK, _mm512_or_si512(lo, hi));
        }
        for (int64_t l = 0; l < nq; l += 4) {
            const int R = nq - l < 4 ? (int)(nq - l) : 4;
            const int64_t kq = first + l + R - 1 < kend ? first + l + R - 1 : kend;   /* the group's last key */
            if (kq < key0)
                continue;
            for (int64_t vi = 0; vi < dv; vi += 64) {
                const int V = dv - vi < 64 ? (int)((dv - vi) / 16) : 4;
                pv_pairs_any(acc + l * dv, dv, ep, l, vp, m0, kq / 2, m0, vi, R, V);
            }
        }
    }
    _mm512_store_ps(sum, sumv);
    for (int64_t l = 0; l < nq; l++)
        for (int64_t vi = 0; vi < dv; vi += 16) {
            _mm512_store_ps(x, _mm512_div_ps(_mm512_load_ps(acc + l * dv + vi), _mm512_set1_ps(sum[l])));
            for (int ii = 0; ii < 16; ii++)
                st(j->out, ((t0 + l) * nh + h) * dv + vi + ii, x[ii]);
        }
}

static void tiles_pairs_task(void *ctx, int32_t i, int32_t n)
{
    (void)n;
    const job *j = ctx;
    attend_tiles_pairs(j, j->blocks - 1 - i / j->nh, i % j->nh);
}

/* ---- the keys path (AVX-512, step C2): decode and short pieces ----------
 *
 * A call with fewer than 16 queries (a decode step) computes each (query,
 * head) pair as attend() does, in three runs on the pool, so that the keys
 * and values of a KV head are read once for all its query heads:
 *
 *   scores   tasks of 256 keys of one KV head. 16 keys sit in the lanes of a
 *            register: from 16 key rows transposed in registers (16 keys ×
 *            16 dimensions at a time), lane jj accumulates the score of key
 *            jj over i, in order of i, for every query and head of the
 *            group; the scaled scores go to sc [pair][key].
 *   softmax  one task per pair: the largest score of the keys it sees (the
 *            maximum of a set does not depend on the order it is taken in,
 *            except for the sign of a zero, which s − max and exp do not
 *            see), e = exp(s − max) in place (16 at a time, ops_expf16), and
 *            sum += e key by key in a scalar chain, as attend() sums.
 *   values   tasks of one KV head and 16 value dimensions: for every key in
 *            order, 16 values times each pair's e, added to the pair's 16
 *            accumulators (acc += e · v, as attend()); then acc / sum. */
enum { KEYS_CHUNK = 256, KEYS_MAX_PAIRS = 64 };

/* Pair p = t · nh + h: query t, head h. */
__attribute__((target("avx512f")))
static void keys_scores_task(void *ctx, int32_t task, int32_t n)
{
    (void)n;
    const job *j = ctx;
    const int64_t nh = j->nh, nkv = j->nkv, d = j->d, T = j->T, G = nh / nkv;
    const int64_t chunks = (j->S + KEYS_CHUNK - 1) / KEYS_CHUNK;
    const int64_t kh = task / chunks, c0 = (task % chunks) * KEYS_CHUNK;
    const int64_t last_max = j->S - 1;   /* the last query sees every key */
    const int64_t c1 = c0 + KEYS_CHUNK - 1 < last_max ? c0 + KEYS_CHUNK - 1 : last_max;
    const __m512 scale = _mm512_set1_ps(j->scale);
    for (int64_t key0 = c0; key0 <= c1; key0 += KTILE) {
        __m512 acc[KEYS_MAX_PAIRS];
        for (int64_t p = 0; p < T * G; p++)
            acc[p] = _mm512_setzero_ps();
        for (int64_t i0 = 0; i0 < d; i0 += 16) {
            __m512 r[16];
            for (int jj = 0; jj < 16; jj++)
                r[jj] = key0 + jj <= last_max ? ops_load16(j->k, ((key0 + jj) * nkv + kh) * d + i0)
                                              : _mm512_setzero_ps();
            ops_transpose16(r);
            for (int64_t t = 0; t < T; t++)
                for (int64_t g = 0; g < G; g++) {
                    const float *q = j->qf + ((t * nh + kh * G + g) * d + i0);
                    __m512 s = acc[t * G + g];
#pragma GCC unroll 16
                    for (int ii = 0; ii < 16; ii++)
                        s = _mm512_add_ps(s, _mm512_mul_ps(_mm512_set1_ps(q[ii]), r[ii]));
                    acc[t * G + g] = s;
                }
        }
        for (int64_t t = 0; t < T; t++)
            for (int64_t g = 0; g < G; g++)
                _mm512_store_ps(j->sb + (t * nh + kh * G + g) * j->sb_n + key0, _mm512_mul_ps(acc[t * G + g], scale));
    }
}

__attribute__((target("avx512f")))
static void keys_softmax_task(void *ctx, int32_t pair, int32_t n)
{
    (void)n;
    const job *j = ctx;
    const int64_t t = pair / j->nh, last = j->S - j->T + t;
    float *sc = j->sb + pair * j->sb_n;
    __m512 maxv = _mm512_set1_ps(-INFINITY);
    for (int64_t key0 = 0; key0 <= last; key0 += KTILE) {
        const __mmask16 valid = last - key0 >= 15 ? 0xffffu : (__mmask16)((1u << (last - key0 + 1)) - 1u);
        const __m512 sv = _mm512_load_ps(sc + key0);
        maxv = _mm512_mask_mov_ps(maxv, _mm512_mask_cmp_ps_mask(valid, sv, maxv, _CMP_GT_OQ), sv);
    }
    const __m512 maxb = _mm512_set1_ps(_mm512_reduce_max_ps(maxv));
    float sum = 0.0f;
    for (int64_t key0 = 0; key0 <= last; key0 += KTILE) {
        const int64_t m = last - key0 + 1 < KTILE ? last - key0 + 1 : KTILE;
        const __mmask16 valid = m == KTILE ? 0xffffu : (__mmask16)((1u << m) - 1u);
        _mm512_store_ps(sc + key0, ops_expf16(_mm512_maskz_sub_ps(valid, _mm512_load_ps(sc + key0), maxb)));
        for (int64_t jj = 0; jj < m; jj++)
            sum += sc[key0 + jj];
    }
    j->sums[pair] = sum;
}

__attribute__((target("avx512f")))
static void keys_values_task(void *ctx, int32_t task, int32_t n)
{
    (void)n;
    const job *j = ctx;
    const int64_t nh = j->nh, nkv = j->nkv, dv = j->dv, T = j->T, G = nh / nkv;
    const int64_t blocks = dv / 16, kh = task / blocks, i0 = (task % blocks) * 16;
    __m512 acc[KEYS_MAX_PAIRS];
    for (int64_t p = 0; p < T * G; p++)
        acc[p] = _mm512_setzero_ps();
    for (int64_t key = 0; key < j->S; key++) {
        const __m512 vv = ops_load16(j->v, (key * nkv + kh) * dv + i0);
        for (int64_t t = 0; t < T; t++) {
            if (key > j->S - T + t)   /* query t does not see this key */
                continue;
            for (int64_t g = 0; g < G; g++) {
                const int64_t pair = t * nh + kh * G + g;
                const __m512 ev = _mm512_set1_ps(j->sb[pair * j->sb_n + key]);
                acc[t * G + g] = _mm512_add_ps(acc[t * G + g], _mm512_mul_ps(ev, vv));
            }
        }
    }
    for (int64_t t = 0; t < T; t++)
        for (int64_t g = 0; g < G; g++) {
            const int64_t pair = t * nh + kh * G + g;
            ops_store16(j->out, pair * dv + i0, _mm512_div_ps(acc[t * G + g], _mm512_set1_ps(j->sums[pair])));
        }
}

/* The keys path, if it applies: true when it ran. */
/* -- the keys path in the pairs order (step C4) --
 *
 * The same three runs. Scores: 16 keys in the lanes, from 16 key rows ×
 * 16 pairs of dimensions transposed in registers, one VDPBF16PS per pair
 * with the query's pair broadcast. Softmax: as above, then e = 0 past the
 * query's last key and up to the end of the last pair, and each pair of e
 * rounded to bf16 and packed into 32 bits, in place. Values: per KV head and
 * 16 dimensions, one VDPBF16PS per pair of keys, the two keys' values
 * interleaved into pairs. */
__attribute__((target("avx512f,avx512bf16")))
static void keys_scores_pairs_task(void *ctx, int32_t task, int32_t n)
{
    (void)n;
    const job *j = ctx;
    const int64_t nh = j->nh, nkv = j->nkv, d = j->d, T = j->T, G = nh / nkv;
    const int64_t chunks = (j->S + KEYS_CHUNK - 1) / KEYS_CHUNK;
    const int64_t kh = task / chunks, c0 = (task % chunks) * KEYS_CHUNK;
    const int64_t last_max = j->S - 1;
    const int64_t c1 = c0 + KEYS_CHUNK - 1 < last_max ? c0 + KEYS_CHUNK - 1 : last_max;
    const uint16_t *kb = j->k->data, *qb = j->q->data;
    const __m512 scale = _mm512_set1_ps(j->scale);
    for (int64_t key0 = c0; key0 <= c1; key0 += KTILE) {
        __m512 acc[KEYS_MAX_PAIRS];
        for (int64_t p = 0; p < T * G; p++)
            acc[p] = _mm512_setzero_ps();
        for (int64_t i0 = 0; i0 < d; i0 += 32) {   /* 16 pairs of dimensions */
            __m512 r[16];
            for (int jj = 0; jj < 16; jj++)
                r[jj] = key0 + jj <= last_max ? _mm512_loadu_ps((const float *)(kb + ((key0 + jj) * nkv + kh) * d + i0))
                                              : _mm512_setzero_ps();
            ops_transpose16(r);   /* r[pp]: pair pp of the 16 keys */
            for (int64_t t = 0; t < T; t++)
                for (int64_t g = 0; g < G; g++) {
                    const uint16_t *q = qb + (t * nh + kh * G + g) * d + i0;
                    __m512 s = acc[t * G + g];
#pragma GCC unroll 16
                    for (int pp = 0; pp < 16; pp++) {
                        uint32_t qq;
                        memcpy(&qq, q + 2 * pp, sizeof qq);
                        s = _mm512_dpbf16_ps(s, (__m512bh)r[pp], (__m512bh)_mm512_set1_epi32((int)qq));
                    }
                    acc[t * G + g] = s;
                }
        }
        for (int64_t t = 0; t < T; t++)
            for (int64_t g = 0; g < G; g++)
                _mm512_store_ps(j->sb + (t * nh + kh * G + g) * j->sb_n + key0, _mm512_mul_ps(acc[t * G + g], scale));
    }
}

/* After keys_softmax_task: e = 0 past the last key, then the pairs of e. */
static void keys_pairs_task(void *ctx, int32_t pair, int32_t n)
{
    (void)n;
    const job *j = ctx;
    const int64_t t = pair / j->nh, last = j->S - j->T + t;
    float *sc = j->sb + pair * j->sb_n;
    for (int64_t key = last + 1; key < 2 * j->S2; key++)
        sc[key] = 0.0f;
    for (int64_t m = 0; m < j->S2; m++) {
        const uint32_t w = (uint32_t)ath_f32_to_bf16(sc[2 * m]) | (uint32_t)ath_f32_to_bf16(sc[2 * m + 1]) << 16;
        memcpy(sc + m, &w, sizeof w);   /* m <= 2m: read before written */
    }
}

__attribute__((target("avx512f,avx512bf16")))
static void keys_values_pairs_task(void *ctx, int32_t task, int32_t n)
{
    (void)n;
    const job *j = ctx;
    const int64_t nh = j->nh, nkv = j->nkv, dv = j->dv, T = j->T, G = nh / nkv, S = j->S;
    const int64_t blocks = dv / 16, kh = task / blocks, i0 = (task % blocks) * 16;
    const uint16_t *vb = j->v->data;
    __m512 acc[KEYS_MAX_PAIRS];
    for (int64_t p = 0; p < T * G; p++)
        acc[p] = _mm512_setzero_ps();
    for (int64_t m = 0; m < j->S2; m++) {
        const __m512i lo = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(vb + (2 * m * nkv + kh) * dv + i0)));
        const __m512i hi = 2 * m + 1 < S ? _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                               (const __m256i *)(vb + ((2 * m + 1) * nkv + kh) * dv + i0))), 16)
                                         : _mm512_setzero_si512();
        const __m512bh vv = (__m512bh)_mm512_or_si512(lo, hi);
        for (int64_t t = 0; t < T; t++)
            for (int64_t g = 0; g < G; g++) {
                const int64_t pair = t * nh + kh * G + g;
                uint32_t e2;
                memcpy(&e2, j->sb + pair * j->sb_n + m, sizeof e2);
                acc[t * G + g] = _mm512_dpbf16_ps(acc[t * G + g], vv, (__m512bh)_mm512_set1_epi32((int)e2));
            }
    }
    for (int64_t t = 0; t < T; t++)
        for (int64_t g = 0; g < G; g++) {
            const int64_t pair = t * nh + kh * G + g;
            ops_store16(j->out, pair * dv + i0, _mm512_div_ps(acc[t * G + g], _mm512_set1_ps(j->sums[pair])));
        }
}

static bool run_keys(job *j, ath_pool *pool, ath_arena *scratch)
{
    if (j->pairs && (j->d % 32 || !ops_avx512_bf16()))
        return false;
    if (!scratch || j->T >= QBLOCK || j->T * (j->nh / j->nkv) > KEYS_MAX_PAIRS || j->d % 16 || j->dv % 16 ||
        !ops_avx512())
        return false;
    const int64_t pairs = j->T * j->nh;
    j->sb_n = (j->S + KTILE - 1) / KTILE * KTILE;
    j->sb = ath_arena_alloc(scratch, (size_t)(pairs * j->sb_n) * sizeof(float), 64);
    j->sums = ath_arena_alloc(scratch, (size_t)pairs * sizeof(float), 64);
    if (!j->sb || !j->sums)
        return false;
    const int64_t chunks = (j->S + KEYS_CHUNK - 1) / KEYS_CHUNK;
    if (j->pairs) {   /* step C4 */
        ath_pool_run(pool, (int32_t)(j->nkv * chunks), keys_scores_pairs_task, j);
        ath_pool_run(pool, (int32_t)pairs, keys_softmax_task, j);
        ath_pool_run(pool, (int32_t)pairs, keys_pairs_task, j);
        ath_pool_run(pool, (int32_t)(j->nkv * (j->dv / 16)), keys_values_pairs_task, j);
        return true;
    }
    j->qf = ath_arena_alloc(scratch, (size_t)(pairs * j->d) * sizeof(float), 64);
    if (!j->qf)
        return false;
    for (int64_t i = 0; i < pairs * j->d; i++)
        j->qf[i] = ld(j->q, i);
    ath_pool_run(pool, (int32_t)(j->nkv * chunks), keys_scores_task, j);
    ath_pool_run(pool, (int32_t)pairs, keys_softmax_task, j);
    ath_pool_run(pool, (int32_t)(j->nkv * (j->dv / 16)), keys_values_task, j);
    return true;
}

/* The tiles path, if it applies: true when it ran. */
static bool run_tiles(job *j, ath_pool *pool, ath_arena *scratch)
{
    if (!scratch || j->T < QBLOCK || j->d > TILES_MAX_D || j->dv > TILES_MAX_DV || j->dv % 16 ||
        !ops_avx512())
        return false;
    const int64_t ktiles = (j->S + KTILE - 1) / KTILE;
    if (j->pairs) {   /* step C4 */
        if (!ops_avx512_bf16())
            return false;
        const int64_t units = j->nkv * ktiles, threads = ath_pool_threads(pool);
        j->kp = ath_arena_alloc(scratch, (size_t)(j->nkv * ktiles * j->dp * KTILE) * 4, 64);
        j->vp = ath_arena_alloc(scratch, (size_t)(j->nkv * j->S2 * j->dv) * 4, 64);
        j->sb_n = ktiles * KTILE * QBLOCK;
        j->sb = ath_arena_alloc(scratch, (size_t)(threads * j->sb_n) * sizeof(float), 64);
        if (!j->kp || !j->vp || !j->sb)
            return false;
        ath_pool_run(pool, (int32_t)(units < threads * 4 ? units : threads * 4), pack_kv_pairs_task, j);
        ath_pool_run(pool, (int32_t)(j->blocks * j->nh), tiles_pairs_task, j);
        return true;
    }
    j->kt = ath_arena_alloc(scratch, (size_t)(j->nkv * ktiles * j->d * KTILE) * sizeof(float), 64);
    j->v32 = ath_arena_alloc(scratch, (size_t)(j->nkv * j->S * j->dv) * sizeof(float), 64);
    const int64_t units = j->nkv * ktiles, threads = ath_pool_threads(pool);
    j->sb_n = ktiles * KTILE * QBLOCK;
    j->sb = ath_arena_alloc(scratch, (size_t)(threads * j->sb_n) * sizeof(float), 64);
    if (!j->kt || !j->v32 || !j->sb)
        return false;
    ath_pool_run(pool, (int32_t)(units < threads * 4 ? units : threads * 4), pack_kv_task, j);
    ath_pool_run(pool, (int32_t)(j->blocks * j->nh), tiles_task, j);
    return true;
}
#endif

ath_status ath_attn_fast(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v, float scale,
                         ath_tensor *out, ath_pool *pool, ath_arena *scratch)
{
    job j;
    ATH_CHECK(check(q, k, v, scale, out, &j));
    j.blocks = (j.T + QBLOCK - 1) / QBLOCK;
    if (j.T == 0 || j.nh == 0)
        return ATH_OK;
    /* keys seen by all T queries: T (S − T) + T (T + 1) / 2 */
    const double keys = (double)j.T * (double)(j.S - j.T) + 0.5 * (double)j.T * (double)(j.T + 1);
    if (keys * (double)j.nh * (double)(2 * j.d + j.dv) < MIN_WORK_PER_RUN)
        pool = NULL;
#ifdef HAVE_TILES
    if (scratch) {
        const ath_arena_pos mark = ath_arena_mark(scratch);
        const bool ran = run_tiles(&j, pool, scratch) || run_keys(&j, pool, scratch);
        ath_arena_reset(scratch, mark);
        if (ran)
            return ATH_OK;
    }
#else
    (void)scratch;
#endif
    ath_pool_run(pool, (int32_t)(j.blocks * j.nh), task, &j);
    return ATH_OK;
}
