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
 * Every (query, head) pair reads only its query and the keys and values of
 * its group, and writes only its own output row, so the pairs are
 * independent. ath_attn_fast hands them to the threads of a pool; both
 * versions compute a pair with the same function, attend(), so their
 * results are the same bits whatever the number of threads.
 */
#include "ops/check.h"
#include "ops/ops.h"

#include <math.h>

static const char op[] = "attn";

typedef struct {
    const ath_tensor *q, *k, *v, *out;
    float             scale;
    int64_t           T, S, nh, nkv, d, dv;
    int64_t           blocks;   /* ath_attn_fast: ceil(T / QBLOCK) */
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
               .T = T, .S = S, .nh = nh, .nkv = nkv, .d = d, .dv = dv};
    return ATH_OK;
}

/* Query t, head h: out[t, h, :]. */
static void attend(const job *j, int64_t t, int64_t h)
{
    const ath_tensor *q = j->q, *k = j->k, *v = j->v, *out = j->out;
    const int64_t nh = j->nh, nkv = j->nkv, d = j->d, dv = j->dv;
    const int64_t last = j->S - j->T + t;               /* last key this query sees */
    const int64_t kh = h / (nh / nkv);
    const int64_t qb = (t * nh + h) * d;
    float acc[ATH_ATTN_MAX_DV];
    float max = -INFINITY;
    for (int64_t key = 0; key <= last; key++) {
        float s = 0.0f;
        for (int64_t i = 0; i < d; i++)
            s += ld(q, qb + i) * ld(k, (key * nkv + kh) * d + i);
        s *= j->scale;
        if (s > max)
            max = s;
    }
    float sum = 0.0f;
    for (int64_t i = 0; i < dv; i++)
        acc[i] = 0.0f;
    for (int64_t key = 0; key <= last; key++) {
        float s = 0.0f;
        for (int64_t i = 0; i < d; i++)
            s += ld(q, qb + i) * ld(k, (key * nkv + kh) * d + i);
        float e = expf(s * j->scale - max);
        sum += e;
        for (int64_t i = 0; i < dv; i++)
            acc[i] += e * ld(v, (key * nkv + kh) * dv + i);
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

ath_status ath_attn_fast(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v, float scale,
                         ath_tensor *out, ath_pool *pool)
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
    ath_pool_run(pool, (int32_t)(j.blocks * j.nh), task, &j);
    return ATH_OK;
}
