/* index.c: the indexer of Qwen4's sparse attention (step 16). See ops.h,
 * ath_index_topk_ref, and the contract (docs/contract/qwen4-35b-a3b.md,
 * Sparse attention): a query past the budget attends to the tokens of the
 * groups whose compressed keys score best, and to its unfinished group.
 * The reference is the cpu-only line's (step C9).
 */
#include "ops/check.h"
#include "ops/launch.h"
#include "ops/ops.h"

#include <math.h>
#include <string.h>

/* The k-th largest of v[0 … n) (k from 1), reordering v: quickselect with a
 * middle pivot, linear on average. */
static float kth_largest(float *v, int64_t n, int64_t k)
{
    int64_t lo = 0, hi = n - 1, want = k - 1;   /* index in descending order */
    while (lo < hi) {
        const float pivot = v[lo + (hi - lo) / 2];
        int64_t i = lo, j = hi;
        while (i <= j) {
            while (v[i] > pivot)
                i++;
            while (v[j] < pivot)
                j--;
            if (i <= j) {
                const float t = v[i];
                v[i++] = v[j];
                v[j--] = t;
            }
        }
        if (want <= j)
            hi = j;
        else if (want >= i)
            lo = i;
        else
            return v[want];
    }
    return v[want];
}

ath_status ath_index_topk_ref(const ath_tensor *q, const ath_tensor *w, const ath_tensor *k, int64_t n_groups, int64_t budget,
                              int32_t *out, int64_t *n_out, float *scores)
{
    static const char op[] = "index_topk";
    ATH_CHECK(ops_float(q, op, "q"));
    ATH_CHECK(ops_float(k, op, "k"));
    if (w) {
        ATH_CHECK(ops_float(w, op, "w"));
        ATH_CHECK(OPS_PLACE(op, OPS_HOST, w));
        if (w->ndim != 1 || w->shape[0] != q->shape[0])
            return ops_fail(ATH_ERR_INVALID_ARG, op, "w must be [heads]");
    }
    if (q->ndim != 2 || k->ndim != 2 || q->shape[1] != k->shape[1] || n_groups < 0 || n_groups > k->shape[0] ||
        budget < 1 || !out || !n_out || !scores)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "q [heads, D], k [groups, D], n_groups ≤ groups, out and scores");
    ATH_CHECK(OPS_PLACE(op, OPS_HOST, q, k));
    const int64_t H = q->shape[0], D = q->shape[1];
    const float root = sqrtf((float)D);
    for (int64_t g = 0; g < n_groups; g++) {   /* Σ over heads of relu(q_h · k_g), fp32, / √D */
        float s = 0.0f;
        for (int64_t h = 0; h < H; h++) {
            float d = 0.0f;
            for (int64_t i = 0; i < D; i++)
                d += ld(q, h * D + i) * ld(k, g * D + i);
            const float r = d > 0.0f ? d : 0.0f;
            s += w ? ld(w, h) * r : r;
        }
        scores[g] = s / root;
    }
    int64_t m = 0;
    if (n_groups <= budget) {
        for (int64_t g = 0; g < n_groups; g++)
            out[m++] = (int32_t)g;
    } else {
        /* every group above the budget-th largest score, then the ones equal
         * to it in order of ids until the budget */
        float *work = scores + n_groups;
        memcpy(work, scores, (size_t)n_groups * sizeof *work);
        const float th = kth_largest(work, n_groups, budget);
        int64_t above = 0;
        for (int64_t g = 0; g < n_groups; g++)
            above += scores[g] > th;
        int64_t equal = budget - above;
        for (int64_t g = 0; g < n_groups; g++)
            if (scores[g] > th || (scores[g] == th && equal-- > 0))
                out[m++] = (int32_t)g;
    }
    *n_out = m;
    return ATH_OK;
}

/* ---- the keys of every query (step 17) -------------------------------------------- */

static const char sop[] = "index_select";

static ath_status select_args(const ath_tensor *q, const ath_tensor *w, const ath_tensor *comp, const ath_tensor *pos, int64_t ratio,
                              int64_t budget, const ath_tensor *idx, const ath_tensor *last, ops_where where)
{
    ATH_CHECK(ops_float(q, sop, "q"));
    ATH_CHECK(ops_float(comp, sop, "comp"));
    ATH_CHECK(ops_tensor(pos, ATH_DTYPE_I32, sop, "pos"));
    ATH_CHECK(ops_tensor(idx, ATH_DTYPE_I32, sop, "idx"));
    ATH_CHECK(ops_tensor(last, ATH_DTYPE_I32, sop, "last"));
    if (w) {
        ATH_CHECK(ops_float(w, sop, "w"));
        ATH_CHECK(OPS_PLACE(sop, where, w));
        if (q->ndim != 3 || w->ndim != 2 || w->shape[0] != q->shape[0] || w->shape[1] != q->shape[1])
            return ops_fail(ATH_ERR_INVALID_ARG, sop, "w must be [T, heads]");
    }
    if (q->ndim != 3 || comp->ndim != 2 || pos->ndim != 1 || idx->ndim != 2 || last->ndim != 1 || ratio < 1 ||
        budget < 1 || q->shape[2] != comp->shape[1] || pos->shape[0] != q->shape[0] ||
        idx->shape[0] != q->shape[0] || last->shape[0] != q->shape[0] || idx->shape[1] < budget * ratio + ratio - 1)
        return ops_fail(ATH_ERR_INVALID_ARG, sop,
                        "q [T, heads, D], comp [groups, D], pos and last [T], idx [T, >= budget·ratio + ratio − 1]");
    ATH_CHECK(OPS_PLACE(sop, where, q, comp, pos, idx, last));
    for (int64_t t = 0; where == OPS_HOST && t < q->shape[0]; t++) {
        const int64_t p = ((const int32_t *)pos->data)[t];
        if (p < 0 || (p + 1) / ratio > comp->shape[0])
            return ops_fail(ATH_ERR_RANGE, sop, "position %lld: more complete groups than the %lld of comp",
                            (long long)p, (long long)comp->shape[0]);
    }
    return ATH_OK;
}

ath_status ath_index_select_ref(const ath_tensor *q, const ath_tensor *w, const ath_tensor *comp,
                                const ath_tensor *pos, int64_t ratio, int64_t budget, ath_arena *host, ath_tensor *idx, ath_tensor *last)
{
    ATH_CHECK(select_args(q, w, comp, pos, ratio, budget, idx, last, OPS_HOST));
    if (!host)
        return ops_fail(ATH_ERR_INVALID_ARG, sop, "no scratch arena");
    const int64_t T = q->shape[0], rs = idx->shape[1];
    for (int64_t t = 0; t < T; t++) {
        const int64_t p = ((const int32_t *)pos->data)[t], cg = (p + 1) / ratio;
        const ath_arena_pos mark = ath_arena_mark(host);
        int32_t *groups = ath_arena_alloc(host, (size_t)(budget + 1) * sizeof *groups, 64);
        float *scores = ath_arena_alloc(host, (size_t)(2 * cg + 1) * sizeof *scores, 64);
        if (!groups || !scores)
            return ATH_ERR_NOMEM;
        ath_tensor qt, qh, wt, wh;
        ATH_CHECK(ath_tensor_slice(q, 0, t, 1, &qt));
        ATH_CHECK(ath_tensor_init(&qh, q->dtype, 2, (int64_t[]){q->shape[1], q->shape[2]}, qt.data, q->tier));
        int64_t ng = 0;
        if (w) {
            ATH_CHECK(ath_tensor_slice(w, 0, t, 1, &wt));
            ATH_CHECK(ath_tensor_init(&wh, w->dtype, 1, (int64_t[]){w->shape[1]}, wt.data, w->tier));
        }
        ATH_CHECK(ath_index_topk_ref(&qh, w ? &wh : NULL, comp, cg, budget, groups, &ng, scores));
        int32_t *out = (int32_t *)idx->data + t * rs;
        int64_t n = 0;
        for (int64_t g = 0; g < ng; g++)
            for (int64_t r = 0; r < ratio; r++)
                out[n++] = (int32_t)(groups[g] * ratio + r);
        for (int64_t j = cg * ratio; j <= p; j++)   /* the unfinished group up to the query */
            out[n++] = (int32_t)j;
        ((int32_t *)last->data)[t] = (int32_t)(n - 1);
        ath_arena_reset(host, mark);
    }
    return ATH_OK;
}

ath_status ath_index_select_gpu(const ath_device *d, const ath_tensor *q, const ath_tensor *w,
                                const ath_tensor *comp, const ath_tensor *pos, int64_t ratio, int64_t budget, ath_dev_arena *scratch,
                                ath_tensor *idx, ath_tensor *last)
{
    ATH_CHECK(select_args(q, w, comp, pos, ratio, budget, idx, last, OPS_GPU));
    const int64_t T = q->shape[0], groups = comp->shape[0];
    if (q->shape[1] > ATH_IX_MAX_HEADS || q->shape[2] > ATH_IX_MAX_D)
        return ops_fail(ATH_ERR_UNSUPPORTED, sop, "%lld heads of %lld on the GPU: at most %d of %d",
                        (long long)q->shape[1], (long long)q->shape[2], ATH_IX_MAX_HEADS, ATH_IX_MAX_D);
    if (!scratch)
        return ops_fail(ATH_ERR_INVALID_ARG, sop, "no scratch arena");
    if (T == 0)
        return ATH_OK;
    /* the scores of up to 32 MiB at once: pieces of queries */
    int64_t n = groups > 0 ? (int64_t)(((size_t)32 << 20) / ((size_t)groups * sizeof(float))) : T;
    n = n < 1 ? 1 : n > T ? T : n;
    const ath_dev_arena_pos mark = ath_dev_arena_mark(scratch);
    float *scores = ath_dev_arena_alloc(scratch, (size_t)(n * (groups > 0 ? groups : 1)) * sizeof(float), 0);
    if (!scores)
        return ATH_ERR_NOMEM;
    ath_status st = ATH_OK;
    for (int64_t t0 = 0; t0 < T && st == ATH_OK; t0 += n)
        st = ath_index_select_launch(d, q, w, comp, pos, ratio, budget, t0, T - t0 < n ? T - t0 : n, scores, idx, last);
    ath_dev_arena_reset(scratch, mark);   /* the next work on the stream comes after the kernels */
    return st;
}

/* ---- the compressed keys ------------------------------------------------------------ */

static const char cop[] = "ix_compress";

static ath_status compress_args(const ath_tensor *keys, const ath_tensor *pos, int64_t ratio, const ath_tensor *w,
                                int32_t rope_dim, float theta, const ath_tensor *comp, ops_where where)
{
    ATH_CHECK(ops_float(keys, cop, "keys"));
    ATH_CHECK(ops_tensor(pos, ATH_DTYPE_I32, cop, "pos"));
    ATH_CHECK(ops_float(w, cop, "w"));
    ATH_CHECK(ops_float(comp, cop, "comp"));
    if (keys->ndim != 2 || comp->ndim != 2 || pos->ndim != 1 || w->ndim != 1 || ratio < 1 ||
        comp->shape[1] != keys->shape[1] || w->shape[0] != keys->shape[1] || comp->dtype != keys->dtype ||
        comp->shape[0] < keys->shape[0] / ratio)
        return ops_fail(ATH_ERR_INVALID_ARG, cop, "keys [cap, D], pos [T], w [D], comp [>= cap / ratio, D] like keys");
    const int64_t D = keys->shape[1];
    if (rope_dim <= 0 || rope_dim % 2 || rope_dim > D || !(theta > 0.0f) || D > ATH_IX_MAX_D)
        return ops_fail(ATH_ERR_INVALID_ARG, cop, "rope_dim %d even in (0, %lld], D <= %d", rope_dim, (long long)D,
                        ATH_IX_MAX_D);
    return OPS_PLACE(cop, where, keys, pos, w, comp);
}

/* The frequencies of rope.c (the reference's expression). */
static float ix_freq(int32_t i, int32_t rope_dim, float theta)
{
    return 1.0f / powf(theta, (float)(2 * i) / (float)rope_dim);
}

ath_status ath_ix_compress_ref(const ath_tensor *keys, const ath_tensor *pos, int64_t ratio, const ath_tensor *w,
                               float w_offset, float eps, int32_t rope_dim, float theta, int32_t rope_off,
                               ath_tensor *comp)
{
    ATH_CHECK(compress_args(keys, pos, ratio, w, rope_dim, theta, comp, OPS_HOST));
    const int64_t T = pos->shape[0], D = keys->shape[1], cap = keys->shape[0];
    const ath_dtype dt = keys->dtype;
    const int32_t half = rope_dim / 2, *p = pos->data;
    float m[ATH_IX_MAX_D], n[ATH_IX_MAX_D];
    for (int64_t t = 0; t < T; t++) {
        if ((p[t] + 1) % ratio)
            continue;                                  /* not the last token of its group */
        const int64_t g = (p[t] + 1) / ratio - 1;
        if ((g + 1) * ratio > cap)
            return ops_fail(ATH_ERR_RANGE, cop, "position %d past the cache", p[t]);
        float ss = 0.0f;
        for (int64_t i = 0; i < D; i++) {
            float s = 0.0f;
            for (int64_t r = 0; r < ratio; r++)
                s += ld(keys, (g * ratio + r) * D + i);
            m[i] = ath_round_to(dt, s / (float)ratio);
            ss += m[i] * m[i];
        }
        const float inv = 1.0f / sqrtf(ss / (float)D + eps);
        for (int64_t i = 0; i < D; i++)
            n[i] = ath_round_to(dt, m[i] * inv * (w_offset + ld(w, i)));
        const float gp = (float)(g * ratio + rope_off);
        for (int32_t i = 0; i < half; i++) {
            const float angle = gp * ix_freq(i, rope_dim, theta);
            const float c = ath_round_to(dt, cosf(angle)), s = ath_round_to(dt, sinf(angle));
            st(comp, g * D + i, n[i] * c - n[i + half] * s);
            st(comp, g * D + i + half, n[i + half] * c + n[i] * s);
        }
        for (int64_t i = rope_dim; i < D; i++)
            st(comp, g * D + i, n[i]);
    }
    return ATH_OK;
}

ath_status ath_ix_compress_gpu(const ath_device *d, const ath_tensor *keys, const ath_tensor *pos, int64_t ratio,
                               const ath_tensor *w, float w_offset, float eps, int32_t rope_dim, float theta,
                               int32_t rope_off, ath_tensor *comp)
{
    ATH_CHECK(compress_args(keys, pos, ratio, w, rope_dim, theta, comp, OPS_GPU));
    float f[ATH_IX_MAX_D / 2];
    for (int32_t i = 0; i < rope_dim / 2; i++)
        f[i] = ix_freq(i, rope_dim, theta);
    return ath_ix_compress_launch(d, keys, pos, ratio, w, w_offset, eps, rope_dim, f, rope_off, comp);
}
