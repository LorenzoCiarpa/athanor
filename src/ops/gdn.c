/* gdn.c: Gated DeltaNet gates and the gated delta rule, recurrent form. See ops.h.
 *
 * Each value head keeps a state S [dk, dv] that maps keys to values. Per token:
 * decay the whole state by α = exp(g); read what it predicts for the key,
 * u = Sᵀk; write the correction β (v − u) along k; read the output with the
 * query. Columns of S (one per value dimension) never interact, so the update
 * runs column by column and needs no scratch memory. This is the
 * token-by-token form (torch_recurrent_gated_delta_rule in the reference); the
 * chunked form used for prefill by the reference and, from step 10, by the GPU
 * computes the same recurrence (contract, Gated DeltaNet layer).
 *
 * Value heads never interact either: head h reads its own state and its
 * query/key head and writes its own outputs. So the loop runs head by head,
 * every token of a head before the next head, which keeps one head's state
 * in cache for the whole sequence; and ath_gdn_fast hands the heads to the
 * threads of a pool. Both versions compute a head with the same function,
 * run_head(), so their results are the same bits whatever the number of
 * threads.
 */
#include "ops/check.h"
#include "ops/ops.h"
#include "ops/simd.h"
#include "ops/par.h"

#include <math.h>
#include <string.h>

/* torch.nn.functional.softplus with beta 1 and threshold 20. */
static float softplus(float x)
{
    return x > 20.0f ? x : log1pf(ops_expf(x));
}

typedef struct {
    const ath_tensor *a, *b, *a_log, *dt_bias, *g, *beta;
} gates_job;

/* Tokens t0 .. t1 − 1 of the gates. */
static void gates_rows(const void *ctx, int64_t t0, int64_t t1)
{
    const gates_job *j = ctx;
    const int64_t nv = j->a->shape[1];
    for (int64_t t = t0; t < t1; t++)
        for (int64_t h = 0; h < nv; h++) {
            int64_t e = t * nv + h;
            st(j->g, e, -ops_expf(ld(j->a_log, h)) * softplus(ld(j->a, e) + ld(j->dt_bias, h)));
            st(j->beta, e, 1.0f / (1.0f + ops_expf(-ld(j->b, e))));
        }
}

static ath_status check_gates(const ath_tensor *a, const ath_tensor *b, const ath_tensor *a_log,
                              const ath_tensor *dt_bias, const ath_tensor *g, const ath_tensor *beta)
{
    static const char op[] = "gdn_gates";
    ATH_CHECK(ops_float(a, op, "a"));
    ATH_CHECK(ops_float(b, op, "b"));
    ATH_CHECK(ops_float(a_log, op, "a_log"));
    ATH_CHECK(ops_float(dt_bias, op, "dt_bias"));
    ATH_CHECK(ops_float(g, op, "g"));
    ATH_CHECK(ops_float(beta, op, "beta"));
    if (a->ndim != 2 || !ath_tensor_same_shape(a, b) || !ath_tensor_same_shape(a, g) ||
        !ath_tensor_same_shape(a, beta) || a_log->ndim != 1 || a_log->shape[0] != a->shape[1] ||
        !ath_tensor_same_shape(a_log, dt_bias))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "shapes must be a, b, g, beta [T, nv], a_log, dt_bias [nv]");
    return ATH_OK;
}

ath_status ath_gdn_gates_ref(const ath_tensor *a, const ath_tensor *b, const ath_tensor *a_log,
                             const ath_tensor *dt_bias, ath_tensor *g, ath_tensor *beta)
{
    ATH_CHECK(check_gates(a, b, a_log, dt_bias, g, beta));
    const gates_job j = {a, b, a_log, dt_bias, g, beta};
    gates_rows(&j, 0, a->shape[0]);
    return ATH_OK;
}

ath_status ath_gdn_gates_fast(const ath_tensor *a, const ath_tensor *b, const ath_tensor *a_log,
                              const ath_tensor *dt_bias, ath_tensor *g, ath_tensor *beta, ath_pool *pool)
{
    ATH_CHECK(check_gates(a, b, a_log, dt_bias, g, beta));
    const gates_job j = {a, b, a_log, dt_bias, g, beta};
    /* about 100 multiply-adds' worth per element: exp twice, log1p */
    ops_par_rows(pool, a->shape[0], (double)ath_tensor_numel(a) * 100.0, gates_rows, &j);
    return ATH_OK;
}

typedef struct {
    const ath_tensor *q, *k, *v, *g, *beta, *state, *out;
    float             q_scale;
    int64_t           T, nk, dk, nv, dv;
    float            *steps;   /* NULL, or [T − 1, nv, dk, dv]: the state after each token but the last */
} job;

static ath_status check(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v, const ath_tensor *g,
                        const ath_tensor *beta, float q_scale, const ath_tensor *state, const ath_tensor *out,
                        job *j)
{
    static const char op[] = "gdn";
    ATH_CHECK(ops_float(q, op, "q"));
    ATH_CHECK(ops_float(k, op, "k"));
    ATH_CHECK(ops_float(v, op, "v"));
    ATH_CHECK(ops_float(g, op, "g"));
    ATH_CHECK(ops_float(beta, op, "beta"));
    ATH_CHECK(ops_tensor(state, ATH_DTYPE_F32, op, "state"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (q->ndim != 3 || !ath_tensor_same_shape(q, k) || v->ndim != 3 || !ath_tensor_same_shape(v, out) ||
        g->ndim != 2 || !ath_tensor_same_shape(g, beta) || state->ndim != 3)
        return ops_fail(ATH_ERR_INVALID_ARG, op,
                        "shapes must be q, k [T, nk, dk], v, out [T, nv, dv], g, beta [T, nv], "
                        "state [nv, dk, dv]");
    const int64_t T = q->shape[0], nk = q->shape[1], dk = q->shape[2];
    const int64_t nv = v->shape[1], dv = v->shape[2];
    if (v->shape[0] != T || g->shape[0] != T || g->shape[1] != nv || state->shape[0] != nv ||
        state->shape[1] != dk || state->shape[2] != dv || nk <= 0 || nv % nk != 0)
        return ops_fail(ATH_ERR_INVALID_ARG, op,
                        "q, k [%lld, %lld, %lld] and v [%lld, %lld, %lld] need g, beta [T, nv], "
                        "state [nv, dk, dv], nv a multiple of nk",
                        (long long)T, (long long)nk, (long long)dk, (long long)v->shape[0],
                        (long long)nv, (long long)dv);
    *j = (job){.q = q, .k = k, .v = v, .g = g, .beta = beta, .state = state, .out = out,
               .q_scale = q_scale, .T = T, .nk = nk, .dk = dk, .nv = nv, .dv = dv};
    return ATH_OK;
}

/* Value head h over every token: its state, then out[:, h, :]. */
static void run_head(const job *j, int64_t h)
{
    const ath_tensor *q = j->q, *k = j->k, *v = j->v, *g = j->g, *beta = j->beta, *out = j->out;
    const int64_t nk = j->nk, dk = j->dk, nv = j->nv, dv = j->dv;
    const int64_t group = nv / nk;
    float *S = (float *)j->state->data + h * dk * dv;
    for (int64_t t = 0; t < j->T; t++) {
        const int64_t qk = (t * nk + h / group) * dk;   /* query/key head of value head h */
        const int64_t vb = (t * nv + h) * dv;
        const float alpha = ops_expf(ld(g, t * nv + h));
        const float b = ld(beta, t * nv + h);
        for (int64_t c = 0; c < dv; c++) {
            float u = 0.0f;
            for (int64_t i = 0; i < dk; i++) {
                S[i * dv + c] *= alpha;
                u += S[i * dv + c] * ld(k, qk + i);
            }
            float delta = (ld(v, vb + c) - u) * b;
            float o = 0.0f;
            for (int64_t i = 0; i < dk; i++) {
                S[i * dv + c] += ld(k, qk + i) * delta;
                o += S[i * dv + c] * (ld(q, qk + i) * j->q_scale);
            }
            st(out, vb + c, o);
        }
        if (j->steps && t + 1 < j->T)
            memcpy(j->steps + (t * nv + h) * dk * dv, S, sizeof(float) * (size_t)(dk * dv));
    }
}

ath_status ath_gdn_ref(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                       const ath_tensor *g, const ath_tensor *beta, float q_scale,
                       ath_tensor *state, ath_tensor *out)
{
    job j;
    ATH_CHECK(check(q, k, v, g, beta, q_scale, state, out, &j));
    for (int64_t h = 0; h < j.nv; h++)
        run_head(&j, h);
    return ATH_OK;
}

/* ---- ath_gdn_fast ------------------------------------------------------------
 *
 * Without AVX-512: one task per value head. The heads cost the same, so the
 * tasks are even; a head's tokens stay in order on one thread, as the
 * recurrence needs.
 *
 * With AVX-512 (step C2), and dv a multiple of 16: one task per value head
 * and group of columns of its state. Columns never interact, at any token,
 * so a group runs every token of the sequence on its own, with the
 * reference's arithmetic for each column (run_head) in the 16 lanes of a
 * register: the same operations in the same order, so the same bits.
 *
 * Prompts (step C4): a group is 4 blocks of 16 columns where dv allows,
 * copied for the call into a contiguous buffer of the task's own. Each
 * block's u and o are one chain of additions in order of i, as in the
 * reference, so one block alone waits on the latency of every addition; 4
 * blocks interleave 4 independent chains. In the state, the group's rows
 * are 256 bytes every dv · 4 bytes: they crowd a few sets of L1, and two
 * cores writing the two halves of the same rows slowed each other (a
 * 512-token prompt: 53 ms in C2's tasks of one block, 26 ms with 4 blocks
 * in place and the two halves of a head never at the same time, 100 ms
 * when they were). The private copy (32 KiB at dk = 128) removes both and
 * costs two passes over the group per call: 17 ms. Decode (fewer than 8
 * tokens) keeps C2's tasks of one block in place, where the copy would
 * double the state's traffic.
 */
/* Multiply-adds below which waking the pool costs more than it saves (the
 * threshold of ath_matmul_fast). */
#define MIN_WORK_PER_RUN 262144.0

static void task(void *ctx, int32_t h, int32_t n)
{
    (void)n;
    run_head(ctx, h);
}

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define HAVE_COLS 1

enum { COLS = 16, COLS_MAX_DK = 512, MAX_BLOCKS = 4, LOCAL_MAX_DK = 128, LOCAL_MIN_T = 8 };

/* Token t's k as fp32 into kf, and its q times the scale, rounded per
 * element as run_head rounds it, into qs. */
__attribute__((target("avx512f"), always_inline))
static inline void load_qk(const job *j, int64_t qk, float *kf, float *qs)
{
    const __m512 q_scale = _mm512_set1_ps(j->q_scale);
    int64_t i = 0;
    for (; i + 16 <= j->dk; i += 16) {
        _mm512_store_ps(kf + i, ops_load16(j->k, qk + i));
        _mm512_store_ps(qs + i, _mm512_mul_ps(ops_load16(j->q, qk + i), q_scale));
    }
    for (; i < j->dk; i++) {
        kf[i] = ld(j->k, qk + i);
        qs[i] = ld(j->q, qk + i) * j->q_scale;
    }
}

/* Columns c0 .. c0 + 16 nb − 1 of value head h over every token: run_head's
 * arithmetic, one column per lane, nb blocks of 16 at once; with local, on
 * a private copy of the group's rows, written back at the end.
 *
 * One pass over the rows per token (step C5). run_head makes two per token:
 * decay and prediction (S ·= α_t, u_t += S k_t), then update and output
 * (S += k_t δ_t, o_t += S q_t). Token t's second pass and token t + 1's
 * first walk the same rows in the same order of i, so they share one pass:
 * per row, S + k_t δ_t, its product with q_t into o_t, then its product
 * with α_{t+1} (the state token t + 1 starts from) and that times k_{t+1}
 * into u_{t+1}, and one store. The same operations per element in the same
 * order, so the same bits, with half the loads and stores. Token 0's first
 * pass runs alone, and the last token stores its state undecayed. */
__attribute__((target("avx512f"), always_inline))
static inline void run_cols(const job *j, int64_t h, int64_t c0, const int nb, const bool local)
{
    const ath_tensor *v = j->v, *g = j->g, *beta = j->beta, *out = j->out;
    const int64_t nk = j->nk, dk = j->dk, nv = j->nv, dv = j->dv, T = j->T;
    const int64_t group = nv / nk;
    float *const Sg = (float *)j->state->data + h * dk * dv + c0;
    _Alignas(64) float kbuf[2][COLS_MAX_DK], qs[COLS_MAX_DK];
    _Alignas(64) float Sl[LOCAL_MAX_DK * COLS * MAX_BLOCKS];   /* 32 KiB, used with local */
    const int64_t ls = local ? COLS * nb : dv;   /* row stride of S */
    float *const S = local ? Sl : Sg;
    if (local)
        for (int64_t r = 0; r < dk; r++)
            memcpy(Sl + r * ls, Sg + r * dv, sizeof(float) * (size_t)(COLS * nb));
    if (T < 1)
        return;
    __m512 u[MAX_BLOCKS];
    /* token 0's decay and prediction */
    {
        load_qk(j, (h / group) * dk, kbuf[0], qs);
        const __m512 alpha = _mm512_set1_ps(ops_expf(ld(g, h)));
        _Pragma("GCC unroll 4") for (int c = 0; c < nb; c++)
            u[c] = _mm512_setzero_ps();
        for (int64_t i = 0; i < dk; i++) {
            const __m512 ki = _mm512_set1_ps(kbuf[0][i]);
            float *row = S + i * ls;
            _Pragma("GCC unroll 4") for (int c = 0; c < nb; c++) {
                const __m512 si = _mm512_mul_ps(_mm512_loadu_ps(row + 16 * c), alpha);
                _mm512_storeu_ps(row + 16 * c, si);
                u[c] = _mm512_add_ps(u[c], _mm512_mul_ps(si, ki));
            }
        }
    }
    for (int64_t t = 0; t < T; t++) {
        const float *kf = kbuf[t & 1];
        float *kn = kbuf[(t + 1) & 1];
        const int64_t vb = (t * nv + h) * dv + c0;
        const __m512 b = _mm512_set1_ps(ld(beta, t * nv + h));
        __m512 delta[MAX_BLOCKS], o[MAX_BLOCKS];
        _Pragma("GCC unroll 4") for (int c = 0; c < nb; c++) {
            delta[c] = _mm512_mul_ps(_mm512_sub_ps(ops_load16(v, vb + 16 * c), u[c]), b);
            o[c] = _mm512_setzero_ps();
        }
        if (t + 1 < T) {   /* this token's update and output, the next one's decay and prediction */
            const int64_t qk = ((t + 1) * nk + h / group) * dk;
            const __m512 alpha = _mm512_set1_ps(ops_expf(ld(g, (t + 1) * nv + h)));
            _Alignas(64) float qn[COLS_MAX_DK];
            load_qk(j, qk, kn, qn);
            _Pragma("GCC unroll 4") for (int c = 0; c < nb; c++)
                u[c] = _mm512_setzero_ps();
            /* the state after token t, before t + 1's decay (step C7) */
            float *const keep = j->steps ? j->steps + (t * nv + h) * dk * dv + c0 : NULL;
            for (int64_t i = 0; i < dk; i++) {
                const __m512 ki = _mm512_set1_ps(kf[i]), qi = _mm512_set1_ps(qs[i]);
                const __m512 kni = _mm512_set1_ps(kn[i]);
                float *row = S + i * ls;
                _Pragma("GCC unroll 4") for (int c = 0; c < nb; c++) {
                    const __m512 si = _mm512_add_ps(_mm512_loadu_ps(row + 16 * c), _mm512_mul_ps(ki, delta[c]));
                    if (keep)
                        _mm512_storeu_ps(keep + i * dv + 16 * c, si);
                    o[c] = _mm512_add_ps(o[c], _mm512_mul_ps(si, qi));
                    const __m512 sn = _mm512_mul_ps(si, alpha);
                    _mm512_storeu_ps(row + 16 * c, sn);
                    u[c] = _mm512_add_ps(u[c], _mm512_mul_ps(sn, kni));
                }
            }
            memcpy(qs, qn, sizeof(float) * (size_t)dk);
        } else {   /* the last token: update and output only */
            for (int64_t i = 0; i < dk; i++) {
                const __m512 ki = _mm512_set1_ps(kf[i]), qi = _mm512_set1_ps(qs[i]);
                float *row = S + i * ls;
                _Pragma("GCC unroll 4") for (int c = 0; c < nb; c++) {
                    const __m512 si = _mm512_add_ps(_mm512_loadu_ps(row + 16 * c), _mm512_mul_ps(ki, delta[c]));
                    _mm512_storeu_ps(row + 16 * c, si);
                    o[c] = _mm512_add_ps(o[c], _mm512_mul_ps(si, qi));
                }
            }
        }
        _Pragma("GCC unroll 4") for (int c = 0; c < nb; c++)
            ops_store16(out, vb + 16 * c, o[c]);
    }
    if (local)
        for (int64_t r = 0; r < dk; r++)
            memcpy(Sg + r * dv, Sl + r * ls, sizeof(float) * (size_t)(COLS * nb));
}

/* Blocks of 16 columns per task: for a prompt 4 where dv allows (else 2,
 * else 1), on a private copy; for decode 1, in place. */
static int blocks_per_task(const job *j)
{
    if (j->T < LOCAL_MIN_T || j->dk > LOCAL_MAX_DK)
        return 1;
    return j->dv % (4 * COLS) == 0 ? 4 : j->dv % (2 * COLS) == 0 ? 2 : 1;
}

__attribute__((target("avx512f")))
static void cols_task(void *ctx, int32_t t, int32_t n)
{
    (void)n;
    const job *j = ctx;
    const int nb = blocks_per_task(j);
    const bool local = j->T >= LOCAL_MIN_T && j->dk <= LOCAL_MAX_DK;
    const int64_t groups = j->dv / (COLS * nb), h = t / groups, c0 = (t % groups) * COLS * nb;
    if (!local)
        run_cols(j, h, c0, 1, false);
    else if (nb == 4)
        run_cols(j, h, c0, 4, true);
    else if (nb == 2)
        run_cols(j, h, c0, 2, true);
    else
        run_cols(j, h, c0, 1, true);
}

#endif

ath_status ath_gdn_fast(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                        const ath_tensor *g, const ath_tensor *beta, float q_scale,
                        ath_tensor *state, ath_tensor *out, ath_pool *pool)
{
    return ath_gdn_steps_fast(q, k, v, g, beta, q_scale, state, out, NULL, pool);
}

ath_status ath_gdn_steps_fast(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                              const ath_tensor *g, const ath_tensor *beta, float q_scale,
                              ath_tensor *state, ath_tensor *out, ath_tensor *steps, ath_pool *pool)
{
    job j;
    ATH_CHECK(check(q, k, v, g, beta, q_scale, state, out, &j));
    if (steps && j.T > 1) {
        ATH_CHECK(ops_tensor(steps, ATH_DTYPE_F32, "gdn", "steps"));
        if (steps->ndim != 4 || steps->shape[0] != j.T - 1 || steps->shape[1] != j.nv || steps->shape[2] != j.dk ||
            steps->shape[3] != j.dv)
            return ops_fail(ATH_ERR_INVALID_ARG, "gdn", "steps must be [T - 1, nv, dk, dv]");
        j.steps = steps->data;
    }
    /* per token and head, about 4 dk dv multiply-adds */
    if ((double)j.T * (double)j.nv * 4.0 * (double)j.dk * (double)j.dv < MIN_WORK_PER_RUN)
        pool = NULL;
#ifdef HAVE_COLS
    if (j.dv % COLS == 0 && j.dk <= COLS_MAX_DK && ops_avx512()) {
        ath_pool_run(pool, (int32_t)(j.nv * (j.dv / (COLS * blocks_per_task(&j)))), cols_task, &j);
        return ATH_OK;
    }
#endif
    ath_pool_run(pool, (int32_t)j.nv, task, &j);
    return ATH_OK;
}
