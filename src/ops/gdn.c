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

#include <math.h>

/* torch.nn.functional.softplus with beta 1 and threshold 20. */
static float softplus(float x)
{
    return x > 20.0f ? x : log1pf(expf(x));
}

ath_status ath_gdn_gates_ref(const ath_tensor *a, const ath_tensor *b, const ath_tensor *a_log,
                             const ath_tensor *dt_bias, ath_tensor *g, ath_tensor *beta)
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

    const int64_t T = a->shape[0], nv = a->shape[1];
    for (int64_t t = 0; t < T; t++)
        for (int64_t h = 0; h < nv; h++) {
            int64_t e = t * nv + h;
            st(g, e, -expf(ld(a_log, h)) * softplus(ld(a, e) + ld(dt_bias, h)));
            st(beta, e, 1.0f / (1.0f + expf(-ld(b, e))));
        }
    return ATH_OK;
}

typedef struct {
    const ath_tensor *q, *k, *v, *g, *beta, *state, *out;
    float             q_scale;
    int64_t           T, nk, dk, nv, dv;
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
        const float alpha = expf(ld(g, t * nv + h));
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
 * and block of 16 columns of its state. Columns never interact, at any
 * token, so a block runs every token of the sequence on its own, with the
 * reference's arithmetic for each column (run_head) in the 16 lanes of a
 * register: the same operations in the same order, so the same bits. The
 * block's 16 columns of S (dk × 64 bytes) stay in L1 for the whole sequence.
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
#include <stdatomic.h>
#include <stdlib.h>
#define HAVE_COLS 1

enum { COLS = 16, COLS_MAX_DK = 512 };

/* Columns c0 .. c0 + 15 of value head h over every token: run_head's
 * arithmetic, one column per lane. */
__attribute__((target("avx512f")))
static void run_cols(const job *j, int64_t h, int64_t c0)
{
    const ath_tensor *q = j->q, *k = j->k, *v = j->v, *g = j->g, *beta = j->beta, *out = j->out;
    const int64_t nk = j->nk, dk = j->dk, nv = j->nv, dv = j->dv;
    const int64_t group = nv / nk;
    float *S = (float *)j->state->data + h * dk * dv + c0;
    float kf[COLS_MAX_DK], qs[COLS_MAX_DK];
    _Alignas(64) float buf[COLS];
    for (int64_t t = 0; t < j->T; t++) {
        const int64_t qk = (t * nk + h / group) * dk;
        const int64_t vb = (t * nv + h) * dv + c0;
        const __m512 alpha = _mm512_set1_ps(expf(ld(g, t * nv + h)));
        const __m512 b = _mm512_set1_ps(ld(beta, t * nv + h));
        for (int64_t i = 0; i < dk; i++) {
            kf[i] = ld(k, qk + i);
            qs[i] = ld(q, qk + i) * j->q_scale;
        }
        __m512 u = _mm512_setzero_ps();
        for (int64_t i = 0; i < dk; i++) {
            const __m512 si = _mm512_mul_ps(_mm512_loadu_ps(S + i * dv), alpha);
            _mm512_storeu_ps(S + i * dv, si);
            u = _mm512_add_ps(u, _mm512_mul_ps(si, _mm512_set1_ps(kf[i])));
        }
        for (int l = 0; l < COLS; l++)
            buf[l] = ld(v, vb + l);
        const __m512 delta = _mm512_mul_ps(_mm512_sub_ps(_mm512_load_ps(buf), u), b);
        __m512 o = _mm512_setzero_ps();
        for (int64_t i = 0; i < dk; i++) {
            const __m512 si =
                _mm512_add_ps(_mm512_loadu_ps(S + i * dv), _mm512_mul_ps(_mm512_set1_ps(kf[i]), delta));
            _mm512_storeu_ps(S + i * dv, si);
            o = _mm512_add_ps(o, _mm512_mul_ps(si, _mm512_set1_ps(qs[i])));
        }
        _mm512_store_ps(buf, o);
        for (int l = 0; l < COLS; l++)
            st(out, vb + l, buf[l]);
    }
}

static void cols_task(void *ctx, int32_t t, int32_t n)
{
    (void)n;
    const job *j = ctx;
    const int64_t blocks = j->dv / COLS;
    run_cols(j, t / blocks, (t % blocks) * COLS);
}

static bool cols_available(void)
{
    static atomic_int avail = -1;   /* computed once: the same answer every time */
    int a = atomic_load_explicit(&avail, memory_order_relaxed);
    if (a < 0) {
        a = __builtin_cpu_supports("avx512f") && !getenv("ATH_NO_AVX512");
        atomic_store_explicit(&avail, a, memory_order_relaxed);
    }
    return a;
}
#endif

ath_status ath_gdn_fast(const ath_tensor *q, const ath_tensor *k, const ath_tensor *v,
                        const ath_tensor *g, const ath_tensor *beta, float q_scale,
                        ath_tensor *state, ath_tensor *out, ath_pool *pool)
{
    job j;
    ATH_CHECK(check(q, k, v, g, beta, q_scale, state, out, &j));
    /* per token and head, about 4 dk dv multiply-adds */
    if ((double)j.T * (double)j.nv * 4.0 * (double)j.dk * (double)j.dv < MIN_WORK_PER_RUN)
        pool = NULL;
#ifdef HAVE_COLS
    if (j.dv % COLS == 0 && j.dk <= COLS_MAX_DK && cols_available()) {
        ath_pool_run(pool, (int32_t)(j.nv * (j.dv / COLS)), cols_task, &j);
        return ATH_OK;
    }
#endif
    ath_pool_run(pool, (int32_t)j.nv, task, &j);
    return ATH_OK;
}
