/* conv.c: causal depthwise conv1d over time with a running state. See ops.h.
 *
 * Channel c of the output at token t is a K-tap filter over the inputs
 * t − K + 1 … t of the same channel. The state carries the K − 1 inputs
 * before the first token, so a sequence fed in pieces (prefill, then one
 * token at a time) gives the same outputs as fed at once. The reference keeps
 * K inputs per channel; the oldest never reaches an output (contract, Gated
 * DeltaNet layer). Channels never mix: ath_conv_fast runs the reference's
 * loop over ranges of channels on the threads of a pool (par.h). Outputs
 * never depend on other outputs either, so a prompt runs by ranges of tokens
 * instead (step C4), and the state is written after them.
 */
#include "ops/check.h"
#include "ops/ops.h"
#include "ops/simd.h"
#include "ops/par.h"

#include <math.h>

/* Element (r, c) of xx = [state; x], the inputs seen by the filter. */
static float xx(const ath_tensor *state, const ath_tensor *x, int64_t r, int64_t c)
{
    const int64_t C = x->shape[1], past = state->shape[0];
    return r < past ? ld(state, r * C + c) : ld(x, (r - past) * C + c);
}

typedef struct {
    const ath_tensor *x, *w, *state, *out;
    ath_act           act;
    int64_t           K, dil;   /* taps, and the distance between them (step C9) */
    const float      *wt;   /* by tokens (step C4): the weights as fp32 [K][C] */
    /* ath_conv_l2norm_fast (step C5): heads of dh channels, rounded to rdt,
     * then L2-normalized with eps into out (f32) */
    int64_t           dh;
    ath_dtype         rdt;
    float             eps;
} cj;

static ath_status check_dil(const ath_tensor *x, const ath_tensor *w, const ath_tensor *state, int64_t dil,
                            ath_act act, const ath_tensor *out, cj *j)
{
    static const char op[] = "conv";
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(ops_float(w, op, "w"));
    ATH_CHECK(ops_float(state, op, "state"));
    ATH_CHECK(ops_float(out, op, "out"));
    if (x->ndim != 2 || !ath_tensor_same_shape(x, out))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "x and out must be [T, C]");
    const int64_t C = x->shape[1];
    const bool w2 = w->ndim == 2, w3 = w->ndim == 3 && w->shape[1] == 1;
    if (!(w2 || w3) || w->shape[0] != C)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "w must be [%lld, K] or [%lld, 1, K]", (long long)C,
                        (long long)C);
    const int64_t K = w->shape[w->ndim - 1];
    if (K < 1 || dil < 1 || state->ndim != 2 || state->shape[0] != (K - 1) * dil || state->shape[1] != C)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "state must be [(K - 1) dilation, C] = [%lld, %lld]",
                        (long long)((K - 1) * dil), (long long)C);
    if (act != ATH_ACT_NONE && act != ATH_ACT_SILU)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "unknown activation %d", (int)act);
    *j = (cj){.x = x, .w = w, .state = state, .out = out, .act = act, .K = K, .dil = dil};
    return ATH_OK;
}

static ath_status check(const ath_tensor *x, const ath_tensor *w, const ath_tensor *state, ath_act act,
                        const ath_tensor *out, cj *j)
{
    return check_dil(x, w, state, 1, act, out, j);
}

/* Channels c0 .. c1 − 1: their outputs at every token, then their state.
 * Channels never mix, so ranges of channels can run on different threads. */
static void conv_cols(const void *ctx, int64_t c0, int64_t c1)
{
    const cj *j = ctx;
    const ath_tensor *x = j->x, *w = j->w, *state = j->state;
    const int64_t T = x->shape[0], C = x->shape[1], K = j->K, dil = j->dil, past = state->shape[0];
    for (int64_t t = 0; t < T; t++)
        for (int64_t c = c0; c < c1; c++) {
            float acc = 0.0f;
            for (int64_t jj = 0; jj < K; jj++)
                acc += ld(w, c * K + jj) * xx(state, x, t + jj * dil, c);
            if (j->act == ATH_ACT_SILU)
                acc = acc / (1.0f + ops_expf(-acc));
            st(j->out, t * C + c, acc);
        }
    /* New state: rows T … T + K − 2 of xx. Ascending order is safe in place:
     * row T + i of xx is either a state row above i (not yet overwritten) or
     * an input row. */
    for (int64_t i = 0; i < past; i++)
        for (int64_t c = c0; c < c1; c++)
            st(state, i * C + c, xx(state, x, T + i, c));
}

/* ath_conv_fast on AVX-512 (simd.h): 16 channels per register, every
 * token of a block of channels before the next block (channels never mix),
 * the taps summed in the reference's order; the same bits. The channels
 * past the last whole block run in conv_cols. */
#ifdef OPS_HAVE_AVX512
enum { MAX_TAPS = 16 };

__attribute__((target("avx512f")))
static void conv_cols16(const void *ctx, int64_t c0, int64_t c1)
{
    const cj *j = ctx;
    const ath_tensor *x = j->x, *w = j->w, *state = j->state;
    const int64_t T = x->shape[0], C = x->shape[1], K = j->K, past = K - 1;
    if (K > MAX_TAPS) {
        conv_cols(ctx, c0, c1);
        return;
    }
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512i sign = _mm512_set1_epi32((int)0x80000000u);
    int64_t c = c0;
    for (; c + 16 <= c1; c += 16) {
        __m512 wv[MAX_TAPS];
        for (int64_t jj = 0; jj < K; jj++) {
            _Alignas(64) float t[16];
            for (int l = 0; l < 16; l++)
                t[l] = ld(w, (c + l) * K + jj);
            wv[jj] = _mm512_load_ps(t);
        }
        for (int64_t t = 0; t < T; t++) {
            __m512 acc = _mm512_setzero_ps();
            for (int64_t jj = 0; jj < K; jj++) {
                const int64_t row = t + jj;   /* row of xx = [state; x] */
                const __m512 in = row < past ? ops_load16(state, row * C + c) : ops_load16(x, (row - past) * C + c);
                acc = _mm512_add_ps(acc, _mm512_mul_ps(wv[jj], in));
            }
            if (j->act == ATH_ACT_SILU) {
                const __m512 na = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(acc), sign));
                acc = _mm512_div_ps(acc, _mm512_add_ps(one, ops_expf16(na)));
            }
            ops_store16(j->out, t * C + c, acc);
        }
        /* the new state of these channels, in conv_cols' order */
        for (int64_t i = 0; i < past; i++) {
            const int64_t row = T + i;
            ops_store16(state, i * C + c, row < past ? ops_load16(state, row * C + c) : ops_load16(x, (row - past) * C + c));
        }
    }
    if (c < c1)
        conv_cols(ctx, c, c1);
}

/* Tokens t0 .. t1 − 1 of every channel (step C4), the state left as it is:
 * each output is the sum conv_cols computes, the taps in the same order.
 * A task reads whole rows of [state; x] and writes whole rows of out, where
 * tasks of channels read 32 bytes every row of C channels; the weights come
 * from j->wt, converted once per call. */
__attribute__((target("avx512f")))
static void conv_rows16(const void *ctx, int64_t t0, int64_t t1)
{
    const cj *j = ctx;
    const ath_tensor *x = j->x, *state = j->state;
    const int64_t C = x->shape[1], K = j->K, past = K - 1, C16 = C / 16 * 16;
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512i sign = _mm512_set1_epi32((int)0x80000000u);
    for (int64_t t = t0; t < t1; t++) {
        for (int64_t c = 0; c < C16; c += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int64_t jj = 0; jj < K; jj++) {
                const int64_t row = t + jj;   /* row of xx = [state; x] */
                const __m512 in = row < past ? ops_load16(state, row * C + c) : ops_load16(x, (row - past) * C + c);
                acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_loadu_ps(j->wt + jj * C + c), in));
            }
            if (j->act == ATH_ACT_SILU) {
                const __m512 na = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(acc), sign));
                acc = _mm512_div_ps(acc, _mm512_add_ps(one, ops_expf16(na)));
            }
            ops_store16(j->out, t * C + c, acc);
        }
        for (int64_t c = C16; c < C; c++) {   /* the channels past the last block */
            float acc = 0.0f;
            for (int64_t jj = 0; jj < K; jj++)
                acc += j->wt[jj * C + c] * xx(state, x, t + jj, c);
            if (j->act == ATH_ACT_SILU)
                acc = acc / (1.0f + ops_expf(-acc));
            st(j->out, t * C + c, acc);
        }
    }
}

/* Tokens t0 .. t1 − 1 of ath_conv_l2norm_fast (step C5): a row's outputs
 * as conv_rows16 computes them, rounded to j->rdt as ath_conv_fast would
 * store them, kept in a buffer; then per group of 16 heads the sums of
 * squares, one head per lane, in order of the head's channels (16 × 16
 * transposes, as the norms' inv_rms16), and out = value · 1 / sqrt(sum +
 * eps), as ath_l2norm_ref. The row of conv outputs never reaches memory. */
enum { L2_MAX_C = 4096 };

__attribute__((target("avx512f")))
static void conv_l2_rows16(const void *ctx, int64_t t0, int64_t t1)
{
    const cj *j = ctx;
    const ath_tensor *x = j->x, *state = j->state;
    const int64_t C = x->shape[1], K = j->K, past = K - 1, dh = j->dh, heads = C / dh;
    const bool bf16 = j->rdt == ATH_DTYPE_BF16;
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512i sign = _mm512_set1_epi32((int)0x80000000u);
    _Alignas(64) float row[L2_MAX_C];
    for (int64_t t = t0; t < t1; t++) {
        for (int64_t c = 0; c < C; c += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int64_t jj = 0; jj < K; jj++) {
                const int64_t r = t + jj;
                const __m512 in = r < past ? ops_load16(state, r * C + c) : ops_load16(x, (r - past) * C + c);
                acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_loadu_ps(j->wt + jj * C + c), in));
            }
            if (j->act == ATH_ACT_SILU) {
                const __m512 na = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(acc), sign));
                acc = _mm512_div_ps(acc, _mm512_add_ps(one, ops_expf16(na)));
            }
            _mm512_store_ps(row + c, bf16 ? ops_round_bf16(acc) : acc);
        }
        for (int64_t h0 = 0; h0 < heads; h0 += 16) {
            const int64_t nh = heads - h0 < 16 ? heads - h0 : 16;
            __m512 ss = _mm512_setzero_ps();
            for (int64_t i = 0; i < dh; i += 16) {
                __m512 v[16];
                for (int64_t l = 0; l < 16; l++)
                    v[l] = l < nh ? _mm512_load_ps(row + (h0 + l) * dh + i) : _mm512_setzero_ps();
                ops_transpose16(v);
                for (int k = 0; k < 16; k++)
                    ss = _mm512_add_ps(ss, _mm512_mul_ps(v[k], v[k]));
            }
            _Alignas(64) float inv[16];
            _mm512_store_ps(inv, _mm512_div_ps(one, _mm512_sqrt_ps(_mm512_add_ps(ss, _mm512_set1_ps(j->eps)))));
            for (int64_t l = 0; l < nh; l++) {
                const __m512 iv = _mm512_set1_ps(inv[l]);
                for (int64_t i = 0; i < dh; i += 16)
                    ops_store16(j->out, t * C + (h0 + l) * dh + i, _mm512_mul_ps(_mm512_load_ps(row + (h0 + l) * dh + i), iv));
            }
        }
    }
}

/* Blocks b0 .. b1 − 1 of 16 channels (the last may be partial). */
static void conv_blocks16(const void *ctx, int64_t b0, int64_t b1)
{
    const int64_t C = ((const cj *)ctx)->x->shape[1];
    conv_cols16(ctx, b0 * 16, b1 * 16 < C ? b1 * 16 : C);
}
#endif

ath_status ath_conv_ref(const ath_tensor *x, const ath_tensor *w, ath_tensor *state, ath_act act,
                        ath_tensor *out)
{
    cj j;
    ATH_CHECK(check(x, w, state, act, out, &j));
    conv_cols(&j, 0, x->shape[1]);
    return ATH_OK;
}

ath_status ath_conv_fast(const ath_tensor *x, const ath_tensor *w, ath_tensor *state, ath_act act,
                         ath_tensor *out, ath_pool *pool)
{
    cj j;
    ATH_CHECK(check(x, w, state, act, out, &j));
    const double work = (double)ath_tensor_numel(x) * ((double)j.K + (act == ATH_ACT_SILU ? 20.0 : 0.0));
#ifdef OPS_HAVE_AVX512
    /* A prompt by tokens (step C4), with the weights as fp32 [K][C] on this
     * stack, then the state; decode, or a weight too large for the stack,
     * in blocks of 16 channels */
    enum { BY_TOKENS_MIN_T = 16, MAX_WT = 32768 };
    const int64_t T = x->shape[0], C = x->shape[1];
    if (ops_avx512() && T >= BY_TOKENS_MIN_T && C * j.K <= MAX_WT) {
        float wt[MAX_WT];
        for (int64_t c = 0; c < C; c++)
            for (int64_t jj = 0; jj < j.K; jj++)
                wt[jj * C + c] = ld(w, c * j.K + jj);
        j.wt = wt;
        ops_par_rows(pool, T, work, conv_rows16, &j);
        for (int64_t i = 0; i < j.K - 1; i++)   /* the new state, as conv_cols writes it */
            for (int64_t c = 0; c < C; c++)
                st(state, i * C + c, xx(state, x, T + i, c));
        return ATH_OK;
    }
    if (ops_avx512()) {   /* in whole blocks of 16 channels */
        ops_par_rows(pool, (x->shape[1] + 15) / 16, work, conv_blocks16, &j);
        return ATH_OK;
    }
#endif
    ops_par_rows(pool, x->shape[1], work, conv_cols, &j);
    return ATH_OK;
}

ath_status ath_conv_l2norm_fast(const ath_tensor *x, const ath_tensor *w, ath_tensor *state, ath_act act,
                                ath_dtype rdt, int64_t dh, float eps, ath_tensor *out, ath_pool *pool,
                                ath_arena *scratch)
{
    static const char op[] = "conv_l2norm";
    cj j;
    ATH_CHECK(ops_float(out, op, "out"));
    if (!scratch || dh < 1 || x->ndim != 2 || x->shape[1] % dh || out->dtype != ATH_DTYPE_F32 ||
        ath_tensor_numel(out) != ath_tensor_numel(x) || (rdt != ATH_DTYPE_BF16 && rdt != ATH_DTYPE_F32))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "x [T, C] with C a multiple of dh, out f32 of x's size, a scratch "
                                                 "arena, rdt bf16 or f32");
    /* the composition, for the shapes and CPUs the fused rows do not take */
    const int64_t T = x->shape[0], C = x->shape[1];
    enum { BY_TOKENS_MIN_T = 16, MAX_WT = 32768 };
#ifdef OPS_HAVE_AVX512
    const bool fused = ops_avx512() && T >= BY_TOKENS_MIN_T && dh % 16 == 0 && C <= L2_MAX_C;
#else
    const bool fused = false;
#endif
    ath_tensor mid;
    const ath_arena_pos mark = ath_arena_mark(scratch);
    /* the convolution's arguments, checked against a descriptor of its
     * output over out's memory (as large or larger: f32) */
    ath_status rc = ath_tensor_init(&mid, rdt, 2, x->shape, out->data, ATH_TIER_RAM);
    if (rc != ATH_OK)
        return rc;
    ATH_CHECK(check(x, w, state, act, &mid, &j));
    mid.data = NULL;
    if (!fused || C * j.K > MAX_WT) {
        mid.data = ath_arena_alloc(scratch, ath_tensor_nbytes(&mid), 64);
        rc = mid.data ? ath_conv_fast(x, w, state, act, &mid, pool) : ATH_ERR_NOMEM;
        ath_tensor m3, o3;
        if (rc == ATH_OK)
            rc = ath_tensor_init(&m3, rdt, 3, (int64_t[]){T, C / dh, dh}, mid.data, ATH_TIER_RAM);
        if (rc == ATH_OK)
            rc = ath_tensor_init(&o3, ATH_DTYPE_F32, 3, (int64_t[]){T, C / dh, dh}, out->data, ATH_TIER_RAM);
        if (rc == ATH_OK)
            rc = ath_l2norm_fast(&m3, eps, &o3, pool);
        ath_arena_reset(scratch, mark);
        return rc;
    }
#ifdef OPS_HAVE_AVX512
    float *wt = ath_arena_alloc(scratch, (size_t)(C * j.K) * sizeof(float), 64);
    if (!wt) {
        ath_arena_reset(scratch, mark);
        return ATH_ERR_NOMEM;
    }
    for (int64_t c = 0; c < C; c++)
        for (int64_t jj = 0; jj < j.K; jj++)
            wt[jj * C + c] = ld(w, c * j.K + jj);
    j.wt = wt;
    j.out = out;
    j.dh = dh;
    j.rdt = rdt;
    j.eps = eps;
    const double work = (double)ath_tensor_numel(x) * ((double)j.K + 24.0);
    ops_par_rows(pool, T, work, conv_l2_rows16, &j);
    for (int64_t i = 0; i < j.K - 1; i++)   /* the new state, as conv_cols writes it */
        for (int64_t c = 0; c < C; c++)
            st(state, i * C + c, xx(state, x, T + i, c));
#endif
    ath_arena_reset(scratch, mark);
    return ATH_OK;
}

/* ---- dilated (step C9) -------------------------------------------------------------- */

ath_status ath_conv_dilated_ref(const ath_tensor *x, const ath_tensor *w, ath_tensor *state, int64_t dilation,
                                ath_act act, ath_tensor *out)
{
    cj j;
    ATH_CHECK(check_dil(x, w, state, dilation, act, out, &j));
    conv_cols(&j, 0, x->shape[1]);
    return ATH_OK;
}

ath_status ath_conv_dilated_fast(const ath_tensor *x, const ath_tensor *w, ath_tensor *state, int64_t dilation,
                                 ath_act act, ath_tensor *out, ath_pool *pool)
{
    if (dilation == 1)
        return ath_conv_fast(x, w, state, act, out, pool);
    cj j;
    ATH_CHECK(check_dil(x, w, state, dilation, act, out, &j));
    const double work = (double)ath_tensor_numel(x) * ((double)j.K + (act == ATH_ACT_SILU ? 20.0 : 0.0));
    ops_par_rows(pool, x->shape[1], work, conv_cols, &j);
    return ATH_OK;
}
