/* moe.c: the mixture-of-experts ops (step 12). See ops.h and
 * docs/contract/qwen35-35b-a3b.md, MoE op contract.
 *
 * The reference (Qwen3_5MoeTopKRouter, Qwen3_5MoeExperts,
 * Qwen3_5MoeSparseMoeBlock) computes softmax over all experts in fp32, takes
 * the top k, renormalizes, then for every expert that some token chose runs
 * its MLP on those tokens and adds the result, scaled by the weight, into a
 * zeroed output (index_add_, in order of expert index), and finally adds the
 * gated shared expert. Here the routed experts are added in the same order
 * of expert index, in fp32 with fused multiply-adds, and the result is
 * rounded once.
 *
 * An expert's MLP follows the canonical order of src/ops/q8_0.h for Q8_0
 * weights, with SiLU through the canonical exponential: the reference here,
 * the CPU fast path and the GPU kernel give the same bits, so where an
 * expert sits never changes a result (AGENTS.md invariant 7, option (b)).
 */
#include "ops/check.h"
#include "ops/launch.h"
#include "ops/mxfp4.h"
#include "ops/ops.h"

#include <math.h>
#include <string.h>
#include <time.h>

/* ---- router ---------------------------------------------------------------------- */

static ath_status route_args(const ath_tensor *logits, const ath_tensor *ids, const ath_tensor *w, ops_where where)
{
    static const char op[] = "moe_route";
    ATH_CHECK(ops_tensor(logits, ATH_DTYPE_F32, op, "logits"));
    ATH_CHECK(ops_tensor(ids, ATH_DTYPE_I32, op, "ids"));
    ATH_CHECK(ops_float(w, op, "w"));
    if (logits->ndim != 2 || ids->ndim != 2 || !ath_tensor_same_shape(ids, w) || ids->shape[0] != logits->shape[0] ||
        ids->shape[1] < 1 || ids->shape[1] > ATH_MOE_MAX_K || ids->shape[1] > logits->shape[1])
        return ops_fail(ATH_ERR_INVALID_ARG, op, "shapes must be logits [T, n], ids and w [T, k], 1 <= k <= min(n, %d)",
                        ATH_MOE_MAX_K);
    return OPS_PLACE(op, where, logits, ids, w);
}

ath_status ath_moe_route_ref(const ath_tensor *logits, ath_tensor *ids, ath_tensor *w)
{
    ATH_CHECK(route_args(logits, ids, w, OPS_HOST));
    const int64_t T = logits->shape[0], n = logits->shape[1], k = ids->shape[1];
    const float *L = logits->data;
    int32_t *id = ids->data;
    for (int64_t t = 0; t < T; t++) {
        const float *l = L + t * n;
        float mx = -INFINITY;
        for (int64_t e = 0; e < n; e++)
            mx = l[e] > mx ? l[e] : mx;
        float sum = 0.0f;
        for (int64_t e = 0; e < n; e++)
            sum += expf(l[e] - mx);
        /* the k largest probabilities, the lower index first on ties: a
         * selection by repeated scans, k is small */
        int32_t pick[ATH_MOE_MAX_K];
        float p[ATH_MOE_MAX_K];
        for (int64_t j = 0; j < k; j++) {
            int32_t best = -1;
            float bp = 0.0f;
            for (int64_t e = 0; e < n; e++) {
                bool taken = false;
                for (int64_t i = 0; i < j; i++)
                    taken |= pick[i] == e;
                const float pe = expf(l[e] - mx) / sum;
                if (!taken && (best < 0 || pe > bp)) {
                    best = (int32_t)e;
                    bp = pe;
                }
            }
            pick[j] = best;
            p[j] = bp;
        }
        float ps = 0.0f;                         /* the sum in order of rank, as torch's sum over top-k */
        for (int64_t j = 0; j < k; j++)
            ps += p[j];
        /* sorted by expert index, weights renormalized */
        for (int64_t j = 0; j < k; j++) {
            int64_t r = 0;
            for (int64_t i = 0; i < k; i++)
                r += pick[i] < pick[j];
            id[t * k + r] = pick[j];
            st(w, t * k + r, p[j] / ps);
        }
    }
    return ATH_OK;
}

ath_status ath_moe_route_gpu(const ath_device *d, const ath_tensor *logits, ath_tensor *ids, ath_tensor *w)
{
    ATH_CHECK(route_args(logits, ids, w, OPS_GPU));
    return ath_moe_route_launch(d, logits, ids, w);
}

/* ---- one expert ------------------------------------------------------------------- */

ath_status ath_moe_expert_ref(const ath_tensor *x, const ath_tensor *gate, const ath_tensor *up,
                              const ath_tensor *down, ath_tensor *y)
{
    static const char op[] = "moe_expert";
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(ops_float(y, op, "y"));
    if (!up || !down || x->ndim != 2 || !ath_tensor_same_shape(x, y) || up->ndim != 2 ||
        (gate && !ath_tensor_same_shape(gate, up)) || down->ndim != 2 || up->shape[1] != x->shape[1] ||
        down->shape[0] != x->shape[1] || down->shape[1] != up->shape[0])
        return ops_fail(ATH_ERR_INVALID_ARG, op, "shapes must be x, y [T, H], gate, up [I, H], down [H, I]");
    ATH_CHECK(OPS_PLACE(op, OPS_HOST, x, gate ? gate : up, up, down, y));
    const int64_t T = x->shape[0], I = up->shape[0];
    /* g and u, rounded to y's dtype as matmul outputs, then h, then down;
     * one token at a time, so that the working memory is two rows of I */
    for (int64_t t = 0; t < T; t++) {
        float g[I > 0 ? I : 1], u[I > 0 ? I : 1];
        ath_tensor xr, gt, ut, yr;
        ATH_CHECK(ath_tensor_slice(x, 0, t, 1, &xr));
        ATH_CHECK(ath_tensor_slice(y, 0, t, 1, &yr));
        ATH_CHECK(ath_tensor_init(&gt, ATH_DTYPE_F32, 2, (const int64_t[]){1, I}, g, ATH_TIER_RAM));
        ATH_CHECK(ath_tensor_init(&ut, ATH_DTYPE_F32, 2, (const int64_t[]){1, I}, u, ATH_TIER_RAM));
        if (gate)
            ATH_CHECK(ath_matmul_ref(&xr, gate, &gt));
        ATH_CHECK(ath_matmul_ref(&xr, up, &ut));
        for (int64_t i = 0; i < I && !gate; i++)
            g[i] = ath_round_to(y->dtype, ath_relu2_tanh(u[i]));
        for (int64_t i = 0; i < I && gate; i++)
            g[i] = ath_round_to(y->dtype,
                                ath_q8_silu(ath_round_to(y->dtype, g[i])) * ath_round_to(y->dtype, u[i]));
        /* h (in g) as y's dtype, the input of the down projection */
        ath_tensor ht;
        uint16_t hb[y->dtype == ATH_DTYPE_BF16 && I > 0 ? I : 1];
        if (y->dtype == ATH_DTYPE_BF16) {
            for (int64_t i = 0; i < I; i++)
                hb[i] = ath_f32_to_bf16(g[i]);
            ATH_CHECK(ath_tensor_init(&ht, ATH_DTYPE_BF16, 2, (const int64_t[]){1, I}, hb, ATH_TIER_RAM));
        } else {
            ATH_CHECK(ath_tensor_init(&ht, ATH_DTYPE_F32, 2, (const int64_t[]){1, I}, g, ATH_TIER_RAM));
        }
        ATH_CHECK(ath_matmul_ref(&ht, down, &yr));
    }
    return ATH_OK;
}

/* ---- combination ------------------------------------------------------------------- */

static ath_status combine_args(const ath_tensor *y, const ath_tensor *w, const ath_tensor *ys, const ath_tensor *sg,
                               const ath_tensor *out, ops_where where)
{
    static const char op[] = "moe_combine";
    ATH_CHECK(ops_float(y, op, "y"));
    ATH_CHECK(ops_float(w, op, "w"));
    ATH_CHECK(ops_float(out, op, "out"));
    if ((ys == NULL) != (sg == NULL))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "the shared expert's output and gate come together");
    if (y->ndim != 3 || w->ndim != 2 || out->ndim != 2 || w->shape[0] != y->shape[0] || w->shape[1] != y->shape[1] ||
        out->shape[0] != y->shape[0] || out->shape[1] != y->shape[2])
        return ops_fail(ATH_ERR_INVALID_ARG, op, "shapes must be y [T, k, H], w [T, k], out [T, H]");
    if (ys) {
        ATH_CHECK(ops_float(ys, op, "ys"));
        ATH_CHECK(ops_float(sg, op, "sg"));
        if (!ath_tensor_same_shape(ys, out) || sg->ndim != 2 || sg->shape[0] != out->shape[0] || sg->shape[1] != 1)
            return ops_fail(ATH_ERR_INVALID_ARG, op, "shapes must be ys [T, H], sg [T, 1]");
        return OPS_PLACE(op, where, y, w, ys, sg, out);
    }
    return OPS_PLACE(op, where, y, w, out);
}

ath_status ath_moe_combine_ref(const ath_tensor *y, const ath_tensor *w, const ath_tensor *ys, const ath_tensor *sg,
                               ath_tensor *out)
{
    ATH_CHECK(combine_args(y, w, ys, sg, out, OPS_HOST));
    const int64_t T = y->shape[0], k = y->shape[1], H = y->shape[2];
    for (int64_t t = 0; t < T; t++) {
        const float gate = ys ? 1.0f / (1.0f + expf(-ld(sg, t))) : 0.0f;
        for (int64_t h = 0; h < H; h++) {
            float acc = 0.0f;
            for (int64_t j = 0; j < k; j++)
                acc = fmaf(ld(w, t * k + j), ld(y, (t * k + j) * H + h), acc);
            if (ys)
                acc = acc + ld(ys, t * H + h) * gate;
            st(out, t * H + h, acc);
        }
    }
    return ATH_OK;
}

ath_status ath_moe_combine_gpu(const ath_device *d, const ath_tensor *y, const ath_tensor *w, const ath_tensor *ys,
                               const ath_tensor *sg, ath_tensor *out)
{
    ATH_CHECK(combine_args(y, w, ys, sg, out, OPS_GPU));
    return ath_moe_combine_launch(d, y, w, ys, sg, out);
}

/* ---- the routed experts on the device ----------------------------------------------- */

ath_status ath_moe_experts_gpu(const ath_device *d, const ath_tensor *x, const ath_tensor *ids,
                               const void *const *tab, ath_dtype wdt, int64_t n_experts, int64_t inter, ath_tensor *h,
                               ath_tensor *y)
{
    static const char op[] = "moe_experts";
    ATH_CHECK(ops_float(x, op, "x"));
    ATH_CHECK(ops_tensor(ids, ATH_DTYPE_I32, op, "ids"));
    ATH_CHECK(ops_tensor(h, x->dtype, op, "h"));
    ATH_CHECK(ops_tensor(y, x->dtype, op, "y"));
    if (!tab || n_experts < 1 || inter < 1 ||
        (wdt != ATH_DTYPE_Q8_0 && wdt != ATH_DTYPE_Q8_0_R16 && wdt != ATH_DTYPE_MXFP4 && wdt != ATH_DTYPE_BF16 &&
         wdt != ATH_DTYPE_F32))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "a table of experts, Q8_0, Q8_0_R16, MXFP4, bf16 or f32");
    if (x->ndim != 2 || ids->ndim != 2 || ids->shape[0] != x->shape[0] || y->ndim != 3 ||
        y->shape[0] != x->shape[0] || y->shape[1] != ids->shape[1] || y->shape[2] != x->shape[1] || h->ndim != 3 ||
        h->shape[0] != x->shape[0] || h->shape[1] != ids->shape[1] || h->shape[2] != inter)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "shapes must be x [T, H], ids [T, k], h [T, k, I], y [T, k, H]");
    const int64_t blk = ath_dtype_block(wdt);
    if (blk > 1 && (x->shape[1] % blk || inter % blk))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "%s experts need H and I multiples of %lld", ath_dtype_name(wdt),
                        (long long)blk);
    ATH_CHECK(OPS_PLACE(op, OPS_GPU, x, ids, h, y));
    if (wdt == ATH_DTYPE_MXFP4) {
        if (x->shape[1] > ATH_MXFP4_MAX_K || inter > ATH_MXFP4_MAX_K)
            return ops_fail(ATH_ERR_UNSUPPORTED, op, "MXFP4 experts have at most %d columns", ATH_MXFP4_MAX_K);
        return ath_moe_fp4_launch(d, x, ids, tab, n_experts, inter, h, y);
    }
    return ath_moe_experts_launch(d, x, ids, tab, wdt, n_experts, inter, h, y);
}

/* ---- experts split between the GPU and the CPU --------------------------------------- */

#define JOB_RING 4096   /* jobs of passes that are not captured, reused in turn */

typedef struct cpu_job {
    ath_moe_ws            *ws;
    const ath_moe_experts *ex;
    int64_t                T;
    ath_dtype              dt;
    const int32_t         *ids;     /* pinned: ws->ids, or the bell's                 */
    int32_t                bell;    /* which bell calls for it (ath_moe_serve)        */
    struct cpu_job        *next;    /* the recorded step's next chunk                 */
} cpu_job;

struct ath_moe_ws {
    const ath_device *d;
    ath_pool         *pool;
    int64_t           max_tokens, k, H, I;
    void             *x, *ids, *y;     /* pinned: [max_tokens, H], [max_tokens, k], [max_tokens, k, H] */
    ath_event         ready, done;
    ath_event         aux_done;        /* the device's experts on ATH_STREAM_AUX (ath_moe_experts_begin) */
    ath_arena         cpu;             /* the CPU's working memory                                    */
    ath_arena         kept;            /* jobs of captured passes: they live as long as ws            */
    cpu_job           ring[JOB_RING];
    int64_t           next;
    /* a recorded step's chunks served by the caller (ath_moe_record_begin) */
    ath_moe_bell     *bells;           /* pinned: [ATH_MOE_BELLS]                                     */
    uint32_t         *rings;           /* device: [ATH_MOE_BELLS] how often each rang                 */
    uint32_t          served[ATH_MOE_BELLS];
    bool              recording;
    cpu_job          *rec_first, *rec_last;
    int32_t           rec_n;
    /* experts streamed to the device (step 17, ath_moe_ws_stream) */
    int64_t           E;               /* experts per layer                                           */
    size_t            mb;              /* bytes of one expert matrix                                  */
    int32_t           mats;            /* matrices per expert: 3 (gate, up, down), or 2 without a gate */
    void             *xring;           /* device: ring_n experts, mats matrices each                    */
    int32_t           ring_n, ring_c;  /* experts, chunks                                              */
    int64_t           stream_min, stream_max;   /* tokens of a streamed pass: at least, at most        */
    int32_t          *order, *start, *count, *gid;   /* device: [stream_max k], [E], [E], [E]         */
    int32_t          *hgid;            /* host [E]: the experts in slots, then the others             */
    ath_event         ring_ready[ATH_MOE_RING_CHUNKS], ring_free[ATH_MOE_RING_CHUNKS];
    const ath_moe_experts *pre_ex;     /* the layer whose first pre_n chunks were copied ahead, or NULL */
    int32_t           pre_n, pre_away; /* those chunks, the layer's experts away                        */
    int32_t          *pre_gid;         /* host: [E], its experts away when copied                       */
    uint64_t          streamed;        /* experts copied into the ring so far                          */
};

ath_status ath_moe_ws_create(ath_moe_ws **out, const ath_device *d, ath_pool *pool, int64_t max_tokens, int64_t k,
                             int64_t hidden, int64_t inter, ath_arena *a)
{
    if (!out || !d || max_tokens < 1 || k < 1 || hidden < 1 || inter < 1)
        return ATH_ERR_INVALID_ARG;
    ath_moe_ws *ws = ath_arena_zalloc(a, sizeof *ws, _Alignof(ath_moe_ws));
    if (!ws)
        return ATH_ERR_NOMEM;
    *ws = (ath_moe_ws){.d = d, .pool = pool, .max_tokens = max_tokens, .k = k, .H = hidden, .I = inter};
    ath_arena_init(&ws->cpu, 0);
    ath_arena_init(&ws->kept, 0);
    ath_status s = ath_pinned_alloc(d, (size_t)(max_tokens * hidden) * sizeof(float), &ws->x);
    if (s == ATH_OK)
        s = ath_pinned_alloc(d, (size_t)(max_tokens * k) * sizeof(int32_t), &ws->ids);
    if (s == ATH_OK)
        s = ath_pinned_alloc(d, (size_t)(max_tokens * k * hidden) * sizeof(float), &ws->y);
    void *b = NULL, *r = NULL;
    if (s == ATH_OK)
        s = ath_pinned_alloc(d, ATH_MOE_BELLS * sizeof *ws->bells, &b);
    if (s == ATH_OK) {
        ws->bells = b;
        memset(b, 0, ATH_MOE_BELLS * sizeof *ws->bells);
        s = ath_dev_alloc(d, ATH_MOE_BELLS * sizeof *ws->rings, &r);
    }
    if (s == ATH_OK) {
        ws->rings = r;
        s = ath_memset(d, r, 0, ATH_MOE_BELLS * sizeof *ws->rings, ATH_STREAM_COMPUTE);
    }
    if (s == ATH_OK)
        s = ath_event_create(d, &ws->ready, false);
    if (s == ATH_OK)
        s = ath_event_create(d, &ws->done, false);
    if (s == ATH_OK)
        s = ath_event_create(d, &ws->aux_done, false);
    if (s != ATH_OK) {
        ath_moe_ws_free(ws);
        return s;
    }
    *out = ws;
    return ATH_OK;
}

void ath_moe_ws_free(ath_moe_ws *ws)
{
    if (!ws)
        return;
    if (ws->xring) {
        ath_stream_sync(ws->d, ATH_STREAM_H2D);
        ath_stream_sync(ws->d, ATH_STREAM_COMPUTE);
    }
    for (int i = 0; i < ATH_MOE_RING_CHUNKS; i++) {
        ath_event_destroy(ws->d, &ws->ring_ready[i]);
        ath_event_destroy(ws->d, &ws->ring_free[i]);
    }
    ath_dev_free(ws->d, ws->xring);
    ath_dev_free(ws->d, ws->order);
    ws->xring = NULL, ws->order = NULL;
    if (ws->ready.handle || ws->done.handle)
        ath_stream_sync(ws->d, ATH_STREAM_D2H);    /* no CPU job may still be running */
    if (ws->aux_done.handle)
        ath_stream_sync(ws->d, ATH_STREAM_AUX);
    ath_event_destroy(ws->d, &ws->ready);
    ath_event_destroy(ws->d, &ws->done);
    ath_event_destroy(ws->d, &ws->aux_done);
    ath_dev_free(ws->d, ws->rings);
    ath_pinned_free(ws->d, ws->bells);
    ws->rings = NULL, ws->bells = NULL;
    ath_pinned_free(ws->d, ws->x);
    ath_pinned_free(ws->d, ws->ids);
    ath_pinned_free(ws->d, ws->y);
    ath_arena_free(&ws->cpu);
    ath_arena_free(&ws->kept);
    ws->x = ws->ids = ws->y = NULL;
}

/* The CPU's share, on a thread of the runtime (ath_host_call). It cannot
 * return a status: an error is logged, and the outputs it did not write
 * keep what was there. */
static void cpu_run(void *ctx)
{
    const cpu_job *j = ctx;
    ath_moe_ws *ws = j->ws;
    ath_tensor x, ids, y;
    ath_status s = ath_tensor_init(&x, j->dt, 2, (const int64_t[]){j->T, ws->H}, ws->x, ATH_TIER_PINNED);
    if (s == ATH_OK)
        s = ath_tensor_init(&ids, ATH_DTYPE_I32, 2, (const int64_t[]){j->T, ws->k}, (void *)(uintptr_t)j->ids, ATH_TIER_PINNED);
    if (s == ATH_OK)
        s = ath_tensor_init(&y, j->dt, 3, (const int64_t[]){j->T, ws->k, ws->H}, ws->y, ATH_TIER_PINNED);
    if (s == ATH_OK)
        s = ath_moe_experts_cpu(&x, &ids, j->ex, &y, ws->pool, &ws->cpu);
    if (s != ATH_OK)
        ath_log(ATH_LOG_ERROR, "moe: the CPU's experts failed: %s", ath_status_str(s));
}

ath_status ath_moe_ws_stream(ath_moe_ws *ws, int64_t n_experts, size_t matrix_bytes, int32_t matrices, int32_t ring,
                             int64_t min_tokens, int64_t max_tokens, ath_arena *a)
{
    const int32_t C = ring / 2 < 16 ? ring / 2 : 16;
    if (!ws || ws->xring || n_experts < 1 || !matrix_bytes || matrices < 2 || matrices > 3 || ring < 2 || C < 1 || ring % C ||
        ring / C > ATH_MOE_RING_CHUNKS || C > 256 || min_tokens < 1 || max_tokens < 1)
        return ATH_ERR_INVALID_ARG;
    ws->E = n_experts, ws->mb = matrix_bytes, ws->mats = matrices, ws->ring_n = ring, ws->ring_c = ring / C;
    ws->stream_min = min_tokens, ws->stream_max = max_tokens;
    ws->hgid = ath_arena_alloc(a, (size_t)n_experts * sizeof *ws->hgid, 64);
    ws->pre_gid = ath_arena_alloc(a, (size_t)n_experts * sizeof *ws->pre_gid, 64);
    if (!ws->hgid || !ws->pre_gid)
        return ATH_ERR_NOMEM;
    ws->pre_ex = NULL;
    void *ix = NULL;
    const size_t ints = (size_t)(max_tokens * ws->k + 3 * n_experts);
    ath_status s = ath_dev_alloc(ws->d, (size_t)(ring * matrices) * matrix_bytes, &ws->xring);
    if (s == ATH_OK)
        s = ath_dev_alloc(ws->d, ints * sizeof(int32_t), &ix);
    if (s == ATH_OK) {
        ws->order = ix;
        ws->start = ws->order + max_tokens * ws->k;
        ws->count = ws->start + n_experts;
        ws->gid = ws->count + n_experts;
    }
    for (int i = 0; i < ws->ring_c && s == ATH_OK; i++) {
        s = ath_event_create(ws->d, &ws->ring_ready[i], false);
        if (s == ATH_OK)
            s = ath_event_create(ws->d, &ws->ring_free[i], false);
    }
    if (s != ATH_OK) {
        for (int i = 0; i < ATH_MOE_RING_CHUNKS; i++) {
            ath_event_destroy(ws->d, &ws->ring_ready[i]);
            ath_event_destroy(ws->d, &ws->ring_free[i]);
        }
        ath_dev_free(ws->d, ws->xring);
        ath_dev_free(ws->d, ix);
        ws->xring = NULL, ws->order = NULL;
    }
    return s;
}

uint64_t ath_moe_ws_streamed(const ath_moe_ws *ws)
{
    return ws ? ws->streamed : 0;
}

ath_status ath_moe_ws_stream_min(ath_moe_ws *ws, int64_t min_tokens)
{
    if (!ws || !ws->xring || min_tokens < 1)
        return ATH_ERR_INVALID_ARG;
    ws->stream_min = min_tokens;
    return ATH_OK;
}

/* Chunk c of the experts away from the device (hgid[first + c C …]) into
 * half c mod 2 of the ring, once the GPU is done with that half. */
static ath_status ring_fill(ath_moe_ws *ws, const ath_moe_experts *ex, const int32_t *away, int32_t n_away,
                           int32_t c)
{
    const int32_t C = ws->ring_n / ws->ring_c, sl = c % ws->ring_c;
    const int32_t n = n_away - c * C < C ? n_away - c * C : C;
    ATH_CHECK(ath_stream_wait(ws->d, ATH_STREAM_H2D, &ws->ring_free[sl]));
    for (int32_t g = 0; g < n; g++) {
        const int32_t e = away[c * C + g];
        const void *const *m = ex->host_tab + (3 - ws->mats) * ws->E + e;    /* its first matrix; the next ws->E on */
        char *dst = (char *)ws->xring + (size_t)((sl * C + g) * ws->mats) * ws->mb;
        bool joined = true;                          /* one after the other in memory too: one copy */
        for (int32_t i = 1; i < ws->mats; i++)
            joined = joined && (const char *)m[i * ws->E] == (const char *)m[0] + (size_t)i * ws->mb;
        for (int32_t i = 0; i < (joined ? 1 : ws->mats); i++)
            ATH_CHECK(ath_copy(ws->d, dst + (size_t)i * ws->mb, m[i * ws->E], joined ? (size_t)ws->mats * ws->mb : ws->mb,
                               ATH_STREAM_H2D));
    }
    ws->streamed += (uint64_t)n;
    return ath_event_record(ws->d, &ws->ring_ready[sl], ATH_STREAM_H2D);
}

/* Whether a layer's experts can stream through this working state. */
static bool streams(const ath_moe_ws *ws, const ath_moe_experts *ex)
{
    return ws->xring && ex->host_tab && ex->n_experts == ws->E && ex->host_dtype == ex->dev_dtype &&
           (ex->dev_dtype == ATH_DTYPE_MXFP4 ? 2 : 3) == ws->mats &&
           ath_dtype_bytes(ex->dev_dtype, ex->inter * ws->H) == ws->mb;
}

/* The experts of a layer away from the device, in order of ids. */
static int32_t away_list(const ath_moe_experts *ex, int64_t E, int32_t *out)
{
    int32_t n = 0;
    for (int64_t e = 0; e < E; e++)
        if (!ex->on_dev[e])
            out[n++] = (int32_t)e;
    return n;
}

/* A group's experts over their choices (ring: the experts are there, one
 * after the other; NULL: in the layer's slots), by the kernels of their
 * dtype, on the tensor cores with mma. */
static ath_status run_group(const ath_device *d, const ath_tensor *x, const ath_moe_experts *ex, const ath_moe_ws *ws,
                            const int32_t *gid, int32_t G, const void *ring, bool mma, ath_tensor *h, ath_tensor *y)
{
    const int32_t *o = ws->order, *s = ws->start, *c = ws->count;
    const void *const *tab = ex->dev_tab;
    if (ex->dev_dtype == ATH_DTYPE_MXFP4)
        return (mma ? ath_moe_fp4_mma_launch : ath_moe_fp4_list_launch)(d, x, ws->k, o, s, c, gid, G, tab, ring, ws->mb,
                                                                        ws->E, ex->inter, h, y);
    if (mma)
        return ath_moe_experts_mma_launch(d, x, ws->k, o, s, c, gid, G, tab, ring, ws->mb, ws->E, ex->inter, h, y);
    return ath_moe_experts_list_launch(d, x, ws->k, o, s, c, gid, G, tab, ring, ws->mb, ex->dev_dtype, ws->E,
                                       ex->inter, h, y);
}

/* A prompt's routed experts all on the GPU (Strata's strategy for prompts):
 * the choices grouped by expert; the experts in slots computed over their
 * choices; the others copied from their host copies into the ring, chunk
 * after chunk on the copy stream, each chunk computed as soon as it is
 * there while the next ones copy; then the next layer's first chunks, so
 * that its copies overlap the work between the two layers' experts. The
 * kernels are ath_moe_experts_gpu's: the bits do not depend on where an
 * expert was (invariant 7). */
static ath_status stream_split(const ath_device *d, const ath_tensor *x, const ath_tensor *ids,
                               const ath_moe_experts *ex, ath_moe_ws *ws, ath_tensor *h, ath_tensor *y)
{
    const int64_t T = x->shape[0], k = ws->k, E = ws->E;
    const int32_t NC = ws->ring_c, C = ws->ring_n / NC;
    for (int64_t t0 = 0; t0 < T; t0 += ws->stream_max) {
        const int64_t n = T - t0 < ws->stream_max ? T - t0 : ws->stream_max;
        ath_tensor xc, ic, hc, yc;
        ATH_CHECK(ath_tensor_slice(x, 0, t0, n, &xc));
        ATH_CHECK(ath_tensor_slice(ids, 0, t0, n, &ic));
        ATH_CHECK(ath_tensor_slice(h, 0, t0, n, &hc));
        ATH_CHECK(ath_tensor_slice(y, 0, t0, n, &yc));
        ATH_CHECK(ath_moe_sort_launch(d, &ic, E, ws->count, ws->start, ws->order));
        int32_t n_dev = 0;
        for (int64_t e = 0; e < E; e++)
            if (ex->on_dev[e])
                ws->hgid[n_dev++] = (int32_t)e;
        const int32_t *away = ws->hgid + n_dev, n_away = away_list(ex, E, ws->hgid + n_dev);
        /* from ordinary memory: consumed before the call returns */
        ATH_CHECK(ath_copy(d, ws->gid, ws->hgid, (size_t)E * sizeof(int32_t), ATH_STREAM_COMPUTE));
        /* the tensor cores when they fit; every expert of the pass the same way */
        const bool fp4 = ex->dev_dtype == ATH_DTYPE_MXFP4;
        const bool mma = fp4 ? ath_moe_fp4_mma_fits(d, &xc, &hc, &yc, ex->inter)
                             : ath_moe_experts_mma_fits(d, &xc, &hc, &yc, ex->dev_dtype, ex->inter);
        if (fp4 && mma)
            ATH_CHECK(ath_moe_fp4_quant_launch(d, &xc, k, ex->inter, &hc));
        const int32_t chunks = (n_away + C - 1) / C;
        /* the chunks copied ahead by the layer before, if they are still this layer's */
        int32_t ahead = 0;
        if (t0 == 0 && ws->pre_ex == ex && ws->pre_away == n_away &&
            memcmp(ws->pre_gid, away, (size_t)n_away * sizeof *away) == 0)
            ahead = ws->pre_n;
        ws->pre_ex = NULL, ws->pre_n = 0;
        for (int32_t c = ahead; c < chunks && c < NC; c++)
            ATH_CHECK(ring_fill(ws, ex, away, n_away, c));
        for (int32_t g0 = 0; g0 < n_dev; g0 += 256) {
            const int32_t G = n_dev - g0 < 256 ? n_dev - g0 : 256;
            ATH_CHECK(run_group(d, &xc, ex, ws, ws->gid + g0, G, NULL, mma, &hc, &yc));
        }
        for (int32_t c = 0; c < chunks; c++) {
            const int32_t g = n_away - c * C < C ? n_away - c * C : C, sl = c % NC;
            ATH_CHECK(ath_stream_wait(d, ATH_STREAM_COMPUTE, &ws->ring_ready[sl]));
            const void *part = (char *)ws->xring + (size_t)(sl * C * ws->mats) * ws->mb;
            ATH_CHECK(run_group(d, &xc, ex, ws, ws->gid + n_dev + c * C, g, part, mma, &hc, &yc));
            ATH_CHECK(ath_event_record(d, &ws->ring_free[sl], ATH_STREAM_COMPUTE));
            if (c + NC < chunks)
                ATH_CHECK(ring_fill(ws, ex, away, n_away, c + NC));
        }
    }
    /* the next layer's first chunks, each as soon as its part of the ring is free */
    const ath_moe_experts *nx = ex->next;
    if (nx && streams(ws, nx)) {
        const int32_t n_away = away_list(nx, E, ws->pre_gid), chunks = (n_away + C - 1) / C;
        const int32_t m = chunks < NC ? chunks : NC;
        for (int32_t c = 0; c < m; c++)
            ATH_CHECK(ring_fill(ws, nx, ws->pre_gid, n_away, c));
        ws->pre_ex = nx, ws->pre_n = m, ws->pre_away = n_away;
    }
    return ATH_OK;
}

/* A job that lasts as long as the work that runs it: kept for ever when a
 * graph records it, otherwise a slot of the ring (after a full turn of the
 * ring, the side stream is drained so that no slot is still in use). */
static ath_status new_job(ath_moe_ws *ws, cpu_job **out)
{
    bool capturing = false;
    ATH_CHECK(ath_stream_capturing(ws->d, ATH_STREAM_COMPUTE, &capturing));
    if (capturing) {
        *out = ath_arena_alloc(&ws->kept, sizeof **out, _Alignof(cpu_job));
        return *out ? ATH_OK : ATH_ERR_NOMEM;
    }
    if (ws->next == JOB_RING) {
        ATH_CHECK(ath_stream_sync(ws->d, ATH_STREAM_D2H));
        ws->next = 0;
    }
    *out = &ws->ring[ws->next++];
    return ATH_OK;
}

void ath_moe_record_begin(ath_moe_ws *ws)
{
    if (ws)
        ws->recording = true, ws->rec_first = ws->rec_last = NULL, ws->rec_n = 0;
}

void ath_moe_record_end(ath_moe_ws *ws, ath_moe_record *r)
{
    *r = ws ? (ath_moe_record){.first = ws->rec_first, .n = ws->rec_n} : (ath_moe_record){0};
    if (ws)
        ws->recording = false;
}

ath_status ath_moe_serve(ath_moe_ws *ws, const ath_moe_record *r)
{
    if (!ws)
        return ATH_OK;
    for (cpu_job *j = r->first; j; j = j->next) {
        ath_moe_bell *b = &ws->bells[j->bell];
        const uint32_t want = ++ws->served[j->bell];
        struct timespec t0 = {0}, t;
        for (uint32_t i = 1; __atomic_load_n(&b->rung, __ATOMIC_ACQUIRE) != want; i++) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
            if (i % (1u << 20))
                continue;
            clock_gettime(CLOCK_MONOTONIC, &t);
            if (!t0.tv_sec)
                t0 = t;
            if (t.tv_sec - t0.tv_sec > 10) {
                ath_log(ATH_LOG_ERROR, "moe: the device did not call for a layer's experts in 10 s");
                return ATH_ERR_DEVICE;
            }
        }
        cpu_run(j);
        __atomic_store_n(&b->done, want, __ATOMIC_RELEASE);
    }
    return ATH_OK;
}

/* A chunk of at most ws->max_tokens tokens queued: the bus's plan, the
 * CPU's share on the side stream, the device's experts on the compute
 * stream or (aux) on ATH_STREAM_AUX forked from it; *tab the table the
 * merge reads, *bell the bell that calls the CPU, -1 for a host call. */
static ath_status chunk_begin(const ath_device *d, const ath_tensor *xc, const ath_tensor *ic,
                              const ath_moe_experts *ex, ath_moe_ws *ws, ath_tensor *hc, ath_tensor *yc, bool aux,
                              const void *const **tab, int32_t *bell)
{
    const int64_t n = xc->shape[0], H = xc->shape[1], k = ic->shape[1];
    /* the bus: the pass's table, with the host copies of its experts
     * (the device computes those, the merge leaves them) */
    *tab = ex->dev_tab;
    if (ex->host_tab && ex->bus > 0 && ex->bus_tab && ex->bus_pass && n * k <= ATH_MOE_BUS_CHOICES) {
        ATH_CHECK(ath_moe_bus_plan_launch(d, ic, ex->dev_tab, ex->bus_tab, ex->n_experts, ex->bus, ex->bus_pass));
        *tab = (const void *const *)ex->bus_pass;
    }
    *bell = -1;
    if (ex->host_tab && ws->recording && n * k <= ATH_MOE_BELL_IDS && ws->rec_n < ATH_MOE_BELLS) {
        /* the caller serves it after each launch: a bell instead of a host call */
        cpu_job *j = ath_arena_alloc(&ws->kept, sizeof *j, _Alignof(cpu_job));
        if (!j)
            return ATH_ERR_NOMEM;
        *bell = ws->rec_n++;
        *j = (cpu_job){.ws = ws, .ex = ex, .T = n, .dt = xc->dtype, .ids = ws->bells[*bell].ids, .bell = *bell};
        if (ws->rec_last)
            ws->rec_last->next = j;
        else
            ws->rec_first = j;
        ws->rec_last = j;
        ATH_CHECK(ath_moe_bell_launch(d, xc, ic, *tab, ex->n_experts, ws->rings + *bell, ws->x, ws->bells + *bell));
    }
    if ((ex->host_tab && *bell < 0) || aux)
        ATH_CHECK(ath_event_record(d, &ws->ready, ATH_STREAM_COMPUTE));
    if (ex->host_tab && *bell < 0) {
        /* the side stream: inputs to pinned memory, then the CPU */
        cpu_job *j;
        ATH_CHECK(new_job(ws, &j));
        *j = (cpu_job){.ws = ws, .ex = ex, .T = n, .dt = xc->dtype, .ids = ws->ids};
        ATH_CHECK(ath_stream_wait(d, ATH_STREAM_D2H, &ws->ready));
        ATH_CHECK(ath_copy(d, ws->x, xc->data, (size_t)(n * H) * ath_dtype_size(xc->dtype), ATH_STREAM_D2H));
        ATH_CHECK(ath_copy(d, ws->ids, ic->data, (size_t)(n * k) * sizeof(int32_t), ATH_STREAM_D2H));
        ATH_CHECK(ath_host_call(d, ATH_STREAM_D2H, cpu_run, j));
        ATH_CHECK(ath_event_record(d, &ws->done, ATH_STREAM_D2H));
    }
    /* the device's experts meanwhile: on the side, the same kernels on a
     * copy of the device whose compute stream is the side stream */
    if (!aux)
        return ath_moe_experts_gpu(d, xc, ic, *tab, ex->dev_dtype, ex->n_experts, ex->inter, hc, yc);
    ath_device side = *d;
    side.stream[ATH_STREAM_COMPUTE] = d->stream[ATH_STREAM_AUX];
    ATH_CHECK(ath_stream_wait(d, ATH_STREAM_AUX, &ws->ready));
    ATH_CHECK(ath_moe_experts_gpu(&side, xc, ic, *tab, ex->dev_dtype, ex->n_experts, ex->inter, hc, yc));
    return ath_event_record(d, &ws->aux_done, ATH_STREAM_AUX);
}

/* The compute stream waits for the chunk's experts, then merges the CPU's. */
static ath_status chunk_end(const ath_device *d, const ath_tensor *ic, const ath_moe_experts *ex, ath_moe_ws *ws,
                            const void *const *tab, ath_tensor *yc, bool aux, int32_t bell)
{
    if (aux)
        ATH_CHECK(ath_stream_wait(d, ATH_STREAM_COMPUTE, &ws->aux_done));
    if (!ex->host_tab)
        return ATH_OK;
    if (bell >= 0)
        return ath_moe_merge_launch(d, ic, tab, ex->n_experts, ws->y, ws->rings + bell, &ws->bells[bell].done, yc);
    ATH_CHECK(ath_stream_wait(d, ATH_STREAM_COMPUTE, &ws->done));
    return ath_moe_merge_launch(d, ic, tab, ex->n_experts, ws->y, NULL, NULL, yc);
}

ath_status ath_moe_experts_split(const ath_device *d, const ath_tensor *x, const ath_tensor *ids,
                                 const ath_moe_experts *ex, ath_moe_ws *ws, ath_tensor *h, ath_tensor *y)
{
    static const char op[] = "moe_experts_split";
    if (!ex || !ws || ws->d != d)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "an expert table and the device's working state");
    const int64_t T = x->shape[0], H = x->shape[1], k = ids->ndim == 2 ? ids->shape[1] : 0;
    if (ex->host_tab && (k != ws->k || H != ws->H || ex->inter != ws->I))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "the working state was made for other shapes");
    if (T >= ws->stream_min && streams(ws, ex)) {
        bool capturing = false;   /* a recorded pass would keep this pass's places */
        ATH_CHECK(ath_stream_capturing(d, ATH_STREAM_COMPUTE, &capturing));
        if (!capturing)
            return stream_split(d, x, ids, ex, ws, h, y);
    }
    for (int64_t t0 = 0; t0 < T; t0 += ws->max_tokens) {
        const int64_t n = T - t0 < ws->max_tokens ? T - t0 : ws->max_tokens;
        ath_tensor xc, ic, hc, yc;
        ATH_CHECK(ath_tensor_slice(x, 0, t0, n, &xc));
        ATH_CHECK(ath_tensor_slice(ids, 0, t0, n, &ic));
        ATH_CHECK(ath_tensor_slice(h, 0, t0, n, &hc));
        ATH_CHECK(ath_tensor_slice(y, 0, t0, n, &yc));
        const void *const *tab;
        int32_t bell;
        ATH_CHECK(chunk_begin(d, &xc, &ic, ex, ws, &hc, &yc, false, &tab, &bell));
        ATH_CHECK(chunk_end(d, &ic, ex, ws, tab, &yc, false, bell));
    }
    return ATH_OK;
}

ath_status ath_moe_experts_begin(const ath_device *d, const ath_tensor *x, const ath_tensor *ids,
                                 const ath_moe_experts *ex, ath_moe_ws *ws, bool side, ath_tensor *h, ath_tensor *y,
                                 ath_moe_pending *p)
{
    static const char op[] = "moe_experts_begin";
    if (!p)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "a pending record");
    *p = (ath_moe_pending){0};
    if (!ex || !ws || ws->d != d)
        return ops_fail(ATH_ERR_INVALID_ARG, op, "an expert table and the device's working state");
    const int64_t T = x->shape[0], H = x->shape[1], k = ids->ndim == 2 ? ids->shape[1] : 0;
    if (ex->host_tab && (k != ws->k || H != ws->H || ex->inter != ws->I))
        return ops_fail(ATH_ERR_INVALID_ARG, op, "the working state was made for other shapes");
    if (T > ws->max_tokens || (T >= ws->stream_min && streams(ws, ex)))
        return ath_moe_experts_split(d, x, ids, ex, ws, h, y);   /* whole, now */
    const void *const *tab;
    int32_t bell;
    ATH_CHECK(chunk_begin(d, x, ids, ex, ws, h, y, side, &tab, &bell));
    *p = (ath_moe_pending){.ex = ex, .ws = ws, .ids = *ids, .y = *y, .tab = tab, .bell = bell, .side = side, .open = true};
    return ATH_OK;
}

ath_status ath_moe_experts_end(const ath_device *d, ath_moe_pending *p)
{
    if (!p || !p->open)
        return ATH_OK;
    p->open = false;
    return chunk_end(d, &p->ids, p->ex, p->ws, p->tab, &p->y, p->side, p->bell);
}
