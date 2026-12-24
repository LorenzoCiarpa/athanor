/* tier.c: where the routed experts of a MoE model live. See tier.h.
 *
 * Every expert's three matrices are copied once into one block of pinned
 * host memory, regrouped for the CPU (Q8_0_R16) when they are Q8_0, so that
 * the CPU reads them with one load per 16 values and the copy of an expert
 * into a device slot is a plain asynchronous copy of the same bytes (the
 * GPU's kernels read Q8_0_R16 too). The slots are one block of device
 * memory, [layer][slot] experts of expert_bytes each.
 *
 * When every expert fits in the slots there are no host copies: the tables
 * have no host side, and the passes never call the CPU.
 *
 * FP8 experts (step 16: Qwen4's checkpoint, F8_E4M3 with a scale per block
 * of 128 x 128, each bound before its scales, ATH_P_SCALE) are quantized to
 * Q8_0 on the way, as the reference dequantizes them (ath_q8_0_from_fp8),
 * then regrouped: from then on they are Q8_0 experts like any other. FP8
 * experts too small for Q8_0_R16's groups of 512 (the tiny test models) are
 * dequantized to bf16 instead (ath_fp8_dequant_ref, the CPU forward pass's
 * values) and, as bf16 experts, must all fit in device memory.
 *
 * MXFP4 experts (step 19: Mistral 5's, U8 nibbles with a scale byte per 32
 * columns, bound before its scales) have two matrices, up and down, and keep
 * their bytes: a matrix's nibbles, then its scales (ATH_DTYPE_MXFP4). They
 * share one arithmetic order on both sides too, so they are split like
 * Q8_0's. The tables keep three rows of pointers, the gates' unused.
 *
 * A move in flight (2026-12-22): the new expert already holds the slot
 * (slot_of, in_slot) but is not yet on the device (on_dev 0, no address in
 * the tables); the expert it replaced is away from then on. The copies of
 * one update go on the copy stream layer after layer, each layer's
 * followed by its event, so its experts are put in by the first update
 * that finds its event done; the table goes to the device on the compute
 * stream, before the next pass. A spare block per layer, so that the
 * expert going out stays until its successor is there, cost two slots per
 * layer at the same rate of moves and decoded slower (docs/STATUS.md).
 */
#include "infer/tier.h"

#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

typedef struct {
    ath_placement          *t;
    const ath_param  **p;        /* [n_layers][3][n]: the experts' params, NULL for dense layers */
    ath_dtype          lay;      /* the experts' dtype in host memory and in the slots           */
    size_t             mb;       /* one matrix in the host and slot layout, padded               */
    void              *q8;       /* FP8: per task, one matrix in Q8_0 before it is regrouped     */
    size_t             q8b;
    bool               release;  /* drop the file's pages once copied: no room for both          */
    ath_status         status;
} fill_job;

/* The scales of an FP8 weight: the param bound right after it (model.h,
 * ATH_P_SCALE), and the side of their square blocks. */
static ath_status fp8_scale(const ath_model *m, const ath_param *p, const ath_tensor **scale, int64_t *block)
{
    const ath_param *s = p + 1;
    if (s >= m->params + m->n_params || !(s->flags & ATH_P_SCALE) || s->layer != p->layer || s->expert != p->expert ||
        s->t.ndim != 2 || s->t.shape[0] < 1 || s->t.shape[1] < 1) {
        ath_log(ATH_LOG_ERROR, "tier: the FP8 weight %s is not followed by its scales", p->name);
        return ATH_ERR_FORMAT;
    }
    const int64_t M = p->t.shape[0], K = p->t.shape[1], B = (M + s->t.shape[0] - 1) / s->t.shape[0];
    if ((K + B - 1) / B != s->t.shape[1] || (M + B - 1) / B != s->t.shape[0]) {
        ath_log(ATH_LOG_ERROR, "tier: the scales of %s are not square blocks", p->name);
        return ATH_ERR_FORMAT;
    }
    *scale = &s->t;
    *block = B;
    return ATH_OK;
}

/* One matrix in the layout lay of the host and the slots: Q8_0 regrouped
 * (an FP8 one quantized first, in q8), FP8 in bf16, other dtypes as they
 * are. */
static ath_status copy_matrix(const ath_model *m, const ath_param *p, ath_dtype lay, void *q8, void *dst)
{
    const ath_dtype dt = p->t.dtype;
    if (lay == ATH_DTYPE_MXFP4) {
        const size_t w = ath_tensor_nbytes(&p->t);
        memcpy(dst, p->t.data, w);
        memcpy((char *)dst + w, p[1].t.data, ath_tensor_nbytes(&p[1].t));
        return ATH_OK;
    }
    if (dt != ATH_DTYPE_Q8_0 && dt != ATH_DTYPE_F8_E4M3) {
        memcpy(dst, p->t.data, ath_tensor_nbytes(&p->t));
        return ATH_OK;
    }
    ath_tensor out, src = p->t;
    const ath_tensor *scale = NULL;
    int64_t block = 0;
    if (dt == ATH_DTYPE_F8_E4M3)
        ATH_CHECK(fp8_scale(m, p, &scale, &block));
    if (lay == ATH_DTYPE_BF16) {
        ATH_CHECK(ath_tensor_init(&out, ATH_DTYPE_BF16, 2, p->t.shape, dst, ATH_TIER_PINNED));
        return ath_fp8_dequant_ref(&p->t, scale, block, &out);
    }
    if (dt == ATH_DTYPE_F8_E4M3) {
        ATH_CHECK(ath_tensor_init(&src, ATH_DTYPE_Q8_0, 2, p->t.shape, q8, ATH_TIER_RAM));
        ATH_CHECK(ath_q8_0_from_fp8(&p->t, scale, block, &src, NULL));
    }
    ATH_CHECK(ath_tensor_init(&out, ATH_DTYPE_Q8_0_R16, 2, p->t.shape, dst, ATH_TIER_PINNED));
    return ath_q8_0_repack(&src, &out);
}

/* Task k of n: the host copies of a share of the layers. */
static void fill_task(void *ctx, int32_t k, int32_t n)
{
    fill_job *j = ctx;
    ath_placement *t = j->t;
    const int64_t E = t->n_experts, mats = 3 - t->first;
    for (int32_t l = (int32_t)((int64_t)t->n_layers * k / n); l < (int32_t)((int64_t)t->n_layers * (k + 1) / n); l++) {
        if (!j->p[((size_t)l * 3 + 1) * E])
            continue;
        for (int64_t at = 0; at < mats * E; at++) {
            /* expert by expert, its matrices one after the other as in a slot: one copy moves it */
            const int64_t i = (t->first + at % mats) * E + at / mats;
            const ath_param *p = j->p[(size_t)l * 3 * E + i];
            if (t->first && at + 4 < 2 * E) {   /* the file's bytes two experts ahead, on their way */
                const ath_param *a = j->p[((size_t)l * 3 + (size_t)(at % 2) + 1) * E + (size_t)(at / 2 + 2)];
                ath_ckpt_prefetch(&t->m->ckpt, a->t.data, ath_tensor_nbytes(&a->t));
            }
            void *dst = (char *)t->host_mem + ((size_t)t->nth[l] * (size_t)(mats * E) + (size_t)at) * j->mb;
            void *q8 = j->q8 ? (char *)j->q8 + (size_t)k * j->q8b : NULL;
            ath_status s = copy_matrix(t->m, p, j->lay, q8, dst);
            if (s != ATH_OK)
                j->status = s;
            t->host_tab[(size_t)l * 3 * E + i] = dst;
            if (j->release)
                ath_ckpt_release(&t->m->ckpt, p->t.data, ath_tensor_nbytes(&p->t));
        }
    }
}

/* Device address of matrix m of the expert in slot s of layer l. */
static void *slot_addr(const ath_placement *t, int32_t l, int32_t s, int m, size_t mb)
{
    return (char *)t->slot_mem + (((size_t)t->nth[l] * t->slots + s) * (size_t)(3 - t->first) + (size_t)(m - t->first)) * mb;
}

ath_status ath_place_open(ath_placement *t, const ath_model *m, const ath_device *d, const ath_place_opts *opts,
                         ath_arena *a)
{
    if (!t || !m || !d || !a)
        return ATH_ERR_INVALID_ARG;
    memset(t, 0, sizeof *t);
    if (m->n_experts < 1)
        return ATH_ERR_UNSUPPORTED;
    t->m = m;
    t->d = d;
    t->o = opts ? *opts : (ath_place_opts){.slots = -1};
    if (!t->o.vram_reserve)
        t->o.vram_reserve = ATH_PLACE_RESERVE;
    if (!t->o.cpu_tokens)
        t->o.cpu_tokens = 512;
    if (!t->o.period)
        t->o.period = 1;
    if (!t->o.stream_tokens)
        t->o.stream_tokens = ATH_PLACE_STREAM_TOKENS;
    if (!t->o.moves)
        t->o.moves = 16;
    if (!t->o.bus)
        t->o.bus = ATH_PLACE_BUS;
    t->n_layers = m->n_layers + (t->o.draft ? m->n_draft_layers : 0);
    t->n_experts = m->n_experts;
    const int64_t E = t->n_experts, L = t->n_layers;

    /* the experts' params by layer, matrix and expert: per expert, in param
     * order, gate, up and down (model.h, ath_exec.experts) */
    const ath_param **p = ath_arena_zalloc(a, (size_t)(L * 3 * E) * sizeof *p, _Alignof(const ath_param *));
    int8_t *seen = ath_arena_zalloc(a, (size_t)(L * E) + 1, 1);
    int32_t *nth = ath_arena_zalloc(a, (size_t)L * sizeof *nth + 1, _Alignof(int32_t));
    if (!p || !seen || !nth)
        return ATH_ERR_NOMEM;
    t->nth = nth;
    ath_dtype dt = ATH_DTYPE_COUNT;
    for (uint32_t i = 0; i < m->n_params; i++) {
        const ath_param *q = &m->params[i];
        if (q->role != ATH_ROLE_EXPERT_IN && q->role != ATH_ROLE_EXPERT_OUT)
            continue;
        if ((q->flags & ATH_P_DRAFT) && !t->o.draft)
            continue;   /* the draft head stays out unless asked for */
        if (q->layer < 0 || q->layer >= L || q->expert < 0 || q->expert >= E || q->t.ndim != 2) {
            ath_log(ATH_LOG_ERROR, "tier: expert param %s has no layer or expert", q->name);
            return ATH_ERR_INVALID_ARG;
        }
        int8_t *k = &seen[q->layer * E + q->expert];
        if (q->t.dtype == ATH_DTYPE_U8 && *k == 0) {
            *k = 1;   /* MXFP4: no gate */
            t->first = 1;
        }
        if (q->t.dtype == ATH_DTYPE_U8 && (i + 1 >= m->n_params || !(q[1].flags & ATH_P_SCALE) ||
                                           q[1].expert != q->expert || q[1].t.dtype != ATH_DTYPE_U8 ||
                                           ath_tensor_nbytes(&q[1].t) * 16 != ath_tensor_nbytes(&q->t))) {
            ath_log(ATH_LOG_ERROR, "tier: %s is not an MXFP4 weight followed by its scales", q->name);
            return ATH_ERR_FORMAT;
        }
        if (*k >= 3 || (*k < 2) != (q->role == ATH_ROLE_EXPERT_IN) || (dt != ATH_DTYPE_COUNT && q->t.dtype != dt)) {
            ath_log(ATH_LOG_ERROR, "tier: expert %d of layer %d is not gate, up, down in one dtype", q->expert, q->layer);
            return ATH_ERR_INVALID_ARG;
        }
        dt = q->t.dtype;
        p[((size_t)q->layer * 3 + (size_t)*k) * E + (size_t)q->expert] = q;
        (*k)++;
    }
    int32_t moe_layers = 0;
    for (int64_t l = 0; l < L; l++) {
        const ath_param *g = p[((size_t)l * 3 + 1) * E];   /* the first expert's up */
        if (!g)
            continue;
        nth[l] = moe_layers++;
        t->inter = g->t.shape[0];
        t->hidden = g->t.shape[1] * (dt == ATH_DTYPE_U8 ? 2 : 1);
        for (int64_t e = 0; e < E; e++)
            if (seen[l * E + e] != 3) {
                ath_log(ATH_LOG_ERROR, "tier: layer %lld lacks expert %lld", (long long)l, (long long)e);
                return ATH_ERR_INVALID_ARG;
            }
    }
    if (moe_layers == 0 || dt == ATH_DTYPE_COUNT)
        return ATH_ERR_UNSUPPORTED;
    /* the host and slot layout: Q8_0 regrouped (FP8 quantized to Q8_0 first,
     * or to bf16 when its matrices are not whole groups of 512), other dtypes
     * as they are */
    const bool whole = t->inter % ATH_Q8_0_R16_BLOCK == 0 && t->hidden % ATH_Q8_0_R16_BLOCK == 0;
    const bool q8 = dt == ATH_DTYPE_Q8_0 || (dt == ATH_DTYPE_F8_E4M3 && whole);
    const bool fp4 = dt == ATH_DTYPE_U8, split = q8 || fp4;   /* one arithmetic on both sides */
    const int32_t mats = 3 - t->first;
    const ath_dtype lay = fp4 ? ATH_DTYPE_MXFP4 : q8 ? ATH_DTYPE_Q8_0_R16 : dt == ATH_DTYPE_F8_E4M3 ? ATH_DTYPE_BF16 : dt;
    const size_t xb = ath_dtype_bytes(lay, t->inter * t->hidden);   /* one matrix, unpadded */
    if (dt == ATH_DTYPE_Q8_0 && !whole) {
        ath_log(ATH_LOG_ERROR, "tier: Q8_0 experts of %lld x %lld are not whole groups of 512", (long long)t->inter,
                (long long)t->hidden);
        return ATH_ERR_UNSUPPORTED;
    }
    const size_t mb = (ath_dtype_bytes(lay, t->inter * t->hidden) + ATH_DEV_ALIGN - 1) / ATH_DEV_ALIGN * ATH_DEV_ALIGN;
    t->expert_bytes = (uint64_t)mats * mb;

    /* how many slots per layer */
    uint64_t free_b = 0, total_b = 0;
    ATH_CHECK(ath_device_mem(d, &free_b, &total_b));
    const uint64_t avail = free_b > t->o.vram_reserve ? free_b - t->o.vram_reserve : 0;
    int64_t slots = (int64_t)(avail / ((uint64_t)moe_layers * t->expert_bytes));
    const uint64_t ring_b = (uint64_t)ATH_PLACE_RING * (uint64_t)mats * xb;   /* the ring of streamed experts */
    if (slots < E && split && t->o.stream_tokens > 0)
        slots = (int64_t)((avail > ring_b ? avail - ring_b : 0) / ((uint64_t)moe_layers * t->expert_bytes));
    if (t->o.slots >= 0 && t->o.slots < slots)
        slots = t->o.slots;
    slots = slots > E ? E : slots;
    /* Only Q8_0 and MXFP4 experts have one arithmetic order on the CPU and the
     * GPU (src/ops/q8_0.h, mxfp4.h): experts in another dtype go to the device whole,
     * or not at all, so that placement never changes a result (invariant 7) */
    if (slots < E && !split) {
        ath_log(ATH_LOG_ERROR, "tier: %s experts must all be in device memory (%lld of %lld per layer fit); only "
                "Q8_0 and MXFP4 experts can be split between the GPU and the CPU", ath_dtype_name(dt), (long long)slots,
                (long long)E);
        return ATH_ERR_UNSUPPORTED;
    }
    t->slots = (int32_t)slots;
    const bool all = slots == E;

    /* tables */
    t->layers = ath_arena_zalloc(a, (size_t)L * sizeof *t->layers, _Alignof(ath_moe_experts));
    /* the host mirror of the device's table in pinned memory: its copies
     * are queued without waiting (ath_place_update) */
    void *dh = NULL;
    if (ath_pinned_alloc(d, (size_t)(L * 3 * E) * sizeof *t->dev_host, &dh) == ATH_OK) {
        memset(dh, 0, (size_t)(L * 3 * E) * sizeof *t->dev_host);
        t->dev_host = dh;
    }
    t->host_tab = ath_arena_zalloc(a, (size_t)(L * 3 * E) * sizeof *t->host_tab, _Alignof(void *));
    t->on_dev = ath_arena_zalloc(a, (size_t)(L * E) + 1, 1);
    t->uses = ath_arena_zalloc(a, (size_t)(L * E) * sizeof *t->uses + 1, _Alignof(uint32_t));
    t->score = ath_arena_zalloc(a, (size_t)(L * E) * sizeof *t->score + 1, _Alignof(uint32_t));
    t->slot_of = ath_arena_alloc(a, (size_t)(L * E) * sizeof *t->slot_of + 1, _Alignof(int32_t));
    t->in_slot = ath_arena_alloc(a, (size_t)(L * (slots ? slots : 1)) * sizeof *t->in_slot, _Alignof(int32_t));
    t->copied = ath_arena_zalloc(a, (size_t)L * sizeof *t->copied, _Alignof(ath_event));
    t->moving = ath_arena_zalloc(a, (size_t)L, 1);
    if (!t->layers || !t->dev_host || !t->host_tab || !t->on_dev || !t->uses || !t->score || !t->slot_of ||
        !t->in_slot || !t->copied || !t->moving)
        return ATH_ERR_NOMEM;
    for (int64_t i = 0; i < L * E; i++)
        t->slot_of[i] = -1;
    for (int64_t i = 0; i < L * slots; i++)
        t->in_slot[i] = -1;

    /* 2026-12-23: a thread fewer than the CPUs, so that the one waiting for
     * the GPU keeps a core (with every CPU, a Mistral 5 decode ran at 83.5
     * tokens/s; with 5 to 7, 89 to 92: docs/STATUS.md) */
    const int32_t cpus = ath_pool_default_threads();
    ath_status st = ath_pool_init(&t->pool, cpus > 2 ? cpus - 1 : cpus, a);
    /* FP8 to Q8_0: one matrix in Q8_0 per task, before it is regrouped */
    const size_t q8b = dt == ATH_DTYPE_F8_E4M3 && q8 ? ath_dtype_bytes(ATH_DTYPE_Q8_0, t->inter * t->hidden) : 0;
    void *q8buf = NULL;
    if (st == ATH_OK && q8b && !(q8buf = ath_arena_alloc(a, q8b * (size_t)ath_pool_threads(&t->pool), 64)))
        st = ATH_ERR_NOMEM;
    /* host copies, unless every expert has a slot */
    if (st == ATH_OK && !all) {
        t->host_bytes = (size_t)moe_layers * (size_t)(mats * E) * mb;
        st = ath_pinned_alloc(d, t->host_bytes, &t->host_mem);
        if (st == ATH_OK) {
            const double t0 = now_s();
            fill_job j = {.t = t, .p = p, .lay = lay, .mb = mb, .q8 = q8buf, .q8b = q8b,
                          .release = t->host_bytes > (uint64_t)sysconf(_SC_PHYS_PAGES) / 2 * (uint64_t)sysconf(_SC_PAGESIZE)};
            ath_pool_run(&t->pool, ath_pool_threads(&t->pool), fill_task, &j);
            st = j.status;
            ath_log(ATH_LOG_INFO, "tier: %.2f GiB of %s experts in host memory as %s in %.1f s",
                    (double)t->host_bytes / 1073741824.0, ath_dtype_name(dt), ath_dtype_name(lay), now_s() - t0);
        }
    }
    /* slots, filled with the first experts of each layer; an event per
     * layer for its moves */
    if (st == ATH_OK && slots > 0)
        st = ath_dev_alloc(d, (size_t)(moe_layers * slots) * t->expert_bytes, &t->slot_mem);
    for (int64_t l = 0; st == ATH_OK && !all && l < L; l++)
        st = ath_event_create(d, &t->copied[l], false);
    if (st == ATH_OK && !all)
        st = ath_event_create(d, &t->tab_ready, false);
    if (st == ATH_OK)
        st = ath_dev_alloc(d, (size_t)(L * 3 * E) * sizeof(void *), &t->dev_tab);
    for (int32_t l = 0; st == ATH_OK && l < L; l++) {
        if (!p[((size_t)l * 3 + 1) * E])
            continue;
        for (int32_t s = 0; st == ATH_OK && s < slots; s++) {
            const int32_t e = s;
            for (int mx = t->first; st == ATH_OK && mx < 3; mx++) {
                void *dst = slot_addr(t, l, s, mx, mb);
                const size_t i = ((size_t)l * 3 + (size_t)mx) * E + (size_t)e;
                if (all) {
                    /* no host copies: from the checkpoint, regrouped on the way when Q8_0 */
                    if (lay != dt) {
                        if (!t->staging)
                            st = ath_pinned_alloc(d, mb, &t->staging);
                        if (st == ATH_OK)
                            st = copy_matrix(m, p[i], lay, q8buf, t->staging);
                        if (st == ATH_OK)
                            st = ath_copy(d, dst, t->staging, xb, ATH_STREAM_H2D);
                        if (st == ATH_OK)
                            st = ath_stream_sync(d, ATH_STREAM_H2D);
                    } else {
                        st = ath_copy(d, dst, p[i]->t.data, ath_tensor_nbytes(&p[i]->t), ATH_STREAM_H2D);
                    }
                } else {
                    st = ath_copy(d, dst, t->host_tab[((size_t)l * 3 * E) + (size_t)mx * E + (size_t)e], xb,
                                  ATH_STREAM_H2D);
                }
                t->dev_host[i] = dst;
            }
            t->slot_of[l * E + e] = s;
            t->in_slot[l * slots + s] = e;
            t->on_dev[l * E + e] = 1;
        }
        t->layers[l] = (ath_moe_experts){
            .n_experts = E, .inter = t->inter, .hidden = t->hidden, .dev_dtype = lay,
            .dev_tab = (const void *const *)((void **)t->dev_tab + (size_t)l * 3 * E), .host_dtype = lay,
            .host_tab = all ? NULL : t->host_tab + (size_t)l * 3 * E, .on_dev = t->on_dev + l * E,
            .uses = t->uses + l * E, .stats = t->stats,
        };
    }
    for (int64_t l = L - 1, next = -1; l >= 0; l--)   /* a pass runs the layers in order: the ring copies ahead */
        if (t->layers[l].dev_tab) {
            t->layers[l].next = next >= 0 ? &t->layers[next] : NULL;
            next = l;
        }
    if (st == ATH_OK)
        st = ath_copy(d, t->dev_tab, t->dev_host, (size_t)(L * 3 * E) * sizeof(void *), ATH_STREAM_H2D);
    if (st == ATH_OK)
        st = ath_stream_sync(d, ATH_STREAM_H2D);
    /* the bus (ops.h, ATH_MOE_BUS_PICK): host copies the device reads where
     * they are, in pinned memory (an address of the unified space, the same
     * for the GPU), so only when they have the slots' layout. Q8_0 regrouped
     * has it too and gives the same bits (engine_moe_placement), but twice
     * MXFP4's bytes per weight, and the device waits for them:
     * Qwen4 decoded slower with every share tried (2026-12-24: one user 80 ->
     * 50 tok/s, 4 users 114 -> 93 to 102), so MXFP4 only */
    if (st == ATH_OK && !all && lay == ATH_DTYPE_MXFP4 && t->o.bus > 0) {
        const size_t tb = (size_t)(L * 3 * E) * sizeof(void *);
        st = ath_dev_alloc(d, tb, &t->bus_tab);
        if (st == ATH_OK)
            st = ath_dev_alloc(d, tb, &t->bus_pass);
        if (st == ATH_OK)
            st = ath_copy(d, t->bus_tab, t->host_tab, tb, ATH_STREAM_H2D);
        if (st == ATH_OK)
            st = ath_copy(d, t->bus_pass, t->dev_host, tb, ATH_STREAM_H2D);
        if (st == ATH_OK)
            st = ath_stream_sync(d, ATH_STREAM_H2D);
        for (int64_t l = 0; st == ATH_OK && l < L; l++)
            if (t->layers[l].host_tab) {
                t->layers[l].bus_tab = (const void *const *)((void **)t->bus_tab + (size_t)l * 3 * E);
                t->layers[l].bus_pass = (const void **)((void **)t->bus_pass + (size_t)l * 3 * E);
                t->layers[l].bus = t->o.bus;
            }
    }
    if (st == ATH_OK)
        st = ath_moe_ws_create(&t->ws, d, &t->pool, t->o.cpu_tokens, m->n_experts_active, t->hidden, t->inter, a);
    if (st == ATH_OK && !all && split && t->o.stream_tokens > 0)
        st = ath_moe_ws_stream(t->ws, E, xb, mats, ATH_PLACE_RING, t->o.stream_tokens, ATH_PLACE_STREAM_MAX, a);
    if (st != ATH_OK) {
        ath_place_close(t);
        return st;
    }
    ath_log(ATH_LOG_INFO, "tier: %d of %lld experts per layer in device memory (%.2f GiB), %.2f GiB in host memory",
            t->slots, (long long)E, (double)((uint64_t)moe_layers * (uint64_t)slots * t->expert_bytes) / 1073741824.0,
            (double)t->host_bytes / 1073741824.0);
    return ATH_OK;
}

/* Put in the experts of layer l whose copies have finished: those holding
 * a slot that are not on the device yet. */
static void put_in(ath_placement *t, int32_t l)
{
    const int64_t E = t->n_experts;
    const size_t mb = t->expert_bytes / (uint64_t)(3 - t->first);
    for (int32_t e = 0; e < E; e++) {
        const int32_t s = t->slot_of[l * E + e];
        if (s < 0 || t->on_dev[l * E + e])
            continue;
        for (int mx = t->first; mx < 3; mx++)
            t->dev_host[((size_t)l * 3 + (size_t)mx) * E + (size_t)e] = slot_addr(t, l, s, mx, mb);
        t->on_dev[l * E + e] = 1;
        t->moved++;
    }
    t->moving[l] = 0;
}

void ath_place_age(uint32_t *score, uint32_t *uses, int64_t n)
{
    for (int64_t i = 0; i < n; i++) {
        score[i] += uses[i] * ATH_PLACE_USE - score[i] / 32;
        uses[i] = 0;
    }
}

bool ath_place_pick(const uint32_t *score, const int32_t *slot_of, const uint8_t *on_dev, int64_t n, int32_t *in,
                    int32_t *out)
{
    int32_t best = -1, worst = -1;
    for (int32_t e = 0; e < n; e++) {
        if (slot_of[e] < 0) {
            if (best < 0 || score[e] > score[best])
                best = e;
        } else if (on_dev[e] && (worst < 0 || score[e] < score[worst])) {
            worst = e;
        }
    }
    *in = best, *out = worst;
    return best >= 0 && worst >= 0 && score[best] > score[worst] + ATH_PLACE_MARGIN;
}

/* Choose up to opts.moves moves in layer l (ath_place_pick). The expert
 * going out leaves the tables now; the one coming in is copied later
 * (start_copies), after the table. Sets *started if it chose any. */
static void choose_moves(ath_placement *t, int32_t l, bool *started)
{
    const int64_t E = t->n_experts;
    int32_t best, worst;
    for (int32_t n = 0; n < t->o.moves && ath_place_pick(t->score + l * E, t->slot_of + l * E, t->on_dev + l * E, E,
                                                         &best, &worst); n++) {
        const int32_t s = t->slot_of[l * E + worst];
        for (int mx = t->first; mx < 3; mx++)
            t->dev_host[((size_t)l * 3 + (size_t)mx) * E + (size_t)worst] = NULL;
        t->on_dev[l * E + worst] = 0;
        t->slot_of[l * E + worst] = -1;
        t->slot_of[l * E + best] = s;
        t->in_slot[l * t->slots + s] = best;
        t->moving[l] = 2;   /* chosen, not copied yet */
        *started = true;
    }
}

/* The copies of layer l's chosen moves (the experts holding a slot and not
 * on the device), on the copy stream, then the layer's event. */
static ath_status start_copies(ath_placement *t, int32_t l)
{
    const int64_t E = t->n_experts;
    const size_t mb = t->expert_bytes / (uint64_t)(3 - t->first);
    for (int32_t s = 0; s < t->slots; s++) {
        const int32_t e = t->in_slot[l * t->slots + s];
        if (e < 0 || t->on_dev[l * E + e])
            continue;
        /* an expert's matrices follow each other in the slot and in host memory (fill_task): one copy */
        ATH_CHECK(ath_copy(t->d, slot_addr(t, l, s, t->first, mb),
                           t->host_tab[((size_t)l * 3 + (size_t)t->first) * E + (size_t)e], t->expert_bytes,
                           ATH_STREAM_H2D));
    }
    ATH_CHECK(ath_event_record(t->d, &t->copied[l], ATH_STREAM_H2D));
    t->moving[l] = 1;
    return ATH_OK;
}

ath_status ath_place_update(ath_placement *t)
{
    if (!t || !t->m)
        return ATH_ERR_INVALID_ARG;
    if (t->slots == t->n_experts || t->slots == 0)
        return ATH_OK;
    const int64_t E = t->n_experts, L = t->n_layers;
    bool changed = false, busy = false;
    for (int32_t l = 0; l < L; l++) {   /* the moves whose copies have finished */
        if (!t->moving[l])
            continue;
        bool done = false;
        ATH_CHECK(ath_event_done(t->d, &t->copied[l], &done));
        if (done) {
            put_in(t, l);
            changed = true;
        }
        busy = busy || !done;
    }
    const bool due = ++t->passes % t->o.period == 0;
    bool started = false;
    if (due)
        ath_place_age(t->score, t->uses, L * E);
    for (int32_t l = 0; l < L && due && !busy; l++)
        if (t->layers[l].host_tab)
            choose_moves(t, l, &started);
    if (!changed && !started)
        return ATH_OK;
    /* the table first, on the copy stream ahead of the moves' copies, and
     * the next pass waits for it alone (2026-12-23: queued on the compute
     * stream from pageable memory it waited behind the copies, 3.5 ms) */
    ATH_CHECK(ath_copy(t->d, t->dev_tab, t->dev_host, (size_t)(L * 3 * E) * sizeof(void *), ATH_STREAM_H2D));
    ATH_CHECK(ath_event_record(t->d, &t->tab_ready, ATH_STREAM_H2D));
    ATH_CHECK(ath_stream_wait(t->d, ATH_STREAM_COMPUTE, &t->tab_ready));
    for (int32_t l = 0; l < L && started; l++)
        if (t->moving[l] == 2)
            ATH_CHECK(start_copies(t, l));
    return ATH_OK;
}

void ath_place_close(ath_placement *t)
{
    if (!t || !t->d)
        return;
    ath_device_sync(t->d);
    ath_moe_ws_free(t->ws);
    for (int32_t l = 0; t->copied && l < t->n_layers; l++)
        ath_event_destroy(t->d, &t->copied[l]);
    ath_event_destroy(t->d, &t->tab_ready);
    ath_pinned_free(t->d, t->dev_host);
    ath_dev_free(t->d, t->slot_mem);
    ath_dev_free(t->d, t->dev_tab);
    ath_dev_free(t->d, t->bus_tab);
    ath_dev_free(t->d, t->bus_pass);
    ath_pinned_free(t->d, t->host_mem);
    ath_pinned_free(t->d, t->staging);
    ath_pool_free(&t->pool);
    memset(t, 0, sizeof *t);
}
