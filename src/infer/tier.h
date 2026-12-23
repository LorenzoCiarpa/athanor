/* tier.h: where the routed experts of a MoE model live (step 12).
 *
 * A model larger than the GPU keeps its routed experts in RAM and a share
 * of them in device memory. Qwen3.6-35B-A3B in Q8_0 has 10,240 experts of
 * 3.34 MB (34.2 GB) beside 2.6 GB of other weights: the other weights go to
 * the device (the engine's copies), every expert is read once into host
 * memory, regrouped for the CPU (ATH_DTYPE_Q8_0_R16), and as many as the
 * device's memory allows get a slot there, the same number in every MoE
 * layer. A forward pass computes the experts in slots on the GPU and the
 * others on the CPU, with the same bits (src/ops/moe.c; invariant 7).
 *
 * The slots follow use: the CPU's share counts how often each expert is
 * chosen, and between passes (ath_place_update) the most used experts of a
 * layer move into its slots, a few at a time. A move copies the expert into
 * the slot over the bus and then changes two tables, the one in device
 * memory that the kernels read and the host flags the CPU reads; no pass
 * is running then, so a captured decode step simply sees the new places.
 *
 * Since 2026-12-22 (PLAN §12, item B) the device never waits for a move. A
 * move takes the least used expert out of its slot at once (the CPU
 * computes it from then on), copies the new one into the slot on the copy
 * stream while the passes go on, and puts it in at the first update after
 * its layer's copies have finished. The counts are the decoder's only: a
 * prompt's choices (counted on the device beside the sort of a streamed
 * pass, then added in, 2026-12-22) made the slots worse, as prompts choose
 * other experts than the tokens decoded after them (docs/STATUS.md).
 *
 * Only Q8_0 and MXFP4 experts are split between the GPU and the CPU: their
 * two paths share one arithmetic order (src/ops/q8_0.h, mxfp4.h). Experts in another dtype
 * must all fit in device memory (ATH_ERR_UNSUPPORTED otherwise).
 *
 * When the host copies take more than half of the machine's memory (Mistral
 * 5: 48 of 59 GB), the checkpoint's pages are dropped as they are copied:
 * the two do not fit together.
 *
 * Pipeline code: devices, memory, copies through backend.h, computation
 * through ops.h (invariant 11). Which params are experts, and of which
 * layer, comes from the contract (roles, layer, expert), never from names.
 */
#ifndef ATH_TIER_H
#define ATH_TIER_H

#include "backend/backend.h"
#include "model/model.h"
#include "ops/ops.h"

typedef struct {
    uint64_t vram_reserve;   /* device memory left free for states and working memory;
                              * 0: ATH_PLACE_RESERVE                                        */
    int32_t  slots;          /* experts per layer in device memory; -1: as many as fit     */
    int64_t  cpu_tokens;     /* tokens per chunk of the CPU's share; 0: 512                */
    int32_t  period;         /* passes between two updates of the slots; 0: 4              */
    int32_t  moves;          /* moves per layer and update at most; 0: 2                   */
    bool     draft;          /* the draft head too (step 13): the engine copies its params
                              * and places its layers' experts like the others             */
    bool     dense_q8;       /* the dense matmul weights in Q8_0 on the device (step 16):
                              * ath_engine_dense_q8 says which; the others as stored      */
    int64_t  stream_tokens;  /* passes of at least this many tokens (prompts) copy the
                              * experts away from the device into a ring there and compute
                              * them on the GPU, the same bits (step 17); 0:
                              * ATH_PLACE_STREAM_TOKENS; -1: never                         */
    int32_t  bus;            /* 2026-12-23: percent of the experts away from the device
                              * that short passes read over the bus (ops.h,
                              * ATH_MOE_BUS_PICK), MXFP4 only; 0: ATH_PLACE_BUS; -1: none   */
    bool     embed_dev;      /* 2026-12-23: the embedding table on the device; otherwise,
                              * for a model with routed experts, in pinned host memory,
                              * its rows read over the bus (one per token) and its room
                              * given to experts                                           */
} ath_place_opts;

#define ATH_PLACE_RESERVE ((uint64_t)2 << 30)   /* 2 GiB */
#define ATH_PLACE_STREAM_TOKENS 64              /* below, the CPU's share is cheaper     */
#define ATH_PLACE_RING 96                       /* experts in the ring: chunks of 16      */
#define ATH_PLACE_STREAM_MAX 4096               /* tokens of one streamed pass at most    */
/* The bus's percent by default: none since the experts run beside the
 * mixer (2026-12-23): its reads then slow the mixer's kernels more than
 * they save (STATUS); 50 was best before. */
#define ATH_PLACE_BUS 0

typedef struct {
    const ath_model  *m;
    const ath_device *d;
    ath_place_opts     o;
    int32_t           n_layers, n_experts, slots;   /* slots per MoE layer                  */
    int64_t           inter, hidden;
    uint64_t          expert_bytes;                 /* one expert's matrices                 */
    const int32_t    *nth;                          /* [n_layers]: which MoE layer it is     */
    int32_t           first;                        /* its first one: 0 gate, or 1 up (MXFP4)  */
    ath_moe_experts  *layers;                       /* [n_layers], for ath_exec.experts      */
    const void      **host_tab;                     /* [n_layers][3 n]                       */
    void            **dev_host;                     /* [n_layers][3 n]: host mirror of dev,
                                                     * pinned                                */
    void             *dev_tab;                      /* device [n_layers][3 n]                */
    uint8_t          *on_dev;                       /* [n_layers][n]                         */
    uint32_t         *uses;                         /* [n_layers][n]                         */
    ath_event        *copied;                       /* [n_layers]: a layer's moves copied     */
    ath_event         tab_ready;                    /* the device's table copied (2026-12-23) */
    uint8_t          *moving;                       /* [n_layers]: its moves wait for copied  */
    int32_t          *slot_of;                      /* [n_layers][n]: slot or -1             */
    int32_t          *in_slot;                      /* [n_layers][slots]: expert or -1       */
    void             *slot_mem;                     /* device: [n_layers][slots] experts     */
    void             *host_mem;                     /* the regrouped host copies (mmap)      */
    size_t            host_bytes;
    void             *staging;                      /* pinned: one expert in Q8_0, for moves */
    ath_pool          pool;                         /* the CPU's threads                     */
    ath_moe_ws       *ws;
    int64_t           passes;                       /* updates seen, for the period          */
    uint64_t          moved;                        /* experts moved into slots so far       */
    uint64_t          stats[3];                     /* choices the CPU's share saw, those it
                                                     * computed and those it left to the bus,
                                                     * over every layer (the experts' stats) */
    void             *bus_tab, *bus_pass;           /* device [n_layers][3 n]: the bus's     */
} ath_placement;

/* Place the routed experts of m on device d: every expert read into host
 * memory (regrouped for the CPU when Q8_0), slots in device memory for as
 * many as fit after the reserve (or opts->slots), filled with the first
 * experts of each layer. Bookkeeping in a, which must outlive the tier.
 * ATH_ERR_UNSUPPORTED for a model without routed experts. */
ath_status ath_place_open(ath_placement *t, const ath_model *m, const ath_device *d, const ath_place_opts *opts,
                         ath_arena *a);

/* Between passes, with no work of a pass left on the device: put in the
 * experts whose copies have finished; then, every opts->period calls, and
 * when no move is still copying, start moving the most chosen experts of
 * each layer into its slots (at most opts->moves per layer); and age the
 * counts. */
ath_status ath_place_update(ath_placement *t);

/* Wait for the device, free the slots, the host copies and the threads. */
void ath_place_close(ath_placement *t);

#endif /* ATH_TIER_H */
