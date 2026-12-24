# Work for the device while the CPU computes, and no waiting on the runtime

2026-12-24, the second of three steps after `../2026-12-24-generation/` (the first: `../2026-12-24-expert-cache/`). RTX 5080, Ryzen 7 9800X3D, `--weights q8_0`.

## Result

Decode, tokens per second, median [min-max]; one user on `athanor serve --ctx 8192 --parallel 1`, greedy, 256 tokens, `../2026-12-24-generation/genbench.py`:

| | new text, step 1 | new text, now | repeated, step 1 | repeated, now |
| --- | --- | --- | --- | --- |
| Qwen4 | 89.7 [83.9-97.4] | **102.4** [96.6-107.8] | 95.2 [93.9-99.2] | **108.5** [107.4-112.1] |
| Mistral 5 | 90.8 [88.2-92.7] | **93.4** [91.0-95.4] | 92.8 [90.0-95.1] | **94.7** [93.8-96.7] |
| Mistral 5, `--mtp` | 92.5 [77.3-96.4] | 93.2 [88.8-97.6] | 94.7 [82.3-105.8] | 98.0 [88.4-104.4] |

(Mistral 5 with `--mtp` was measured with a defect found later the same day: every answer took the first request's sampling, and the presence penalty was left out. `../2026-12-24-qwen4-mtp/` has the figures after the fix.)

`athanor bench`, Qwen4, 128 tokens, 5 runs, one change after the other:

| | prose, 0.79 experts per layer on the CPU | question, 1.40 |
| --- | --- | --- |
| step 1 | 105.6 | 89.0 |
| the shared expert after the routed ones start | 107.8 | 91.7 |
| the bell instead of the runtime's host call | 112.0 | 95.2 |
| the n-gram rows read by a kernel, an expert moved in one copy | 115.6 | 101.8 |
| the embedding queued before the n-gram rows | 116.5 | 102.4 |

The bench after 4096 tokens gives 118.2 (112.6 after step 1, 117.0 this morning).

## What changed

1. **The shared expert beside the wait** (`src/models/qwen4/forward.c`, `moe`): the router first, then the CPU's share starts and the device computes its routed experts and the shared one. With an expert away the device used to wait about 50 us per layer with nothing to do. On the same stream: on a stream of its own (as Mistral 5's, whose mixer is a larger piece of work) the forks cost more than they gave where few experts are away (-1%), so `ath_moe_experts_begin` takes the choice.
2. **The bell** (`ath_moe_record_begin`, `ath_moe_serve`, `src/ops/ops.h`): in a recorded step a kernel writes the choices, and the activations when an expert is away, to pinned memory and raises a count; the thread that launched the step, idle until now, waits for it, computes with the pool, and answers with another count that the merge kernel waits for, only if it needs the CPU. Before: two copies, a host call through the runtime's threads, an event. One expert on the CPU took 65 us of work and 88 us from the router's end to its result. Both sides give up after a bound (10 s, 20 s).
3. **The n-gram rows** (Qwen4) went to the device by a 4 KB copy that waited in the copy engine behind the experts the tier was moving, about 20 MB per token: the device stood still for 0.46 ms between tokens. A kernel reads them in pinned memory now (`ath_embed` with the rows as its table), an expert's matrices lie one after the other in host memory and move in one copy, and the embedding is queued before the rows' side stream: 0.08 ms.

**Measured, not kept**: a pool whose threads stay awake between runs. With the runtime's host calls it took the cores the runtime needs (107.6 to 71.8 at 300 us); with the bell it gives 1%, for a more delicate pool and busy cores.

## Checks

Placement does not change results: `engine_moe_placement` on Qwen4, 0 of 12,912,640 logits differ. `engine_seqs` 0 on both models. `gpu_moe_split` has 40 replays with bells and the experts elsewhere each time, the same bits. 151 of 151 cases of the suite; `test_net` 12 passed, and its same answers one at a time and with slots on both real models.
