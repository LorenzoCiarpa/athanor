# src/infer

The inference engine. Decode at batch 1 is limited by memory bandwidth, so the goal is to read every byte of weights once per token and nothing else. Introduced in step 8.

**On the `cpu-only` line** (`docs/PLAN.md` §11) only `spec.c` exists (step C6, from step 13 on `main`): speculative decoding with the model's draft head on the CPU, over the contract alone (`ath_model_forward` with `ath_batch.hidden`, `ath_model_draft`).

- `ath_spec_open` (a decoder for a state, a pool and a sampler), `ath_spec_head` (the guess over the ids [0, n) and those of the sequence; `athanor chat` and `bench` use n = 32768), `ath_spec_feed` (a prompt through the main model and the draft head), `ath_spec_begin` (the first token of an answer and its guess), `ath_spec_step` (one pass: the pending tokens and the guess; one or two tokens out), `ath_spec_close`.
- The tokens are those of plain decoding with the same sampler and uniform numbers: a pass of two or three tokens gives each row the bits of a pass of one, and `ath_spec_step`'s `next` gives the second token its number only when plain decoding would choose one (an end of text or a token limit stop it). A rejected guess restores the convolution and recurrent states and the draft head's input from copies; the chosen token runs with the next pass (three tokens; two pending tokens and a second rejection run the two at once).
- Counts: passes, guesses, guesses kept, reruns, and the seconds in the main model's passes and in the draft head.

The table below is the plan for `main`.

| File | Content | Step |
| --- | --- | --- |
| `engine.c` | load → placement → warm-up (graph capture) → prefill/decode loop | 8–10 |
| `state.c` | per-sequence state allocated from the model's `state_specs`: paged KV cache, recurrent and conv states; snapshots for prefix reuse; on-disk persistence of prefix snapshots (hash of token prefix → KV pages + recurrent and conv state), with a size budget and LRU eviction | 8, 14 |
| `sched.c` | request queue, small continuous batching for the server | 13 |
| `tier.c` | MoE expert placement across VRAM, pinned RAM, RAM and disk; usage statistics; copy-or-compute-on-CPU cost model; router-ahead prefetch | 12 |
| `spec.c` | speculative decoding with the MTP head | 13 |

## Sequence state

| Layer type | State | Size vs context |
| --- | --- | --- |
| Full attention (one in four) | paged KV cache, quantizable | linear |
| Gated DeltaNet (three in four) | recurrent matrix per head + conv state | constant |

Hybrid models make prefix snapshots small: three layers in four keep a fixed-size recurrent and conv state, and only the attention layers keep KV pages that grow with the prefix. A snapshot saved on disk survives a restart, so a harness that resends a long system prompt and tool list resumes it instead of recomputing it (step 14).

## MoE placement

| Tier | Holds |
| --- | --- |
| VRAM | dense part, shared experts, hottest routed experts (budgeted cache: learned pin set + LRU) |
| Pinned RAM | staging ring for asynchronous copies |
| RAM / page cache | remaining experts; may be computed on CPU instead of copied |
| Disk | everything else, read asynchronously |

When an expert is not in VRAM, `tier.c` chooses between copying it and computing it on the CPU using measured PCIe bandwidth, RAM bandwidth and CPU throughput: in decode the CPU often wins, in prefill the GPU does. Placement never changes results.

## Interfaces

C API in `include/athanor.h` (load, session, prefill, decode, sample, free); `athanor chat`; `athanor serve` through `src/net`.
