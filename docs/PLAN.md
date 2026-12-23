# Plan

Order of work: inference first, because every later stage reuses the forward pass; quantization second, because abliteration and training consume and produce quantized weights; abliteration third, a forward-only pipeline plus weight editing; training last, because it needs a backward pass for every kernel.

Within inference, the first five steps run on the CPU only. They produce a slow but obviously correct reference implementation that every GPU kernel is later checked against, and they are the first chapter of the course.

## 1. Decisions

| Decision | Choice | Status |
| --- | --- | --- |
| Name | athanor; binary `athanor`; prefix `ath_`; container extension `.ath` | decided |
| Languages | C11 host code; CUDA C kernels compiled by nvcc and, through `compat.h`, by hipcc | decided |
| Source layout | by layer, then by language: portable C at the root of a module, CUDA C in its `cuda/` folder (one source for nvcc and hipcc); `hip/` for kernels whose AMD form cannot share the source and `metal/` for a Metal port, only if needed (`src/backend/README.md`, Source layout). Pipelines hold no GPU code: a kernel they need is an op (AGENTS.md invariant 11) | decided 2026-11-25, before step 9, at the maintainer's request |
| Dependencies | libc, libm, pthreads, POSIX, CUDA toolkit, ROCm; Python only for golden data | decided |
| License | MIT | decided |
| Model family | Qwen hybrid line (Qwen3.5 / 3.6 / 3.8) | decided |
| First model | Qwen3.5-0.8B, directly (no classic Qwen3 bring-up) | default, revisit if blocked |
| Dense GEMM | cuBLASLt / hipBLASLt behind `ops/matmul`; own kernels for GEMV, quantized and fused paths; replace vendor GEMM only where a benchmark shows a gain | decided at step 10 (2026-11-25): cuBLASLt kept, with its heuristic's first algorithm. Measured: its prompt GEMMs run at 106 to 145 TFLOPS on the RTX 5080; timing its candidates would gain 0 to 9% per shape but make the bits depend on the timings; adding the residual in its epilogue changes the rounding (`src/ops/README.md`, Prompt kernels) |
| Build system | plain Makefile | default |
| Binary | one `athanor` binary with subcommands | decided |
| Docs language | English | decided |
| Scope | engine + server; no agent harness (no tool execution, agent loop, conversation memory or UI; tool rendering and parsing are in scope). CHANGE-001, 2026-11-24 | decided |
| Step 12 weights | Q8_0, read from a GGUF file (Unsloth's `Qwen3.6-35B-A3B-Q8_0.gguf` with the MTP layer, the file Strata uses): a GGUF reader for F32, F16, BF16 and Q8_0 in `src/core`, and Q8_0 as the first quantized block format. The other formats (Q1) and GGUF import and export (Q6) stay in phase 2 | decided 2026-11-25, at the start of step 12, at the maintainer's request (`docs/STATUS.md`, step 12 decisions) |
| Invariant 7 across devices | the CPU and GPU expert paths give the same bits: one canonical arithmetic order for routed experts (AGENTS.md invariant 7, option (b) of the step 7 open question) | decided 2026-11-25, at the start of step 12, at the maintainer's request |
| Step 14 weights and KV | Qwen3.5-9B from Unsloth's Q8_0 GGUF (its bf16 weights do not fit 16 GB); an int8 KV cache with a scale per token and head, beside bf16 (`docs/STATUS.md`, step 14 decisions); refined after measuring it to a scale per 32 values of a row (a scale per row cost 2.4 times the bf16 noise) | decided 2026-11-26, at the start of step 14, at the maintainer's request; refined the same day |
| Order after phase 1 | after step 14, before phase 2: a phase of analysis and optimization of everything built, measured against the other engines on this machine (vLLM, Strata, Bonsai and others) until athanor is as fast or faster; then larger models; then streaming weights from disk, with the larger models. Phase 2 (quantization) and the later phases follow | decided 2026-11-26, at the maintainer's request; amended 2026-12-22: the gpu-only line's steps 15 to 18 come first (Order of the gpu-only line) |
| Model scope (from step 15) | the GPU line keeps two models: Qwen3.5-0.8B and Qwen4-35B-A3B from its official FP8 checkpoint (`Qwen/Qwen4-35B-A3B-FP8`); Qwen3.5-9B and Qwen3.6-35B-A3B removed from the machine; the ladder of §3 stays as history | decided 2026-12-22, at the maintainer's request |
| Branches (from step 15) | `main` (steps 1–14; step 14 merged by fast-forward), `gpu-only` (the GPU line's working branch from step 15), `cpu-only` (the end of step C11, the last state of the CPU line: §11); the step branches and the C branches deleted | decided 2026-12-22, at the maintainer's request |
| Porting from the cpu-only line | by choice, not by merge (48 files changed on both lines since the fork at the end of step 5): Qwen4 (C9, C10), FP8 and mapped files in the core, dense weights in Q8_0 on request (C11.3), the CPU experts at the memory's rate (C11.4) for tiering, speculative decoding without reruns, with chains and a partial-vocabulary guess (C6.5, C7). Not ported: the dense CPU fast paths (C1–C5) and the CPU line's numerics as a whole (§12) | decided 2026-12-22, at the maintainer's request |
| Canonical order of Qwen4's routed experts (invariant 7) | the cpu-only line's FP8 order (C11: FP8 to bf16 exactly, the bf16 dot product in the pairs of VDPBF16PS, one scale per block of 128), followed by the CPU fast path and emulated by the GPU decode kernel; a prompt that computes every expert on the GPU is free of it (`docs/proposals/optimization-phase.md`, 2.1); step 12's Q8_0 order is unchanged | decided 2026-12-22, at the maintainer's request |
| Order of the gpu-only line | step 15 (two models), 16 (Qwen4, CPU side), 17 (Qwen4 on the GPU), 18 (speculative decoding on the GPU), then the optimization phase (`docs/proposals/optimization-phase.md`) on the two models | decided 2026-12-22, at the maintainer's request |

## 2. Assumptions

| Item | Assumption | Status |
| --- | --- | --- |
| Development GPU | NVIDIA RTX 5080, 16 GB, Blackwell (`sm_120`) | confirmed |
| AMD GPU | none yet; needed from step 11 | open: a second card with more VRAM (24–32 GB Radeon) would cover AMD support and larger models |
| System RAM | 64 GB DDR5 | to confirm |
| CPU | AM5 platform (Zen 4 / Zen 5, AVX-512) | to confirm the exact model |
| OS | Linux first | confirmed |

## 3. Model ladder

Weight memory, weights only (estimates; about 4.5 effective bits for 4-bit formats):

| Model | Type | bf16 | ~4-bit | Role |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | dense hybrid | 1.6 GB | 0.5 GB | CPU reference, first GPU model; full FT, pre-training configs, abliteration and quant experiments |
| Qwen3.5-2B | dense hybrid | 4 GB | 1.1 GB | main teaching model; full FT with 8-bit optimizer |
| Qwen3.5-4B | dense hybrid | 8 GB | 2.3 GB | QLoRA; full FT with hot/cold layout |
| Qwen3.5-9B | dense hybrid | 18 GB | 5 GB | headline: 4-bit inference in VRAM; full FT on 16 GB with hot/cold |
| Qwen3.6-27B / Qwen3.8-27B | dense hybrid | 54 GB | 15 GB | inference with partial offload |
| Qwen3.6-35B-A3B | MoE hybrid, 3B active | 70 GB | 20 GB | MoE step; direct comparison with Strata |
| Qwen3.5-122B-A10B | MoE hybrid | 244 GB | 69 GB | streaming from RAM and disk (stretch) |
| Qwen3.8-Flash-Next | MoE 125B, 6B active, extra blocks | — | — | separate milestone |

Training memory on 16 GB, weights plus optimizer, before activations:

| Model | Standard mixed-precision AdamW (16 B/param) | athanor plan |
| --- | --- | --- |
| 0.8B | 12.8 GB, tight | 8-bit AdamW or bf16 master with stochastic rounding: about 5 GB |
| 2B | 32 GB, does not fit | 8-bit states + bf16 master: about 12 GB, or hot/cold |
| 4B / 9B | 64 / 144 GB | hot/cold: cold blocks in 4-bit in VRAM, bf16 master in RAM, one hot block with full AdamW |

## 4. Phase 0–1: foundations and inference

| Step | Deliverable | Main files | Gate |
| --- | --- | --- | --- |
| 1 | Core and `athanor inspect` | `src/core/*`, `tools/athanor.c`, `Makefile` | lists every tensor of Qwen3.5-0.8B with dtype, shape and size; `make test` green |
| 2 | Contract and family loading | `src/model/model.h`, `registry.c`, `src/models/qwen35/config.c`, `weights.c` | every tensor bound to a param with role, layer and flags; layer schedule printed; vision-encoder tensors bound with `ATH_P_UNUSED`; any other unbound tensor is an error (added by CHANGE-001, 2026-11-24) |
| 3 | CPU reference ops and golden harness | `src/ops/*.c`, `src/backend/cpu.c`, `tests/golden/dump.py`, `tests/test_ops.c` | every op within tolerance of golden tensors on real weights |
| 4 | CPU forward | `src/models/qwen35/forward.c` | logits match the reference implementation on fixed prompts |
| 5 | Tokenizer, sampling, CPU chat | `src/text/bpe.c`, `unicode.h`, `src/models/qwen35/text.c` (`pretokenize`, `chat` with tool definitions, `parse`), `src/ops/sample.c` | exact token round-trip on a corpus; first chat, slow and correct; rendered prompts byte-identical to the reference chat template for a fixture set with and without tools; parser fixtures pass (added by CHANGE-001) |
| 6 | GPU backend | `src/backend/gpu.cu`, `compat.h` (in `src/backend/cuda/` since 2026-11-25) | allocation, copies, streams, events, timing on CUDA |
| 7 | GPU ops, one by one | `src/ops/*.cu` (in `src/ops/cuda/` since 2026-11-25) | every kernel matches its CPU reference |
| 8 | Sequence state and engine | `src/infer/state.c`, `engine.c` | GPU chat in bf16; greedy output identical to reference for 256 tokens on 50 prompts |
| 9 | Fast decode and bench | fused GEMV, graph capture, GPU sampling, `athanor bench` | decode tok/s ≥ llama.cpp at batch 1, same model, precision and GPU |
| 10 | Fast prefill | tiled attention, chunked Gated DeltaNet, GEMM path | prefill within 15% of vLLM for a single request |
| 11 | HIP build | Makefile `hip` target, `compat.h` coverage | all tests green on AMD; performance report published. Postponed 2026-11-25 at the maintainer's request until AMD hardware is available (§2); step 12 goes first |
| 12 | MoE and tiering | `src/ops/moe.*`, `src/infer/tier.c`, CPU `_fast` expert path | Qwen3.6-35B-A3B decode ≥ Strata on the same machine and quantization |
| 13 | Server and MTP | `src/net/*`, `src/infer/spec.c` | works with Claude Code, Codex CLI and OpenCode; speculative-decoding speedup reported; tool-calling conformance: multi-turn sessions with tool calls succeed with Claude Code, OpenCode and Codex CLI on a fixed task set (added by CHANGE-001) |
| 14 | Long context | KV quantization, state snapshots for prefix reuse; persistent prefix snapshots on disk keyed by a hash of the token prefix (added by CHANGE-001) | 128k context on Qwen3.5-9B in 16 GB; resume after restart; snapshot size reported per context length |

Steps 1–5 need no GPU. Steps 1–9 use bf16 weights and one simple 8-bit format at most; quantization proper is phase 2.

## 5. Phase 2: quantization

| Milestone | Deliverable | Gate |
| --- | --- | --- |
| Q1 Formats | block formats 2–8 bits with scales, FP8 e4m3 block, NVFP4, MXFP4; `.ath` container | dequant round-trip tests; GEMV and GEMM per format on CUDA and HIP |
| Q2 Importance RTN | rounding weighted by activation statistics from calibration | KL vs bf16 ≤ llama.cpp imatrix quant of equal size |
| Q3 GPTQ / AWQ class | layer-by-layer PTQ on 16 GB with streamed calibration | KL and perplexity ≤ GGUF of equal size |
| Q4 Mixed precision | per-tensor format choice under a size budget, solved as a knapsack over measured damage | Pareto curve beats fixed recipes |
| Q5 Blackwell FP4 | NVFP4 tensor-core GEMM on `sm_120` | prefill speedup with KL reported |
| Q6 Interop | GGUF import and export | round-trip with llama.cpp |

## 6. Phase 3: abliteration

| Milestone | Deliverable | Gate |
| --- | --- | --- |
| A1 Capture | residual capture through `on_residual`, streamed to disk | per-layer means for two prompt sets on Qwen3.5-2B |
| A2 Directions | difference of means, projected variant, multi-direction (SVD), layer selection | reproduces published directional-ablation results |
| A3 Editing | orthogonalize every `ATH_P_WRITES_RESIDUAL` param, including every expert; norm-preserving option | edited model passes structural checks |
| A4 Search | multi-objective search (refusal rate, KL) over layer range, strength, direction | Pareto front; ≤ Heretic on both metrics on the same model |
| A5 Eval and export | refusal metric, KL, capability suite (math first); export bf16, `.ath`, GGUF; model card section | report from `athanor ablit eval` |

## 7. Phase 4: training

| Milestone | Deliverable | Gate |
| --- | --- | --- |
| T1 Backward | backward for every op, chunked cross-entropy fused with lm_head | gradient checks vs reference on every op |
| T2 LoRA | LoRA on bf16 base, 0.8B and 2B | loss curve matches a reference trainer |
| T3 QLoRA | frozen base in athanor 4-bit formats | VRAM and step time ≤ Unsloth on Qwen3.5-4B |
| T4 Full FT small | AdamW, 8-bit AdamW, Muon; bf16 master with stochastic rounding | full FT of Qwen3.5-2B on 16 GB |
| T5 Hot/cold full FT | cold blocks quantized in VRAM, master in RAM, one hot block with full AdamW | full FT of Qwen3.5-9B on 16 GB, quality reported |
| T6 Memory planner | per-layer precision, recomputation, offload and grouping as a small mixed-integer program | never OOMs; within 10% of best manual config |
| T7 QAT | quantization-aware fine-tuning, NVFP4 matmuls in training | beats PTQ of the same format on KL |
| T8 Pre-training | 100M–1B configs of the same architecture from scratch | reproducible loss curve on a public dataset |
| T9 MoE fine-tuning | LoRA on attention, block-wise expert updates with tiering | Qwen3.6-35B-A3B fine-tune on one GPU + RAM |
| T10 RL | GRPO with verifiable rewards, rollouts from the engine | reward improves on a math task with a 2B model |

## 8. Performance references

| Reference | Meaning for athanor | Same model? |
| --- | --- | --- |
| Strata | MoE inference with VRAM/RAM/SSD placement | yes: Qwen3.6-35B-A3B, Qwen3.8-Flash-Next |
| DwarfStar (ds4) | design quality: specialization, per-component quantization, small C code | possibly yes on Qwen3.8-Flash-Next (verify); otherwise compared through llama.cpp. Checked 2026-11-24: the ds4 README (commit `5379c1c`, 2026-10-19) lists Qwen3.8 Flash Next on Metal and CUDA, with its own Q2 and Q4K weights; still to verify by running it when that model enters scope |
| Unsloth | training memory and speed | yes: Qwen3.5 sizes |
| llama.cpp, vLLM | decode and prefill baselines | yes |
| Heretic | abliteration quality and time | yes |

Gates are measured, not promised; every comparison records the competitor's version.

## 9. Risks

| Risk | Mitigation |
| --- | --- |
| Gated DeltaNet kernels (chunked forward; backward for training) are the hardest code | the recurrent CPU reference from step 4 is the golden path; port the chunked form from flash-linear-attention and llama.cpp as references |
| The family moves fast | block library per layer type; new releases add ops, not rewrites |
| No AMD hardware | second-GPU decision; cloud runner as fallback |
| One-person bandwidth | narrow scope, published gates, contributor-friendly issues per step |
| Qwen3.5 models are multimodal | text path only; vision encoder is a later milestone; its tensors are bound with `ATH_P_UNUSED`, never silently ignored (CHANGE-001) |
| Name shared with unrelated projects (AI dev tools, MU* frameworks) | clear tagline and repository description |

## 10. Open decisions

1. Second GPU: AMD with more VRAM, or a second NVIDIA.
2. Primary on-disk format: `.ath` only, or GGUF as an equal citizen.
3. When Qwen3.8-Flash-Next enters scope.
4. Qwen4's dense weights on the GPU: bf16 or Q8_0 (`docs/STATUS.md`, Open questions). Proposed 2026-12-22: both by `--weights`, bf16 first, Q8_0 by default once a Q8_0 prompt runs on the tensor cores. To settle before step 17.

## 11. The cpu-only line

Described in §11 of `docs/PLAN.md` on the branch `cpu-only` (steps C1 to C11, 2026-12-16 to 2026-12-19). It forked from `main` at the end of step 5 and will not be merged; §12 lists what the GPU line takes from it.

## 12. The gpu-only line

Decided 2026-12-22, at the maintainer's request. The branch `gpu-only` continues `main` at the end of step 14 with two models, Qwen3.5-0.8B and Qwen4-35B-A3B, and takes from the cpu-only line what serves the GPU. Since they forked, the two lines changed 48 of the same files (`forward.c`, `matmul.c`, `attn.c`, `spec.c`, `bench.c`, `model.h`, `ops.h` among them), and the cpu-only line rewrote parts of step 13 on its own: each piece comes over by hand, with its tests, not by merge.

What comes over, and why:

| From | What | What it gives the GPU line |
| --- | --- | --- |
| C9, C10 | Qwen4: FP8 in the core, the family `qwen4`, its contract, golden data layer by layer, tiny checkpoints, chat encoding, its MTP head | the CPU references and tests of invariant 4 for every Qwen4 op; the GPU kernels are what remains |
| C11.4, C5 | the FP8 experts at the memory's rate (a table per block of scale, prefetch, panels in a mapped file), the pool with fewer wake-ups | MoE decode with tiering: the CPU reads its experts at about 43 GB/s today and the GPU waits for it in every layer (`docs/proposals/optimization-phase.md`, 2.5) |
| C11.3 | dense weights in Q8_0 on request (`ath_model_quantize`, the KL gate) | on Qwen4, VRAM for experts and half the bytes per decoded token (open decision 4) |
| C6.5, C7 | speculative decoding without reruns, chains of adaptive length, a guess over part of the vocabulary | +36 % on the CPU line; `src/infer/spec.c` here still reruns and verifies one guess per pass |
| C11.5, core | the n-gram rows prefetched; files written whole and mapped with page hints | Qwen4's n-gram table (about 20 GB) stays in host memory |
| bench | `--weights q8_0`, `--cold`, a suite in one session | comparable measurements |

Not ported: the dense CPU fast paths (C1 to C5) and the CPU line's numerics as a whole (C2, C4). Here the CPU runs the references, the tests and the routed experts only; the dense weights never run on it.

| Step | Deliverable | Main files | Gate |
| --- | --- | --- | --- |
| 15 | Two models | `docs/`, `tests/` (`test_long`, the 9B's and the 35B's records), module READMEs | `make test` and `make cuda test` (also `DEBUG=1`) green with only Qwen3.5-0.8B and Qwen4-35B-A3B on the machine; every test that read a removed model moved, kept on tiny checkpoints or dropped, each recorded; the long-context gate on Qwen3.5-0.8B |
| 16 | Qwen4, CPU side | `src/core/{tensor,safetensors,file}.c`, `src/model/model.h`, `src/models/qwen4/`, `tests/golden/dump_qwen4.py`, `tests/tiny_qwen4.h`, `docs/contract/qwen4-35b-a3b.md` | every tensor bound; the ops' references and the forward pass against the golden data (C9's criteria) on this branch; Qwen3.5-0.8B unchanged |
| 17 | Qwen4 on the GPU | `src/ops/cuda/` (hyper-connections, grouped norms, dilated convolution, n-gram gate, indexer and sparse attention, FP8 experts), `src/models/qwen4/cuda/`, `src/infer/tier.c`, `src/ops/moe_cpu.c` | every kernel against its reference; the FP8 experts the same bits on CPU and GPU; the KL gate; decode and prefill measured against the CPU line (15.4 tokens/s) and step 12 (94 tokens/s on Qwen3.6-35B-A3B); Qwen3.6's MoE path removed from `src/models/qwen35/` |
| 18 | Speculative decoding on the GPU | `src/infer/spec.c`, the Gated DeltaNet kernels (the states after each token), `src/models/qwen4/` | Qwen4's MTP head on the GPU; no reruns, chains and the partial-vocabulary guess for both models; plain decoding's tokens; tokens/s before and after |

After step 18: the optimization phase of `docs/proposals/optimization-phase.md`, on the two models.

*Note, 2026-12-22, after 17.6 (`docs/results/2026-12-22-vs-strata-qwen4/`). Proposed, for the maintainer to choose from.*

athanor reads 4096-token prompts 34% faster than Strata. It decodes 5% faster after a short prompt and 16 to 20% slower after long ones; its 16,384-token prompts are 6% slower. What closes the gaps, in order of expected gain for the effort.

Each item is checked in 3 to 5 minutes, against Strata on the report's prompts, and keeps invariants 4 and 7. The gates of steps 17 and 18 are unchanged.

| # | What | Main files | Check |
| --- | --- | --- | --- |
| A | Decode kernels across the whole GPU. The small `q8_gemv`s spread their block dots `s_b` over many blocks, then run the canonical chain of `fma`s on a few values (the same bits). The norm per row gets more blocks or is fused. The router puts the whole warp on its top-8. | `src/ops/cuda/matmul_q8_0.cu`, `norm.cu`, `moe.cu` | kernel time per token from 8.9 ms toward 7; tg128 after each prompt |
| B | Slots that learn from the prompt. The bench reports where a decoded token's experts went. A streamed pass adds its counts (`ws->count`) to `uses`. After a prompt comes a larger update, with experts still in the ring promoted device to device. Moves run on the copy stream during passes. | `src/ops/moe.c`, `src/infer/tier.c`, `tools/bench.c` | tg128 after 4096 and 16,384 tokens toward Strata's 105 |
| C | The bus as a second path for missing experts in decode (Strata's `ADAPT_FETCH`). Per layer, the most chosen missing experts are copied into the ring and computed on the GPU while the CPU computes the others, with the same bits. | `src/ops/moe.c`, `src/infer/tier.c` | the same |
| D | Each layer's experts copied once for more tokens at long prompts: calls of 8192, or layer-major over chunks. | `src/ops/moe.c`, `src/infer/engine.c` | pp16384 above Strata's 3,199 |
| E | Sparse attention on the tensor cores. | `src/ops/cuda/attn_mma.cu`, `attn.cu` | pp16384; `fast_rows`' 246 ms per 2048 queries |
| F | Step 18 as planned, Qwen4's MTP head first: Strata decodes 88 to 128 with its own. | step 18's | step 18's gate |
| G | The converted experts cached on disk: loads from about 62 s toward Strata's 15 to 24 s. | `src/infer/tier.c`, `src/core/file.c` | load time; the same bits as converting |

Smaller items, any time:
- lend slots to the prompt path instead of its own ring (about 2 experts per layer);
- the n-gram table read from the SSD, as Strata does (−20 GB of RAM);
- KV int8 on Qwen4;
- 16.5's text golden;
- FP8 experts served natively (about 4 more slots per layer).

Per the order of competitors (step 15, Decisions), llama.cpp `de66854b` on the same GGUF is the next quick check on Qwen4. vLLM comes after.

Note of 2026-12-22, after items A and B (`docs/STATUS.md`). A is done: decode after 4096 tokens 89.3 to 107.6, after 16,384 85.2 to 103.0, after 38 tokens 77.8 to 93.2. B is done in part: moves no longer stop the device (a fresh engine decodes after 4096 tokens at 67.6 instead of 56.9); the prompt's choices made the slots worse and are not counted. B's promotion from the ring was not tried: it would place the experts the prompt chose, which is what made decoding worse. What is left for a fresh engine is the counts: decoded tokens learn the slots in about 128 tokens. Two ways, for later: keep the counts across runs (a profile beside G's cache, as Strata's pack has one), and counts that age without losing small values and moves that need a margin (sixteenths alone moved more and decoded slower). After 38 tokens the CPU still computes 1.19 experts per layer and token: C (the bus as a second path) is the item for that.

## 13. Mistral 5 Nano (branch `mistral5`)

*Added 2026-12-22, at the maintainer's request.* A second large MoE on the same machine: Mistral 5 Nano, 95B parameters with 6.7B active, experts published in MXFP4 ([contract](contract/mistral5-nano.md)). The branch starts from `gpu-only` at `8ada35a`. The machine holds it only in its own format: 14,336 experts of 3.34 MB are 47.9 GB of the 59 GB of memory; in Q8_0 they would be 96.

| Step | What | Main files | Gate |
| --- | --- | --- | --- |
| 19.0 | Reference and golden data | `docs/contract/mistral5-nano.md`, `tests/golden/dump_mistral5.py`, `tests/golden/tiny_mistral5.py` | the contract from the reference's code; golden data block by block in f32, one tensor in memory at a time; a tiny model with random weights |
| 19.1 | Format and text | `src/core/`, `src/model/`, `src/text/`, `src/models/mistral5/` | all 60,861 tensors bound; token ids equal to `mistral_common`'s; prompts and tool calls too |
| 19.2 | MXFP4 | `src/core/tensor.h`, `src/ops/mxfp4.h`, `src/ops/`, `src/ops/cuda/` | reference, AVX-512 and GPU with the same bits; the tensor-core path within tolerance |
| 19.3 | New ops | `src/ops/` | GDP, sigmoid router, latent MoE, sparse attention with one KV head and e4m3 cache, wide residual: reference, kernel, test each |
| 19.4 | Forward pass | `src/models/mistral5/forward.c` | KL against the golden data as `test_qwen4 golden_gpu` |
| 19.5 | Experts' tier and streamed prompts | `src/infer/tier.c`, `src/ops/moe*.c` | invariant 7 (`engine_moe_placement`); pp4096 1,500 to 2,500 tokens/s expected |
| 19.6 | Decode | `src/infer/` | the graph, the CPU's share, missing experts over the bus, MTP; 50 to 70 tokens/s expected without drafts; against llama.cpp, vLLM, Strata |

Decisions, 2026-12-22:

- **Quantized activations are part of the model.** It was trained with e4m3 activations in blocks of 32 before every quantized linear, so athanor computes them as the reference does, and does not replace them by bf16 (as Qwen4's Q8_0 path keeps them) or by int8.
- **The canonical order of an MXFP4 product** (invariant 7 for these experts). In a block of 32, every activation is an integer multiple of `2^-9 · s_a` (below 2^18) and every weight an integer multiple of `0.5 · s_w` (0, 1, 2, 3, 4, 6, 8, 12), so the block's sum is an integer below 2^27, exact in int32 in any order:

  ```
  S_b    = Σ a_i w_i                              int32, exact, any order
  d_b    = s_a · s_w · 2^-10                      a power of two, exact
  P[j]   = 0, j = 0 … 15;   P[b mod 16] = fma((float)S_b, d_b, P[b mod 16]),  b = 0, 1, …
  result = Q8_0's tree over the 16 values
  ```

  Only the conversion of `S_b` and the sums between blocks round, both in an order all devices share. The handoff proposed int8 activations; e4m3 gives the model's own function and costs the CPU three `vpdpbusd` per 64 weights instead of one (the bytes of the magnitudes, the signs moved onto the weights), while its limit is the memory's bandwidth (120 G weights/s at half a byte each).
- **Experts stay in MXFP4 everywhere**: files, pinned memory, device slots.
- **The dense weights.** Those with scales (MXFP8) go to the device as e4m3 with their scales; the bf16 ones (GDP, latent projections, embeddings) stay bf16 until measured.
- **Text only** at first: the vision tensors are bound as an ignored group, the MTP head too until 19.6.

*Note, 2026-12-23.* 19.2 and 19.3 are done; of 19.0 the contract, the reference in torch and the tiny model (made by `dump_mistral5.py --tiny`, no file of its own); of 19.1 and 19.4 everything that does not need the real checkpoint, which is still downloading. Two decisions differ from the ones above:

- The dense MXFP8 weights are on the device as bf16 values on the e4m3 grid (`ATH_P_E4M3`), or in Q8_0 with `dense_q8`, not as e4m3 bytes: twice the memory, no new matmul. To be weighed in 19.5 against the experts' slots it costs.
- The tier takes MXFP4 experts already (split, streamed), as the forward pass on a GPU cannot be tested without it. What remains of 19.5: the pages of the checkpoint released while copying, `engine_moe_placement` on the real model, measurements.

*Note, 2026-12-23, later.* The real model is here: 19.0 to 19.4 closed (`docs/STATUS.md`), the pages released, the draft head (one guess per step) in place.

*Note, 2026-12-23, afternoon.* At the maintainer's request, 19.6 goes on with the draft head in recorded steps and the bus for missing experts, then proposals for more speed. The bus is in (`ATH_MOE_BUS_PICK`): the GPU reads half of the experts away from it straight from pinned memory while the CPU computes the other half, the same bits; with a stall of the tier's table removed, decode after 4096 tokens goes from 58.2 to 68.5 tokens/s (`docs/STATUS.md`).

The draft head runs in recorded steps on the device (`src/infer/spec.h`): 73.0 tokens/s with 68% of the guesses kept, from 29.1. Its gain over plain decoding is small because a pass of two tokens reads about twice the experts away from the device, and the host memory's bandwidth bounds that.

*Note, 2026-12-23, evening.* The proposals after the profile: the experts beside the mixer (the router reads the streams before it), the norms in one fast kernel with the wide read, the embedding in pinned memory (93 slots per layer instead of 76), the CPU's pool a thread smaller, stream priorities; the bus off by default since its kernels slow the mixer once the experts run beside it. Decode after 4096 tokens 68.5 → 91.4 tokens/s, with the draft head 73.0 → 98.7 (`docs/STATUS.md`). A smaller draft vocabulary was measured and dropped. Next: the CPU's share (37 of 62 GB/s; the GPU waits 2.5 ms per token for it), then fewer small kernels.

*Note, 2026-12-23, night.* The CPU's share was measured again: it reads at 62 to 64 GB/s, the CPU's bandwidth (the 37 GB/s above counted 2.06 experts per share; a share has 3.67). Kept: h quantized as it is computed (decode 95.2 tokens/s, with the draft head 103.3). Measured and dropped: spinning between the phases, 2 MiB pages, reading guessed experts into L3 between shares (the gaps are too short), counting prompts in the slots' statistics. What remains: fewer bytes for the CPU (more slots: the 2 GiB reserve had about 0.9 GiB free during a 4K decode), or the 16 µs round trip per layer.

*Note, 2026-12-23, late night: step 20, several users at once* (branch `multiuser`). The order the maintainer gave: multi-user requests with Qwen4 and Mistral 5, then tests and optimizations with agents (Claude Code, Codex) as clients. Done first: one pass for one token of each of n sequences (`forward_seqs`, the same bits per row), a batched decoder (`ath_seqdec`), and `serve --parallel n` with slots and a thread of the engine. Qwen4 scales (2.4 times the tokens at 8 sequences); Mistral 5 is bound by the experts it reads from host memory. Next: decode steps that keep going while a prompt runs (pieces mixed into the step, or smaller), fewer recordings when users come and go, the bus share by the number of sequences; paged KV memory only if slots of a fixed size get in the way.

