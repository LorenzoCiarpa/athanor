# Plan

Order of work: inference first, because every later stage reuses the forward pass; quantization second, because abliteration and training consume and produce quantized weights; abliteration third, a forward-only pipeline plus weight editing; training last, because it needs a backward pass for every kernel.

Within inference, the first five steps run on the CPU only. They produce a slow but obviously correct reference implementation that every GPU kernel is later checked against, and they are the first chapter of the course.

## 1. Decisions

| Decision | Choice | Status |
| --- | --- | --- |
| Name | athanor; binary `athanor`; prefix `ath_`; container extension `.ath` | decided |
| Languages | C11 host code; CUDA C kernels compiled by nvcc and, through `compat.h`, by hipcc | decided |
| Dependencies | libc, libm, pthreads, POSIX, CUDA toolkit, ROCm; Python only for golden data | decided |
| License | MIT | decided |
| Model family | Qwen hybrid line (Qwen3.5 / 3.6 / 3.8) | decided |
| First model | Qwen3.5-0.8B, directly (no classic Qwen3 bring-up) | default, revisit if blocked |
| Dense GEMM | cuBLASLt / hipBLASLt behind `ops/matmul`; own kernels for GEMV, quantized and fused paths; replace vendor GEMM only where a benchmark shows a gain | default, revisit at step 10 |
| Build system | plain Makefile | default |
| Binary | one `athanor` binary with subcommands | decided |
| Docs language | English | decided |
| Scope | engine + server; no agent harness (no tool execution, agent loop, conversation memory or UI; tool rendering and parsing are in scope). CHANGE-001, 2026-11-24 | decided |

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
| 6 | GPU backend | `src/backend/gpu.cu`, `compat.h` | allocation, copies, streams, events, timing on CUDA |
| 7 | GPU ops, one by one | `src/ops/*.cu` | every kernel matches its CPU reference |
| 8 | Sequence state and engine | `src/infer/state.c`, `engine.c` | GPU chat in bf16; greedy output identical to reference for 256 tokens on 50 prompts |
| 9 | Fast decode and bench | fused GEMV, graph capture, GPU sampling, `athanor bench` | decode tok/s ≥ llama.cpp at batch 1, same model, precision and GPU |
| 10 | Fast prefill | tiled attention, chunked Gated DeltaNet, GEMM path | prefill within 15% of vLLM for a single request |
| 11 | HIP build | Makefile `hip` target, `compat.h` coverage | all tests green on AMD; performance report published |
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
4. The `cpu-only` line (§11): a separate project, or a branch kept next to `main`. Raised 2026-12-16; the maintainer leans towards a separate project that will not be merged into `main`, and has not decided.

## 11. The cpu-only line

Added 2026-12-16. The branch `cpu-only` was made on 2026-12-16 as a study copy of the project at the end of step 5, the last state before any GPU code. The same day the maintainer chose to keep developing it as a CPU-only engine, probably a separate project that will not be merged into `main` (open decision 4). Its steps are named C1, C2, …, so that they never collide with the numbered steps of this plan.

How the rules apply on this line, until the maintainer decides otherwise:

- AGENTS.md holds in full except where it needs a GPU. Invariant 4 asks for a GPU kernel per op, and this line has none: an op gets its CPU reference, its tests and golden data where available, and a `_fast` CPU path when the forward pass needs one, tested bit for bit against the reference.
- Invariant 8 asks for an `athanor bench` report behind every performance claim, and `bench` arrives with step 9, which this line does not have. Until the line has its own benchmark command, speeds are recorded "for the record, not a performance claim", as step 5 did, and only comparisons made in one session. Since step C2 the line has `athanor bench` (CPU only), and invariant 8 applies in full.
- Numerics, decided in step C2 (invariant 6): the references compute exp with `ops_expf` (glibc's algorithm, `src/ops/simd.h`) instead of libm's `expf`, with the same bits on the development machine; and a bf16 × bf16 matmul sums in the order of the CPU's bf16 dot product (VDPBF16PS: pairs of k, the odd term first, one rounding per step, values below 2^-126 flushed), emulated in C where the CPU lacks it. The f32 forward pass keeps the order of k. Step C4 (2026-12-18, the maintainer's decision): with bf16 q, k and v, attention's scores sum in the same pairs of dimensions, and the weighted values in pairs of keys counted from key 0, with e rounded to bf16 (the reference rounds its probabilities to bf16 as well); the maximum, exp and the sum of e stay fp32 in order of keys.

| Step | Deliverable | Main files | Gate |
| --- | --- | --- | --- |
| C1 | CPU prefill on every core | `src/core/threads.c`, `src/ops/attn.c`, `src/ops/gdn.c`, `src/ops/matmul.c`, `src/models/qwen35/forward.c` | attention and Gated DeltaNet on the pool with the references' bits; the forward pass gives the same bits as before; prefill of a long prompt measured before and after |
| C2 | CPU prefill at llama.cpp's speed | `tools/bench.c`, `src/ops/{matmul,attn,gdn,act,norm,conv,rope,par,simd}.c`, `src/core/threads.c`, `src/models/qwen35/forward.c` | `athanor bench` reports; every fast path with its reference's bits; prefill from 128 to 8192 tokens at least as fast as llama.cpp's best setting, measured in one session (`docs/results/2026-12-17-c2-cpu-compare/`) |
| C3 | CPU decode at llama.cpp's speed | `src/ops/attn.c`, `src/ops/matmul.c`, `src/ops/simd.h`, `src/models/qwen35/forward.c` | decode attention and the fused matmuls with the references' bits; decode from a short context to 8192 tokens measured against llama.cpp in one session (`docs/results/2026-12-17-c3-cpu-decode/`) |
| C4 | CPU prefill above vLLM | `tools/dev/cpu_suite.sh`, `tools/bench.c`, `src/model/model.h`, `src/ops/{gdn,matmul,conv,norm,act,attn}.c`, `src/models/qwen35/{weights,forward}.c` | every new path with its reference's bits; prefill at 512 and 4096 tokens faster than vLLM, measured with the suite in one session (`docs/results/2026-12-18-cpu-suite/`) |
| C5 | the last quarter of the prefill | `src/core/threads.c`, `src/ops/{matmul,gdn,norm,act,conv}.c`, `src/models/qwen35/forward.c` | every new path with its reference's bits; the matmuls of a prompt closer to oneDNN's rate, the recurrence in one pass, fused row-wise ops; measured with the suite and the profile before and after |
| C6 | speculative decoding with the MTP head on the CPU | `src/model/model.h`, `src/models/qwen35/{weights,family,forward}.c`, `src/infer/spec.c`, `tools/{bench,chat}.c` | greedy tokens identical to plain decoding; decode tokens/s and acceptance with and without MTP (done 2026-12-18: 37.3 → 53.6 tokens/s on six chat prompts, llama.cpp with MTP 41.8) |
| C7 | more tokens per pass | `src/models/qwen35/forward.c`, `src/ops/gdn.c`, `src/infer/spec.c` | the same tokens; no reruns; chained guesses of adaptive length; tokens/s on the chat prompts of C6 before and after (done 2026-12-18: 53.6 → 73.1 tokens/s, llama.cpp with MTP 41.8) |
| C8 | Qwen3.5-9B on the CPU (dropped 2026-12-18 by the maintainer: an estimated 3.4 tokens/s in bf16) | | |
| C9 | Qwen4-35B-A3B on the CPU, from the official FP8 checkpoint | `src/core/safetensors.c`, `src/models/qwen4/`, `src/ops/` (hyper-connections, n-grams, MoE with FP8 experts, sparse attention), `docs/contract/qwen4-35b-a3b.md` | every tensor bound; ops and forward against the reference (golden data layer by layer, KL gate); decode and prefill measured |
| C10 | Qwen4's MTP head: speculative decoding as in C6 and C7 | `src/models/qwen4/`, `src/infer/spec.c` | the same tokens; tokens/s with and without |
| C11 | Q8_0 on the CPU line; Qwen4 at 15 tokens/s | `src/core/{tensor,file,safetensors}.c`, `src/ops/{matmul_q8,matmul,moe}.c`, `src/model/quantize.c`, `src/models/qwen4/`, `tools/{chat,bench}.c` | Q8_0's fast paths with the reference's bits; the KL gate with the dense weights in Q8_0; the experts in panels with the same bits; decode and chat measured (done 2026-12-19) |
