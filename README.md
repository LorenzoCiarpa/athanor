# athanor

> The alchemist's furnace: slow, steady heat that transforms matter.
> A single C engine to **run, quantize, abliterate and train** one family of language models on the hardware you own.

athanor runs, compresses, edits and trains large language models on one or two consumer GPUs (NVIDIA or AMD), a desktop's worth of RAM and an NVMe drive. It supports one model family at a time, on purpose: an engine that serves few models can be small, readable and faster than a generic one, because every kernel, memory layout and file format is chosen for those models only.

It follows the thesis of [DwarfStar](https://github.com/antirez/ds4), [Strata](https://github.com/Niko1221/Strata) and [colibrì](https://github.com/JustVugg/colibri) and applies it to the whole model lifecycle, not only to inference. It is developed in public, alongside a blog series and video lessons that explain each component as it is built.

## Status

Pre-alpha. Steps 1 to 5 done: the core library and `athanor inspect` read a checkpoint without copying it, the model contract binds every tensor, the whole Qwen3.5-0.8B forward pass runs on the CPU, checked against the reference implementation, and `athanor chat` talks to it on the CPU, with the reference's tokenizer and chat template reproduced exactly, thinking and tool calls included. Live status: [docs/STATUS.md](docs/STATUS.md). On this branch, `cpu-only`, steps C1 to C7 are done too: every op runs on every core, with AVX-512 where the CPU has it and the references' bits. On a Ryzen 7 9800X3D Qwen3.5-0.8B prefills at about 2200, 3200 and 3050 tokens/s at 128, 512 and 4096 tokens, about twice llama.cpp, level with vLLM at 512 tokens and 16 % ahead at 4096. It decodes at about 38 tokens/s, level with llama.cpp. With the model's MTP head (`--mtp`, steps C6 and C7: chains of guesses verified in one pass) it decodes at 73 tokens/s on average on chat prompts, 86 on code and 98 on JSON, with the same tokens; llama.cpp with its MTP decodes at 42. Reports are under `docs/results/`: the latest `docs/results/2026-12-18-cpu-suite/` and `docs/results/2026-12-18-cpu-mtp-chain/`; section below.

## What it does

| Stage | Capability |
| --- | --- |
| Inference | fast local chat and serving; dense and MoE; experts placed across VRAM, RAM and disk; OpenAI- and Anthropic-compatible API |
| Quantization | own weight formats from 2 to 8 bits, FP8 and FP4 (NVFP4, MXFP4); RTN, importance-weighted, GPTQ- and AWQ-class algorithms; GGUF interop |
| Abliteration | refusal-direction removal with automatic multi-objective search, MoE-aware |
| Training | LoRA, QLoRA, full fine-tuning beyond VRAM, quantization-aware training, small-scale pre-training, RL with verifiable rewards |
| Agent harness (tool execution, agent memory, UI) | out of scope by design: athanor renders tool definitions and parses tool calls, and any harness (Claude Code, OpenCode, Codex CLI, your own) runs the tools through the API |

## Supported models

The Qwen hybrid line (Qwen3.5, Qwen3.6, Qwen3.8): Gated DeltaNet plus gated attention, dense from 0.8B to 27B and MoE from 35B-A3B upward. Why this family and which sizes each stage targets: [docs/MODELS.md](docs/MODELS.md). Other families can be added later without touching the engine: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#adding-models).

## Principles

1. **Specialize.** Hand-written forward and backward per block type. No generic graph, no autograd.
2. **Correct before fast.** Every kernel matches a CPU reference and golden tensors from the reference implementation before it is optimized.
3. **Placement, not fitting.** A model does not need to fit in VRAM; it needs to be placed. Placement decides speed, never numerics.
4. **Minimal.** C11 and CUDA/HIP C. No dependencies beyond the CUDA and ROCm toolkits and the C library.
5. **Honest numbers.** Every claim is a reproducible `athanor bench` report ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)).
6. **Permissive.** MIT.

## Architecture in one picture

```
athanor (one binary)    inspect · chat · serve · bench · quant · ablit · train
pipelines               infer · quant · ablit · train            ← never see a model family
contract                src/model/model.h: params with roles, state specs, forward, backward, hooks
families                src/models/qwen35/                        ← the only model-specific code
ops                     src/ops/: CPU reference + GPU kernel per op
backend                 cpu · gpu (CUDA and HIP from one source)
core                    arenas, tensors, mmap, json, safetensors, threads
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Build (from step 1)

```
make            # CPU build
make test
```

Linux first. Requirements: a C11 compiler. Python is used only by contributors to generate golden test data, never at runtime. This branch has no GPU build: see the next section.

## Branch `cpu-only`: the CPU engine

This branch started as a copy of the project at the end of step 5 (commit `4449876`), the last state before any GPU code, made to study the CPU engine. Since 2026-12-16 it is also a line of development of its own: a CPU-only engine whose steps are named C1, C2, … (`docs/PLAN.md` §11). Whether it becomes a separate project is not decided yet. It holds only what runs on the CPU; the build has no GPU target and links libc and libm only. Everything from step 6 on (GPU backend and kernels, the engine, `serve`, MoE and GGUF, long context) lives on `main` and the later step branches; this line has its own CPU `athanor bench` since step C2. The documents under `docs/` describe steps 1 to 5 and the C steps; they also keep the plan for the GPU steps as it was at step 5.

What works:

```
make && make test                                  # 86 tests; the model tests need models/Qwen3.5-0.8B
./build/athanor inspect models/Qwen3.5-0.8B --roles
./build/athanor bench models/Qwen3.5-0.8B -p 512,8192 -d 0  # prefill and decode speed
./build/athanor chat models/Qwen3.5-0.8B --stats   # interactive chat on the CPU
./build/athanor chat models/Qwen3.5-0.8B -p "Hello" --temp 0
./build/athanor chat models/Qwen3.5-0.8B --mtp --stats   # decoding with the MTP head: the same tokens, faster
```

The tests that need a checkpoint or golden data read them from `ATH_MODEL_DIR` and `ATH_GOLDEN_DIR` (defaults `models/Qwen3.5-0.8B` and `tests/golden/data/qwen35-0.8b`) and are skipped when they are absent.

A study guide in Italian, file by file and step by step, with the path of a message from `athanor chat` to the answer: [docs/GUIDA-CPU.md](docs/GUIDA-CPU.md).

Reading order, one step at a time (`git log --oneline cpu-only` shows the commits of each step; the `step1-…` to `step5-…` branches end where each step ended):

| Step | What it added | Where to read |
| --- | --- | --- |
| 1 | core library, `athanor inspect` | `src/core/` (base, arena, file, tensor, json, safetensors), `tools/athanor.c`, `tools/inspect.c` |
| 2 | the model contract: params with roles, state specs, families | `src/model/model.h`, `src/model/registry.c`, `src/models/qwen35/config.c`, `weights.c` |
| 3 | CPU reference ops, golden tests against the reference implementation | `src/ops/ops.h`, `src/ops/*.c`, `tests/test_ops.c`, `tests/test_golden.c`, `tests/golden/dump.py` |
| 4 | the whole forward pass on the CPU, the fast matmul on a thread pool | `src/models/qwen35/forward.c`, `src/model/state.c`, `src/ops/matmul.c`, `src/core/threads.c`, `tests/test_forward.c` |
| 5 | tokenizer, chat template, sampling, `athanor chat` | `src/text/`, `src/models/qwen35/text.c`, `src/model/text.c`, `src/ops/sample.c`, `src/core/rng.c`, `tools/chat.c`, `tests/test_text.c` |
| C1 | prefill on every core: the pool hands tasks to whichever thread is free; attention and Gated DeltaNet on it with the references' bits | `src/core/threads.c`, `src/ops/attn.c`, `src/ops/gdn.c`, `src/ops/matmul.c`, `tests/test_ops.c` (`*_fast_same_bits`) |
| C2 | `athanor bench`; the comparison with llama.cpp, ollama and vLLM; every op on the pool; AVX-512 paths with the references' bits; `ops_expf`; the bf16 matmul in the order of the bf16 dot product | `tools/bench.c`, `src/ops/par.c`, `src/ops/simd.{h,c}`, `src/ops/matmul.c`, `src/ops/attn.c`, `docs/results/2026-12-17-c2-cpu-compare/` |
| C3 | decode at llama.cpp's speed: decode attention with 16 keys per register in three runs, the matmuls of one input in one run | `src/ops/attn.c` (the keys path), `src/ops/matmul.c` (`ath_matmul_fast_n`), `docs/results/2026-12-17-c3-cpu-decode/` |
| C4 | prefill toward vLLM: the CPU suite, `bench --profile`, Gated DeltaNet in column blocks on a private copy, weights packed once (`ath_model_prepare`), convolution by tokens, attention 4 queries at a time, norms 16 rows at a time, q/k/v without copies | `tools/dev/cpu_suite.sh`, `src/ops/{gdn,matmul,conv,attn,norm}.c`, `src/models/qwen35/family.c`, `docs/results/2026-12-18-cpu-suite/` |
| C5 | the last quarter of the prefill: the recurrence in one pass and its gates on the pool, a prompt's matmuls of one input in one run, a spinning pool that yields, gate/up/SwiGLU and convolution/L2 norm fused | `src/ops/{gdn,matmul,conv}.c`, `src/core/threads.c`, `docs/results/2026-12-18-cpu-suite/` |
| C6 | speculative decoding with the MTP head, as step 13 on `main`: the draft head in the contract, `src/infer/spec.c` (plain decoding's tokens, any sampler), `bench --mtp` and `chat --mtp`; the guess over the ids [0, 32768) and those of the sequence (108 MB read per guess instead of 550): decode 37 → 54 tokens/s on chat prompts | `src/model/{model.h,state.c}`, `src/models/qwen35/{weights,family,forward}.c`, `src/infer/spec.c`, `tools/{bench,chat}.c`, `docs/results/2026-12-18-cpu-mtp/` |
| C7 | more tokens per pass: the states after each token of a pass (no reruns), chains of up to 6 guesses cut below 0.3 probability: decode 54 → 73 tokens/s on chat prompts | `src/ops/gdn.c`, `src/models/qwen35/forward.c`, `src/infer/spec.c`, `docs/results/2026-12-18-cpu-mtp-chain/` |

## Documentation map

| File | Content |
| --- | --- |
| [AGENTS.md](AGENTS.md) | rules for contributors and coding agents |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | layers, contract, extension rules, directory tree |
| [docs/PLAN.md](docs/PLAN.md) | decisions, model ladder, steps and milestones, risks |
| [docs/STATUS.md](docs/STATUS.md) | current step, task list, log |
| [docs/MODELS.md](docs/MODELS.md) | model family and op contract |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | benchmark protocol |
| [docs/program/PROGRAM.md](docs/program/PROGRAM.md) | course program: articles and lessons mapped to code |

## License

MIT. Model weights keep their own licenses: Qwen3.5 and Qwen3.6 open models are Apache 2.0; Qwen3.8-Flash-Next uses a Qwen community license.

## Acknowledgements

Design references: llama.cpp/ggml, llama2.c and llm.c, DwarfStar, Strata, colibrì, KTransformers, Unsloth, Heretic, flash-linear-attention.
