# Step C2: athanor against llama.cpp, ollama and vLLM on the CPU

Report for step C2 of the `cpu-only` line (`docs/STATUS.md`, `docs/PLAN.md` §11), as `docs/BENCHMARKS.md` asks. Two sessions on the same machine:

- `raw/`: the baseline, 2026-12-16 23:58 to 2026-12-17 00:37, athanor at the end of step C1 against llama.cpp. The run of all four engines was stopped by the maintainer after llama.cpp's decode had started: the prefill gap was the finding.
- `final/`: 2026-12-17 01:28 to 01:37, athanor at commit `7400bd7` (end of the step's code) against llama.cpp, one engine at a time.

## Machine and software

| | |
| --- | --- |
| CPU | AMD Ryzen 7 9800X3D, 8 cores, SMT off, AVX-512 with BF16 and VNNI, 96 MB L3 |
| RAM | 64 GB DDR5 (59 GiB usable); speed not recorded (needs root) |
| OS | Ubuntu, Linux 7.0.0-48, glibc 2.43 |
| athanor | gcc 15.2.0, `-std=c11 -O2`, no `-march`: the AVX-512 paths are chosen at run time. 8 threads. bf16 activations |
| llama.cpp | commit `5220a2d` (2026-11-25), built for this comparison without CUDA: `cmake -B build-cpu -DGGML_CUDA=OFF -DGGML_NATIVE=ON` (AVX512, AVX512_BF16, AVX512_VNNI on). `llama-bench -t 8`; flash attention and ubatch as stated |
| ollama | 0.34.2 (context only, see notes) |
| vLLM | 0.35.0 CPU wheel with torch 2.14.0+cpu (context only, see notes) |

## Model

Qwen3.5-0.8B, Hugging Face revision `2fc06364715b967f1860aea9cf38778875588b17`, bf16:

| File | SHA-256 | Used by |
| --- | --- | --- |
| `models/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors` | `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696` | athanor |
| `models/Qwen3.5-0.8B-bf16.gguf` (converted from it, `docs/STATUS.md` of `main`, step 12) | `250cb3a662111827fb79dbb18cb20e05dabe5b17a33d0c567361f450a8d78354` | llama.cpp |

Both hold the same bf16 weights; neither tool quantizes.

## Method

Tests named as llama-bench names them: `ppN` is a prompt of N tokens into an empty state (prefill tokens/s); `tgN@dD` is N tokens decoded one at a time after a prompt of D tokens (decode tokens/s). Token ids are pseudo-random in both tools.

- athanor: `athanor bench models/Qwen3.5-0.8B -p 128,512,2048,8192 -n 128 -d 0,512,2048,8192 -r 5 --warmup 1 --json …`: the whole prompt in one forward call, 1 warm-up and 5 measured runs per test, the median (min and max in the JSON).
- llama.cpp: `llama-bench -t 8 -fa 1 -ub 512,2048 -p 128,512,2048,8192 -n 0 -r 5` and `llama-bench -t 7,8 -fa 1 -p 0 -n 128 -d 0,512,2048,8192 -r 5`: the mean of 5 runs. The baseline also ran `-fa 0`: slower for every prompt, faster only for decode at 8192 tokens of context (34.1 against 32.9); the final session ran `-fa 1` only. 7 threads decode faster than 8 (one core left to the system). The table gives llama.cpp's best setting per test (rule 3 of `docs/BENCHMARKS.md`).
- The scripts are in `scripts/` (`run_all.sh` for the baseline, `run_final.sh` for the final run), the outputs in `raw/` and `final/`.

## Results

Tokens per second.

| Test | athanor, end of C1 (baseline) | llama.cpp (baseline session) | athanor, end of C2 | llama.cpp (final session) |
| --- | --- | --- | --- | --- |
| pp128 | 62.4 | 1576.7 (ub 2048) | **1496.6** | 1493.1 (ub 512) |
| pp512 | 62.9 | 1770.3 (ub 2048) | **1821.6** | 1706.1 (ub 2048) |
| pp2048 | 57.6 | 1573.2 (ub 512) | **1864.0** | 1582.4 (ub 512) |
| pp8192 | 40.6 (202 s) | 1176.2 (ub 2048) | **1480.4 (5.5 s)** | 1257.3 (ub 512) |
| tg128@d0 | 30.4 | 36.7 (7 threads) | 32.4 | 35.2 (7 threads) |
| tg128@d512 | 28.4 | 36.5 | 30.9 | 34.9 |
| tg128@d2048 | 24.8 | 36.0 | 26.7 | 34.1 |
| tg128@d8192 | 16.4 | 34.1 (7 threads, fa 0) | 17.1 | 31.0 |

Within the final session athanor's prefill is level with llama.cpp at 128 tokens and 7 % to 18 % faster from 512 to 8192 tokens. Decode is 8 % slower at a short context and 45 % slower at 8192 tokens of context, where attention dominates: athanor's decode attention is still the scalar reference (`docs/STATUS.md`, possible later work).

Notes on the numbers:

- One of athanor's five pp512 runs in the final session took 1146 tokens/s: a documentation script ran on the machine at that moment. The median is from the other four. The pp512 of the previous check on an idle machine, the same binary with 3 runs, was 1954.7.
- The final binary is commit `7400bd7`. The commit after it makes the scalar bf16 reference faster in its common case (a plain fused multiply-add); the paths measured here, which use VDPBF16PS, are unchanged.
- The baseline athanor binary was built from the tree of commit `ee0e395` (step C1 plus `athanor bench`) before that commit, so its JSON says `e28baf9-dirty`; its ops are C1's.
- Peak RSS of `athanor bench` with an 8192-token prompt in one call: 5.6 GB at the baseline, 6.2 GB at the end (the weights are 1.7 GB of it, mapped; the rest is the scratch memory of one layer for 8192 tokens, plus the packed tiles of step C2).

## The other engines (context, not part of the comparison)

- **ollama 0.34.2** has no engine of its own for this model: it starts `/usr/local/lib/ollama/llama-server`, a llama.cpp build of its own, with `-b 512 -ub 512 --flash-attn auto -t 8`. Its GGUF loader does not read the fused `ssm_beta_alpha` tensor of recent converters, so it ran its own `qwen3.5:0.8b-bf16`. Run on a separate instance with `CUDA_VISIBLE_DEVICES=` and `OLLAMA_VULKAN=0` (otherwise it finds the GPU through Vulkan). A check before the stopped run: pp128 about 1040, decode about 35 tokens/s. Being llama.cpp underneath, llama.cpp stands for it.
- **vLLM 0.35.0 (CPU wheel)** runs Qwen3.5 with its CPU Gated DeltaNet. On a machine with an NVIDIA driver it needs `TRITON_DEFAULT_BACKEND=cpu` (its FLA code asks Triton for the device, and Triton finds libcuda); a 1-token prompt fails in `causal_conv1d_fwd_cpu`. A configuration check before the stopped run, 3 runs (`raw/vllm_bind_*.log`): with its default binding (7 threads) pp512 2757, pp2048 2371, decode after 2 tokens 30.6; with 8 threads pp512 3155, pp2048 2832, decode 28.1. Its prefill was the fastest of the engines at those lengths; it was not measured again at the end of the step.

## What changed between the two athanor columns

Step C2 (`docs/STATUS.md`): AVX-512 kernels for matmul, attention and Gated DeltaNet with the references' bits; the row-wise ops on the pool and on AVX-512; `ops_expf` with glibc's bits on 16 lanes; and, with the maintainer's decision under invariant 6, the bf16 × bf16 matmul in the order of the CPU's bf16 dot product (VDPBF16PS), twice the fp32 rate. The last change alters the forward pass in the last bits: mean KL against the fp32 reference over the 119 positions of `tests/test_forward.c` went from 3.018e-04 to 1.907e-04 (the bf16 reference implementation: 5.005e-04).
