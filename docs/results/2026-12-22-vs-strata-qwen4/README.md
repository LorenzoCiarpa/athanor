# athanor against Strata on the GPU: Qwen4-35B-A3B

Step 17.6 (`docs/STATUS.md`), at the maintainer's request (2026-12-22): Qwen4-35B-A3B on the RTX 5080 against Strata, the engine whose strategy for experts step 17 follows. The checks are short, 3 to 5 minutes each (step 15, Decisions).

Measured on 2026-12-22, 18:05 to 18:20, on the development machine. One program ran at a time, with 20 seconds between Strata's runs and a desktop session open, as in steps 9 to 15. A profile of athanor's decode followed at 18:20.

## Result

Batch 1, the same three chat prompts for both engines (Prompts), then 128 tokens decoded greedily. Tokens per second:

| test | athanor: median (min–max) | Strata, no MTP: each run | Strata, MTP `--spec 3`: each run | athanor / Strata no MTP (its best run) |
| --- | --- | --- | --- | --- |
| prefill, 38-token prompt | 103.5 (102.5–104.4), TTFT 367 ms | 187.5, 244.9, 217.9 (TTFT 284, 227, 246 ms) | 228.1, 230.5 | 0.42 |
| **decode after it** | **77.8** (77.8–78.3) | 71.9, 69.9, 73.9 | 88.3, 104.5 | **1.05** |
| **prefill, 4096 tokens** | **3,621.9** (3,617.9–3,625.4), TTFT 1,131 ms | 2,693.0, 2,661.1 (TTFT 1,619, 1,639 ms) | 2,632.8 | **1.34** |
| **decode after it** | **89.3** (89.0–89.5) | 92.7, 106.9 | 128.2 | **0.84** |
| **prefill, 16,384 tokens** | **3,000.1** (2,990.9–3,009.3), TTFT 5,461 ms | 3,198.7, 3,194.1 (TTFT 5,217, 5,225 ms) | | **0.94** |
| **decode after it** | **85.2** (84.8–85.5) | 105.2, 105.9 | | **0.80** |

Prompts. At 4096 tokens athanor reads the prompt 34% faster than Strata, and its first token comes 30% sooner. At 16,384 tokens Strata is 6.6% faster (TTFT 5.22 against 5.46 s). On the 38-token prompt Strata takes 227 to 284 ms against athanor's 367 ms.

Decode without drafts. After the short prompt athanor is 5% faster. After the long prompts Strata is faster: 20% after 4096 tokens (its other run was 4% faster), 24% after 16,384. Strata's decode speeds up after a long prompt (70 to 74 after 38 tokens, 105 to 107 after 16,384), athanor's hardly moves (78 to 89). Where this comes from is below.

With its MTP draft layer (65.7 to 73.5% of drafts accepted), Strata decodes at 104.5 and 128.2. athanor has no drafting on Qwen4 yet (step 18).

## Setup

| | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5080, 16 GB, `sm_120`, PCIe 5.0 x16 (Strata measured 31.6 GB/s host to device) |
| Driver | 580.196.07 (CUDA 13.0) |
| CPU, RAM | AMD Ryzen 7 9800X3D (8 cores, AVX-512), 59 GiB usable |
| Model | Qwen4-35B-A3B, `models/Qwen4-35B-A3B-FP8` (revision `96ea0a8503cae69ab63ba4710bce595e50d2998e`): routed experts and the n-gram table in FP8 e4m3 with 128 × 128 blocks, the rest bf16 |
| athanor | `gpu-only` at `ee6a2fd` (step 17, the ring a layer ahead), `make cuda` with CUDA 13.5, gcc 15.2 |
| Strata | `origin/main` at `dcdffb052` (2026-12-22; engine 0.1.90, after "Strata 0.2.37: Qwen4-35B-A3B engine overhaul"). Built in a worktree, `~/opt/strata-main` (step 12's `~/opt/strata` at `2af30cc` untouched), as its `docs/QWEN4_35B.md` says: `-DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=120`, CUDA 13.5 (`setup/build-q4lite.sh`). One fix was needed (below) |

**The fix to Strata.** With the `q4_lite` geometry, `engine/src/kernels/cuda/qsa_decode_attn.cu:2926` does not compile with gcc 15 or gcc 13 ("insufficient contextual information to determine type"). It names `attn_chunk_kernel_pre75<1, 8, false, 16>`, and the fourth parameter is `bool SWAP_XZ`: the 16 is meant for the fifth, `VC_`. The fix writes `<1, 8, false, false, 16>` (`setup/strata-qsa_decode_attn.patch`). The line is in a probe for `sm_86` cards that only runs when the compute capability is 8.6, so on this card the fix changes nothing that runs. The default geometry (no `STRATA_GEOMETRY`) builds without it, but it is not Qwen4's.

### Weights

The routed experts are Q8_0 in both engines, converted from the same FP8 checkpoint. So are the dense weights.

- **athanor** reads the checkpoint as it is. At load it converts the experts to Q8_0 (about 62 s, 17.4) and, with `--weights q8_0`, the dense matmul weights from bf16 to Q8_0 (step 16). 72 of 256 experts per layer sit in device memory (9.62 GB), every expert in pinned host memory (34.2 GB). A ring of 96 more experts (0.32 GB) takes the experts a prompt streams. The n-gram table stays in host memory in FP8.
- **Strata** needs a GGUF in llama.cpp's layout. It was made with llama.cpp `de66854b`'s converter (the build of the report against llama.cpp), which dequantizes FP8 blocks and quantizes to Q8_0: `convert_hf_to_gguf.py <checkpoint> --outtype q8_0 --no-ple` (38.2 GB, 41 blocks with the MTP block) and `--ple-only` (the n-gram table, 21.8 GB, Q8_0). Then the steps of its documentation (`setup/prep-q4.sh`):
  - `qwen4_split_gguf.py`: the 40-block trunk, the merged tensors split by byte slices;
  - `iq_pack.py --compat-bf16`: 403 tensors in its own form (80 exact, 323 rounded, largest error 0.0078), plus 0.68 GiB of bf16 copies;
  - `make_profile.py --no-base --n-layer 40 --n-expert 256`: the uniform expert profile.

  Its cache took 3,112 experts (77.8 per layer, 9.69 GiB), with 34.2 GB pinned. The prompt path borrows 109 of those slots rather than a ring of its own. The n-gram table is read from the SSD with direct I/O (its default, `--ple-io direct`).

athanor and llama.cpp's converter both round FP8 to Q8_0 per block of 32. Whether they give the same bytes was not checked.

### Numerics

athanor gives the same bits wherever an expert is computed (invariant 7). Strata on `sm_120` turns on 23 speed switches by default (its log's first line). Several of them do not keep the same bits:
- `ADAPT_FETCH`: "it does not give bit-for-bit the same text";
- W8A8 int8 tensor cores for prompt matmuls: "not bit-exact to FP16";
- a CPU share of the prompt's experts, for chunks up to 3072 tokens: mean KL about 0.004 to 0.011, by its own count.

The two engines' tokens were not compared: athanor's bench does not print them. Strata's three answers read correctly once decoded.

## Prompts

The token ids are in `prompt-short.ids` (38 tokens), `prompt-4096.ids` and `prompt-16384.ids`. `make_prompts.py` wrote them with Qwen4's tokenizer (`tokenizer-compat/`, `apply_chat_template` with thinking off; transformers 5.24):
- **Short:** "How does a hash table find a value? Answer in a few sentences."
- **4096 and 16,384:** the longest prefix of `docs/ARCHITECTURE.md`, `docs/PLAN.md` and `docs/STATUS.md` that fits, followed by "Summarize the text above in three sentences."

## Commands

- **athanor** (`setup/athanor-bench.sh`): `athanor bench models/Qwen4-35B-A3B-FP8 --weights q8_0 --no-hash --prompt-ids <ids> -n 128 -r 3 [--chunk 4096]`, with `-r 2` at 16,384. One warm-up run, then the median with min and max.
  - With `--prompt-ids`, ppN reads the whole prompt and tg128 decodes 128 tokens after its first N − 1.
  - `--chunk 4096` is chat's and serve's default; the bench's own is 2048.
  - The placement persists across a process's runs, so the measured runs come after the warm-up's moves.
- **Strata** (`setup/run-q4.sh`, `setup/strata-bench.sh`): one process per run:

  ```
  strata --pack pack-trunk40 --native trunk40.gguf --native-dense-gguf trunk40.gguf --ple-gguf ple-q8_0.gguf --expert-profile expert-profile.bin --expert-cache auto --tokens-file <ids> --max-new 128 --prefill 4096 --max-context 32768 --kv fp16 --spec 2
  ```

  These are the run arguments of its documentation, on one card. Its speeds are its own report lines (`prefill 4095 tokens in … ms`, `decode 128 tokens in … ms`). It reads N − 1 tokens as the prompt, and its time to first token includes the first decode step.
  - `--spec 2` is the least the engine accepts with a native pack ("it needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK"). Without `--mtp`, its drafts come from lookups in the text: 0 to 1 accepted of 0 to 9 per run, 1.00 to 1.01 tokens per round. In effect that is plain decoding, the same algorithm as athanor's.
  - MTP: the same arguments plus `--mtp mtp-rt-blk40 --spec 3 --spec-min-p 0.5`, the default its documentation gives for a Qwen4 GGUF with MTP. The draft layer was packed from the GGUF's `blk.40` with `qwen4_mtp_rt.py --experts native` (Q8_0, 960 MiB of VRAM).

## Memory and load

| | athanor | Strata |
| --- | --- | --- |
| experts in device memory | 72 per layer, 9.62 GB, plus a ring of 96 (0.32 GB) | 77.8 per layer, 9.69 GiB (10.40 GB), lending 109 to prompts |
| device memory at the peak, all processes | 15.0, 16.3, 16.5 GB (short, 4096, 16,384; the driver's count) | 15.7 to 16.2 GB (nvidia-smi every 2 s) |
| peak RSS | 58.4 to 58.9 GB | 37.4 to 37.7 GB |
| load | about 62 s converting FP8 to Q8_0 | 15 to 24 s for a whole run, files in the page cache |

athanor's RSS holds the 34.2 GB of pinned experts, the FP8 n-gram table (about 20 GB) and the checkpoint pages read when loading. About 24.5 GB of RAM stayed free. Strata reads n-gram rows from the SSD and keeps a cache of 1,048,576 rows (90 MB).

## Where the differences come from

### Decode after a long prompt: athanor's slots learn only while it decodes

Strata's decode speeds up after a long prompt, athanor's does not. In athanor a prompt of 64 tokens or more streams its experts to the device (17.5). That path groups the choices on the device and never counts them on the host: `uses`, which `ath_place_update` ranks, is counted only on the CPU's share (`src/ops/moe_cpu.c:234`). So the slots learn only from decoded tokens, 2 moves per layer every 4 tokens. Each move is a copy between passes, with the device idle: 7.1 GB in 134 ms over the 128 profiled tokens.

Strata's measured runs print where each layer's 8 experts went while decoding:
- **its CPU:** 1.46 to 1.64 per token, read at 37 to 56 GB/s (`pool multi`), 3.5 to 7.2 ms per round;
- **the bus:** 0.32 to 0.36 per token, the most chosen of the missing ones, copied and computed on the GPU while the CPU computes the rest (`ADAPT_FETCH`);
- **its cache:** the rest.

Its adaptive tier swapped 657 to 759 experts into the cache over the 128 tokens, every 2 rounds, at 0.03 ms per round: the swaps do not hold up decoding.

Whether its prompt path also counts choices for the tier was not checked. That its decode is 70 to 74 after 38 tokens and 105 to 107 after 16,384 suggests it does. athanor's bench does not yet print its own split, so the two cannot be compared expert by expert.

### Decode kernels with few blocks

The profile (`profile/decode-d4095.txt`; Nsight Systems, graph nodes traced, the 4096-token prompt then 128 tokens) puts the device's kernels at 8.9 ms per token. Under tracing a token took 19.8 ms, against 11.2 ms without. The kernel times are the device's own and hold without the profiler. Four kernels leave most of the GPU idle, 2.8 ms per token in all:

| kernel | blocks | per token | time each | per token |
| --- | --- | --- | --- | --- |
| `q8_gemv`, matmuls with few output columns | 1 | 80 | 9.1 µs | 0.73 ms |
| `q8_gemv` | 32 | 81 | 9.7 µs | 0.79 ms |
| `norm_kernel`, one block per row of 4 | 4 | 84 | 8.6 µs | 0.72 ms |
| `route_kernel`, one warp per token | 1 | 40 | 13.7 µs | 0.55 ms |

The 84 SMs mostly wait. For comparison, the output head (`q8_gemv`, 31,040 blocks) reads 540 MB in 0.60 ms, at 907 GB/s. The other 2.3 ms or so of a token (11.2 − 8.9) are the device waiting for the CPU's experts and for the moves.

### Prompts of 16,384 tokens

At 4096 tokens both engines copy every expert they do not hold: athanor 184 per layer, Strata 7,990 in all (200 per layer). At 16,384 tokens athanor makes four calls of 4096 (`ATH_PLACE_STREAM_MAX`), and each copies the 184 again: 24.6 GB per call, about 0.8 s of bus time each. Strata reports 15,297 experts streamed and 4,248 resident for its 4 chunks: 489 uses per layer in all, about twice through each layer's 256 experts, against four times for athanor.

athanor's sparse attention also runs on CUDA cores: `fast_rows` took 246 ms per 2048 queries past the budget in step 17's profile. That cost grows with the prompt: at 16,384 tokens, 14,333 queries are past position 2051. Strata runs its prompt matmuls on int8 tensor cores (W8A8, not the same bits).

### Short prompts

38 tokens is below athanor's streaming threshold (64), so the CPU computes the missing experts. Strata streams 1,441 to 1,512 experts and gives the CPU half the rest (share 0.50). 140 ms of TTFT; a small gap in absolute terms.

## What next

In order of expected gain for the effort. Each item has a CPU reference and a test where it adds an op (invariant 4) and keeps invariant 7.

1. **Decode: kernels across the whole GPU** (expected 1.5 to 2 ms of 11.2 per token).
   - Spread the block dots `s_b` of the small `q8_gemv`s over many blocks. The chain of `fma`s in `P[b mod 16]` then runs in the canonical order on a few values, so the bits stay the reference's.
   - Give each row of the norm more blocks, or fuse it with its neighbours.
   - A router with the whole warp in its top-8, as `ix_select` does.
2. **Decode: slots that learn from the prompt.**
   - First, the bench reports where the experts of a decoded token went (slots, CPU), as Strata does.
   - Copy the streamed pass's counts (`ws->count`, already on the device: 256 integers per layer) to the host, into `uses`.
   - After a prompt, a larger update. An expert still in the ring is promoted with a device-to-device copy, at no cost on the bus.
   - Moves on the copy stream during the pass, not between passes: the device idled 134 ms for 128 tokens.
3. **Decode: the bus as a second path for the missing experts** (Strata's `ADAPT_FETCH`). Per layer, the most-chosen missing experts go into the ring and are computed on the GPU while the CPU computes the others. The same Q8_0 arithmetic on both sides, so the same bits (invariant 7, as for streamed prompts).
4. **Prompts: each layer's experts copied once for more tokens.** Calls of 8192 tokens, or a layer-major order over several chunks, halve the bus traffic at 16,384.
5. **Prompts: sparse attention on the tensor cores** (`fast_rows`: 246 ms per 2048 queries past the budget).
6. **Step 18: Qwen4's MTP head on the GPU.** With it Strata decodes 88 and 105 tokens/s after the short prompt (70 to 74 without) and 128 after 4096 tokens (93 and 107 without). Then no reruns, chains and the partial-vocabulary guess, as the plan says.
7. **The converted experts cached on disk**, to skip the 62 s FP8 to Q8_0 conversion at every load. Strata loads in 15 to 24 s.
8. **Smaller items:**
   - lend slots to the prompt path instead of a ring of its own (about 2 more experts per layer);
   - the n-gram table read from the SSD as Strata does (−20 GB of RAM);
   - KV int8 for Qwen4 at long contexts;
   - the text golden (16.5);
   - FP8 experts served natively (about 4 more slots per layer).

Per the order of competitors (llama.cpp, then vLLM, then Strata), llama.cpp `de66854b` reads the same GGUF (`qwen4exp`) and is the next quick check.

## Files

| file | what |
| --- | --- |
| `prompt-*.ids`, `make_prompts.py` | the prompts and how they were made |
| `athanor/*.log`, `athanor/*.json` | athanor's runs: the bench's output and report, `/usr/bin/time -v`, a 2-second monitor of device memory and free RAM (`MON` lines) |
| `strata/*-spec2-*.log`, `strata/*-mtp3-*.log` | each Strata run: its configuration, prompt and decode lines, speculation counts, the generated ids, `/usr/bin/time -v`, `MON` lines |
| `strata/trial-short-32.log` | the first run that worked, 32 tokens after the short prompt (not in the table) |
| `setup/` | the scripts: conversion (`convert-q4.sh`), Strata's build and fix, the pack (`prep-q4.sh`), the runs, and their logs |
| `profile/` | the scripts that read the decode profile, and their output |

The Nsight profile (`/tmp/q4dec.nsys-rep`), the GGUF files (`models/Qwen4-35B-A3B-Q8_0-gguf/`, 60 GB) and Strata's pack (`~/opt/strata-q4/`) stayed on the machine. They are not committed.
