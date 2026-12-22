# athanor against llama.cpp on the GPU: Qwen3.5-0.8B

The first check of the gpu-only line's optimization work, at the maintainer's request (2026-12-22): one engine at a time, llama.cpp first. Each check takes 3 to 5 minutes; long runs go to the night (`docs/STATUS.md`, step 15, Decisions).

Measured on 2026-12-22, 13:50 to 14:40, on the RTX 5080 (driver 580, CUDA 13.5) of the development machine. One program ran at a time, with a desktop session open as in steps 9 to 14.

## Builds

- **athanor**: `gpu-only`. The baseline is step 14's source (`01276f0`; no source file changed in step 15), built from `git archive 01276f0`. The change is the attention merge below.
- **llama.cpp `5220a2d`** (2026-11-25): the build of steps 9 to 14, `~/opt/llama.cpp/build-cuda`.
- **llama.cpp `de66854b`** (2026-12-22): 877 commits later, among them CUDA work on Qwen3.5 and the Gated DeltaNet (bf16 decode fusions, #34787 and #34215). Built in `~/opt/llama.cpp-de66854b` with `cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCUDAToolkit_ROOT=$HOME/opt/cuda-13.5 -DCMAKE_CUDA_COMPILER=$HOME/opt/cuda-13.5/bin/nvcc -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF`. The first build lacked `-DCUDAToolkit_ROOT` and linked the system's cuBLAS 12 (`/usr/lib/x86_64-linux-gnu`): its prompts ran at 14,000 tokens/s, a third of the speed. That run is not reported.

## Commands

The commands of steps 9 and 10, the same weights (bf16; llama.cpp reads the GGUF of step 9):

```
llama-bench -m models/Qwen3.5-0.8B-bf16.gguf -ngl 99 -fa 1 -p 512,4096,32768 -n 0 -r 5
llama-bench -m models/Qwen3.5-0.8B-bf16.gguf -ngl 99 -fa 1 -p 0 -n 128 -d 0,4096,32768 -r 5
athanor bench models/Qwen3.5-0.8B -p 512,4096,32768 -n 128 -d 0,4096,32768 -r 5 --chunk 32768 --no-hash
athanor bench models/Qwen3.5-0.8B -p 0 -n 128 -d 0,4096,32768 -r 5 --no-hash    # the A/B, two rounds, alternating builds
```

llama-bench reports the mean and the standard deviation of its runs, athanor the median.

## Result

tokens/s:

| test | athanor, step 14 | athanor, merge | llama.cpp `5220a2d` | llama.cpp `de66854b` |
| --- | --- | --- | --- | --- |
| pp512 | 49,389 | (unchanged) | 44,978 ± 2,511 | 48,328 ± 2,351 |
| pp4096 | 57,953 | (unchanged) | 44,764 ± 3,461 | 49,366 ± 1,832 |
| pp32768 | 41,779 | (unchanged) | 35,856 ± 262 | 38,126 ± 167 |
| tg128 at depth 0 | 443.0 | 442.8 | 438.6 | 467.3 |
| tg128 at depth 4096 | 397.6 | 404.0 | 428.0 | 454.7 |
| tg128 at depth 32,768 | 262.2 | 286.7 | 360.3 | 378.7 |

athanor is ahead on prompts: +2%, +17% and +10% against the current llama.cpp. It is behind in decode: −5% at depth 0, −11% at 4096 and −24% at 32,768 (step 14: −31%).

## The attention merge

Decode attention runs in two kernels (`src/ops/cuda/attn.cu`). `fast_split` reduces each piece of 64 keys to a partial softmax; `attn_merge` combines the pieces in order, one block per query head. The merge loaded a piece and waited for it before combining it, so it walked a chain of 512 trips to memory per layer at depth 32,768. It now loads 16 pieces at once (`MERGE_AHEAD`) and combines them one by one: the same combines in the same order, the same bits (`make cuda test`: 143 passed, 4 skipped, as before). 121 registers, no spills. With 8 pieces at once, depth 32,768 gave 284.8.

A/B, alternating builds, two rounds (`ab/`):

| depth | step 14 | merge | change |
| --- | --- | --- | --- |
| 0 | 443.1, 443.0 | 442.9, 442.6 | none |
| 4096 | 397.8, 397.4 | 404.0, 403.9 | +1.6% |
| 32,768 | 262.4, 262.0 | 286.7, 286.7 | +9.3%, −0.33 ms per token |

## Where the rest goes

Profile of decode at depth 32,768 with the merge change (Nsight Systems 2026.5, graph nodes traced, 32 tokens): per token, `fast_split` takes 6 × 185 µs = 1.11 ms and `attn_merge` 6 × 32 µs = 0.19 ms. Going from depth 0 to 32,768, athanor adds 1.23 ms per token, llama.cpp 0.50 ms. Reading the bf16 cache once (384 MiB per token: 6 layers, 2 KV heads of 256, keys and values) takes some 0.40 ms at the card's bandwidth.

`fast_split` (Nsight Compute 2026.4, one launch): 204 µs, DRAM throughput 37% (349 GB/s), 168 registers per thread, so 3 blocks of 128 threads per SM (25% occupancy, 4.07 waves of 1,026 blocks). The warps mostly wait on shared memory and shuffles (the score of each key and head is a warp reduction of 5 shuffles) and on global loads. Each block does one piece in two tiles, each with a trip for the keys, a trip for the values and three barriers. Capping registers at 128 (`__launch_bounds__(128, 4)`) spills and is slower (279.4 at 32,768). The kernel needs another layout: more keys per block with the next tile's loads in flight, fewer reductions per key. Its per-head arithmetic is shared with `fast_rows` (prompts without scratch), so changing it changes both together.

## Files

- `llama/`: llama-bench's output for both builds.
- `athanor/step14.log`, `step14.json`: the baseline with the commands above.
- `ab/`: the A/B of the merge, two rounds per build.

The Nsight profiles stayed in `/tmp` on the machine; they are not committed.
