# athanor against llama.cpp on the GPU: Qwen3.5-0.8B

The first check of the gpu-only line's optimization work, at the maintainer's request (2026-12-22): one engine at a time, llama.cpp first. Each check takes 3 to 5 minutes; long runs go to the night (`docs/STATUS.md`, step 15, Decisions).

Measured on 2026-12-22, 13:50 to 15:10, on the RTX 5080 (driver 580, CUDA 13.5) of the development machine. One program ran at a time, with a desktop session open as in steps 9 to 14.

## Builds

- **athanor**: `gpu-only`. The baseline is step 14's source (`01276f0`; no source file changed in step 15), built from `git archive 01276f0`. The changes, in order: the attention merge, then a new layout of the split kernel with a second merge and streaming loads (below).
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

| test | athanor, step 14 | athanor, merge | athanor, layout | llama.cpp `5220a2d` | llama.cpp `de66854b` |
| --- | --- | --- | --- | --- | --- |
| pp512 | 49,389 | (unchanged) | (unchanged) | 44,978 ± 2,511 | 48,328 ± 2,351 |
| pp4096 | 57,953 | (unchanged) | (unchanged) | 44,764 ± 3,461 | 49,366 ± 1,832 |
| pp32768 | 41,779 | (unchanged) | (unchanged) | 35,856 ± 262 | 38,126 ± 167 |
| tg128 at depth 0 | 443.0 | 442.8 | 463.3 | 438.6 | 467.3 |
| tg128 at depth 4096 | 397.6 | 404.0 | 448.0 | 428.0 | 454.7 |
| tg128 at depth 32,768 | 262.2 | 286.7 | 365.7 | 360.3 | 378.7 |

athanor is ahead on prompts: +2%, +17% and +10% against the current llama.cpp. In decode it was behind by 5% at depth 0, 13% at 4096 and 31% at 32,768 (step 14). After the two changes it is behind by 0.9%, 1.5% and 3.4%. Prompts with the layout, one round of 3 runs against step 14's build: 49,400 against 49,594, 57,976 against 58,238, 41,769 against 41,785 (the prompts use the tensor-core kernel, which did not change).

## The attention merge

Decode attention runs in two kernels (`src/ops/cuda/attn.cu`). `fast_split` reduces each piece of 64 keys to a partial softmax; `attn_merge` combines the pieces in order, one block per query head. The merge loaded a piece and waited for it before combining it, so it walked a chain of 512 trips to memory per layer at depth 32,768. It now loads 16 pieces at once (`MERGE_AHEAD`) and combines them one by one: the same combines in the same order, the same bits (`make cuda test`: 143 passed, 4 skipped, as before). 121 registers, no spills. With 8 pieces at once, depth 32,768 gave 284.8.

A/B, alternating builds, two rounds (`ab/`):

| depth | step 14 | merge | change |
| --- | --- | --- | --- |
| 0 | 443.1, 443.0 | 442.9, 442.6 | none |
| 4096 | 397.8, 397.4 | 404.0, 403.9 | +1.6% |
| 32,768 | 262.4, 262.0 | 286.7, 286.7 | +9.3%, −0.33 ms per token |

## The split kernel's new layout

`fast_split` did one piece of 64 keys per block of 4 warps, in two tiles of 32 keys. Each tile had a trip for the keys, a trip for the values and three barriers, and the scores of 4 heads by 32 keys came from 128 warp reductions of 5 shuffles each. Now:

- **Groups of 8 keys, one warp each.** Group i of a piece goes to warp i mod 4, and each warp keeps its own softmax state over its groups, as FlashAttention does over tiles. The block meets once per piece, at the end, where warp 0 combines the four states in warp order.
- **One reduction per group.** Each lane computes its parts of the group's 8G dots (G query heads, 8 keys). A single exchange (`k_warp_sumn`: 15 shuffles for 16 dots, 31 for 32) leaves each lane with one score. Every sum is the one the 5-shuffle butterfly gives, to the bit.
- **Values loaded early.** The values' loads go out before that reduction, so their trip to memory overlaps it and the softmax.
- **Compiled per cache dtype and per G** (`kvrow`). A bf16 row holds 4 registers until it is used.
- **2 query heads per block** (`FAST_SPLIT_G`), 140 registers. With 4 heads it takes 187 registers and decodes 340.0 against 341.2 at 32,768. The head pairs vary fastest in the grid, so the two pairs that read the same keys run together and the second finds them in L2.
- **Same bits for rows and split.** A head's arithmetic is the same whatever G is, so rows and split still give the same bits. Attention's bits change against step 14, within the same tolerances: of the golden records' four attention errors one moved, a decode case from 3.80e-6 to 3.50e-6 (tolerance 5e-5); the forward record's mean KL on the GPU 4.414e-4 against 4.399e-4 in bf16, 4.966e-4 against 4.953e-4 with the int8 cache.

The merge was then a quarter of attention's time. It had one block per query head (8 blocks in a decode step), and each thread held 16 pieces' loads in flight, 130 kB across the GPU. Each block now takes 32 elements of a head (64 blocks). Its four warps load 64 pieces into shared memory while warp 0 combines the previous 64: the same combines in the same order, the same bits. Its time per layer at 32,768 went from 28.5 to 10.3 µs. Loading 128 pieces at once changes nothing.

Last, the profile showed kernels unrelated to depth running slower at 32,768 than at depth 0: the RMS norms, the Gated DeltaNet decode and the conv step took some 80 µs more per token in all. Reading the 384 MiB of cache per token evicts their small state from L2. Keys and values are now loaded with the streaming hint (`__ldcs`): 4096 went from 427.5 to 448.1, 32,768 from 354.4 to 366.0, with `fast_split` itself unchanged (90.9 µs). The same hint on the merge's loads, or an evict-first policy on the GEMV's weights, changes nothing.

Step by step at depths 0, 4096 and 32,768 (one round each):

| change | 0 | 4096 | 32,768 |
| --- | --- | --- | --- |
| step 14 | 443.0 | 397.7 | 262.3 |
| the merge (16 pieces) | 442.8 | 404.0 | 286.7 |
| the new layout, 4 heads per block | 457.6 | 420.9 | 325.5 |
| 2 heads per block | 463.3 | 425.0 | 341.2 |
| the merge by slices | 463.4 | 427.5 | 354.4 |
| streaming loads of keys and values | 463.4 | 448.1 | 366.0 |

The step-1 restructuring was tried before the layout, with the same bits (the transposed reduction): it did not change the speed. Loading values with the keys took 240 registers and was slower at depth (278.4). Capping the new kernel at 128 registers gives +0.5% at 32,768 with a 16-byte spill; at 96 registers it spills 136 bytes and is slower. Neither was kept.

`make cuda test`: 143 passed, 4 skipped. `gpu_attn` gained a case with groups of 3 query heads, where a split block takes one head, and a value width (40) that is not a multiple of the merge's slice.

A/B against step 14's build, alternating builds, two rounds (`ab/tg-step14-l*`, `ab/tg-layout-*`):

| depth | step 14 | layout | change |
| --- | --- | --- | --- |
| 0 | 443.1, 442.5 | 463.3, 463.0 | +4.6% |
| 4096 | 397.8, 397.4 | 448.0, 447.9 | +12.7% |
| 32,768 | 262.3, 262.0 | 365.7, 365.7 | +39.5%, −1.08 ms per token |

## Where the rest goes

At depth 32,768, profiled at 32 tokens with Nsight Systems, per layer:

| engine | attention | combine |
| --- | --- | --- |
| llama.cpp | `flash_attn_ext_vec` 79.0 µs | `flash_attn_combine_results` 9.6 µs |
| athanor | `fast_split` 90.9 µs | `attn_merge` 10.6 µs |

Reading one layer's cache, 64 MiB, at the card's bandwidth takes some 70 µs. llama.cpp's kernel takes 128 keys per block per round, 8 threads per key, one query head per block. At depth 0 the gap is 0.9%.

### Before the layout (the merge change)

Profile of decode at depth 32,768 with the merge change (Nsight Systems 2026.5, graph nodes traced, 32 tokens): per token, `fast_split` takes 6 × 185 µs = 1.11 ms and `attn_merge` 6 × 32 µs = 0.19 ms. Going from depth 0 to 32,768, athanor adds 1.23 ms per token, llama.cpp 0.50 ms. Reading the bf16 cache once (384 MiB per token: 6 layers, 2 KV heads of 256, keys and values) takes some 0.40 ms at the card's bandwidth.

`fast_split` (Nsight Compute 2026.4, one launch): 204 µs, DRAM throughput 37% (349 GB/s), 168 registers per thread, so 3 blocks of 128 threads per SM (25% occupancy, 4.07 waves of 1,026 blocks). The warps mostly wait on shared memory and shuffles (the score of each key and head is a warp reduction of 5 shuffles) and on global loads. Each block does one piece in two tiles, each with a trip for the keys, a trip for the values and three barriers. Capping registers at 128 (`__launch_bounds__(128, 4)`) spills and is slower (279.4 at 32,768). The kernel needs another layout: more keys per block with the next tile's loads in flight, fewer reductions per key. Its per-head arithmetic is shared with `fast_rows` (prompts without scratch), so changing it changes both together.

## Files

- `llama/`: llama-bench's output for both builds.
- `athanor/step14.log`, `step14.json`: the baseline with the commands above.
- `ab/`: the A/B of the merge (`tg-step14-{1,2}`, `tg-merge-*`) and of the layout (`tg-step14-l{1,2}`, `tg-layout-*`), two rounds per build.

The Nsight profiles stayed in `/tmp` on the machine; they are not committed.
