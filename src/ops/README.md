# src/ops

Every numeric operator in athanor. Each op is a pair of files plus tests:

```
src/ops/<op>.c    <op>_ref(): scalar, fp32 accumulation, obviously correct, never optimized
                  <op>_fast(): optional SIMD/multithreaded CPU path, only for ops used on CPU at runtime
src/ops/<op>.cu   GPU kernel(s), CUDA C compiled for CUDA and HIP
tests/test_ops.c  ref vs golden data; GPU vs ref; fast vs ref
```

`ops.h` declares the functions with their shapes, dtypes and math. Step 3 landed the CPU references; step 4 the first fast CPU path, `ath_matmul_fast`; step C1 (the `cpu-only` line) `ath_attn_fast` and `ath_gdn_fast`; step C2 the `_fast` versions of the row-wise ops and the AVX-512 paths. The entry point per op that dispatches on the device of its arguments joins `ops.h` with the GPU kernels (step 7). Until then callers use the `_ref` functions, and the forward pass uses the fast paths.

## The references (step 3)

| File | Functions |
| --- | --- |
| `ops.h` | every signature, with shapes, dtypes and math; the conventions below |
| `check.h` | private: argument checks shared by the `_ref` functions, element access (`ld`, `st`) |
| `par.h`, `par.c` (step C2) | private: `ops_par_rows`, an op's rows in ranges on the threads of a pool |
| `simd.h`, `simd.c` (step C2) | private: the CPU checks (`ops_avx512`, `ops_avx512_bf16`, `ops_fma`), `ops_expf` and `ops_expf16`, 16-lane loads and stores of f32 and bf16 |
| `embed.c` | `ath_embed_ref` |
| `matmul.c` | `ath_matmul_ref`: `x · wᵀ` against a weight in checkpoint layout `[M, K]`, in the order of the bf16 dot product for bf16 × bf16 (step C2, below); `ath_matmul_fast` (step 4, below); `ath_mm_weight`, `ath_matmul_pack_bytes`, `ath_matmul_pack`, `ath_matmul_fast_w` (a weight packed once, step C4); `ath_matmul_swiglu_fast` (gate, up and SwiGLU in one pass in long bf16 prompts, step C5); `ath_matmul_rows_fast` (one row of x against chosen rows of a weight, each the contract's dot product in pairs: the draft head's guess over part of the vocabulary, step C6); weights of fewer than 16 rows and the outputs past the last block of 16 with 16 rows of x per register, transposed, the same bits (step C9); Q8_0 and Q8_0_P16 weights wherever bf16 ones go, through `matmul_q8.c` (step C11) |
| `norm.c` | `ath_rmsnorm_ref` (plain or zero-centered: `w_offset` 0 or 1), `ath_rmsnorm_gated_ref` (SiLU gate), `ath_l2norm_ref`; `ath_rmsnorm_groups_*` (a norm per group of the last dimension) and `ath_rmsnorm_gated_act_*` (SiLU or sigmoid gate), step C9 |
| `rope.c` | `ath_rope_ref`: rotate-half on the first `rope_dim` dimensions of each head |
| `act.c` | `ath_swiglu_ref`, `ath_sigmoid_mul_ref`, `ath_add_ref` |
| `attn.c` | `ath_attn_ref`: causal softmax attention with grouped-query heads, the queries being the last T of S positions; `ath_attn_fast` (step C1, below) |
| `conv.c` | `ath_conv_ref`: causal depthwise conv1d over time with a `[K − 1, C]` running state, optional SiLU; `ath_conv_dilated_*` (taps `dilation` inputs apart, step C9); `ath_conv_l2norm_fast` (step C5: the convolution and the L2 norms of its heads in one pass per token) |
| `gdn.c` | `ath_gdn_gates_ref` (decay and write strength) and `ath_gdn_gates_fast` (step C5, on the pool), `ath_gdn_steps_fast` (the state after each token of a pass as well, step C7), `ath_gdn_ref` (gated delta rule, recurrent form, state `[nv, dk, dv]` in f32); `ath_gdn_fast` (step C1, below) |
| `hc.c` (step C9) | Qwen4's residual of several branches: `ath_act_*` (act(scale · x) · mult), `ath_hc_mix_*` (the mean over the branches of the rounded products), `ath_hc_inject_*` (a block's output into every branch), `ath_ple_gate_*` (the n-gram embeddings' gate); the first three on AVX-512, the same bits |
| `moe.c` (step C9) | `ath_moe_route_*` (softmax router, top-k, renormalized); FP8 weights: `ath_fp8_dequant_*` (as the reference's loader: f32 product, then bf16), `ath_matmul_fp8_*` (the matmul of the dequantized weight; decode shapes without a dequantized copy, in registers with VDPBF16PS, one scale per 16-row block and 128 columns; since step C11 the bf16 values read from a table per block of scale, the same bits, and the next 16 rows prefetched as one stream), `ath_matmul_fp8_many` (any number of decode-shaped matmuls in one run: a layer's experts); `ath_fp8_pack_bytes`, `ath_fp8_pack` (step C11: an FP8 weight in panels of 16 rows, pair p of 16 rows in one load, for any number of rows of x, the same bits; `ATH_FP8_PACK_LAYOUT`); `ath_index_topk_ref` (sparse attention's indexer: scores and the best groups, in linear time) |
| `matmul_q8.c`, `q8_0.h` (step C11) | Q8_0 weights: `ath_q8_0_quantize` (GGML's `quantize_row_q8_0_ref`, value for value, into Q8_0 or Q8_0_P16); the order of a Q8_0 dot product (per block of 32 the terms in bf16 pairs from zero, or in order with f32 x, then `fma(scale, block sum, acc)`), its reference `ops_q8_dot` and the vector path on panels (12 rows of x per pass, one VDPBF16PS per row and pair of 16 outputs), which `matmul.c` calls; `q8_0.h` is private to the ops |
| `sample.c` (step 5) | `ath_sample_ref`: the next token from the logits, below |

Conventions, stated once in `ops.h`:

- Tensors are `ath_tensor` descriptors: contiguous, row-major, in host memory. Activations and weights are f32 or bf16 in any mix; the dtype of an output is the dtype the result is rounded to.
- Arithmetic and accumulation in fp32, one rounding at the end. An intermediate rounding happens only where the reference does it and the contract records it (the normalized value in `rmsnorm_gated`, the cos/sin tables in `rope`).
- exp is `ops_expf` (`simd.h`, step C2): glibc's `expf` algorithm with its FMA build's roundings, the same bits as this project's development machine's libm for every input, and the same on every machine.
- A bf16 × bf16 matmul sums in the order of the CPU's bf16 dot product, VDPBF16PS (step C2, the maintainer's decision under invariant 6): pairs of k in order, the odd term of each pair first, the exact product added with one rounding per step, values below 2^-126 flushed to zero. Any other dtype combination sums in order of k, a rounded product and a rounded sum per step.
- `_ref` functions allocate nothing: the state of `conv` and `gdn` is the caller's tensor, read and updated in place, which is also how decode works.
- Ops know shapes, never models: the zero-centered RMSNorm is `w_offset = 1`, the Gated DeltaNet query scale and L2-norm epsilon are arguments, the L2 norm is a separate op that the family composes before the recurrence.

Every function is tested on hand-computed cases in `tests/test_ops.c` and against the reference implementation on real weights in `tests/test_golden.c` (`tests/README.md`).

## Fast CPU paths (step 4)

`ath_matmul_fast` (`matmul.c`, task 4.7) computes the same sums as `ath_matmul_ref`, in the same order, so its results are the same bits, with any number of threads. The reference is slow because each output is one chain of fp32 additions, and every addition waits for the previous one. The fast path computes 8 outputs at once on each thread. Each one is still its own chain in order of k, with a rounded product and a rounded sum per step, and no fused multiply-add. The chains overlap in the core's pipelines, and blocks of 8 outputs are spread over the threads of an `ath_pool` (`src/core/threads.h`).

- Every row of x passes over a block before the next block starts, so the block's weights stay in cache across the tokens of a prompt.
- The weights keep the checkpoint layout: no copy, no repacking.
- Weights in f32 (only in tests) and the last partial block run one output at a time, as the reference.
- A matmul under 2^18 multiply-adds stays on the calling thread.
- Since step C1 the blocks are split into 4 tasks per thread. The pool gives each task to whichever thread is free, so a core slowed by other work runs fewer of them instead of holding the matmul up.
- The inner loop reads bf16 weights directly instead of through `ld`. A branch on the dtype inside it stops the compiler from keeping the 8 accumulators in registers and costs half the speed.

| Variant (one token, Ryzen 7 9800X3D, measured once; not a performance claim) | One thread | 8 threads |
| --- | --- | --- |
| `ath_matmul_fast` against `ath_matmul_ref`, 3584 × 1024 and 248320 × 1024 | 3.4× to 3.5× | 12× to 16× |

`tests/test_ops.c` (`matmul_fast_same_bits`) and every matmul record of `tests/test_golden.c` check the bits against the reference. The f32 inputs there would show a fused multiply-add, whose single rounding differs from the reference's two. The faster variant that was measured and not chosen, AVX-512 across outputs on repacked weights, is in `docs/proposals/cpu-matmul-avx512.md`.

### Attention and Gated DeltaNet on the pool (step C1)

`ath_attn_fast` and `ath_gdn_fast` run their references' arithmetic on the threads of a pool. Each reference computes one unit of work with a function its fast path shares, so the bits are the same by construction, with any number of threads:

| Op | Unit (shared function) | Task | Why this split |
| --- | --- | --- | --- |
| `ath_attn_fast` | one query and head (`attend`) | one head over 16 queries, from the last block to the first | under the causal mask the last queries see the most keys: the long tasks start first and the short ones fill the gaps |
| `ath_gdn_fast` | one value head over every token (`run_head`) | one value head | the recurrence is sequential in time but independent per head; the heads cost the same |

- The Gated DeltaNet reference loops over heads, then tokens, so a head's state stays in cache for the whole sequence. Before step C1 it looped over tokens, then heads; the arithmetic of each head is unchanged.
- Under 2^18 multiply-adds, the threshold of `ath_matmul_fast`, both stay on the calling thread.
- `tests/test_ops.c` (`attn_fast_same_bits`, `gdn_fast_same_bits`) checks the bits. The golden tests go through them by way of the forward pass.

On a 1298-token prompt at 8 threads the prefill went from about 40 s to about 22 s (Ryzen 7 9800X3D, measured in one session; not a performance claim; `docs/STATUS.md`, step C1).

### Every op on the pool, and AVX-512 (step C2)

The rule stays the one of step 4: a fast path gives its reference's bits, with any number of threads. Step C2 adds two ways of keeping it.

- **Ranges of rows.** `ath_rmsnorm_fast`, `ath_rmsnorm_gated_fast`, `ath_l2norm_fast`, `ath_rope_fast`, `ath_swiglu_fast`, `ath_sigmoid_mul_fast`, `ath_add_fast` and `ath_conv_fast` run their reference's loop, written as a function of a range of rows (elements; channels for the convolution), through `ops_par_rows` (`par.h`).
- **One lane, one chain.** The AVX-512 paths put different outputs in the 16 lanes of a register (matmul outputs, attention queries, Gated DeltaNet state columns, elements), never different terms of one sum. Each lane then does the reference's operations in the reference's order, with a separate multiply and add where the reference rounds twice.

| Path | Used when | What a register holds |
| --- | --- | --- |
| matmul, bf16 blocks (step C4) | x and w bf16, AVX512_BF16, at least 256 rows, a scratch arena | a block of 6 rows × 64 outputs in 24 registers, oneDNN's shape: per pair of k, 4 loads of the weights' pairs (panels `[pairs][16]`) and 6 broadcasts of the rows' pairs read straight from x |
| matmul, bf16 tiles | x and w bf16, AVX512_BF16, 8 to 255 rows, a scratch arena | 16 outputs of one row; one VDPBF16PS per row and pair of k, on x and the weights packed as 32-bit pairs `[pairs][16]` in scratch |
| matmul, bf16 rows | x and w bf16, AVX512_BF16, fewer than 8 rows (decode) | 16 outputs of one row, from 16 weight rows × 16 pairs transposed in registers; the next 32 KB block prefetched into L2. On a packed weight (step C4) one load per pair, the panel read as one stream |
| matmul, fp32 tiles | x or w f32, AVX-512, at least 8 rows, a scratch arena | 16 outputs of one row; multiply by a broadcast of x, then add |
| attention, prefill | AVX-512, at least 16 queries, a scratch arena | 16 queries; score tiles of 16 keys, keys and values converted to fp32 once per call; the scaled scores kept per thread (`ath_pool_self`); exp on 16 lanes; the weighted values 4 queries × 64 dimensions per register block (step C4), each value read once for the 4. With q, k, v bf16 (step C4) the pairs order: VDPBF16PS for the scores (queries' pairs of dimensions, keys packed as pairs) and for the weighted values (values packed in pairs of keys, e in bf16 pairs) |
| attention, decode, pairs order (step C4) | AVX512_BF16, q, k, v bf16, d a multiple of 32 | 16 keys per register from 16 key rows × 16 pairs transposed; the values of two keys interleaved into pairs per 16 dimensions |
| attention, decode (step C3) | AVX-512, fewer than 16 queries, d and dv multiples of 16, a scratch arena | 16 keys, from 16 key rows transposed in registers. Three runs: scores per KV head and 256 keys for every query head of the group, the softmax per pair, the weighted values per KV head and 16 dimensions, so a KV head's keys and values are read once for its group |
| Gated DeltaNet | AVX-512, dv a multiple of 16 | 16 columns of a head's state, over every token. For a prompt (step C4: at least 8 tokens, dk at most 128) a task runs 4 blocks of 16 columns, their chains interleaved, on a private contiguous copy of its rows written back at the end |
| norms, activations, convolution | AVX-512 | 16 elements (16 channels for the convolution); the statistic of a norm stays one chain per row, 16 rows at a time in the lanes of a register since step C4 (16 × 16 transposes). The convolution of a prompt (step C4: at least 16 tokens) runs by ranges of tokens over whole rows, its weights converted to fp32 `[K][C]` once per call, the state written after the run |

- The paths are chosen at run time (`simd.h`); the build has no `-march`. `ATH_NO_AVX512=1` turns them off (the tests use it to check the scalar paths).
- Without AVX512_BF16 a bf16 × bf16 matmul runs `dot_pairs`, the order in scalar C, the same bits.
- The packing of the tiles lives in the scratch arena for one call: the weights keep the checkpoint layout. Since step C4 a weight can be packed once (`ath_matmul_pack`, the layout `[M / 16][ceil(K / 2)][16]` of 32-bit pairs that the tiles path packs per call); `ath_matmul_fast_w` and `ath_matmul_fast_n` then skip that packing in prompts and read the panels in order in decode. The bits are the same: the packed layout only moves the same pairs, and the zero high half of the last pair for K odd adds a zero product, as `dot_pairs` does.
- `tests/test_ops.c` checks every path against its reference (`*_fast_same_bits`, `expf_same_bits`); `tests/test_golden.c` runs the matmul records through both the rows and the tiles path.

At 8192 tokens the prefill went from 40.6 to 1480 tokens/s, against llama.cpp's 1257 in the same session (report `docs/results/2026-12-17-c2-cpu-compare/`).

Step C4 (the CPU prefill above vLLM) changes the speed of these paths and nothing else; `docs/STATUS.md` lists its tasks.

`ath_matmul_fast_n` (step C3) takes the matmuls that read the same activations (q, k, v; qkv, z, a, b; gate, up). In a bf16 decode step it runs the blocks of all of them in one run of the pool, each output with `ath_matmul_fast`'s bits; otherwise it calls `ath_matmul_fast` once per matmul. With it and the decode path of attention, decode went from 32.4 to 35.7 tokens/s after a short prompt and from 17.1 to 32.0 after 8192 tokens, against llama.cpp's 35.4 and 31.4 on the same 8 threads (report `docs/results/2026-12-17-c3-cpu-decode/`).

## Op list

| Op | Content | Step |
| --- | --- | --- |
| `embed` | token embedding lookup | 3 |
| `norm` | RMSNorm (parameterization per contract), gated RMSNorm, L2 norm | 3, C2 (fast) |
| `rope` | rotary embedding, full or partial | 3, C2 (fast) |
| `act` | SwiGLU, sigmoid gates, residual add | 3, C2 (fast) |
| `matmul` | dense GEMM/GEMV for bf16 and f32; per-format GEMV/GEMM from phase 2 | 3 (ref), 4 (fast CPU), C2 (AVX-512, the bf16 order), 7 (GPU), 9–10 (fast GPU) |
| `attn` | causal attention with GQA: naive reference, on the CPU pool since C1, AVX-512 prefill since C2; tiled prefill and split-K decode on GPU | 3, C1, C2, 7, 9, 10 |
| `conv` | short depthwise causal conv1d with state | 3, C2 (fast) |
| `gdn` | Gated DeltaNet: gates; recurrent reference (CPU and GPU decode), on the CPU pool per head since C1, per 16 state columns on AVX-512 since C2; chunkwise-parallel GPU prefill | 3, C1, C2, 7, 10 |
| `moe` | router top-k, expert dispatch, grouped GEMM, shared expert | 12 |
| `sample` | greedy, temperature, top-k, top-p, min-p (step 5); presence and repetition penalties later; GPU sampling | 5, 9 |
| `quant` | (de)quantization per format | Q1 |

Backward functions for each op are added in phase 4 (T1) in the same files, with gradient checks.

## Sampling (step 5)

`ath_sample_ref` chooses the next token from one row of logits. Greedy (temperature 0, or top-k 1) takes the largest logit, the lowest id among equals. Otherwise the candidates are ordered from the most likely and filtered in the order of transformers' logits warpers: temperature, top-k (a sorted list of the k best kept while scanning, about one comparison per token for small k), top-p (the shortest prefix whose probability reaches p, at least one token), min-p (drop tokens below min-p times the best). The token is where `u` falls in the cumulative distribution of the kept candidates. `u` is a uniform number in [0, 1) that the caller draws from its own generator (`ath_rng`, `src/core/rng.h`), so the op is deterministic and its tests are hand-computed: `tests/test_text.c` (`sample_rules`, and `sample_distribution`, 40,000 draws with a fixed seed against the softmax). The reference implementation records no sampling, so there is no golden data; the GPU kernel comes with GPU sampling in step 9.

## Rules

- Kernels are parameterized by shape; specializations for hot shapes (head dimension, group size) are instantiated by macros in one place per op.
- Fused or model-specific kernels do not belong here: they go in `src/models/<family>/fused.cu`.
- The `_ref` functions are the truth. Optimizations go in `_fast` or `.cu`, never in `_ref`. A change of a reference's numerics (step C2: `ops_expf`, the bf16 order of the matmul) is a decision under invariant 6, not an optimization.
