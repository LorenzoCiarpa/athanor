# The CPU suite: athanor, llama.cpp and vLLM on Qwen3.5-0.8B

A short suite to run after each change on the `cpu-only` line: `tools/dev/cpu_suite.sh <out_dir>` measures the three engines one at a time, each for under a minute (vLLM also pays about 30 s of start-up per process). Machine, model files and method as in the step C2 report (`docs/results/2026-12-17-c2-cpu-compare/README.md`): Ryzen 7 9800X3D (8 cores, SMT off), 64 GB DDR5, gcc 15.2.0, glibc 2.43; Qwen3.5-0.8B bf16 (safetensors revision `2fc0636`, and its bf16 GGUF for llama.cpp).

Tests, named as llama-bench names them, 3 measured runs after 1 warm-up, pseudo-random ids: `pp128`, `pp512`, `pp4096` (prefill), `tg64@d0`, `tg64@d4096` (decode after a prompt of D ids). Each engine at its best known setting: athanor 8 threads; llama.cpp `5220a2d` 8 threads and `-ub 512` for prefill, 7 threads for decode, `-fa 1`; vLLM 0.35.0 (CPU wheel) 8 threads for prefill, its default binding (7 threads) for decode, and a 2-id prompt for d0 (a 1-id prompt fails in its CPU convolution).

## run1 (2026-12-18 16:00, athanor `de75d2e`, end of step C3)

Tokens per second; athanor and vLLM the median, llama.cpp the mean.

| Test | athanor | llama.cpp | vLLM |
| --- | --- | --- | --- |
| pp128 | 1396 | 1245 (±204) | **2084** |
| pp512 | 1934 | 1691 | **2861** |
| pp4096 | 1791 | 1366 | **2496** |
| tg64@d0 | 34.3 | **36.5** | 28.2 |
| tg64@d4096 | 31.3 | **35.3** | 27.1 |

Wall time: athanor 30 s; llama.cpp 15 + 14 s; vLLM 49 + 62 s, of which 34 + 31 s start-up and 8 + 26 s measured.

Both athanor and llama.cpp ran 3 to 5 % below their C3 report this afternoon (desktop applications open); compare within one session.

## Where athanor's time goes (run1, temporary timers)

A scratch build with a timer around every op call of `src/models/qwen35/forward.c` and around the phases of the matmul tiles path (not committed). Milliseconds per forward call; the timed build runs at the speed of the plain one.

| Part | pp512 | pp4096 | decode d0 | decode d4096 |
| --- | --- | --- | --- | --- |
| matmul (layers) | 173.6 | 1174.0 | 19.62 | 21.12 |
| of which packing the weights | 25.8 | 49.7 | | |
| of which packing x | 5.0 | 53.0 | | |
| lm_head | 8.9 | 9.7 | 8.62 | 8.75 |
| attention | 10.1 | 426.3 | 0.17 | 2.09 |
| Gated DeltaNet (gates and recurrence) | 54.1 | 428.7 | 0.86 | 1.16 |
| convolution | 6.9 | 91.3 | 0.33 | 0.33 |
| norms | 12.0 | 102.8 | 0.16 | 0.16 |
| elementwise (RoPE, SwiGLU, gates, adds) | 10.1 | 65.0 | 0.10 | 0.11 |
| the rest (embedding, copies) | 4.5 | 64.3 | 0.06 | 0.06 |
| total | 280.2 | 2362.1 | 29.92 | 33.76 |

What the numbers mean:

- **Decode.** A token reads 1505 MB of weights (layers 996 MB, lm_head 509 MB). The lm_head runs at 59 GB/s, the layers' matmuls at 51 GB/s; the machine streams 62.7 GB/s. Everything else takes 1.7 ms per token at d0. At d4096 attention reads 50 MB of keys and values in 2.1 ms (24 GB/s), and the layers' matmuls take 1.5 ms more than at d0.
- **Prefill.** The tiles of the matmul run at 3.9 TFLOP/s on 8 cores (about 1.0 GFLOP per token). Gated DeltaNet's recurrence runs at about 0.36 TFLOP/s (about 38 MFLOP per token), and attention at about 1.0 TFLOP/s at 4096 tokens. Everything but the matmul is 35 % of a 512-token prefill and 50 % of a 4096-token one.

## run2 (2026-12-18 17:43, athanor `99a09c3`, step C4's code)

The same suite after tasks C4.2 to C4.8. The machine was not idle: a browser used about one core, and the load average was about 4 during the run, so every engine's numbers vary more than in run1 (athanor's pp512 ranged from 2608 to 2723, vLLM's pp4096 from 2270 to 2545). Compare within the session.

| Test | athanor | llama.cpp | vLLM |
| --- | --- | --- | --- |
| pp128 | **2210** | 1499 | 2085 |
| pp512 | 2632 | 1818 | **2947** |
| pp4096 | 2272 | 1505 | **2388** |
| tg64@d0 | 34.8 (min 30.8, max 37.6) | **37.5** | 32.0 |
| tg64@d4096 | 34.8 | **35.7** | 31.3 |

Wall time: athanor 25 s; llama.cpp 12 + 14 s; vLLM 37 + 54 s, of which 24 + 24 s start-up.

A profile right after (`run2/athanor_profile.txt`, same load) put athanor at 2654 and 2403 tokens/s at 512 and 4096 tokens and decoding at 38.2 and 34.9 tokens/s. On a quieter machine during the step's A/B checks athanor prefilled about 2750 tokens/s at 512 tokens and 2390 at 4096.

### Against run1

| Test | athanor run1 | athanor run2 | vLLM run1 | vLLM run2 |
| --- | --- | --- | --- | --- |
| pp128 | 1396 | 2210 | 2084 | 2085 |
| pp512 | 1934 | 2632 | 2861 | 2947 |
| pp4096 | 1791 | 2272 | 2496 | 2388 |
| tg64@d0 | 34.3 | 34.8 (38.2 in the profile run) | 28.2 | 32.0 |
| tg64@d4096 | 31.3 | 34.8 | 27.1 | 31.3 |

### How the prefill got there (A/B against the previous commit, alternating the binaries)

| Commit | Change | Effect |
| --- | --- | --- |
| `b4ed658` | Gated DeltaNet: 4 column blocks per task on a private copy of the state | recurrence 54 → 17 ms at 512 tokens, 429 → 142 ms at 4096; pp512 +14 %, pp4096 +14 % |
| `1b8119b` | matmul weights packed once (`ath_model_prepare`) | pp128 +30 %, pp512 +7 %, pp4096 +5 %; decode 34.2 → 38.0 tokens/s at d0, 33.2 → 35.2 at d4096 |
| `f0e677f` | convolution by tokens; column copies on the pool | at 4096 tokens convolution 90 → 54 ms, rest 62 → 56 ms |
| `8ef8908` | attention's weighted values 4 queries at a time | attention 417 → 250 ms at 4096 tokens (pp4096 about +9 %) |
| `d7a96c7` | the norms' statistic 16 rows at a time | norms 100 → 76 ms at 4096 tokens, 9.8 → 5.9 ms at 512 |
| `5d0cc57` | x packed once per input of `ath_matmul_fast_n`; q, k, v without copies | pp512 about +1 %; rest 56 → 14 ms at 4096 tokens |

Every commit keeps the references' bits: the op tests, `test_golden`, `test_forward` (mean KL 1.907e-04) and the md5 of a greedy `athanor chat` on a 635-token prompt (`36b52865…`) with and without `ATH_NO_AVX512=1`.

### Where the time goes now (profile run, milliseconds per call)

| Part | pp512 | pp4096 | decode d0 | decode d4096 |
| --- | --- | --- | --- | --- |
| matmul | 148.3 | 1106.8 | 17.02 | 17.41 |
| head | 8.8 | 9.1 | 8.19 | 8.25 |
| attention | 7.0 | 251.2 | 0.10 | 1.66 |
| recurrence | 17.9 | 140.2 | 0.51 | 0.53 |
| conv | 6.3 | 52.3 | 0.33 | 0.34 |
| norm | 8.6 | 83.0 | 0.15 | 0.17 |
| elementwise | 11.4 | 63.7 | 0.09 | 0.10 |
| rest | 2.2 | 13.9 | 0.03 | 0.06 |
| total | 210.4 | 1720.4 | 26.41 | 28.51 |

- **The matmul is now most of a short prompt**: about 70 % at 512 tokens. Its tiles run at about 1.65 VDPBF16PS per cycle on each of 8 cores at about 4.75 GHz (about 4 TFLOP/s), against the 2 per cycle the CPU issues; on one core the same kernel reaches about 1.8. vLLM's whole 512-token prefill (about 170 ms in run2) is barely more than athanor's matmuls alone, so its GEMM (oneDNN, weights packed at load) is faster than athanor's.
- **Measured and dropped**: other tile shapes (2 panels × 8 rows, the broadcast as the instruction's memory operand), a prefetch of the next weight panel, the panel and tile loops swapped, a prompt fed in pieces of 512 to 2048 tokens. None changed the time. A first microbenchmark of the tile kernel seemed to run at twice athanor's rate; GCC had removed one of its two kernel calls per iteration (they wrote the same outputs), and with distinct outputs the rates matched.

## run3 (2026-12-18 18:39, athanor `a82b05f`)

After task C4.10 (the matmul in blocks of 6 rows × 64 outputs, the pool spinning in long prompts) and C4.11 (attention in the order of the bf16 dot product, a numerics change under invariant 6: mean KL 1.907e-04 → 2.129e-04). A quieter machine than run2 (load average about 1.5 at the start).

| Test | athanor | llama.cpp | vLLM |
| --- | --- | --- | --- |
| pp128 | **2159** | 1574 | 2113 |
| pp512 | 3003 | 1772 | **3078** |
| pp4096 | **2904** | 1568 | 2617 |
| tg64@d0 | **38.3** | 37.9 | 31.8 |
| tg64@d4096 | 35.8 | **35.9** | 31.6 |

vLLM's own numbers vary by about ±5 % between sessions (pp512 2861, 2947 and 3078 in run1 to run3), so at 512 tokens the two are within that spread; at 4096 tokens athanor is 11 % ahead, at 128 2 %. Decode is level with llama.cpp at its best setting (7 threads).

### The GEMM against vLLM's (`tools/dev/gemm_bench.c`, `gemm_bench_vllm.py`)

The model's six matmul shapes, 8 threads, an idle machine, TFLOP/s:

| Shape (M × K) | athanor 16 × 16 tiles, 512 rows | oneDNN, 512 rows | athanor 16 × 16, 4096 | oneDNN, 4096 |
| --- | --- | --- | --- | --- |
| 2048 × 1024 | 3.51 | 4.79 | 3.86 | 4.68 |
| 3584 × 1024 | 3.77 | 4.77 | 3.78 | 4.60 |
| 1024 × 3584 | 3.72 | 4.62 | 3.79 | 4.57 |
| 1024 × 2048 | 3.69 | 4.65 | 3.90 | 4.57 |
| 4096 × 1024 | 3.70 | 4.70 | 3.92 | 3.95 |
| 512 × 1024 | 3.77 | 4.63 | 3.95 | 4.70 |

One thread: oneDNN 0.64 TFLOP/s, athanor's tiles 0.57, the blocks of C4.10 0.63. Summed over the six shapes, in one session: tiles 4.38 and 34.1 ms at 512 and 4096 rows, blocks 4.05 and 30.3, oneDNN 3.54 and 30.1; with the pool spinning the blocks reached 3.62 ms at 512 rows.

## run4 and run5 (2026-12-18 19:46 and 19:50, athanor `f706954`, end of step C5's code)

After step C5: the recurrence in one pass per token and its gates on the pool, the matmuls of one input in one run of the pool, the pool's threads yielding while they spin (and spinning from 16-token calls), gate, up and SwiGLU in one pass, the convolution with the L2 norms of q and k. The machine was in use (load average 3 to 4.8); llama.cpp's 128-token prefill was disturbed in both runs (849 ± 37 and 441 ± 364 tokens/s), so its column is shown for 512 and 4096 only.

| Test | athanor run4 | athanor run5 | llama.cpp run5 | vLLM run4 | vLLM run5 |
| --- | --- | --- | --- | --- | --- |
| pp128 | 2167 | 2196 | (disturbed) | 2225 | 2115 |
| pp512 | 2859 | 2865 | 1778 | 2920 | 3062 |
| pp4096 | 3075 | 3030 | 1542 | 2606 | 2610 |
| tg64@d0 | 38.1 | 37.8 | 36.9 | 32.9 | 32.2 |
| tg64@d4096 | 35.3 | 35.3 | 35.8 | 31.5 | 31.5 |

The suite's pp512 for athanor (about 2860) did not reproduce right after: the same command, after a 10 s pause, gave pp128 2206, pp512 3221, pp4096 3037, and the A/B runs of the step gave 3200 to 3270 at 512 tokens. Within these sessions: at 4096 tokens athanor is 16 to 18 % ahead of vLLM and about twice llama.cpp; at 512 the two are within vLLM's spread; decode is above llama.cpp at d0 and level at d4096.

### Step C5 in A/B (alternating with the previous commit; ms per call unless stated)

| Commit | Change | Effect |
| --- | --- | --- |
| `17742f8` | the recurrence in one pass per token; the gates on the pool | recurrence 142 → 120 at 4096 tokens, 18.7 → 14.5 at 512 |
| `843f39d` | spinning threads yield every 64 pauses | with one core busy: pp512 1600 → 2463 tokens/s (sleeping workers 2416); idle: pp4096 +1.5 to 2 % |
| `40a0c76` | a long prompt's matmuls of one input in one run | matmuls 137.7 → 128.8 at 512 tokens, 992 → 979 at 4096 |
| `318e6ac` | spinning from 16-token calls | pp128 +4.5 % idle, +2.5 % with one core busy |
| `c30ab45` | a short prompt's matmuls: one packing of x, one run | matmuls 37.1 → 35.2 at 128 tokens |
| `526eece` | gate, up and SwiGLU in one pass | elementwise 64 → 25 at 4096, matmuls +25; pp4096 about +2 % |
| `f706954` | the convolution with the L2 norms of q and k | at 4096: convolution 52 → 68, norms 78 → 33; pp4096 about +2 % |

Measured and dropped: the residual addition fused with the next RMSNorm (norms and elementwise together 103 ms at 4096 tokens before and after; the separate addition was already a fast streaming pass).

What the measurements showed:

- **The recurrence** alone runs at about 2.3 TSC cycles per token, row and block of 16 columns on one thread, near the 2 its 4 multiplies need: its loop was already close to its limit; a third of the profile's "recurrence" was the gates, on the calling thread.
- **The L2 norms** take 0.23 ms per call alone and took about 1.2 ms in the model, where q and k, just written by the convolution, come back from memory (a Gated DeltaNet layer's tensors at 4096 tokens do not fit L3). That is where a fusion pays; the residual addition and norm work on a tensor 8 times smaller.
- **Spinning** is fragile when another process wants a core: the pool's 8 threads then fight it, and pure spinning lost a third at 512 tokens. Yielding every 64 pauses keeps the gain on an idle machine and loses nothing under load.
