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
