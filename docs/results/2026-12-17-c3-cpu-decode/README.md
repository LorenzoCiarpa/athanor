# Step C3: athanor's CPU decode against llama.cpp

Report for step C3 of the `cpu-only` line (`docs/STATUS.md`, `docs/PLAN.md` §11), as `docs/BENCHMARKS.md` asks. One session, 2026-12-17 02:14 to 02:22, on an otherwise idle machine: athanor at commit `b41db2d` (end of the step's code), then llama.cpp, one at a time (`run_final.sh`, outputs in `final/`).

Machine, software, model files and method are those of the step C2 report (`docs/results/2026-12-17-c2-cpu-compare/README.md`): Ryzen 7 9800X3D (8 cores, SMT off), 64 GB DDR5, glibc 2.43, gcc 15.2.0; llama.cpp `5220a2d` built without CUDA; Qwen3.5-0.8B bf16 with the same SHA-256s; `athanor bench … -r 5 --warmup 1` (median) against `llama-bench -fa 1 … -r 5` (mean), llama.cpp's prompts with `-ub 512` and `2048` and its decode with 7 and 8 threads.

## Results

Tokens per second.

| Test | athanor, end of C2 (C2 report) | athanor, end of C3 | llama.cpp, 8 threads | llama.cpp, best setting |
| --- | --- | --- | --- | --- |
| tg128@d0 | 32.4 | **35.7** | 35.4 | 37.5 (7 threads) |
| tg128@d512 | 30.9 | **35.3** | 35.1 | 37.4 (7 threads) |
| tg128@d2048 | 26.7 | **34.5** | 33.9 | 36.8 (7 threads) |
| tg128@d8192 | 17.1 | **32.0** | 31.4 | 33.8 (7 threads) |
| pp128 | 1496.6 | 1465.5 | 1558.6 (ub 512) | 1558.6 (ub 512) |
| pp512 | 1821.6 | 2031.4 | 1910.4 (ub 2048) | 1910.4 (ub 2048) |
| pp2048 | 1864.0 | 1951.6 | 1702.1 (ub 512) | 1702.1 (ub 512) |
| pp8192 | 1480.4 | 1533.4 | 1345.2 (ub 512) | 1345.2 (ub 512) |

- Decode: athanor is 1 to 2 % faster than llama.cpp on the same 8 threads at every context, and 5 % slower than llama.cpp's best setting, 7 threads (llama.cpp loses 5 to 8 % going from 7 to 8 threads; athanor decodes at the same speed with 6, 7 or 8 threads, 35.5 tokens/s, in a check after this session).
- Prefill: athanor is 6 to 15 % faster from 512 to 8192 tokens and 6 % slower at 128 tokens. llama.cpp ran faster in this session than in the C2 sessions (pp128 1559 against 1493, decode 37.5 against 35.2); athanor's 128-token prefill varies between runs (min 1335, max 1561).
- Peak RSS of `athanor bench` with the 8192-token prompt in one call: 6.8 GB.

## How decode got there

Each step in an A/B against the previous commit, alternating the two binaries (tokens/s):

| Commit | Change | d0 | d8192 |
| --- | --- | --- | --- |
| `cc54ac6` (end of C2) | | 33.9 | 17.3 |
| `a968644` | attention with 16 keys per register | 33.9 | 28.4 |
| `fb69870` | attention in three runs that share a KV head's reads | 34.4 | 30.8 |
| `f34848c` | the matmuls of one input in one run of the pool | 35.0 | 31.4 |
| `b41db2d` | 16 matmul tasks per thread | 35.5 | |

At a short context a decode step is almost all matmul: about 27 ms of 28 per token read 1.5 GB of weights at about 56 GB/s, against 62.7 GB/s that the machine reads with 8 threads streaming one buffer, and 62 GB/s that the lm_head GEMV alone reaches.

Tried and dropped (A/B, no gain or a loss): the pool's workers spinning about 50 µs before they sleep (decode 1.5 ms per token slower: probably the spinning cores take power from the busy one), the same with 100 or 400 pauses (no difference), pinning each pool thread to a core (no difference), prefetching each task's first block of weights (no difference).
