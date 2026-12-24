# Several users at once: Mistral 5 and Qwen4 (step 20)

The first measurements of `athanor serve --parallel` and of the batched decoder under it (`ath_model_forward_seqs`, `ath_seqdec`), at the maintainer's request (2026-12-23: "the optimization of multi-user requests, with Qwen and with Mistral"). Short runs, one program at a time, on the development machine: RTX 5080 16 GB (driver 580.196.07, CUDA 13.5), Ryzen 7 9800X3D, 59 GB of RAM, a desktop session open.

## Builds

- **athanor**: branch `multiuser` from `mistral5` at `631946e`, with step 20's changes (the commit that adds this folder).
- **llama.cpp `de66854b`** (2026-12-22), `llama-server` built in `~/opt/llama.cpp-de66854b/build-cuda`: the build of `5220a2d4` refuses Qwen4's GGUF (`unknown pre-tokenizer type: 'qwen4'`). It reads the n-gram tables from their own file (`--ple`).

## The engine: decode tok/s of n sequences at once

`athanor bench <model> --weights q8_0 --no-hash -n 48 -r 2 --seqs n` (and Mistral 5 with `--prompt-ids prompt-4096.ids`, Qwen4 with `-p 512 -d 4096`): n sequences, each after its own 4096-token context, decoded together; tok/s counts every sequence's tokens. Logs: `athanor/bench-*.log` (Qwen4's 8 ran on its own, after the bench reserved room for the 8 states).

| sequences | Mistral 5 | experts per token on the CPU (of 10) | Qwen4 | on the CPU (of 8) |
| --- | --- | --- | --- | --- |
| 1 | 95.3 | 1.80 | 115.9 | 0.21 |
| 2 | 123.4 | 2.98 | 167.3 | 0.25 |
| 4 | 127.6 | 3.26 | 230.8 | 0.28 |
| 8 | 91.5 | 5.92 | 278.8 | 0.31 |

Qwen4's experts are mostly on the device: a step reads the weights once for every sequence, and 8 give 2.4 times the tokens of one. Mistral 5's are not (44.6 GiB in host memory, 93 of 512 per layer on the device): every sequence adds experts away from the device, which the CPU reads at its bandwidth (62 GB/s), and past 2 sequences the step grows with them. The bus helps there (the GPU reads some of those experts over PCIe at the same time; until step 20 it was off past 64 choices per pass, 6 sequences of 10):

| sequences | bus | Mistral 5 tok/s | experts per token on the CPU / over the bus |
| --- | --- | --- | --- |
| 2 | 50 | 98.5 | 1.60 / 1.86 |
| 4 | 0 | 120.2 | 3.73 / 0 |
| 4 | 25 | 133.3 | 2.70 / 1.03 |
| 4 | 50 | 117.6 | 1.79 / 1.93 |
| 8 | 50 | 128.9 | 1.81 / 1.89 |
| 8 | 70 | 109.3 | 1.05 / 2.65 |

The runs vary by ±8% (min and max in the logs).

## The server: users at once

`tools/dev/loadgen.py`: each user sends 2 streamed chat requests one after the other, a prompt of about 1100 tokens each (a slice of `docs/STATUS.md` of its own, no shared prefix but the template's), 256 tokens out, thinking off; a warm-up round first (the tier learns the decode's experts). Output tokens over the wall time (prompts included), the median time to the first token, the median decode speed of a request. Scripts: `par_m5.sh`, `q4_ath.sh`, `q4_llama.sh`; records: `athanor/*.json`, `llama/*.json`.

| server | users | tok/s, all users | TTFT median | a request's decode |
| --- | --- | --- | --- | --- |
| Mistral 5, athanor, one at a time | 1 | 69.7 | 0.82 s | 89.5 |
| | 4 | 65.5 | 12.43 s | 82.3 |
| Mistral 5, athanor `--parallel 4` | 1 | 69.4 | 0.82 s | 88.9 |
| | 4 | 84.3 | 2.90 s | 28.2 |
| Mistral 5, athanor `--parallel 8` | 8 | 85.5 | 3.18 s | 12.3 |
| Qwen4, athanor, one at a time | 1 | 74.4 | 0.57 s | 88.9 |
| | 4 | 69.1 | 11.29 s | 77.1 |
| Qwen4, athanor `--parallel 4` | 1 | 71.7 | 0.58 s | 85.5 |
| | 4 | 108.7 | 1.17 s | 30.0 |
| Qwen4, athanor `--parallel 4`, prompts whole (below) | 1 | 73.5 | 0.55 s | 87.1 |
| | 4 | 128.8 | 0.64 s | 35.2 |
| Mistral 5, athanor `--parallel 4`, prompts whole | 1 | 67.5 | 0.82 s | 85.8 |
| | 4 | 96.4 | 2.47 s | 30.8 |
| Mistral 5, the same with `--bus 25` | 4 | 99.1 | 2.53 s | 32.8 |
| Qwen4, llama-server `-np 4` | 1 | 31.8 | 2.69 s | 47.6 |
| | 4 | 47.1 | 7.82 s | 18.1 |

athanor's commands: `athanor serve <model> --weights q8_0 --ctx 8192 --no-think --parallel n` (one at a time: `--parallel 1`, the path of steps 13 and 14). llama.cpp's: `llama-server -m qwen4-35b-a3b-q8_0.gguf --ple qwen4-35b-a3b-ple-q8_0.gguf -ngl 99 --n-cpu-moe 27 -fa on -c 32768 -np 4 --jinja` (8192 tokens per sequence, as athanor's slots; `--n-cpu-moe 27` as at step 12 on Qwen3.6-35B-A3B, not tuned for Qwen4 here: a fairer llama.cpp needs that sweep), requests with `ignore_eos` so that it writes the 256 tokens too.

With 4 users, `--parallel 4` gives 29% (Mistral 5) and 57% (Qwen4) more tokens than one request at a time, and the first token in 2.9 s and 1.2 s instead of 12.4 s and 11.3 s; one user decodes as fast as before. Qwen4 against llama-server: 2.3 times the tokens with 4 users, the first token 6.7 times sooner, a user alone 1.8 times faster.

## Where the server's time went, and prompts whole

Counters in the scheduler (time in prompt pieces and in steps by rows, the tier's choices during steps; for the measurement, not kept), Qwen4, 4 users:

- A step of 4 rows took 24.7 ms (162 tok/s), against 17.3 in the bench: 4 users with texts of their own route 1.43 of 8 experts per token to the CPU, the bench's 4 sequences, cut from one text, 0.31 (with the server's 72 slots per layer as well: `--experts 72`, 248.8 tok/s after 1024 tokens). More moves per update of the slots (8 and 32, against 2) brought 1.23 and 1.22, the same speed.
- A prompt piece took 450 to 525 ms whatever its length (122 tokens: 453 ms, 1024: 485): the experts away from the device the piece streams to the GPU. The prompts were cut at 1024 tokens while others decoded, so most cost two pieces. Whole (up to `--chunk`, 4096), the rows "prompts whole" above: Qwen4 108.7 → 128.8 tok/s with 4 users and the first token in 0.64 s instead of 1.17; Mistral 5 84.3 → 96.4, 2.90 → 2.47 s.
- Records of the step: 19 of 592 steps; the snapshots the prompts leave in the store: 12 to 16 ms each.

## Corrected on 2026-12-24

- **Two of Qwen4's 4-user rows had a user's prompts in the cache**: one at a time (69.1) and "prompts whole" (128.8). `loadgen.py` cut the same prompts at every launch, and the run with 1 user came before on the same server (user 0's first token in 0.04 s in the records). The row `--parallel 4` between them (108.7) did not, so the gain of whole prompts, 108.7 → 128.8, is overstated.
- **Measured again**, prompts new to the server each time (`--seed`), 5 rounds, medians, 4 users: Qwen4 114.1 tok/s and TTFT 0.71 s, Mistral 5 92.1 and 2.52 s, with `--bus 25` 96.5 and 2.50 s. Those are the figures to quote.
- **llama-server was not tuned.** With `--n-cpu-moe 28 -b 4096 -ub 2048 -t 7` it gives 54.1 tok/s with 4 users (not 47.1) and TTFT 6.0 s. athanor's 114.1 is 2.1 times that.
- Every engine under one load, and against Strata and vLLM: `docs/results/2026-12-24-comparison/`.

## What stays

- A prompt still stops the others' decoding for its 0.45 s (Mistral 5: 0.8 s), and prompts that come together pay the experts' streaming each: one pass with several states' tokens (prompts and decoding rows) would share it.
- 4 users of Qwen4 route 5 times the bench's share of experts to the CPU: the Q8_0 experts have no bus yet (the MXFP4 ones of Mistral 5 do).
- Mistral 5 with several users is bound by the host memory's bandwidth for the experts away from the device; the share that goes over the bus could follow the number of sequences (25 at 4, 50 at 8).
- Slots have a fixed size (`--ctx` each); no paged KV memory.
