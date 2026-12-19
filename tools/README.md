# tools

One binary, `athanor`, with subcommands. `athanor.c` holds only the dispatch table and process setup; each subcommand lives in its own file, parses its own options and calls library code.

| File | Content |
| --- | --- |
| `athanor.c` | dispatch table, global `--help`, arena-backed stdout buffer, exit codes |
| `commands.h` | subcommand entry points (`ath_cmd_<name>`) and exit codes: 0 success, 1 failure, 2 usage |
| `inspect.c` | `athanor inspect` |
| `chat.c` | `athanor chat` (step 5) |
| `bench.c` | `athanor bench` on the CPU (step C2) |
| `dev/` | development-only helpers, never built into `athanor` |

| Subcommand | Purpose | Step |
| --- | --- | --- |
| `inspect` | tensors, dtypes, shapes, roles, placement map, expert statistics | 1, 2 |
| `chat` | interactive chat and one-shot generation | 5 (CPU), 8 (GPU) |
| `bench` | benchmarks per `docs/BENCHMARKS.md`, JSON output | 9 (C2 on the cpu-only line) |
| `serve` | OpenAI- and Anthropic-compatible API | 13 |
| `quant` | `plan`, `apply`, `eval`, `convert` (GGUF) | phase 2 |
| `ablit` | `capture`, `search`, `apply`, `eval`, `export` | phase 3 |
| `train` | `plan`, `run`, `resume`, `export` | phase 4 |

Planned usage (flags are illustrative until each step lands):

```
athanor inspect models/Qwen3.5-0.8B --roles
athanor chat    models/Qwen3.5-9B --format q4
athanor serve   models/Qwen3.6-35B-A3B --vram 14G --ram 48G --port 8080
athanor bench   decode models/Qwen3.5-9B --ctx 0,4k,32k --batch 1,4
athanor quant   plan models/Qwen3.5-9B --budget 5.5G --calib data/calib.txt
athanor ablit   search models/Qwen3.5-2B --trials 200
athanor train   run models/Qwen3.5-9B --regime hotcold --data data/sft.jsonl
```

## `athanor inspect` (steps 1 and 2)

```
athanor inspect <model_dir> [--roles] [--json] [--filter <substring>]
```

Reads `config.json` and the safetensors headers (never the tensor data) and prints: a config summary (architectures, model type, layers, hidden size, vocabulary; keys are read at the top level or under `text_config`), the shard files, one row per tensor (name, dtype, shape, bytes) in natural name order, totals per dtype, and the check that the tensors cover the shards' data sections exactly. `--filter` restricts the table and the totals to names containing the substring; `--json` prints the same information as one JSON object (tensors also carry `shard` and absolute file `offset`). The exit code is 1 if the checkpoint cannot be opened or fails validation.

With `--roles` the checkpoint is loaded through the model contract (`src/model/model.h`) by the family that recognizes its `config.json`, and the output is what pipelines see: family and dimensions, the layer schedule with per-layer totals, one row per param (name, role, layer, expert, flags, dtype, shape, bytes; a fused MoE tensor gives one row per expert; the tensors the text path does not use, such as the vision encoder, are params flagged `unused`), totals per role over the params the text path uses, the draft head's params (flag `draft`, step C6) and the unused params apart, the ignored groups with their reason, count and size, and the coverage check (`N checkpoint tensors: B bound to P params (I in ignored groups, unused), 0 unbound`). Loading fails, with the offending tensor named on stderr, if any tensor is missing, unexpected, or has a dtype or shape that does not follow from the config. `--filter` restricts the param rows and totals; `--json` prints one JSON object (`layers`, `params` with `flags` as a list, `roles`, `unused`, `draft`, `ignored`, counts).

```
$ athanor inspect models/Qwen3.5-0.8B --roles
family   qwen35: 24 layers, hidden size 1024, vocab 248320, tied embeddings
schedule 18 gated_deltanet + 6 attention; 24 mlp
...
draft             15        40905728  39.01 MiB  (the draft head, layers 24+; not in the totals above)
unused           153       201185792  191.87 MiB  (not in the totals above)

ignored  model.visual.      153 tensors  191.87 MiB  vision encoder: text path only (docs/MODELS.md)
check    488 checkpoint tensors (1.63 GiB): 488 bound to 488 params (153 in ignored groups, unused), 0 unbound
```

## `athanor chat` (step 5)

```
athanor chat <model_dir> [-p <text>] [--system <text>] [--think] [--tools <file.json>]
             [--temp t] [--top-k k] [--top-p p] [--min-p p] [--seed n] [--max-tokens n]
             [--ctx n] [--threads n] [--f32] [--weights q8_0] [--stats] [--mtp] [--mtp-vocab n] [--mtp-guesses k]
             [--mtp-pmin p]
```

A conversation on the CPU, through the contract only: the family's chat template renders the whole conversation, the tokenizer encodes it, the forward pass runs on a thread pool, `ath_sample_ref` picks each token, and the family's parser splits the output into text, thinking and tool calls as it streams. With `-p` it answers one message and exits; otherwise it reads one message per line from stdin (a line ending in `\` continues), with `/reset`, `/tool <text>` and `/exit`.

- `--think` lets the model think first; the thinking is shown dimmed on a terminal and goes to stderr otherwise, so stdout holds the answer.
- `--tools` takes a JSON array of tool definitions in OpenAI format. A call is printed as `[tool call] name {arguments}`; athanor never runs it (AGENTS.md, invariant 10). `/tool <result>` sends a result back as the harness would.
- Sampling defaults are the model card's for Qwen3.5 without the presence penalty: temperature 0.7, top-p 0.8, top-k 20, and 0.6, 0.95, 20 with `--think`. `--temp 0` is greedy. The seed defaults to the clock.
- The state is reused across turns: only new tokens run when the prompt extends what the state has seen; otherwise a copy of the state taken at the end of the previous prompt's last message is restored (the template rewrites a past assistant turn), and only when that does not match either does the conversation run again.
- `--ctx` bounds the conversation (default 8192 tokens); the KV cache and the copy are allocated for it. `--f32` runs with f32 activations. `--weights q8_0` (step C11) quantizes the dense matmul weights to Q8_0 when the model opens (`ath_model_quantize`: token mixers, shared expert or MLP, gate matmuls, output head; about a second for Qwen4-35B-A3B): decode reads about half their bytes, and the numbers change a little (the KL gates of `test_forward` and `test_qwen4`). `--stats` prints, after each answer, how many prompt tokens ran and the speeds.
- `--mtp` (step C6) decodes speculatively with the model's draft head (Qwen3.5's multi-token prediction head; `src/infer/spec.h`): the same tokens as without it, with the same seed, several per pass of the model; `--stats` adds the passes and the share of the guesses kept. `--mtp-vocab n` (default 32768; 0: the whole vocabulary) makes the guess score the ids [0, n) and those of the conversation: a guess then reads 108 MB instead of 550. Since step C7 the head is run again on its own output for chains of up to `--mtp-guesses` guesses (default 6), cut where it gives the chain less than `--mtp-pmin` probability of being right (default 0.3), all verified in one pass; `--stats` shows the passes and the share of the guesses kept.

```
$ athanor chat models/Qwen3.5-0.8B -p "What is the capital of Italy? Answer in one sentence." --temp 0
The capital of Italy is Rome.
```

## `athanor bench` (step C2)

```
athanor bench <model_dir> [-p <list>] [-n <n>] [-d <list>] [-r <n>] [--warmup <n>]
              [--chunk <n>] [--threads <n>] [--f32] [--weights q8_0] [--seed <n>] [--json <file>] [--profile]
              [--mtp] [--mtp-vocab <n>] [--mtp-guesses <k>] [--mtp-pmin <p>]
```

Prefill and decode speed on the CPU, with the tests named as llama-bench names them, so the two tables line up: `ppN` is a prompt of N tokens into an empty state (prefill tokens/s and the time to the first token), `tgN@dD` is N tokens decoded one by one, greedy, after a prompt of D tokens. The token ids are pseudo-random (seeded), which costs the model what text costs. Every test runs `--warmup` times unmeasured (default 1) and `--reps` times measured (default 5); the output gives the median with the minimum and the maximum. A tg test runs its depth prompt once and starts every run from a copy of that state.

- Defaults: `-p 512,4096 -n 128 -d 0,4096`, the whole prompt in one forward call (`--chunk 0`, as `athanor chat` runs a prompt), bf16 activations (`--f32` for f32), all online CPUs.
- `--json` writes the report `docs/BENCHMARKS.md` asks for: hardware, software (commit, compiler, threads), the model files with their sizes and Hugging Face revision, workload, method, every measured run, and the peak RSS. The weight hashes are recorded beside the report.
- `--weights q8_0` (step C11) as in `chat`; the JSON report records the weights.
- `--profile` (step C4) prints, under each test, the milliseconds per forward call of each kind of op (`ath_profile`, through the forward pass's hooks: matmul, head, attention, recurrence, conv, norm, elementwise, and the rest), warm-up runs included and a tg test's depth prompt excluded; the JSON report gets the same numbers per test.
- `--mtp` (step C6) decodes the tg tests speculatively with the draft head, `--mtp-vocab`, `--mtp-guesses` and `--mtp-pmin` as in `chat`; the depth prompt runs through the draft head too. The output adds the guesses per pass and the share kept, the tokens per pass and the milliseconds per pass of the main model and of the draft head (the JSON report: `mtp` per test and `mtp_vocab`). On pseudo-random ids the model often repeats itself and the guesses hold more often than on text: `athanor chat --mtp --stats` gives the share on a conversation.
- `make test` runs it once on a tiny workload as a smoke test, with `--profile`.

```
$ athanor bench models/Qwen3.5-0.8B -p 512 -d 0 -r 3
athanor bench: qwen35 on the CPU, 8 threads, bf16 activations, context 513, 3 runs after 1 warm-up
pp512                63.2 tok/s  (min 62.4, max 63.4)  TTFT 8105.6 ms
tg128@d0             30.5 tok/s  (min 30.3, max 30.7)  32.810 ms/token
```

## `tools/dev/`

Development-only helpers (Python allowed): Unicode table generation, golden data utilities.

| File | Content |
| --- | --- |
| `gen_unicode.py` | generates `src/text/unicode_tables.h` (character classes and NFC data) from Python's `unicodedata`, with the normalization limited to what the reference tokenizer applies; run with the golden environment (`src/text/README.md`) |
| `check_alloc.sh`, `alloc_trace.c` | run a command under an `LD_PRELOAD` shim that reports every `malloc`/`calloc`/`realloc`, and fail if any caller is not `ath_arena_alloc` or if the command itself fails. `make check-alloc` runs it on `athanor inspect` with and without `--roles`. Needs a C compiler and `addr2line` |
| `gemm_bench.c` (`make gemm-bench`), `gemm_bench_vllm.py` | the bf16 matmul alone on Qwen3.5-0.8B's matmul shapes, athanor's `ath_matmul_fast_w` with packed weights against vLLM's CPU GEMM (oneDNN `onednn_mm`, weights packed in a handler) and `torch.nn.functional.linear`; median time and TFLOP/s per shape (step C4) |
| `cpu_suite.sh`, `vllm_cpu_bench.py` | the CPU suite of the `cpu-only` line: `tools/dev/cpu_suite.sh <out_dir>` runs athanor, llama.cpp (`~/opt/llama.cpp/build-cpu`) and vLLM (`~/opt/vllm-cpu-venv`) on Qwen3.5-0.8B one at a time, each for under a minute, pp128, pp512, pp4096, tg64@d0 and tg64@d4096; runs and method in `docs/results/2026-12-18-cpu-suite/` |
