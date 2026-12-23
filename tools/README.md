# tools

One binary, `athanor`, with subcommands. `athanor.c` holds only the dispatch table and process setup; each subcommand lives in its own file, parses its own options and calls library code.

| File | Content |
| --- | --- |
| `athanor.c` | dispatch table, global `--help`, arena-backed stdout buffer, exit codes |
| `commands.h` | subcommand entry points (`ath_cmd_<name>`) and exit codes: 0 success, 1 failure, 2 usage |
| `inspect.c` | `athanor inspect` |
| `chat.c` | `athanor chat` (step 5; on the GPU since step 8, through the decoder since step 9) |
| `devices.c` | `athanor devices` (step 6) |
| `bench.c` | `athanor bench` (step 9): ppN and tgN@dD as llama-bench names them, median of measured runs, the JSON report of `docs/BENCHMARKS.md`; `--mtp` decodes with the draft head (step 13); `--seqs n` decodes n sequences at once (step 20) |
| `serve.c` | `athanor serve` (step 13): the HTTP APIs of `src/net` |
| `dev/` | development-only helpers, never built into `athanor` |

| Subcommand | Purpose | Step |
| --- | --- | --- |
| `inspect` | tensors, dtypes, shapes, roles, placement map, expert statistics | 1, 2 |
| `chat` | interactive chat and one-shot generation | 5 (CPU), 8 (GPU) |
| `devices` | the GPUs this build can use; `--bench` times copies | 6 |
| `bench` | benchmarks per `docs/BENCHMARKS.md`, JSON output | 9 |
| `serve` | OpenAI- and Anthropic-compatible API | 13 |
| `quant` | `plan`, `apply`, `eval`, `convert` (GGUF) | phase 2 |
| `ablit` | `capture`, `search`, `apply`, `eval`, `export` | phase 3 |
| `train` | `plan`, `run`, `resume`, `export` | phase 4 |

Planned usage (flags are illustrative until each step lands):

```
athanor inspect models/Qwen3.5-0.8B --roles
athanor chat    models/Qwen3.5-0.8B --format q4
athanor serve   models/Qwen4-35B-A3B-FP8 --ctx 65536 --port 8080
athanor bench   decode models/Qwen3.5-0.8B --ctx 0,4k,32k --batch 1,4
athanor quant   plan models/Qwen4-35B-A3B-FP8 --budget 5.5G --calib data/calib.txt
athanor ablit   search models/Qwen3.5-2B --trials 200
athanor train   run models/Qwen3.5-0.8B --regime hotcold --data data/sft.jsonl
```

## `athanor inspect` (steps 1 and 2)

```
athanor inspect <model_dir> [--roles] [--json] [--filter <substring>]
```

Reads `config.json` and the safetensors headers (never the tensor data) and prints: a config summary (architectures, model type, layers, hidden size, vocabulary; keys are read at the top level or under `text_config`), the shard files, one row per tensor (name, dtype, shape, bytes) in natural name order, totals per dtype, and the check that the tensors cover the shards' data sections exactly. `--filter` restricts the table and the totals to names containing the substring; `--json` prints the same information as one JSON object (tensors also carry `shard` and absolute file `offset`). The exit code is 1 if the checkpoint cannot be opened or fails validation.

With `--roles` the checkpoint is loaded through the model contract (`src/model/model.h`) by the family that recognizes its `config.json`, and the output is what pipelines see: family and dimensions, the layer schedule with per-layer totals, one row per param (name, role, layer, expert, flags, dtype, shape, bytes; a fused MoE tensor gives one row per expert; the tensors the text path does not use, such as the vision encoder, are params flagged `unused`), totals per role over the params the text path uses, the unused params apart, the ignored groups with their reason, count and size, and the coverage check (`N checkpoint tensors: B bound to P params (I in ignored groups, unused), 0 unbound`). Loading fails, with the offending tensor named on stderr, if any tensor is missing, unexpected, or has a dtype or shape that does not follow from the config. `--filter` restricts the param rows and totals; `--json` prints one JSON object (`layers`, `params` with `flags` as a list, `roles`, `unused`, `ignored`, counts).

```
$ athanor inspect models/Qwen3.5-0.8B --roles
family   qwen35: 24 layers, hidden size 1024, vocab 248320, tied embeddings
schedule 18 gated_deltanet + 6 attention; 24 mlp
...
unused           168       242091520  230.88 MiB  (not in the totals above)

ignored  model.visual.      153 tensors  191.87 MiB  vision encoder: text path only (docs/MODELS.md)
         mtp.                15 tensors   39.01 MiB  multi-token prediction head: speculative decoding, step 13
check    488 checkpoint tensors (1.63 GiB): 488 bound to 488 params (168 in ignored groups, unused), 0 unbound
```

## `athanor chat` (step 5, GPU step 8)

```
athanor chat <model_dir> [-p <text>] [--system <text>] [--think] [--tools <file.json>]
             [--temp t] [--top-k k] [--top-p p] [--min-p p] [--seed n] [--max-tokens n]
             [--ctx n] [--device cpu|gpu] [--threads n] [--f32] [--stats] [--kv bf16|q8]
             [--weights bf16|q8_0]
             [--chunk n] [--snapshots dir] [--snap-ram GiB] [--snap-disk GiB] [--mtp]
```

A conversation, through the contract only: the family's chat template renders the whole conversation, the tokenizer encodes it, the forward pass runs on the GPU (the engine, `src/infer/engine.h`) or on a thread pool on the CPU, `ath_sample_ref` picks each token on the host, and the family's parser splits the output into text, thinking and tool calls as it streams. With `-p` it answers one message and exits; otherwise it reads one message per line from stdin (a line ending in `\` continues), with `/reset`, `/tool <text>` and `/exit`.

- `--think` lets the model think first; the thinking is shown dimmed on a terminal and goes to stderr otherwise, so stdout holds the answer.
- `--tools` takes a JSON array of tool definitions in OpenAI format. A call is printed as `[tool call] name {arguments}`; athanor never runs it (AGENTS.md, invariant 10). `/tool <result>` sends a result back as the harness would.
- Sampling defaults are the model card's for Qwen3.5 without the presence penalty: temperature 0.7, top-p 0.8, top-k 20, and 0.6, 0.95, 20 with `--think`. `--temp 0` is greedy. The seed defaults to the clock.
- The state is reused across turns: only new tokens run when the prompt extends what the state has seen; otherwise a copy of the state taken at the end of the previous prompt's last message is restored (the template rewrites a past assistant turn), and only when that does not match either does the conversation run again.
- `--device`: the GPU by default when the build has a GPU backend (`make cuda`) and the machine a device; otherwise, or with `--device cpu`, the CPU. Without a usable GPU the default falls back to the CPU with a note; `--device gpu` then fails instead. On the GPU the weights are copied to the device at start (1.40 GiB for Qwen3.5-0.8B) and the state and its copy live there.
- `--ctx` bounds the conversation (default 8192 tokens); the KV cache and the copy are allocated for it. `--f32` runs with f32 activations. `--stats` prints the device at start and, after each answer, how many prompt tokens ran and the speeds.
- `--kv q8` keeps the KV cache in int8 (step 14: a scale per 32 values, about half the memory). `--chunk` (4096) is the prompt's piece per forward call: fewer tokens, less device memory, about the same speed (Qwen3.5-9B at 128k in bf16 needs 1024).
- `--weights q8_0` puts the dense matmul weights in Q8_0 on the GPU, as `athanor bench` does (step 16): on Mistral 5 Nano 76 experts per layer fit instead of 35. Snapshots on disk are kept apart from those of the checkpoint's own weights.
- `--snapshots <dir>` keeps prefix snapshots on disk too (step 14, `src/infer/README.md`): a conversation or a system prompt seen in an earlier run starts from its snapshot (with `--stats`, the line `[N tokens from a stored snapshot ...]`). `--snap-ram` and `--snap-disk` set the budgets (8 and 64 GiB). With `-p` the snapshots are kept only with a folder.

```
$ athanor chat models/Qwen3.5-0.8B -p "What is the capital of Italy? Answer in one sentence." --temp 0
The capital of Italy is Rome.
```

For the record (not a benchmark, `docs/BENCHMARKS.md`): with `--stats`, greedy, Qwen3.5-0.8B in bf16, a short answer decodes at about 290 tokens/s on the RTX 5080 and 8.5 tokens/s on the CPU (8 threads, Ryzen 7 9800X3D). Step 9 makes the GPU decode fast.

## `athanor devices` (step 6)

```
athanor devices [--bench]
```

Lists the GPUs the build can use, through the backend only (`src/backend/backend.h`): name, compute capability, multiprocessors, warp size, memory (total and free), L2, the largest shared memory a block can use, driver and runtime versions. A build without a GPU backend (`make`) lists none and says so. With `--bench` it also times 256 MiB copies with GPU events, best of 5: host to device and back from pinned and from ordinary (pageable) memory, and device to device. The numbers describe the machine for the record; they are not a benchmark report (`docs/BENCHMARKS.md`).

## `tools/dev/`

Development-only helpers (Python allowed): Unicode table generation, golden data utilities.

| File | Content |
| --- | --- |
| `check_nvcc.sh` | `make cuda`'s check that the nvcc in `CUDA_HOME` exists and is recent enough for `CUDA_ARCH` (12.8 for `sm_120`) |
| `gen_unicode.py` | generates `src/text/unicode_tables.h` (character classes and NFC data) from Python's `unicodedata`, with the normalization limited to what the reference tokenizer applies; run with the golden environment (`src/text/README.md`) |
| `check_alloc.sh`, `alloc_trace.c` | run a command under an `LD_PRELOAD` shim that reports every `malloc`/`calloc`/`realloc`, and fail if any caller is not `ath_arena_alloc` or if the command itself fails. `make check-alloc` runs it on `athanor inspect` with and without `--roles`. Needs a C compiler and `addr2line` |

## `athanor bench` (step 9)

```
athanor bench models/Qwen3.5-0.8B -p 512,4096 -n 128 -d 0,4096,32768 -r 5 --json report.json
```

- `ppN`: a prompt of N tokens into an empty state, in pieces of `--chunk` (2048); prefill tokens/s and the time to the first token (the prompt and the choice of the first token).
- `tgN@dD`: N tokens decoded one at a time, greedy, after a prompt of D tokens; decode tokens/s. On a GPU through the decoder (`src/infer/README.md`); `--direct` runs step 8's way, one forward call per token with the logits on the host. The prompt is finished before the clock starts.
- Token ids are pseudo-random (`--seed`), as llama-bench's. Every test runs `--warmup` times unmeasured, then `--reps` times measured from a reset state: the median with min and max.
- `--mtp` (step 13): the tg tests decode speculatively with the model's draft head (`src/infer/README.md`, Speculative decoding); the context and one more token are the prompt, so that the head runs over it, and the share of passes whose guess was kept is printed and reported (`guesses_kept`).
- MoE models with experts outside device memory (since 2026-12-22): each tg test also prints the routed experts per layer and token the CPU computed (`cpu_experts_per_layer` in the JSON); `--experts n` sets the slots per layer, `--moves n` the moves per layer and update of the tier (`src/infer/tier.h`). Since 2026-12-23, `--bus p` sets the share (percent) of the experts away from the device that the GPU reads over the bus while the CPU computes the others (MXFP4 experts, Mistral 5; default 50 at first, none since the experts run beside the mixer; 0 for none), and the line adds the experts per layer that went over the bus (`bus_experts_per_layer`). `--embed-dev` keeps a MoE model's embedding table on the device (default: in pinned host memory, its room given to experts).
- `--seqs n` (step 20, GPU, families with `forward_seqs`): the tg tests decode n sequences at once through `ath_seqdec`, each after its own context (sequence j's is the same ids from j · depth / n on, wrapping around: the same text, other experts); the test is named `tgNxn@dD` and its tok/s counts every sequence's tokens.
- `--json` writes the report `docs/BENCHMARKS.md` asks for: the hardware (GPU, PCIe link, driver, CPU, RAM, storage), the software (the commit, from `build/gen/version.h`, the compiler, runtime and cuBLASLt versions), the model files with their SHA-256 and Hugging Face revision (`--no-hash` skips the hashes), the workload, the method, every run, and memory from the driver and the kernel.

## `athanor serve` (step 13)

```
athanor serve <model_dir> [--host 127.0.0.1] [--port 8080] [--ctx 65536] [--experts n] [--no-think]
              [--max-tokens n] [--server-sampling] [--mtp] [--dump dir] [--quiet] [--kv bf16|q8]
              [--weights bf16|q8_0] [--parallel n] [--bus pct]
              [--chunk n] [--snapshots dir] [--snap-ram GiB] [--snap-disk GiB]
```

The model behind the HTTP APIs of coding agents: Anthropic Messages (`/v1/messages`, Claude Code), OpenAI Responses (`/v1/responses`, Codex CLI) and OpenAI Chat Completions (`/v1/chat/completions`, OpenCode and most clients), streamed or whole, with tool calls; `/v1/models`. One request at a time, or with `--parallel n` (step 20) n at once, decoded together; the server never runs a tool. `src/net/README.md` has the endpoints, how requests become messages, the prompt's snapshots and the clients' configuration; `tests/conformance/` runs a task set through the three harnesses.

```
$ athanor serve models/Qwen3.6-35B-A3B --ctx 65536          # step 13, on a model removed at step 15
athanor serve: loading models/Qwen3.6-35B-A3B
athanor serve: Qwen3.6-35B-A3B on NVIDIA GeForce RTX 5080, context 65536; listening on http://127.0.0.1:8080 (Ctrl-C stops)
serve: messages stream think: prompt 13025 (0 cached) in 56.72 s, 114 out in 2.74 s (41.5/s), tool_calls
serve: messages stream think: prompt 13267 (13138 cached) in 0.95 s, 129 out in 2.67 s (48.2/s), tool_calls
```

- `--ctx`: the context of the server's two states (the conversation and its snapshot), on the GPU before the experts take the rest.
- `--no-think`: requests that do not say get no thinking. `--server-sampling`: the model card's sampling for every request.
- `--mtp`: decode with the draft head: the same tokens; on a GPU slower than the default decoder until its passes are recorded too (`src/infer/README.md`).
- `--parallel <n>` (step 20, up to 16; Mistral 5 and Qwen4): n requests at once, each in a slot of `--ctx` tokens, decoded together; each user gets the tokens they would get alone (`src/net/README.md`, Several users at once). `--bus <pct>`: with MXFP4 experts (Mistral 5) the share of the experts away from the device that the GPU reads over PCIe while the CPU computes the others (as `athanor bench --bus`); with 4 to 8 users 25 to 50 helps, alone it does not.
- `--dump <dir>`: every request body saved there, to see what a client sends.
- `--kv q8`, `--weights q8_0`, `--chunk n`: as in `athanor chat`. `--snapshots <dir>` (step 14): prefix snapshots on disk, kept across restarts; the server writes them when it stops (SIGINT or SIGTERM) and when they leave host memory (`src/net/README.md`, The prompt's state).
