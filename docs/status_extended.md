# Status, extended

The companion of [`STATUS.md`](STATUS.md). `STATUS.md` is the overview: the current step, its task list, its acceptance criteria and results, the open questions and the log. This file goes one level down. For every task of every step it lists the files created or changed, says what each file is for, and describes what was implemented in it and why.

How to read it:

- Steps are grouped by phase, as in `docs/PLAN.md`. Each task (1.1, 1.2, …) has a table of files and a list of what was implemented. **New** marks a file created by the task; **Changed** marks an edit to an existing file.
- The commit that landed the task is named at the end of each task, so `git show <commit>` gives the exact diff.
- Updated with every task, like `STATUS.md` (AGENTS.md, workflow step 4). History is never rewritten: a file that is later replaced or removed is marked superseded here, not deleted from the text.

## Contents

- [Phase 0–1: foundations and inference](#phase-01-foundations-and-inference)
  - [Before step 1: design documents](#before-step-1-design-documents)
  - [Step 1: core and `athanor inspect`](#step-1-core-and-athanor-inspect)
  - [Step 2: contract and family loading](#step-2-contract-and-family-loading)
  - [Step 3: CPU reference ops and golden harness](#step-3-cpu-reference-ops-and-golden-harness)
  - [Step 4: CPU forward](#step-4-cpu-forward)
  - [Step 5: tokenizer, sampling, CPU chat](#step-5-tokenizer-sampling-cpu-chat)
- [The cpu-only line](#the-cpu-only-line)
  - [Step C1: CPU prefill on every core](#step-c1-cpu-prefill-on-every-core)
  - [Step C2: CPU prefill at llama.cpp's speed](#step-c2-cpu-prefill-at-llamacpps-speed)
  - [Step C3: CPU decode at llama.cpp's speed](#step-c3-cpu-decode-at-llamacpps-speed)
- [Files by step](#files-by-step)

---

## Phase 0–1: foundations and inference

Steps 1 to 5 run on the CPU only. They build a slow but obviously correct implementation that every GPU kernel is checked against later.

### Before step 1: design documents

Commit `6a3e13c` (2026-11-23), before any code. It fixed the rules and the shape of the project.

| File | Kind | What it is for |
| --- | --- | --- |
| `AGENTS.md` | New | The rules for anyone who changes the code: reading order, the nine invariants (dependencies point down, no model names outside `src/models/`, no external libraries, every op with reference + kernel + test, never guess model math, numerics are protected, placement never changes results, no performance claims without a report, minimal by default), the workflow per task, checklists, code style, definition of done |
| `CLAUDE.md` | New | Points coding agents to `AGENTS.md` and `docs/STATUS.md` |
| `README.md` | New | Public description of the project |
| `LICENSE` | New | MIT |
| `.gitignore` | New | Build output, downloaded models (`/models/`, anchored so that it does not also match `src/models/`), golden data, benchmark raw data, Python caches and environments |
| `docs/ARCHITECTURE.md` | New | The layers (`tools → pipelines → contract → families → ops → backend → core`), the model contract as first designed, common versus family-specific code, the directory tree, what athanor writes itself instead of using libraries |
| `docs/PLAN.md` | New | Decisions, assumptions, the model ladder, the steps of every phase with their gates, performance references, risks |
| `docs/STATUS.md` | New | The current step and its tasks (then step 1), open questions, log |
| `docs/MODELS.md` | New | Why the Qwen hybrid family, target sizes per phase, the op contract with the items to **verify** against the reference |
| `docs/BENCHMARKS.md` | New | How a performance report must be written (AGENTS.md invariant 8) |
| `docs/contract/README.md` | New | What a per-model contract file contains |
| `docs/program/PROGRAM.md` | New | Map from each article of the course to the code that implements it |
| `include/README.md` and the `README.md` of `src/core`, `src/backend`, `src/ops`, `src/text`, `src/model`, `src/models/qwen35`, `src/infer`, `src/quant`, `src/ablit`, `src/train`, `src/net`, `tests`, `tools` | New | One README per module, written before the module: its responsibility, planned files and rules. Each is updated when code lands in the module |

---

### Step 1: core and `athanor inspect`

Done 2026-11-23, merged into `main` 2026-11-24. Goal: read a Qwen3.5-0.8B checkpoint without copying it and describe every tensor; no GPU, no model math. Everything here lives in `src/core/` (the bottom layer, which knows nothing about models), `tools/` and `tests/`.

#### 1.1 Build skeleton

| File | Kind | What it is for |
| --- | --- | --- |
| `Makefile` | New | The whole build: no configure step, no build system beyond make |

What was implemented:

- Targets `cpu` (default) building `build/athanor`, `test`, `clean`; `cuda` and `hip` exist as stubs that fail with a message naming the step that brings them (6 and 11).
- Flags `-std=c11 -O2 -Wall -Wextra -Werror -D_GNU_SOURCE`, so any warning breaks the build; `-MMD -MP` for header dependencies.
- `DEBUG=1`: `-O0 -g`, `ATH_ASSERT` enabled, AddressSanitizer and UndefinedBehaviorSanitizer, output in `build/debug/` so it never mixes with the release objects.
- The `FAMILIES` variable (default `qwen35`) that selects the model families compiled in (rule 1 of `docs/ARCHITECTURE.md`). It became functional in step 2.
- `ATH_MODEL_DIR` (default `models/Qwen3.5-0.8B`), exported to the tests that need real weights.

Commit `4de0f35`.

#### 1.2 `src/core/base.h`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/core/base.h` | New | The definitions every other file includes |
| `src/core/base.c` | New | Status strings and logging |

What was implemented:

- `ath_status`: the return type of every fallible function. `ATH_OK` is 0, so `if (s)` reads as "if failed". Codes: invalid argument, out of memory, I/O, not found, parse error, format error (well-formed but inconsistent), type, range, unsupported. `ath_status_str()` gives a short English description.
- `ATH_CHECK(expr)`: evaluates a call and returns its status from the current function if it fails. With `ATH_LOG=debug` each hop is logged with file and line, which reads like a backtrace.
- `ath_log(level, fmt, ...)` to stderr. The threshold comes from the `ATH_LOG` environment variable (`none`, `error`, `warn` default, `info`, `debug`, `trace`, or `0`–`5`) and is read on every call, so there is no global state.
- `ATH_ASSERT`: checks programmer errors (never input errors) in debug builds only, logging the location and trapping; in release builds the condition is not even evaluated.
- No `exit()` or `abort()` in library code: errors always go back to the caller.

Commit `4de0f35`.

#### 1.3 `src/core/arena.{h,c}`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/core/arena.h` | New | Interface of the linear allocator |
| `src/core/arena.c` | New | Implementation; the only host file that calls `malloc` |

What was implemented:

- An arena hands out memory by bumping a pointer inside a block; nothing is freed individually, everything dies together. This is how athanor manages memory everywhere (AGENTS.md: no `malloc` in hot paths).
- Blocks are chained: when a block is full, a new one (default 1 MiB, or the request size if larger) is linked after it.
- `ath_arena_mark` / `ath_arena_reset`: save a position and roll back to it later, keeping the blocks for reuse (scratch memory per step or per request).
- `ath_arena_zalloc` (zeroed), `ath_arena_strndup`, `ath_arena_used`, `ath_arena_reserved`; alignment on every allocation.

Commit `4de0f35`.

#### 1.4 `src/core/file.{h,c}`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/core/file.h` | New | Read-only file access |
| `src/core/file.c` | New | POSIX implementation |

What was implemented:

- `ath_file_open`: opens a regular file and maps it read-only with `mmap`. A 1.7 GB checkpoint costs nothing until its bytes are touched, and the page cache is shared with other processes. An empty file gives a NULL mapping.
- `ath_file_pread`: reads a byte range into a caller buffer, retrying short reads and `EINTR` (the base of the disk tier in step 12).
- `errno` mapped to `ath_status` (not found, invalid argument for non-regular files, I/O, out of memory).
- `ath_file_exists`, `ath_path_join` (with a range error if the path does not fit).

Commit `4de0f35`; `file.h` touched again in `5f851df`.

#### 1.5 `src/core/json.{h,c}`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/core/json.h` | New | Read-only JSON tree and lookups |
| `src/core/json.c` | New | Recursive-descent parser |

What was implemented:

- A strict RFC 8259 parser for `config.json`, tokenizer files and safetensors headers. The input need not be NUL-terminated, so it parses straight out of an mmap.
- Each grammar production is one function; recursion depth is capped at 256 so hostile input cannot exhaust the stack.
- Strings: every escape including `\uXXXX` and surrogate pairs (a lone surrogate is rejected), UTF-8 validated, no raw control characters.
- Numbers follow the JSON grammar exactly (no leading zeros, digits required after `.` and in exponents) and are kept as int64 when integral, double otherwise.
- Nodes and decoded strings live in an arena; children are a linked list in document order; duplicate keys are kept and lookups return the first.
- Navigation: `ath_json_get` (key), `ath_json_at` (index), `ath_json_path` (dotted path such as `text_config.layer_types.3`), `ath_json_first`, `ath_json_count`; typed access `to_int`, `to_double`, `to_bool`, `to_str`.
- Errors report byte offset, line and column.

Commit `a699d34`.

#### 1.6 `src/core/tensor.h`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/core/tensor.h` | New | Element types, memory tiers, the tensor descriptor |
| `src/core/tensor.c` | New | Dtype tables, init, views |

What was implemented:

- `ath_dtype`: f32, f16, bf16, i32, i64, u8, f8 e4m3, f8 e5m2; values 64–127 reserved for athanor's quantized block formats (phase 2), which have no per-element size.
- `ath_tier`: RAM, PINNED, VRAM, DISK. Kernels never branch on it; memory-mapped checkpoint data is RAM.
- `ath_tensor`: a descriptor that owns nothing (dtype, tier, up to 8 dimensions, shape, strides in elements, data pointer). Views are new descriptors over the same bytes.
- `ath_tensor_init` checks the dtype, the number of dimensions, negative sizes and byte-size overflow; `numel`, `nbytes`, `is_contiguous`; `ath_tensor_slice` (a range along one dimension) and `ath_tensor_reshape` (contiguous only, same element count).

Commit `7d264f6`. Extended in step 3 (task 3.2).

#### 1.7 `src/core/safetensors.{h,c}`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/core/safetensors.h` | New | Zero-copy checkpoint reader |
| `src/core/safetensors.c` | New | Single-file and sharded readers, validation |

What was implemented:

- The format: 8-byte little-endian header length, a JSON header (`__metadata__` plus one entry per tensor with dtype, shape and data offsets), then the data section. Each file is mmapped and every tensor becomes an `ath_tensor` pointing into the mapping: opening copies no weights.
- Sharded checkpoints through `model.safetensors.index.json`; `ath_safetensors_open(dir)` handles both layouts, `ath_safetensors_open_file(path)` opens one file (used again in step 3 for the golden data).
- Validation as strict as the reference implementation: known dtypes, at most 8 dimensions, shape and dtype consistent with the byte range, ranges inside the data section, tensors covering each data section exactly (no gaps, no overlaps), no duplicate names. For sharded checkpoints the index and the shard headers must agree tensor by tensor; a mismatching `metadata.total_size` and misaligned tensors give warnings.
- Tensors sorted by name with digit runs compared as numbers (`layers.2` before `layers.10`); `ath_safetensors_find` is a binary search. Sorting uses a small heapsort in the file because glibc's `qsort` may call `malloc`.

Commit `5f851df`.

#### 1.8 `tools/athanor.c` and `athanor inspect`

| File | Kind | What it is for |
| --- | --- | --- |
| `tools/athanor.c` | New | The binary: dispatch table and process setup only |
| `tools/commands.h` | New | Signatures of the subcommands (each gets its arguments and an arena, returns 0, 1 or 2) |
| `tools/inspect.c` | New | `athanor inspect <model_dir> [--json] [--filter <substring>]` |
| `tools/dev/alloc_trace.c` | New | Development only: an `LD_PRELOAD` shim that reports every `malloc`, `calloc`, `realloc` with its caller |
| `tools/dev/check_alloc.sh` | New | Runs a command under the shim and fails if any allocation comes from somewhere other than `ath_arena_alloc` |
| `Makefile` | Changed | Links the binary; `make check-alloc` |

What was implemented:

- `athanor.c` gives stdout a buffer taken from the arena (libc would otherwise `malloc` one on first use) and closes it before freeing the arena.
- `inspect` prints a summary of `config.json` (model type, layers, hidden size, vocabulary; keys looked up at the top level and then under `text_config`, the Hugging Face convention for multimodal checkpoints), the shard files with header and data sizes, one row per tensor (name, dtype, shape, bytes), totals per dtype, and the check that tensor bytes equal the data sections and the index `total_size`. `--json` gives the same as JSON, `--filter` keeps the tensors whose name contains a substring. Only headers are read.
- `check_alloc.sh` resolves each caller with `addr2line`; `make check-alloc` proves acceptance criterion 4 (no heap allocation outside arenas: one allocation, the arena's first block).

Commit `e1a3e88`.

#### 1.9 `tests/test_core.c` and the test runner

| File | Kind | What it is for |
| --- | --- | --- |
| `tests/test.h` | New | The minimal header-only test runner |
| `tests/test_core.c` | New | Tests of every core module |

What was implemented:

- The runner: `ATH_TEST(name)`, `ATH_EXPECT` (record and continue), `ATH_REQUIRE` (record and end the test), status, integer, string and float comparisons, `ATH_SKIP`, a summary and a non-zero exit code on failure. `./build/test_core json` runs only the tests whose name contains `json`. Library logging is silenced unless `ATH_LOG` is set, since many tests feed broken input on purpose.
- 22 tests: status strings, `ATH_CHECK` propagation, log levels; arena alignment, growth, mark/reset, zeroed allocation and overflow; mmap and pread, path join; JSON scalars and containers, escapes, numbers, invalid inputs, error positions, real `config.json`, `tokenizer_config.json`, `tokenizer.json`; dtype table, tensor init and views; safetensors name order, single file, 20 malformed headers, sharded checkpoints with inconsistent indexes, the real checkpoint.
- Synthetic safetensors files are written by the tests into a fresh temporary directory and removed afterwards.

Commits `4de0f35` to `5f851df` (the tests grew with each module).

#### Closing step 1

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/STATUS.md` | Changed | Tasks ticked, results table, log, open questions (CUDA 12.4 too old for `sm_120`, hardware confirmed, the RMSNorm parameterizations suggested by the weights, to verify in step 2) |
| `docs/contract/qwen35-0.8b.md` | New | The checkpoint as `inspect` reports it: revision, file hashes, tensor groups by layer type, shape arithmetic against `config.json`, weight statistics. It became the op contract in step 2 |
| `README.md`, `docs/ARCHITECTURE.md`, `docs/program/PROGRAM.md`, `src/core/README.md`, `tests/README.md`, `tools/README.md` | Changed | Brought up to date with the code |

Commit `c802bbc`.

---

### Step 2: contract and family loading

Done 2026-11-24, merged into `main` 2026-11-24. Goal: give every tensor of the checkpoint a meaning that pipelines can use without knowing the family (a role, a layer, an expert index, flags) plus the layer schedule. No model math yet.

#### 2.1 Reference implementation and op contract

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/contract/qwen35-0.8b.md` | Changed | Became the op contract of Qwen3.5-0.8B |
| `docs/contract/qwen35-35b-a3b.md` | New | The MoE sibling: what differs from the dense model |
| `docs/MODELS.md` | Changed | Status line: which **verify** items are resolved and where |
| `docs/STATUS.md` | Changed | Step 2 opened |

What was implemented:

- The reference implementation pinned: transformers 5.24.0, with the sha256 of the wheel and of `modeling_qwen3_5.py`, `configuration_qwen3_5.py`, `conversion_mapping.py`. Read from the wheel, never imported by athanor.
- The op contract, confirmed line by line against the reference: the decoder layer and residual stream; zero-centered RMSNorm `x̂·(1+w)` in fp32 for the layer norms, the final norm and `q_norm`/`k_norm`; the gated RMSNorm of the Gated DeltaNet with a plain weight (normalize, round to bf16, multiply by `w`, multiply by `silu(z)`); full attention (query and output gate interleaved per head in `q_proj`, QK-norm, partial rotate-half RoPE on 64 of 256 dimensions with theta 1e7, M-RoPE reducing to plain RoPE for text, grouped-query attention, `attn·sigmoid(gate)` before `o_proj`); the Gated DeltaNet (projections and channel layout, causal conv + SiLU, L2 norm with a fixed eps of 1e-6, query scale `dk^-0.5`, gates indexed by value head, the recurrence, the state size); the MLP; checkpoint dtypes; the MTP head, which transformers does not implement.
- The parameter binding table: role and flags of every tensor.
- For Qwen3.5-35B-A3B, from the real config, index and shard headers (no weights downloaded): fused expert tensors `gate_up_proj` [E, 2I, H] and `down_proj` [E, H, I], softmax router in fp32 then top-k and renormalization, shared expert with a scalar sigmoid gate, untied `lm_head`.

Commit `654d4be`.

#### 2.2 `src/model/model.h`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/model/model.h` | New | The contract between pipelines and model families: the only way pipelines see a model |
| `docs/ARCHITECTURE.md` | Changed | The contract section shows the real header, the members still to come, the coverage rule |
| `src/model/README.md` | Changed | How to load a model, the coverage rule, what roles and flags are for |

What was implemented:

- `ath_role`: embed, lm_head, norm, mix_in, mix_out (token mixer, attention or linear attention), mlp_in, mlp_out, router, expert_in, expert_out, conv, gate, other; `ath_role_name()`.
- Param flags: `ATH_P_WRITES_RESIDUAL` (abliteration projects the refusal direction out of these), `ATH_P_SENSITIVE` (quantization keeps these at higher precision by default), `ATH_P_SHARED_EXPERT`.
- `ath_param`: a contiguous view of checkpoint memory plus role, layer (−1 for global), expert (−1 if none), flags and the original checkpoint name.
- `ath_layer` (mixer and FFN labels for people, number of experts), `ath_ignored` (a prefix of tensors left unbound on purpose, with a reason and counts), `ath_model` (family, config, checkpoint, params in forward order, layers, ignored groups, main dimensions, tied embeddings, expert counts, family-private data), `ath_family` (`name`, `match`, `load`).
- State specs, hooks, `forward`, `pretokenize`, `chat` and `backward` were deliberately left out until their first user (AGENTS.md rule 9); `docs/ARCHITECTURE.md` keeps their design.

Commit `8e66f78`.

#### 2.3 `src/model/registry.c`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/model/registry.c` | New | The compiled-in families, `ath_model_open`, the coverage check |
| `Makefile` | Changed | Generates `build/gen/families.h` from `FAMILIES`; fails on an unknown family |
| `AGENTS.md` | Changed | "Add a model family" checklist: add it to the Makefile list, no registry edit |

What was implemented:

- The family table comes from the Makefile: `FAMILIES=qwen35` writes the line `ATH_FAMILY(qwen35)` into a generated header, rewritten only when the list changes. `registry.c` therefore names no family (invariant 2).
- `ath_model_open(dir)`: reads `config.json`, asks each family whether it `match`es, opens the checkpoint, calls the family's `load`, then runs the coverage check. On any failure the checkpoint is closed and the model zeroed.
- The coverage rule, enforced by the registry rather than trusted to the family: every checkpoint tensor is viewed by at least one param or falls in exactly one ignored group, never both, and every param is a contiguous view inside the tensor it names. A tensor nobody accounts for fails the load with its name.

Commit `8e66f78`; a comment fixed in `232897f`.

#### 2.4 `src/models/qwen35/config.c`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/models/qwen35/qwen35.h` | New | Private header of the family: `ath_qwen35_config` and the family's functions |
| `src/models/qwen35/config.c` | New | `config.json` → `ath_qwen35_config` |

What was implemented:

- `match` accepts the model types `qwen3_5`, `qwen3_5_moe` (vision-language: keys under `text_config`, tensors under `model.language_model.`) and `qwen3_5_text`, `qwen3_5_moe_text` (text only: keys at the top level, tensors under `model.`).
- Every dimension the op contract needs: layers, hidden size, vocabulary, RMSNorm eps, attention heads, KV heads, head dimension, RoPE dimension and theta, Gated DeltaNet key/value heads and dimensions, conv kernel, MLP width, MoE experts, active experts, expert and shared-expert widths, tied embeddings.
- The layer schedule from `layer_types`, or from `full_attention_interval` (default 4) when absent, as the reference does.
- Values the reference supports but athanor cannot honor are rejected instead of ignored: activations other than SiLU, attention bias, a missing output gate, non-default RoPE, `mlp_only_layers`, inconsistent head counts, a RoPE dimension that is odd or larger than the head.

Commit `8e66f78`.

#### 2.5 `src/models/qwen35/weights.c`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/models/qwen35/weights.c` | New | Checkpoint tensors → `ath_param` with role, layer, expert, flags |
| `src/models/qwen35/family.c` | New | The family's registry entry: `load` parses the config, fills the model's dimensions and schedule, binds the tensors |
| `src/models/qwen35/README.md` | Changed | File table and checkpoint layouts |

What was implemented:

- Binding is driven by the config: for every layer the family knows which tensors must exist and their shapes, finds them by name, and fails on a missing tensor (not found), a non-float dtype or a shape that does not follow from `config.json` (format error, both shapes in the message).
- Params in forward order: embedding, then per layer input norm, token mixer, post-attention norm, MLP or MoE, then final norm and output head. Roles and flags as in the contract's binding table (for example `out_proj`, `o_proj` and `down_proj` write the residual; the router and the small gate matmuls are sensitive).
- Fused MoE expert tensors become one view per expert (slice and reshape, no copy). Tied embeddings give no `lm_head` param and make the embedding sensitive; a tied config with an `lm_head` tensor is an error.
- Two ignored groups: `model.visual.` (vision encoder, text path only) and `mtp.` (multi-token prediction head, step 13), the same prefixes the reference text model drops.

Commit `8e66f78`.

#### 2.6 `athanor inspect --roles`

| File | Kind | What it is for |
| --- | --- | --- |
| `tools/inspect.c` | Changed | The `--roles` view |
| `tools/README.md` | Changed | Its documentation |
| `tools/dev/check_alloc.sh` | Changed | Now fails if the traced command itself fails |
| `Makefile` | Changed | `make test` also runs `inspect --roles`; `check-alloc` covers it |

What was implemented:

- `--roles` loads the checkpoint through the contract and prints what pipelines see: family and dimensions, the layer schedule, per-layer totals, one row per param (role, layer, expert, flags, dtype, shape, bytes), totals per role, the ignored groups, the coverage check. `--json` and `--filter` work with it. Nothing in it knows a family.
- A bug found on the way: `check_alloc.sh` ignored the exit status of the traced command, so a command that stopped early (an unknown option) passed for the wrong reason.

Commit `d79df7a`.

#### 2.7 `tests/test_model.c`

| File | Kind | What it is for |
| --- | --- | --- |
| `tests/test_model.c` | New | Tests of the contract, the registry and the qwen35 family |
| `tests/util.h` | New | Helpers shared by the suites (temporary directory, location of the real checkpoint), moved out of `test_core.c` |
| `tests/test_core.c` | Changed | Uses `util.h` |
| `tests/README.md` | Changed | The new suite |

What was implemented:

- 11 tests: role names; the registry lists the families; config parsing of a dense model, the schedule fallback and 22 rejected configs; binding of tiny synthetic checkpoints (dense, MoE with fused experts, text-only) and every failure mode (missing, unexpected, misshaped, integer dtype, tie mismatches); `ath_model_open` errors; the real checkpoint (coverage, schedule against `layer_types`, residual writers).
- Synthetic checkpoints use tiny dimensions and zero data, so the tests cost nothing.

Commit `8e66f78`.

#### Closing step 2

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/STATUS.md` | Changed | Results table (320 tensors bound, 168 ignored, 0 unbound; schedule 18 + 6), extra MoE check on a sparse 35B-A3B copy, decisions, open question on f32 tensors |
| `docs/program/PROGRAM.md` | Changed | Row 2: roles landed |

Commit `232897f`.

---

### Step 3: CPU reference ops and golden harness

Done 2026-11-24 on branch `step3-ops-golden`. Goal: every op of the Qwen3.5-0.8B forward pass as a scalar CPU reference, and evidence on the real weights that each one computes what the pinned reference implementation computes.

#### 3.1 Golden environment and the f32 question

| File | Kind | What it is for |
| --- | --- | --- |
| `tests/golden/requirements.in` | New | The two pinned packages: transformers 5.24.0 and torch 2.15.0 (CPU build), plus the PyTorch CPU index |
| `tests/golden/requirements.txt` | New | The full lock compiled with uv (every transitive dependency at an exact version) |
| `tests/golden/.venv/` | not committed | The environment itself, Python 3.14 |

What was implemented:

- A reproducible Python environment for the golden data only. Python stays out of the build and of the runtime (invariant 3).
- The open question of step 2 settled by experiment: transformers 5.24.0 rounds the two f32 tensors of the checkpoint (`linear_attn.A_log`, `linear_attn.norm.weight`) to bf16 on load, with `dtype="auto"` as well as bf16, because the model has no `_keep_in_fp32_modules`. Decision: the golden data puts the stored f32 values back after loading, so both sides compute with the same weights. Measured on the golden prompt against an fp32 run of the whole model: max KL 1.4e-3 with the stored values, 2.9e-3 with the default rounding. Recorded in the contract (Checkpoint dtypes), `tests/golden/README.md` and `STATUS.md`.

Commits `3cbc234` (files), `c508b76` (STATUS).

#### 3.2 `src/core/tensor.h`: bf16 and element access

| File | Kind | What it is for |
| --- | --- | --- |
| `src/core/tensor.h` | Changed | bf16 conversion and element access, as inline functions |
| `src/core/tensor.c` | Changed | `ath_tensor_same_shape` |
| `src/core/README.md` | Changed | The new content of `tensor.h` |

What was implemented:

- `ath_bf16_to_f32`: exact (bf16 is the upper half of an f32).
- `ath_f32_to_bf16`: round to nearest, ties to even, every NaN becomes `0x7fc0`, exactly like torch, so a value rounded by athanor and by the reference is bit-identical when the f32 values are. The test checks ties, values just above and below a tie, signs, infinities, overflow to infinity and subnormals.
- `ath_load_f32` / `ath_store_f32`: read or write element `i` of an f32 or bf16 buffer as a float; `ath_round_to(dtype, v)`: the value `v` takes once stored in `dtype`. The reference ops read and write all activations and weights through these.
- `ath_tensor_same_shape`.

Commit `5ffe0a7`.

#### 3.3 `src/ops/`: the reference ops

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/ops.h` | New | Public interface: every signature with shapes, dtypes and math; the conventions shared by all ops |
| `src/ops/check.h` | New | Private to `src/ops/`: argument checks (present, f32 or bf16, host memory, contiguous) with a logged message, `ld`/`st` element access, row helpers |
| `src/ops/embed.c` | New | `ath_embed_ref`: rows of the embedding table for a list of token ids; ids out of range give a range error |
| `src/ops/matmul.c` | New | `ath_matmul_ref`: `out = x · wᵀ` with the weight in checkpoint layout `[M, K]`; one fp32 dot product per output in order of `k` (for bf16 inputs every product is exact in fp32) |
| `src/ops/norm.c` | New | `ath_rmsnorm_ref` (`w_offset` 0 for a plain weight, 1 for the zero-centered `1 + w`), `ath_rmsnorm_gated_ref` (normalize, round to the input dtype as the reference does, then `w · n · silu(z)`), `ath_l2norm_ref` (`x / sqrt(Σx² + eps)`) |
| `src/ops/rope.c` | New | `ath_rope_ref`: rotate-half on the first `rope_dim` dimensions of each head, dimension `i` paired with `i + rope_dim/2`; frequencies, angles, cos and sin computed in fp32 the way the reference does, then rounded to the activation dtype like its tables |
| `src/ops/act.c` | New | `ath_swiglu_ref` (`silu(gate) · up`), `ath_sigmoid_mul_ref` (`x · sigmoid(gate)`, the attention output gate), `ath_add_ref` (residual addition, may run in place) |
| `src/ops/attn.c` | New | `ath_attn_ref`: causal softmax attention with grouped-query heads; the T queries are the last T of S positions, so the same function serves prefill and decode with a KV cache; scores and probabilities in fp32, no scratch memory (two passes over the keys) |
| `src/ops/conv.c` | New | `ath_conv_ref`: causal depthwise conv1d over time with a `[K − 1, C]` running state read and updated in place, optional SiLU; feeding a sequence in pieces gives the same bits as feeding it at once |
| `src/ops/gdn.c` | New | `ath_gdn_gates_ref` (decay `g = −exp(A_log)·softplus(a + dt_bias)` with torch's softplus threshold, write strength `beta = sigmoid(b)`); `ath_gdn_ref` (gated delta rule, recurrent form: decay the state, read `u = Sᵀk`, write `beta(v − u)` along `k`, read the output with the scaled query; value heads grouped over query/key heads; state `[nv, dk, dv]` in f32 updated in place, column by column, no scratch memory) |
| `src/ops/README.md` | Changed | File table and conventions |
| `Makefile` | Changed | `src/ops/*.c` compiled into the library |

What was implemented, across all ops:

- Scalar loops, fp32 arithmetic and accumulation, one rounding to the output dtype at the end: obviously correct and never optimized (AGENTS.md, "Add an op"). The dtype of each output tensor is the dtype the result is rounded to.
- An intermediate rounding happens only where the reference does it and the contract records it: the normalized value in `rmsnorm_gated` and the cos/sin tables in `rope`. Everywhere else athanor is at least as precise as the reference.
- No op allocates memory and none knows a model: the zero-centered norm is a parameter, the Gated DeltaNet query scale and L2-norm epsilon are arguments, the L2 norm is a separate op that the family composes before the recurrence.
- Errors: invalid argument for missing tensors and inconsistent shapes, type error for unsupported dtypes, unsupported for tensors outside host memory, each with a message naming the op and the argument.
- Not written, on purpose: the device-dispatching entry point per op (it joins `ops.h` with the second implementation of an op, the GPU kernels of step 7), and `src/backend/cpu.c` (task 3.7).

Commit `366a857`.

#### 3.4 `tests/golden/dump.py`: the golden data

| File | Kind | What it is for |
| --- | --- | --- |
| `tests/golden/dump.py` | New | Runs the reference and writes the golden data |
| `tests/golden/README.md` | New | Environment, how to run it, what is recorded, the two deliberate choices |
| `Makefile` | Changed | `make golden`; `ATH_GOLDEN_DIR` (default `tests/golden/data/qwen35-0.8b`) and `GOLDEN_PYTHON` |
| `tests/golden/data/qwen35-0.8b/` | not committed | `manifest.json` and `golden.safetensors` (434 MiB, regenerated in about 4 s) |

What was implemented:

- Safety checks before anything runs: transformers 5.24.0, torch 2.15.0+cpu, the sha256 of `modeling_qwen3_5.py` from the contract, and none of `fla`, `causal_conv1d`, `kernels` installed (any of them would replace the torch functions with fused kernels).
- The reference runs on the CPU in bf16 with eager attention and one thread (reproducible sums) over a fixed 75-token prompt, longer than one chunk (64 tokens) of the reference's chunked Gated DeltaNet, then one decode step with the cache.
- Capture without changing the reference: forward hooks on modules (embedding, every RMSNorm, every linear layer, the gated norm, each decoder layer) and wrappers around the module-level functions the forward code calls (`apply_rotary_pos_emb`, `eager_attention_forward`, `causal_conv1d_fn`, `causal_conv1d_update`, `l2norm`, the chunked and recurrent Gated DeltaNet functions). Each wrapper calls the original.
- One record per op call, 906 in total, for all 24 layers in prefill and decode: the inputs, `out` (the reference's own result in its dtype) and `out32` (the same function rerun in fp32 from the same inputs, with fp32 RoPE tables; for the Gated DeltaNet the recurrent form, athanor's algorithm). Matmuls keep rows 0 and T − 1 only: an output row depends only on its input row.
- Checks that turn assumptions into facts at every regeneration: the attention mask is causal; the bf16 RoPE tables are the rounding of the fp32 ones at the token positions (M-RoPE is the identity for text); the oldest of the K conv state columns the reference keeps never reaches an output (so athanor's state of K − 1 is enough); with fp32 attention scores the eager output falls within 2 bf16 ulps of the fp32 rerun (so the score rounding explains the whole native difference of `attn`).
- `manifest.json`: versions, CPU, the sha256 of `config.json` and of the data file, the f32 tensors restored, the prompt and its tokens, the decode token, the records with the checkpoint names of their weights and their parameters (eps, RoPE theta and dimension, attention scale, query scale, L2-norm epsilon).

Commit `3cbc234`.

#### 3.5 `tests/test_ops.c`: hand-computed cases

| File | Kind | What it is for |
| --- | --- | --- |
| `tests/test_ops.c` | New | Tests of every `_ref` function without the reference implementation |
| `Makefile` | Changed | `test_ops` added to the suites |

What was implemented (16 tests):

- bf16 rounding (ties to even, NaN, infinities, overflow, subnormals); argument checks shared by the ops (missing tensor, wrong shape, integer dtype, tensor in VRAM, non-contiguous view).
- Hand-computed values: embedding rows and out-of-range ids; a small integer matmul and its bf16 rounding; RMSNorm on (3, 4) for both parameterizations and for eps; the gated norm, including the bf16 rounding of the normalized value; L2 norm; RoPE at position 0 (identity), the rotate-half pairing, pass-through dimensions, and scores that depend only on the distance between positions; SwiGLU, sigmoid gate and a bf16 add with a tie; attention averaging the visible values (causality), grouped heads reading the right KV head, a dominant score selecting its value; conv with identity and delay kernels and SiLU; gates around the softplus threshold; one delta-rule step, a second write along the same key, decay and `beta = 0`.
- Exact properties, bit for bit: the last query of a prefill equals the same query alone against the cache; changing a later key leaves earlier outputs unchanged; conv fed in pieces of 2, 1 and 3 tokens equals the whole sequence, state included; the Gated DeltaNet with grouped heads equals the same run with the heads repeated explicitly, and token by token equals all at once.

Commit `366a857`.

#### 3.6 `tests/test_golden.c`: replay on the real weights

| File | Kind | What it is for |
| --- | --- | --- |
| `tests/test_golden.c` | New | Replays every golden record through the `_ref` functions |
| `tests/README.md` | Changed | Golden data, the error measure, the tolerance table with measured values and reasons |
| `Makefile` | Changed | `test_golden` added to the suites |

What was implemented:

- Reads `manifest.json` with athanor's JSON parser and `golden.safetensors` with athanor's own safetensors reader, and loads the weights through `ath_model_open`, by the checkpoint names the records carry: the real weights reach the ops through the step 2 contract.
- One handler per op. Each record runs twice: **native** (inputs as recorded, output in the recorded dtype, compared with `out`) and **exact** (inputs widened to f32, output in f32, compared with `out32`). The Gated DeltaNet is replayed as athanor composes it: two `l2norm` calls, then `gdn`.
- One error measure, `max |got − want| / (|want| + rms(want))`: a relative error for elements of typical size, an error relative to the tensor's RMS near zero.
- A tolerance per op and output, justified rather than tuned: native 1 bf16 ulp where the reference rounds once, 2 where it rounds two or three times, 0 for copies and the residual add (bit-exact); exact 1e-5, raised to 2e-5 to 1e-4 only where a long reduction or the recurrent state brings the measured error within a factor of 4. The one loose tolerance, native `attn` at 0.2, is explained by the eager path rounding `q·kᵀ` to bf16, which `dump.py` verifies.
- A summary table per op, output and phase (records, worst score, worst ulp distance, tolerance); `ATH_GOLDEN_WORST=1` names the worst record of each row. The suite fails on any score above tolerance, on an op that was never compared, or on a record it cannot replay. Skipped when the golden data or the checkpoint is missing.

Commit `3cbc234`.

#### 3.7 Documentation and closing step 3

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/contract/qwen35-0.8b.md` | Changed | The reference is now run by the golden harness; the eager attention rounds the scores to bf16 while athanor keeps them in fp32 (measured difference); the f32 tensors resolved with numbers |
| `docs/MODELS.md` | Changed | Status: every dense op checked against the reference |
| `AGENTS.md` | Changed | "Add an op" checklist: a golden record in `dump.py`, a handler and a justified tolerance in `test_golden.c` |
| `src/backend/README.md` | Changed | Why `cpu.c` is not written yet: the reference ops need no runtime; it arrives with its first user (the GPU runtime of step 6 or the thread pool of the first fast CPU path) |
| `docs/ARCHITECTURE.md` | Changed | Directory tree: the op files, `check.h`, the new tests and `tests/golden/` |
| `docs/program/PROGRAM.md` | Changed | Rows 3 and 4: the CPU reference ops and the recurrent Gated DeltaNet landed |
| `docs/STATUS.md` | Changed | Step 3 tasks, criteria and results; step 2 moved to completed steps; the f32 question resolved; new open question on the end-to-end metric of step 4; decisions in the log |

Commits `3cbc234`, `c508b76`. This file, `docs/status_extended.md`, was added after step 3 was closed.

### Step 4: CPU forward

Done 2026-11-24 on branch `step4-cpu-forward`. Goal: the whole Qwen3.5-0.8B forward pass on the CPU, composed from the step 3 ops, with the per-sequence state that prefill and decode need, reached by pipelines only through the contract; and evidence on fixed prompts that its logits are as close to the exact model as the reference implementation's.

#### 4.1 End-to-end metric

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/STATUS.md` | Changed | Step 4 plan (tasks, acceptance criteria); step 3 moved to completed steps; the open question on the end-to-end metric resolved |

What was decided (before any measurement):

- The gate is option (b) of the open question: the mean KL against an fp32 run of the reference over every position of the fixed prompts, prefill and decode, no larger than the bf16 reference's mean KL against the same run. The reference computes logits in bf16 and rounds attention scores to bf16, athanor does neither, so the logits cannot match bit for bit; the question is whether athanor is at least as close to the exact model.
- Greedy agreement where it is meaningful: athanor's greedy token must equal the fp32 reference's wherever the fp32 top-2 margin is larger than the bf16 noise, the largest change of that margin between the fp32 and the bf16 reference.
- Option (a), the residual stream entering every layer, is a diagnostic, not gated.
- In addition, athanor runs with f32 activations against the fp32 reference within a tolerance justified like the op tolerances: a tight check of the composition that the bf16 noise would hide.

Commit `08ca309`.

#### 4.2 The contract: state, batches, hooks, forward

| File | Kind | What it is for |
| --- | --- | --- |
| `src/model/model.h` | Changed | `ath_state_kind` (KV, conv, recurrent) and `ath_state_kind_name`; `ath_state_spec` (kind, layer, `fixed` and `per_token` element counts); `states` / `n_states` in `ath_model`; `ath_state` (activation dtype, capacity, `n_past`, one buffer per spec); `ath_batch` (tokens, optional f32 logits for every token or the last); `ath_hooks` with `on_residual`; `forward` in `ath_family`; the functions of `state.c` |
| `src/model/state.c` | New | The state of one sequence and the only way into a family's forward pass |

What was implemented:

- **Specs in elements.** The element type follows from the kind and the activation dtype the state is created with: KV and conv state hold activations (bf16 or f32), the recurrent state is always fp32. The first design counted bytes; with two activation dtypes a byte count would have to be declared twice.
- `ath_state_bytes`: the bytes of one sequence for a capacity, every buffer rounded up to 64 bytes, overflow checked.
- `ath_state_init`: one 64-byte aligned host buffer per spec from an arena, then a reset. Accepts bf16 or f32 activations and a capacity of at least one token.
- `ath_state_reset`: `n_past = 0`, conv and recurrent state zeroed; the KV cache is left as it is, since positions at or past `n_past` are never read.
- `ath_model_forward`: checks everything a family would otherwise check (model, batch, state and scratch present; the family has a forward pass; the state initialized; at least one token; room in the state; every token id inside the vocabulary; logits f32, host memory, contiguous, `[n_tokens, vocab]` or `[1, vocab]`), marks the scratch arena, calls the family, releases the scratch memory, and advances `n_past` on success. A batch that does not fit leaves the state untouched; a failure inside the family leaves it undefined until a reset.
- `on_residual(u, layer, x)`: the residual stream entering layer `layer`, and with `layer == n_layers` the stream entering the final norm. Its first users are the forward tests; abliteration will capture it in phase 3. The matmul hook of the design (`on_matmul_in`) waits for its first user in phase 2.
- `forward` takes the model as `const` and a scratch arena, two departures from the first design recorded in `docs/ARCHITECTURE.md`.

Commit `b8a0a56`.

#### 4.3 `src/models/qwen35/forward.c`: the forward pass

| File | Kind | What it is for |
| --- | --- | --- |
| `src/models/qwen35/forward.c` | New | The forward pass composed from the CPU reference ops |
| `src/models/qwen35/qwen35.h` | Changed | `ath_qwen35_layer` (the params of a layer by what the forward pass does with them, and its state indices); `ath_qwen35_model` (the family data: config, layer table, embedding, final norm, output head); `ath_qwen35_forward` |
| `src/models/qwen35/weights.c` | Changed | `bind` records every bound param in the layer table (`add` returns the param, whose address is stable because `m->params` is allocated once with its capacity); the output head is the embedding when tied |
| `src/models/qwen35/family.c` | Changed | `load` allocates the family data and the layer table, then declares the state specs (a KV spec per attention layer, a conv and a recurrent spec per Gated DeltaNet layer, in layer order); `.forward` |

What was implemented:

- **One path for every call.** T tokens at positions `n_past …`: a whole prompt, a piece of one and a single decode token run the same code. Per layer, as in the contract: input RMSNorm (zero-centered), the mixer, the residual addition, post-attention RMSNorm, the SwiGLU MLP, the residual addition. Then the final norm and the logits in fp32, for every token or only the last.
- **Attention.** `q_proj` gives query and output gate interleaved per head; both are copied out into contiguous tensors (the ops take contiguous tensors only; the copies are exact). Values go from `v_proj` straight into the KV cache; keys after QK-norm and RoPE. `ath_attn_ref` runs over every position so far; output gate, `o_proj`.
- **Gated DeltaNet.** The four projections; the causal convolution with SiLU over all q, k, v channels, continuing from the conv state; q, k, v copied out of the convolution output; L2 norm of q and k into fp32 (the reference normalizes after its fp32 cast) with the fixed epsilon 1e-6; the gates (`beta` rounded to the activation dtype as the reference computes it on its bf16 projection, `g` in fp32); the delta rule on the fp32 recurrent state with the query scale `1/sqrt(dk)`; the gated RMSNorm per value head with `z`; `out_proj`.
- **Activation dtype.** Every activation is stored in the state's dtype. bf16 rounds each op's output once; f32 keeps everything in fp32, an exact forward pass. What the reference keeps in fp32 in any case stays fp32.
- **Memory.** Working tensors come from the scratch arena and are released after each layer: one layer's worth for the tokens of the call (10 MiB for the 75-token prompt). No heap allocation.
- MoE layers fail with `ATH_ERR_UNSUPPORTED` until step 12.
- First run on the real checkpoint: the 75-token golden prompt gives the reference's greedy token, at 0.29 s per token (the scalar `matmul_ref`, about 3.6 GFLOP/s, is almost all of it).

Commit `1344b30`.

#### 4.4 `tests/golden/dump.py`: forward records

| File | Kind | What it is for |
| --- | --- | --- |
| `tests/golden/dump.py` | Changed | Forward records after the op records |
| `tests/golden/README.md` | Changed | Forward records section, new size and time |

What was implemented:

- Two prompts: the op prompt (75 tokens) and a chat-formatted one (28 tokens: the checkpoint's template with the generation prompt, written out as text so that the data does not depend on the template). Each is followed by 8 greedy decode steps of the bf16 reference with its cache.
- `run_forward` captures, with pre-hooks on every decoder layer and on the final norm, the residual stream entering each, plus the logits, for the prefill and every decode step.
- The same tokens through the reference loaded in fp32 (every weight widened exactly; the f32 tensors checked to equal the restored ones of the bf16 model).
- Per prompt: tokens, residual stream and logits of both runs, and in the manifest the bf16 reference's KL against the fp32 run (mean, max) and the number of positions where their greedy choices differ. On the data of 2026-11-24: mean KL 5.3e-4 (prose) and 4.4e-4 (chat).
- The golden data grows to 620 MiB and about 9 s.

Commit `ed38a7c`.

#### 4.5 `tests/test_forward.c` and `tests/tiny.h`

| File | Kind | What it is for |
| --- | --- | --- |
| `tests/tiny.h` | New | The tiny synthetic Qwen3.5 checkpoints, moved out of `test_model.c` and shared; new: pseudo-random contents from a seed, and `real_dtypes` (`A_log` and `linear_attn.norm.weight` in F32, as published) |
| `tests/test_model.c` | Changed | Uses `tests/tiny.h` |
| `tests/test_forward.c` | New | The forward pass through the contract only |
| `Makefile` | Changed | `test_forward` in `TESTS` |

What was implemented:

- `state_specs`: the specs of a tiny model (kinds, layers, element counts), `ath_state_bytes` in bf16 and f32, kind names, `ath_state_init` errors, `ath_state_reset`.
- `forward_rejects`: every argument check of `ath_model_forward`, the state filling up, the scratch arena released after every call, MoE unsupported.
- `forward_pieces_bf16`, `forward_pieces_f32`: 12 tokens all at once, as 5 + 1 + 6 and one at a time give bit-identical logits and states; logits of the last token alone equal the last row; a reset state runs the sequence again bit for bit.
- `forward_hooks`: `on_residual` called once per layer and for the final norm, in order, with the call's rows and the activation dtype; the stream entering layer 0 is the embedding of the tokens.
- `real_state_specs`: 6 KV, 18 conv and 18 recurrent buffers on Qwen3.5-0.8B; 18.6 MiB fixed plus 12 KiB per token in bf16.
- `forward_golden`: four runs in parallel threads (each prompt in bf16 and in f32, the prompt in one call and then one token at a time), with `on_residual` comparing the residual stream with both reference runs as it goes. Results: the bf16 mean KL over all 119 positions 3.0e-4 against the reference's 5.0e-4; greedy agreement at all 104 positions above the bf16 noise (0.21); with f32 activations, mean KL 4e-11, the residual stream within 4.7e-5 and the logits within 2.7e-5 of the fp32 reference (tolerances 2e-4 and 1e-4). A DEBUG build runs the first 4 positions only.
- What the measurements showed along the way, recorded in `tests/README.md` and the contract: per prompt, athanor beats the reference on prose (1.7e-4 against 5.3e-4) but not on chat (6.0e-4 against 4.4e-4), because the chat prompt's first position is ill-conditioned (a near-cancellation in layer 15 that turns one bf16 rounding into a 10% error; the reference's own KL there goes from 2.7e-4 to 5.5e-3 when two small tensors are rounded as transformers does by default). The gate pools all positions, as the resolution of the open question wrote it; the per-prompt test that was implemented first failed on chat, and the reference with its default sdpa attention would fail it too.
- A tiny-model check of bf16 against f32 activations was dropped: with uniform random weights the network is ill-conditioned (bf16 and f32 logits differ by 2% to 30% depending on the seed), so no fixed bound would mean anything; the real checkpoint does that check.

Commits `ed38a7c`, `370a452` (the pooled KL line names the positions it covers).

#### 4.6 Documentation and closing step 4

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/ARCHITECTURE.md` | Changed | The contract as of step 4 (state specs, `ath_state`, `ath_batch`, `ath_hooks`, `forward`, the functions of `state.c`); the departures from the first design; a section on state and the forward pass; tree (`state.c`, `tiny.h`, `test_forward.c`) |
| `src/model/README.md` | Changed | `state.c`; running a model; state specs |
| `src/models/qwen35/README.md` | Changed | What `qwen35.h`, `family.c`, `weights.c` and `forward.c` hold now; the forward pass and the layout of the state buffers |
| `docs/contract/qwen35-0.8b.md` | Changed | The logits difference measured; End-to-end section (results, the ill-conditioned position) |
| `tests/README.md` | Changed | Forward pass section (checks, measured values, why the gate pools the prompts, environment variables), `tiny.h`, `test_forward` in the suite table |
| `docs/MODELS.md` | Changed | Status: the forward pass checked end to end |
| `docs/program/PROGRAM.md` | Changed | Rows 3, 4 and 9: the forward pass, the composed Gated DeltaNet layer, the CPU state of one sequence |
| `docs/STATUS.md` | Changed | Step 4 tasks, criteria and results; step 5 preview; decisions in the log |

Commit `d1e93fe`.

#### 4.7 Fast CPU matmul (added after the step closed)

Added at the maintainer's request on 2026-11-24. With `ath_matmul_ref` the CPU chat of step 5 would decode about 2 tokens per second. Three designs were measured with a microbenchmark outside the repository:

- B: scalar, several outputs per thread;
- C: AVX-512 across outputs on repacked weights;
- along k, as BLAS libraries and `vdpbf16ps` do.

B was chosen, and C was written down for later.

| File | Kind | What it is for |
| --- | --- | --- |
| `src/core/threads.h`, `threads.c` | New | A fixed pthread pool: `ath_pool_init` (n − 1 workers, their descriptors from an arena), `ath_pool_run` (fork and join), `ath_pool_free`, `ath_pool_threads`, `ath_pool_default_threads` (online CPUs) |
| `src/ops/matmul.c` | Changed | The argument checks shared by both versions (`check`); `ath_matmul_fast` |
| `src/ops/ops.h` | Changed | Declaration of `ath_matmul_fast`; includes `core/threads.h` |
| `src/model/model.h`, `src/model/state.c` | Changed | `ath_pool *pool` in the family's `forward` and in `ath_model_forward`, passed through |
| `src/models/qwen35/qwen35.h`, `forward.c` | Changed | The pool in the state of a forward call; every matmul, the lm_head included, through `ath_matmul_fast` |
| `tests/test_core.c` | Changed | `pool_runs_every_task_once`, `pool_shared_by_threads` |
| `tests/test_ops.c` | Changed | `matmul_fast_same_bits`; a three-thread pool for the suite |
| `tests/test_golden.c` | Changed | Every matmul record also through `ath_matmul_fast` on a pool of all CPUs, required bit-identical to `ath_matmul_ref` |
| `tests/test_forward.c` | Changed | The pool argument everywhere; the four golden runs share one pool, started after the setup and freed before anything can return early |
| `docs/proposals/cpu-matmul-avx512.md` | New | Variant C, not scheduled: idea, layout, code checked bit for bit against the reference, measurements, costs, when it would pay, the decisions it would need |
| `src/ops/README.md`, `src/core/README.md`, `src/backend/README.md`, `src/model/README.md`, `src/models/qwen35/README.md`, `tests/README.md`, `docs/ARCHITECTURE.md`, `docs/program/PROGRAM.md` (rows 3 and 8), `docs/STATUS.md` | Changed | The fast path, the pool, the contract change, the test times, task 4.7 with its criterion, results and decisions |

What was implemented:

- **The pool.**
  - A run publishes the function, its context and the task count under a mutex, bumps a generation counter and wakes the workers. Each worker runs its share and decrements a pending count; the last one wakes the caller.
  - Worker i runs tasks i, i + n, …, and the caller is thread 0. A worker that wakes without a new generation goes back to sleep.
  - Runs from several threads take turns on a second mutex. A NULL pool, or a pool of one thread, runs the tasks in order on the caller.
  - The pool is passed explicitly, because AGENTS.md allows no globals. That is why `forward` takes it, and why `src/backend/cpu.c` is still not written.
- **`ath_matmul_fast`.**
  - Each thread takes a contiguous range of blocks of 8 outputs. For every row of x, the 8 outputs of a block are 8 fp32 chains in order of k, a rounded product and a rounded sum per step, which is exactly what the reference computes. The same bits therefore come out with any number of threads.
  - The 8 chains overlap in the pipeline: that is the whole gain on one thread. Rows pass over a block before the next block starts, so its weights stay in cache during prefill.
  - The inner loop reads the bf16 weights directly. The first version used the generic `ld`, which branches on the dtype; the compiler then kept the 8 accumulators in memory, and the speedup on one thread was 1.6× instead of 3.5×.
  - Weights in f32 (only in tests) and the last partial block run one output at a time. Under 2^18 multiply-adds the call stays on the calling thread.
- **Verification.**
  - Random shapes and dtypes in `test_ops`, and every golden matmul record in `test_golden`, bit for bit.
  - Every number `test_forward` prints is unchanged.
  - A scratch program hashed every logit of 32 prefill tokens and 8 decode steps, in bf16 and f32. The hashes were the same for the tree before 4.7 (`ath_matmul_ref`) and for 4.7 with 1 and 8 threads.
- **Speed, for the record (not a performance claim).** On the Ryzen 7 9800X3D with 8 threads:
  - a decode step with logits went from 0.43 s to 41 ms, and 32 prefill tokens with all their logits from 13.7 s to 0.84 s;
  - `make test` went from about 45 s to about 13 s (`test_forward` 37 s to 11 s).

Commits `715c7f7` (the pool), `cdc40aa` (`ath_matmul_fast` and its tests), `25c4bed` (the pool in the contract, the forward pass on the fast matmul), and the documentation commit that follows them.

#### 4.8 CHANGE-001: scope boundary, tool calling, prefix cache, vision tensors (added after the step closed)

A specification change from the maintainer, `docs/CHANGE-001-scope-tools-cache.md`, applied on 2026-11-24 before step 4 was merged. The STATUS log lists each of its edits and what was deferred.

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/CHANGE-001-scope-tools-cache.md` | New | The change itself, as the maintainer wrote it |
| `src/model/model.h` | Changed | `ATH_P_UNUSED`; the header comment, `ath_ignored`, `params` and `ath_model_open` describe the new coverage rule |
| `src/model/registry.c` | Changed | Coverage: every tensor bound; a group's tensors bound only by unused params and in one group; every unused param in a group |
| `src/models/qwen35/weights.c`, `qwen35.h` | Changed | The tensors of the two ignored groups bound last, one whole-tensor param each, role other, layer −1, flagged `ATH_P_UNUSED`; capacity counted from the checkpoint |
| `tools/inspect.c` | Changed | Flag name `unused`; per-layer and per-role totals over the used params, the unused ones on their own line (`unused` in JSON); coverage line `B bound to P params (I in ignored groups, unused), U unbound` |
| `tests/test_model.c` | Changed | `count_role` counts used params; the tiny checkpoints check the 4 unused params (flag, role, layer, zero-copy, after the used ones) and the MoE count; the real checkpoint: all tensors bound, unused params = ignored tensors |
| `tests/golden/dump.py`, `README.md` | Changed | `check_text_path`: stop unless the loaded class is `Qwen3_5ForCausalLM` with no vision parameters; `reference.class` in the manifest |
| `AGENTS.md` | Changed | Invariant 10, no agent features |
| `README.md` | Changed | The agent-harness row (out of scope by design); the status line, still at step 1, brought to step 4 |
| `docs/ARCHITECTURE.md` | Changed | Section "Scope: engine versus harness"; `ATH_P_UNUSED` and the text members (`ath_tool_def`, `ath_msg_role`, `ath_out_kind`, `ath_out_event`, `chat`, `parse`) as the contract target; the coverage rule; how quant, ablit, train and net use them; tool rendering and output parsing family-specific; the tree |
| `docs/PLAN.md` | Changed | Scope decision; gates of steps 2, 5, 13 and 14; the ds4 row; the multimodal risk |
| `docs/MODELS.md`, `docs/contract/qwen35-0.8b.md`, `docs/contract/qwen35-35b-a3b.md` | Changed | The vision encoder and MTP head bound as unused |
| `src/model/README.md`, `src/models/qwen35/README.md`, `src/net/README.md`, `src/infer/README.md`, `src/text/README.md`, `tools/README.md` | Changed | Coverage rule; `text.c` (tool definitions, thinking switch, parser; markup from the reference template, recorded in `docs/contract/`); event conversion, `ATH_MSG_TOOL`, session id; prefix snapshots on disk; `parse`; the `inspect` output |
| `docs/program/PROGRAM.md` | Changed | Rows 6b (tool calling) and 9b (prefix caching on disk) |
| `docs/STATUS.md` | Changed | Task 4.8, criterion 9 and its result, notes, the amended step 5 preview, the log |

What was implemented:

- **Unused params.**
  - Before, the vision encoder and the MTP head were ignored groups: declared with a reason and counted, but unbound.
  - Now each of their tensors is a param flagged `ATH_P_UNUSED`, so pipelines see them. An export can copy them unchanged, and the text path skips them.
  - The groups stay as the family's declaration of why the tensors are there. The registry checks that each group and the unused params coincide, so a tensor can be neither used and unused at once, nor unused without a reason.
- **Unchanged results.** The 320 used params, their order and every forward and golden number are the same; the regenerated golden data only adds the reference class to the manifest.
- **Deferred to step 5.** The text members of the contract, the template fixtures and `tests/test_text.c` arrive with `text.c`, their first user.

---

### Step 5: tokenizer, sampling, CPU chat

Branch `step5-tokenizer-chat`, from `main` after step 4 and CHANGE-001 were merged. The gate of `docs/PLAN.md`, as CHANGE-001 amended it: exact token round trip against the reference tokenizer, prompts byte-identical to the reference chat template with and without tools, parser fixtures, a first chat.

#### 5.1 Text golden data

| File | Kind | What it is for |
| --- | --- | --- |
| `tests/golden/text.py` | New | The reference's tokenizer, template and generation, recorded for `test_text` |
| `Makefile` | Changed | `make golden` runs `text.py` after `dump.py` |

What was implemented:

- **Corpus.**
  - 43 hand-written cases: languages and scripts, emoji sequences, numbers, contractions in every case (U+017F included), white space of every kind, code, JSON, HTML, URLs, punctuation runs, marks, text that needs NFC, added tokens inside text and their prefixes, tool markup, long runs, control and private-use characters, unassigned code points.
  - Five repository files and the model card.
  - Every code point but the surrogates, in five contexts, in chunks of 8192.
  - Every canonical decomposition, decomposed, with up to three extra marks shuffled by a seeded generator, and Hangul syllables as jamo.
  - For each text: the text, the ids from `tokenizer.encode`, and the text from `tokenizer.decode`.
- **Templates.** 20 conversations, each rendered with `apply_chat_template` (and tokenized) or recorded as an error. The C view of each conversation stores schemas and arguments as compact JSON text, so the test also checks that athanor re-serializes them as `json.dumps` does.
- **Generation.** The prompt of a one-message chat, 32 greedy steps of the fp32 reference with the top-2 margin of each, and the bf16 noise of the margin: the bf16 reference run on the same tokens, the largest change of the margin.

#### 5.2 Unicode

| File | Kind | What it is for |
| --- | --- | --- |
| `tools/dev/gen_unicode.py` | New | Generates the tables from Python's `unicodedata`, the normalization limited to what the reference tokenizer applies |
| `src/text/unicode_tables.h` | New (generated) | Class ranges (1,152), combining-class ranges (333), full canonical decompositions (2,060), primary composites (940) |
| `src/text/unicode.h`, `unicode.c` | New | UTF-8 decoding (invalid bytes kept as themselves) and encoding, `ath_unicode_class`, `ath_unicode_ccc`, `ath_nfc` |

What was implemented:

- **Classes** for the regex: letter, mark, number, and white space as Oniguruma's `\s`, from Unicode 16.0.
- **NFC** after UAX #15: full decomposition (Hangul computed), a stable sort of each run of non-starters, composition with the last starter when not blocked. Text below U+0300 is returned as it is (a quick check that holds for every such code point).
- **Two Unicode versions.** The first corpus run failed on the decompositions case: the reference did not compose a Todhri letter added in Unicode 16. Its NFC uses Unicode 9.0 data. The generator now runs the reference's NFC and NFD on every entry and keeps only what it applies; 21 compositions and 29 combining classes are left out.

#### 5.3 `src/text/bpe.c`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/text/bpe.h`, `bpe.c` | New | `ath_tokenizer`: load, encode, decode; `ath_spans`, `ath_tokens` |
| `Makefile` | Changed | `src/text/*.c` in the library |

What was implemented:

- **Loading.** `tokenizer.json` is parsed into a temporary arena. Token bytes (mapped back from the GPT-2 alphabet), the added tokens and a merge table (open addressing, pair of ids → rank and result) stay. A temporary byte-string → id map resolves the merges. Unsupported features fail with `ATH_ERR_UNSUPPORTED`, and the split regex must equal the family's.
- **Encoding.** Added tokens are found first (a first-byte filter, then the longest match). The text between them goes through NFC and the family's split; each piece is merged from bytes, always taking the lowest-rank pair, leftmost among equals. This is the order Hugging Face's priority queue gives.
- **Speed**, for the record: load 0.06 s, 28 million tokens encoded in 0.6 s.

#### 5.4 Contract and core helpers

| File | Kind | What it is for |
| --- | --- | --- |
| `src/model/model.h` | Changed | Text types, the family's text members, `ath_model_tokenizer`, `ath_model_chat`, `ath_model_parse`, `ath_state_copy` |
| `src/model/text.c` | New | The three text functions: argument checks, then the family |
| `src/model/state.c` | Changed | `ath_state_copy` |
| `src/core/buf.h`, `buf.c` | New | `ath_buf` |
| `src/core/json.h`, `json.c` | Changed | `ath_json_write`, `ath_json_write_str`, `ath_json_write_double` with Python's formatting |
| `src/core/rng.h`, `rng.c` | New | `ath_rng` |

What was implemented:

- **The text contract** of CHANGE-001, with the details the step settled (STATUS log): what a message carries, the chat options, the parser state with the family's state behind a pointer, the end of output, the event lifetime, and a bound on the number of events.
- **`pretokenize_regex`**, a member the CHANGE did not have, so that the tokenizer can refuse a file with another regex.
- **`ath_state_copy`** copies every buffer and `n_past` between two states of equal capacity and dtype.
- **The JSON writer** reproduces `json.dumps(ensure_ascii=False)`: separators, escapes (`\u00xx` in lower case for control characters), floats in Python's shortest repr, found by trying increasing precision until the value reads back the same.

#### 5.5 `src/models/qwen35/text.c`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/models/qwen35/text.c` | New | `ath_qwen35_pretokenize` (and its regex), `ath_qwen35_chat`, `ath_qwen35_parse` |
| `src/models/qwen35/qwen35.h`, `family.c` | Changed | Declarations; the text members of `ath_family_qwen35` |

What was implemented:

- **Pre-tokenization**: at each position the first alternative of the regex that matches, each with its own backtracking written out. The optional character of the letter alternative is taken first and given back if no letter follows. The three white-space alternatives share one scan of the run: up to its last CR or LF, all of it at the end of the text, all but its last character, or all of it.
- **The template**, line by line from `chat_template.jinja`:
  - the tools block with the fixed instructions;
  - the system message, trimmed with Python's `str.strip`;
  - the last real user query, which decides which assistant turns show their thinking;
  - reasoning taken from the content around `<think>` and `</think>` when not given apart;
  - tool calls with arguments printed as Python's `str()` or `tojson`;
  - runs of tool results in one user turn;
  - the generation prompt with or without thinking;
  - the three errors the template raises.
- **The parser**, a state machine over a buffer of unconsumed bytes, in six modes: text, thinking, after `<tool_call>`, inside a function, inside a parameter value, after `</function>`.
  - A tag split across pieces is held back until it is complete, and so are newlines that may turn out to be formatting.
  - A call begins only once `<function=NAME>` is complete, so a malformed header can still be given back as text.
  - Each value becomes JSON by its schema type. Events of one kind merge, and their bytes are copied into one buffer per call.

#### 5.6 `src/ops/sample.c`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/sample.c` | New | `ath_sample_ref` |
| `src/ops/ops.h` | Changed | `ath_sampler`, `ath_sample_ref` |

What was implemented: greedy, then temperature, top-k (an insertion-sorted list of the k best), or a heapsort of the whole vocabulary without top-k; top-p and min-p cuts; inverse-transform draw with the caller's uniform number. Probabilities are relative weights in double, and scratch memory is released.

#### 5.7 `athanor chat`

| File | Kind | What it is for |
| --- | --- | --- |
| `tools/chat.c` | New | The subcommand |
| `tools/athanor.c`, `commands.h` | Changed | Its entry in the dispatch table |

What was implemented:

- **Options and modes.** Option parsing with the model card's defaults; one-shot `-p` or messages from stdin with `/reset`, `/tool` and `/exit`; tool definitions from a JSON file.
- **Each turn**:
  - render the whole conversation;
  - tokenize it, and tokenize it again without the generation header to find the stable prefix;
  - continue from the state, or restore its copy, or reset;
  - run the prompt with a copy taken at the stable prefix (none in one-shot mode);
  - sample until `<|im_end|>` or `<|endoftext|>`, parse each token's bytes and show the events;
  - store the answer (text, thinking, calls) in the history.
- **Memory.** One arena for the model, the tokenizer and the states; one for the history; one per turn; one for the forward pass's scratch memory.

#### 5.8 `tests/test_text.c`

| File | Kind | What it is for |
| --- | --- | --- |
| `tests/test_text.c` | New | 12 tests (README of `tests/`) |
| `Makefile` | Changed | `test_text` in the suites |

What was implemented: unit tests that need no data (UTF-8, classes, NFC, the JSON writer, pre-tokenization pieces, 17 parser fixtures under every split, template errors, sampling rules and distribution), and the three golden comparisons. The parser fixtures caught one difference on the first run: newlines after a tool call were kept as text. The first DEBUG run caught one `memcmp` with a NULL pointer in the test itself.

#### 5.9 Documentation and closing step 5

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/STATUS.md` | Changed | Step 5 current and done, step 4 completed and merged, step 6 preview, open question (presence penalty), log |
| `docs/ARCHITECTURE.md` | Changed | Contract excerpt as of step 5, section Text, `athanor chat` in the pipeline table, the tree, the template engine in "What athanor writes itself" |
| `docs/contract/qwen35-0.8b.md` | Changed | Sections Tokenizer, Chat template, Output markup |
| `src/core/README.md`, `src/text/README.md`, `src/ops/README.md`, `src/model/README.md`, `src/models/qwen35/README.md`, `tools/README.md`, `tests/README.md`, `tests/golden/README.md` | Changed | New files and interfaces, `athanor chat`, the text tests and data, times |
| `docs/program/PROGRAM.md` | Changed | Rows 5, 6 and 6b |
| `README.md` | Changed | Status line |

## The cpu-only line

Steps on the branch `cpu-only` after step 5 (`docs/PLAN.md` §11). They are named C1, C2, … and run on the CPU only.

### Step C1: CPU prefill on every core

Started and done on 2026-12-16 on branch `c1-cpu-prefill`. Before the step only the matmuls ran on the pool, and about two thirds of a long prompt's prefill at 8 threads ran on one thread: attention and the Gated DeltaNet recurrence (`STATUS.md`, log).

#### C1.1 The pool hands out tasks from a shared counter

| File | Kind | What it is for |
| --- | --- | --- |
| `src/core/threads.h`, `threads.c` | Changed | `next`, an atomic counter in `ath_pool`; `run_tasks` replaces `run_share`; the header describes the new hand-out |

What was implemented:

- A run resets the counter under the mutex, before it bumps the generation and wakes the workers. Every thread, the caller included, then takes `fetch_add(next, 1)` until the value reaches the task count.
- The counter is relaxed. The run's arguments reach the workers through the mutex, and their results reach the caller through it. A late worker cannot take a task of the next run, because the caller waits for every worker before it returns.
- A NULL pool or a pool of one thread still runs the tasks in order on the caller, as `pool_runs_every_task_once` checks.

Commit `5b64fc5`.

#### C1.2 `ath_attn_fast`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/attn.c` | Changed | `check` (the argument checks, shared); `attend` (one query and head, the reference's arithmetic unchanged); `ath_attn_ref`, a loop over `attend`; `ath_attn_fast` |
| `src/ops/ops.h` | Changed | Declaration of `ath_attn_fast` |
| `tests/test_ops.c` | Changed | `attn_fast_same_bits` |

What was implemented:

- A task is one head over a block of 16 queries. Task i takes block `blocks − 1 − i / nh` and head `i mod nh`.
  - The last block goes first, because under the causal mask query t sees S − T + t + 1 keys: the long tasks start first and the short ones fill the gaps at the end.
  - The heads of a block are consecutive tasks, so the heads of one group, which read the same keys and values, tend to run at the same time.
- Under 2^18 multiply-adds, the threshold of `ath_matmul_fast`, the call stays on the calling thread. That is a decode step over a short cache.
- The bits are the same by construction, since the same function computes each pair, and the test checks them.

#### C1.3 `ath_gdn_fast`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/gdn.c` | Changed | `check`; `run_head` (one value head over every token); `ath_gdn_ref`, a loop over heads; `ath_gdn_fast` |
| `src/ops/ops.h` | Changed | Declaration of `ath_gdn_fast` |
| `tests/test_ops.c` | Changed | `gdn_fast_same_bits` |

What was implemented:

- The reference looped over tokens, then heads; now it loops over heads, then tokens. Each head's arithmetic is the same, in the same order, so the bits are the same (checked against the previous reference, `STATUS.md` criterion 2). A head's state (64 KiB on the 0.8B) now stays in cache for the whole sequence.
- One task per value head: 16 on the 0.8B, all of the same cost.

Commit `d163b29` (C1.2 and C1.3).

#### C1.4 The forward pass on the fast paths; matmul tasks

| File | Kind | What it is for |
| --- | --- | --- |
| `src/models/qwen35/forward.c` | Changed | `ath_attn_fast` and `ath_gdn_fast` on the caller's pool |
| `src/ops/matmul.c` | Changed | `TASKS_PER_THREAD`: 4 tasks per thread instead of 1 |

What was implemented:

- With one task per thread, a core busy with another program took as long as ever over its share while the others waited. With four, the free threads take more of the tasks. Measured with one core busy: decode at 24.4 tokens/s with one task per thread, 29.9 with four (`STATUS.md`, step C1).

Commits `d8c4b2a` (forward pass), `60a5d61` (matmul).

#### C1.5 Tests and documentation

| File | Kind | What it is for |
| --- | --- | --- |
| `tests/test_ops.c` | Changed | the two tests above |
| `docs/PLAN.md` | Changed | §10 open decision 4; §11 the cpu-only line |
| `docs/STATUS.md`, `docs/status_extended.md` | Changed | step C1 |
| `README.md`, `docs/GUIDA-CPU.md` | Changed | the branch as a line of development; the fast paths and step C1 in the guide, its line references moved with the code |
| `src/core/README.md`, `src/ops/README.md`, `src/models/qwen35/README.md`, `tests/README.md` | Changed | the pool, the fast paths, the tests |

### Step C2: CPU prefill at llama.cpp's speed

Started 2026-12-16 and done 2026-12-17 on branch `c2-cpu-bench`. At the end of step C1 athanor's CPU prefill ran about 30 times slower than llama.cpp's on the same model; the step measured it, then brought it to llama.cpp's speed (`STATUS.md`, report `docs/results/2026-12-17-c2-cpu-compare/`).

#### C2.1 `athanor bench` on the CPU

| File | Kind | What it is for |
| --- | --- | --- |
| `tools/bench.c` | New | `athanor bench`: `ppN` and `tgN@dD`, the JSON report |
| `tools/athanor.c`, `commands.h` | Changed | the `bench` command |
| `Makefile` | Changed | `build/gen/version.h` with the commit; the smoke run in `make test` |
| `tools/README.md` | Changed | the command |

What was implemented:

- A CPU-only port of `main`'s `athanor bench` (step 9), without the GPU, MTP and file-hash parts. The weight hashes are recorded beside a report.
- A tg test runs its depth prompt once, keeps a copy of the state (`ath_state_copy`) and starts every run from it.
- The prompt runs in one forward call by default (`--chunk 0`), as `athanor chat` runs one.

Commit `ee0e395`.

#### C2.2 The comparison

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/results/2026-12-17-c2-cpu-compare/` | New | report, scripts (`run_all.sh`, `run_final.sh`, `ollama_bench.py`, `vllm_bench.py`) and raw outputs |

What was implemented:

- llama.cpp built without CUDA: a CUDA build moves the prompt's matmuls to the GPU even with `-ngl 0`.
- ollama on an instance of its own (`CUDA_VISIBLE_DEVICES=`, `OLLAMA_VULKAN=0`). It runs its bundled `llama-server`; prompts of exact length through `/api/generate` in raw mode, with a prefix unique to every request so that the server's prompt cache never applies.
- vLLM with `TRITON_DEFAULT_BACKEND=cpu`; prefill from the engine's first-token timestamp, decode from the last-token one.

#### C2.3 AVX-512 tiles for matmul, attention and Gated DeltaNet

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/matmul.c` | Changed | the tiles path; `ath_matmul_fast` takes a scratch arena |
| `src/ops/attn.c` | Changed | `attend_tiles`, `score_tile`, `pv_lane`, the conversion of keys and values; `ath_attn_fast` takes a scratch arena |
| `src/ops/gdn.c` | Changed | `run_cols`: 16 state columns of a head over every token |
| `src/ops/ops.h` | Changed | the new signatures |
| `src/models/qwen35/forward.c` | Changed | the scratch arena to both |
| `tests/test_ops.c`, `tests/test_golden.c` | Changed | every combination of pool and scratch; the golden matmul records through both paths |

What was implemented:

- One lane, one chain: lanes hold different outputs (matmul), queries (attention) or state columns (Gated DeltaNet), never different terms of one sum, so each lane does the reference's operations in its order.
- Separate multiply and add, never a fused multiply-add. On Zen 5 they run on different pipes, so this costs nothing.
- Attention converts keys and values to fp32 once per call and needs at least 16 queries: a decode step keeps the reference's function.

Commit `7105e92`.

#### C2.4 The row-wise ops on the pool

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/par.h`, `par.c` | New | `ops_par_rows`: an op's rows in ranges on the pool |
| `src/ops/act.c`, `norm.c`, `rope.c`, `conv.c` | Changed | each reference's loop as a function of a row range; the `_fast` versions |
| `src/ops/ops.h` | Changed | the eight declarations |
| `src/models/qwen35/forward.c` | Changed | the forward pass calls them |
| `tests/test_ops.c` | Changed | `rows_fast_same_bits` |

What was implemented:

- Rows, elements or (for the convolution) channels are independent, so the `_fast` versions run the reference's function on ranges of them: the same bits by construction.
- The work estimate per call keeps small calls (decode) on the calling thread.

Commit `9aef2be`.

#### C2.5 Matmul tiles: row registers, vector stores, L2 groups

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/matmul.c` | Changed | `tile_16x16` with the weights as the vector; `store_bf16`; `transpose16`, `pack16`; groups of tiles |

What was implemented:

- Swapping which operand is the vector made a register 16 consecutive outputs of one row: a tile is stored with 16 vector stores, rounded to bf16 as `ath_f32_to_bf16` rounds (nearest even, every NaN to 0x7fc0).
- The weights are packed once per call, then a task runs a group of tiles of x (at most 512 KB) against a range of panels. Before, every panel streamed all of x, which at 8192 tokens and K = 3584 did not fit even in L3.
- A microbenchmark of the model's matmul shapes: 1735 → 1993 GFLOP/s at 8192 rows, 1487 → 1869 at 512.

Commit `2241401`.

#### C2.6 `ops_expf`; exp, norms and the convolution on AVX-512; attention keeps its scores

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/simd.h`, `simd.c` | New | `ops_avx512()`; `ops_expf`, `ops_expf16`; `ops_load16`, `ops_store16`, `ops_store_bf16` |
| `src/ops/act.c`, `norm.c`, `conv.c` | Changed | 16-lane versions of the `_fast` row functions |
| `src/ops/attn.c` | Changed | scores kept per thread, exp on 16 lanes |
| `src/ops/gdn.c`, `matmul.c` | Changed | `ops_expf`, `ops_avx512()` |
| `src/core/threads.h`, `threads.c` | Changed | `ath_pool_self` |
| `tests/test_ops.c` | Changed | `expf_same_bits` |

What was implemented:

- `ops_expf` follows the x86-64 libm's FMA build of glibc's `expf`, read from its disassembly: three fused multiply-adds in the polynomial and two in the reduction, the 32-entry table, the special cases. The 16-lane version runs the main path in double, 8 lanes at a time, and sends lanes with |x| ≥ 88 or NaN to the scalar function.
- Checked exhaustively in a scratch program: 0 differences from libm in 2^32 inputs, also with C's `fma()` in place of the hardware's, and 0 between the 16-lane and the scalar version.
- Attention's first pass stores the scaled scores of the block (S × 16 floats, per thread through `ath_pool_self`); the second pass reads them instead of computing them again.

Commit `71d40da`.

#### C2.7 The bf16 × bf16 matmul in the order of the bf16 dot product

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/matmul.c` | Changed | `dp_step`, `dot_pairs`: the order in C; the reference's bf16 × bf16 branch; `pack_pairs16`, `tile_pairs`, `pairs_tiles_task`, `pairs_rows_task` |
| `src/ops/simd.h`, `simd.c` | Changed | `ops_avx512_bf16()`, `ops_fma()` |

What was implemented:

- VDPBF16PS on Zen 5 was measured against models of it: per lane, the odd product of each pair first, then the even one, each added to the sum with one rounding (the exact product); inputs below 2^-126 count as zero; a sum below 2^-126 after rounding to 24 bits with no lower exponent limit becomes zero (`2^-126 − 2^-150` gives 0, where `fmaf` gives 2^-126). That is Intel's description of the instruction.
- `dp_step` reproduces one step with a fused multiply-add and, for results at most 2^-126, an exact recomputation in double. 192 million lanes of random, subnormal and boundary cases: 0 differences.
- `dot_pairs` (the reference, and the path of a CPU without AVX512_BF16) takes a plain fused multiply-add when both bf16 inputs are normal and the result is above 2^-126, and the full step otherwise: the same bits, and the golden test under ASan stays within minutes.
- Prefill: x and the weights packed as 32-bit pairs, `[pairs][16]`, one VDPBF16PS per row and pair, the row's pair broadcast from memory.
- Decode: 16 weight rows × 16 pairs transposed in registers, so that a register holds one pair of 16 outputs. The next block (32 KB) is prefetched into L2, in order, during the current one.
- Invariant 6: mean KL against the fp32 reference 3.018e-04 → 1.907e-04 over 119 positions; golden tests green.

Commit `7400bd7`.

#### C2.8 Report and documentation

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/results/2026-12-17-c2-cpu-compare/README.md` | New | the report |
| `docs/PLAN.md` | Changed | §11: `athanor bench` and invariant 8; the numerics of the line; the C2 row |
| `docs/STATUS.md`, `docs/status_extended.md` | Changed | step C2 |
| `README.md`, `docs/GUIDA-CPU.md` | Changed | the state of the line; step C2 in the guide, its line references moved with the code |
| `src/core/README.md`, `src/ops/README.md`, `tests/README.md` | Changed | `ath_pool_self`, the fast paths and their numerics, the tests |

### Step C3: CPU decode at llama.cpp's speed

Started and done on 2026-12-17 on branch `c3-cpu-decode`. At the end of step C2 decode attention still ran the reference's function one score at a time, and every matmul of a decode step was a run of the pool of its own (`STATUS.md`, report `docs/results/2026-12-17-c3-cpu-decode/`).

#### C3.1 Decode attention with 16 keys per register

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/attn.c` | Changed | the keys path: `run_keys`, below 16 queries |
| `src/ops/simd.h`, `src/ops/matmul.c` | Changed | `ops_transpose16`, moved from `matmul.c` |
| `tests/test_ops.c` | Changed | five decode shapes in `attn_fast_same_bits` |

What was implemented:

- 16 keys in the lanes of a register, each lane one score accumulated in order of i. The keys are bf16 rows of the cache, so 16 keys × 16 dimensions are loaded and transposed in registers.
- The maximum of the scaled scores is taken per lane, then across lanes: a maximum does not depend on the order, except for the sign of a zero, which s − max and exp do not see.

Commit `a968644`.

#### C3.2 Decode attention in three runs

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/attn.c` | Changed | `keys_scores_task`, `keys_softmax_task`, `keys_values_task` |

What was implemented:

- In C3.1 each query head read its KV head's keys and values itself, four times per group. Now the scores run in tasks of 256 keys of a KV head, for every query head of the group from one transpose; the softmax per pair; the values in tasks of a KV head and 16 dimensions, each row read once for the group.
- The queries are converted to fp32 once per call, and the scores of every pair go to a buffer `[pair][S]` in scratch.

Commit `fb69870`.

#### C3.3 `ath_matmul_fast_n`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/matmul.c` | Changed | `pairs_rows` (the decode GEMV of a range of blocks), `pairs_rows_multi_task`, `ath_matmul_fast_n` |
| `src/ops/ops.h` | Changed | its declaration |
| `src/models/qwen35/forward.c` | Changed | q, k, v; qkv, z, a, b; gate, up through it |
| `tests/test_ops.c` | Changed | `matmul_fast_n_same_bits` |

What was implemented:

- In a bf16 decode step the blocks of every matmul are numbered in order and split into tasks of one run; each output keeps `ath_matmul_fast`'s bits. Otherwise the matmuls run one after the other.

Commit `f34848c`.

#### C3.4 16 matmul tasks per thread

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/matmul.c` | Changed | `TASKS_PER_THREAD` 16 |

Commit `b41db2d`. The A/B is in `STATUS.md`, step C3.

#### C3.5 Report and documentation

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/results/2026-12-17-c3-cpu-decode/` | New | report, script, raw outputs |
| `docs/PLAN.md` | Changed | §11: the C3 row |
| `docs/STATUS.md`, `docs/status_extended.md` | Changed | step C3 |
| `README.md`, `docs/GUIDA-CPU.md` | Changed | the state of the line; step C3 in the guide |
| `src/ops/README.md`, `tests/README.md` | Changed | the keys path, `ath_matmul_fast_n`, the tests |

---

### Step C4: CPU prefill above vLLM

Started on 2026-12-18 on branch `c4-cpu-prefill`. At the end of step C3 vLLM prefilled about 1.5 times as fast as athanor on the CPU; a per-op profile put most of the gap outside the matmuls (`STATUS.md`, report `docs/results/2026-12-18-cpu-suite/`).

#### C4.1 The CPU suite

| File | Kind | What it is for |
| --- | --- | --- |
| `tools/dev/cpu_suite.sh` | New | athanor, llama.cpp and vLLM one at a time on Qwen3.5-0.8B, each for under a minute: pp128, pp512, pp4096, tg64@d0, tg64@d4096 |
| `tools/dev/vllm_cpu_bench.py` | New | step C2's vLLM script (`docs/results/2026-12-17-c2-cpu-compare/scripts/vllm_bench.py`), with its start-up and measured time |
| `docs/results/2026-12-18-cpu-suite/` | New | the suite's runs, and the per-op profile of the end of step C3 |

What was implemented:

- Each engine at its best known setting from steps C2 and C3: athanor 8 threads; llama.cpp 8 threads and `-ub 512` for prompts, 7 threads for decode; vLLM 8 threads for prompts and its default binding (7) for decode, in two processes.
- vLLM's d0 is a 2-id prompt: a 1-id prompt fails in its CPU convolution (step C2).

#### C4.2 A profile per op

| File | Kind | What it is for |
| --- | --- | --- |
| `src/model/model.h`, `src/model/state.c` | Changed | `ath_prof_kind`, `ath_profile`, `ath_prof_kind_name`; `ath_hooks.profile`; `ath_model_forward` adds the whole call to the profile |
| `src/models/qwen35/forward.c` | Changed | `OP()`: each op call through it, its time added to its kind when the caller passed a profile |
| `src/core/base.{h,c}` | Changed | `ath_clock_s`, a monotonic clock |
| `tools/bench.c` | Changed | `--profile`: milliseconds per forward call of each kind, under each test and in the JSON report |
| `Makefile` | Changed | the bench smoke test with `--profile` |

What was implemented:

- The kinds name ops, not models (invariant 2): matmul, head (the output projection), attention, recurrence (Gated DeltaNet and its gates), conv, norm, elementwise; the rest is the call's total minus the kinds (embedding, copies, bookkeeping).
- Without a profile the forward pass reads no clock; a profile changes no result (chat md5 unchanged).
- The step's first profile was taken with temporary timers in a scratch copy, before this task (report `docs/results/2026-12-18-cpu-suite/`); `--profile` gives the same split.

#### C4.3 The Gated DeltaNet recurrence

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/gdn.c` | Changed | `run_cols` takes 1, 2 or 4 blocks of 16 columns and works in place or on a private copy; `blocks_per_task` |
| `tests/test_ops.c` | Changed | `gdn_fast_same_bits`: q and k in both dtypes; dk not a multiple of 16, in place and on a copy; 4 blocks per task; dk too large for a copy |

What was implemented:

- Each block's u and o are one chain of additions in order of i, as in the reference; with one block per task (C2) every addition waited for the previous one. 4 blocks per task interleave 4 chains.
- q and k are converted to fp32 (q times the scale, rounded per element) with vector loads once per token, instead of one `ld()` per element.
- In place, 4 blocks per task ran slower than 1 (100 ms against 39 for a 512-token prompt): a group's rows are 256 bytes every 512 in the state, and two cores writing the two halves of the same rows at once slowed each other; with the halves of a head kept apart in time it took 26 ms. A private copy of the group's rows (32 KiB at dk = 128, contiguous in L1) removes both effects: 17 ms. Measured with temporary switches, then removed.
- Decode (fewer than 8 tokens) keeps C2's tasks of one block in place: a copy would add two passes over the state per token. dk above 128 too (the copy's buffer is on the stack).

#### C4.4 Weights packed once

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/ops.h`, `src/ops/matmul.c` | Changed | `ath_mm_weight`, `ath_matmul_pack_bytes`, `ath_matmul_pack`, `ath_matmul_fast_w`; `ath_matmul_fast_n` takes `ath_mm_weight`; `pairs_rows_packed`, the decode path on a packed weight; the tiles path skips packing a packed weight |
| `src/model/model.h`, `src/model/state.c` | Changed | the family's optional `prepare`; `ath_model_prepare` |
| `src/models/qwen35/qwen35.h`, `family.c`, `forward.c` | Changed | `ath_qwen35_mm` and `ath_qwen35_layer.mm`, `head_mm`; `ath_qwen35_prepare` packs them; the forward pass calls `ath_matmul_fast_w` and `ath_matmul_fast_n` on them |
| `src/core/file.{h,c}`, `src/core/safetensors.{h,c}` | Changed | `ath_file_release`, `ath_safetensors_release`: `madvise(MADV_DONTNEED)` on a packed weight's pages of the private, read-only mapping |
| `tools/bench.c`, `tools/chat.c` | Changed | call `ath_model_prepare` after starting the pool |
| `tests/test_ops.c` | Changed | `matmul_packed_same_bits` (decode and prompt rows, K odd and even, with and without pool and scratch, weights that are not packed, argument checks); `matmul_fast_n_same_bits` with packed weights |
| `tests/test_forward.c` | Changed | `forward_prepared`: a prepared tiny model gives the same logits and state |

What was implemented:

- The packed layout is the one the tiles path packed into scratch on every call: per panel of 16 weight rows, the 32-bit pairs (k, k + 1) of the 16 rows interleaved, `[ceil(K / 2)][16]`, the high half zero past K. Only bf16 weights with M a multiple of 16, on a CPU with AVX512_BF16; others keep the per-call path.
- Decode on a packed weight reads one 64-byte line per pair (pair p of 16 outputs), so the panel is one stream and no transposes are needed; the next panel is prefetched into L2 a share per 16 pairs, as before.
- Packing happens in `ath_model_prepare`, not in `load`: `inspect` and the tests that only open the model do not pay 1.5 GB and a second or so; `chat` and `bench` call it. After each weight is packed, its pages in the checkpoint's mapping are released; the embedding (the tied head) and the scalar paths read them again from the file if needed.
- The forward tests without `prepare` run the per-call path, so both paths stay covered.

#### C4.5 The matmul kernel

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/matmul.c` | Changed | `job.xp_ready`; `ath_matmul_fast_n` packs x once for its matmuls in a bf16 prompt and runs each against it |
| `src/ops/ops.h` | Changed | the comment of `ath_matmul_fast_n` |

What was measured (scratch programs, not committed):

- Same tile kernel inside athanor, standalone on synthetic matrices and in a microbenchmark: about 1.8 VDPBF16PS per cycle on one core in all three, near the 2 per cycle the CPU issues. Two other shapes (2 panels of 16 outputs × 8 rows, with fewer loads; the broadcast as the instruction's memory operand, with fewer instructions) ran no faster on one core.
- A first version of the microbenchmark gave twice that rate: GCC had removed one of the two kernel calls per iteration, which wrote the same outputs. The disassembly showed one call per iteration; with distinct outputs the rate matched athanor's.
- Hot weights and activations (the same panel and tile reused), a prefetch of the next panel, and the panel and tile loops swapped changed nothing: memory does not limit the prompt's tiles.

#### C4.6 The convolution by tokens

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/conv.c` | Changed | `conv_rows16`: tokens t0 … t1 − 1 of every channel; `ath_conv_fast` runs a prompt by tokens, with the weights as fp32 `[K][C]` on its stack, then writes the state |
| `src/models/qwen35/forward.c` | Changed | `copy_cols` copies several column ranges in one run of the pool, by ranges of rows |
| `tests/test_ops.c` | Changed | `rows_fast_same_bits`: the convolution by tokens with channels past the last block of 16, 1, 3 and 6 taps, no activation, and weights too large for the stack buffer |

What was implemented:

- Tasks of 16 channels read 32 bytes of every row of C channels (12 KiB apart at C = 6144) over the whole prompt; tasks of tokens read and write whole rows. Each output is the same sum in the same order, and the state (the last K − 1 rows of [state; x]) is written after the run, when no output needs the old one.
- The weights are converted to fp32 `[K][C]` once per call on the caller's stack (at most 32768 values: 128 KiB); a larger weight, or fewer than 16 tokens, keeps the tasks of channels.
- The copies out of the convolution's output (q, k, v) and out of `q_proj` (query and gate) run on the pool above 256 KiB.

#### C4.7 Faster row-wise ops

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/norm.c` | Changed | `inv_rms16`: the statistic of 16 rows, one row per lane; the three vector norms take it per group of 16 rows of their range |

What was implemented:

- The statistic is a sum of squares in order of the row's elements, one chain of additions per row, as in the reference. One row at a time it waited on every addition. With 16 rows in the 16 lanes (the rows' blocks of 16 elements transposed in registers), the 16 chains advance together, each in its row's order; sqrt and the division are correctly rounded in scalar and vector code, so the bits are the same.

Gated DeltaNet without copies:

| File | Kind | What it is for |
| --- | --- | --- |
| `src/models/qwen35/qwen35.h`, `family.c` | Changed | `ATH_QWEN35_MM_LQ`, `_LK`, `_LV` in place of the whole `qkv_proj`; `qkv_part` and `conv_part`, views of the q, k, v rows and channels, made at load |
| `src/models/qwen35/forward.c` | Changed | six matmuls of xn in one `ath_matmul_fast_n` call; three convolutions, each on its part of the conv state; the conv state's layout per part |

- At 4096 tokens the copies of q, k and v out of the convolution's output moved about 2.2 GB per prompt at about 45 GB/s, 49 ms (temporary timer). Each output is the same sum as before (the same weight rows and channels), so the bits are the same; the conv state has the same size, its three parts one after the other.

#### C4.8 Prompt attention

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/attn.c` | Changed | `pv_block4`: the weighted values of 4 queries × 16 nvec dimensions over keys all 4 see; `pv_query`; `attend_tiles` runs the groups of 4, then the diagonal and the queries past the last group one by one |

What was implemented:

- Measured with a temporary cycle count per pass (removed): of a 4096-token prompt's attention tiles, the weighted values took 70 % of the cycles, the scores 25 %, exp 4 %; packing keys and values to fp32 7 ms in all.
- One query at a time read the chunk's 256 values of 1 KiB from L2 once per query; with 4 queries per block each value read serves 4 accumulators. The loops over queries and registers are unrolled by pragma: without it GCC kept the 16 accumulators in memory and the block ran slower than before (481 ms).
- Query l of a group sees the fewest keys; the keys up to its last run as a block for the 4, then queries l + 1 … l + 3 add their next keys alone. Every accumulator adds its keys in order, so the bits are the reference's (`attn_fast_same_bits`: partial query blocks, dv of 16, 48, 64, 128, 256, several chunks of keys).

#### C4.10 The GEMM against vLLM's

| File | Kind | What it is for |
| --- | --- | --- |
| `tools/dev/gemm_bench.c`, `Makefile` (`gemm-bench`) | New, changed | athanor's bf16 matmul alone on the model's six matmul shapes at 512 and 4096 rows (or `-n`), packed weights, median time and TFLOP/s |
| `tools/dev/gemm_bench_vllm.py` | New | the same shapes through vLLM's `create_onednn_mm` / `onednn_mm` and `torch.nn.functional.linear` |
| `src/ops/matmul.c` | Changed | `block_rv`, `block_any`, `plan_blocks`, `blocks_task`: bf16 prompts of 256 rows or more in blocks of 6 rows × 64 outputs, x read in place, the next weight block prefetched; shorter prompts keep the tiles of 16 × 16 |
| `src/core/threads.{h,c}` | Changed | `ath_pool_spin`; `gen` and `pending` atomic; the workers read a run's arguments after an acquire load of `gen`, without the mutex; busy waiting for the next run and for the end of a run |
| `src/model/state.c` | Changed | `ath_model_forward` turns spinning on for calls of 256 tokens or more |
| `tests/test_ops.c`, `tests/test_core.c` | Changed | matmul shapes of 256 to 512 rows (partial blocks of rows and panels, K odd, a tail of outputs), packed and not; the pool's runs with spinning on |

What was measured:

- Same shapes, 8 threads, an idle machine: oneDNN 4.6–4.8 TFLOP/s, athanor's 16 × 16 tiles 3.5–3.95; one thread 0.64 against 0.57. `ONEDNN_VERBOSE=1`: `brg_matmul:avx512_core_bf16`, weights `BA16a64b2a` (panels of 64 outputs, pairs of k), source `ab` (x as it is).
- The block kernel: one thread 0.63 TFLOP/s. Over the six shapes at 512 rows 4.38 → 4.05 ms, at 4096 rows 34.1 → 30.3 ms (oneDNN 3.54 and 30.1). Sizes of the row groups (128 KB to 1 MB) and tasks per thread (4 to 32) changed little.
- The rest at 512 rows was the pool's wake-up: spinning workers brought the six shapes to 3.62 ms. Spinning in decode costs 12 % (as step C3 found), so only long prompts spin. A first version took the mutex after spinning; 7 workers then queued on it, and a 128-token prompt's norms took 25 ms instead of 2.4. Without the mutex the spin is cheap, but at 128 tokens a busy core lost to another process stalled the run (runs from 1190 to 2260 tokens/s), hence the threshold of 256 tokens.
- At 128 rows the blocks read every weight from memory once per call and ran 5 % slower than the tiles of 16 × 16, also with a prefetch of the next block; prompts under 256 rows keep the tiles.

#### C4.11 Attention in the order of the bf16 dot product

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/attn.c` | Changed | `score` and `attend`: the pairs order when q, k (scores) and v (values) are bf16; `job.pairs`; the prompt path `pack_kv_pairs_task`, `score_tile_pairs`, `pv_pairs` / `pv_pairs_any`, `attend_tiles_pairs`; the decode path `keys_scores_pairs_task`, `keys_pairs_task`, `keys_values_pairs_task` |
| `src/ops/simd.{h,c}`, `src/ops/matmul.c` | Changed | `ops_dp_step`, `ops_dp_pair`, `ops_dot_pairs`, moved from `matmul.c`; `ops_round_bf16`, moved from `norm.c` |
| `tests/test_ops.c` | Changed | `attn_fast_same_bits`: d odd in a prompt, an odd number of keys in decode, a 301-key decode with 3 queries |

What was implemented:

- Scores: lanes are 16 queries, registers 16 keys, one VDPBF16PS per key and pair of dimensions; the keys packed as pairs `[kv head][key tile][pairs][16]` per call.
- Weighted values: e is computed in fp32 as before; lanes that do not see a key get 0, not exp(0). Per chunk of 256 keys the pairs of e are rounded to bf16 (`ops_round_bf16`) and packed; the values are packed per call in pairs of keys `[kv head][S / 2][dv]`. A group of 4 queries runs over the pairs its last query sees: for the others the extra products are zero, and adding a zero product leaves a sum unchanged (it is never −0, and VDPBF16PS flushes below 2^-126, so it is never subnormal), so no diagonal is needed.
- Decode: the existing three runs plus one that zeroes e past each query's last key, up to the end of its last pair, and packs the pairs of e in place.
- A query's keys pair up by position (2m, 2m + 1) from key 0, the same whether it is computed in a prompt or in decode.

#### C4.9 Report and documentation (interim)

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/results/2026-12-18-cpu-suite/README.md`, `run2/` | Changed, new | run2 of the suite, the step's A/B history, the profile at the end of the step, what was measured and dropped |
| `docs/STATUS.md`, `docs/PLAN.md`, `README.md`, `docs/GUIDA-CPU.md`, module READMEs | Changed | the state of step C4 |

### Step C5: the last quarter of the prefill

Started on 2026-12-18 on branch `c5-cpu-fusion`, from `c4-cpu-prefill` (`STATUS.md`).

#### C5.1 The matmul at oneDNN's rate in the model

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/matmul.c` | Changed | `plan_blocks_want`, `plan_groups_want`; `multi_blocks`, `blocks_multi_task`, `tiles_multi_task`; `run_blocks_n` and `run_tiles_n`: a prompt's matmuls of one input in one run, the tasks shared out by work, x packed once in the tiles path |
| `src/core/threads.c` | Changed | `SPIN_YIELD`: a spinning thread calls `sched_yield` every 64 pauses |
| `src/model/state.c` | Changed | spinning from 16-token calls |
| `tools/dev/gemm_bench.c` | Changed | `--cold`: weights rotated through 256 MB of copies |
| `tests/test_ops.c` | Changed | `matmul_fast_n_same_bits` with 260 rows |

#### C5.2 The recurrence in one pass per token

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/gdn.c` | Changed | `load_qk`; `run_cols` in one pass per token; `gates_rows`, `check_gates`, `ath_gdn_gates_fast` |
| `src/ops/ops.h` | Changed | `ath_gdn_gates_fast` |
| `src/models/qwen35/forward.c` | Changed | the gates through `ath_gdn_gates_fast` |
| `tests/test_ops.c` | Changed | `gdn_gates_hand`: the fast gates against the reference from 1 to 600 tokens |

What was implemented:

- Token 0's decay and prediction run alone; then each token's pass computes, per row, S + k_t δ_t, adds its product with q_t to o_t, multiplies it by α_{t+1} and adds that times k_{t+1} to u_{t+1}, and stores it; the last token stores S + k_t δ_t. Every element sees the operations of the two passes of `run_head` in the same order, and o and u still sum in order of rows.
- The gates (−exp(a_log) softplus(a + dt_bias), sigmoid(b)) cost three exp and a log1p per element; on the calling thread a 4096-token prompt's gates took about 2.6 ms per layer (estimate). `ath_gdn_gates_fast` runs the reference's loop over ranges of tokens.

#### C5.3 Fused row-wise ops

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/matmul.c`, `src/ops/ops.h` | Changed | `block_rv` modes 1 and 2 (gate's outputs kept, up's combined by SwiGLU), `block_swiglu`, `swiglu_task`, `ath_matmul_swiglu_fast` (the composition otherwise) |
| `src/ops/conv.c`, `src/ops/ops.h` | Changed | `conv_l2_rows16`, `ath_conv_l2norm_fast` (the composition otherwise) |
| `src/models/qwen35/forward.c` | Changed | the MLP through `ath_matmul_swiglu_fast`; Gated DeltaNet's q and k through `ath_conv_l2norm_fast` |
| `tests/test_ops.c` | Changed | `matmul_swiglu_same_bits`; the convolution with the L2 norms in `rows_fast_same_bits` |

What was implemented:

- SwiGLU: a task computes a block of gate's outputs, keeps them rounded as a store would round them, computes the same block of up's, rounds them, and stores silu(gate) · up as `ath_swiglu_fast` computes it.
- The convolution's row of a part (q or k) stays in a buffer, rounded to the activation dtype; its 16 heads of 128 are 16 rows of a 16 × 16 transpose, so the sums of squares run one head per lane, in order, as `ath_l2norm_ref`.
- The residual addition fused with the next RMSNorm was written, measured (no change) and removed.

#### C5.4 Report and documentation

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/results/2026-12-18-cpu-suite/README.md`, `run4/`, `run5/` | Changed, new | the suite at the end of step C5 and the step's A/B table |
| `docs/STATUS.md`, `docs/PLAN.md`, `README.md`, `docs/GUIDA-CPU.md`, module READMEs | Changed | step C5 |

### Step C6: speculative decoding with the MTP head on the CPU

Started on 2026-12-18 on branch `c6-cpu-mtp`, from `c5-cpu-fusion` (`STATUS.md`).

#### C6.1 Contract

| File | Kind | What it is for |
| --- | --- | --- |
| `src/model/model.h` | Changed | `ATH_P_DRAFT`; `ATH_STATE_HIDDEN`; `ath_model.n_draft_layers` (`layers` holds the draft head's after the main ones); `ath_state.n_draft`; `ath_batch.hidden`; `ath_draft` (with `head_rows`, `extra`, `n_extra` from C6.5); the family's `draft`; `ath_model_draft` |
| `src/model/state.c` | Changed | the name "hidden"; `n_draft` reset and copied; `check_hidden` (a `[n, hidden]` tensor in the state's dtype: `ATH_ERR_TYPE` otherwise); `ath_model_draft`: rows at positions the main model has run or the one after, tokens in the vocabulary, the guess's logits of the right width; the batch's hidden rows checked in `ath_model_forward` |
| `src/model/registry.c` | Changed | a param's layer may be one of the draft head's |
| `tools/inspect.c` | Changed | the flag `draft`; the draft head's params counted apart (table and JSON `draft`) |
| `tests/test_model.c`, `tests/test_forward.c`, `tests/test_text.c`, `tools/chat.c` | Changed | the main path counted without the draft head; the states of the draft head; `ath_batch` initializers with `hidden` |

What was implemented:

- The contract of step 13 on `main`, without its GPU parts (device batches, positions on the device): the pass on the CPU, with the caller's pool.

#### C6.2 The family

| File | Kind | What it is for |
| --- | --- | --- |
| `src/models/qwen35/qwen35.h` | Changed | `ath_qwen35_config.n_draft`; `ath_qwen35_model.n_draft`, `draft`, `d_fc`, `d_enorm`, `d_hnorm`, `d_norm`, `d_fc_mm`, `d_hidden`; `ath_qwen35_draft` |
| `src/models/qwen35/config.c` | Changed | `mtp_num_hidden_layers` (optional) |
| `src/models/qwen35/weights.c` | Changed | the binder's `prefix`, `l0` and `draft`; `bind_draft`: `mtp.fc`, the three norms and `mtp.layers.0.*` (attention and MLP) flagged `ATH_P_DRAFT`, layer 24; the group `mtp.` ignored only without the draft head |
| `src/models/qwen35/family.c` | Changed | the draft head's layers in `m->layers`; its states (KV at layer 24, `ATH_STATE_HIDDEN`); its matmul weights listed and packed by `prepare`; `.draft` |
| `src/models/qwen35/forward.c` | Changed | `layer_with` (a layer from its params); the final norm of every row into `ath_batch.hidden`, the logits from those rows; `ath_qwen35_draft` |
| `tests/tiny.h` | Changed | `tiny.mtp`, `DRAFT`: `mtp_num_hidden_layers` 1 and the whole MTP head |

What was implemented:

- The draft head reads the main model's embedding (from the checkpoint) and its packed output head; its own layer runs through the same ops as the main model's attention layers.
- The hidden rows: `ath_rmsnorm_fast` over every row of the residual stream, straight into the caller's tensor. Each row's statistic runs in its own lane in order (`inv_rms16`), so a row's bits do not depend on the rows around it: the logits keep their bits (chat md5 `9a39e093…`, mean KL 2.129e-04).

#### C6.3 The speculative decoder

| File | Kind | What it is for |
| --- | --- | --- |
| `src/infer/spec.h`, `src/infer/spec.c` | New | `ath_spec`, `ath_spec_open`, `ath_spec_close`, `ath_spec_feed`, `ath_spec_begin`, `ath_spec_step` (and `ath_spec_head`, C6.5) |
| `Makefile` | Changed | `src/infer/*.c` in the library; `test_spec` |
| `tests/test_spec.c` | New | `draft_binding_tiny`, `spec_matches_plain_tiny`, `spec_stops_like_plain_tiny`, `draft_checks`, `spec_matches_plain_model` |

What was implemented:

- Step 13's decoder on the host: one pass of the pending tokens and the guess; the token after them chosen from the first row's logits as plain decoding would; when it is the guess, the next one from the second row. A rejection restores the fixed-size states (convolution, recurrent, the draft head's input) from copies taken before the pass; the KV caches need nothing.
- `ath_spec_step` takes the second token's uniform number from a callback that receives the first token and may return a negative number: plain decoding stops after an end of text or at a token limit, and then draws no number. Without it a kept guess drew one number too many after an end of text, and a conversation's next turn sampled other tokens (found with `athanor chat --mtp` on three turns; `spec_stops_like_plain_tiny` covers it).

#### C6.4 The tools

| File | Kind | What it is for |
| --- | --- | --- |
| `tools/bench.c` | Changed | `--mtp`, `--mtp-vocab`; `run_tg_spec`; per test the passes, guesses kept, reruns, tokens per pass and milliseconds per pass of the main model and of the draft head (table and JSON) |
| `tools/chat.c` | Changed | `--mtp`, `--mtp-vocab`; `feed` through `ath_spec_feed`; `answer_spec` (the same uniform numbers as the plain loop, `second_u`); `--stats` with the passes and the guesses kept; `seen` cut to the tokens the state has run |

#### C6.5 A cheaper guess

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/matmul.c`, `src/ops/ops.h` | Changed | `ath_matmul_rows_fast`: one row of x against chosen rows of a weight, each `ops_dot_pairs` (the matmul's bits), rows spread over the pool |
| `src/models/qwen35/forward.c` | Changed | the guess over `head_rows` ids (a slice of the head with the same packed copy: its first panels) and `extra` ids |
| `src/infer/spec.c`, `src/infer/spec.h` | Changed | `ath_spec_head`; `note` (the ids of the sequence from n up, once each); the guess's index mapped back to an id |
| `tests/test_ops.c`, `tests/test_spec.c` | Changed | `matmul_rows_same_bits` (and a packed prefix of 16 rows); the model with the guess over 32768 ids |

What was implemented:

- A guess read 550 MB (the head's 509): 8.9 ms of a 36 ms pass. The first n ids of a byte-level BPE are its first merges, the frequent ones; on six chat answers ids below 32768 were 85.5 % of the tokens, 91.8 % with the ids of the prompt and of the answer so far. With n = 32768 a guess reads about 108 MB (67 of the head, 41 of its layer and fc): 1.7 ms. Chat prompts, greedy, 256 tokens: 37.9 → 54.5 tokens/s on average (45.0 with the whole vocabulary); the sweep in `docs/results/2026-12-18-cpu-mtp/`.

### Step C7: more tokens per pass

Started on 2026-12-18 on branch `c7-cpu-mtp-chain`, from `c6-cpu-mtp` (`STATUS.md`).

#### C7.1 No reruns

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/gdn.c`, `src/ops/ops.h` | Changed | `ath_gdn_steps_fast` (`ath_gdn_fast` calls it without steps): `job.steps`; `run_head` copies a head's state after each token but the last; `run_cols` stores the row S + k_t δ_t once more, into the token's copy, before the next token's decay |
| `src/model/model.h` | Changed | `ath_batch.steps` |
| `src/models/qwen35/forward.c` | Changed | `fwd.steps`; Gated DeltaNet: the conv state after each token from the state's rows and the projections, before the convolution moves it on; the recurrence through `ath_gdn_steps_fast` |
| `tests/test_ops.c` | Changed | `gdn_steps_same_bits`: each state after a token against a pass of the tokens up to it, on 4 shapes, with and without the pool |

What was implemented:

- A pass of k tokens leaves k − 1 copies of each convolution and recurrent buffer (about 18.7 MB per copy for Qwen3.5-0.8B). The speculative decoder copies back the one after the last token it keeps.
- The decoder no longer saves the state before a pass, and never runs a pass of tokens already chosen.

#### C7.2 Chained guesses

| File | Kind | What it is for |
| --- | --- | --- |
| `src/model/model.h`, `src/model/state.c` | Changed | `ath_draft.hidden_out`; rows at any position the state holds (`ath_model_draft`'s range) |
| `src/models/qwen35/forward.c` | Changed | the draft's last row after its final norm into `hidden_out` |
| `src/infer/spec.h`, `src/infer/spec.c` | Changed | `ATH_SPEC_MAX_GUESSES` 6; `ath_spec_chain`; `chain()` (the rows whose next tokens are known, then the guesses, each from the head's output before it, while the product of the head's probabilities stays at or above `p_min`); `ath_spec_step` for a pending token and a chain: the tokens chosen while each row's token is the guess, the states after the last token kept copied back; counts of the guesses verified and the tokens out |
| `tools/chat.c`, `tools/bench.c` | Changed | `--mtp-guesses` (default 6), `--mtp-pmin` (default 0.3); `later_u` (the tokens the answer may still take); passes, guesses per pass and guesses kept in `--stats` and the bench |
| `tests/test_spec.c` | Changed | `setting` and `counts` (passes keeping all, some and none of their guesses); chains on the tiny model and the real one; the stop test with chains of 3; `draft_checks` with the new range |

What was implemented:

- The chain's guesses come from rows of the draft head at positions the main model has not run, with the head's own output as hidden row; their cache rows are replaced when the main model runs those positions, as every row is.
- The probability of a guess is a softmax over the ids the head scores, one `expf` per id. The chain's is the product.

#### C7.3 Report and documentation

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/results/2026-12-18-cpu-mtp-chain/` | New | the session, the sweep of lengths and thresholds |
| `docs/STATUS.md`, `docs/PLAN.md`, `README.md`, `docs/GUIDA-CPU.md`, `docs/ARCHITECTURE.md`, the contract, module READMEs | Changed | step C7 |

### Step C9: Qwen4-35B-A3B on the CPU (and step C10, its MTP head)

Started on 2026-12-18 on branch `c9-qwen4`, from `cpu-only` at the end of step C7 (`STATUS.md`); step C10 on the same branch.

#### C9.1 Reference and contract

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/contract/qwen4-35b-a3b.md` | New | the checkpoint and the pinned reference (transformers `71c2a8c1ddbf`), the config, the tensors, FP8 dequantization, the math of every block with its line in the pinned file, the state, the MTP head (C10), the chat encoding |
| `tests/golden/requirements-qwen4.{in,txt}`, `.gitignore` | New, changed | the reference's environment (`.venv-qwen4`: torch 2.15.0+cpu, transformers from the commit's tarball) |
| `tests/golden/dump_qwen4.py` | New | golden data layer by layer: the reference's own forward pass, each decoder layer built when the pass reaches it (`LazyLayer`, `build_layer`: its FP8 weights dequantized as transformers' loader does, the experts fused), freed after; the n-gram rows read lazily (`Fp8Rows`); a bf16 and an f32 run; the MTP head (`run_mtp`: `MtpLayerHC`, the checkpoint's names renamed as `conversion_mapping` renames them); `--ids` for a one-file checkpoint (the tests' tiny ones) |

What was implemented:

- The model in bf16 (114 GB) does not fit in 59 GB: the reference runs its own `Qwen4MoeTextModel` on the meta device with real embedding, mixer, rotary and head, and lazy layers. A 35-token prompt and 3 decode tokens take about 5 minutes for both runs.
- On the real checkpoint the bf16 reference is far from the f32 one (mean KL 6.0e-2, 300 times Qwen3.5-0.8B's): the gate compares athanor with the bf16 reference against f32, as always.

#### C9.2 FP8 in the core

| File | Kind | What it is for |
| --- | --- | --- |
| `src/core/tensor.h` | Changed | `ath_f8e4m3_to_f32` (exact: subnormals, NaN) |
| `src/model/model.h`, `src/model/state.c`, `src/infer/spec.c`, `tools/inspect.c` | Changed | `ATH_P_SCALE` (the scales after their weight); `ATH_STATE_IDS` (int32, fixed: the n-gram layer's last ids) |
| `src/core/file.{h,c}`, `src/core/safetensors.{h,c}` | Changed | `ath_file_populate`, `ath_safetensors_populate` (`MADV_POPULATE_READ`) |

#### C9.3 The family `qwen4`

| File | Kind | What it is for |
| --- | --- | --- |
| `src/models/qwen4/qwen4.h` | New | config, `ath_qwen4_hc`, `ath_qwen4_w`, `ath_qwen4_layer`, `ath_qwen4_ple`, `ath_qwen4_model` (with the draft head, C10) |
| `src/models/qwen4/config.c` | New | `text_config` or top level; values the reference assumes otherwise refused; `ple_layer_ids` 1-based → 0-based; FP8 block from `quantization_config` |
| `src/models/qwen4/weights.c` | New | the binder (FP8 weights followed by their scales; the n-gram hash's constants computed and checked against the I64 buffers, read with `memcpy`: they may be unaligned); `bind_draft` (C10) |
| `src/models/qwen4/family.c` | New | the layer schedule, the states, `load`, `prepare` (bf16 weights packed, the injection weights padded to 16 rows and packed, the experts' pages mapped) |
| `Makefile` | Changed | `FAMILIES ?= qwen35 qwen4` |
| `tests/tiny_qwen4.h`, `tests/test_qwen4.c` | New | a tiny FP8 checkpoint (with or without an MTP head); binding, pieces, sparse attention, the real checkpoint's binding and golden data |

#### C9.4 Ops

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/norm.c` | Changed | `ath_rmsnorm_groups_*`, `ath_rmsnorm_gated_act_*` (sigmoid gate) |
| `src/ops/conv.c` | Changed | `ath_conv_dilated_*` |
| `src/ops/hc.c` | New | `ath_act_*`, `ath_hc_mix_*`, `ath_hc_inject_*`, `ath_ple_gate_*`; the first three on AVX-512 |
| `src/ops/moe.c` | New | the router, FP8 dequantization and matmul (`fp8_rows`: decode in registers; one scale per 16-row block and 128 columns; rows prefetched 256 bytes ahead), `ath_matmul_fp8_many`, `ath_index_topk_ref` |
| `src/ops/matmul.c` | Changed | `tail_outputs`: weights of fewer than 16 rows and the tail of outputs, 16 rows of x per register (`tail_block`), the same bits as `one_at_a_time` |
| `tests/test_ops.c` | Changed | `qwen4_norms`, `qwen4_conv_dilated`, `qwen4_hc_ops`, `qwen4_moe_ops`; matmul shapes with few rows |

#### C9.5 The forward pass and the text

| File | Kind | What it is for |
| --- | --- | --- |
| `src/models/qwen4/forward.c` | New | the residual of four branches; Gated DeltaNet; attention with the indexer's state, dense then sparse (`sparse_rows`); the MoE (experts with at most 8 rows in two runs of the pool, the others alone, added in increasing id); the n-gram layer; the states after each token (C10) |
| `src/models/qwen4/text.c` | New | Qwen3.5's pre-tokenizer, the chat encoding of `encoding_qwen4.py`, its parser |
| `src/model/model.h`, `src/model/text.c` | Changed | `ath_family.tokenizer_json` |
| `src/text/bpe.{h,c}` | Changed | `ignore_merges` (a piece that is a token of `model.vocab`) |
| `tests/golden/text_qwen4.py` | New | the reference encoder's prompts, its parser's results, the tokenizer's ids on `text.py`'s corpus |

What was implemented:

- Decode reads the bf16 weights packed (4.6 GB) and 8 of 256 experts per layer in FP8 where they lie (1 GB a token).
- The first prompts were slow where Qwen4's shapes differ from Qwen3.5's: the injection weights of 4 rows ran on one thread (1.16 s of a 512-token prompt), the gated residual's elementwise ops were scalar (6.4 ms a token), the FP8 kernel loaded a scale per row and 32 columns.

#### C10 The MTP head

| File | Kind | What it is for |
| --- | --- | --- |
| `src/model/model.h`, `src/model/registry.c`, `src/model/state.c`, `src/infer/spec.c` | Changed | `ath_model.draft_width`; `ATH_STATE_IDS` stepped |
| `src/models/qwen4/forward.c` | Changed | `ath_qwen4_draft`, `rope_off`, `layer_with`; the hidden rows are the branches before the final mix |
| `tests/test_spec.c`, `tests/test_qwen4.c` | Changed | `qwen4_draft_binding_tiny`, `qwen4_spec_matches_plain_tiny`, `qwen4_tiny_draft_pieces`; the draft head against the reference's on its own rows |

### Step C11: Q8_0 on the CPU line, Qwen4 at 15 tokens/s

Started and done on 2026-12-19 on branch `c11-q8`, from `c9-qwen4` (`STATUS.md`).

#### C11.1 Q8_0 in the core

| File | Kind | What it is for |
| --- | --- | --- |
| `src/core/tensor.{h,c}` | Changed | `ATH_DTYPE_Q8_0` (GGML's layout: blocks of 32, an f16 scale then 32 int8, 34 bytes) and `ATH_DTYPE_Q8_0_P16` (the same bytes per element in panels of 16 rows: per block the 16 scales, then pair p of the 16 rows in one 32-byte load); `ath_dtype_block`, `ath_dtype_bytes`, `ath_dtype_is_quant`; `ath_tensor_init` and `ath_tensor_slice` on block boundaries; `ath_f16_to_f32` and `ath_f32_to_f16` (round to nearest even, as F16C) |
| `tests/test_core.c` | Changed | `q8_0_blocks`, `f16_conversions` (every f16 bit pattern through f32 and back; ties, subnormals, overflow) |

#### C11.2 The Q8_0 matmul

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/q8_0.h` | New | private to the ops: the byte offset of a scale and of a value in both layouts; `ops_q8_dot`, `ops_q8_rows`, `ops_q8_vector` |
| `src/ops/matmul_q8.c` | New | the order of a Q8_0 dot product (per block the 32 terms in bf16 pairs from zero, then `fma(d, s, acc)`), the vector path on panels (12 rows of x per pass, one VDPBF16PS per row and pair of 16 outputs, the int8 values exact in bf16), `ath_q8_0_quantize` (GGML's `quantize_row_q8_0_ref`, value for value) |
| `src/ops/matmul.c`, `src/ops/ops.h` | Changed | `ath_matmul_ref` and the fast paths take Q8_0 weights (`run_q8`: tasks over groups of rows and ranges of panels; decode with the other weights of one input in one run, `ath_matmul_fast_n`; `ath_matmul_rows_fast` for the guess's rows) |
| `src/ops/simd.c` | Changed | "AVX-512 with BF16" also asks for BW (the 16-bit permutes of the FP8 table) |
| `tests/test_ops.c` | Changed | quantization against hand-computed blocks and GGML's rule; both layouts the same values; every fast path the reference's bits, prompts and decode |

#### C11.3 Dense weights in Q8_0 on request

| File | Kind | What it is for |
| --- | --- | --- |
| `src/model/quantize.c` | New | `ath_model_quantize`: the matmul roles a token reads whole (mixers, dense MLP or shared expert, gate matmuls, output head), bf16 [M, K] with M a multiple of 16 and K of 32, not `ATH_P_SENSITIVE` unless it is the output head, copied to Q8_0_P16; by role and flag, no family named |
| `src/model/model.h` | Changed | `ath_model_quantize`; `ath_model.dir` and `ath_model.cache` (C11.4) |
| `src/models/qwen4/weights.c` | Changed | the Gated DeltaNet's decay and beta projections, the router and the shared expert's gate flagged `ATH_P_SENSITIVE`, as Qwen3.5's |
| `tools/chat.c`, `tools/bench.c` | Changed | `--weights q8_0` (before `prepare`, which packs only what stays bf16); the bench's JSON records the weights |
| `tests/test_forward.c`, `tests/test_qwen4.c` | Changed | `forward_golden_q8` (Qwen3.5-0.8B) and the q8 part of `qwen4_real_golden`: the golden calls in pieces and in one call the same bits, the mean KL against the f32 reference within 4 (0.8B) and 8 (Qwen4) times the bf16 reference's |

What was implemented:

- main's step 12 defines Q8_0's dot product as 32 fma per block, so that a CPU and a GPU agree; this line has no GPU, and sums each block in the bf16 order of the CPU (VDPBF16PS), whose one instruction does 32 products of a block.
- The quantization is GGML's, so the bytes of a llama.cpp Q8_0 from the same bf16 values.

#### C11.4 The FP8 experts at the memory's rate

| File | Kind | What it is for |
| --- | --- | --- |
| `src/ops/moe.c`, `src/ops/ops.h` | Changed | `fp8_lut`, `fp8x32_lut`: per block of scale, a table of the 128 bf16 values (fp8 → f32) × s rounds to, read with two 64-entry permutes (the same bits as a multiply per weight); the next 16 rows prefetched as one stream; `ath_fp8_pack_bytes`, `ath_fp8_pack` (the experts in panels, the layout of Q8_0_P16 without scales), `fp8_panel` (12 rows of x per pass, any number of rows: decode and prompts); `ATH_FP8_PACK_LAYOUT` |
| `src/core/file.{h,c}` | Changed | `ath_file_out_*` (a file written front to back to `<path>.<pid>.tmp`, `sync_file_range` as it goes, `fdatasync` and `rename` at the end); `ath_file_stamp` (device, inode, size, mtime); `ath_file_release` also drops the pages from the page cache (`posix_fadvise` DONTNEED) |
| `src/core/safetensors.{h,c}` | Changed | `ath_safetensors_stamp` (the shards' stamps), `ath_safetensors_prefetch` |
| `src/model/registry.c` | Changed | `ath_model.dir`; `ath_model.cache` closed with the model |
| `src/models/qwen4/family.c`, `qwen4.h`, `forward.c` | Changed | `experts_in_panels`: the panels in `athanor-experts-p16.bin` beside the checkpoint (a header page with the checkpoint's stamp and the layout, then the panels in param order; 33 GB), written once in batches of 64 MB (each weight's pages read in one go, then dropped from the cache), mapped and its pages read at `prepare` from then on; a stale or unreadable file written again, an unwritable one leaves the experts in the checkpoint; `packed8`; the MoE passes the panels, the experts with at most 8 rows in one run and the others alone on every thread (in one run an expert of hundreds of rows held its threads: pp4096 238 → 224, `9fd1cc6`) |
| `tests/test_ops.c`, `tests/test_core.c`, `tests/test_qwen4.c` | Changed | `qwen4_moe_ops`: the FP8 matmul on 1 to 30 rows, plain and in panels, the reference's bits; `file_out_and_stamp`; the tiny model writes no file (its experts cannot be in panels) |

What was implemented:

- A first version kept the panels in the process's memory: the copy (32 GB of anonymous memory) and the checkpoint's pages passing through the cache filled the 59 GB machine, and `systemd-oomd` closed the session. A mapped file is evictable page cache like the checkpoint: the run that writes it peaks at about 10 GB of anonymous memory and no memory pressure.

#### C11.5 The n-gram rows prefetched

| File | Kind | What it is for |
| --- | --- | --- |
| `src/core/file.{h,c}` | Changed | `ath_file_prefetch` (`MADV_WILLNEED`) |
| `src/models/qwen4/forward.c` | Changed | `ple`: every row of the call hashed first and its pages asked for, then read |

What was implemented:

- The tables (20 GB) stay on the disk, read where they lie; a token reads 16 rows. Cold, read one after another, the rows of a token took 5.0 ms and those of a 512-token prompt 2.46 s; asked for together, 0.4 ms and 51 ms.

#### C11.6 Report

| File | Kind | What it is for |
| --- | --- | --- |
| `docs/results/2026-12-19-cpu-q8/` | New | `run.sh` (the six chat prompts and the bench of step C9 with `--weights q8_0`, and the bench with the panels alone), `summary.sh`, `run1/`, the README |
| `docs/STATUS.md`, `docs/PLAN.md`, `docs/ARCHITECTURE.md`, `docs/GUIDA-CPU.md`, module READMEs | Changed | step C11 |

## Files by step

Every file of the repository and the steps that created or changed it (documentation-only edits included).

| File | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 | C1 | C2 | C3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Makefile` | 1.1, 1.8 | 2.3, 2.6 | 3.3, 3.4, 3.5, 3.6 | 4.5 | 5.1, 5.3, 5.8 | | C2.1 | |
| `src/core/base.{h,c}` | 1.2 | | | | | | | |
| `src/core/arena.{h,c}` | 1.3 | | | | | | | |
| `src/core/file.{h,c}` | 1.4, 1.7 | | | | | | | |
| `src/core/json.{h,c}` | 1.5 | | | | 5.4 | | | |
| `src/core/tensor.{h,c}` | 1.6 | | 3.2 | | | | | |
| `src/core/safetensors.{h,c}` | 1.7 | | | | | | | |
| `src/core/threads.{h,c}` | | | | 4.7 | | C1.1 | C2.6 | |
| `src/model/model.h` | | 2.2 | | 4.2, 4.7, 4.8 | 5.4 | | | |
| `src/model/registry.c` | | 2.3 | | 4.8 | | | | |
| `src/model/state.c` | | | | 4.2, 4.7 | 5.4 | | | |
| `src/models/qwen35/qwen35.h`, `config.c` | | 2.4 | | 4.3, 4.7, 4.8 (`qwen35.h`) | 5.5 (`qwen35.h`) | | | |
| `src/models/qwen35/weights.c`, `family.c` | | 2.5 | | 4.3, 4.8 (`weights.c`) | 5.5 (`family.c`) | | | |
| `src/models/qwen35/forward.c` | | | | 4.3, 4.7 | | C1.4 | C2.3, C2.4 | C3.3 |
| `src/ops/ops.h`, `check.h`, `embed.c`, `matmul.c`, `norm.c`, `rope.c`, `act.c`, `attn.c`, `conv.c`, `gdn.c` | | | 3.3 | 4.7 (`ops.h`, `matmul.c`) | 5.6 (`ops.h`) | C1.2 (`ops.h`, `attn.c`), C1.3 (`ops.h`, `gdn.c`), C1.4 (`matmul.c`) | C2.3 (`ops.h`, `matmul.c`, `attn.c`, `gdn.c`), C2.4 (`ops.h`, `act.c`, `norm.c`, `rope.c`, `conv.c`), C2.5, C2.7 (`matmul.c`), C2.6 (`act.c`, `norm.c`, `conv.c`, `attn.c`, `gdn.c`, `matmul.c`) | C3.1, C3.2 (`attn.c`), C3.1, C3.3, C3.4 (`matmul.c`), C3.3 (`ops.h`) |
| `tools/athanor.c`, `commands.h` | 1.8 | | | | 5.7 | | C2.1 | |
| `tools/inspect.c` | 1.8 | 2.6 | | 4.8 | | | | |
| `tools/dev/alloc_trace.c` | 1.8 | | | | | | | |
| `tools/dev/check_alloc.sh` | 1.8 | 2.6 | | | | | | |
| `tests/test.h` | 1.9 | | | | | | | |
| `tests/test_core.c` | 1.9 | 2.7 | | 4.7 | | | | |
| `tests/util.h`, `tests/test_model.c` | | 2.7 | | 4.5, 4.8 (`test_model.c`) | | | | |
| `tests/test_ops.c` | | | 3.5 | 4.7 | | C1.2, C1.3 | C2.3, C2.4, C2.6 | C3.1, C3.3 |
| `tests/test_golden.c` | | | 3.6 | 4.7 | | | C2.3 | |
| `tests/tiny.h`, `tests/test_forward.c` | | | | 4.5, 4.7 (`test_forward.c`) | | | | |
| `tests/golden/dump.py`, `README.md` | | | 3.4 | 4.4, 4.8 | 5.9 (`README.md`) | | | |
| `tests/golden/requirements.in`, `requirements.txt` | | | 3.1 | | | | | |
| `src/core/buf.{h,c}`, `src/core/rng.{h,c}` | | | | | 5.4 | | | |
| `src/text/unicode.{h,c}`, `unicode_tables.h` | | | | | 5.2 | | | |
| `src/text/bpe.{h,c}` | | | | | 5.3 | | | |
| `src/model/text.c` | | | | | 5.4 | | | |
| `src/models/qwen35/text.c` | | | | | 5.5 | | | |
| `src/ops/sample.c` | | | | | 5.6 | | | |
| `tools/chat.c` | | | | | 5.7 | | | |
| `tools/dev/gen_unicode.py` | | | | | 5.2 | | | |
| `tests/test_text.c` | | | | | 5.8 | | | |
| `tests/golden/text.py` | | | | | 5.1 | | | |
| `docs/contract/qwen35-0.8b.md` | closing | 2.1 | 3.1, 3.7 | 4.6, 4.8 | 5.9 | | | |
| `docs/contract/qwen35-35b-a3b.md` | | 2.1 | | 4.8 | | | | |
| `docs/MODELS.md` | | 2.1 | 3.7 | 4.6, 4.8 | | | | |
| `docs/ARCHITECTURE.md` | closing | 2.2 | 3.7 | 4.6, 4.7, 4.8 | 5.9 | | | |
| `docs/PLAN.md` | | | | 4.8 | | C1.5 | C2.8 | C3.5 |
| `docs/STATUS.md` | closing | 2.1 to 2.7, closing | 3.1, closing | 4.1, closing, 4.7, 4.8 | 5.1 to 5.9, closing | C1.1 to C1.5 | C2.8 | C3.5 |
| `docs/program/PROGRAM.md` | closing | closing | 3.7 | 4.6, 4.7, 4.8 | 5.9 | | | |
| `docs/proposals/cpu-matmul-avx512.md` | | | | 4.7 | | | | |
| `docs/CHANGE-001-scope-tools-cache.md` | | | | 4.8 | | | | |
| `docs/status_extended.md` | | | closing | 4.6, 4.7, 4.8 | 5.9 | C1.5 | C2.8 | C3.5 |
| `AGENTS.md` | | 2.3 | 3.7 | 4.8 | | | | |
| `README.md` | closing | | | 4.8 | 5.9 | C1.5 | C2.8 | C3.5 |
| module READMEs | closing (`src/core`, `tests`, `tools`) | 2.2, 2.5, 2.6, 2.7 (`src/model`, `src/models/qwen35`, `tools`, `tests`) | 3.2, 3.3, 3.6, 3.7 (`src/core`, `src/ops`, `tests`, `tests/golden`, `src/backend`) | 4.6 (`src/model`, `src/models/qwen35`, `tests`, `tests/golden`); 4.7 (`src/core`, `src/ops`, `src/backend`, `src/model`, `src/models/qwen35`, `tests`); 4.8 (`src/model`, `src/models/qwen35`, `src/net`, `src/infer`, `src/text`, `tools`) | 5.9 (`src/core`, `src/text`, `src/ops`, `src/model`, `src/models/qwen35`, `tools`, `tests`) | C1.5 (`src/core`, `src/ops`, `src/models/qwen35`, `tests`) | C2.1 (`tools`), C2.8 (`src/core`, `src/ops`, `tests`) | C3.5 (`src/ops`, `tests`) |
| `docs/GUIDA-CPU.md` | | | | | | C1.5 | C2.8 | C3.5 |
| `tools/bench.c` | | | | | | | C2.1 | |
| `src/ops/par.{h,c}` | | | | | | | C2.4 | |
| `src/ops/simd.{h,c}` | | | | | | | C2.6, C2.7 | C3.1 |
| `docs/results/2026-12-17-c2-cpu-compare/` | | | | | | | C2.2, C2.8 | |
| `docs/results/2026-12-17-c3-cpu-decode/` | | | | | | | | C3.5 |
