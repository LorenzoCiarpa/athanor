# Status

Updated by whoever completes a task (human or agent). Never delete lines: mark them done, superseded or dropped.

This file is the overview. [`status_extended.md`](status_extended.md) goes one level down: for every task of every step, the files created or changed, what each is for and what was implemented in it.

## Current step

**Step C11: Q8_0 on the CPU line, Qwen4 at 15 tokens/s** (the `cpu-only` line, `docs/PLAN.md` §11). Started and done 2026-12-19 on branch `c11-q8`, from `c9-qwen4`, at the maintainer's request: bring Q8_0 to the CPU line, quantize Qwen4's dense part to Q8_0, see decode at about 15 tokens/s. **Done 2026-12-19** (committed locally, not pushed, not merged).

Goal: decode of Qwen4-35B-A3B read 5.6 GB per token at the end of step C9 (9.1 tokens/s): 3.6 GB of bf16 weights packed, 1 GB of the head, 1 GB of FP8 experts at about 40 GB/s. The dense weights and the head in Q8_0 halve their bytes; the experts at the memory's rate save the rest: about 3.4 GB per token, 18 tokens/s at 62.7 GB/s.

### Tasks

- [x] **C11.1 Q8_0 in the core.** `ATH_DTYPE_Q8_0` (GGML's layout, as main's step 12) and `ATH_DTYPE_Q8_0_P16` (the same bytes in panels of 16 rows, the vector paths' layout); block sizes, slices on block boundaries; f16 conversions.
- [x] **C11.2 The Q8_0 matmul.** The order of a Q8_0 dot product on this line (per block of 32 the bf16 pairs from zero, then `fma(scale, block sum, acc)`), its reference and the vector path on panels; GGML's quantization; every `ath_matmul_*` takes Q8_0 weights, with the reference's bits.
- [x] **C11.3 Dense weights in Q8_0 on request.** `ath_model_quantize` by role and flag (sensitive params kept, the output head quantized); `--weights q8_0` in `chat` and `bench`; the KL gate on Qwen3.5-0.8B and Qwen4. Qwen4's decay and beta projections, router and shared expert gate flagged sensitive, as Qwen3.5's.
- [x] **C11.4 The FP8 experts at the memory's rate.** The bf16 values from a table per block of scale, the next rows prefetched as one stream; the experts in panels, in a file beside the checkpoint written once (33 GB) and mapped, not copied into memory (the copy filled the machine and `systemd-oomd` closed the session). The same bits.
- [x] **C11.5 The n-gram rows prefetched.** A call's rows hashed first and their pages asked for together: cold, 5.0 → 0.4 ms per token, 2.46 s → 51 ms for a 512-token prompt.
- [x] **C11.6 Report and documentation.** `docs/results/2026-12-19-cpu-q8/`; this file, `status_extended.md`, `PLAN.md`, `ARCHITECTURE.md`, `GUIDA-CPU.md`, `MODELS.md`, module READMEs.

### Acceptance criteria

1. Every new fast path with its reference's bits (Q8_0 both layouts, prompts and decode; FP8 from the table and in panels); prefill, pieces and decode the same bits with `--weights q8_0`.
2. With `--weights q8_0` the mean KL against the f32 reference within 4 × (Qwen3.5-0.8B) and 8 × (Qwen4) the bf16 reference's; without it nothing changes: `test_golden`, `test_forward` (mean KL 2.129e-04), chat md5 `9a39e093…`, Qwen4's KL 6.019e-02.
3. Qwen4 decode and chat measured before and after (`docs/BENCHMARKS.md`).
4. `make test` green with zero warnings, also with `DEBUG=1`; ThreadSanitizer clean on the pool, op and spec tests; `ldd` unchanged.

Result (2026-12-19, report `docs/results/2026-12-19-cpu-q8/`):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | the same bits | `test_ops`: `q8_0_quantize_hand`, `q8_0_matmul_same_bits` (both layouts, f32 and bf16 x, 1 to 200 rows), `q8_0_matmul_n_and_swiglu`, `qwen4_moe_ops` (FP8 1 to 30 rows, plain and in panels); `forward_golden_q8` and `qwen4_real_golden` in pieces and whole |
| 2 | numerics | Qwen3.5-0.8B: 1.853e-03 against 5.005e-04 (3.70 ×); Qwen4: 9.023e-02 against 6.043e-02 (1.49 ×), greedy 31 of 38 as the bf16 reference; without `--weights`: `test_golden`, `test_forward` 2.129e-04, chat md5 `9a39e093…` with and without `ATH_NO_AVX512=1`, Qwen4 6.019e-02 |
| 3 | measured | tg128@d0 9.1 → 15.4 tokens/s (10.1 with the dense weights in bf16); chat, six prompts, greedy: 8.6 → 14.7, with `--mtp` 14.6 → 22.1 (JSON 33.6); pp512 322 → 342 (346 in bf16), pp4096 239 → 215 (235 in bf16), step C9's binary in the same session |
| 4 | tests | 27 + 11 + 33 + 1 + 9 + 12 + 7 + 8 tests pass, zero warnings; `DEBUG=1` green with the 35B's tests skipped; ThreadSanitizer: `test_core`, `test_ops`, `test_spec`, `test_qwen4` (tiny checkpoints) without a report; `ldd`: libm, libc |

Left for later: a Q8_0 prefill kernel that converts each panel once per task (`--weights q8_0` costs a 4096-token prompt about 10 %); the dense Q8_0 matmuls at 55 GB/s in the model against 65 alone.

## Completed steps

### Step C9

**Step C9: Qwen4-35B-A3B on the CPU** (the `cpu-only` line, `docs/PLAN.md` §11). Started 2026-12-18 on branch `c9-qwen4`, from `cpu-only` (the end of step C7), at the maintainer's request: larger models, the 35B as Qwen4 (released 2026-12-04), the 9B dropped (step C8 was to run Qwen3.5-9B in bf16; its estimated ceiling, about 3.4 tokens/s in bf16 and 6.5 in Q8_0, did not interest the maintainer). **Done 2026-12-19** (committed locally, not pushed, not merged into `cpu-only`); step C11 followed on `c11-q8`.

Goal: Qwen4-35B-A3B (`qwen4_moe`) runs on the CPU through the contract, checked against its reference, from its official FP8 checkpoint (`Qwen/Qwen4-35B-A3B-FP8`: the routed experts and the n-gram table in FP8 e4m3 with scales, every other weight bf16; 60 GB, of which the n-gram table, about 20 GB, can stay on disk: a token reads 16 of its rows). Qwen4 keeps Qwen3.6-35B-A3B's MoE (40 layers, hidden 2048, 256 experts, 8 routed and 1 shared, width 512) and its Gated DeltaNet, and adds four blocks: a residual of 4 branches (hyper-connections: no layer norms, a mixer for the final norm), sparse attention (an indexer picks 512 groups of 4 tokens: dense up to 2051 tokens), n-gram embeddings in layer 1 (hashed bigrams and trigrams, gated, with a dilated convolution), and its own MTP head. Reference: transformers at commit `71c2a8c1ddbf` (`models/qwen4_moe`; the installed version reports 5.28.0.dev0); its MTP head is the generic `MtpLayerHC` of `modeling_layers.py` (step C10, done on the same branch).

#### Tasks

- [x] **C9.1 Reference and contract.** A pinned environment with the reference (`tests/golden/requirements-qwen4.txt`); `docs/contract/qwen4-35b-a3b.md`: the checkpoint (FP8 format, tensors, shapes against the config), the math of every block against the reference, the state of a sequence. Golden data layer by layer, since the model in bf16 (114 GB) does not fit in memory: each layer's reference module with its weights, the FP8 ones dequantized as the reference does. Progress (2026-12-19): the environment (`.venv-qwen4`), the contract with the line of every block in the pinned file, `tests/golden/dump_qwen4.py` (a layer built when the pass reaches it, its FP8 weights dequantized as transformers' loader does). It agrees with athanor on tiny checkpoints (dense and sparse); on the real checkpoint once downloaded. Done (2026-12-19): on the real checkpoint the golden data (a 35-token chat prompt, 3 greedy tokens, both runs in about 5 minutes) and the comparison in `test_qwen4` (`qwen4_real_golden`).
- [x] **C9.2 FP8 in the core.** The `F8_E4M3` dtype in safetensors and tensors, the scales bound with their weights, `inspect`. Done (2026-12-19): `ATH_DTYPE_F8_E4M3` (exact conversion), `ATH_P_SCALE`, `ATH_STATE_IDS`, `inspect`.
- [x] **C9.3 The family `qwen4`.** Config, binding (every tensor bound or in an ignored group: the vision encoder, and the MTP head until C10), the state specs, `inspect --roles`. Progress (2026-12-19): done on the tiny checkpoints (`tests/tiny_qwen4.h`): config, binding (the n-gram hash's constants computed and checked against the checkpoint's buffers), states; the real checkpoint's binding once downloaded. Done (2026-12-19): the real checkpoint binds whole (64,361 tensors; the MTP head as the draft head; the vision encoder ignored); `inspect --roles` clean.
- [x] **C9.4 Ops.** The grouped norm and the hyper-connection mix; the n-gram ids and their rows; the dilated convolution; the router and the FP8 experts (FP8 to bf16 is exact, then the bf16 dot product with one scale per block of 128); attention dense up to the indexer's budget, then the indexer and attention over the tokens it picks. Each with a reference and a fast path with the reference's bits. Done (2026-12-19): grouped and sigmoid-gated norms, the dilated convolution, the residual's mix and injection, the n-gram gate, the router, FP8 dequantization and matmul (decode shapes in registers, a layer's experts in two runs of the pool), the indexer's top-k; each against its reference (`test_ops`).
- [x] **C9.5 The forward pass.** Prefill, pieces and decode with the same bits; against the golden data layer by layer and the KL gate of step 4 on the reference's fp32 run; `athanor chat` on Qwen4. Progress (2026-12-19): On tiny checkpoints: prefill, pieces and decode the same bits, with packed weights too; against the reference mean KL 3.4e-05 (dense) and 4.3e-05 (sparse) vs 1.1e-03 and 8.3e-04 for its bf16 run. The text side: `encoding_qwen4.py`'s chat encoding (26 prompts byte for byte) and its parser. Pending: the real checkpoint (golden data, `athanor chat`). Done (2026-12-19): on the real checkpoint mean KL against the f32 reference 6.019e-02, the bf16 reference 6.043e-02 (bf16 costs this model 300 times what it costs Qwen3.5-0.8B); greedy 34 of 38 as f32 (reference 31); the residual layer by layer as the bf16 reference; `athanor chat` answers sensibly; the tokenizer on 28.3 million tokens.
- [x] **C9.6 Speed and report.** Prefill and decode against the estimates (decode about 5.5 GB read per token with the official FP8 checkpoint); against llama.cpp on its GGUF (a llama.cpp new enough for `qwen4_moe`); documentation. Done (2026-12-19), `docs/results/2026-12-19-cpu-qwen4/`: tg128 9.1 tokens/s (estimate 11), 8.7 at depth 4096; pp512 309, pp4096 226 (sparse attention one query at a time: 13.4 s of 18.1); chat 8.6 tokens/s. On the way, the same bits: the experts' pages mapped at load, the FP8 kernel's scales and prefetch, the gated residual's ops on AVX-512, weights of a few rows with 16 rows of x per register (pp512 184 -> 303). llama.cpp not measured: no GGUF downloaded, at the maintainer's request.

#### Step C10 (on the same branch): the MTP head

- [x] **C10.1 The draft head.** `mtp.*` bound as the draft head; `ath_qwen4_draft` as the reference's `MtpLayerHC` (the next token's embedding and the main model's four branches into one sparse-attention MoE layer, positions one past the rows', its own mix); the contract's hidden rows `draft_width` wide; the n-gram ids among the states a pass leaves after each token. On tiny checkpoints speculative decoding gives plain decoding's tokens (greedy and sampled, threads, chains of 4, dense and sparse), and the head's guesses agree with the reference's (mean KL 1.3e-05 dense, 1.9e-05 sparse, below its bf16 run's).
- [x] **C10.2 Speed.** Tokens per pass and tokens/s with chains on the real checkpoint. Done (2026-12-19): chat 8.6 -> 12.8 tokens/s with one guess per pass, 14.6 with the chains (code 18.5, JSON 23.5; on prose chains fall below one guess: a pass of k tokens reads the experts of all of them); the same text.

#### Acceptance criteria

1. Every Qwen4 checkpoint tensor bound or in a declared ignored group; `inspect --roles` clean.
2. Every new op equal to its reference (bits for the fast paths); the forward pass against the golden data layer by layer within tolerances justified as in step 3; mean KL against the reference's fp32 run no larger than the bf16 reference's; prefill, pieces and decode the same bits.
3. The 0.8B unchanged: `test_golden`, `test_forward` (mean KL 2.129e-04), chat md5 `9a39e093…`.
4. Speed measured and reported (`docs/BENCHMARKS.md`).
5. `make test` green with zero warnings, also with `DEBUG=1`; ThreadSanitizer clean on the pool and op tests; `ldd` unchanged.

Checked 2026-12-19: 1, 2 (`test_ops` fast = ref bits; the real checkpoint's KL as above), 3 (`test_golden`, `test_forward` 2.129e-04, chat md5 `9a39e093…` with and without `ATH_NO_AVX512=1`), 4 (`docs/results/2026-12-19-cpu-qwen4/`), 5 (`make test` green; `DEBUG=1` green with the 35B's tests skipped; ThreadSanitizer clean on `test_core`, `test_ops`, `test_qwen4`, `test_spec`; `ldd`: libm, libc). Left for later: a golden run past 2051 tokens on the real checkpoint; the prefill's sparse attention one query at a time; the FP8 experts in a packed layout.

### Step C7

**Step C7: more tokens per pass** (the `cpu-only` line, `docs/PLAN.md` §11). Started 2026-12-18 on branch `c7-cpu-mtp-chain`, from `c6-cpu-mtp`, at the maintainer's request (C7.1 and C7.2 of the preview). **Done 2026-12-18** (committed locally, not pushed); `cpu-only` moved to its end at the maintainer's request; step C9 followed (C8, Qwen3.5-9B, dropped).

Goal: more of the tokens of a pass kept, with plain decoding's tokens. At the end of step C6 a pass of the main model costs about 27 ms and yields 1.5 tokens on prose and 1.9 on code; after a second rejection in a row a pass yields nothing new (a rerun), and a pass verifies one guess only.

#### Tasks

- [x] **C7.1 No reruns.** A pass leaves the convolution and recurrent states after each of its tokens (`ath_batch.steps`; `ath_gdn_steps_fast` for the recurrence, the family for the convolution from the state's rows and the projections); a rejection restores the state after the last token kept, so one token is always pending and no pass runs only tokens already chosen. One guess per pass: 53.6 → 56.8 tokens/s on the six chat prompts (story 46.9 → 50.7, photosynthesis 45.5 → 51.1). The states cost almost nothing: a pass of 2 tokens 27.05 ms against 26.99 in C6.
- [x] **C7.2 Chained guesses, of adaptive length.** The draft head runs again on its own output (`ath_draft.hidden_out`, its row after its final norm, as vLLM feeds it back) for up to 6 guesses (`--mtp-guesses`), verified in one pass; the chain stops where the head gives it less than 0.3 probability of being right (`--mtp-pmin`, the product of its probabilities of the guesses). Measured against 1 to 6 guesses and thresholds per guess and per chain (the report): 56.8 → 73.1 tokens/s on average, 86.2 on code, 98.1 on JSON, 53–55 on prose.
- [x] **C7.3 Report and documentation.** The chat prompts and the bench before and after; `docs/PLAN.md` §11; this file, `status_extended.md`, module READMEs, `README.md`, `docs/GUIDA-CPU.md`.

#### Acceptance criteria

1. Speculative decoding gives plain decoding's tokens, bit for bit, greedy and sampled, on the tiny model and on Qwen3.5-0.8B, with chains of every length used; a short pass's states after each token equal a pass of those tokens alone.
2. Plain decoding and the forward pass unchanged: `test_golden`, `test_forward` (mean KL 2.129e-04), chat md5 `9a39e093…`, with and without `ATH_NO_AVX512=1`.
3. Tokens/s and tokens per pass on the six chat prompts of step C6, before and after, against llama.cpp's settings.
4. `make test` green with zero warnings, also with `DEBUG=1`; ThreadSanitizer clean on the pool, op and spec tests; `ldd` unchanged.
5. Documentation listed in C7.3 updated.

Result (2026-12-18, report `docs/results/2026-12-18-cpu-mtp-chain/`):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | the same tokens | `test_spec`: on the tiny model chains of 4 with passes keeping all, some and none of their guesses, greedy and sampled; answers ending on a stop token then a second turn, with 1 and 3 guesses (the same uniform numbers drawn); on Qwen3.5-0.8B 96 tokens of a story with 1 guess and chains of 3 with and without a threshold, greedy and sampled. `gdn_steps_same_bits`: each state after a token equals a pass of the tokens up to it, with and without AVX-512. `athanor chat`: md5 `9a39e093…` with chains, with and without `ATH_NO_AVX512=1`; four three-turn conversations (temperature 0 to 1, token limits) and three sampled answers the same with and without `--mtp`; the six prompts of the report byte-identical |
| 2 | forward unchanged | `test_golden`, `test_forward` mean KL 2.129e-04; chat md5 `9a39e093…` |
| 3 | measured | six chat prompts, greedy: plain 37.5, one guess 56.8, chains 73.1 tokens/s on average; llama.cpp 34.6, with its MTP 41.8 (1 drafted token), 40.0 (3), 41.3 (3, p-min 0.5), best per prompt 44.4; bench tg128 37.8 → 90.6 at depth 0 |
| 4 | tests | 24 + 11 + 26 + 1 + 8 + 12 + 5 tests pass, zero warnings, also with `DEBUG=1`; `test_ops`' recurrence tests and `test_spec`'s tiny-model tests under ThreadSanitizer: no report; `ldd`: `libm`, `libc` only |
| 5 | documentation | as listed |

### Step C6

**Step C6: speculative decoding with the MTP head on the CPU** (the `cpu-only` line, `docs/PLAN.md` §11). Started 2026-12-18 on branch `c6-cpu-mtp`, from `c5-cpu-fusion`, at the maintainer's request (the prefill is good enough for now; decode next, with MTP). **Done 2026-12-18** (committed locally, not pushed); step C7 followed.

Goal: decode faster than the memory bound of one token per read of the weights, with the tokens of plain decoding. A decode step reads 1505 MB (about 26 ms per token at the measured 57–59 GB/s, 38 tokens/s); a pass of 2 tokens reads the same weights once. Qwen3.5-0.8B carries a multi-token prediction head (`mtp.*`, 41 MB, one full-attention layer); on `main`, step 13 made it the draft head (`src/infer/spec.c`) and measured 58 % of the guesses kept on a story.

#### Tasks

- [x] **C6.1 Contract.** From step 13 on `main`, without its GPU parts: `ath_batch.hidden` (every token's output after the final norm), `ath_draft` and the family's `draft`, `ath_model_draft`, `ATH_P_DRAFT`, `ATH_STATE_HIDDEN`, `ath_state.n_draft`, `ath_model.n_draft_layers`; `inspect --roles` counts the draft head apart.
- [x] **C6.2 The family.** The MTP tensors bound as the draft head when the config has `mtp_num_hidden_layers` (15 params, layer 24; an ignored group otherwise); its state (the layer's KV cache and the input waiting for the next token); the hidden rows from the final norm of every row (each row's bits independent of the others: the logits unchanged); `ath_qwen35_draft`; `prepare` packs the head's weights.
- [x] **C6.3 `src/infer/spec.{c,h}`.** The decoder of step 13 on the host: draft one token, verify two in one pass, on a rejection restore the convolution and recurrent states from copies and run the chosen token with the next pass. `ath_spec_step` asks the caller for the second token's uniform number, which may refuse it (an end of text, a token limit), so that the numbers drawn are plain decoding's: without that, a conversation's next turn sampled other tokens.
- [x] **C6.4 The tools.** `athanor bench --mtp` (tokens/s, guesses kept, tokens per pass, reruns, the main model's and the draft head's milliseconds per pass, in the table and the JSON report) and `athanor chat --mtp` (`--stats` adds the passes and the share kept).
- [x] **C6.5 A cheaper guess.** A guess read the whole output head, 509 of its 550 MB: 8.9 ms of a 36 ms pass. `--mtp-vocab n` (default 32768) scores the ids [0, n) (the first panels of the packed head) and the ids of the sequence from n up (`ath_matmul_rows_fast`), each logit with the whole head's bits: a guess reads 108 MB, 1.7 ms. On six chat prompts the guesses kept fell by 1 to 6 points and decode rose 20 % (44.5 → 53.6 tokens/s on average).
- [x] **C6.6 Report and documentation.** `docs/results/2026-12-18-cpu-mtp/`; `docs/PLAN.md` §11; this file, `status_extended.md`, the contract (MTP head), `ARCHITECTURE.md`, module READMEs, `README.md`, `docs/GUIDA-CPU.md`.

#### Acceptance criteria

1. With MTP, greedy decoding gives plain decoding's tokens, bit for bit (a test on the real model and on a tiny one).
2. Plain decoding and the forward pass unchanged: `test_golden`, `test_forward` (mean KL 2.129e-04), chat md5 `9a39e093…`, with and without `ATH_NO_AVX512=1`.
3. Decode tokens/s with and without MTP and the acceptance rate reported (`docs/BENCHMARKS.md`).
4. `make test` green with zero warnings, also with `DEBUG=1`; ThreadSanitizer clean on the pool and op tests; `ldd` unchanged.
5. Documentation listed in C6.6 updated.

Result (2026-12-18, report `docs/results/2026-12-18-cpu-mtp/`):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | the same tokens | `test_spec`: on a tiny model with a whole MTP head, greedy and sampled, with and without threads, every path of a step (guess kept, rejected, a pass of three tokens), and answers ending on a stop token followed by a second turn (the same uniform numbers drawn); on Qwen3.5-0.8B 96 tokens of a story, greedy and sampled, over the whole vocabulary and over 32768 ids. `athanor chat`: md5 `9a39e093…` with `--mtp` too; sampled single answers and three-turn conversations (temperature 0.7 and 1.0, token limits that cut answers) the same with and without `--mtp`; the six prompts of the report byte-identical |
| 2 | forward unchanged | `test_golden`, `test_forward` mean KL 2.129e-04; chat md5 `9a39e093…` with and without `ATH_NO_AVX512=1` |
| 3 | measured | chat prompts, greedy: 37.3 → 53.6 tokens/s on average (61.6 on code, 45.5 to 46.9 on prose), guesses kept 51 to 86 %; llama.cpp 34.5, with its MTP 41.8 (1 drafted token) and 40.3 (3, its default); bench tg128 38.0 → 62.5 at depth 0 and 35.2 → 59.6 at 4096 |
| 4 | tests | 24 + 11 + 25 + 1 + 8 + 12 + 5 tests pass, zero warnings, also with `DEBUG=1`; `test_core`, `test_ops` and `test_spec`'s tiny-model tests under ThreadSanitizer: no report; `ldd`: `libm`, `libc` only |
| 5 | documentation | as listed |

Not a criterion, recorded: with `ATH_NO_AVX512=1` speculation gives the same tokens but runs slower than plain decoding (the scalar matmul path is bound by compute, so a pass of two rows costs about two of one).

### Step C5

**Step C5: the last quarter of the prefill** (the `cpu-only` line, `docs/PLAN.md` §11). Started 2026-12-18 on branch `c5-cpu-fusion`, from `c4-cpu-prefill`, at the maintainer's request (all four tasks of the preview). **Done 2026-12-18** (committed locally, not pushed); step C6 followed.

Goal: closer to the CPU's ceiling with the references' bits. At the end of step C4 athanor prefilled at about 70 % of the theoretical ceiling (about 4200 tokens/s at 512 and 4096 tokens: the bf16 rate of about 4.9 TFLOP/s on 8 cores, the recurrence on the multiply units, the head from memory). Profile of 2026-12-18 on an idle machine (`e3c6596`, ms per call): pp512 177 = matmul 125, recurrence 17, head 9, norms 8, elementwise 8, convolution 6, attention 3; pp4096 1459 = matmul 957, recurrence 143, attention 129, norms 86, elementwise 71, convolution 49, rest 14.

#### Tasks

- [x] **C5.1 The matmul at oneDNN's rate in the model.** (a, b) A prompt's matmuls of one input in one run of the pool, the tasks shared out by work, so that a task has several blocks of 64 outputs and the next one's prefetch works: the matmuls of a 512-token prompt 137.7 → 128.8 ms, of a 4096-token one 992 → 979 ms (16 tasks per thread stayed best of 4 to 32). (c) A spinning pool thread yields its core every 64 pauses: with one core busy (`yes > /dev/null`) pure spinning made a 512-token prompt a third slower than sleeping workers (1600 against 2406 tokens/s); with the yield it is as fast as sleeping under load and as fast as spinning on an idle machine, and spinning now starts at 16 tokens (a 128-token prompt +4.5 %). (d) Prompts of 8 to 255 rows: x packed once for all the matmuls of one input and their tiles in one run: the matmuls of a 128-token prompt 37.1 → 35.2 ms. In the model the matmuls now run at about 4.0–4.1 TFLOP/s at 512 tokens and 4.2 at 4096 (machine with a browser open); `gemm_bench --cold` puts cold weights at about 3 % at 512 rows.
- [x] **C5.2 The recurrence in one pass per token.** Token t's update and output and token t + 1's decay and prediction in one pass over the rows (`run_cols`): half the loads and stores, the same operations per element. Alone, the recurrence then runs at about 2.3 TSC cycles per token, row and block of 16 columns on one thread, near the 2 cycles its 4 multiplies need on two units (a scratch program); in the model it took about 50 % more, because the profile's "recurrence" also holds the gates, which ran on the calling thread: `ath_gdn_gates_fast` runs them on the pool with the reference's function. A/B (a machine with a browser using about half a core): recurrence 142 → 120 ms at 4096 tokens, 18.7 → 14.5 ms at 512; one pass alone gave 142 → 135.
- [x] **C5.3 Fused row-wise ops.** Gate, up and SwiGLU in one pass in long bf16 prompts (`ath_matmul_swiglu_fast`: each block's outputs rounded as stored, then SwiGLU, only h written): elementwise 64 → 25 ms at 4096 tokens, the matmuls +25, pp4096 about +2 %. The convolution with the L2 norms of q and k (`ath_conv_l2norm_fast`, one pass per token, the row kept in a buffer): convolution 52 → 68 ms, norms 78 → 33, pp4096 about +2 %. Measured and dropped: the residual addition with the next RMSNorm (no change; the addition was already a fast streaming pass). Not done: attention's output gate (6 layers, a few ms) and the gated RMSNorm (about 18 ms at 4096 tokens; the recurrence's tasks hold half a head, the norm needs a whole one).
- [x] **C5.4 Report and documentation.** `docs/results/2026-12-18-cpu-suite/` (run4, run5, the step's A/B table); `docs/PLAN.md` §11; this file, `status_extended.md`, module READMEs, `README.md`, `docs/GUIDA-CPU.md`.

#### Acceptance criteria

1. Every new path gives its reference's bits, also with `ATH_NO_AVX512=1`.
2. The forward pass gives the same bits as at the end of step C4: `test_golden` and `test_forward` with the same numbers (mean KL 2.129e-04), and `athanor chat -p <635-token prompt> --temp 0 --max-tokens 48` md5 `9a39e093…` after each commit, with and without `ATH_NO_AVX512=1`.
3. Prefill measured with the suite and the profile before and after, each task in an A/B against the previous commit; decode no slower.
4. `make test` green with zero warnings, also with `DEBUG=1`; the pool and op tests clean under ThreadSanitizer; `ldd` unchanged.
5. Documentation listed in C5.4 updated.

Result (2026-12-18; a machine in use, report `docs/results/2026-12-18-cpu-suite/`):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | new paths = reference | `gdn_gates_hand` (the fast gates), `matmul_fast_n_same_bits` (260 rows: one run of blocks; 20 rows: one run of tiles), `matmul_swiglu_same_bits` (new: 3 to 300 rows, packed and not, K odd, partial blocks, both dtypes of x and h), `rows_fast_same_bits` (the convolution with the L2 norms: 3 to 300 tokens, heads of 12 to 128, both dtypes), `pool_runs_every_task_once` with spinning; also with `ATH_NO_AVX512=1` |
| 2 | forward unchanged | `test_golden` and `test_forward` as at the end of C4 (mean KL 2.129e-04); chat md5 `9a39e093…` after every commit, with and without `ATH_NO_AVX512=1` |
| 3 | measured | the A/B table of the report; suite run5: pp128 2196, pp512 2865 (3221 in a check right after), pp4096 3030 tokens/s against vLLM's 2115, 3062, 2610; decode 37.8 and 35.3 against llama.cpp's 36.9 and 35.8 |
| 4 | tests | 24 + 11 + 24 + 1 + 8 + 12 tests pass, zero warnings, also with `DEBUG=1`; `test_core` and `test_ops` under ThreadSanitizer: no report; `ldd`: `libm`, `libc` only |
| 5 | documentation | as listed |

### Step C4

**Step C4: CPU prefill above vLLM** (the `cpu-only` line, `docs/PLAN.md` §11). Started 2026-12-18 on branch `c4-cpu-prefill`, from `c3-cpu-decode`. **Done 2026-12-18** (committed locally, not pushed): above vLLM at 128 and 4096 tokens, within its spread at 512 (run3); the maintainer then chose step C5.

Goal: athanor's CPU prefill faster than vLLM's, the fastest of the engines on this machine, with the references' bits (the maintainer's goal, 2026-12-18; decode comes after). At the end of step C3, in the session of the suite (`docs/results/2026-12-18-cpu-suite/`, run1), athanor prefilled 1934 and 1791 tokens/s at 512 and 4096 tokens against vLLM's 2861 and 2496 and llama.cpp's 1691 and 1366. A per-op profile of the same commit put 35 % of a 512-token prefill and 50 % of a 4096-token one outside the matmuls: the Gated DeltaNet recurrence at about 0.36 TFLOP/s, attention at about 1 TFLOP/s, the convolution, norms and copies; and the matmul packs its weights on every call.

#### Tasks

- [x] **C4.1 The CPU suite.** `tools/dev/cpu_suite.sh` measures athanor, llama.cpp and vLLM one at a time, each for under a minute; `tools/dev/vllm_cpu_bench.py` is step C2's vLLM script with its start-up time. Baseline: `docs/results/2026-12-18-cpu-suite/` (run1).
- [x] **C4.2 A profile per op.** `athanor bench --profile`: the time of each kind of op in the forward pass, for prompts and for decode steps, through the forward pass's hooks.
- [x] **C4.3 The Gated DeltaNet recurrence.** For a prompt, 4 blocks of 16 state columns per task, their chains interleaved, so that the latency of the reference's ordered sums is hidden, on a private contiguous copy of the task's rows; q and k converted once per token in vector code. A/B: the recurrence of a 512-token prompt 54 → 17 ms, of a 4096-token one 429 → 142 ms; prefill +14 % at both.
- [x] **C4.4 Weights packed once.** `ath_model_prepare` (a new, optional member of the contract) packs the bf16 matmul weights and the output head into the layout of the tiles path, used by prompts and decode, instead of packing them on every call, and releases the checkpoint's pages of them (peak RSS of `athanor chat` 2.0 GB, 1.8 before). A/B: pp128 +30 %, pp512 +7 %, pp4096 +5 %; decode +11 % at 0 tokens of context (34.2 → 38.0 tokens/s) and +6 % at 4096, the panels read as one stream.
- [x] **C4.5 The matmul kernel.** Measured, kernel unchanged: on one core the tile kernel runs about 1.8 VDPBF16PS per cycle (about 610 GFLOP/s), near the 2 per cycle the CPU issues, and two other tile shapes (2 panels × 8 rows, the broadcast inside the instruction) were no faster in a microbenchmark; on 8 cores the prompt's tiles run at about 4 TFLOP/s, with the clock at about 4.75 GHz. A first microbenchmark seemed to show twice that rate: the compiler had removed one of two kernel calls whose outputs it saw overwritten. What changed instead: `ath_matmul_fast_n` packs x once for the matmuls of one input in a bf16 prompt (pp512 about −1 %).
- [x] **C4.6 The convolution by tokens.** A prompt's convolution in tasks of tokens over whole rows instead of tasks of 16 channels over every token; the copies of q, k, v (and of the query and gate of attention) on the pool. A/B at 4096 tokens: convolution 90 → 54 ms, the rest 62 → 56 ms; at 512, 12 → 8 ms together.
- [x] **C4.7 Faster row-wise ops and fewer copies.** Planned: norms, SwiGLU and adds fused into their neighbours where that saves a pass over memory. Done: the statistic of the three norms 16 rows at a time, one row per lane (a row's chain of additions alone took about 5 cycles per element); norms at 4096 tokens 100 → 76 ms, at 512 9.8 → 5.9 ms. Gated DeltaNet's q, k and v computed apart (three row ranges of `qkv_proj`, three convolutions on their parts of the conv state), so the 2.2 GB of copies of a 4096-token prompt are gone: the profile's rest 56 → 14 ms. Not done: the fusions of adds into norms and of SwiGLU into the down projection's packing (each a pass over memory, estimated at 1 to 2 %), and the copy of attention's query and gate (about 10 ms at 4096 tokens). Feeding a 4096-token prompt in pieces of 512 to 2048 tokens, which keeps a layer's tensors in L3, gave the same total.
- [x] **C4.8 Prompt attention.** A cycle count per pass showed the weighted values at 70 % of a prompt's attention: each of 16 queries read the chunk's values from L2 on its own. They now run 4 queries × 64 dimensions per block of registers over the keys all 4 see, then the causal diagonal per query, each query's keys still in order. At 4096 tokens attention 417 → 250 ms.
- [x] **C4.10 The GEMM against vLLM's.** `tools/dev/gemm_bench.c` (`make gemm-bench`) and `tools/dev/gemm_bench_vllm.py` time the bf16 matmul alone on the model's shapes, athanor's against vLLM's oneDNN (`onednn_mm`). oneDNN ran at 4.6–4.8 TFLOP/s on 8 cores against athanor's 3.5–3.95, and 0.64 against 0.57 on one core. `ONEDNN_VERBOSE` showed its kernel (`brg_matmul:avx512_core_bf16`, weights in panels of 64 outputs, x read in place); athanor's prompts of 256 rows or more now run blocks of 6 rows × 64 outputs the same way (one core 0.63 TFLOP/s; same bits), and the pool's workers wait busy between a long prompt's runs (`ath_pool_spin`) on a path without the mutex. A/B: pp512 +8 %, pp4096 +8.5 %, pp128 and decode unchanged.
- [x] **C4.11 Attention in the order of the bf16 dot product** (invariant 6, the maintainer's decision of 2026-12-18). With bf16 q, k and v the reference sums a score in pairs of dimensions (`ops_dot_pairs`) and the weighted values in pairs of keys counted from key 0, with each e rounded to bf16 (`ops_dp_pair`); the maximum, exp and the sum of e stay fp32 in order of keys. The prompt and decode paths run VDPBF16PS with the reference's bits; the pairs are fixed by the keys' positions, so prompt and decode still agree bit for bit. Reason: the prompt's attention runs at twice the rate (A/B at 4096 tokens: attention 249 → 130 ms, pp4096 +6 %; decode at 4096 tokens 1.58 → 1.40 ms per token). Mean KL against the fp32 reference over 119 positions: 1.907e-04 before, 2.129e-04 after (bf16 reference implementation 5.005e-04). Golden attention records against the reference implementation, which rounds scores and probabilities to bf16: largest error 9.82e-02 → 9.35e-02 (prompt) and 3.51e-02 → 3.24e-02 (decode), within the tolerance of 0.2. The greedy chat on the 635-token prompt changes from md5 `36b52865…` to `9a39e093…`, the same with and without `ATH_NO_AVX512=1`. The bf16 dot product's emulation moved from `matmul.c` to `simd.{h,c}`.
- [ ] **C4.12 Chunked Gated DeltaNet** (approved by the maintainer on 2026-12-18; not done, by estimate; dropped from the step when the maintainer chose step C5, still an open question). The chunked form does about 1.6 times the recurrence's work (about 206 against 154 GFLOP at 4096 tokens), and its products involve the fp32 state, so they run at the fp32 rate (about 2.4 TFLOP/s on 8 cores at 4.75 GHz): at least 86 ms at 4096 tokens even at full rate, 120 to 140 ms in practice, against the recurrence's 140 ms (about 1.1 TFLOP/s). It would also end the property that a prompt fed whole, in pieces or token by token gives the same bits. The recurrence's inner loop compiles cleanly (per row of 4 blocks, 8 multiplies and 8 stores of 64 bytes); its limit is likely the stores. Open question for the maintainer.
- [x] **C4.9 Report and documentation.** `docs/results/2026-12-18-cpu-suite/` (run1 to run3, the GEMM comparison); the reports in Italian under `docs/report-cpu/` (untracked). The suite at the end of the step; `docs/PLAN.md` §11; this file, `status_extended.md`, module READMEs, `README.md`, `docs/GUIDA-CPU.md`.

#### Acceptance criteria

1. Every new path gives its reference's bits (tests on the model's shapes and on edge cases), also with `ATH_NO_AVX512=1`.
2. The forward pass gives the same bits as at the end of step C3 (`test_golden` and `test_forward` with the same numbers, mean KL 1.907e-04, and `athanor chat -p <635-token prompt> --temp 0 --max-tokens 48` md5 `36b52865…`, with and without `ATH_NO_AVX512=1`) until the numerics changes the maintainer approved on 2026-12-18 (C4.11, and C4.12 if done), which follow invariant 6: reason, golden tests, KL before and after, and the same bits with and without `ATH_NO_AVX512=1`.
3. Prefill at 128, 512 and 4096 tokens measured with the suite against vLLM and llama.cpp in one session; the goal is above vLLM at 512 and 4096 tokens.
4. Decode no slower than at the end of step C3, measured in the same session.
5. `make test` green with zero warnings, also with `DEBUG=1`; the pool and op tests clean under ThreadSanitizer; `ldd` unchanged.
6. Documentation listed in C4.9 updated.

State on 2026-12-18 (run2 of the suite, a loaded machine; report `docs/results/2026-12-18-cpu-suite/`), tokens/s:

| Test | end of C3 (run1) | now (run2) | llama.cpp (run2) | vLLM (run2) |
| --- | --- | --- | --- | --- |
| pp128 | 1396 | 2210 | 1499 | 2085 |
| pp512 | 1934 | 2632 | 1818 | 2947 |
| pp4096 | 1791 | 2272 | 1505 | 2388 |
| tg64@d0 | 34.3 | 34.8 (38.2 in a profile run right after) | 37.5 | 32.0 |
| tg64@d4096 | 31.3 | 34.8 | 35.7 | 31.3 |

Run3 (2026-12-18 18:39, after C4.10 and C4.11, a quieter machine): pp128 2159, pp512 3003, pp4096 2904 tokens/s against vLLM's 2113, 3078, 2617 and llama.cpp's 1574, 1772, 1568; decode 38.3 and 35.8 against llama.cpp's 37.9 and 35.9 (7 threads). Criterion 3 is met at 128 and 4096 tokens; at 512 athanor is 2.4 % below vLLM, within the ±5 % vLLM's own numbers vary between sessions.

Criteria 1, 2, 4 and 5 hold after every commit. Criterion 3 is not met: athanor passes vLLM at 128 tokens and stays 4 to 11 % below it at 512 and 4096 tokens. At 512 tokens most of the gap is the matmul (about 70 % of the prefill, at about 82 % of the CPU's bf16 rate on 8 cores); at 4096, attention (251 ms) and the recurrence (140 ms) keep the references' fp32 order. The two changes left that the maintainer named for after the step, attention with VDPBF16PS and a chunked Gated DeltaNet, change the numerics (invariant 6).

### Step C3

**Step C3: CPU decode at llama.cpp's speed** (the `cpu-only` line, `docs/PLAN.md` §11). Started and **done 2026-12-17** on branch `c3-cpu-decode`, from `c2-cpu-bench` (committed locally, not pushed); step C4 followed.

Goal: after step C2's prefill, the decode. At the end of C2 athanor decoded 32.4 tokens/s after a short prompt and 17.1 after 8192 tokens, against llama.cpp's 35.2 and 31.0 (report of C2). A profile showed why: at 8192 tokens of context attention took 27 ms per token, through the reference's function one score at a time; at a short context the matmuls took 27.8 of 29.3 ms. Report: `docs/results/2026-12-17-c3-cpu-decode/`.

#### Tasks

- [x] **C3.1 Decode attention with 16 keys per register.** `src/ops/attn.c`: below 16 queries each (query, head) pair runs with 16 keys in the lanes of a register; each lane accumulates one score in order of i from 16 key rows transposed in registers (`ops_transpose16`, moved to `simd.h`); the softmax and the weighted values run key by key in `attend()`'s order.
- [x] **C3.2 Decode attention in three runs.** The same path split so that a KV head's keys and values are read once for the 4 query heads of its group: scores in tasks of 256 keys of a KV head, the softmax per (query, head), the weighted values in tasks of a KV head and 16 dimensions.
- [x] **C3.3 `ath_matmul_fast_n`.** `src/ops/matmul.c`: the matmuls that read the same activations (q, k, v; qkv, z, a, b; gate, up) run in one run of the pool in a decode step. `src/models/qwen35/forward.c` calls it.
- [x] **C3.4 16 matmul tasks per thread** instead of 4: a run ends more evenly.
- [x] **C3.5 Report and documentation.** `docs/results/2026-12-17-c3-cpu-decode/`; `docs/PLAN.md` §11; this file, `status_extended.md`, module READMEs, `README.md`, `docs/GUIDA-CPU.md`.

#### Acceptance criteria

1. Every new path gives its reference's bits: the keys path of attention on decode shapes (one query, a few queries, the first token, a partial tile of keys, the model's head sizes), `ath_matmul_fast_n` for each of its matmuls.
2. The forward pass gives the same bits as at the end of step C2: the golden and forward tests with the same numbers, a greedy generation the same bytes, also with `ATH_NO_AVX512=1`.
3. Decode measured against llama.cpp in one session, from a short context to 8192 tokens (report).
4. `make test` green with zero warnings, also with `DEBUG=1`; the pool and op tests clean under ThreadSanitizer; `ldd` unchanged.
5. Documentation listed in C3.5 updated.

Result (2026-12-17, Qwen3.5-0.8B, the machine of step C2, 8 threads):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | new paths = reference | `attn_fast_same_bits` with 5 more shapes (T 1, 3 and 7; S from 1 to 1000; d 16 to 256; 1 to 4 query heads per KV head); `matmul_fast_n_same_bits` (1, 3, 7 and 20 rows, 4 weights of heights 16 to 300, one not a multiple of 16, bf16 and f32 x; argument checks). Also with `ATH_NO_AVX512=1` |
| 2 | forward unchanged | `test_golden` and `test_forward` as at the end of C2 (mean KL 1.907e-04); `athanor chat -p <635-token prompt> --temp 0 --max-tokens 48` gives md5 `36b52865…` after each commit, with and without `ATH_NO_AVX512=1` |
| 3 | decode | 35.7, 35.3, 34.5, 32.0 tokens/s at 0, 512, 2048, 8192 tokens of context, against llama.cpp's 35.4, 35.1, 33.9, 31.4 with 8 threads and 37.5, 37.4, 36.8, 33.8 with 7 (its best) |
| 4 | tests | 24 + 11 + 22 + 1 + 7 + 12 tests pass, zero warnings, also with ASan/UBSan; `test_core` and `test_ops` under ThreadSanitizer: no report; `ldd`: `libm`, `libc` only |
| 5 | documentation | as listed |

Speed (report, tokens/s):

| Test | end of C2 | end of C3 | llama.cpp, 8 threads | llama.cpp, best |
| --- | --- | --- | --- | --- |
| tg128@d0 | 32.4 | 35.7 | 35.4 | 37.5 |
| tg128@d2048 | 26.7 | 34.5 | 33.9 | 36.8 |
| tg128@d8192 | 17.1 | 32.0 | 31.4 | 33.8 |
| pp512 | 1821.6 | 2031.4 | | 1910.4 |
| pp8192 | 1480.4 | 1533.4 | | 1345.2 |

Possible later work (not scheduled; step C4 took up the short prompts):

- **Decode matmul bandwidth.** About 27 ms of a 28 ms decode step read 1.5 GB at about 56 GB/s; the lm_head alone reaches 62 GB/s and the machine 62.7. llama.cpp with 7 threads is 5 % faster. The smaller matrices lose at the start and end of each run, and the memory is idle while the serial ops between runs execute (about 1.2 ms per token).
- **Short prompts.** At 128 tokens athanor prefills 6 % slower than llama.cpp in this session: the packing of the weights per call (`docs/proposals/cpu-matmul-avx512.md`, decision 1).
- **Larger models**, which on this line need a GGUF reader and quantized formats.

### Step C2

**Step C2: CPU prefill at llama.cpp's speed** (the `cpu-only` line, `docs/PLAN.md` §11). Started 2026-12-16 on branch `c2-cpu-bench`, from `c1-cpu-prefill`. **Done 2026-12-17** (committed locally, not pushed); step C3 followed.

Goal: measure athanor against llama.cpp, ollama and vLLM on the CPU with the same model, then bring athanor's CPU prefill to llama.cpp's speed (the maintainer's goal, 2026-12-17). At the end of step C1 athanor prefilled 40.6 tokens/s at 8192 tokens against llama.cpp's 1176; decode was closer (30.4 against 36.7 tokens/s). Report: `docs/results/2026-12-17-c2-cpu-compare/`.

#### Tasks

- [x] **C2.1 `athanor bench` on the CPU.** `tools/bench.c`: `ppN` and `tgN@dD` as llama-bench names them, pseudo-random ids, warm-up and measured runs, the median with min and max, and the JSON report of `docs/BENCHMARKS.md`. A tg test runs its depth prompt once and starts every run from a copy of the state. The Makefile writes the commit into `build/gen/version.h`; `make test` runs the command once as a smoke test.
- [x] **C2.2 The comparison.** llama.cpp `5220a2d` built without CUDA, ollama 0.34.2 on an instance of its own without GPU, vLLM 0.35.0 from its CPU wheel; scripts and raw outputs in the report. ollama turned out to run llama.cpp's `llama-server` for this model, so llama.cpp stands for it. The maintainer stopped the full run once the prefill gap was clear and chose to work on prefill first.
- [x] **C2.3 AVX-512 tiles for matmul, attention and Gated DeltaNet.** Vector paths with the references' bits: each lane is one chain in the reference's order, a rounded product then a rounded sum. Matmul in tiles of 16 rows × 16 outputs, attention in blocks of 16 queries with score tiles of 16 keys, Gated DeltaNet in blocks of 16 state columns over every token. `ath_matmul_fast` and `ath_attn_fast` take a scratch arena for their packing; `ATH_NO_AVX512=1` turns the vector paths off.
- [x] **C2.4 The row-wise ops on the pool.** `src/ops/par.c`: `ops_par_rows` runs an op's rows in ranges on the pool. `ath_rmsnorm_fast`, `ath_rmsnorm_gated_fast`, `ath_l2norm_fast`, `ath_rope_fast`, `ath_swiglu_fast`, `ath_sigmoid_mul_fast`, `ath_add_fast` split rows or elements, `ath_conv_fast` channels; each runs its reference's function.
- [x] **C2.5 Matmul tiles: row registers, vector stores, L2 groups.** A register holds 16 consecutive outputs of one row, stored with one instruction (rounded to bf16 in vector code); the weights are packed once per call, by 16 × 16 transposes in registers; a task runs a group of tiles of x that fits in L2 against a range of panels.
- [x] **C2.6 `ops_expf`; exp, norms and the convolution on AVX-512; attention keeps its scores.** `src/ops/simd.{h,c}`: `ops_expf` is glibc's `expf` algorithm (table, polynomial, special cases, the fused multiply-adds of its FMA build), equal to this machine's libm on all 2^32 inputs, and `ops_expf16` its 16-lane version; the references use it instead of libm's. The fast versions of SwiGLU, sigmoid_mul, add, the three norms and the convolution run 16 elements per register. Attention stores each block's scaled scores per thread (`ath_pool_self`, the index of the running thread) instead of computing them twice, and takes exp on 16 lanes.
- [x] **C2.7 The bf16 × bf16 matmul in the order of the bf16 dot product** (invariant 6, the maintainer's decision of 2026-12-17). The reference sums a bf16 × bf16 dot product as VDPBF16PS does: pairs of k in order, the odd term first, the exact product added with one rounding per step, values below 2^-126 flushed to zero. `dp_step` emulates one step in C; prefill runs tiles of VDPBF16PS, decode a GEMV over blocks of 16 weight rows transposed in registers, with the next block prefetched into L2 in order. The other dtype combinations (the f32 forward pass, the tests) keep the order of k.
- [x] **C2.8 Report and documentation.** `docs/results/2026-12-17-c2-cpu-compare/`; `docs/PLAN.md` §11; this file, `status_extended.md`, module READMEs, `README.md`, `docs/GUIDA-CPU.md`.

#### Acceptance criteria

1. `athanor bench` reports as `docs/BENCHMARKS.md` asks: hardware, software with the commit, model files, workload, method and every measured run.
2. Every fast path gives the bits of its reference: every dtype combination, with and without a pool and a scratch arena, on AVX-512 and with `ATH_NO_AVX512=1`.
3. C2.3 to C2.6 do not change the forward pass: the golden and forward tests give the same numbers, and a greedy generation the same bytes.
4. `ops_expf` gives libm's bits on all 2^32 inputs on the development machine, `ops_expf16` gives `ops_expf`'s, and `dp_step` gives VDPBF16PS's on random and boundary cases.
5. C2.7 follows invariant 6: the reason stated, the golden tests green, the KL against the fp32 reference reported before and after.
6. Prefill at llama.cpp's speed: athanor and llama.cpp measured in one session, from 128 to 8192 tokens (report).
7. `make test` green with zero warnings, also with `DEBUG=1`; the pool and op tests clean under ThreadSanitizer; `ldd build/athanor` shows no new library.
8. Documentation listed in C2.8 updated.

Result (2026-12-17, Qwen3.5-0.8B, gcc 15.2, glibc 2.43, Ryzen 7 9800X3D with SMT off, 8 threads):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | bench report | `final/athanor.json` and `raw/athanor.json` in the report |
| 2 | fast = reference | `matmul_fast_same_bits` (13 shapes, odd K, partial tiles and blocks, 8 dtype combinations × 4 pool and scratch variants), `attn_fast_same_bits` (10 shapes, the model's head sizes), `gdn_fast_same_bits` (6 shapes), `rows_fast_same_bits` (8 ops, bf16 and f32, below and above the threading threshold, an add in place, a convolution from a state); also with `ATH_NO_AVX512=1`. `test_golden` checks the matmul records through both fast paths |
| 3 | forward unchanged until C2.6 | after each of C2.3 to C2.6, `test_golden` and `test_forward` passed with the numbers of step C1 (mean KL 3.018e-04), and `athanor chat -p <635-token prompt> --temp 0 --max-tokens 48` printed the same bytes as step C1 (md5 `9a39e093…`), also with `ATH_NO_AVX512=1` |
| 4 | exp and dot product | all 2^32 inputs: `ops_expf` = libm `expf`, `ops_expf16` = `ops_expf`, also with C's `fma()` in place of the hardware's (0 differences; a scratch program). 192 million lanes of random, subnormal and 2^-126-boundary cases: `dp_step` = VDPBF16PS (0 differences). `expf_same_bits` keeps the special cases and a sample in the suite |
| 5 | invariant 6 | reason: the bf16 dot product runs at twice the fp32 rate (one core: 613 against 280 GFLOP/s, measured with the tile kernel). Golden tests green. Mean KL against the fp32 reference over 119 positions: 3.018e-04 before, 1.907e-04 after (bf16 reference implementation 5.005e-04) |
| 6 | prefill | final session: pp128 1497 against 1493, pp512 1822 against 1706, pp2048 1864 against 1582, pp8192 1480 against 1257 tokens/s (athanor against llama.cpp's best setting) |
| 7 | tests | 24 + 11 + 21 + 1 + 7 + 12 tests pass, zero warnings, also with ASan/UBSan; `test_core` and `test_ops` under ThreadSanitizer: no report; `ldd`: `libm`, `libc` only |
| 8 | documentation | as listed |

Speed (report `docs/results/2026-12-17-c2-cpu-compare/`, tokens/s, median of 5 runs):

| Test | end of C1 | end of C2 | llama.cpp, same session as C2 |
| --- | --- | --- | --- |
| pp128 | 62.4 | 1496.6 | 1493.1 |
| pp512 | 62.9 | 1821.6 | 1706.1 |
| pp2048 | 57.6 | 1864.0 | 1582.4 |
| pp8192 | 40.6 | 1480.4 | 1257.3 |
| tg128@d0 | 30.4 | 32.4 | 35.2 |
| tg128@d2048 | 24.8 | 26.7 | 34.1 |
| tg128@d8192 | 16.4 | 17.1 | 31.0 |

Where the time of an 8192-token prefill went after C2.6, measured with a temporary timer around each op (not committed; about 8 s then): matmul 4.7, attention 1.7, Gated DeltaNet 0.85, convolution 0.25, the rest 0.6 s. C2.7 halved the matmul's share.

Possible later work (not scheduled; step C3 took up decode attention and decode overheads):

- **Decode attention.** A decode step runs attention through the reference's function, one chain per score. At 8192 tokens of context decode runs at 17 tokens/s against llama.cpp's 31. A vector path with 16 keys in the lanes of a register keeps the bits.
- **Decode overheads.** A decode step wakes the pool for every op (about 20 per layer). Fewer, larger runs, or ops fused per layer, would cut that.
- **Short prompts.** At 128 tokens the packing of the weights per call costs as much as the products; packing the weights once at load would remove it, at the price of a second copy of the weights (`docs/proposals/cpu-matmul-avx512.md`, decision 1).
- **vLLM.** Its CPU prefill was faster than llama.cpp's at 512 and 2048 tokens (one check, report); it was not measured against the end of the step.

### Step C1

**Step C1: CPU prefill on every core** (the `cpu-only` line, `docs/PLAN.md` §11). Started 2026-12-16 on branch `c1-cpu-prefill`, from `cpu-only`. **Done 2026-12-16** (committed locally, not pushed: `cpu-only` has no remote branch; merge into `cpu-only` at the maintainer's request); step C2 followed.

Goal: the prefill of a long prompt uses every core, with the same bits as before. Measured before the step (log, 2026-12-16): on a 1298-token prompt about two thirds of the time at 8 threads ran on one thread. Only the matmuls used the pool. Attention (`ath_attn_ref`, whose cost grows with the square of the prompt) and the Gated DeltaNet recurrence (`ath_gdn_ref`) ran on the calling thread.

#### Tasks

- [x] **C1.1 The pool hands out tasks from a shared counter.** `src/core/threads.c`: every thread, the caller included, takes the next task from an atomic counter until none is left. It replaces the static assignment of task 4.7, where thread i ran tasks i, i + n, … A core slowed by other work now holds a run up by one task at most.
- [x] **C1.2 `ath_attn_fast`.** `src/ops/attn.c`: the (query, head) pairs are independent. A task is one head over 16 queries, and tasks go out from the last block of queries (the costliest under the causal mask) to the first. The reference computes each pair with the same function, `attend()`.
- [x] **C1.3 `ath_gdn_fast`.** `src/ops/gdn.c`: one task per value head, its tokens in order on one thread. The reference now runs head by head with the same function, `run_head()`.
- [x] **C1.4 The forward pass on the fast paths; matmul tasks.** `src/models/qwen35/forward.c` calls `ath_attn_fast` and `ath_gdn_fast` on the caller's pool. `ath_matmul_fast` splits into 4 tasks per thread instead of 1, so that a slowed core runs fewer of them.
- [x] **C1.5 Tests and documentation.** `attn_fast_same_bits` and `gdn_fast_same_bits` in `tests/test_ops.c`; `docs/PLAN.md` §10 and §11, module READMEs, `README.md`, `docs/GUIDA-CPU.md`, this file and `status_extended.md`.

#### Acceptance criteria

1. `ath_attn_fast` and `ath_gdn_fast` give the same bits as their references, without a pool and with threads: bf16 and f32, prompts, prompts after a cache, single tokens, grouped heads.
2. The restructured references give the same bits as before the step.
3. The forward pass gives the same bits as before: the golden and forward tests unchanged, and a greedy generation identical.
4. Prefill of a 1298-token prompt and decode measured before and after, on the same machine in the same session (for the record, `docs/PLAN.md` §11).
5. `make test` green with zero warnings, also with `DEBUG=1`; the pool and op tests clean under ThreadSanitizer; `ldd build/athanor` shows no new library.
6. Documentation listed in C1.5 updated.

Result (2026-12-16, Qwen3.5-0.8B, gcc 15.2, glibc 2.43, Ryzen 7 9800X3D with SMT off, 8 threads unless stated):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | fast = reference | `attn_fast_same_bits`: 6 shapes × 4 dtype combinations, without a pool and with 3 threads. The shapes are one query, a query after 8 cached keys, prompts with a partial block, prompts after 13 and 384 cached keys, and 1 to 4 query heads per KV head; the larger ones pass the threading threshold. `gdn_fast_same_bits`: 5 shapes × 2 dtypes from a random state, outputs and final state. Argument checks as in the references |
| 2 | references unchanged | A scratch program linked the references of `cpu-only` next to the new ones. Attention on the 0.8B's shapes (100 queries after 60 cached keys, 8 query heads, 2 KV heads, dim 256) and Gated DeltaNet (50 tokens, 16 heads, 128 × 128, random state), in bf16 and f32: 6 comparisons, 0 different |
| 3 | forward unchanged | `test_golden` and `test_forward` pass with the same numbers. `athanor chat -p <635-token prompt> --temp 0 --max-tokens 48` prints the same bytes as `cpu-only` (same md5) |
| 4 | speed | table below |
| 5 | tests | 24 + 11 + 19 + 1 + 7 + 12 tests pass in release (about 18 s) and with ASan/UBSan (about 4 min). `test_core` and `test_ops` built with `-fsanitize=thread`: no report. `ldd build/athanor`: `libm`, `libc` only |
| 6 | documentation | as listed |

Speed, for the record (no performance claim; single runs, alternating the binaries of `cpu-only` and C1; `athanor chat -p … --temp 0 --stats`):

| Workload | `cpu-only` | C1 |
| --- | --- | --- |
| prefill, 1298 tokens, 2 / 4 / 8 threads | 78.3 / 52.5 / 40.1 s | 72.2 / 38.5 / 21.6 s |
| serial part, fitted as t = s + p / n on 2 and 4 threads | about 27 s | about 5 s |
| prefill, 635 tokens | 16.2 s | 10.2 s |
| decode, 128 tokens after a short prompt | 24.9 tokens/s | 31.3 tokens/s |
| the same two with one core busy (`yes > /dev/null`) | 18.8 s, 21.0 tokens/s | 11.5 s, 29.9 tokens/s |

With one matmul task per thread (C1.1 to C1.3 only), one busy core gave 13.2 s and 24.4 tokens/s. The four tasks per thread of C1.4 are what keep decode at speed then.

Possible later work (not scheduled; step C2 took up the first two):

- **The remaining serial part**, about 5 s of the 21.6 s: norms, RoPE, the convolution, the elementwise ops and the copies still run on the calling thread. Most are independent per token (the convolution per channel), so they could split by rows with the same bits.
- **Faster kernels per core.** The attention reference computes each score twice, and every dot product is one chain of additions. Keeping the scores of a task, and several keys at a time as independent chains (as in `ath_matmul_fast`), would keep the bits. The parallel part is about 135 s of single-thread work (fitted), most of it matmuls (`docs/proposals/cpu-matmul-avx512.md`).
- **SMT.** The machine runs with SMT off; whether 16 threads on 8 cores help was not measured.

### Step 5

**Step 5: tokenizer, sampling, CPU chat** (see `docs/PLAN.md` §4, gate amended by CHANGE-001). Started 2026-11-24 on branch `step5-tokenizer-chat`. **Done 2026-11-24** (pushed, to be merged into `main`); step 6 is next. On the `cpu-only` line step C1 followed (2026-12-16).

Goal: text in and out of the model on the CPU. A byte-level BPE tokenizer that gives the reference tokenizer's ids, the family's chat template (with tool definitions and the thinking switch) rendered byte for byte as the reference renders it, a parser that turns the model's output into text, thinking and tool calls, sampling, and a first `athanor chat` on the CPU forward pass of step 4.

#### Tasks

- [x] **5.1 Text golden data.** `tests/golden/text.py`: with the pinned reference (transformers 5.24.0, tokenizers 0.23.3), the token ids and decoded text of a corpus (hand-written cases in many languages, emoji, code, white space, contractions, added tokens; repository files; every Unicode code point in five contexts; every canonical decomposition with shuffled marks), conversations rendered by the checkpoint's chat template with and without tools and thinking (and the ones it rejects), and a greedy chat generation of the fp32 reference with its top-2 margins and the bf16 noise. `make golden` runs it.
- [x] **5.2 Unicode.** `tools/dev/gen_unicode.py` generates `src/text/unicode_tables.h` (committed): character classes (letter, mark, number, white space) and NFC data. `src/text/unicode.c`: UTF-8, classes, NFC.
- [x] **5.3 `src/text/bpe.c`.** Byte-level BPE from `tokenizer.json`: added tokens, NFC, the family's pre-tokenization, merges by rank; decoding. The loader refuses any tokenizer feature it does not implement and checks that the file's split regex is the one the family implements.
- [x] **5.4 Contract.** `model.h`: `ath_tool_def`, `ath_tool_call`, `ath_msg`, `ATH_CHAT_*`, `ath_out_event`, `ath_parse_state`; the family members `pretokenize_regex`, `pretokenize`, `chat`, `parse`; `ath_model_tokenizer`, `ath_model_chat`, `ath_model_parse` (`src/model/text.c`) and `ath_state_copy`. Core helpers: `ath_buf` (`src/core/buf.c`), a JSON writer with Python's `json.dumps` formatting (`src/core/json.c`), `ath_rng` (`src/core/rng.c`).
- [x] **5.5 `src/models/qwen35/text.c`.** The pre-tokenization regex by hand, the chat template by hand (tools, thinking, tool calls and results, history), the incremental output parser (thinking, tool calls with arguments typed by the tool's schema).
- [x] **5.6 `src/ops/sample.c`.** `ath_sample_ref`: greedy, temperature, top-k, top-p, min-p; the uniform number comes from the caller's generator.
- [x] **5.7 `athanor chat`.** `tools/chat.c`: one prompt (`-p`) or a conversation on stdin, thinking on request, tool definitions from a file (calls shown, never run; `/tool` answers one), state reused across turns.
- [x] **5.8 `tests/test_text.c`.** Unicode, NFC, the JSON writer, pre-tokenization, parser fixtures (whole, split at every byte, byte by byte), template errors, sampling; against the golden data: the corpus, the templates, the greedy generation.
- [x] **5.9 Documentation.** Contract docs, the chat template and tokenizer in `docs/contract/qwen35-0.8b.md`, module READMEs, `tests/README.md`, `tests/golden/README.md`, `docs/program/PROGRAM.md`, this file and `status_extended.md`.

#### Acceptance criteria

1. Exact round trip on a corpus against the reference tokenizer: the same token ids for every text, and the same text decoded from them.
2. Rendered prompts byte-identical to the reference chat template for a fixture set with and without tools, thinking on and off; where the template raises an error, `chat` fails (CHANGE-001).
3. Parser fixtures pass: thinking, several tool calls in one turn, typed arguments, malformed and truncated markup, every fixture also split at every byte and fed byte by byte (CHANGE-001).
4. A first chat, slow and correct: `athanor chat` answers on the CPU; athanor's greedy generation (bf16) on a fixed chat prompt equals the fp32 reference's at every step whose top-2 margin is above the bf16 noise.
5. Pipelines and tools reach tokenizer, template and parser only through the contract; no model names in `src/` outside `src/models/`.
6. `make test` green with zero warnings, also with `DEBUG=1`; `ldd build/athanor` shows no new library.
7. Documentation listed in 5.9 updated.

Result (2026-11-24, Qwen3.5-0.8B revision `2fc0636`, transformers 5.24.0, tokenizers 0.23.3, Python 3.14.4, gcc 15.2, glibc 2.43):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | tokenizer | 188 texts, 28.9 MB, 28,185,794 tokens: every id identical to the reference's, every decoded text identical (`golden_tokenizer_corpus`). It includes every code point but the surrogates in five contexts and every canonical decomposition with shuffled marks. Load 0.06 s, encode 0.6 s for the whole corpus |
| 2 | templates | 17 conversations byte-identical (system or not, multi-turn, thinking in content or apart, tools with and without system, a round trip with two calls and two results, typed arguments including nested objects, floats and nulls, tool responses as user messages, trimming, Unicode), and their token ids identical; the 3 conversations the template rejects fail with `ATH_ERR_INVALID_ARG` (`golden_chat_template`) |
| 3 | parser | 17 fixtures, each whole, split at every byte and byte by byte, give the same events (`parse_fixtures`) |
| 4 | chat | `athanor chat -p "What is the capital of Italy? Answer in one sentence." --temp 0` answers "The capital of Italy is Rome." in 0.9 s. Greedy: 27 of the 32 tokens of the fixed prompt are above the bf16 noise (0.19) and all equal the fp32 reference's; after step 27 (margin 0.01) the comparison stops, and the 32 tokens are still the reference's (`golden_chat_generate`). Multi-turn and tool calls checked by hand (log) |
| 5 | contract | `tools/chat.c` and `tests/test_text.c` include no family header; `grep -rni qwen src tools --include=*.[ch]` outside `src/models/` finds nothing |
| 6 | `make test`, zero warnings, also `DEBUG=1` | 24 + 11 + 17 + 1 + 7 + 12 tests pass in release (about 17 s) and with ASan/UBSan; `ldd build/athanor`: `libm`, `libc` only |
| 7 | documentation | `docs/ARCHITECTURE.md`; `docs/contract/qwen35-0.8b.md` (Tokenizer, Chat template, Output markup); READMEs of `src/core`, `src/text`, `src/ops`, `src/model`, `src/models/qwen35`, `tools`, `tests`, `tests/golden`; `docs/program/PROGRAM.md` rows 5, 6, 6b; README; this file and `status_extended.md` |

Speed, for the record (no performance claim; Ryzen 7 9800X3D, 8 threads, bf16 activations): the prompt runs at about 40 to 45 tokens per second and the answer decodes at about 22 to 25 tokens per second, sampling and parsing included.

### Step 4

**Step 4: CPU forward** (see `docs/PLAN.md` §4). Started 2026-11-24 on branch `step4-cpu-forward`. **Done 2026-11-24** (pushed, to be merged into `main`); step 5 is next. Task 4.7 was added after the step closed, at the maintainer's request, and task 4.8 applies the specification change CHANGE-001 (log, 2026-11-24). Merged into `main` (fast-forward) on 2026-11-24, at the maintainer's request.

Goal: the whole Qwen3.5-0.8B forward pass on the CPU, composed from the step 3 ops, with the per-sequence state (KV cache, conv and recurrent state) that prefill and decode need, reached by pipelines only through the contract; and evidence on fixed prompts that its logits are as close to the exact model as the reference implementation's.

#### Tasks

- [x] **4.1 End-to-end metric.** Settle the open question (below): KL against an fp32 run of the reference, gated on the bf16 reference's own KL; greedy agreement; the residual stream per layer as a diagnostic; an fp32 forward of athanor against the fp32 reference, tight.
- [x] **4.2 Contract.** `src/model/model.h`: state kinds and specs (`ath_state_spec`, listed by the model), `ath_state` (one sequence: activation dtype, capacity, tokens so far, one buffer per spec), `ath_batch`, `ath_hooks` with `on_residual`, and `forward` in `ath_family`. `src/model/state.c`: `ath_state_init`, `ath_state_reset`, `ath_state_bytes`, `ath_model_forward` (argument checks, positions, scratch memory, `n_past`).
- [x] **4.3 `src/models/qwen35/forward.c`.** Embedding, Gated DeltaNet and attention mixers, MLP, final norm and fp32 logits (every token or the last), composed from the step 3 ops in the order of the contract; state specs declared at load; activations in the state's dtype (bf16 as the reference, or f32); MoE layers rejected until step 12.
- [x] **4.4 `tests/golden/dump.py`, forward records.** Two fixed prompts (the op prompt and a chat-formatted one), each followed by 8 greedy decode steps of the bf16 reference; the same tokens through the reference loaded in fp32; per position, the residual stream entering every layer and the final norm, and the logits, of both runs.
- [x] **4.5 `tests/test_forward.c`.** On a tiny random checkpoint (builder shared with `test_model.c` in `tests/tiny.h`): argument checks, state specs and sizes, hooks, and prefill all at once = in pieces = token by token, bit for bit, in bf16 and f32. On the real checkpoint, against the forward records: the KL gate, greedy agreement, the fp32 forward against the fp32 reference.
- [x] **4.6 Documentation.** Contract docs (`docs/ARCHITECTURE.md`, `src/model/README.md`), family README, `tests/README.md`, `tests/golden/README.md`, `docs/contract/qwen35-0.8b.md` (logits measured), `docs/program/PROGRAM.md`, this file and `status_extended.md`.
- [x] **4.7 Fast CPU matmul** (added after the step closed). `src/core/threads.c`: a fixed pthread pool. `ath_matmul_fast` in `src/ops/matmul.c`: several outputs per thread, each summed exactly as the reference sums it, so the same bits with any number of threads. The pool joins the contract (`forward`, `ath_model_forward`) and the forward pass uses `ath_matmul_fast`. Tests: the pool; fast against reference bit for bit, on random shapes and dtypes and on every golden matmul record. The AVX-512 variant that was not chosen is written down in `docs/proposals/cpu-matmul-avx512.md`.
- [x] **4.8 CHANGE-001** (`docs/CHANGE-001-scope-tools-cache.md`, from the maintainer). Scope boundary (engine plus server, no agent harness): AGENTS.md invariant 10, `docs/ARCHITECTURE.md` (Scope: engine versus harness), README, PLAN decisions. Vision-encoder tensors (and the MTP head until step 13) bound as params flagged `ATH_P_UNUSED`, in the family's ignored groups; the coverage rule leaves no tensor unbound; `inspect --roles` reports their count and size. `tests/golden/dump.py` checks that it runs the text path only and records the reference class. Tool calling (the text members `chat` with tool definitions and `parse`) and on-disk prefix snapshots written into the plan, the contract target and the module READMEs, for steps 5, 13 and 14.

#### Acceptance criteria

1. `forward`, the state specs, `ath_state`, `ath_batch` and `ath_hooks` are in `model.h`, documented, and the tests reach the forward pass only through the contract (no family header).
2. Over every position of both fixed prompts, prefill and decode, athanor with bf16 activations has a mean KL against the fp32 reference no larger than the bf16 reference's mean KL against the same run (the gate); the maximum and the per-prompt means are reported. (Wording made explicit on 2026-11-24 after the measurement: the resolution of the open question already said "over every position of the fixed prompts"; see the log.)
3. athanor's greedy token equals the fp32 reference's at every position where the fp32 reference's top-2 margin is larger than the bf16 noise: the largest change of that margin between the fp32 and the bf16 reference over the same positions.
4. athanor with f32 activations: the residual stream entering every layer and the logits are within a justified tolerance of the fp32 reference (`tests/README.md`).
5. Prefill all at once, in pieces and token by token give bit-identical logits and states.
6. `make test` green with zero warnings, also with `DEBUG=1`; no model names in `src/` outside `src/models/`.
7. Documentation listed in 4.6 updated.
8. (4.7) `ath_matmul_fast` gives the same bits as `ath_matmul_ref` for every dtype combination, with and without threads, on random shapes and on every golden matmul record; the forward pass gives the same logits as before 4.7, bit for bit.
9. (4.8) CHANGE-001 acceptance: contract changes compile; existing tests stay green; every document it lists is updated consistently (no file describes an integrated agent or omits the scope boundary); a log line records it with what was deferred and why.

Result (2026-11-24, Qwen3.5-0.8B revision `2fc0636`, transformers 5.24.0, torch 2.15.0+cpu, gcc 15.2, glibc 2.43):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | contract | `ath_state_spec`, `ath_state`, `ath_batch`, `ath_hooks` (`on_residual`) and `forward` in `model.h`; `ath_state_bytes`, `ath_state_init`, `ath_state_reset`, `ath_model_forward` in `src/model/state.c`; `tests/test_forward.c` includes no family header |
| 2 | KL gate | mean KL against the fp32 reference over all 119 positions: athanor 3.0e-4, bf16 reference 5.0e-4 (ratio 0.60). Per prompt: prose (75 + 8) 1.7e-4 against 5.3e-4; chat (28 + 8) 6.0e-4 against 4.4e-4, all of the excess from one ill-conditioned position (position 0, KL 7.3e-3 against 2.7e-4; without it 4.1e-4 against 4.5e-4). Maximum 7.3e-3 against 3.2e-3, at that position |
| 3 | greedy | athanor equals the fp32 reference at all 104 positions whose fp32 top-2 margin exceeds the bf16 noise (0.21); below it, athanor differs at 2 positions of chat and the bf16 reference at 2 of prose |
| 4 | f32 forward | mean KL 4e-11 (prose) and 5e-11 (chat); residual stream within 4.7e-5 at every layer (tolerance 2e-4), logits within 2.7e-5 (tolerance 1e-4) |
| 5 | pieces | on tiny random checkpoints, 12 tokens all at once, as 5 + 1 + 6 and one at a time give bit-identical logits and states, in bf16 and f32; the real-checkpoint runs use one prefill call and then single tokens |
| 6 | `make test`, zero warnings, also `DEBUG=1` | 22 + 11 + 16 + 1 + 7 tests pass in release (about 45 s, `test_forward` 37 s with four threads) and with ASan/UBSan (about 4 minutes; `test_forward` runs the first 4 positions there); `grep -rni qwen src tools --include=*.[ch]` outside `src/models/` finds nothing; `ldd build/athanor`: `libm`, `libc` only. After 4.7: 24 + 11 + 17 + 1 + 7 tests, about 13 s in release (`test_forward` 11 s) and about 3 minutes with ASan/UBSan (`test_forward` 34 s there instead of 100 s) |
| 7 | documentation | `docs/ARCHITECTURE.md`, READMEs of `src/model`, `src/models/qwen35`, `tests`, `tests/golden`; contract (logits, End-to-end); `docs/MODELS.md`; `docs/program/PROGRAM.md` rows 3, 4, 9; this file and `status_extended.md` |
| 8 | fast matmul (4.7) | `matmul_fast_same_bits` (7 shapes, including partial blocks and work above the threading threshold, × 8 dtype combinations, without a pool and with 3 threads) and every matmul record of `test_golden` (all projections and the lm_head, rows 0 and T − 1, 8 threads) are bit-identical to `ath_matmul_ref`. The forward pass: a hash of every logit of 32 prefill tokens and 8 decode steps, in bf16 and f32, is the same for the tree before 4.7 and for 4.7 with 1 and 8 threads; every number `test_forward` prints is unchanged |
| 9 | CHANGE-001 (4.8) | `ATH_P_UNUSED` in `model.h`; `inspect --roles` on Qwen3.5-0.8B: 488 checkpoint tensors bound to 488 params, 320 used by the text path (the same 1,504,791,232 bytes as before) and 168 unused in the ignored groups `model.visual.` (153 tensors, 191.87 MiB) and `mtp.` (15 tensors, 39.01 MiB), 0 unbound; `test_model` checks the unused params (flag, role, layer, zero-copy, order) on tiny checkpoints and on the real one. Golden data regenerated: the manifest records `Qwen3_5ForCausalLM` (transformers 5.24.0), and `dump.py` stops if it loads another class or a vision encoder; the reference's KL numbers are unchanged (5.255e-4 and 4.427e-4). `make test` green (24 + 11 + 17 + 1 + 7), also with `DEBUG=1`. Documents: AGENTS.md, README, `docs/ARCHITECTURE.md`, `docs/PLAN.md`, `docs/MODELS.md`, contracts, READMEs of `src/model`, `src/models/qwen35`, `src/net`, `src/infer`, `src/text`, `tools`, `docs/program/PROGRAM.md`. Deferred to step 5, with their first user: the text members of the contract and the template and parser tests (log) |

Speed, for the record (no performance claim): 0.29 s per token per thread for prefill and decode, almost all of it in the scalar `ath_matmul_ref` (about 3.6 GFLOP/s, bound by the latency of one fp32 addition chain per output). Logits for one token add 0.14 s.

After 4.7, for the record (no performance claim; Ryzen 7 9800X3D, 8 threads): a decode step with its logits takes 41 ms (0.43 s before), and 32 prefill tokens with the logits of all 32 take 0.84 s (13.7 s before). On one thread: 138 ms and 4.2 s. `ath_matmul_fast` alone, one token: 3.4× the reference on one thread, 12× to 16× on 8. On the lm_head that is about 58 GB/s of weights, close to what the memory delivers.

#### Notes (CHANGE-001)

- Qwen3.5-0.8B is a vision-language checkpoint (architecture `Qwen3_5ForConditionalGeneration`; transformers loads it with `AutoModelForMultimodalLM`, or its text path with `AutoModelForCausalLM`). `weights.c` recognizes the vision-encoder tensors by name prefix (`model.visual.`), binds them with `ATH_P_UNUSED`, and `athanor inspect --roles` reports their count and size. The MTP head (`mtp.`) is handled the same way until step 13 gives it real roles.
- `tests/golden/dump.py` runs the text path only: it stops unless the loaded class is `Qwen3_5ForCausalLM` without vision parameters, and the manifest records the class (`reference.class`) next to the transformers version.


### Step 3

**Step 3: CPU reference ops and golden harness** (see `docs/PLAN.md` §4). Started 2026-11-24 on branch `step3-ops-golden`. **Done 2026-11-24** (pushed, to be merged into `main`); step 4 is next. Merged into `main` (fast-forward) on 2026-11-24.

Goal: every op of the Qwen3.5-0.8B forward pass as a scalar CPU reference in `src/ops/`, and evidence on the real weights that each one computes what the pinned reference implementation computes.

#### Tasks

- [x] **3.1 Golden environment, f32 question.** Pin the Python environment of the golden harness (`tests/golden/requirements.in` and the uv lock `requirements.txt`: transformers 5.24.0, torch 2.15.0 CPU build, Python 3.14) and settle the open question on the f32 checkpoint tensors.
- [x] **3.2 `src/core/tensor.h`.** bf16 conversion (round to nearest, ties to even, NaN as torch does), element load and store for f32 and bf16, `ath_tensor_same_shape`.
- [x] **3.3 `src/ops/`.** `ops.h` and a `_ref` function for every op of the contract: `embed`, `matmul`, `rmsnorm` (plain and zero-centered), `rmsnorm_gated`, `l2norm`, `rope` (partial, rotate-half), `swiglu`, `sigmoid_mul`, `add`, `attn` (causal, grouped-query), `conv` (causal depthwise with state), `gdn_gates`, `gdn` (gated delta rule, recurrent).
- [x] **3.4 `tests/golden/dump.py`.** Run the reference (CPU, bf16, eager attention, torch fallbacks) over a fixed prompt longer than one Gated DeltaNet chunk and one decode step; record every op of every layer with its inputs, its output and the same function rerun in fp32; check versions and hashes; write a manifest and a safetensors file. `make golden` runs it.
- [x] **3.5 `tests/test_ops.c`.** Hand-computed cases and exact properties: streaming equals all at once (conv, Gated DeltaNet), decode equals the last prefill row (attention), causality, head grouping, argument checks.
- [x] **3.6 `tests/test_golden.c`.** Replay every record through the `_ref` functions on the real weights, native and exact, with a tolerance per op and output justified in `tests/README.md`.
- [x] **3.7 Documentation.** Contract, READMEs of `src/ops`, `src/core`, `src/backend`, `tests`, `tests/golden`, `docs/ARCHITECTURE.md` tree, AGENTS op checklist, `docs/program/PROGRAM.md`.

#### Acceptance criteria

1. Every op of the Qwen3.5-0.8B contract has a `_ref` function in `src/ops/`, documented in `ops.h` (shapes, dtypes, math).
2. `make golden` regenerates the golden data from the pinned reference and refuses any other version.
3. `test_golden`: every op the reference computes on Qwen3.5-0.8B (all 24 layers, prefill and decode) is within tolerance of the reference's own output and of its fp32 rerun, on the real weights.
4. `make test` green with zero warnings, also with `DEBUG=1`.
5. No model names in `src/` outside `src/models/`.
6. Contract, module READMEs, `docs/ARCHITECTURE.md` and this file updated.

Result (2026-11-24, Qwen3.5-0.8B revision `2fc0636`, transformers 5.24.0, torch 2.15.0+cpu, gcc 15.2, glibc 2.43):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | a `_ref` per op | 13 functions in 8 files (`embed`, `matmul`, `norm`, `rope`, `act`, `attn`, `conv`, `gdn`), none allocating; the decode state of `conv` and `gdn` is the caller's tensor |
| 2 | golden data from the pinned reference | `dump.py` checks transformers, torch and the sha256 of `modeling_qwen3_5.py`, and that no fused-kernel package is installed; 75-token prompt (two chunks of the chunked Gated DeltaNet) plus one decode step; 906 records, 3,244 tensors, 434 MiB, about 4 s, identical across runs |
| 3 | every op within tolerance | 906 of 906 records replayed. Exact (fp32) worst errors from 1.1e-7 to 9.7e-6, `add` bit-exact; the Gated DeltaNet state 1.0e-5 after 75 tokens. Native: within 1 bf16 ulp where the reference rounds once, 2 where it rounds two or three times; `embed`, `add` and the conv state bit-exact; `attn` 9.8e-2, all of it from the bf16 rounding of `q·kᵀ` in the eager reference (`dump.py` checks that fp32 scores bring it within 2 ulps). Full table in `tests/README.md` |
| 4 | `make test`, zero warnings, also `DEBUG=1` | 22 + 11 + 16 + 1 tests pass in release (about 5 s with `check-alloc`) and with ASan/UBSan (`test_golden` about 2.5 minutes there); no warnings |
| 5 | no model names outside `src/models/` | `grep -rni qwen src` outside `src/models/` finds nothing |
| 6 | documentation | contract (attention scores, checkpoint dtypes, reference now run by the golden harness), `docs/MODELS.md` status, READMEs of `src/ops`, `src/core`, `src/backend`, `tests`, `tests/golden`, `docs/ARCHITECTURE.md` tree, AGENTS op checklist, `docs/program/PROGRAM.md` rows 3 and 4 |

`ldd build/athanor` now lists `libm` too (the ops call `expf`, `sqrtf`, `powf`), which the step 1 criterion allows.

### Step 2

**Step 2: contract and family loading** (see `docs/PLAN.md` §4). Started 2026-11-24 on branch `step2-contract`. **Done 2026-11-24** (pushed, to be merged into `main`); step 3 is next. Merged into `main` (fast-forward) on 2026-11-24.

Goal: give every tensor of the checkpoint a meaning that pipelines can use without knowing the family: a role, a layer, an expert index and flags, plus the layer schedule. No model math yet.

#### Tasks

- [x] **2.1 Reference and op contract.** Pin the reference implementation (transformers 5.24.0, file hashes) and write the op contract of Qwen3.5-0.8B in `docs/contract/qwen35-0.8b.md`: dtype boundaries, norms, RoPE, output gate, Gated DeltaNet, state layout, every **verify** item of `docs/MODELS.md` that applies. Record the MoE naming and router contract from the real Qwen3.5-35B-A3B headers in `docs/contract/qwen35-35b-a3b.md`.
- [x] **2.2 `src/model/model.h`.** Roles, param flags, `ath_param`, the layer schedule (`ath_layer`), ignored groups, `ath_model`, `ath_family` (`name`, `match`, `load`); `docs/ARCHITECTURE.md` updated to the real header.
- [x] **2.3 `src/model/registry.c`.** Families compiled in from the Makefile `FAMILIES` list (no family names in the file); `ath_model_open(dir)` reads `config.json`, picks the family whose `match` accepts it, opens the checkpoint, calls `load`, then checks that every checkpoint tensor is bound to a param or belongs to a declared ignored group, and that every param views memory of the tensor it names.
- [x] **2.4 `src/models/qwen35/config.c`.** `config.json` → dimensions, layer schedule (`layer_types`, or `full_attention_interval`), MoE parameters; reject values the reference does not support (bias, non-default RoPE, `mlp_only_layers`, activations other than SiLU).
- [x] **2.5 `src/models/qwen35/weights.c`.** Bind every language-model tensor with role, layer, expert and flags; check dtype and shape against the config; fused expert tensors become one view per expert; vision encoder and MTP head are declared ignored groups.
- [x] **2.6 `athanor inspect --roles`.** Family, dimensions, schedule, per-layer totals, one row per param, totals per role, ignored groups, coverage check; `--json` and `--filter` work with it.
- [x] **2.7 `tests/test_model.c`.** Synthetic dense, MoE and text-only checkpoints; every failure mode (missing, unexpected, misshaped, wrong dtype, tied with `lm_head`, unsupported config); the real checkpoint.

#### Acceptance criteria

1. `athanor inspect models/Qwen3.5-0.8B --roles` binds all 320 language-model tensors (role, layer, flags), lists the 168 vision and MTP tensors as ignored, prints the schedule (18 Gated DeltaNet, 6 full attention, matching `layer_types`) and exits 0.
2. A missing, unexpected or misshaped tensor makes loading fail with a message naming it (tests).
3. `make test` green with zero warnings, also with `DEBUG=1`.
4. `make check-alloc` also covers `inspect --roles`: no heap allocation outside arenas.
5. No model names outside `src/models/` (the Makefile `FAMILIES` list excepted).
6. Contract files, module READMEs, `docs/ARCHITECTURE.md` and this file updated.

Result (2026-11-24, Qwen3.5-0.8B revision `2fc0636`, transformers 5.24.0 as reference, gcc 15.2, glibc 2.43):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | `inspect --roles` on Qwen3.5-0.8B | 320 tensors bound to 320 params (1,504,791,232 bytes, equal to the language-model total recorded in step 1), 168 ignored (153 `model.visual.`, 15 `mtp.`), 0 unbound; schedule 18 gated_deltanet + 6 attention at layers 3, 7, 11, 15, 19, 23, matching `layer_types`; 49 residual writers (embedding + 24 mixer outputs + 24 MLP downs); exit 0 |
| 2 | failures name the tensor | `test_model`: missing, unexpected, misshaped, integer dtype, tied with `lm_head`, untied without it, plus 22 rejected configs; each message names the tensor or key |
| 3 | `make test`, zero warnings, also `DEBUG=1` | 22 + 11 tests pass in release and with ASan/UBSan; no warnings |
| 4 | `check-alloc` covers `--roles` | one allocation (the arena's first block) for `inspect` and for `inspect --roles`; the script now also fails if the traced command fails |
| 5 | no model names outside `src/models/` | `grep -rni qwen src tools` outside `src/models/` finds nothing; the registry is generated from the Makefile `FAMILIES` list |
| 6 | documentation | contracts, `docs/MODELS.md` status line, `docs/ARCHITECTURE.md` (contract as of step 2, coverage rule, tree), READMEs of `src/model`, `src/models/qwen35`, `tests`, `tools`, `AGENTS.md` family checklist, `docs/program/PROGRAM.md` row 2 |

Extra check, MoE: a sparse copy of Qwen3.5-35B-A3B (the 14 real shard headers, zero data; 448 KB on disk) loads with `inspect --roles` in release and ASan builds: 1,811 tensors, 693 bound to 21,093 params (two fused expert tensors per layer give 256 views each), 1,118 ignored (333 vision, 785 MTP), 0 unbound; 30 gated_deltanet + 10 attention, 40 moe.

### Step 1

**Step 1: core and `athanor inspect`** (see `docs/PLAN.md` §4). **Done 2026-11-23** on branch `step1-core-inspect` (pushed, to be merged into `main`); step 2 is next. Merged into `main` (fast-forward) on 2026-11-24.

Goal: read a Qwen3.5-0.8B checkpoint from disk without copying it and describe every tensor. No GPU, no model math yet.

#### Tasks

- [x] **1.1 Build skeleton.** `Makefile` with targets `cpu` (default), `cuda`, `hip`, `test`, `clean`; output in `build/`; flags `-std=c11 -O2 -Wall -Wextra -Werror -D_GNU_SOURCE`; `FAMILIES` variable (default `qwen35`). `cuda` and `hip` may be stubs that fail with a clear message until step 6.
- [x] **1.2 `src/core/base.h`.** fixed-width types, `ath_status` enum with `ath_status_str()`, `ATH_CHECK(expr)`, `ath_log(level, fmt, ...)` with levels and an environment variable for verbosity, `ATH_ASSERT` for debug builds.
- [x] **1.3 `src/core/arena.{h,c}`.** linear arena with alignment, `ath_arena_alloc`, `ath_arena_mark/reset`, growth by chained blocks; tests.
- [x] **1.4 `src/core/file.{h,c}`.** read-only `mmap` of a file, size, `pread` helper, close; errors mapped to `ath_status`.
- [x] **1.5 `src/core/json.{h,c}`.** read-only JSON parser: objects, arrays, strings with all escapes including `\uXXXX` and surrogate pairs, numbers (int64 and double), booleans, null; nodes allocated in an arena; lookup by key and by dotted path; tests on real `config.json`, `tokenizer_config.json` and safetensors headers.
- [x] **1.6 `src/core/tensor.h`.** `ath_dtype` (f32, f16, bf16, i32, i64, u8, f8_e4m3, f8_e5m2; quantized formats reserved), element size, `ath_tensor` descriptor (dtype, ndim, shape, stride, tier, data), view helpers.
- [x] **1.7 `src/core/safetensors.{h,c}`.** header = 8-byte little-endian length + JSON; dtype mapping; shapes; data offsets validated against file size; multi-shard models through `model.safetensors.index.json`; zero-copy tensor views over the mmap.
- [x] **1.8 `tools/athanor.c`.** subcommand dispatch table; `athanor inspect <model_dir> [--json] [--filter <substring>]` printing a config summary (model type, layers, hidden size, vocab), a table of tensors (name, dtype, shape, bytes) and totals per dtype.
- [x] **1.9 `tests/test_core.c`** with a minimal runner (`ATH_TEST(name)`, assertions, summary); synthetic safetensors file generated by the test itself.

#### Acceptance criteria

1. `make && ./build/athanor inspect <path>/Qwen3.5-0.8B` lists every tensor; the sum of tensor bytes equals the sum of the data sections of the shard files.
2. `make test` is green with zero warnings.
3. `ldd build/athanor` shows only the C library, libm and pthreads.
4. No heap allocation in `inspect` outside arenas.
5. Module READMEs and this file updated.

Result (2026-11-23, Qwen3.5-0.8B revision `2fc0636`, gcc 15.2, glibc 2.43):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | every tensor listed; tensor bytes == data sections | 488 tensors listed; 1,746,882,752 == 1,746,882,752 (also == index `total_size`); names, dtypes, shapes and offsets identical to a Python read of the header |
| 2 | `make test` green, zero warnings | 22 unit tests pass (release and `DEBUG=1` with ASan/UBSan); no warnings under `-Wall -Wextra -Werror` |
| 3 | `ldd build/athanor` | `linux-vdso`, `libc.so.6`, `ld-linux` only (libm and libpthread are not needed; pthreads live in libc since glibc 2.34) |
| 4 | no heap allocation outside arenas | `make check-alloc`: one allocation during `inspect`, the arena's first block, from `ath_arena_alloc` (LD_PRELOAD trace, `tools/dev/check_alloc.sh`) |
| 5 | READMEs and STATUS updated | yes; contract started in `docs/contract/qwen35-0.8b.md` |

#### Notes for this step

- Download the checkpoint into `models/` (ignored by git). Downloading is a development task and may use any tool.
- Record in `docs/contract/qwen35-0.8b.md` the exact repository revision used, and list the tensor names grouped by layer type as `inspect` reports them. This file becomes the op contract in step 2.
- Done: checkpoint downloaded with `hf download` (huggingface_hub 2.4.0, installed with `uv tool install huggingface_hub`); revision and tensor groups recorded in `docs/contract/qwen35-0.8b.md`.

## Next step (preview)

**Next step on the `cpu-only` line: not chosen yet** (written in step C11). Where Qwen4-35B-A3B stands with `--weights q8_0`: decode 65 ms per token against the 54 ms of reading about 3.4 GB at 62.7 GB/s (84 %); chat 14.7 tokens/s, 22.1 with MTP chains. Candidates:

- **The dense Q8_0 matmuls at the memory's rate.** Alone they read 65 GB/s, in the model about 55: a layer runs many small matmuls, each its own run of the pool. Grouping the matmuls of one input (as the bf16 path does in decode, `ath_matmul_fast_n`) and the gate matmuls of the residual's mixer with them. Estimate: 65 → 60 ms.
- **A Q8_0 prefill kernel.** Each panel's int8 values converted to bf16 once per task and reused by every group of rows, as the bf16 tiles reuse their weights: `--weights q8_0` would stop costing long prompts 10 %.
- **MTP on prose.** On a MoE a pass of k tokens reads the experts of all of them; chains keep 23–32 % of their guesses on prose, where one guess per pass is faster.

Superseded preview (written in step C7; the maintainer chose the larger models, steps C9 to C11):

**Next step on the `cpu-only` line: not chosen yet.** Where decode stands after step C7: plain decoding 26.4 ms per token against the 24 ms of reading 1505 MB at 62.7 GB/s (91 %); with MTP a pass of about 5 tokens costs 30.6 ms in the main model and 6 ms in the draft head. Candidates:

- **The draft head's share.** A chain step reads the head's layer (41 MB) and 32768 rows of the output head (67 MB): 1.7 ms each, up to 6 per pass. The guesses after the first could score fewer ids (they are kept less often), or ids ranked by frequency in the model's own answers (the preview of step C6, C7.3 there).
- **Prose.** Half the guesses fail on prose, where a chain rarely passes its first guess. A tree of guesses (two candidates where the head hesitates, verified in the same pass with an attention mask) would keep more tokens per pass there. The main model's pass already holds 5 tokens at a cost of about one.
- **Larger models.** The maintainer's order after the optimization phase (`docs/PLAN.md`, order after phase 1): the same engine on Qwen3.5-9B, where decode reads about 10 times more per token and MTP counts for more.

Superseded preview (written in step C6; step C7 took up C7.1 and C7.2): a proposal for the decode, from step C6's measurements (`docs/results/2026-12-18-cpu-mtp/`):

- **C7.1 No reruns.** A rejected guess now restores the state from before the pass and runs the chosen token with the next pass. After a second rejection in a row, two tokens run in a pass of their own, which yields nothing new: about one pass in ten on prose. Instead, the recurrence and the convolution could keep the state after each token of a short pass (about 18 MB per token for Qwen3.5-0.8B's 18 recurrent states, written once). A rejection would then restore the state after the kept token, and the next pass would hold two tokens. Estimate: prose +5 to 10 %.
- **C7.2 Chained guesses, of adaptive length.** The head would run again on its own output for 2 or 3 guesses (vLLM's and llama.cpp's speculative tokens), verified in one pass of 3 or 4 tokens; the weights are still read once. The chain would stop when the head's top probability is low (llama.cpp's `--spec-draft-p-min`), so that prose loses nothing: llama.cpp's fixed chain of 3 gained 6 to 11 % on code and JSON and lost 19 to 24 % on prose. It needs C7.1. Estimate: code and JSON 60 → 70–80 tokens/s.
- **C7.3 The guess's ids by frequency.** The ids would be ranked by their frequency in the model's own answers over a set of prompts, instead of by id. Ids below 32768 cover 85.5 % of the answers' tokens, 91.8 % with the conversation's.
- Where decode stands without MTP: 26.3 ms per token against 24 ms for 1505 MB at 62.7 GB/s, 91 % of the machine's bandwidth.

Superseded preview (written in step C5): the candidates were the prefill's remaining work and the decode; the maintainer chose the decode with MTP (step C6).

Superseded preview (written in step C4; step C5 took it up as it stands): **C5, the last quarter of the prefill** (proposed on 2026-12-18 at the maintainer's request). Every task keeps the references' bits. From the per-op profile of 2026-12-18 on an idle machine (`e3c6596`, ms per call): pp512 177 = matmul 125, recurrence 17, head 9, norms 8, elementwise 8, convolution 6, attention 3; pp4096 1459 = matmul 957, recurrence 143, attention 129, norms 86, elementwise 71, convolution 49, rest 14. The theoretical ceiling (bf16 rate about 4.9 TFLOP/s, the recurrence on the multiply units, the head from memory) is about 4200 tokens/s at 512 and 4096 tokens; athanor is at about 70 % of it.

- **C5.1 The matmul at oneDNN's rate in the model.** In the model the matmuls run at 4.07 TFLOP/s at 512 rows and 4.25 at 4096 (3.3 at 128); alone, oneDNN runs at 4.6–4.8, athanor's blocks at 4.1–4.4 without spinning and 4.6 with it. Target: 95 % of oneDNN, about 4.4–4.5 TFLOP/s. (a) One run of the pool per group of matmuls of one input in prompts (the six projections of a Gated DeltaNet layer, the three of attention, gate and up), as decode does: one start and one tail per group instead of per matmul. (b) Tasks of several blocks of 64 outputs, so that the next block's prefetch works: most tasks now have one block and start with cold weights (`gemm_bench --cold`: 3.94 against 4.07 TFLOP/s at 512 rows, 3.5 against 4.0 at 128). (c) A pool that stays fast under load: spinning cost 10 to 15 % at 512 tokens while a browser used about one core, and gained 1.5 % at 4096 on an idle machine; try a shorter spin, or yielding after a few microseconds, in A/B with and without a background load. (d) Short prompts (128 tokens, 3.3 TFLOP/s): weights read from memory in the tiles path; prefetch there, or blocks with all rows in one group.
- **C5.2 The recurrence in one pass per token.** Each token now makes two passes over its block of the state (decay and prediction, then update and output), each loading and storing every row; the compiled loop is clean and the limit is likely the stores. Token t's update and output and token t + 1's decay and prediction touch the same rows in the same order, so they can share one pass: the same operations per element, half the loads and stores. Estimate: 143 → about 80 ms at 4096 tokens, 17 → about 10 ms at 512 (the multiply units' floor is about 63 ms at 4096).
- **C5.3 Fused row-wise ops** (the maintainer's request, 2026-12-18): norms, elementwise ops and the convolution are 14 % of a 4096-token prompt and 12 % of a 512-token one, mostly passes over memory. (a) The residual addition and the next RMSNorm in one pass (two per layer). (b) Gate and up in one matmul run with SwiGLU in its epilogue: the outputs rounded to bf16 as they are stored now, then SwiGLU, and only h written (gate and up never reach memory). (c) The convolution, SiLU and the L2 norms of q and k in one pass over each row. (d) Attention's output gate in the output projection's input. Each fused op computes the same rounded values in the same order.
- **C5.4 Report.** The suite and the profile before and after each task, with an A/B per commit.

Estimate if all four land: pp512 177 → about 145 ms (about 3500 tokens/s), pp4096 1459 → about 1250 ms (about 3300 tokens/s).

Superseded preview (written in step C3): the candidates were the possible later work of step C3; step C4 took up the prefill.

Superseded preview (written in step C2): the candidates were the possible later work of step C2, and larger models; step C3 took up the decode.

Superseded preview (written in step C1): the candidates were the possible later work of step C1; step C2 took up the remaining serial part and faster kernels per core.

Superseded preview on the `cpu-only` line, which has no GPU step (`docs/PLAN.md` §11; written in step 5): **Step 6: GPU backend.** `src/backend/gpu.cu` and `compat.h`: device memory, copies, streams, events and timing on CUDA, written once for CUDA and HIP. Gate: allocation, copies, streams, events, timing on CUDA. Blocked until the CUDA toolkit is upgraded (open questions: nvcc 12.4 cannot target `sm_120`).

Superseded preview (written in step 4): **Step 5: tokenizer, sampling, CPU chat.** `src/text/bpe.c` and the generated `unicode.h` (byte-level BPE from `tokenizer.json`), the family's pre-tokenization split and chat template in `src/models/qwen35/text.c` (`pretokenize` and `chat` join the contract), `src/ops/sample.c`, and a first `athanor chat` on the CPU forward of step 4. Gate: exact token round-trip on a corpus against the reference tokenizer; a first chat, slow and correct.

Amended by CHANGE-001 (2026-11-24): `chat` takes tool definitions and a thinking switch, and `parse` (incremental, streaming-safe: thinking blocks, tool calls, markup split across pieces, malformed markup as text, end-of-stream flush) joins the contract with them. A fixture generator in `tests/golden/` renders reference prompts with the upstream chat template (with and without tools, thinking on and off) and stores them byte-exact; `tests/test_text.c` compares the rendering with the fixtures and runs parser fixtures (split pieces, malformed markup, several tool calls in one turn). Gate additions: rendered prompts byte-identical to the reference chat template for the fixture set; parser fixtures pass.

Superseded preview (written in step 3): **Step 4: CPU forward.** `src/models/qwen35/forward.c` composes the step 3 ops into the decoder layers and the logits; `forward` and the state specs (KV cache, recurrent and conv state) join `model.h` with this first user; a minimal CPU state for one sequence; `tests/golden/dump.py` extends to per-layer hidden states and logits on fixed prompts. Gate: logits match the reference implementation on fixed prompts (metric to settle first: see Open questions).

Superseded preview (written in step 2): **Step 3: CPU reference ops and golden harness.** `src/ops/*.c` references (scalar, fp32 accumulation) for every op in the contract, `src/backend/cpu.c`, `tests/golden/dump.py` against the pinned reference, `tests/test_ops.c`. Gate: every op within tolerance of golden tensors on real weights.

Superseded preview (written in step 1): **Step 2: contract and family loading.** Write `src/model/model.h` as in `docs/ARCHITECTURE.md`, `registry.c`, and `src/models/qwen35/{config.c,weights.c}`: parse `config.json` into the layer schedule (which layers are Gated DeltaNet, which are full attention, MLP or MoE), bind every tensor to an `ath_param` with role, layer, expert and flags, and fail loudly on any unbound or missing tensor. `athanor inspect --roles` prints the result.

## Open questions

- **Presence penalty (step 5).** Qwen3.5's model card recommends a presence penalty (1.5 without thinking, 0 to 1.5 with it) next to temperature, top-k and top-p. `ath_sampler` has temperature, top-k, top-p and min-p only; a penalty needs the counts of the tokens generated so far. Options: add it to the sampler now (CPU), or with GPU sampling (step 9) or the server (step 13), where request parameters ask for it. Recommended: with the server, step 13. Nothing in step 5 depends on it; `athanor chat` uses the card's other settings.

- (none yet) (superseded 2026-11-23 by the entries below)
- **CUDA toolkit too old for `sm_120` (blocks step 6).** The development machine has nvcc 12.4 (driver 580, CUDA 13.0 runtime). Blackwell consumer GPUs (`sm_120`, RTX 5080) need CUDA 12.8 or newer. Options: install CUDA 12.8+/13.x before step 6 (recommended), or build for `compute_90` PTX and rely on JIT (slower start, no FP4/FP8 `sm_120` paths). Nothing in steps 1–5 depends on it.
- **Hardware assumptions in `docs/PLAN.md` §2 can be confirmed:** CPU is an AMD Ryzen 7 9800X3D (Zen 5; `avx512f`, `avx512bw`, `avx512vl` and `avx512_bf16` present); RAM shows 59 GiB usable, consistent with 64 GB installed.
- **Step 2, weight parameterizations.** The checkpoint suggests zero-centered RMSNorm weights for the decoder-layer norms and `q_norm`/`k_norm`, and plain weights for the Gated DeltaNet output norm (`docs/contract/qwen35-0.8b.md`, observations). To be confirmed against the pinned reference implementation, as the **verify** rule requires. **Resolved 2026-11-24:** confirmed against transformers 5.24.0 (`Qwen3_5RMSNorm` uses `1 + w`, `Qwen3_5RMSNormGated` a plain `w`); see the contract, sections RMSNorm and Gated RMSNorm.
- **Golden data and f32 checkpoint tensors (step 3).** `A_log` and `linear_attn.norm.weight` are f32 in the checkpoint, and the reference has no `_keep_in_fp32_modules`. If the golden dump loads the model in bf16, the reference rounds them to bf16 and its outputs differ from athanor's (which uses the stored f32 values). Options: load the reference in fp32 for op-level goldens, or check what transformers 5.24.0 does with mixed-dtype checkpoints and record it. To settle before writing `tests/golden/dump.py`. **Resolved 2026-11-24:** transformers 5.24.0 rounds both tensors to bf16 on load (`dtype="auto"` and `dtype=torch.bfloat16` alike). `dump.py` loads in bf16 and puts the stored f32 values back, which the forward code handles unchanged, so the reference and athanor use the same weights; on the golden prompt this brings the bf16 reference closer to an fp32 run of the model (max KL 1.4e-3 instead of 2.9e-3). Recorded in the contract (Checkpoint dtypes) and `tests/golden/README.md`.
- **End-to-end reference and metric for step 4.** The reference differs from athanor by design in a few roundings: the eager attention rounds `q·kᵀ` to bf16 (up to 9.8% of an attention output element of Qwen3.5-0.8B, relative to its magnitude plus the tensor RMS, `tests/README.md`), the reference computes the logits in bf16 where `docs/MODELS.md` asks for fp32, and every elementwise op rounds more often in the reference than in athanor. Logits will therefore not match to the bit. Options for the step 4 gate: (a) per-layer hidden states and logits within a tolerance derived like the op tolerances; (b) KL of athanor against an fp32 run of the reference, no larger than the KL of the bf16 reference against the same fp32 run (athanor at least as close to the exact model as transformers in bf16), plus greedy tokens identical where the reference's top-2 margin is above the bf16 noise. Recommended: (b), with (a) as a diagnostic. To settle at the start of step 4. **Resolved 2026-11-24 (step 4, task 4.1):** (b) is the gate: mean KL over every position of the fixed prompts (prefill and decode) against an fp32 run of the reference, no larger than the bf16 reference's mean KL against the same run; the maximum is reported, not gated. Greedy agreement is required where the fp32 reference's top-2 margin exceeds the bf16 noise, measured as the largest change of that margin between the fp32 and the bf16 reference. (a) is reported as a diagnostic (the residual stream entering every layer, against both runs). In addition athanor runs its forward pass with f32 activations against the fp32 reference, within a tolerance justified like the op tolerances: this checks the composition tightly, without the bf16 noise that the KL gate tolerates.

## Log

- 2026-11-23: repository documentation created; design in `docs/ARCHITECTURE.md`; plan in `docs/PLAN.md`.
- 2026-11-23: step 1 implemented on branch `step1-core-inspect`: Makefile (`cpu`, `test`, `check-alloc`, `clean`, `DEBUG=1`; `cuda`/`hip` stubs), `src/core/{base,arena,file,json,tensor,safetensors}`, `tools/athanor.c` with `inspect`, `tests/test.h` runner and `tests/test_core.c`. All acceptance criteria met (table above).
- 2026-11-23: decisions taken within step 1 (no `PLAN.md` impact): logging threshold from the `ATH_LOG` environment variable, read on every call (no global state); memory-mapped weights are tier `ATH_TIER_RAM`; the safetensors reader rejects gaps and overlaps in the data section like the reference implementation; sorting uses an in-file heapsort because glibc `qsort` may call `malloc`; `inspect` reads config keys at the top level or under `text_config` (Hugging Face convention for multimodal checkpoints) and leaves model-specific interpretation to step 2.
- 2026-11-23: fixed `.gitignore`: `models/` also matched `src/models/`; now `/models/`.
- 2026-11-24: `step1-core-inspect` merged into `main` (fast-forward); step 2 started on `step2-contract`. Reference implementation pinned (transformers 5.24.0); op contract of Qwen3.5-0.8B written; MoE naming, shapes and router contract recorded from the Qwen3.5-35B-A3B headers (no weights downloaded).
- 2026-11-24: step 2 implemented on branch `step2-contract`: `src/model/{model.h,registry.c}`, `src/models/qwen35/{qwen35.h,family.c,config.c,weights.c}`, `athanor inspect --roles`, `tests/test_model.c` and `tests/util.h`. All acceptance criteria met (table above).
- 2026-11-24: decisions taken within step 2 (no `PLAN.md` impact): state specs, hooks, `forward`, `pretokenize`, `chat` and `backward` join `model.h` with their first user (step 4 onward), as AGENTS.md rule 9 asks; `load` takes the open `ath_safetensors` instead of an `ath_weights` abstraction until the `.ath` container gives it a second user (phase 2); the family list is generated from the Makefile `FAMILIES` into `build/gen/families.h`, so `registry.c` names no family (AGENTS.md checklist updated); the registry, not the family, enforces coverage (every tensor bound or in a declared ignored group, never both; every param a contiguous view inside its tensor); tied embeddings give no `lm_head` param and make the embedding `sensitive`; fused MoE expert tensors become one view per expert sharing the checkpoint name; the vision encoder and the MTP head are ignored groups, the same prefixes the reference text model drops; `ath_layer` labels are for display only.
- 2026-11-24: `step2-contract` merged into `main` (fast-forward); step 3 started on `step3-ops-golden`.
- 2026-11-24: step 3 implemented on branch `step3-ops-golden`: `src/ops/{ops.h,check.h}` and `src/ops/{embed,matmul,norm,rope,act,attn,conv,gdn}.c`, bf16 helpers in `src/core/tensor.h`, `tests/golden/{dump.py,requirements.in,requirements.txt,README.md}`, `tests/test_ops.c`, `tests/test_golden.c`, `make golden`. All acceptance criteria met (table above).
- 2026-11-24: decisions taken within step 3 (`PLAN.md` unchanged; the first one departs from its file list for step 3): `src/backend/cpu.c` is not written yet: the reference ops need no runtime (no allocation, one thread, host memory from arenas), so it arrives with its first user (the GPU runtime of step 6 or the thread pool of the first `_fast` path); the device-dispatching entry points of `ops.h` join with the second implementation of an op (step 7); ops take `ath_tensor` descriptors, f32 or bf16, contiguous, and round once to the output dtype, with intermediate roundings only where the contract records them (`rmsnorm_gated`, `rope` tables); attention keeps scores and probabilities in fp32 (the eager reference rounds both); the L2 norm is a separate op composed before the recurrence (the reference fuses it into its Gated DeltaNet function); the conv state is the last K − 1 inputs (the reference keeps K, the oldest never used: `dump.py` checks it); golden data covers every op of all 24 layers in prefill and decode, matmuls on rows 0 and T − 1 only (each output row depends on its input row only), with eager attention, one CPU thread and the f32 tensors restored; it is not committed (434 MiB, regenerated in seconds) and athanor reads it with its own safetensors reader; each comparison is one score, max |got − want| / (|want| + rms(want)), against the reference's own output (native) and its fp32 rerun (exact).
- 2026-11-24: `docs/status_extended.md` added: for every task of steps 1 to 3, the files created or changed, what each is for and what was implemented; kept up to date with every task from now on (AGENTS.md workflow, step 4).
- 2026-11-24: `step3-ops-golden` merged into `main` (fast-forward); step 4 started on `step4-cpu-forward`. End-to-end metric settled (open questions): KL gate against an fp32 run of the reference, greedy agreement above the bf16 noise, residual-stream diagnostic, and an fp32 forward of athanor checked tightly.
- 2026-11-24: step 4 implemented on branch `step4-cpu-forward`: state specs, `ath_state`, `ath_batch`, `ath_hooks` and `forward` in `src/model/model.h`, `src/model/state.c`, `src/models/qwen35/forward.c` (with the layer table in `qwen35.h`, `weights.c`, `family.c`), forward records in `tests/golden/dump.py`, `tests/tiny.h` (moved out of `test_model.c`), `tests/test_forward.c`. All acceptance criteria met (table above).
- 2026-11-24: decisions taken within step 4 (`PLAN.md` unchanged): state specs count elements, not bytes, and the element type follows from the kind and the state's activation dtype (KV and conv state hold activations, the recurrent state is fp32), because a state can run with bf16 or f32 activations; `forward` takes the model as `const` and a scratch arena released by `ath_model_forward` after every call; a batch is one sequence until the engine (step 8); `ath_hooks` has `on_residual` only (its first users are the forward tests; `on_matmul_in` waits for phase 2); token ids, capacity and the logits tensor are checked once in the contract, not by each family; the family keeps a table of each layer's params, filled while binding, instead of finding params by name in the forward pass; strided slices (query and gate interleaved in `q_proj`, q/k/v in the convolution output) are copied into contiguous tensors for the ops; scratch memory is released after every layer; the minimal CPU state of one sequence is in `src/model/state.c` (host memory) and the engine's state on the GPU stays in `src/infer/state.c` (step 8); `forward_golden` runs its four independent runs in parallel threads (test only; the ops stay single-threaded) and a DEBUG build runs only the first 4 positions.
- 2026-11-24: the KL gate as first implemented compared each prompt separately and failed on the chat prompt (athanor 6.0e-4, reference 4.4e-4) while athanor beat the reference on prose (1.7e-4 against 5.3e-4). Analysis (contract, End-to-end; `tests/README.md`, Forward pass): the excess is one ill-conditioned position (`<|im_start|>`, a near-cancellation in layer 15), whose KL varies twentyfold within the reference itself (2.7e-4 with the f32 tensors as stored, 5.5e-3 with them rounded to bf16 as transformers does by default), and the reference with its default sdpa attention would fail the per-prompt comparison against the eager reference too (7.5e-4 against 5.1e-4 on the chat prefill). The gate now pools every position of both prompts, as the resolution of the open question worded it; criterion 2 states it explicitly. Per-prompt means stay in the report. A more robust per-prompt gate would need many more positions (more prompts) than a CPU test can afford in seconds.
- 2026-11-24: task 4.7 added after step 4 closed, at the maintainer's request: on `ath_matmul_ref` the CPU chat of step 5 would decode about 2 tokens per second. Three designs were measured with a microbenchmark:
  - B: scalar, several outputs per thread, the same bits;
  - C: AVX-512 across outputs on repacked weights, the same bits;
  - along k, as BLAS libraries and `vdpbf16ps` do: other bits.

  B was chosen. It reaches the memory bandwidth in decode, like C, without a copy of the weights or a CPU requirement. C is written down in `docs/proposals/cpu-matmul-avx512.md`, not scheduled. AGENTS.md admits a CPU `_fast` path for an op that runs on the CPU at runtime, which the step 5 chat does; `PLAN.md` placed the first one at step 12 (MoE experts) and stays unchanged.
- 2026-11-24: decisions taken within task 4.7:
  - The pool is passed explicitly, because AGENTS.md allows no globals. `forward` and `ath_model_forward` take `ath_pool *pool`; NULL means the calling thread only. This replaces "the ops stay single-threaded" of the step 4 decisions, for matmul only.
  - The pool is in `src/core/threads.c`, as `ARCHITECTURE.md` planned. It assigns tasks statically, and runs from several threads take turns.
  - `src/backend/cpu.c` is still not written: the pool needs no backend. It arrives with CPU feature detection or the GPU runtime.
  - `ath_matmul_fast` computes 8 outputs per thread with bf16 weights. Weights in f32 (only in tests) and the last partial block run one output at a time, as the reference. A matmul under 2^18 multiply-adds runs on the calling thread.
  - The bit identity relies on GCC not contracting a·b + c in ISO C mode (`-std=c11`). The tests with f32 inputs would catch a build that did.
  - The four runs of `forward_golden` share one pool.
- 2026-11-24: a tiny-model check of bf16 against f32 activations was dropped from `test_forward`: random uniform weights make an ill-conditioned network (bf16 and f32 logits differ by 2% to 30% of their RMS depending on the seed), so no fixed bound means anything; the real checkpoint does that comparison.
- 2026-11-24: CHANGE-001 applied (task 4.8; `docs/CHANGE-001-scope-tools-cache.md`, committed with it). What was done, by its edit number:
  - 1, contract: `ATH_P_UNUSED` added to `model.h` and documented. The text types (`ath_tool_def`, `ath_msg_role`, `ath_out_kind`, `ath_out_event`) and the `chat` and `parse` members are written into `docs/ARCHITECTURE.md` as the contract target. They join `model.h` in step 5 with their first user, `text.c`, because AGENTS.md rule 9 and the step 2 decision keep members without a user out of the header, and `ath_msg`, `ath_buf` and `ath_parse_state` still need a design that step 5 settles.
  - 2 to 5, 7 to 9, 11: done as written. README has no table titled "scope", so the row went into "What it does". PROGRAM.md takes the two rows as 6b and 9b, so that the existing article numbers do not change.
  - 6: the notes went into the current step (above). The vision encoder was already explicit since step 2: an ignored group with a reason, its tensors counted by `inspect`, and any unknown tensor a load error. It was not bound, though. Now its tensors are params flagged `ATH_P_UNUSED`, and the ignored group remains as the declaration that explains them. The MTP head gets the same treatment, so that the coverage rule has no exception ("any other unbound tensor is an error"). The registry checks that each group and the unused params coincide. Results unchanged: the 320 used params and every forward number.
  - 10: the fixture generator and `tests/test_text.c` test `text.c`, so they are step 5 work, now in its preview and gate.
  - Decision 5 (ds4): the ds4 README (commit `5379c1c`, 2026-10-19) lists Qwen3.8 Flash Next, on Metal and CUDA, with its own Q2 and Q4K weights. `PLAN.md` records it next to the requested "possibly yes (verify)". It will be confirmed by running ds4 when that model enters scope (open decision 3).
- 2026-11-24: `step4-cpu-forward` merged into `main` (fast-forward), at the maintainer's request after CHANGE-001; step 5 started on `step5-tokenizer-chat`.
- 2026-11-24: step 5 implemented on branch `step5-tokenizer-chat`: `src/text/{unicode.h,unicode.c,unicode_tables.h,bpe.h,bpe.c}`, `tools/dev/gen_unicode.py`, `src/core/{buf,rng}.{h,c}` and the JSON writer in `src/core/json.c`, the text members of `src/model/model.h` with `src/model/text.c` and `ath_state_copy`, `src/models/qwen35/text.c`, `src/ops/sample.c`, `tools/chat.c`, `tests/golden/text.py`, `tests/test_text.c`. All acceptance criteria met (table above). Checked by hand as well: a three-turn conversation reuses the state (the second and third prompts run 43 of 56 and 60 of 109 tokens), thinking mode, and a tool round trip with `--tools` (the model calls `get_weather {"city": "Paris", "days": 3}`, `/tool` gives the result, the model answers from it).
- 2026-11-24: decisions taken within step 5 (`PLAN.md` unchanged):
  - Unicode data comes from two versions, as the reference does. Character classes follow Unicode 16.0 (Python 3.14's unicodedata), which the reference's regex engine (Oniguruma) also uses. NFC follows what Hugging Face tokenizers 0.23.3 applies, which is Unicode 9.0 data: `gen_unicode.py` probes the reference and leaves out 21 compositions and 29 combining classes added since. The corpus test found the difference (Todhri letters added in 16.0) and covers every code point.
  - The generated tables are `src/text/unicode_tables.h`, included by `src/text/unicode.c`; the plan named a single `unicode.h`. `unicode.h` is now the interface.
  - The tokenizer loader accepts only what it implements (BPE without unknown token, byte fallback, dropout or affixes; NFC or no normalizer; Split + ByteLevel pre-tokenizer; ByteLevel decoder; added tokens without strip or normalization) and compares the file's split regex with `pretokenize_regex`, a contract member the CHANGE-001 signature did not have, so that a checkpoint with another regex is refused rather than split wrongly.
  - The text contract as implemented: `ath_msg` has role, content, reasoning (thinking given apart from content), tool calls (name, arguments as raw JSON, an optional id) and `tool_call_id`; `chat` takes `ATH_CHAT_GENERATE` and `ATH_CHAT_THINKING` and appends to an `ath_buf`; `parse` keeps the family's state behind a pointer in `ath_parse_state`, which carries the prompt's options and tools and an arena; `piece == NULL` ends the output; event bytes live until the next call; `cap >= n + 8` events always suffice.
  - The parser drops the newlines that are only template formatting (around `</think>`, before and after a tool call, around a parameter value). Arguments become one JSON object per call, typed by the tool's schema: a string parameter stays a string; integer, number, boolean, object and array values are written as such when they parse as one, and as strings otherwise; `null` is null for non-string types. Argument bytes come out per parameter, when the parameter closes. A call whose `<function=...>` header is malformed is text; a call cut off by the end of the output is closed with what it has.
  - `ath_state_copy` (contract, host memory) lets `athanor chat` keep a copy of the state at the end of the conversation's last message: the template renders a past assistant turn differently from the prompt that generated it (Qwen3.5 drops the empty thinking block), and a recurrent state cannot be rolled back. It is the minimal form of the prefix snapshots of step 14.
  - Sampling: the filters apply in the order of transformers' logits warpers (temperature, top-k, top-p, min-p); the op takes a uniform number from the caller's generator (`ath_rng`, xoshiro256**), so it is deterministic and testable. `athanor chat` defaults to the model card's settings without the presence penalty (open questions): 0.7 / 0.8 / 20, and 0.6 / 0.95 / 20 with thinking.
  - `ath_buf`, `ath_rng` and the JSON writer are in `src/core/`; the JSON writer reproduces Python's `json.dumps(ensure_ascii=False)`, because chat templates serialize tool definitions and arguments with it.
  - `athanor chat` never runs a tool (AGENTS.md, invariant 10): it prints the call, and `/tool <text>` lets the user answer as a harness would.
  - The sampling op has a CPU reference and tests; its GPU kernel comes with GPU sampling (step 9). The reference implementation has no sampling records to compare against, so the tests are hand-computed cases and a distribution check with a fixed seed.
- 2026-12-16: the branch `cpu-only` (the tree at the end of step 5, made on 2026-12-16 as a study copy) becomes a line of development: a CPU-only engine whose steps are named C1, C2, … (`docs/PLAN.md` §11). Whether it becomes a separate project is open decision 4 in `docs/PLAN.md`.
- 2026-12-16: measured before step C1 with `athanor chat --stats` on a 1298-token prompt. Only the matmuls ran on the pool; fitting t = s + p / n on 2 and 4 threads put about two thirds of the 8-thread prefill on one thread, and two prompt lengths (635 and 1298 tokens) showed that part growing faster than linearly, as attention does. The first runs, in the morning, took 1.3 to 1.6 times as long as the same binary later in the day, more with more threads (101.5 / 74.8 / 64.1 s at 2 / 4 / 8 threads, against 78.3 / 52.5 / 40.1 s). Another load on the machine would explain it, but this was not checked, so only comparisons made in one session are recorded.
- 2026-12-16: step C1 implemented on branch `c1-cpu-prefill`: the pool's shared task counter, `ath_attn_fast`, `ath_gdn_fast`, the forward pass on them, 4 matmul tasks per thread, `tests/test_ops.c`. All acceptance criteria met (table above).
- 2026-12-16: decisions taken within step C1 (`PLAN.md` §11 records the line, not these):
  - Each reference computes one unit of work (a query and head, a value head) with a function its fast path shares, so the bits are the same by construction. The references stay scalar and obviously correct; only their loops were restructured, and a scratch program checked them against the previous ones.
  - The Gated DeltaNet reference loops over heads, then tokens, instead of tokens, then heads. The arithmetic of each head is unchanged.
  - Attention tasks are one head over 16 queries, from the last block to the first. 16 gives about 650 tasks on a 1298-token prompt of the 0.8B (8 heads), enough to balance 8 threads, few enough that taking a task costs nothing next to running it.
  - Both fast paths stay on the calling thread under 2^18 multiply-adds, the threshold of `ath_matmul_fast`: a decode step over a short cache does not wake the pool for attention.
  - The task counter uses relaxed atomics; the mutex already orders the run's arguments and results.
  - `ath_matmul_fast` splits into 4 tasks per thread. It was measured with one core busy (table above); idle, the difference is within the noise of single runs.
- 2026-12-16: step C2 started on branch `c2-cpu-bench`, from `c1-cpu-prefill`: `athanor bench` on the CPU (`ee0e395`); llama.cpp `5220a2d` built without CUDA in `~/opt/llama.cpp/build-cpu`; ollama 0.34.2 on an instance of its own without GPU; vLLM 0.35.0 from its CPU wheel in `~/opt/vllm-cpu-venv`.
- 2026-12-17: baseline measured (report `docs/results/2026-12-17-c2-cpu-compare/`, `raw/`): athanor at the end of C1 prefilled 62.4, 62.9, 57.6 and 40.6 tokens/s at 128, 512, 2048 and 8192 tokens, llama.cpp 1577, 1770, 1573 and 1176; decode 30.4 against 36.7. The maintainer stopped the run of the four engines there and set the goal: llama.cpp's prefill speed, prefill first. The first profile (a temporary timer around each op) put most of the time in the scalar matmul, the scalar attention and the ops still on one thread.
- 2026-12-17: step C2 implemented: AVX-512 tiles for matmul, attention and Gated DeltaNet (`7105e92`), the row-wise ops on the pool (`9aef2be`), matmul tiles with row registers, vector stores and L2 groups (`2241401`), `ops_expf` and the vector exp, norms and convolution, attention scores kept per thread (`71d40da`), the bf16 × bf16 matmul in the order of VDPBF16PS (`7400bd7`). Prefill at 8192 tokens: 40.6 → 391 (C2.3) → 767 (C2.4) → 850 (C2.5) → 912 (C2.6) → 1490 tokens/s (C2.7), single checks between the commits; the report has the final numbers.
- 2026-12-17: decisions taken within step C2:
  - The vector paths are chosen at run time (`__builtin_cpu_supports`) and compiled with function target attributes; the build keeps no `-march`, so the binary still runs on any x86-64. `ATH_NO_AVX512=1` turns them off, for the tests of the scalar paths and for A/B runs.
  - The tiles are packed per call in the scratch arena, not at load: no second copy of the weights (decision 1 of `docs/proposals/cpu-matmul-avx512.md` stays open; packing at load would help short prompts).
  - The references stay scalar. A `_fast` path either runs its reference's function on part of the work (rows, channels, a head) or reproduces its operations lane by lane.
  - The references use `ops_expf` instead of libm's `expf`: the same bits on this machine for every input, and the bits no longer depend on the libm a machine has.
  - The maintainer chose to move the bf16 × bf16 matmul to the order of VDPBF16PS (invariant 6). The bf16 dot product does two products per lane and instruction, so the order of the sum is no longer free: the emulation in C keeps the reference and the fast paths identical on any CPU. The f32 forward pass keeps the order of k.
  - `ath_pool_self` (the index of the running thread) gives a run working memory per thread: attention's scores of a block of queries need S × 64 bytes, too much for a worker's stack with long contexts.
  - Decode's GEMV prefetches the next 32 KB block of weight rows into L2, in order. Without it, reading 16 rows at once from RAM made decode 10 % slower than the scalar rows path (A/B: 34.1 against 30.6 ms per token); with it decode is 2 % faster than before (29.9 against 30.5).
- 2026-12-17: a process of another session (`athanor_cpu`, a sibling directory) ran during one of the checks; its numbers (pp512 914 instead of 1169) were discarded and measured again after the maintainer stopped it. One run of the final session's pp512 overlapped a documentation script (report).
- 2026-12-17: step C3 started and done on branch `c3-cpu-decode`, from `c2-cpu-bench` (the maintainer asked for the decode before going to bed, with the machine free and no questions). A profile of a decode step: at 8192 tokens of context attention took 27 ms of 58 per token; at a short context the matmuls 27.8 of 29.3. Commits `a968644` (attention with 16 keys per register: 17.3 → 28.4 tokens/s at 8192), `fb69870` (three runs: 30.8), `f34848c` (`ath_matmul_fast_n`: 35.0 at a short context, 31.4 at 8192), `b41db2d` (16 tasks per thread: 35.5). Final session in the report: 35.7 and 32.0 against llama.cpp's 35.4 and 31.4 with 8 threads, 37.5 and 33.8 with 7.
- 2026-12-17: decisions taken within step C3:
  - Decode attention keeps `attend()`'s order for every pair, the maximum excepted: a maximum does not depend on the order it is taken in, but for the sign of a zero, which s − max and exp do not see. The sum of e and the weighted values stay one chain per pair (per dimension for the values) in order of keys.
  - Attention runs three times on the pool in a decode step (scores, softmax, values): one more start of the pool per run costs less than reading a KV head's keys and values four times.
  - `ath_matmul_fast_n` takes at most 8 matmuls of one input; outside a bf16 decode step it calls `ath_matmul_fast` once per matmul.
  - Tried and dropped, measured in A/B: workers spinning about 50 µs before they sleep (decode 1.5 ms per token slower), spinning 100 or 400 pauses (no difference), pinning the pool's threads to cores (no difference), prefetching each task's first block of weights (no difference). athanor decodes at the same speed with 6, 7 and 8 threads.
  - The branch `c2-cpu-bench` was moved back to the end of step C2 (`aaa31ee`) after the decode commits had been made on it; they are on `c3-cpu-decode`. Nothing was pushed.
- 2026-12-18: the CPU suite (`tools/dev/cpu_suite.sh`) at the end of step C3, the three engines one at a time on Qwen3.5-0.8B: prefill 1934 and 1791 tokens/s at 512 and 4096 tokens against vLLM's 2861 and 2496 and llama.cpp's 1691 and 1366; decode 34.3 and 31.3 at 0 and 4096 tokens of context against llama.cpp's 36.5 and 35.3 and vLLM's 28.2 and 27.1. None of the three quantizes (bf16 weights, 16-bit KV) or decodes speculatively: llama-bench has no MTP, and vLLM's CPU runner for hybrid models rejects speculative decoding. A per-op profile with temporary timers is in the report (`docs/results/2026-12-18-cpu-suite/`).
- 2026-12-18: step C4 started on branch `c4-cpu-prefill`, from `c3-cpu-decode`: the maintainer chose the prefill first, to pass vLLM, with the references' bits; attention with VDPBF16PS and a chunked Gated DeltaNet, which change the numerics, to be discussed after the step.
- 2026-12-18: step C4's tasks C4.2 to C4.8 done (`b8e9ac8` to `99a09c3`), each with the references' bits (chat md5 `36b52865…` after every commit). Prefill +37 % at 512 tokens and +27 % at 4096 against the end of C3 in the suite's sessions (run1 → run2), +58 % at 128; decode +11 % from the packed weights. vLLM still ahead at 512 and 4096 tokens (run2). Measured and dropped: other matmul tile shapes, a prefetch of the next weight panel, the tile loops swapped, a prompt fed in pieces. A microbenchmark error (GCC removed one of two kernel calls) first suggested the matmul kernel ran at half the CPU's rate; corrected the same day.
- 2026-12-18: the maintainer approved attention with VDPBF16PS and a chunked Gated DeltaNet, and asked why athanor's GEMM lost to vLLM's. C4.10: `gemm_bench` against vLLM's oneDNN showed it 25 % faster on 8 cores; its kernel shape (6 rows × 64 outputs, x read in place) and a spinning pool closed the gap (`8064adc`, `184934e`). C4.11: attention in the bf16 dot product's order (`a82b05f`, KL 1.907e-04 → 2.129e-04, chat md5 `9a39e093…`). C4.12 (chunked Gated DeltaNet) left undone after an estimate showed no gain on this CPU. Run3: above vLLM at 128 and 4096 tokens, within its spread at 512.
- 2026-12-18: step C4 closed; step C5 started and done on branch `c5-cpu-fusion` (all four proposed tasks, the maintainer's request). The profile showed the recurrence alone near its limit and its gates on one thread; the L2 norms five times slower in the model than alone (q and k back from memory); spinning threads fighting another process for a core. Commits `17742f8` to `f706954`. The maintainer paused the measurements for a while in the evening and resumed them.
- 2026-12-18: step C5 closed; step C6 started on branch `c6-cpu-mtp`: the maintainer judged the prefill good enough for now and asked for the decode, with MTP.
- 2026-12-18: step C6 done (`596d722` to `1c0a88e`). The draft head of step 13 on `main` ported to the CPU line (contract, family, `src/infer/spec.c`, `bench --mtp`, `chat --mtp`), then made cheaper: the guess over the ids [0, 32768) and those of the sequence reads 108 MB instead of 550. Greedy chat prompts 37.3 → 53.6 tokens/s on average (61.6 on code), the same text; llama.cpp with its MTP 41.8. The tokens are plain decoding's with any sampler: `ath_spec_step` takes the second token's uniform number only when plain decoding would draw it (found when a three-turn conversation diverged).
- 2026-12-18: decisions taken within step C6:
  - The draft head's global params (fc and its three norms) take layer 24, the head's first layer, as on `main`; `inspect` counts the head apart from the main path.
  - The hidden rows come from the final norm of every row, written straight into the caller's tensor; the logits are then computed from those rows. A row's bits do not depend on the rows around it, so the logits keep their bits.
  - `ath_model_draft` accepts rows up to the position after `n_past`: after a rejection the decoder guesses from the undone pass's first row, which was right.
  - The guess's ids are the first n of the BPE (no frequency table to ship or to choose) plus the sequence's own; frequency ranking is left to a later step (C7.3 in the preview).
  - No GPU parts of step 13 (device batches, recorded graphs): the line has no GPU.
- 2026-12-18: the maintainer asked whether the work was still on the CPU line (yes: every step C has its branch on the previous one, from `cpu-only`, which stays at the end of step 5 until they ask to move it) and approved C7.1 and C7.2. Step C7 started on `c7-cpu-mtp-chain`, from `c6-cpu-mtp`.
- 2026-12-18: step C7 done (`17f5fb6`, `e8d79a6`). No reruns (the states after each token of a pass) and chains of up to 6 guesses cut below 0.3 probability: six chat prompts, greedy, 53.6 → 73.1 tokens/s on average (86.2 on code, 98.1 on JSON), the same text; llama.cpp with its MTP 41.8 (best per prompt 44.4). The report agent of the session found a slip in step C6's documentation, fixed in `8c215bb`: a guess over 32768 ids reads 108 MB, not 66.
- 2026-12-18: decisions taken within step C7:
  - The states after each token are written by the pass (`ath_batch.steps`), not recomputed: the recurrence stores each row once more while it has it in a register, and the family copies the convolution's last inputs. A pass of 2 tokens costs the same as without them.
  - `ath_model_draft` accepts rows at any position the state holds: a chain's rows are past `n_past`, with the head's own output as hidden row; they are replaced when the position is run.
  - The chain's threshold is on the product of the head's probabilities of its guesses (the head's probability that the next pass keeps them all), not on each guess: the same speed in the sweep, a clearer meaning. The probability is a softmax over the ids the head scores (32768 and the sequence's).
  - A measurement of llama.cpp ran while the sanitizer build was still testing in the background; its numbers were thrown away and taken again on an idle machine.
- 2026-12-18: at the maintainer's request `cpu-only` moved by fast-forward to the end of step C7 (`abfd6ca`); the branches `c1-…` to `c7-…` stay where each step ended.
- 2026-12-18: the maintainer chose the larger models: Qwen3.5-9B dropped (step C8: an estimated 3.4 tokens/s in bf16, 6.5 in Q8_0), the 35B as Qwen4-35B-A3B, from its official FP8 checkpoint (downloaded to `models/Qwen4-35B-A3B-FP8`). Step C9 started on `c9-qwen4` from `cpu-only`; step C10 will add its MTP head.
- 2026-12-19: step C9 on `c9-qwen4`, before the checkpoint was local (it downloads at about 12 MB/s): the core (FP8, the scales, the token-id state), the ops, the family on tiny synthetic FP8 checkpoints, the reference agreeing with athanor on them (`dump_qwen4.py` with `--ids`), the chat encoding and parser against `encoding_qwen4.py`. Step C10 (the MTP head) done on the same branch, at the maintainer's request (C9 and C10 together). Decisions:
  - The contract's hidden rows are `ath_model.draft_width` wide (`hidden_size` unless the family sets more): Qwen4's MTP head reads the four branches before the final mix (the reference's `hidden_states[-1]` with `tie_last_hidden_states` False), 8192 values.
  - A chained guess feeds the head its own branches before its mix: the reference has one MTP layer and defines no chain for an HC head; the choice decides how many guesses a pass keeps, never which tokens.
  - The draft head's RoPE positions are one past its rows' (as the reference's `position_ids`); its caches are indexed by row, so the indexer's groups and the compressed keys' positions are the reference's too.
  - The chat encoding renders one string, tokenized with control tokens recognized everywhere, as the checkpoint's compat template does with a Hugging Face tokenizer; the official encoder tokenizes message text without them, so the ids differ only for text that spells a control token. The tokenizer is `tokenizer-compat/tokenizer.json` (`ath_family.tokenizer_json`).
  - The parser keeps text between or after tool calls as text, which the reference drops.
- 2026-12-19: the checkpoint downloaded (60.2 GB); bound whole on the first try; the golden data on it; then decode 6.1 -> 9.1 tokens/s and prefill 179 -> 309 (pp512) without changing a bit, each change measured (the results' README lists them). Decisions:
  - The FP8 experts stay in the checkpoint's mapping, their pages mapped at `prepare` (32 GB): a packed copy would make decode about 10% faster at the price of a 32 GB copy at every start; not done.
  - The draft head's gate runs on the f32 reference's rows (the head alone); on athanor's own rows its KL carries the main model's noise (printed, not gated).
  - The tokenizer's `ignore_merges` is implemented, not refused: on the corpus it changes no id, but the file declares it.
- 2026-12-19: step C11 started on `c11-q8` from `c9-qwen4`: the maintainer asked to bring Q8_0 to the CPU line and to quantize Qwen4's dense part, to see decode at about 15 tokens/s (step C9's estimate with Q8_0). Decisions:
  - Q8_0's dot product on this line sums each block in the CPU's bf16 order (VDPBF16PS, the int8 values exact in bf16), then adds it with `fma(scale, s, acc)`; main's step 12 uses 32 fma per block so that a CPU and a GPU agree, and this line has no GPU. The quantization is GGML's, value for value.
  - `ath_model_quantize` chooses by role and flag: mixers, dense MLP or shared expert, gate matmuls, the output head; a param flagged sensitive keeps its dtype unless it is the output head (`src/quant/README.md` makes the head configurable; `--weights q8_0` asks for it). Qwen4's gate matmuls of the residual's mixer (0.73 GB in bf16, about 6 ms of a token) are not flagged and are quantized; its decay and beta projections, router and shared expert's gate are now flagged as Qwen3.5's.
  - The first version packed the experts into the process's memory (32 GB). With the checkpoint's pages passing through the page cache it filled the 59 GB machine and `systemd-oomd` closed the session (11:26). The panels now live in a file beside the checkpoint (`athanor-experts-p16.bin`, 33 GB, written once, stale when the checkpoint's stamp or the layout changes), mapped like the checkpoint: the kernel can drop and reread its pages. The maintainer approved writing it into the model's directory.
  - The maintainer suggested keeping the n-gram tables on the disk: they already were (mapped, never populated), but each token's 16 rows faulted in one after another; they are now asked for together before they are read.
  - Measurements of this step ran each in its own cgroup capped at 50 GB (`systemd-run --user --scope -p MemoryMax=50G`), so that a run out of memory cannot take the session with it.
- 2026-12-19: step C11 done (`50797b1`, `61b3262`, `9fd1cc6`): Qwen4-35B-A3B decode 9.1 → 15.4 tokens/s with `--weights q8_0` (10.1 with the checkpoint's weights), chat 8.6 → 14.7, with `--mtp` 22.1. The KL of `--weights q8_0` on Qwen4 moved between 3.7e-02 and 9.0e-02 with small choices (which gate matmuls stay bf16), around the bf16 reference's 6.0e-02: 38 positions of a chaotic 40-layer residual; reported as measured with the final choice. The experts in one pool run slowed long prompts (an expert of hundreds of rows held its threads); experts of more than 8 rows run alone again.

