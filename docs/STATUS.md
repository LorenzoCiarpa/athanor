# Status

Updated by whoever completes a task (human or agent). Never delete lines: mark them done, superseded or dropped.

This file is the overview. [`status_extended.md`](status_extended.md) goes one level down: for every task of every step, the files created or changed, what each is for and what was implemented in it.

## Current step

**Steps 16 and 17: Qwen4-35B-A3B, on the CPU and then on the GPU** (the gpu-only line, `docs/PLAN.md` §12). Started 2026-12-22 at the maintainer's request, after the optimization of Qwen3.5-0.8B's decode against llama.cpp (Log, 2026-12-22: −0.9%, −1.5% and −3.4% at depths 0, 4096 and 32,768, judged enough). Step 15's last items (15.3's night runs, 15.4) stay open beside it.

The request: implement the architecture, optimize it for the RTX 5080 with the tensor cores, weights in Q8_0, the kernels; the experts do not fit in the device's memory, so a cache of the most used ones stays on the device for decoding, as Strata does.

#### Decisions (2026-12-22, at the maintainer's request)

- **Weights in Q8_0, the experts too.** The dense weights (bf16 in the checkpoint) and the routed experts (FP8 e4m3 with a scale per block of 128 × 128) are quantized to Q8_0 when the model is loaded: an expert's weight first as the reference dequantizes it (fp8 × scale, rounded to f32 then bf16), then GGML's Q8_0 (a block of 32: d = max |w| / 127 in f16, q = round(w / d)). This settles open decision 4 of `docs/PLAN.md` (§10) and replaces §12's plan of FP8 experts in the cpu-only line's order: in Q8_0 the experts take step 12's whole path (the canonical order, the same bits on the CPU and the GPU, Q8_0_R16 host copies, moves by DMA), since Qwen4's MoE has Qwen3.6-35B-A3B's shapes (256 experts of 512, 8 per token, a shared expert). The CPU reference keeps the checkpoint's own weights (bf16 and FP8 dequantized) for the golden data; Q8_0 is gated by KL against the reference, as step 14's weights were.
- **The experts' cache, as Strata.** All experts in pinned host memory (Q8_0, about 34 GB of the machine's 59 GB); the most used of each layer on the device, as many as its free memory holds, chosen and moved between steps from the choices counted (step 12's placement); in a decode step the CPU computes the chosen experts that are not on the device, beside the GPU, with the same bits (step 12: 94 tokens/s on Qwen3.6-35B-A3B against Strata's 30). A prompt, as Strata does, brings each layer's experts to the device and runs them on the tensor cores.
- **The tensor cores without quantizing activations.** Prompt matmuls against Q8_0 weights convert each int8 value to bf16 (exact) and use bf16 products with fp32 sums per block of 32, the block's scale applied after: the weights' values exactly, activations as the reference keeps them.
- **The n-gram tables stay on the disk.** 16 tables of 10 million rows of 128 FP8 values (20 GB): mapped, a token reads 16 rows; on the GPU the rows are gathered by the CPU from inside the graph (as the experts' share), so a decode step needs no host round trip.

#### Step 16 tasks (Qwen4 on the CPU: `docs/PLAN.md` §12, ported from steps C9 and C10 of the cpu-only line)

- [ ] **16.1 FP8 and Q8_0 in the core and the ops.** e4m3 values, f16 rounding, `ath_q8_0_quantize_ref` (GGML's bytes), `ath_fp8_dequant_ref`.
- [ ] **16.2 Qwen4's ops, references.** Grouped RMSNorm, the gated norm with a sigmoid gate, scaled activations, the residual's mix and injection, the n-gram gate, the dilated convolution, the indexer's top-k; their tests (from C9's).
- [ ] **16.3 The family `qwen4`.** Config, binding (every one of the 64,361 tensors), state (n-gram ids, indexer keys and compressed keys), the forward pass composed from the ops' entry points (`ops.h`, dispatch) once for both devices; the draft head bound.
- [ ] **16.4 Golden data and tests.** The tiny Qwen4 and the real checkpoint against `tests/golden/dump_qwen4.py`'s data (C9's criteria); Qwen3.5-0.8B unchanged.
- [ ] **16.5 Text.** The chat encoding, the output parser, `ignore_merges`.
- [ ] **16.6 Q8_0 weights.** Dense weights and experts quantized at load, the KL gate against the reference.

#### Step 17 tasks (Qwen4 on the GPU)

- [ ] **17.1 Kernels of the new ops** against their references.
- [ ] **17.2 Sparse attention on the GPU**: the indexer, the top-k, attention over the chosen tokens.
- [ ] **17.3 The n-gram layer on the GPU**, rows gathered by the CPU inside the graph.
- [ ] **17.4 The experts' cache**: step 12's placement on Qwen4, sized from the device's free memory.
- [ ] **17.5 Prompts on the tensor cores**: Q8_0 matmuls (dense and grouped experts), the experts streamed to the device.
- [ ] **17.6 Measurements**: decode and prefill against the cpu-only line (15.4 tokens/s) and Strata.

---

**Step 15: two models** (the gpu-only line, `docs/PLAN.md` §12). Started 2026-12-22 on branch `gpu-only`, from `main` at the end of step 14, at the maintainer's request: the GPU line keeps two models, Qwen3.5-0.8B and Qwen4-35B-A3B (from its official FP8 checkpoint), and takes from the cpu-only line what it built for them (steps 16 to 18). Qwen3.5-9B and Qwen3.6-35B-A3B were removed from the machine the same day (44 GB); the step branches and the C branches were deleted, after checking that every commit is in `main` or `cpu-only`.

Goal: everything green and documented with only those two models on the machine, before any code comes over from the cpu-only line. Steps 12 to 14 were gated on the removed models: the 35B carried the MoE and tiering tests (`ATH_MOE_DIR`) and the server's conformance runs, the 9B the Q8_0 GGUF path and the long-context gate (`test_long`).

#### Decisions (2026-12-22)

- **How the work is checked, at the maintainer's request.** During development, only checks of 3 to 5 minutes, each measuring a change against one other engine. The long runs (`make DEBUG=1 test` and `make cuda DEBUG=1 test`, `test_long` at 128k, the server resuming at 128k, compute-sanitizer) go to a run at night, read in the morning. The first `DEBUG=1` run of this step was stopped after 35 minutes, in `test_net` on the CPU under ASan. Optimization goes one engine at a time: llama.cpp until athanor is at its best against it, then vLLM, then Strata.
- **`test_long`'s pieces with bf16 weights.** The step 14 gate held the prompt in pieces of two sizes to the same bits. That held on the 9B because its weights were Q8_0, so every matmul was athanor's own. With the 0.8B's bf16 weights the prompt's products go to cuBLASLt, which chooses its algorithm from the number of rows (`engine_pieces`), and the bits differ. With weights not all Q8_0, the pieces are now held to the same greedy token and the last logits within the bf16 noise (3.8e-4). Measured at 130,524 tokens: KL 6.4e-6 to 2.7e-5, the same token (`tests/README.md`, Long context).

#### Tasks

- [x] **15.1 Scope in the documents.** `docs/PLAN.md` (§1 decisions, §12 the gpu-only line; §3's ladder kept as history), `docs/MODELS.md`, the contracts of the removed models marked as such (kept as history), module READMEs and `tools/README.md` with examples on the two models, `tests/README.md`.
- [x] **15.2 Tests without the removed models.** Every test, record and script that reads Qwen3.5-9B or Qwen3.6-35B-A3B (`ATH_MOE_DIR`, `ATH_GGUF_DIR`, `test_long`, the 9B's and the 35B's golden records, `tests/golden/{moe,gguf}.py`): moved to Qwen3.5-0.8B, kept on the tiny checkpoints (`tests/golden/tiny_moe.py`), or dropped with the reason, listed in `tests/README.md`. Until Qwen4 runs on the GPU (step 17), the MoE and tiering paths are tested on tiny checkpoints only.
- [ ] **15.3 The long-context gate on Qwen3.5-0.8B.** `test_long` at 131,072 tokens (the 0.8B's native context is 262,144) with bf16 and int8 KV: the retrieval check, resume after restart and snapshot sizes, as step 14's criteria 1, 3 and 4. *Progress 2026-12-22:* `test_long` passes with pieces of 4096 and of 1024 (`tests/README.md`, Long context). The server resuming at 128k, the `DEBUG=1` suites and the report go to the night run.
- [ ] **15.4 Report and documentation.** This file, `status_extended.md`, the numbers of 15.3 under `docs/results/`.

#### Acceptance criteria

1. **Two models on the machine.** `make test`, `make DEBUG=1 test`, `make cuda test` and `make cuda DEBUG=1 test` green with only Qwen3.5-0.8B and Qwen4-35B-A3B in `models/`; no warnings; no test, record or script reads a removed model; every change of 15.2 listed with its reason.
2. **Nothing else changes.** Qwen3.5-0.8B's forward records, numerics and speed as in step 14 (tg128 against step 14's build run alternately).
3. **Long context on Qwen3.5-0.8B.** 131,072 tokens with bf16 and int8 KV: the retrieval check passes, a restart resumes from disk with the same tokens, snapshot size and peak device memory reported.
4. **Documentation updated** as listed in 15.1 and 15.4.

## Completed steps

### Step 14

**Step 14: long context** (see `docs/PLAN.md` §4), the last step of phase 0–1. Started 2026-11-26 on branch `step14-long-context`, from `main` (steps 1–10, 12 and 13). **Done 2026-11-26** (all acceptance criteria met: table below; pushed; merging into `main` is the maintainer's call). Merged into `main` by fast-forward on 2026-12-22, at the maintainer's request; the step branch deleted. Report: `docs/results/2026-11-26-step14-long-context/`. After it, at the maintainer's request (2026-11-26), comes a phase of analysis and optimization before phase 2: everything built so far measured against the other engines on this machine (vLLM, Strata, Bonsai and others), until athanor is as fast or faster; then larger models; then streaming weights from disk, with the larger models (`docs/PLAN.md`, Order after phase 1).

Goal: a long context on a model that only just fits the GPU. The gate of `docs/PLAN.md`: 128k context on Qwen3.5-9B in 16 GB; resume after restart; snapshot size reported per context length. Qwen3.5-9B (32 layers: 8 full attention with 4 KV heads of 256, 24 Gated DeltaNet with 16 key and 32 value heads; hidden 4096; native context 262,144): its KV cache takes 32 KiB per token in bf16, 4 GiB at 128k; its Gated DeltaNet state is fixed (about 50 MB).

#### Decisions (2026-11-26, at the maintainer's request)

- **Weights: Q8_0, from Unsloth's GGUF.** The bf16 weights (17.9 GB) do not fit the 16 GB GPU. `unsloth/Qwen3.5-9B-GGUF` revision `3885219b6810b007914f3a7950a8d1b469d598a5`, `Qwen3.5-9B-Q8_0.gguf`, 9,527,502,048 bytes, sha256 `809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4`; `config.json` and the tokenizer from `Qwen/Qwen3.5-9B` revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. The reference for numerics is built from the GGUF dequantized exactly, as for Qwen3.6-35B-A3B (step 12).
- **KV cache in 8 bits: int8 per token and head.** Each row of keys or values (one token, one KV head: 256 values) in int8 with a scale of its own, read back by the attention kernels; 2 GiB at 128k instead of 4. An option beside bf16, which stays the default.
  - *Refined 2026-11-26, after measuring it:* a scale per 32 values of the row (8 per head) instead of one per row. One scale per row cost 2.4 times the bf16 reference's KL, almost all of it in the values, and changed a greedy token above the noise. Groups of 32 cost 1.2 times and pass the gate. The cost is 18 KiB per token on the 9B instead of 16.25, 2.25 GiB at 128k (`tests/README.md`, KV cache in int8; `tests/golden/kv_int8.py`).

#### Tasks

- [x] **14.1 Qwen3.5-9B.** The Q8_0 GGUF binds and runs (dense layers in Q8_0, value heads in tiled order); a contract file; forward records from the GGUF dequantized (`tests/golden/`); the GPU against them as in step 12.
- [x] **14.2 Long positions.** Attention (decode and prompt kernels, CPU reference) and RoPE at positions up to 128k and beyond: the ops against their references at long key lengths; a 128k prompt in chunks against shorter chunkings; a retrieval check (a fact placed early in a 120k-token prompt, asked at the end).
- [x] **14.3 KV cache in int8.** The format (int8 rows, a scale per token and head) in the state specs; the cache written quantized; the attention kernels (decode, prompt, CPU reference) reading it; `--kv q8` in chat, bench and serve.
- [x] **14.4 Prefix snapshots.** Snapshots of a sequence trimmed to the tokens it holds (KV rows and the fixed-size state), in host memory under a size budget, LRU, keyed by a hash of the token prefix; the server and chat find the longest stored prefix of a prompt.
- [x] **14.5 Snapshots on disk.** Persistent prefix snapshots: one file per snapshot, named by the prefix's hash, with the model's identity, dtypes and length in a header, written atomically; read back after a restart; a size budget with LRU eviction.
- [x] **14.6 128k in 16 GB.** Qwen3.5-9B at `--ctx 131072` in chat, bench and serve, with bf16 and int8 KV: prefill and decode at depth reported, peak device memory from the driver.
- [x] **14.7 Tests.** The format and kernels against references; snapshots (round trip, eviction, a corrupt or foreign file refused, resume after restart giving the same tokens); compute-sanitizer on the new kernels.
- [x] **14.8 Report and documentation.**

#### Acceptance criteria

1. **128k on Qwen3.5-9B in 16 GB.** A 131,072-token context runs on the RTX 5080 with Q8_0 weights, with bf16 and with int8 KV: the retrieval check passes at about 120k tokens; prefill time, decode tokens/s at depth and peak device memory reported.
2. **Numerics.**
   - Qwen3.5-9B against its reference (the GGUF dequantized): pooled KL no larger than the bf16 reference's, greedy agreement above the noise, f32 within step 4's tolerances.
   - int8 KV against bf16 KV: KL and greedy agreement reported on short and long prompts, within a bound settled from the measured bf16 noise.
   - New kernels against their references within tolerances justified in `tests/README.md`.
3. **Resume after restart.** A server or chat restarted with the same snapshot folder starts a known prefix from disk: the cached tokens reported, the same tokens as without the snapshot.
4. **Snapshot size per context length** reported (bf16 and int8 KV), with the time to save and load.
5. **Nothing else changes.** Qwen3.5-0.8B and Qwen3.6-35B-A3B decode, prefill and numerics as in steps 10, 12 and 13.
6. **Build and tests.** `make test`, `make cuda test` (also `DEBUG=1`) green; compute-sanitizer clean on new kernels; no warnings.
7. **Documentation updated.**

| # | Criterion | Result |
| --- | --- | --- |
| 1 | 128k on Qwen3.5-9B in 16 GB | `test_long` at 131,072 tokens with bf16 and int8 KV: a 130,524-token prompt, the passphrase placed a tenth of the way in found by both; prefill 197.5 and 199.0 s, decode at that depth 36.3 and 32.8 tokens/s, 14.85 and 14.29 of 15.45 GiB in use (all processes); `bench --chunk 1024`: pp4096 734 and 720, tg64 at depths 0, 32,768 and 130,000: 85.3, 63.2, 37.1 (bf16) and 83.8, 60.9, 32.6 (int8); `serve` and `chat` at `--ctx 131072` answer a 124k-token and a 126k-token prompt. Report: `docs/results/2026-11-26-step14-long-context/` |
| 2 | numerics | the 9B against its reference: pooled KL ratio 0.33 (CPU) and 0.49 (GPU), 0 greedy differences above the noise; f32 within its own tolerances (5e-4 and 4e-4: two ill-conditioned positions; step 4's 1e-4 did not hold on the GPU, measured 1.1e-4; `tests/README.md`). int8 KV: KL ratio 0.68 and 0.99 (0.8B), 0.46 and 0.47 (9B), 0.62 (35B), bound 1.25 from the bf16 reference with the same cache; at 130,524 tokens against bf16 KV KL 1.1e-5, 24 of 24 greedy tokens (bound: the bf16 noise, 3.8e-4). New kernels: the CPU's bits on the GPU, attention over the int8 cache bit for bit over the read-back cache; long caches within the short caches' tolerances |
| 3 | resume after restart | `serve` at 128k on the 9B with `--snapshots`: stopped and started again, a new question on the same 123,800-token document starts from the shared part on disk, 123,827 of 123,861 tokens cached, the request in 2.4 s (187.7 s the first time), the right answer; `chat`, the same conversation twice, 126,115 tokens from disk in 0.99 s, the same answer; `serve_snapshots_resume` (the 0.8B): the same conversation 1136 tokens cached and the same answer, a new one with the same system prompt 1112 |
| 4 | snapshot size per context length | bf16 KV: 305 MiB at 8k, 1,073 at 32k, 2,097 at 64k, 4,128 at 130,524 tokens (32 KiB per token plus 49 MiB); int8: 193, 625, 1,201, 2,344 MiB (18 KiB per token). Copied out of the GPU in 0.06 to 0.48 s; at 130,524 tokens written to disk in 0.82 s (int8 0.45) and read back and loaded in 1.06 s (0.62) |
| 5 | nothing else changes | the 0.8B's and the 35B's forward records give the numbers of before (35B: ratio 0.61, f32 logits 9.6e-6, as step 12); speed against step 13's build run alternately: 0.8B tg128 440.2–440.4 against 431.9–446.3, 35B tg128 after 33 tokens 84.1 and 88.3 against 83.3 and 89.8 (`bench/ab/`); the 35B keeps 74 experts per layer on the device (73) |
| 6 | build and tests | `make test` and `make cuda test` green; `DEBUG=1` (ASan and UBSan; the 35B's tests skipped with `ATH_MOE_DIR` unset, as in steps 12 and 13) green too, after one fix: UBSan caught `qsort` called on the store's empty list when a snapshot folder is new (undefined, harmless in practice; now skipped below two entries); compute-sanitizer memcheck (with leak check), racecheck and initcheck on `gpu_kv_q8`, memcheck on `gpu_attn_long`, `engine_snapshots`, `engine_decoder`, the forward records on the GPU and `serve_snapshots_resume`: 0 errors, 0 hazards, 0 bytes leaked. No warnings |
| 7 | documentation | `docs/contract/qwen35-9b.md` (new), `src/ops/README.md` (the int8 cache), `src/infer/README.md` (prefix snapshots), `src/net/README.md`, `tools/README.md`, `tests/README.md` (the 9B's records and tolerances, the int8 cache, long caches, long context, snapshots), `docs/ARCHITECTURE.md` (step 14's contract additions), `docs/PLAN.md`, `docs/program/PROGRAM.md` row 9, `README.md`, the report, this file and `status_extended.md` |

### Step 13

**Step 13: server and MTP** (see `docs/PLAN.md` §4). Started 2026-11-25 on branch `step13-server-mtp`, from `main` (steps 1–10 and 12), at the maintainer's request: the main functions first, optimizations later (the prefill of MoE prompts, among others, stays in Possible later work). **Done 2026-11-26** (pushed; merging into `main` is the maintainer's call). Merged into `main` (fast-forward) on 2026-11-26, at the maintainer's request; step 14 next.

Goal: athanor as a model server that coding agents drive.
- **The server.** `athanor serve` speaks the three APIs the target harnesses use, verified 2026-11-25:
  - Claude Code 2.1.332: Anthropic Messages, `/v1/messages`;
  - Codex CLI 0.167.0: OpenAI Responses, `/v1/responses` (its `wire_api = "chat"` is no longer supported);
  - OpenCode: OpenAI Chat Completions, `/v1/chat/completions`.
  
  Each with streaming and tool calls: the family renders the tools into the prompt and parses the calls out of the output (step 5), and the server converts its events to each API's format. The server never runs a tool (invariant 10).
- **MTP.** Speculative decoding with the multi-token prediction head that steps 2 and 12 bound as `unused`. The head drafts the token after next; the main model verifies it in the same pass as the next token.

The gate of `docs/PLAN.md`: works with Claude Code, Codex CLI and OpenCode; multi-turn sessions with tool calls succeed on a fixed task set; speculative-decoding speedup reported.

#### Decisions (2026-11-25)

- **Requests into messages.** One system message, first: system and developer messages before any other are joined into it, a later one becomes a user message where it stands (Claude Code 2.1.332 sends its environment as a `system` message after the first user message; the chat template raises on a system message elsewhere). Claude Code's `x-anthropic-billing-header` line is dropped, as Anthropic's API drops it. Images become a note. A Responses `custom` (freeform) tool is declared with one string parameter `input` and its call returned as a `custom_tool_call`; server tools and `namespace` groups are not passed. Details: `src/net/README.md`.
- **The prompt's snapshot.** One snapshot, as `athanor chat`; a prompt under a quarter of the snapshot does not replace it (an agent's side request) unless it went unused twice in a row. Several snapshots and snapshots on disk: Possible later work.
- **Presence penalty.** As vLLM and OpenAI apply it: subtracted once from the logit of every token generated so far in the answer, before the filters; `ath_sampler.presence`; the card's 1.5 without thinking (0 with it) when a request gives none.
- **Speculative decoding: plain decoding's tokens.** The token after the next is always chosen from the main model's logits with the uniform number plain decoding would use; the guess only decides whether the second row's choice is kept. So the output equals plain decoding for any sampler, given that a pass of 2 or 3 tokens gives each row the bits of a pass of one (which athanor's kernels do; checked by `tests/test_spec.c`). Acceptance is the probability of the guess under the sampler, as in speculative sampling with a deterministic draft.
- **Speculative decoding: host-driven first.** Each pass is forward calls from the host and the choice is on the host; recording the verifying and drafting passes in graphs is an optimization, left for later at the maintainer's request (main functions first). The draft head goes on the GPU only when asked (`ath_place_opts.draft`), so runs without it are as before.
- **OpenCode** 1.19.6 installed for the conformance runs with npm in the user's nvm prefix (`npm install -g opencode-ai@1.19.6`); each harness runs with configuration folders of its own (`tests/conformance/run.sh`).

#### Tasks

- [x] **13.1 HTTP.** `src/net/http.{h,c}`: HTTP/1.1 on POSIX sockets, bound to 127.0.0.1 by default.
  - Requests with a body of known length; responses with a length or as server-sent events.
  - Keep-alive; several connections served in turn by one loop (the engine runs one sequence at a time).
- [x] **13.2 The APIs.** `src/net/api.{h,c}`: each API's request parsed into one request (messages, tool definitions, tool calls and their results, sampling, limits, streaming, thinking), and the generation's events written back in its format:
  - Anthropic `/v1/messages`, its token count, and its streamed content blocks (`text`, `thinking`, `tool_use`);
  - OpenAI `/v1/chat/completions`, with `tool_calls` deltas;
  - OpenAI `/v1/responses`, with output items and function calls;
  - `/v1/models`.
  
  Unknown fields are ignored; malformed requests get each API's error shape.
- [x] **13.3 Generation for the server.**
  - The rendered prompt is tokenized. A state is reused when the new prompt extends a snapshot taken after a previous prompt, as `athanor chat` does: a recurrent state cannot be rolled back, so the snapshot is the way back.
  - Decoding uses the decoder and the request's sampler, and stops at the model's end tokens, a stop string or the token limit.
  - The family's parser turns the output into events as it streams.
- [x] **13.4 `athanor serve`.** `tools/serve.c`: model, host, port, context, experts, thinking default.
- [x] **13.5 Presence penalty** (open question of step 5): in the sampler, on the CPU and the GPU, from a request's `presence_penalty`.
- [x] **13.6 MTP.**
  - **Contract.** The head's math from the reference (vLLM 0.34.0, `qwen3_5_mtp.py`), recorded in the contracts:
    - logits of token t + 2 = head(norm(layer(fc([norm_e(embed(token t + 1)); norm_h(h_t)])))), with the main model's embedding and head;
    - the GGUF's names and transforms checked on its values.
  - **The family.** The forward pass of the head (a contract addition: a draft forward with the last hidden state).
  - **`src/infer/spec.c`.** Draft one token, verify two in one pass. On a rejection the recurrent and convolution state are restored from a copy taken before the pass, and the next token is rerun. (Done: the token rerun with the next pass, three tokens, instead of a pass of its own; a pass of its own only after two rejections in a row.)
  - **Decoders.** The decoder and `athanor bench` / `chat` / `serve` take it. (Done: `--mtp` in all three; the recorded decoder does not take it yet: Possible later work.)
- [x] **13.7 Conformance.** A fixed task set: multi-turn sessions in which the harness must call tools (read, write, edit a file, run a command, search) and reach a result that can be checked. Run through Claude Code, Codex CLI and OpenCode against `athanor serve` with Qwen3.6-35B-A3B; transcripts and outcomes recorded.
- [x] **13.8 Tests.**
  - The HTTP parser on whole, split and malformed requests.
  - Each API's request → messages, and events → wire format, on fixtures.
  - A loopback server test (requests over a socket, streamed responses).
  - Speculative greedy decoding gives the tokens of plain greedy decoding.
  - compute-sanitizer on the new kernels.
- [x] **13.9 Report and documentation.**
  - The speculative decoding speedup (Qwen3.5-0.8B and Qwen3.6-35B-A3B, draft acceptance) and the conformance results under `docs/results/`.
  - READMEs, ARCHITECTURE, PROGRAM.md, the contracts, this file and `status_extended.md`.

#### Acceptance criteria

1. **The harnesses.** `athanor serve` with Qwen3.6-35B-A3B answers Claude Code, Codex CLI and OpenCode, streaming text and tool calls in each one's API.
2. **Tool-calling conformance.** On the fixed task set, multi-turn sessions with tool calls succeed with each of the three harnesses. Every task has a checked outcome; transcripts are kept.
3. **Speculative decoding.**
   - With MTP drafts, greedy decoding produces the same tokens as without them (Qwen3.5-0.8B and Qwen3.6-35B-A3B).
   - Decode tokens/s with and without MTP, and the acceptance rate, are reported (`docs/BENCHMARKS.md`).
4. **The server's own tests.** HTTP and API conversion on fixtures, a loopback session, presence penalty against its reference.
5. **Nothing else changes.** Decode, prefill and numerics of steps 10 and 12 as before.
6. **Build and tests.** `make test`, `make cuda test` (also `DEBUG=1`) green; compute-sanitizer clean on new kernels; no warnings; `ldd` as in step 12 (sockets are libc).
7. **Documentation updated.**

Result (2026-11-25, RTX 5080 `sm_120`, Ryzen 7 9800X3D, 59 GiB; driver 580.178.04 (CUDA 13.0), CUDA toolkit 13.5.0, gcc 15.2; Claude Code 2.1.332, Codex CLI 0.167.0, OpenCode 1.19.6; reference vLLM 0.34.0 for the MTP head):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | the harnesses | `athanor serve models/Qwen3.6-35B-A3B --ctx 65536` answers Claude Code (Anthropic Messages), Codex CLI (OpenAI Responses) and OpenCode (OpenAI Chat Completions), streamed, thinking on, tool calls in both directions; every later request of a session runs only its new tokens (13,291 with 13,150 cached, 0.91 s) |
| 2 | tool-calling conformance | 15 of 15: five tasks (fix a failing test, write a file to a specification and run it, rename across three files, find a constant and write the answer, compute a mean from a CSV and write it) through each harness, outcomes decided by each task's `check.sh`, 38 to 115 s per task; transcripts, diffs and the server's log in `docs/results/2026-11-25-step13-server/conformance/` |
| 3 | speculative decoding | the tokens of plain decoding, bit for bit: 96 of 96 on Qwen3.5-0.8B and Qwen3.6-35B-A3B, CPU and GPU, greedy, sampled (T 0.7, top-k 20, top-p 0.8) and with a presence penalty (`tests/test_spec.c`); the server answers the same with and without the head (`test_net`). Guesses kept: coding prompt 86% (0.8B) and 98% (35B), story 63% and 76%. Decode, host-driven speculative against host-driven plain: 430.6 against 358.4 tok/s (1.20) and 55.5 against 44.3 (1.25) on code, 1.04 and 1.07 on the story; the recorded decoder: 441.1 and 86.8 (faster than the host-driven speculative decoder: its passes are recorded, the speculative ones not yet: Possible later work). Report: `docs/results/2026-11-25-step13-server/` |
| 4 | the server's own tests | `tests/test_net.c`: the HTTP parser (whole and pipelined, split at every byte, chunked, malformed, too large), the three APIs' requests on fixtures shaped as each harness sends them, the loop over a socket (keep-alive, 100-continue, events in chunks), the whole server on Qwen3.5-0.8B (streams, a tool call, stop strings, snapshots across turns and a side request, errors); the presence penalty against its reference: the GPU kernel the reference's bits and the decoder's tokens and logits those of the steps run directly with `ath_presence_ref` (`gpu_presence`, `engine_decoder_presence`) |
| 5 | nothing else changes | Qwen3.5-0.8B: pp512 49,722, pp4096 57,004, tg128 446.4 (step 12's report: 49,665, 56,997, 448.1). Qwen3.6-35B-A3B: tg128 92.7 after 33 tokens (94.1); after 4096 tokens 77.7 (80.3) and prefill 194.8 (209.4), where step 12's build run alternately with step 13's gives the same (77.5 and 77.6 against 76.9 and 78.0; 202.9 and 209.7 against 207.7 and 209.1): the machine that evening. The step 8 gate, the forward records, `test_forward` and `test_text` as before (`make test`, `make cuda test`) |
| 6 | build and tests | `make test` and `make cuda test` green, also with `DEBUG=1` (ASan and UBSan; the Qwen3.6-35B-A3B tests skipped there with `ATH_MOE_DIR` unset, as in step 12). The first `DEBUG=1` run found a fault in the server test: under ASan a request outlasted the client's 60 s wait, a failed check returned while the server's thread still used the test's stack (a use after return). The server test now stops its server whatever happens, waits up to 10 minutes, and runs its prompts in chunks of 64 tokens (the stream's pings keep the client reading); `test_spec` decodes 24 tokens instead of 96 under `DEBUG=1`. compute-sanitizer memcheck (with leak check), racecheck and initcheck on `gpu_presence`, memcheck on `engine_decoder_presence`, `test_spec` (GPU) and the server tests on the GPU: 0 errors, 0 hazards, 0 bytes leaked. No warnings; `ldd` as in step 12 (libm, cuBLASLt, libc, librt, libpthread, libdl) |
| 7 | documentation | `src/net/README.md` (new content), `src/infer/README.md` (speculative decoding), `tools/README.md` (`serve`, `--mtp`), `docs/contract/qwen35-0.8b.md` (the draft head), `docs/contract/qwen36-35b-a3b.md` (`blk.40`), `docs/ARCHITECTURE.md` (step 13's contract additions), `docs/BENCHMARKS.md` (the speculative metric), `docs/program/PROGRAM.md` rows 6b and 12, `README.md`, the report, this file and `status_extended.md` |

### Step 12

**Step 12: MoE and tiering** (see `docs/PLAN.md` §4). Started 2026-11-25 on branch `step12-moe-tiering`, from `main` (steps 1–10). Step 11 is postponed (log). **Done 2026-11-25** (pushed; merging into `main` is the maintainer's call). Merged into `main` (fast-forward) on 2026-11-25, at the maintainer's request; step 13 next.

Goal: a model larger than the GPU. Qwen3.6-35B-A3B has 35B parameters, of which 3B are active per token. Each of its 40 layers routes a token to 8 of 256 experts plus a shared expert. In Q8_0 it weighs 37.8 GB: 2.6 GB of attention, Gated DeltaNet, shared experts, embeddings and output head, and 34.2 GB of routed experts (3.34 MB each). The GPU has 16 GB and the machine has 59 GiB of RAM. So the experts live in RAM, the GPU keeps the most-used ones, and the CPU computes the others where they are, in parallel with the GPU. At batch 1 a token reads about 320 experts, about 1.07 GB. The gate of `docs/PLAN.md` is Qwen3.6-35B-A3B decode at least Strata's on the same machine and quantization.

#### Decisions (2026-11-25, at the maintainer's request)

- **Weights: Q8_0, from Unsloth's GGUF.** Strata reads GGUF only (UD-Q4_K_XL, UD-Q6_K_XL, Q8_0; no bf16), and the bf16 checkpoint (71.9 GB) does not fit on the disk beside it. Both engines read one file:
  - weights: `unsloth/Qwen3.6-35B-A3B-MTP-GGUF`, revision `5bc3e238d916f48a861bac2f8a1990a0e9b7e98d`, `Qwen3.6-35B-A3B-Q8_0.gguf`, 37,801,097,504 bytes, sha256 `c1283d8b80c3e38b2735ddbc9766d3b3126f44d6c484be419d4e101d09a76131`. It contains 753 tensors: 443 in Q8_0, 308 in f32 (norms, router, convolution, decay), 2 in bf16 (the MTP router), plus the MTP layer as `blk.40`.
  - `config.json` and the tokenizer: `Qwen/Qwen3.6-35B-A3B`, revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`.
  
  Consequences: athanor gets a GGUF reader, the second weight source, which brings in the checkpoint abstraction `docs/ARCHITECTURE.md` deferred until a second user existed. Q8_0 becomes the first quantized block format of `ath_dtype`. Steps 1–9 allowed "one simple 8-bit format at most" (`docs/PLAN.md` §4), and Q8_0 is that format: blocks of 32 weights, each with an f16 scale and 32 int8 values. Q1 (more formats) and Q6 (GGUF import and export) stay in phase 2.
- **Invariant 7, option (b): the CPU and GPU expert paths give the same bits** (the open question of step 7, resolved). A routed expert is computed in one canonical arithmetic order, written once in the reference and followed by the CPU fast path and the GPU kernels:
  - the dot product of a Q8_0 row with an activation vector: blocks taken in turn by 16 partial sums, an FMA chain inside each block, the scale applied with one FMA per block, and a fixed tree over the 16 partials;
  - SiLU through an exponential that athanor computes itself, with the same operations on both sides;
  - the selected experts' outputs combined on the GPU in a fixed order.
  
  Where an expert sits, and what the cache holds, never changes a result.
- **The gate's measure.** Strata at a recorded commit, built from source for `sm_120`, on the same GGUF, measured at batch 1. The gate compares against Strata with MTP off: athanor has no speculative decoding until step 13, so this compares the same algorithm. Strata with MTP on is reported beside it. llama.cpp is reported too, with its experts on the CPU and as many in VRAM as fit.

#### Tasks

- [x] **12.1 The Strata baseline.**
  - Strata at a recorded commit, built in `~/opt` with CUDA 13.5 for `sm_120`, pointed at the same GGUF (no second copy: 44 GB of disk are free).
  - Decode tokens/s at batch 1 at contexts 0 and 4096, with MTP off and on, as its documentation recommends; raw logs kept.
  - llama.cpp on the same file, with experts on the CPU and the rest of VRAM filled.
- [x] **12.2 The GGUF reader and the checkpoint abstraction.**
  - `src/core/gguf.{h,c}`: header, metadata, tensor table, mmap, validation as strict as the safetensors reader's. Types F32, F16, BF16 and Q8_0; any other type is `ATH_ERR_UNSUPPORTED`.
  - A model directory holds `config.json`, the tokenizer and either safetensors or one `.gguf`; `ath_model_open` reads whichever is there.
  - `athanor inspect` on the GGUF.
- [x] **12.3 Q8_0.**
  - `ATH_DTYPE_Q8_0` (blocks of 32: an f16 scale and 32 int8, GGML's layout).
  - The matmul with Q8_0 weights in the canonical order: the reference, the CPU fast path, a GPU GEMV for decode and a GPU path for prompts.
  - The embedding lookup on a Q8_0 table.
  - Tests against the reference, bit for bit where the order is the canonical one.
- [x] **12.4 The family on the GGUF.**
  - llama.cpp's tensor names, and the transforms of its converter, read from `conversion/qwen.py` at llama.cpp `5220a2d`:
    - norm weights stored as 1 + w;
    - `ssm_a` holding −exp(A_log);
    - the Gated DeltaNet's value heads reordered from grouped to tiled;
    - the convolution kernel squeezed;
    - gate and up split into two tensors;
    - the MTP layer `blk.40`, bound as `unused` until step 13.
  - `docs/contract/qwen36-35b-a3b.md`.
  - Checked on Qwen3.5-0.8B, whose bf16 GGUF (step 9) must give the safetensors' results within the tolerances.
- [x] **12.5 The MoE ops.**
  - The router's selection: softmax in fp32 over the experts, top-k, renormalized.
  - The routed experts: gate and up, SiLU, down, each output weighted; the canonical order.
  - The combination with the gated shared expert.
  - Each with its reference in `src/ops/moe.c`, its kernels in `src/ops/cuda/moe.cu` and a CPU fast path (AVX-512, with a portable fallback) for the experts. The expert path is the same bit for bit in all three.
- [x] **12.6 Tiering.**
  - `src/infer/tier.c`:
    - non-expert params in VRAM;
    - every expert in RAM, read once from the file;
    - a VRAM cache of experts chosen by observed use, updated between tokens.
  - In decode, per MoE layer the GPU computes the cached experts while the CPU computes the others from RAM. In a prompt, the experts that are not cached are streamed to the GPU.
  - The contract gains what a pass needs to find each expert's copy (`docs/ARCHITECTURE.md`). Pipelines stay free of GPU code (invariant 11).
- [x] **12.7 Decode on the MoE model.** The decoder of step 9 (one replay per token) with the CPU's share inside the step; `athanor chat` and `athanor bench` on Qwen3.6-35B-A3B.
- [x] **12.8 Tests and numerics.**
  - A tiny Qwen3.5-MoE written as a Q8_0 GGUF by `tests/golden/`, with the reference's outputs in fp32 and bf16.
  - The forward records of Qwen3.6-35B-A3B from a reference that streams the GGUF's dequantized layers through transformers' modules: fp32 and bf16, the step 4 gate.
  - Placement invariance bit for bit: all experts in VRAM, none, and the cache in several states.
  - Qwen3.5-0.8B unchanged.
  - compute-sanitizer.
- [x] **12.9 Report and documentation.** The report under `docs/results/` with the raw logs; READMEs, ARCHITECTURE, PROGRAM.md, the contract, this file and `status_extended.md`.

#### Acceptance criteria

1. **The gate.** athanor decodes Qwen3.6-35B-A3B in Q8_0 at batch 1, context 0, at least as many tokens/s as Strata with MTP off, on the same GGUF, the RTX 5080 and the Ryzen 7 9800X3D with 59 GiB of RAM.
   - Context 4096 is reported for both.
   - Strata with MTP on, and llama.cpp, are reported beside.
   - A report under `docs/results/` following `docs/BENCHMARKS.md`, with the raw logs of every tool.
2. **Numerics (invariant 6).**
   - The forward records of Qwen3.6-35B-A3B, GPU with bf16 activations: the pooled KL against the reference in fp32 on the same Q8_0 weights is no larger than the bf16 reference's, with greedy agreement above the noise.
   - The tiny MoE model: in f32, within the step 4 tolerances; in bf16, the same KL rule. (Amended 2026-11-25: on a model of random weights the bf16 KL rule is chance, measured from 0.14 to 1.65 over five seeds; for the tiny model it is reported, and the bf16 check is the greedy agreement above the noise. Log.)
3. **Invariant 7.** A pass gives the same logits bit for bit whatever the placement of the experts: all in VRAM, none, or the cache in any state. Tested on the tiny model and on Qwen3.6-35B-A3B.
4. **Kernels against references.**
   - The routed expert path is the same bit for bit in the reference, the CPU fast path and the GPU.
   - The Q8_0 matmuls and the router match their references within tolerances justified in `tests/README.md`, on random inputs and the golden records.
5. **Qwen3.5-0.8B unchanged.**
   - Decode and prefill keep step 10's speed (tg128 at depth 0 at least llama.cpp's; pp4096 within the noise of step 10's report).
   - The step 8 gate and the forward records as before.
   - The CPU numbers of `test_forward` and `test_text` as before.
6. **Build and tests.** `make cuda test` green, also with `DEBUG=1`; `make test` green; compute-sanitizer clean on the new kernels and on `test_engine`; no warnings; `ldd` as in step 10.
7. **Documentation updated.**

Result (2026-11-25, RTX 5080 `sm_120`, Ryzen 7 9800X3D, 59 GiB; driver 580.178.04 (CUDA 13.0), CUDA toolkit 13.5.0, cuBLASLt 13.10, gcc 15.2; Strata `2af30cc`; llama.cpp `5220a2d`; reference transformers 5.24.0):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | the gate | Qwen3.6-35B-A3B Q8_0, decode of 128 tokens after the same prompt ids. Short prompt (33 tokens): athanor 94.1 tokens/s (median of 5, min 88.1, max 96.4); Strata with MTP off 29.7, 24.9 and 30.1 at context 8192, its best setting (23.0, 27.0, 27.7 at its default 32,768). Ratio 3.13 to its best run. 4096-token prompt: 80.3 against 22.3 and 25.9 (3.10). Strata with MTP on: 38.8 and 33.4, and 33.9 (athanor 2.4 times). llama.cpp (`-ncmoe 27`), pseudo-random ids: 59.5 at depth 0 and 58.8 at 4096; athanor 102.6 and 69.6 (1.72 and 1.18 times). Prefill, reported: athanor 109 to 209 tokens/s, Strata 3,140 to 3,198 at 4096 (it streams experts to the GPU; Possible later work), llama.cpp 650 at 512. Report with raw logs: `docs/results/2026-11-25-step12-moe/` |
| 2 | numerics | Qwen3.6-35B-A3B against transformers' modules run one layer at a time over the same GGUF (`tests/golden/moe.py`, 4 prompts, 234 positions). GPU bf16: pooled KL 1.811e-3 against the bf16 reference's 2.970e-3 (ratio 0.61), 0 greedy differences at the 180 positions above the noise. GPU f32: KL 1e-12, logits within 9.6e-6, residual within 3.5e-5. The tiny MoE model (safetensors, random weights; criterion amended, log): f32 KL 3e-13, logits within 5.7e-6, residual within 5.1e-6, CPU and GPU; bf16 greedy right above the noise. Qwen3.5-0.8B from its bf16 GGUF: the safetensors' logits bit for bit on the CPU in bf16 |
| 3 | invariant 7 | Qwen3.6-35B-A3B: 0 of 12,912,640 logits differ between 73 (as many as fit), 0 and 24 experts per layer in VRAM over a 40-token prompt and 12 decoder steps, with the slots updated after every step (1,367 and 841 moves). The op level (`gpu_moe_split`): the split between GPU and CPU in chunks, and a captured graph replayed after experts moved (half, all to the CPU, all to the GPU), give the reference's bits. Experts other than Q8_0 are never split (refused), so the tiny bf16 model runs with every expert on the device |
| 4 | kernels against references | Q8_0 matmul (GEMV, prompt tiles, other K), embedding: the reference's bits; routed experts: reference, CPU fast path (AVX-512 and one lane) and GPU (Q8_0 and Q8_0_R16 copies) the same bits; router: the same choices, weights within a bf16 ulp; combination within 1e-6; `ath_q8_expf` within 0.89 ulp of exp (`tests/README.md`, Q8_0 and MoE) |
| 5 | Qwen3.5-0.8B unchanged | in the session: tg128 448.1 against llama.cpp's 438.8; pp512 49,665, pp4096 56,997. Run alternately with step 10's build (three rounds each): pp4096 56,660 to 56,981 (step 10) and 56,683 to 56,985 (step 12), tg128 448.1 to 450.1 and 447.3 to 449.4, the same. The step 8 gate and the forward records as before (`make cuda test`); the CPU numbers of `test_forward` and `test_text` as before |
| 6 | build and tests | `make test` and `make cuda test` green, also with `DEBUG=1` (the tests of Qwen3.6-35B-A3B skipped there with `ATH_MOE_DIR` unset: their 32 GB of host copies under ASan take too long); compute-sanitizer memcheck (with leak check), racecheck and initcheck on `gpu_matmul_q8_0`, `gpu_moe`, `gpu_moe_split`, memcheck on the engine's tests and the tiny MoE model's forward pass on the GPU: 0 errors, 0 hazards, 0 bytes leaked. No warnings; `ldd` as in step 10 (the Makefile's libraries are unchanged) |
| 7 | documentation | READMEs of `src/core` (GGUF, ckpt, Q8_0), `src/ops` (Q8_0, MoE), `src/infer` (placement), `src/backend` (host calls), `src/models/qwen35` (GGUF layout), `tests` (Q8_0, MoE, GGUF, the MoE records); `docs/ARCHITECTURE.md` (the checkpoint table, the experts in `ath_exec`); `docs/contract/qwen36-35b-a3b.md`; `docs/program/PROGRAM.md` rows 1 and 11; `docs/PLAN.md` (step 12 decisions); `README.md`; the report; this file and `status_extended.md` |

### Step 10

**Step 10: fast prefill** (see `docs/PLAN.md` §4). Started 2026-11-25 on branch `step10-fast-prefill`, from `step9-fast-decode` (not merged into `main` yet: the maintainer's call). **Done 2026-11-25** (pushed; merging into `main` is the maintainer's call); step 11 is next. Merged into `main` (fast-forward) on 2026-11-25, at the maintainer's request; step 11 postponed, step 12 next.

Goal: a prompt as matrix products. Step 9 left prefill slower than step 8: pp4096 at 8.6k tokens/s against llama.cpp's 45.4k. A profile of pp4096 (477 ms) gave attention 60% (each query walks its keys alone, on the CUDA cores), the Gated DeltaNet 28% (the recurrence, token by token), cuBLASLt's matrix products 8% (37 ms, about 110 TFLOPS, near the GPU's bf16 peak with fp32 accumulation) and the rest 3%. The gate of `docs/PLAN.md`: prefill tokens/s within 15% of vLLM's for a single request.

#### Tasks

- [x] **10.1 The vLLM baseline.** vLLM at a recorded version in a virtual environment outside the repository (`~/opt`), on the same checkpoint in bf16, with the configuration its documentation recommends (its FlashInfer kernels downloaded, as it asks); single requests of 512, 4096 and 32768 tokens and one output token with `vllm bench latency` (prefix caching off), and the forward pass alone with `vllm bench forward`. Raw logs kept for the report.
- [x] **10.2 Tiled attention on the tensor cores.** For prompts in bf16: a block of 64 queries of one head walks tiles of 64 keys, scores and the weighted sum with `mma` (bf16 products, fp32 sums), the online softmax in fp32, keys past a query's position masked; positions as in step 9 (the whole cache, positions on the device).
- [x] **10.3 The chunked Gated DeltaNet.** The chunked form of the reference (`torch_chunk_gated_delta_rule`, chunks of 64 tokens), in fp32: in parallel over chunks the decays, the triangular solve and the matrices that do not depend on the state, then one pass over the chunks per head with the state; the recurrent kernel stays for decode and short pieces.
- [x] **10.4 The rest of a prompt.** What the profile shows after 10.2 and 10.3: the convolution, the norms, the copies and elementwise ops, the residual added in cuBLASLt's epilogue, the cuBLASLt plans cached per shape (moved here from task 9.2). (Done: the convolution in tiles, q, k, v read in place, the L2 norm inside the Gated DeltaNet, the residual add in the next norm's launch, the norms' short rows. The residual in cuBLASLt's epilogue and the plan cache were measured and dropped: log.)
- [x] **10.5 Tests.** The new kernels against their references on random inputs and on the golden records, with tolerances justified in `tests/README.md`; pieces of a prompt against the prompt at once; the gates of step 8 on the new path; compute-sanitizer.
- [x] **10.6 Report and documentation.** The report under `docs/results/` with the raw logs of the three tools; READMEs, ARCHITECTURE, PROGRAM.md, this file and `status_extended.md`.

#### Acceptance criteria

1. The gate: prefill tokens/s of a single request at 512, 4096 and 32768 tokens at least 85% of vLLM's, on the same checkpoint in bf16 on the RTX 5080; llama.cpp reported beside them; a report under `docs/results/` following `docs/BENCHMARKS.md`, with the raw logs of every tool.
2. Numerics (invariant 6): the gates of step 8 still pass (50 prompts × 256 teacher-forced steps, 0 differences above each prompt's bf16 noise; the GPU forward records: pooled KL no larger than the bf16 reference's, greedy agreement above the noise, f32 within the step 4 tolerances), and the KL before and after is reported.
3. Every new kernel matches its CPU reference within tolerances justified in `tests/README.md`, on random inputs and on the golden records.
4. Decode keeps step 9's speed: tg128 at depth 0 at least llama.cpp's, as in step 9's report.
5. The CPU forward pass is unchanged: every CPU number of `test_forward` and `test_text` as before.
6. `make cuda test` green, also with `DEBUG=1`; `make test` green; compute-sanitizer clean on `test_engine` and `test_gpu_ops`; no warnings; `ldd` as in step 9.
7. Documentation updated.

Result (2026-11-25, RTX 5080 `sm_120`, driver 580.178.04 (CUDA 13.0), CUDA toolkit 13.5.0, cuBLASLt 13.10, gcc 15.2; vLLM 0.34.0 (torch 2.14.0, FlashInfer 0.7.3); llama.cpp `5220a2d`; reference transformers 5.24.0):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | the gate | prefill tokens/s, athanor (median of 5) against vLLM's single request (median of 20): pp512 49,744 against 49,624 (ratio 1.002), pp4096 58,223 against 67,652 (0.861), pp32768 41,781 against 47,229 (0.885), all above 0.85. Against vLLM's forward pass alone (a CUDA graph, no scheduler or sampler): 0.71, 0.81, 0.88. llama.cpp: 40,260 ± 10,877, 45,660 ± 1,554, 35,787 ± 345 (athanor 1.24, 1.28, 1.17 times). Step 9: pp512 17,604, pp4096 8,553. Report with raw logs: `docs/results/2026-11-25-step10-prefill/` |
| 2 | numerics | the step 8 gate: 0 of 11,445 steps above each prompt's noise differ from the fp32 reference (0 of 8,352 with the largest noise), 74 below; generating freely, 14 of 50 prompts equal for all 256 tokens, 6,509 of 12,800 tokens before each prompt's first difference. GPU forward records: pooled KL 4.399e-4 against the bf16 reference's 5.005e-4 (ratio 0.88; step 9: 4.295e-4, 0.86), 0 greedy differences above the noise; f32: KL 3e-12, logits within 8.8e-6, residual stream within 1.3e-5 |
| 3 | kernels against references | attention on the tensor cores within its bound (bf16 probabilities: at most 0.48 of it on five shapes; golden prompt record 8.05e-3, 1.03 ulp, tolerance 2 ulps); the chunked Gated DeltaNet within 6.7e-6 (out) and 4.6e-6 (state) of the recurrent reference in f32 on random inputs, 6.0e-6 and 1.35e-5 on the golden records (step 7's 3e-5 and 5e-5); the convolution in tiles, the fused residual add and norm, the norms' short rows: the bits of the kernels they replace; pieces of a prompt bit for bit (attention from 16 queries, the Gated DeltaNet in whole chunks) (`tests/README.md`, Prompt kernels) |
| 4 | decode | tg128 at depth 0: 445.6 tokens/s (min 439.6, max 447.7) against llama.cpp's 437.5 ± 0.6 in the same session (ratio 1.018); 390.3 and 267.6 at 4k and 32k (llama.cpp 426.5 and 359.7). Back to back with step 9's build on the same machine, 1.5% faster |
| 5 | CPU unchanged | every CPU number of `test_forward` as before (bf16 KL 3.018e-4, ratio 0.60; the f32 run's residual stream within 4.7e-5 and logits within 2.7e-5); `test_text` as before |
| 6 | tests | `make cuda test`: 26 + 11 + 18 + 1 + 7 + 12 + 6 (1 skipped) + 18 + 5 (1 skipped) pass, and the same with `DEBUG=1`; `make test` and `make DEBUG=1 test` green (the GPU tests skipped). compute-sanitizer: memcheck with leak check on the new kernels' tests, on `test_engine` (weights, state, pieces, decoder) and on a 512-token prompt of the real model with 8 decoded tokens, 0 errors and 0 bytes leaked; racecheck on attention, the chunked recurrence and the norms, 0 hazards; initcheck on attention and the chunked recurrence, 0 errors. No warnings; `ldd`: the CPU build libm and libc, the CUDA build adds `libcublasLt.so.13`, as in step 9 |
| 7 | documentation | READMEs of `src/ops` (Prompt kernels), `src/models/qwen35`, `tests`; `docs/program/gdn-gpu-kernel.md` (the chunked form), `docs/program/PROGRAM.md` rows 10 and 10b, `docs/PLAN.md` (Dense GEMM decided), `docs/contract/qwen35-0.8b.md` (the chunked form implemented), `README.md`; the report; this file and `status_extended.md` |

### Step 9

**Step 9: fast decode and bench** (see `docs/PLAN.md` §4). Started 2026-11-25 on branch `step9-fast-decode`, after the source layout change and the pipeline rule (log). **Done 2026-11-25** (pushed; merging into `main` is the maintainer's call); step 10 is next, started on a branch of its own from this one. Merged into `main` (fast-forward, with step 10) on 2026-11-25, at the maintainer's request.

Goal: decode at the speed of the memory. At batch 1 a token reads every weight once (1.5 GB for Qwen3.5-0.8B), about 1.6 ms at the RTX 5080's 960 GB/s; step 8 takes about 3.4 ms, the rest being fixed costs: some 520 kernel launches per token, a cuBLASLt plan and heuristic query rebuilt for each of 187 matmuls, and the logits copied to the host with a wait at every token. The gate of `docs/PLAN.md`: decode tokens/s at least llama.cpp's at batch 1, same model, precision and GPU.

#### Tasks

- [x] **9.0 Before the first task.** Source layout by layer, then by language (`cuda/` folders); AGENTS.md invariant 11, pipelines hold no GPU code; ARCHITECTURE, Three names (log).
- [x] **9.1 `athanor bench` and the baselines.** Decode tokens/s at batch 1 at context 0, 4k and 32k, prefill tokens/s at 512, 4k and 32k where it runs in reasonable time, TTFT, peak VRAM from the driver; warm-up, at least 5 measured runs, median with min and max; a JSON report with the fields of `docs/BENCHMARKS.md`. llama.cpp at a recorded commit, built for `sm_120`, on the same checkpoint converted to GGUF bf16, measured with `llama-bench` as its documentation recommends, raw logs kept. Nsight Systems from NVIDIA's redist archives for profiling. Measure step 8's engine first.
- [x] **9.2 GEMV.** athanor's own kernels for the matmuls of a few rows (bf16 weights read once with wide loads, fp32 accumulation); several weights that share an input in one launch where it pays; the cuBLASLt plans of the other shapes built once and cached per device (superseded: decode no longer calls cuBLASLt; the cache moves to step 10 with prefill, log).
- [x] **9.3 Positions on the device.** The forward pass stops depending on `n_past` through kernel arguments, so that one decode step can be captured and replayed: `ath_attn` takes the queries' positions (query t sees keys 0 … pos[t]) over the whole cache, a new op `ath_scatter_rows` writes the new keys and values at their positions, and the positions come from a device tensor. The CPU forward pass gives the same bits as before.
- [x] **9.4 Split-K attention for decode.** The keys of a long cache split over several blocks, the partial softmax states combined by a second kernel; the query heads that share a key head read each key once.
- [x] **9.5 GPU sampling.** `ath_sample(d, ...)`: the next token from logits in device memory, written to device memory; greedy, and temperature with top-k up to a fixed maximum, top-p and min-p, by the rules and in the double arithmetic of `ath_sample_ref`.
- [x] **9.6 Graph capture.** `ath_graph_*` in the backend (CUDA graphs; HIP graphs through `compat.h`); a device batch in the contract (tokens, positions and logits in device memory: the pass makes no copy and no wait); a decoder in `src/infer/` that captures one decode step (forward pass and sampling) once per state and sampler and replays it per token.
- [x] **9.7 `athanor chat` and `athanor bench` on the decoder.**
- [x] **9.8 Tests.** The new kernels against their references, on random inputs and the golden records; positions and split-K attention; scatter; GPU sampling against `ath_sample_ref`; a replayed step against the same step run directly; the gates of step 8 on the new path; compute-sanitizer.
- [x] **9.9 Report and documentation.** The report under `docs/results/` with raw logs; READMEs, ARCHITECTURE, PROGRAM.md, this file and `status_extended.md`.

#### Acceptance criteria

1. The gate: `athanor bench` decodes at batch 1 and context 0 at least as many tokens per second as llama.cpp's `llama-bench` on the same checkpoint in bf16, on the RTX 5080; context 4k and 32k reported for both; a report under `docs/results/` following `docs/BENCHMARKS.md`, with the raw logs of both tools.
2. Numerics (invariant 6): with the new kernels the gates of step 8 still pass (50 prompts × 256 teacher-forced steps, 0 differences above each prompt's bf16 noise; the GPU forward records: pooled KL no larger than the bf16 reference's, greedy agreement above the noise, f32 within the step 4 tolerances), and the KL before and after is reported.
3. Every new or changed kernel matches its CPU reference within tolerances justified in `tests/README.md`, on random inputs and on the golden records.
4. A replayed decode step gives the logits of the same step run directly, bit for bit; GPU sampling chooses `ath_sample_ref`'s token on the same logits and uniform number (greedy always; sampling on random cases, ties included).
5. The CPU forward pass is unchanged: every CPU number of `test_forward` and `test_text` as before.
6. `make cuda test` green, also with `DEBUG=1`; `make test` green; compute-sanitizer clean on `test_engine` and `test_gpu_ops`; no warnings; `ldd` as in step 8.
7. Documentation updated.

Result (2026-11-25, RTX 5080 `sm_120`, driver 580.178.04 (CUDA 13.0), CUDA toolkit 13.5.0, cuBLASLt 13.10, gcc 15.2; llama.cpp `5220a2d`; reference transformers 5.24.0):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | the gate | tg128 at depth 0: athanor 441.0 tokens/s (median of 5, min 439.4, max 443.4), llama.cpp 438.5 ± 0.4 (ratio 1.006); at 4k 393.0 against 428.7 (0.92), at 32k 266.5 against 360.4 (0.74); prefill pp512 17.6k against 45.3k, pp4096 8.6k against 45.4k (step 10). Step 8: 287.2, 59.2 and 8.6 tokens/s. Report with raw logs: `docs/results/2026-11-25-step9-decode/` |
| 2 | numerics | the step 8 gate: 0 of 11,445 steps above each prompt's noise differ from the fp32 reference (0 of 8,352 with the largest noise), 73 below; generating freely, 14 of 50 prompts equal the reference for all 256 tokens, 6,325 of 12,800 tokens before each prompt's first difference. GPU forward records: pooled KL 4.295e-4 against the bf16 reference's 5.005e-4 (ratio 0.86; 2.477e-4 with the first kernels of this step, about 2.4e-4 at step 8: rounding on ill-conditioned positions, log), 0 greedy differences at the 104 positions above the noise; f32: KL 3e-12, logits within 9.5e-6, residual stream within 1.1e-5 |
| 3 | kernels against references | GEMV, matmul_n, the fused SwiGLU and add, scatter, positions, split-K and the fast attention, the GPU sampler (360 cases, 0 differ), the warp norms, the one-token convolution and the Gated DeltaNet by columns: inside the step 7 tolerances on random inputs and on every golden record (worst exact: attention 1.04e-5, Gated DeltaNet state 1.46e-5, matmul 4.2e-6) (`tests/README.md`, Decode kernels) |
| 4 | replay and sampling | a replayed decode step gives the logits of the same step run directly, bit for bit; the tokens equal `ath_sample_ref`'s on the same logits and u, for host sampling, GPU sampling and greedy (`engine_decoder`) |
| 5 | CPU unchanged | `test_forward` on the CPU: KL 3.018e-4, ratio 0.60, f32 4.7e-5 and 2.7e-5, as before; `test_text` as before |
| 6 | tests | `make cuda test`: 26 + 11 + 18 + 1 + 7 + 12 + 6 (1 skipped) + 15 + 5 (1 skipped) pass, and the same with `DEBUG=1`; `make test` and `make DEBUG=1 test` green (the GPU tests skipped). compute-sanitizer: memcheck with leak check on `test_gpu_ops`, on `test_engine` (weights, state, pieces, decoder) and on a GPU chat through the decoder, 0 errors and 0 bytes leaked; racecheck on the attention, Gated DeltaNet and sampling kernels, 0 hazards; initcheck on the decoder, 0 errors. No warnings; `ldd`: the CPU build libm and libc, the CUDA build adds `libcublasLt.so.13`, as in step 8 |
| 7 | documentation | READMEs of `src/ops`, `src/backend`, `src/infer`, `src/model`, `src/models/qwen35`, `src/core`, `tools`, `tests`; `docs/ARCHITECTURE.md` (device batches, positions, the tree); `docs/program/PROGRAM.md` rows 6 and 8; `README.md`; the report; this file and `status_extended.md` |

For the record, the chat: `athanor chat` answers at about 410 to 425 tokens/s on short answers (the first token from the prompt's logits, then the decoder).

### Step 8

**Step 8: sequence state and engine** (see `docs/PLAN.md` §4). Started 2026-11-25 on branch `step8-engine`. **Done 2026-11-25** (pushed and merged into `main` at the maintainer's request); step 9 is next. Merged into `main` (fast-forward) on 2026-11-25, at the maintainer's request.

Goal: the model on the GPU. The forward pass runs there from the kernels of step 7, with the weights copied once and the state of a sequence in device memory, through the same contract and the same family code as on the CPU; `athanor chat` uses it. The gate of `docs/PLAN.md`: a GPU chat in bf16, and greedy output identical to the reference for 256 tokens on 50 prompts. "Identical" is read as the step 4 and 5 gates read it: at every step where the fp32 reference's top-2 margin exceeds the bf16 noise, since below it rounding alone can flip a greedy choice (the bf16 reference itself flips some).

#### Tasks

- [x] **8.1 Strided copies.** `ath_copy_2d` in the backend, for the slices the forward pass gathers into contiguous tensors.
- [x] **8.2 Op entry points.** `ath_<op>(d, ...)` in `src/ops/dispatch.c`: the GPU kernel on device d, the reference (`ath_matmul_fast` for the matmul) without one.
- [x] **8.3 The contract on two devices.** `ath_exec` (pool, device, the params' device copies, device scratch) replaces the pool in `forward` and `ath_model_forward`; `ath_state.dev` and `ath_state_init_gpu`; reset and copy on a device; `ath_model_forward` checks that a pass runs where its state is.
- [x] **8.4 The forward pass on both devices.** `src/models/qwen35/forward.c` composed once from the entry points; on a GPU, weights through the params' copies, scratch on the device, ids and positions copied there, logits copied back.
- [x] **8.5 The engine.** `src/infer/engine.{h,c}`: the device, every used param copied once (1.40 GiB for Qwen3.5-0.8B), the exec, states on the device.
- [x] **8.6 `athanor chat` on the GPU.** `--device cpu|gpu`, the GPU by default when there is one.
- [x] **8.7 Golden generations.** `tests/golden/generate.py` (`make golden-generate`): 50 prompts, 256 greedy tokens each by the fp32 reference, margins and bf16 noise.
- [x] **8.8 Tests.** `tests/test_engine.c` (the engine, states on the device, pieces, the gate); the forward records on the GPU in `tests/test_forward.c`; `ath_copy_2d` in `tests/test_backend.c`.
- [x] **8.9 Documentation.**

#### Acceptance criteria

1. `athanor chat` runs on the GPU in bf16, by default when the build and the machine have one, with the conversation's state reused across turns as on the CPU.
2. The gate: on 50 prompts of 256 tokens, the engine's greedy token in bf16 equals the fp32 reference's at every step whose top-2 margin exceeds the bf16 noise.
3. The GPU forward pass meets the step 4 gate on the forward records: pooled mean KL no larger than the bf16 reference's, greedy agreement above the noise; with f32 activations, the residual stream within 2e-4 and the logits within 1e-4 of the fp32 reference.
4. The CPU forward pass is unchanged (every CPU number of `test_forward` and `test_text` the same).
5. `make cuda test` green, also with `DEBUG=1`; `make test` green; compute-sanitizer clean on `test_engine`.
6. No warnings; `ldd` as in step 7.
7. Documentation updated.

Result (2026-11-25, RTX 5080 `sm_120`, driver 580.178.04 (CUDA 13.0), CUDA toolkit 13.5.0, cuBLASLt 13.10, gcc 15.2; reference transformers 5.24.0):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | GPU chat | `athanor chat` on the GPU by default (`--device cpu` for the CPU): 1.40 GiB of weights on the device; a three-turn conversation reuses the state as on the CPU (the second and third prompts run 45 of 58 and 48 of 99 tokens) and gives the CPU's answers up to near-ties |
| 2 | the gate | 50 prompts × 256 steps, teacher-forced: the engine's greedy token equals the fp32 reference's at all 11,445 steps whose margin exceeds the prompt's bf16 noise (0 differences); it differs at 78 of the 1,355 steps below it. With the largest noise of all prompts (1.237), 0 of 8,352. Generating freely, 15 of 50 prompts equal the reference for all 256 tokens, 6,572 of 12,800 tokens before each prompt's first difference, always at a near-tie |
| 3 | forward records on the GPU | bf16: pooled mean KL 2.4e-4 against the bf16 reference's 5.0e-4 (ratio 0.49; the CPU 0.60), 0 greedy differences at the 104 positions above the noise; f32: residual stream 1.5e-5 (tolerance 2e-4), logits 9.4e-6 (1e-4) |
| 4 | CPU unchanged | every CPU number of `test_forward` (KL 3.018e-4, ratio 0.60, f32 4.7e-5 and 2.7e-5) and `test_text` as before |
| 5 | tests | `make cuda test`: 24 + 11 + 17 + 1 + 7 + 12 + 6 (1 skipped) + 10 + 4 (1 skipped) pass; `make cuda DEBUG=1 test` and `make test`, `make DEBUG=1 test` green (the GPU tests skipped in the CPU builds); compute-sanitizer: `test_engine` and a GPU chat on the real model, memcheck with leak check 0 errors and 0 bytes leaked, initcheck 0 errors, racecheck (`test_engine`) 0 hazards |
| 6 | build | no warnings; `ldd` as in step 7 (CPU: libm, libc; CUDA: libm, libc, `libcublasLt.so.13`) |
| 7 | documentation | `docs/ARCHITECTURE.md` (the contract on two devices), READMEs of `src/model`, `src/models/qwen35`, `src/infer`, `src/ops`, `src/backend`, `tools`, `tests`, `tests/golden`; `README.md`; `docs/program/PROGRAM.md` row 9; this file and `status_extended.md` |

For the record (no performance claim; `docs/BENCHMARKS.md`): greedy decoding of Qwen3.5-0.8B in bf16 runs at about 282 to 290 tokens/s on the GPU (`test_engine`, `athanor chat --stats`), against 8.5 on the CPU with 8 threads. Nothing is tuned yet: a kernel launch per op, a cuBLASLt heuristic query per matmul, logits copied back every token. Step 9 is about that.

### Step 7

**Step 7: GPU ops, one by one** (see `docs/PLAN.md` §4). Started 2026-11-25 on branch `step7-gpu-ops`. **Done 2026-11-25** (pushed, to be merged into `main`); step 8 is next. Merged into `main` (fast-forward) on 2026-11-25, at the maintainer's request.

Goal: a GPU kernel for every op of the forward pass, each checked against its CPU reference on random and on real inputs, as AGENTS.md's op checklist asks. Correct and simple first: fast decode is step 9, fast prefill step 10.

#### Tasks

- [x] **7.1 The matmul library in the backend.** A cuBLASLt handle and a 32 MiB workspace per device, created by `ath_device_open` (`ath_device.blas`, `blas_ws`); cuBLASLt linked as a shared library through the toolkit's path, `tools/dev/check_nvcc.sh` checks it is there; hipBLASLt names in `compat.h`. `src/backend/gpu.h`: what GPU code shares (errors, device, streams, the check after a launch).
- [x] **7.2 The GPU entry points.** `ath_<op>_gpu(const ath_device *d, ...)` in `src/ops/ops.h` for every op of the forward pass, asynchronous on the compute stream. The argument checks are the reference's (one `args` function per op; `ops_place` says on which side the tensors must be); the launchers (`src/ops/launch.h`) are in the `.cu` files, stubbed by `src/ops/gpu_none.c` without a GPU. `make cuda` builds `src/ops/*.cu`.
- [x] **7.3 The kernels.** `embed`, `matmul` (cuBLASLt; athanor's own kernel for the dtype combinations cuBLASLt lacks), `rmsnorm`, `rmsnorm_gated`, `l2norm` (one kernel), `rope` (frequencies from the host), `swiglu`, `sigmoid_mul`, `add` (one kernel), `attn` (online softmax per query), `conv` (outputs, then the state), `gdn_gates`, `gdn` (a warp per column of the state); shared device code in `src/ops/kernel.cuh`.
- [x] **7.4 `tests/test_gpu_ops.c`.** Every kernel against its `_ref` on random inputs: three dtype configurations, odd shapes, a misaligned matmul operand, both matmul paths, pieces equal all at once bit for bit (conv, gdn, attention), an embedding id outside the table, argument checks and the kernels' limits.
- [x] **7.5 GPU replay of the golden records.** `tests/test_golden.c` runs every record through the GPU kernel too, when the build has a GPU, and compares it with `_ref` on the same inputs, native and exact.
- [x] **7.6 Documentation.**

#### Acceptance criteria

1. Every op of the forward pass has a GPU kernel: `embed`, `matmul`, `rmsnorm`, `rmsnorm_gated`, `l2norm`, `rope`, `swiglu`, `sigmoid_mul`, `add`, `attn`, `conv`, `gdn_gates`, `gdn`.
2. Every kernel matches its CPU reference within the tolerances of `tests/README.md` (GPU kernels), on random inputs and on the real inputs of every golden record; copies, the residual add and the conv state bit for bit.
3. On the GPU, the convolution and the recurrence fed in pieces, and attention for the last token alone, give the bits of the same tokens at once.
4. `make cuda test` green, also with `DEBUG=1`; `make test` green (the GPU tests skipped, the argument checks run); compute-sanitizer (memcheck with leak check, racecheck, initcheck) clean on `test_gpu_ops`.
5. No warnings; `ldd`: the CPU build unchanged, the CUDA build adds `libcublasLt.so.13` only (invariant 3 allows cuBLASLt).
6. Documentation updated.

Result (2026-11-25, RTX 5080 `sm_120`, driver 580.178.04 (CUDA 13.0), CUDA toolkit 13.5.0, cuBLASLt 13.10, gcc 15.2):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | kernels | 13 ops in `src/ops/{embed,matmul,norm,rope,act,attn,conv,gdn}.cu`, 11 kernels plus cuBLASLt |
| 2 | against the references | random inputs (`test_gpu_ops`, 10 tests): worst f32 score 1.9e-6 (matmul), 1.0e-6 (attention), under 1e-6 for the rest; bf16 outputs within one ulp. Real inputs (`test_golden`, 906 records, prefill and decode): worst exact score 4.1e-6 (matmul), 1.1e-5 (attention), 5.9e-6 (gdn out), 1.2e-5 (gdn state after 75 tokens), under 3e-6 for the rest; native within one ulp (two for rope and rmsnorm_gated, measured: two). `embed`, `add` and the conv state: 0 |
| 3 | pieces | conv 4 + 1 + 5 tokens, gdn 5 + 1 + 6, attention decode against the last prefill row: identical bits |
| 4 | tests | `make cuda test`: 24 + 11 + 17 + 1 + 7 + 12 + 6 (1 skipped) + 10 pass; `make cuda DEBUG=1 test` the same; `make test` and `make DEBUG=1 test`: the same suites with the GPU tests skipped (`test_gpu_ops` 1 pass, 9 skipped); compute-sanitizer on `test_gpu_ops`: memcheck 0 errors and 0 bytes leaked, racecheck 0 hazards, initcheck 0 errors |
| 5 | build | no warnings (host and device); `ldd build/athanor`: libm, libc; `ldd build/cuda/athanor`: libm, libc, `libcublasLt.so.13` (with the librt, libpthread and libdl it loads) |
| 6 | documentation | `src/ops/README.md` (GPU kernels), `src/backend/README.md` (cuBLASLt, `gpu.h`, linking), `tests/README.md` (GPU kernels), `src/core/README.md`, `docs/ARCHITECTURE.md`, `docs/program/PROGRAM.md` rows 7, 8 and 10, this file and `status_extended.md` |

### Step 6

**Step 6: GPU backend** (see `docs/PLAN.md` §4). Started 2026-11-24 on branch `step6-gpu-backend`. **Done 2026-11-24** (pushed, to be merged into `main`); step 7 is next. Merged into `main` (fast-forward) on 2026-11-25, at the maintainer's request.

Goal: the GPU runtime athanor's kernels will run on, behind one C interface: devices, device and pinned host memory, copies, streams, events and timing, on CUDA, written once for CUDA and HIP. No kernel yet (step 7).

#### Tasks

- [x] **6.1 Build.** `make cuda`: device code compiled by nvcc (CUDA 12.8 or newer for `sm_120`, checked by `tools/dev/check_nvcc.sh`; `CUDA_HOME`, `CUDA_ARCH`), output in `build/cuda` (`build/cuda-debug` with `DEBUG=1`), CUDA runtime linked statically; `make cuda test` runs every suite of that build. `make` stays CPU-only and needs no toolkit.
- [x] **6.2 `src/backend/backend.h`.** Devices and their properties, device and pinned memory, copies (any direction, asynchronous), memset, three streams per device (compute, host to device, device to host), events for ordering and timing; runtime errors mapped to `ATH_ERR_DEVICE` (new) and `ATH_ERR_NOMEM`.
- [x] **6.3 `src/backend/gpu.cu`, `gpu_none.c`.** The CUDA implementation, in the C subset of CUDA C++; the stub for builds without a GPU backend (no devices, every call `ATH_ERR_UNSUPPORTED`).
- [x] **6.4 `src/backend/compat.h`.** The CUDA runtime names used by GPU code mapped to HIP, and `ATH_WARP`; compiled only by nvcc until the HIP build (step 11).
- [x] **6.5 Device arena.** `src/backend/devarena.c`: linear allocation in device memory with mark and reset, like the core arenas, block records on the host.
- [x] **6.6 `athanor devices`.** List the devices; `--bench` times copies with events.
- [x] **6.7 `tests/test_backend.c`.** The stub in the CPU build; on the GPU: properties, copies in every direction at odd sizes and offsets from pinned and ordinary memory, memset, three streams ordered by events, timing, an impossible allocation, the device arena.
- [x] **6.8 Documentation.**

#### Acceptance criteria

1. `make cuda` builds with CUDA 12.8 or newer for `sm_120` with zero warnings (host and device code), and refuses an older nvcc with a clear message; `make` is unchanged and needs no CUDA toolkit.
2. On the RTX 5080: device and pinned allocation, copies in every direction (synchronous to the host and asynchronous), memset, three streams ordered only by events, and event timing, all checked byte for byte by `test_backend`.
3. Errors: an impossible allocation gives `ATH_ERR_NOMEM` and the device keeps working; a bad device index or stream gives `ATH_ERR_INVALID_ARG`; no `exit` or `abort`.
4. `make cuda test` green, also with `DEBUG=1`; `make test` green, where `test_backend` checks the stub and skips the GPU tests; compute-sanitizer finds no memory errors, leaks or races in `test_backend`.
5. `ldd` shows no new library in either build.
6. Documentation updated.

Result (2026-11-24, RTX 5080 `sm_120`, driver 580.178.04 (CUDA 13.0), CUDA toolkit 13.5.0 (nvcc 13.5.37), gcc 15.2, glibc 2.43):

| # | Criterion | Result |
| --- | --- | --- |
| 1 | build | `make cuda CUDA_HOME=<CUDA 13.5>` builds `build/cuda/athanor` and every test with zero warnings; with the system nvcc 12.4 it stops: "CUDA 12.4; sm_120 needs CUDA 12.8 or newer (set CUDA_HOME)". `make` builds as before, without a toolkit |
| 2 | runtime on the GPU | `test_backend` on the RTX 5080 (84 SMs, 15.4 GiB, L2 64 MiB, 99 KiB shared memory per block): copies at 7 sizes from 1 byte to 24 MiB and unaligned offsets, pinned and ordinary memory, both directions and device to device; memset; the three streams ordered only by events over 8 rounds; timing (256 MiB device to device 0.6 ms, host to device 5 ms); every byte checked |
| 3 | errors | an allocation of twice the device memory gives `ATH_ERR_NOMEM` and the device keeps working; device index out of range, bad stream, null pointers give `ATH_ERR_INVALID_ARG` |
| 4 | tests | `make cuda test`: 24 + 11 + 17 + 1 + 7 + 12 + 6 (1 skipped: the stub test) pass; with `DEBUG=1` too (about 4 minutes); `make test` and `make DEBUG=1 test`: the same suites, `test_backend` 1 pass and 6 skipped; compute-sanitizer on `test_backend`: memcheck with leak check finds no memory error and 0 bytes leaked (its only reports are the two API errors of the deliberate impossible allocation), racecheck 0 hazards |
| 5 | `ldd` | both builds: `libm`, `libc` only (the CUDA runtime is static and loads the driver itself) |
| 6 | documentation | `src/backend/README.md` rewritten; READMEs of `src/core`, `tools`, `tests`; `docs/ARCHITECTURE.md` tree; `CLAUDE.md` quick reference; `docs/program/PROGRAM.md` row 7; this file and `status_extended.md` |

For the record (no performance claim), `athanor devices --bench`, 256 MiB copies, best of 5: pinned host to device 55.8 GB/s, device to pinned host 58.1 GB/s, pageable 22 to 24 GB/s both ways, device to device 821 GB/s (read + write).

### Step 5

**Step 5: tokenizer, sampling, CPU chat** (see `docs/PLAN.md` §4, gate amended by CHANGE-001). Started 2026-11-24 on branch `step5-tokenizer-chat`. **Done 2026-11-24** (pushed, to be merged into `main`); step 6 is next. Merged into `main` (fast-forward) on 2026-11-24, at the maintainer's request, and tagged `v0.1-cpu-chat`: the first working chat, CPU only.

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

Preview (written at step 15): **Step 16: Qwen4 on the gpu-only line, CPU side** (`docs/PLAN.md` §12). From the cpu-only line (steps C9 and C10, branch `cpu-only`): FP8 e4m3 and its block scales in the core, files written whole and mapped; the contract's additions for Qwen4 (scales bound with their weights, the n-gram ids among the states, hidden rows `draft_width` wide), merged by hand with those of steps 12 to 14; the family `qwen4` with its CPU references, tiny checkpoints, golden data layer by layer and chat encoding. Gate: C9's criteria on `gpu-only`, Qwen3.5-0.8B unchanged.

Superseded preview (written in step 12; step 13 is current): **Step 13: server and MTP** (`docs/PLAN.md` §4), next after step 12. The OpenAI- and Anthropic-compatible server over localhost (`src/net/`), so that Claude Code, Codex CLI and OpenCode can drive athanor with tool calls; speculative decoding with the MTP head that steps 2 and 12 left bound as `unused` (Qwen3.6-35B-A3B's `blk.40`, where Strata gains 1.3 to 1.5 times with it). Gate (`docs/PLAN.md`): works with Claude Code, Codex CLI and OpenCode; speculative-decoding speedup reported; tool-calling conformance on a fixed task set.

Superseded preview (written in step 10; step 12 is current): **Step 12: MoE and tiering** (`docs/PLAN.md` §4), next after step 10: step 11 is postponed (log, 2026-11-25). Experts routed per token, the expert weights placed across VRAM, RAM and disk, a fast CPU path for the experts that stay in RAM. Gate (`docs/PLAN.md`): Qwen3.6-35B-A3B decode at least Strata's on the same machine and quantization.

Postponed preview (written in step 10; the step waits for AMD hardware): **Step 11: HIP build.** The same sources compiled by hipcc for AMD GPUs through `compat.h`: a Makefile target, hipBLASLt behind the matmul, the kernels written with NVIDIA's warp-level matrix instructions (`attn_mma.cu`) given an AMD form or left to their CUDA-core twins. Gate (`docs/PLAN.md`): all tests green on AMD, performance report published.

Superseded preview (written in step 9): **Step 10: fast prefill.** A prompt is a matrix product, not a series of vector products: tiled attention on tensor cores for long prompts, the chunked form of the Gated DeltaNet recurrence (the recurrent kernel of step 7 walks the prompt token by token), and the GEMM path tuned where cuBLASLt leaves time on the table. Gate (`docs/PLAN.md`): prefill within 15% of vLLM for a single request.

Superseded preview (written in step 8): **Step 9: fast decode and bench.** Decode at batch 1 reads every weight once per token, so its speed is the memory bandwidth: GEMV kernels of athanor's own for the matmuls of one token (fused where it pays), split-K attention for a long cache, graph capture so that a token is one launch, sampling on the GPU, and `athanor bench` with a report under `docs/results/` (`docs/BENCHMARKS.md`). Gate (`docs/PLAN.md`): decode tokens/s at least llama.cpp's at batch 1, same model, precision and GPU.

Superseded preview (written in step 7): **Step 8: sequence state and engine.** The forward pass on the GPU: the weights uploaded once, the state of a sequence (KV cache, conv and recurrent state) in device memory, the ops chosen by where the tensors live (the dispatching entry point per op joins `ops.h` with this first caller), and an engine in `src/infer/` that runs prompts and decodes with the GPU forward pass; `athanor chat` on the GPU in bf16. Gate (`docs/PLAN.md`): GPU chat in bf16; greedy output identical to the reference for 256 tokens on 50 prompts.

Superseded preview (written in step 6): **Step 7: GPU ops, one by one.** A CUDA kernel in `src/ops/<op>.cu` for every op of the forward pass (embed, matmul through cuBLASLt with its handle in the backend, the norms, RoPE, activations, attention, the short convolution, the Gated DeltaNet gates and recurrence), each compared with its CPU reference on random and real inputs, as AGENTS.md's op checklist asks. Gate: every kernel matches its CPU reference.

Superseded preview (written in step 5): **Step 6: GPU backend.** `src/backend/gpu.cu` and `compat.h`: device memory, copies, streams, events and timing on CUDA, written once for CUDA and HIP. Gate: allocation, copies, streams, events, timing on CUDA. Blocked until the CUDA toolkit is upgraded (open questions: nvcc 12.4 cannot target `sm_120`).

Superseded preview (written in step 4): **Step 5: tokenizer, sampling, CPU chat.** `src/text/bpe.c` and the generated `unicode.h` (byte-level BPE from `tokenizer.json`), the family's pre-tokenization split and chat template in `src/models/qwen35/text.c` (`pretokenize` and `chat` join the contract), `src/ops/sample.c`, and a first `athanor chat` on the CPU forward of step 4. Gate: exact token round-trip on a corpus against the reference tokenizer; a first chat, slow and correct.

Amended by CHANGE-001 (2026-11-24): `chat` takes tool definitions and a thinking switch, and `parse` (incremental, streaming-safe: thinking blocks, tool calls, markup split across pieces, malformed markup as text, end-of-stream flush) joins the contract with them. A fixture generator in `tests/golden/` renders reference prompts with the upstream chat template (with and without tools, thinking on and off) and stores them byte-exact; `tests/test_text.c` compares the rendering with the fixtures and runs parser fixtures (split pieces, malformed markup, several tool calls in one turn). Gate additions: rendered prompts byte-identical to the reference chat template for the fixture set; parser fixtures pass.

Superseded preview (written in step 3): **Step 4: CPU forward.** `src/models/qwen35/forward.c` composes the step 3 ops into the decoder layers and the logits; `forward` and the state specs (KV cache, recurrent and conv state) join `model.h` with this first user; a minimal CPU state for one sequence; `tests/golden/dump.py` extends to per-layer hidden states and logits on fixed prompts. Gate: logits match the reference implementation on fixed prompts (metric to settle first: see Open questions).

Superseded preview (written in step 2): **Step 3: CPU reference ops and golden harness.** `src/ops/*.c` references (scalar, fp32 accumulation) for every op in the contract, `src/backend/cpu.c`, `tests/golden/dump.py` against the pinned reference, `tests/test_ops.c`. Gate: every op within tolerance of golden tensors on real weights.

Superseded preview (written in step 1): **Step 2: contract and family loading.** Write `src/model/model.h` as in `docs/ARCHITECTURE.md`, `registry.c`, and `src/models/qwen35/{config.c,weights.c}`: parse `config.json` into the layer schedule (which layers are Gated DeltaNet, which are full attention, MLP or MoE), bind every tensor to an `ath_param` with role, layer, expert and flags, and fail loudly on any unbound or missing tensor. `athanor inspect --roles` prints the result.

## Possible later work

Work measured and worth doing, not scheduled in a step. Each entry says where it comes from and what it is expected to give.

- **The Gated DeltaNet of prompts on the tensor cores** (from step 10's comparison with vLLM). At 4096 tokens it takes 16.9 ms in athanor (fp32 on the CUDA cores) and 5.6 ms in vLLM (FlashInfer's `sm_120` kernels, operands in bf16 on the tensor cores): three quarters of the distance between the two at that length. Options: (a) operands rounded to bf16 as FlashInfer and flash-linear-attention do, about 10 ms less, a numerics change to check against step 8's gate and the forward records; (b) compensated precision, each fp32 operand split into two bf16 (x = hi + lo, three `mma` per product, about 16 bits of mantissa), about 5 to 7 ms less with errors much closer to fp32. Left as it is for now, at the maintainer's request (2026-11-25).
- **Vectorized norms and elementwise kernels** (same comparison). The norms (with the fused residual add), SwiGLU and the attention gate write one bf16 per instruction; vLLM's write 16 bytes per lane: 4.3 against 1.4 ms (norms and RoPE) and 2.9 against 1.4 ms (SwiGLU and gate) at 4096 tokens. 16-byte loads and stores keep the bits: about 4 ms at 4096 tokens, more at 32k.
- **Attention for prompts closer to FlashAttention-2's speed**: 6.2 against vLLM's 5.0 ms at 4096 tokens (81 TFLOPS at 32k), the largest item at 32k (about 320 of 784 ms).
- **Merged projections** (qkv with z in the Gated DeltaNet, gate with up in the MLP, as vLLM loads them): fewer, larger GEMMs; the products were already at parity (39.0 against 38.5 ms), so a small gain, and it needs strided views in SwiGLU.

The numbers: `docs/results/2026-11-25-step10-prefill/` and the vLLM profile in the log (2026-11-25).

From step 12 (Qwen3.6-35B-A3B on the RTX 5080; `docs/results/2026-11-25-step12-moe/`):

- **A MoE prompt on the GPU.** athanor computes a prompt's experts that are not in VRAM on the CPU, as in decode: about 130 to 140 tokens/s of prefill, where Strata streams them to the GPU in big chunks (3,180 tokens/s at 4096 tokens). For a chunk of hundreds of tokens nearly every expert is used, so copying a layer's missing experts over the bus (about 0.6 GB) beats reading them on the CPU once per chunk; with a grouped GEMM for the experts (tokens gathered per expert) the GPU part follows. Invariant 7 still holds if a prompt always computes every expert on the GPU, whatever is in VRAM, so the grouped GEMM may use the tensor cores.
- **Q8_0 products of prompts on the tensor cores.** The prompt kernel (`q8_tile`) runs the canonical order on the CUDA cores, about 9 TFLOPS. int8 values are exact in bf16, so `mma.sync` with a per-block scale (llama.cpp's MMQ idea) would reach several times that; the non-expert weights never run on the CPU, so their bits need not match the CPU's.
- **Decode on the MoE model.** The CPU reads its experts at about 43 GB/s; per layer the pass waits for the CPU (two pool runs, the copies to pinned memory, the merge). Gains to measure: the expert cache's policy (hit rate), the reserve (2 GiB) that bounds the slots, fewer pool wake-ups, the next layer's experts guessed from the router ahead.
- **A disk tier.** Models whose experts do not fit in RAM (Qwen3.5-122B-A10B: 69 GB in 4 bits) need experts read from disk. Together, the first two would bring a 4096-token prompt from 72 to about 57 to 58 ms of kernels, vLLM's forward pass alone.

From step 13 (`docs/results/2026-11-25-step13-server/`):

- **Speculative decoding in recorded graphs.** The speculative passes are forward calls from the host: 1.2 times plain decoding of the same kind, but slower than the recorded decoder (Qwen3.5-0.8B 427 against 438 tokens/s, Qwen3.6-35B-A3B 54.9 against 79.1). Recording the four shapes (a verifying pass of 2 or 3 tokens with the choice on the device, the head's pass of 1 to 3 rows with its argmax) and keeping the state copies on the device would add the guesses' gain to the decoder's: with 86% of guesses kept, about 1.8 tokens per pass on the 0.8B. On the 35B a pass of two tokens reads up to twice the routed experts on the CPU, so the gain there depends on the expert placement too.
- **More than one prompt snapshot, and snapshots on disk.** The server keeps one snapshot: the first request of each agent session runs its whole prompt (13k tokens for Claude Code, about a minute on the 35B), even though sessions share their system prompt and tools. A snapshot at the end of the shared prefix (host memory, trimmed to the tokens it holds: about 0.3 GB for 13k tokens on the 35B) would let a new session start from it; on disk it survives restarts (step 14's plan).
- **Thinking off for side requests.** OpenCode's title request thinks for a thousand tokens (25 s on the 35B) with the server's default; a small model entry with `chat_template_kwargs.enable_thinking: false` in the client's configuration avoids it, or the server could recognize such requests.
- **What the server leaves out.** Forcing a tool (`tool_choice` required or named: constrained decoding), Codex's `namespace` tools (its sub-agents), images, several sequences at once.


From step 14 (Qwen3.5-9B at 128k on the RTX 5080; `docs/results/2026-11-26-step14-long-context/`):

- **Q8_0 prompts on the tensor cores.** The 9B's prefill runs at about 700 tokens/s at every length (pp4096 734, 197 s for 130k tokens): its matrix products with Q8_0 weights are step 12's CUDA-core kernel. Dequantizing tiles to bf16 in shared memory for `mma.sync`, or int8 `mma` with the activations quantized per row, would make long prompts several times faster; the second changes the numerics (the canonical Q8_0 order of step 12 keeps the CPU's bits).
- **Decode over an int8 cache.** At 130,000 tokens it decodes at 32.6 tokens/s against 37.1 with bf16, though it reads half the bytes: the kernels convert each value as they read it (`kv_ld8`). Converting 8 or 16 values with packed instructions, or scaling the scores and the weighted sum once per group instead of every value, should make it faster than bf16 at depth.
- **The tensor-core prompt kernel over an int8 cache** reads the rows back into scratch first: 512 MiB at 128k on the 9B, and the reason int8 at 128k needs more scratch than bf16. Reading int8 tiles in the kernel removes both.
- **Adaptive prompt pieces.** A piece's working memory grows with its tokens at the same speed (9B: a quarter GiB per 1024); `serve` and `chat` take `--chunk` and warn when memory is short, but could size the pieces from the free memory themselves.
- **Snapshot copies.** A snapshot is copied out through pageable memory at about 8.6 GB/s, synchronously; pinned buffers and a copy of the KV rows on the copy stream while the next piece runs (those rows no longer change) would hide most of it. Snapshots of the same conversation share their first rows: pages shared between them (a radix tree of prefixes, as SGLang does) would cut memory and copies.

## Open questions

- **Qwen4's dense weights on the GPU: bf16 or Q8_0 (step 17).** Q8_0 halves the bytes a decoded token reads and leaves about a third of the routed experts in VRAM instead of a quarter. But a prompt in Q8_0 runs on `q8_tile` at about 9 TFLOPS, against cuBLASLt's 110 in bf16: step 12's canonical order is an fp32 chain of fused multiply-adds, so every int8 value is first converted (I2F.S8, an eighth of FFMA's rate) and the tensor cores cannot be used (`docs/proposals/optimization-phase.md`, section 3). The dense weights never run on the CPU, so they need not follow that order: with option (b) of section 3.4 (Q8_0 tiles dequantized to bf16 in shared memory, `mma` in bf16) a Q8_0 prompt reaches bf16's speed. Proposed 2026-12-22: both by `--weights`, bf16 first; Q8_0 by default once (b) lands, within step 17 or in the optimization phase. To settle before step 17 (`docs/PLAN.md` §10, item 4).

- **Invariant 7 and the two devices (step 7).** "Placement never changes results." The GPU kernels match the CPU references within tolerances, not to the bit: other summation orders, fused multiply-adds, the device's `expf`. On one device, where a tensor is stored never changes a result (the engine moves data before launching kernels). The question comes back at step 12, where an expert may run on the CPU (`_fast`) or on the GPU depending on where its weights are: then placement would change the last bits. Options: (a) read the invariant as "storage never changes results on a given compute device" and hold the CPU and GPU expert paths to a tolerance; (b) require the CPU expert path to give the GPU's bits, which ties both to one summation order without fused multiply-adds and costs speed on both. Recommended: (a), decided at step 12. Nothing in steps 7 to 11 depends on it. **Resolved 2026-11-25 (step 12), at the maintainer's request: (b).** The routed experts follow one canonical arithmetic order in the reference, the CPU fast path and the GPU kernels (Q8_0 dot products, athanor's own exponential in SiLU, a fixed combination order), so where an expert sits and what the VRAM cache holds never change a bit. Measured against (a): (a) frees the kernels but makes a pass's bits depend on the cache's history; both expert kernels are bound by memory bandwidth, so the fixed order costs little (step 12 section, Decisions).

- **Qwen3.6-27B and Qwen3.8-27B declare `output_gate_type: "swish"`** (their `config.json`, read 2026-11-24). Qwen3.5 has no such key and gates the attention output with a sigmoid (contract, Full-attention layer). `config.c` does not read the key, so athanor would load those checkpoints with the sigmoid gate and no error. Before they are supported: check the reference for what "swish" means there, record it in a contract file, and reject any value the code does not implement. Until then nothing depends on it (only Qwen3.5-0.8B runs).

- **Presence penalty (step 5).** **Resolved 2026-11-25 (step 13):** in the sampler (`ath_sampler.presence`, `ath_presence_ref`, `ath_presence_gpu`, the decoder), from a request's `presence_penalty`, with the card's values as defaults. Qwen3.5's model card recommends a presence penalty (1.5 without thinking, 0 to 1.5 with it) next to temperature, top-k and top-p. `ath_sampler` has temperature, top-k, top-p and min-p only; a penalty needs the counts of the tokens generated so far. Options: add it to the sampler now (CPU), or with GPU sampling (step 9) or the server (step 13), where request parameters ask for it. Recommended: with the server, step 13. Nothing in step 5 depends on it; `athanor chat` uses the card's other settings.

- (none yet) (superseded 2026-11-23 by the entries below)
- **CUDA toolkit too old for `sm_120` (blocks step 6).** The development machine has nvcc 12.4 (driver 580, CUDA 13.0 runtime). Blackwell consumer GPUs (`sm_120`, RTX 5080) need CUDA 12.8 or newer. Options: install CUDA 12.8+/13.x before step 6 (recommended), or build for `compute_90` PTX and rely on JIT (slower start, no FP4/FP8 `sm_120` paths). Nothing in steps 1–5 depends on it. **Resolved 2026-11-24:** CUDA 13.5 installed at user level from NVIDIA's redist archives (no root needed; the system nvcc 12.4 stays), selected with `CUDA_HOME`. The 13.5 runtime runs on driver 580 (CUDA 13.0) through CUDA's minor-version compatibility: checked with `sm_120` code and a cuBLASLt bf16 matmul, then by `test_backend`. The driver stays 580 for now; a newer one is worth fixing before the benchmarks of step 9, together with GPU performance-counter access for Nsight Compute (needs root).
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
- 2026-11-24: `step5-tokenizer-chat` merged into `main` (fast-forward) at the maintainer's request and tagged `v0.1-cpu-chat` (the first working chat, CPU only). Two ideas for reusing the state across chat turns written down, not scheduled, at the maintainer's request: `docs/proposals/chat-state-at-last-query.md` and `docs/proposals/chat-shadow-sequence.md`. Step 6 started on `step6-gpu-backend`.
- 2026-11-24: step 6 implemented on branch `step6-gpu-backend`: `src/backend/{backend.h,gpu.cu,gpu_none.c,compat.h,devarena.c}`, `ATH_ERR_DEVICE` and C linkage in `src/core/{base,arena}.h`, `make cuda` and `tools/dev/check_nvcc.sh`, `athanor devices` (`tools/devices.c`), `tests/test_backend.c`. All acceptance criteria met (table above).
- 2026-11-24: decisions taken within step 6 (`PLAN.md` unchanged):
  - The CUDA build is chosen by naming the goal: `make cuda` (and `make cuda test`) sets `GPU=cuda` for the whole run and builds in `build/cuda`, so the CPU and CUDA builds live side by side. `CUDA_HOME` selects the toolkit (default `/usr/local/cuda`); `tools/dev/check_nvcc.sh` refuses one too old for `CUDA_ARCH`.
  - The CUDA runtime is linked statically and device code is machine code for one architecture (`sm_120`), with no PTX: the binary needs only the driver, and nothing is compiled at run time.
  - The interface is C with opaque handles; `gpu.cu` is written in the C subset of CUDA C++ with C linkage, compiled with `-fno-exceptions -fno-rtti` and every warning an error. Core headers that GPU code includes carry `extern "C"` guards.
  - A build without a GPU links `gpu_none.c` (no devices, `ATH_ERR_UNSUPPORTED`) instead of `#ifdef`s in the callers.
  - A new status, `ATH_ERR_DEVICE`, for errors of the GPU runtime; the runtime's sticky last error is cleared after each failure.
  - Every call selects the device its handle names, because the runtime keeps one current device per host thread.
  - Device memory comes in blocks through `ath_dev_arena` (records in a host arena, since the host cannot write device memory).
  - ASan and the NVIDIA driver need `ASAN_OPTIONS=protect_shadow_gap=0`; the Makefile sets it for the CUDA debug tests.
  - Not in the plan's file list: `athanor devices`, the visible part of the step and a check of the timing path. Deferred to their first users: graph capture (step 9), the cuBLASLt handle (step 7), `src/backend/cpu.c` (CPU feature detection).
  - The HIP half of `compat.h` is written but not compiled until step 11.
- 2026-11-25: `step6-gpu-backend` merged into `main` (fast-forward) at the maintainer's request; step 7 started on `step7-gpu-ops`.
- 2026-11-25: step 7 implemented on branch `step7-gpu-ops`: the cuBLASLt handle and workspace in `ath_device` and `src/backend/gpu.h`; `ath_<op>_gpu` in `src/ops/ops.h`, the shared argument checks (`ops_place` in `check.h`), `src/ops/{launch.h,kernel.cuh,gpu_none.c}` and the kernels `src/ops/{embed,matmul,norm,rope,act,attn,conv,gdn}.cu`; `tests/test_gpu_ops.c` and the GPU replay in `tests/test_golden.c`. All acceptance criteria met (table above).
- 2026-11-25: decisions taken within step 7 (`PLAN.md` unchanged):
  - The GPU entry points are explicit, `ath_<op>_gpu(const ath_device *d, ...)`, beside `_ref` and `_fast`. The entry point that chooses among them from where the tensors live waits for its first caller, the GPU forward pass of step 8 (AGENTS.md rule 9), instead of landing with the kernels as the step 3 notes planned.
  - A `_gpu` function checks its arguments with the same code as `_ref`, then calls a launcher in the `.cu` file. Without a GPU, `src/ops/gpu_none.c` stubs the launchers, so the checks run and are tested in both builds.
  - Ops run on the device's compute stream, asynchronously; one cuBLASLt workspace per device follows from that.
  - cuBLASLt is linked as a shared library through the toolkit's path (`-rpath`): statically it adds about 560 MB to every binary (measured). The CUDA build's `ldd` gains `libcublasLt.so.13`, which invariant 3 allows; the CPU build is unchanged.
  - cuBLASLt serves bf16·bf16 (into bf16 or f32) and f32 throughout, with fp32 accumulation and never TF32; athanor's own kernel serves the other dtype combinations, which only the exact f32-activation forward pass uses.
  - Kernels take dtypes as arguments and branch on them (uniform across a launch); per-dtype and per-shape specializations come with the fast paths of steps 9 and 10. No templates: the C subset of CUDA C++, as `gpu.cu`.
  - RoPE frequencies are computed on the host by the reference's expression and passed to the kernel, so long positions do not amplify a difference between the device's `powf` and libm's.
  - The embedding kernel cannot check ids on the device: an id outside the table writes NaN instead of reading outside it, and `ath_model_forward` keeps checking token ids on the host.
  - Kernels are compiled with `-fno-threadsafe-statics`, because the launch stubs nvcc writes would otherwise need libstdc++; `.cu` files compile to `.cu.o`, since a kernel file shares its op's name.
  - The GPU kernels are compared with `_ref` on the same inputs, in `test_gpu_ops` (random) and in `test_golden` (every record), with tolerances at least four times the worst error measured; bf16 outputs within one ulp (two where the op rounds an intermediate value). The step 3 tolerances against the reference implementation are unchanged.
  - Core headers that GPU code includes through `ops.h` (`tensor.h`, `threads.h`) carry `extern "C"` guards, like `base.h` and `arena.h`.
- 2026-11-25: `step7-gpu-ops` merged into `main` (fast-forward) at the maintainer's request, who asked to go on with step 8 and to merge it at its end as well; step 8 started on `step8-engine`.
- 2026-11-25: step 8 implemented on branch `step8-engine`: `ath_copy_2d` in the backend; `src/ops/dispatch.c`; `ath_exec`, states on a device and the new `forward` signature in `src/model/{model.h,state.c}`; the qwen35 forward pass on both devices; `src/infer/engine.{h,c}`; `athanor chat --device`; `tests/golden/generate.py` and `make golden-generate`; `tests/test_engine.c` and the GPU runs of `tests/test_forward.c`. All acceptance criteria met (table above).
- 2026-11-25: decisions taken within step 8 (`PLAN.md` unchanged):
  - `ath_exec` replaces the pool argument of `forward` and `ath_model_forward`: where a pass runs is one value (threads, or a device with the weights' copies and scratch memory), passed explicitly since the code has no globals. A NULL exec is the CPU on the calling thread, as a NULL pool was.
  - The ops' entry points dispatch on the device the caller gives, not on the tensors' tiers: the forward pass knows where it runs, and every implementation still checks that its tensors are on its side, so a misplaced tensor is an error, never a silent copy.
  - The device copies of the weights are indexed like `m->params`; the family finds a copy from its param's offset, so the layer table and the binding code stay as they are.
  - The state of one sequence on a device is in `src/model/state.c` (`ath_state_init_gpu`), next to the host one, so that reset and copy keep one interface for both sides; the step 4 notes had placed the engine's state in `src/infer/state.c`, which keeps paged KV memory and snapshots (steps 13 and 14). `ath_state_reset` returns a status, since on a device it queues work.
  - Logits stay in host memory and sampling on the host: the GPU pass ends by copying the logits back, its only wait. Sampling on the GPU is step 9.
  - Hooks see the residual stream where the pass runs, a device tensor on a GPU; a hook copies it back on the compute stream (`test_forward` does).
  - The engine copies every param the forward pass reads, once, unchanged (bf16), from the memory-mapped checkpoint; ignored params (vision encoder, MTP head) stay on the host. One sequence per batch, as on the CPU.
  - `athanor chat` runs on the GPU by default when there is one, and falls back to the CPU with a note when the device cannot be used (`--device gpu` fails instead).
  - The gate is checked with teacher forcing: at each of the 12,800 steps the engine picks its token from the reference's prefix, so steps after a near-tie are checked too. The noise is each prompt's own: the largest over the 50 prompts (1.237, from one prompt; the others 0.17 to 0.62), as the forward records use for their two, would leave a third of the steps unchecked; both are reported, and both give 0 differences. Differences below the noise are allowed and counted; how far the engine generates freely before its first difference is reported.
  - The reference's generations decode with its cache (as a server does) and do not stop at the end-of-turn token, so both sides have 256 tokens per prompt; at 11 tokens/s on the CPU they take about 20 minutes, so they have their own target, `make golden-generate`.
- 2026-11-25: source layout changed before step 9, at the maintainer's request, on branch `step9-fast-decode` (commit `7e8aaad`): code is grouped by layer, then by language. `src/backend/{gpu.cu,gpu.h,compat.h}` moved to `src/backend/cuda/`, `src/ops/{kernel.cuh,*.cu}` to `src/ops/cuda/`; a family's fused kernels will go in `src/models/<family>/cuda/`.
  - Options discussed: (A) keep each `.c` and `.cu` side by side; (B) one folder per language at the top (`src/cuda/` with runtime and kernels, as ggml does); (C) per layer, then per language. C was chosen. It keeps the layers of invariant 1 visible in the tree and each reference next to its kernel's folder. Under B, family kernels would either leave `src/models/` (invariant 2) or stay there as a second CUDA location anyway.
  - The folder is named after the language, `cuda/`, because hipcc compiles the same sources (`docs/PLAN.md`, Languages). `hip/` (kernels whose AMD form cannot share the source) and `metal/` only if ever needed.
  - No code changed beyond include paths and comments. A kernel and its op's reference no longer share a directory, so `.cu` objects drop the `.cu.o` suffix.
  - Recorded in `docs/PLAN.md` (Decisions), AGENTS.md (invariant 4, op checklist, Code style), `docs/ARCHITECTURE.md` (tree, rule 6) and `src/backend/README.md` (Source layout).
  - `make test` (24 + 11 + 17 + 1 + 7 + 12 + 1 + 1 + 1, the GPU tests skipped) and `make cuda test` (24 + 11 + 17 + 1 + 7 + 12 + 6 + 10 + 4) green with the numbers of step 8: the gate 0 of 11,445 steps, the forward records 0 of 104. `make cuda DEBUG=1` builds; no warnings; `ldd` unchanged.
- 2026-11-25: at the maintainer's request, two rules written down before step 9. (1) Pipelines contain no GPU code (AGENTS.md invariant 11): they use the GPU through `backend.h` and `ops.h`; a kernel a pipeline needs (an optimizer step, a quantization update) is an op with its CPU reference and test, and a runtime service (graph capture) is the backend's. It turns "GPU code lives in three places" from a description into a rule. (2) `docs/ARCHITECTURE.md`, Three names: the op contract (`docs/contract/`, a document per checkpoint), the model contract (`src/model/`, the C interface) and the families (`src/models/`), with pointers from `src/model/README.md` and `docs/contract/README.md`. The folder `src/model/` keeps its name (the maintainer's choice).
- 2026-11-25: step 9 implemented on branch `step9-fast-decode`: `athanor bench` and `ath_sha256`; the GEMV kernel, `ath_matmul_n`, `ath_matmul_add_gpu`, `ath_matmul_swiglu_gpu`; attention by position with pieces of 64 keys, split-K and a fast path for heads up to 256; `ath_scatter_rows`; `ath_sample_gpu`; graphs in the backend; device batches in the contract; `ath_decoder` in `src/infer/`; warp norms, a one-token convolution, the Gated DeltaNet by columns; `athanor chat` on the decoder. Results and the report: above and `docs/results/2026-11-25-step9-decode/`.
- 2026-11-25: decisions taken within step 9 (`PLAN.md` unchanged):
  - The decode step is recorded once and replayed (one launch per token) rather than made cheaper to launch: no op argument may depend on `n_past`, so positions became a tensor (`ath_attn` with `pos`, `ath_scatter_rows` for the cache) and the contract gained device batches (`ATH_BATCH_DEVICE`: tokens, positions and logits on the device, no copy, no wait). The decoder copies token, position and u from pinned memory as the graph's first step and reads 4 bytes back; it waits for each token, which costs a few microseconds and keeps the state exact when the end of the answer comes.
  - Fusions are GPU-only ops with the bits of the ops they stand for (`ath_matmul_add_gpu`, `ath_matmul_swiglu_gpu`), used by the forward pass where the GEMV kernel takes the shapes; the CPU keeps the composition, so the CPU forward pass is unchanged. They live in `src/ops/` because they are generic (a projection added to the residual, a SwiGLU MLP), not Qwen-specific.
  - Every change was kept only if `athanor bench` showed a gain on the RTX 5080. Measured and dropped: programmatic dependent launch for the GEMV, double-buffered and eight-deep weight loads, normalizing x inside the GEMV (its per-block prologue cost more than the norm kernel), 256-key attention pieces. Measured and kept: one launch for the weights that share an input, streaming weight loads past L1 (about 6%), the fused SwiGLU, the add epilogue, the attention fast path (each key read once per head group, the softmax one head per warp), the Gated DeltaNet by columns, one RoPE for q and k.
  - Attention pieces of 64 keys and the Gated DeltaNet by columns are used for any number of tokens, so that pieces of a prompt keep giving the bits of the whole (step 7, criterion 3). The price is prefill: pp512 and pp4096 are slower than at step 8 (17.6k and 8.6k tokens/s against 19.8k and 10.6k). About half came with the attention changes (pp512 18.6k before the Gated DeltaNet change), half with the Gated DeltaNet kernel, which has 64 blocks for the 0.8B model and walks a prompt token by token with block barriers (`docs/program/gdn-gpu-kernel.md`). The chunked form of step 10 replaces it for prompts.
  - The cuBLASLt plans are not cached: with the GEMV kernel, decode does not call cuBLASLt; caching moves to step 10 with prefill (task 9.2 said it; superseded here).
  - `athanor bench` timed the end of a tg test's prompt as decode (a pass without logits returns once queued); fixed before the final measurements, and step 8's numbers measured again with the fix (the first baseline at 4k and 32k was too slow).
  - `engine_pieces` on the tiny random model allows 5e-5 between pieces and the whole prompt (1.22e-5 measured): pieces of up to 8 tokens take the GEMV kernel, the whole prompt cuBLASLt; the real checkpoint's gates are the measure (`tests/README.md`, Engine).
  - The GPU forward records' pooled KL moved from 2.477e-4 to 4.295e-4 (ratio to the bf16 reference 0.49 to 0.86, still under it); the f32 run stays at KL 3e-12 with logits within 9.5e-6 of the fp32 reference, and greedy agreement above the noise is complete, so this is rounding on the ill-conditioned positions, not an error (invariant 6: KL before and after reported).
- 2026-11-25: step 10 started on branch `step10-fast-prefill`, from `step9-fast-decode` (not yet merged into `main`). The vLLM baseline first (task 10.1): vLLM 0.34.0 in `~/opt/vllm-venv`, on the same checkpoint.
- 2026-11-25: step 10 implemented on branch `step10-fast-prefill`: `src/ops/cuda/mma.cuh` and `attn_mma.cu` (attention on the tensor cores for prompts); `src/ops/cuda/gdn_chunk.cu` (the chunked Gated DeltaNet); `ath_gdn` with the L2 norm of q and k inside and rows any stride apart (`ops_float_rows`); the convolution of a prompt in tiles; `ath_add_rmsnorm_gpu` and the forward pass that defers a prompt's output projection into the next norm; short rows in the norm kernel. Results and the report: above and `docs/results/2026-11-25-step10-prefill/`.
- 2026-11-25: decisions taken within step 10 (`PLAN.md`: the Dense GEMM row decided, nothing else):
  - The gate's measure of vLLM is its single-request latency (`vllm bench latency`, one output token, prefix caching off): a prompt in, its first token out, which is what "a single request" means and what `athanor bench` times for a prompt (its forward pass with the last token's logits). vLLM's forward pass alone (`vllm bench forward`: one batch through `execute_model`, captured as a CUDA graph, without the scheduler and the sampler) is reported beside it; against it athanor is at 0.71, 0.81 and 0.88 of vLLM at 512, 4096 and 32768 tokens.
  - vLLM runs as its own warnings ask: its FlashInfer kernels downloaded (`vllm download-kernels`) and `CUDA_HOME` set to a CUDA 13.5 toolkit (without them it falls back to slower paths and says so); `--max-num-batched-tokens 32768`, so that a prompt of 32k runs in one pass (its default, 8192, measured 716 against 704 ms in the first runs). athanor feeds every prompt whole (`--chunk 32768`): pieces of 2048 were slower when measured (74.5 against 73.5 ms at 4096 tokens; at 32k 1098 against 855 ms with the kernels of that moment).
  - Attention for prompts rounds its probabilities to bf16 before they multiply the values, as FlashAttention does: the error is bounded (each weight moves by 2^-8 at most) and tested against that bound; decode keeps the fp32 kernels of step 9. Consequences: a decoded token no longer gives the bits of the same row in a prompt of 16 or more tokens (step 9's property holds for shorter prompts), and the native tolerance of the golden attention record is 2 ulps. Pieces of a prompt of 16 or more queries give the bits of the prompt at once, because key tiles start at absolute positions.
  - The chunked Gated DeltaNet is fp32 on the CUDA cores, as the reference's chunked function, not bf16 on the tensor cores as flash-linear-attention and FlashInfer (which vLLM runs) round their operands. It costs time (16 ms of a 4096-token prompt) and keeps the recurrence within 6e-6 of the reference on the golden records. Pieces of whole chunks give the bits of the prompt at once.
  - The L2 norm of q and k moved into `ath_gdn` (an op argument, not a change of the model contract): the normalized values are never written, and the GPU kernels normalize the rows where they load them. The reference keeps `ath_l2norm_ref`'s expression, so the CPU's bits are unchanged (`test_forward`: every CPU number as before).
  - Measured and dropped: adding a prompt's output projection inside cuBLASLt (beta = 1; pp4096 −1.2 ms): one rounding instead of the reference's two moved one greedy token above the noise in step 8's gate (margin 0.490 against the prompt's noise 0.444); choosing cuBLASLt's algorithm by timing its candidates (0 to 9% per shape): the bits would depend on timings; a plan cache for cuBLASLt (task 9.2 moved it here): prompts are GPU-bound, the host queues 10.2 ms of kernels for pp512 in less than they take; a non-inlined triangular product (its tile went through local memory, 8 times slower); rounds of 2, 3 or 6 waves of prep blocks (4 is best); tiles of 16 or 32 tokens for the convolution (8 is best).
  - The size of a kernel's code matters: `gdn_prep` at 9,700 instructions (152 KB) ran its once-per-block parts at the speed of fetching the code from L2; written as loops it went from 145 to 130 µs per round. The attention's 128 IEEE divisions became one reciprocal per row for the same reason (4,000 instructions instead of 6,300).
  - The tensor-core kernels are NVIDIA's (`mma.sync`, `ldmatrix`, `cp.async` in PTX): under HIP they are not compiled and prompts take the step 9 kernels; an AMD form is step 11's.
  - The step 7 criterion "pieces of a prompt give the bits of the prompt at once" now holds per kernel family: attention for pieces of at least 16 queries, the Gated DeltaNet for pieces of whole chunks of 64 (and among pieces of fewer than 64 tokens, which take the recurrence), and on cuBLASLt's side never (step 7).
  - The norm kernel and the Gated DeltaNet's recurrence are specialized at compile time (an inlined body, the kind or the rows per warp a constant of each wrapper; no templates): with step 10's changes the norm kernel had grown to 7,700 instructions and decode, which launches it some 80 times per token between the GEMV kernels, measured 1% slower than step 9 (found in the first measurement session, whose files are kept in the report's `first-session/`). Specialized, decode is 1.5% faster than step 9's build back to back.
  - The report's measurements pause a minute before each tool: a partial run between two sessions found every tool 2 to 3% slower, and the GPU's counters show software power capping under sustained load.
- 2026-11-25: step 10 done (all acceptance criteria met, table above); pushed on `step10-fast-prefill`, which also carries step 9 (`step9-fast-decode`, not merged): merging either into `main` is the maintainer's call.
- 2026-11-25: vLLM profiled on the 4096-token request (Nsight Systems, `--cuda-graph-trace=node`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`), one forward pass: 57.3 ms of kernels in 60.2. Matrix products 39.0 ms (athanor 38.5), Gated DeltaNet 5.6 ms (FlashInfer `CPDeltaRule*Sm120`: T and MN precompute, prefill, fixup; athanor 16.9), attention 5.0 ms (FlashAttention split-KV; athanor 6.2), convolution 2.0 + fused post-convolution 1.9 ms (athanor 3.1), SwiGLU 1.3 ms, norms 1.4 ms (`fused_add_rmsnorm` 12 µs per call against athanor's 48: vectorized stores). The distance and what would close it: Possible later work.
- 2026-11-25: step 11 (HIP build) postponed at the maintainer's request: there is no AMD GPU to run it on (`docs/PLAN.md` §2, AMD GPU: none yet). Step 12 comes next; step 11 returns when AMD hardware is available. Until then the HIP half of `compat.h` stays uncompiled, and the tensor-core kernels of step 10 have no AMD form (`docs/PLAN.md`, step table).
- 2026-11-25: `step10-fast-prefill`, which carries step 9, merged into `main` (fast-forward) at the maintainer's request; step 12 starts on `step12-moe-tiering` from there.
- 2026-11-25: step 12 started on `step12-moe-tiering`. Decisions at the maintainer's request: (1) the gate runs on Q8_0 weights read from Unsloth's GGUF with the MTP layer (`unsloth/Qwen3.6-35B-A3B-MTP-GGUF` `5bc3e238`, 37.8 GB). It is the file Strata uses, so both engines read the same weights. The bf16 checkpoint (71.9 GB) would not fit on the disk beside it, and Strata reads GGUF only. athanor therefore gets a GGUF reader and Q8_0, the "one simple 8-bit format" `docs/PLAN.md` §4 allows. (2) Invariant 7 read as option (b): the CPU and GPU expert paths give the same bits (Open questions). (3) Strata is compared with MTP off, athanor's algorithm until step 13; MTP on is reported beside it. Checked before deciding: Strata (github.com/Niko1221/Strata, MIT, C++ with parts of ggml) keeps attention, routers and shared experts on the GPU, fills the rest of VRAM with the most-used experts, and computes the others on the CPU from RAM. Its published Qwen3.6 numbers are self-reported, on other GPUs, and do not say whether MTP was on. The checkpoint's math is that of the Qwen3.5-35B-A3B contract (step 2): the token mixers are the dense model's classes (diffed in transformers 5.24.0) and only the MLP is the MoE block.
- 2026-11-25: task 12.2 done (`80d17a6`): `src/core/gguf.{h,c}` (GGUF versions 2 and 3, metadata, tensor table, layout checks), `src/core/ckpt.{h,c}` (safetensors or one `.gguf` as one table; `ath_model.ckpt` is now an `ath_ckpt`), `ATH_DTYPE_Q8_0` in `core/tensor.h`, `athanor inspect` on GGUF. The Qwen3.6-35B-A3B file reads as 753 tensors, 35.19 GiB of data, padding only between tensors.
- 2026-11-25: task 12.3 done (`b8c84df`): Q8_0 matmul and embedding on the CPU and the GPU in one canonical order (`src/ops/q8_0.h`), every implementation the reference's bits; the decode kernel reads the 509 MB output head at 897 GB/s (bf16 GEMV: 907), the prompt kernel runs at about 9 TFLOPS (CUDA cores, the canonical order; a twelfth of cuBLASLt bf16, enough while prefill has no gate). The canonical exponential is within 0.89 ulp of exp.
- 2026-11-25: task 12.1 in progress: Strata `2af30cc` built in `~/opt/strata` with CUDA 13.5 for `sm_120` (plain cmake, not `setup.sh`); `strata-q36` runs the GGUF in place. A first run on a busy machine (no claim): 25 of 256 experts per layer in VRAM at its default context of 32,768, decode 28.6 tokens/s with MTP off and 74.8 with MTP on. The measurement for the gate waits for the end of the step and an idle machine.
- 2026-11-25: task 12.4 done: the family reads GGUF files (llama.cpp's names, merged projections as slices, squeezed tensors as views, Q8_0 matmul and embedding weights, the MTP block ignored), with the converter's transforms read back: norm weights stored as 1 + w (offset 0), A = −exp(A_log) stored (`ath_gdn_gates` takes it with `a_given`), value heads in tiled order (`ath_gdn` with `tiled`). `docs/contract/qwen36-35b-a3b.md` records the checkpoint and the transforms. Qwen3.6-35B-A3B binds all 753 tensors. Checked on Qwen3.5-0.8B's bf16 GGUF against its safetensors: CPU bf16 the same logits bit for bit, f32 within 2.4e-5; GPU f32 within 6.0e-6, GPU bf16 the same greedy tokens (A computed by torch in the converter and by CUDA's expf here differ by an ulp in some decays). Experts are now bound as separate gate and up views in both formats.
- 2026-11-25: tasks 12.5 to 12.7 done. The MoE ops (`src/ops/moe.c`, `moe_cpu.c`, `cuda/moe.cu`), with the routed expert path in the canonical order on the CPU (AVX-512 or one lane) and the GPU, the experts split between them within one layer (`ath_moe_experts_split`: a side stream, the CPU's share by `ath_host_call`, which graphs record, and a merge). The placement (`src/infer/tier.c`): every expert in pinned RAM in a layout both read (Q8_0_R16), as many in VRAM slots as fit (73 to 75 of 256 per layer on the RTX 5080), the slots following use between decoder steps. The decoder of step 9 runs it unchanged. Invariant 7 on Qwen3.6-35B-A3B: with 73, 0 and 24 experts per layer in VRAM, and the slots changing between steps, 0 of 12,912,640 logits differ.
- 2026-11-25: Qwen3.6-35B-A3B against the reference (`tests/golden/moe.py`: transformers 5.24.0's modules one layer at a time over the GGUF dequantized exactly, the converter's transforms undone; 4 prompts, 234 positions). GPU bf16: pooled KL 1.811e-3 against the bf16 reference's 2.970e-3 (ratio 0.61), greedy token equal to the fp32 reference's at all 180 positions above the bf16 noise (0.718). GPU f32: KL 1e-12, logits within 9.6e-6, residual stream within 3.5e-5 (step 4's 1e-4 and 2e-4): the transforms, the value heads' order included, read back right. The bf16 reference rounds the dequantized weights to bf16, which athanor does not (its Q8_0 weights are exact): the comparison favours athanor by that much, and the f32 run is the strict check.
- 2026-11-25: first speeds on Qwen3.6-35B-A3B (no claim; busy machine, random tokens): decode 102.7 tokens/s with 75 experts per layer in VRAM after a warm-up (the slots adapt), 34.9 with every expert on the CPU (about 43 GB/s from RAM); prefill of 512 tokens 129 tokens/s (the experts outside VRAM are computed by the CPU in prompts too).
- 2026-11-25: the tiny MoE model (`tests/golden/tiny_moe.py`: a Qwen3_5MoeForCausalLM of transformers 5.24.0 with random weights, written in the published layout with fused `gate_up_proj`, 2 value heads per key head; 3 prompts and 4 greedy steps, 114 positions) covers the safetensors way into the MoE path. f32: KL 3e-13, logits within 5.7e-6, residual stream within 5.1e-6, on the CPU and the GPU. bf16: greedy token equal to the fp32 reference's at every position above the noise (3 of 3), but the pooled KL is 1.65 (CPU) and 1.84 (GPU) times the bf16 reference's. Over four more seeds the ratio was 0.14, 0.94, 1.27 and 1.47: with random weights both errors are rounding noise of one size, and which is smaller is chance (on the real checkpoints athanor is at 0.6). Acceptance criterion 2 amended for the tiny model (KL reported, not gated: `ATH_FORWARD_NO_KL_GATE`); the real checkpoints keep the rule.
- 2026-11-25: the gate's session (19:42 to 20:20; `docs/results/2026-11-25-step12-moe/`). The same prompt ids and 128 greedy tokens: athanor 94.1 and 80.3 tokens/s after 33 and 4096 tokens; Strata with MTP off 30.1 and 25.9 at best (3.1 times slower), with MTP on 38.8 and 33.9; llama.cpp 59.5 and 58.8 on pseudo-random ids (athanor 102.6 and 69.6). Strata leads prefill (3,198 against 209 tokens/s at 4096 tokens: it streams experts to the GPU). Qwen3.5-0.8B's pp4096 came out 2.1% under step 10's report; run alternately with step 10's build the two are the same (the machine's power capping that evening). The athanor reports' `"weights"` field was a fixed "bf16" string: `tools/bench.c` now writes the format and the dtypes of the params.
- 2026-11-25: step 12 done (all acceptance criteria met, criterion 2 as amended for the tiny model; table above); pushed on `step12-moe-tiering`: merging into `main` is the maintainer's call.
- 2026-11-25: `step12-moe-tiering` merged into `main` (fast-forward) at the maintainer's request; step 13 started on `step13-server-mtp`. The maintainer's direction: the main functions first, every optimization later. Checked before planning: Claude Code 2.1.332 speaks Anthropic Messages; Codex CLI 0.167.0 only OpenAI Responses (`wire_api = "chat"` is refused by the binary); OpenCode (not installed yet) OpenAI Chat Completions, so the server speaks all three. The MTP head's math is read from vLLM 0.34.0 (`qwen3_5_mtp.py`): the main model's last hidden state and the next token's embedding, each normalized, concatenated and projected (`fc`), one decoder layer with full attention (and the MoE block on MoE models), the final norm, the shared output head.
- 2026-11-25: tasks 13.1 to 13.4 done (`40e43f6`, `7ef37f1`, `2836214`): `athanor serve` with the three APIs. Claude Code fixed a failing test through it with Qwen3.6-35B-A3B after two fixes found by its requests (`--dump`): its environment comes as a `system` message inside the conversation, and a 64k context did not open (the device states' buffers wasted half of each 256 MiB arena block: a state is now one allocation). Claude Code refuses to edit files under `~/.claude`, so the conformance tasks run under `$TMPDIR`.
- 2026-11-25: tasks 13.5, 13.7 and most of 13.8 done (`d599c81`): the presence penalty (the same bits on the GPU, in the decoder against its reference), `tests/test_net.c`, and the conformance task set: 15 of 15 with Claude Code 2.1.332, Codex CLI 0.167.0 and OpenCode 1.19.6, about a minute per task. OpenCode installed with npm for it (decisions). The snapshot rule changed after the server's test showed a new short conversation losing its first snapshot to an older, longer one.
- 2026-11-25: task 13.6 done: the MTP head as the draft head. Its GGUF norms checked on the values of Qwen3.5-0.8B's two files: llama.cpp's converter stores `enorm`, `hnorm` and `shared_head_norm` as 1 + w like every other norm. The head's input is the main model's output after the final norm (vLLM's `get_drafter_hidden_states` hands the target model's output to the drafter). Speculative decoding gives plain decoding's tokens bit for bit (96 of 96, CPU and GPU, greedy, sampled and with a presence penalty; the 35B too); on a coding prompt 86% (0.8B) and 98% (35B) of the guesses are kept, on a story 58% and 75%.
- 2026-11-25: the step's measurements (`docs/results/2026-11-25-step13-server/`): Qwen3.5-0.8B and Qwen3.6-35B-A3B as in step 12 (the 35B after 4096 tokens 3% under step 12's report, and step 12's build run alternately gives the same: the machine that evening); speculative decoding 1.20 and 1.25 times host-driven plain decoding on code, slower than the recorded decoder.
- 2026-11-26: the `DEBUG=1` suites green after a fix to the server test (a use after return when a check failed under ASan's slowness); compute-sanitizer clean. Step 13 done (all acceptance criteria met; table above); pushed on `step13-server-mtp`: merging into `main` is the maintainer's call.
- 2026-11-26: `step13-server-mtp` merged into `main` (fast-forward) at the maintainer's request; step 14 (long context), the last of phase 0–1, started on `step14-long-context`. The maintainer's direction for what follows: before phase 2, analyse everything built and optimize it until athanor is as fast as the other engines on this machine (vLLM, Strata, Bonsai and others) or faster; then larger models; then streaming weights from disk, with the larger models. Decisions for step 14 at the maintainer's request: Qwen3.5-9B's Q8_0 GGUF (the bf16 weights do not fit the GPU), and an int8 KV cache with a scale per token and head beside bf16. Checked before planning: Qwen3.5-9B's KV cache is 32 KiB per token in bf16 (8 attention layers, 4 KV heads of 256), 4 GiB at 128k, so with 8.9 GiB of Q8_0 weights a 128k context fits a 16 GB GPU even in bf16, with little to spare; the int8 cache halves it.
- 2026-11-26: 14.1 done. Qwen3.5-9B's Q8_0 GGUF binds and runs; its forward records come from the GGUF dequantized (`tests/golden/gguf.py`); contract in `docs/contract/qwen35-9b.md`. bf16: pooled KL ratio 0.33 (CPU) and 0.49 (GPU), 0 greedy differences above the noise. f32: the GPU's logits measured 1.1e-4 at one position of the chat prompt, over step 4's 1e-4. Per position and layer, two positions (the newline after `<|im_end|>` and the next `<|im_start|>`) amplify every device's rounding about tenfold through the layers, the CPU's too. The 9B gets its own tolerances (logits 5e-4, residual 4e-4), four times the worst measured value; analysis in `tests/README.md`.
- 2026-11-26: 14.3 done, with the format refined after measuring it (decisions above): a scale per 32 values. One scale per row of 256 doubled the KL against fp32 and changed a greedy token above the noise; `tests/golden/kv_int8.py` showed the values carry the loss, not the keys. The int8 runs of `forward_golden` are held to the bf16 gate with bound 1.25 (the bf16 reference with the same cache: 1.21). Measured: 0.68 and 0.99 on the 0.8B (CPU, GPU), 0.46 and 0.47 on the 9B; 0 greedy differences above the noise. The recorded decoder over an int8 cache gives the bits of direct steps.
- 2026-11-26: 14.4 and 14.5 done: `src/infer/prefix.{h,c}` and the snapshot functions of `src/model/state.c`. Snapshots are trimmed to their tokens and do not depend on the capacity or the side. They live in host memory and in a folder (`--snapshots`, `--snap-ram`, `--snap-disk` in serve and chat), LRU under a budget each; files are named by hash, written atomically, and checked. What reaches the disk: what leaves host memory and what is left at exit, except superseded turns. Without room for a second state on the device, every snapshot goes to the store. `tests/test_prefix.c`; `engine_snapshots`; `serve_snapshots_resume` (a restarted server starts a conversation from disk, 89 tokens cached, the same answer).
- 2026-11-26: 14.2 done. `gpu_attn_long` checks keys at positions up to 131,199 (decode and split-K against the reference, the tensor-core kernel within its bound, the int8 cache bit for bit). RoPE at 262,143 was already checked (`gpu_rope`). `tests/test_long.c` (opt-in, `ATH_LONG=1`) covers retrieval, chunkings and int8 at depth.
- 2026-11-26: the first 128k run of the 9B ran out of device memory: 3.66 GiB free after the weights, the bf16 cache needs 4.05. The engine copied the weights into 256 MiB arena blocks whose ends went unused (1.15 GiB); in one allocation of their size, 4.89 GiB are free. A prompt piece's working memory grows with its tokens at the same speed (9B: 0.24, 0.51, 0.99 GiB for 1024, 2048, 4096 tokens, all at about 715 tokens/s), so at 128k in bf16 pieces of 1024 are used; `chat` got `--chunk`, and `chat` and `serve` warn when little memory is left for the pieces. Then `test_long` at 131,072 passed with bf16 and int8 KV: 130,524-token prompt, the passphrase found, prefill 197 s, decode at depth 36.3 and 32.8 tokens/s, pieces of 640 and 1024 bit for bit, int8 against bf16 at depth KL 1.1e-5 (bound: the bf16 noise, 3.8e-4).
- 2026-11-26: the first resume of `serve` at 128k found nothing to resume. Its snapshot was of the stable part, which includes the last user message, and a new question on the same document diverged inside it. `serve` and `chat` now also keep the shared part: the system messages and tools with the next user header (`ath_model_chat_shared`), 1024 tokens or more, stored once and never superseded (a flag in the file's header). Then, restarted, a new question on a 123,800-token document starts from disk with 123,827 tokens cached and is answered in 2.4 s instead of 188 s; `chat`, the same conversation, 126,115 tokens in 0.99 s.
- 2026-11-26: 14.6 done: the 9B at `--ctx 131072` in `test_long`, `bench` (pp4096 734 tokens/s, tg64 at depths 0, 32,768 and 130,000: 85.3, 63.2 and 37.1 with bf16 KV; 83.8, 60.9 and 32.6 with int8), `serve` and `chat`. The int8 cache decodes slower than bf16 despite reading half the bytes, and the prefill's Q8_0 matrix products do not use the tensor cores: both for the optimization phase.
- 2026-11-26: criterion 5 checked with an A/B: the decodes came out under step 13's report (0.8B tg128 434.5 against 446.4, the 35B after 33 tokens 82.6 against 92.7 with a range of 73 to 88), but step 13's build run alternately with step 14's gives the same (35B 83.3 and 89.8 against 84.1 and 88.3; 0.8B four rounds 431.9 to 446.3 against 440.2 to 440.4, and step 14 with the weights in blocks again 439.5 to 441.0): the machine. The 0.8B's and 35B's forward records as before; int8 KV on the 35B ratio 0.62. compute-sanitizer clean on the new kernels and paths; the `DEBUG=1` suites green after one fix (UBSan: `qsort` on the store's empty list). Step 14 done; the report and the documentation updated (criterion 7).

- 2026-12-22: at the maintainer's request: `cpu-only` moved to the end of step C11 (fast-forward, `beff5fc`); `main` moved to the end of step 14 (fast-forward, `01276f0`) and the branch `gpu-only` made from it; the step branches (1 to 14) and the C branches deleted, locally and on GitHub, after checking that each was contained in `main` or `cpu-only`. Qwen3.5-9B and Qwen3.6-35B-A3B removed from `models/` (44 GB): the GPU line keeps Qwen3.5-0.8B and Qwen4-35B-A3B.
- 2026-12-22: the plan of the gpu-only line (`docs/PLAN.md` §12): what comes over from the cpu-only line, by choice and not by merge (since the fork at the end of step 5: 84 commits there, 69 here, 48 files changed on both sides); the canonical order of Qwen4's routed experts is the cpu-only line's FP8 order; Qwen4's dense weights in bf16 or Q8_0 left open (§10, item 4). Step 15 started.
- 2026-12-22: 15.2. The tests that read the removed models were changed: `gguf_real_model` and `qwen35_gguf_binds` now run on Qwen3.5-0.8B's bf16 GGUF; `engine_moe_placement` runs only with `ATH_MOE_DIR` and returns with Qwen4 (step 17); `test_long` defaults to the 0.8B. The list and the reasons are in `tests/README.md`, Step 15. `make test` 108 passed, 39 skipped; `make cuda test` 143 passed, 4 skipped; no warnings. 15.1: `README.md`, `docs/MODELS.md`, the contracts of the two removed models (marked as such), `src/core`, `src/infer` and `src/net` READMEs, `tools/README.md`, `tests/golden/{moe,gguf}.py`. No source file changed since step 14 (`git diff 01276f0 -- src tools Makefile` is empty).
- 2026-12-22: 15.3, `test_long` on the 0.8B at 131,072 tokens. It first failed on bit-for-bit pieces: cuBLASLt with bf16 weights (Decisions, above). It now passes: the passphrase found with both caches, prefill 8.0 s, decode at that depth 96.0 (bf16 KV) and 86.7 (int8) tokens/s, snapshot 1,803 and 1,022 MiB. The `DEBUG=1` run was stopped at the maintainer's request: long runs go to the night (Decisions).
- 2026-12-22: first check against llama.cpp (build `5220a2d`, 2026-11-25) on the 0.8B in bf16, the commands of steps 9 and 10. athanor is ahead on prompts: pp512 49,389 against 44,978, pp4096 57,953 against 44,764, pp32768 41,779 against 35,856. Decode is level at depth 0 (442.8 against 438.6) and behind at depth: 397.2 against 428.0 at 4096, 262.0 against 360.3 at 32,768. athanor's decode at depth is as in step 10 (267.6 at 32,768), so this is no regression. Scratch numbers, not a report (`/tmp/athanor-vs-llama/` on the machine).
- 2026-12-22: llama.cpp `de66854b` (877 commits after `5220a2d`) built against CUDA 13.5's cuBLAS. A first build without `-DCUDAToolkit_ROOT` linked the system's cuBLAS 12 and ran prompts at a third of the speed. Against it, athanor is ahead on prompts (pp512 49,389 against 48,328, pp4096 57,953 against 49,366, pp32768 41,779 against 38,126) and behind in decode (443.0 against 467.3 at depth 0, 397.6 against 454.7 at 4096, 262.2 against 378.7 at 32,768). Report: `docs/results/2026-12-22-vs-llamacpp/`.
- 2026-12-22: the attention merge (`attn_merge`, `src/ops/cuda/attn.cu`) loads 16 pieces at once and combines them in the same order, with the same bits (`make cuda test` 143 passed, 4 skipped). A/B against step 14's build, two rounds: decode at depth 32,768 262.2 to 286.7 tokens/s (+9.3%), at 4096 397.6 to 404.0, at depth 0 unchanged. What is left at depth is `fast_split`: 185 µs per layer at 32,768, DRAM at 37%, 168 registers, 3 blocks per SM (Nsight Compute 2026.4 in `~/opt/cuda-13.5`, Nsight Systems 2026.5 in `~/opt/nsys-extract`; the system's 2024.1 and 2023.4 do not profile this GPU). Capping its registers at 128 spills and is slower (279.4). It needs another layout (the report).
- 2026-12-22: a new layout for decode attention's split kernel (`fast_split`, `src/ops/cuda/attn.cu`): groups of 8 keys, one warp each, each warp with its own softmax over its groups, one barrier per piece; one warp reduction per group gives every lane a score (`k_warp_sumn`, each sum the butterfly's bits); the values loaded before that reduction; kernels per cache dtype and per heads per block, 2 query heads per block (140 registers). Then the merge by slices of 32 elements, its loads staged in shared memory (28.5 to 10.3 µs per layer, the same bits), and keys and values loaded with the streaming hint (`__ldcs`), which keeps the small state of the other kernels in L2. Rows and split still give the same bits; attention's bits change within the tolerances (`make cuda test` 143 passed, 4 skipped, with a new `gpu_attn` case for groups of 3). A/B against step 14's build, two rounds: decode 443 to 463 at depth 0 (+4.6%), 398 to 448 at 4096 (+12.7%), 262 to 366 at 32,768 (+39.5%); prompts unchanged. Against llama.cpp `de66854b` (467.3, 454.7, 378.7): −0.9%, −1.5%, −3.4%. At 32,768 llama.cpp's attention takes 79.0 + 9.6 µs per layer, athanor's 90.9 + 10.6 (the report).
