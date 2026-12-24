# src/infer

The inference engine. Decode at batch 1 is limited by memory bandwidth, so the goal is to read every byte of weights once per token and nothing else. Introduced in step 8.

| File | Content | Step |
| --- | --- | --- |
| `engine.h`, `engine.c` | a model on a GPU: the device opened, every param the forward pass reads copied there once, the `ath_exec` a GPU pass needs (device, weights, scratch), sequence states on the device; the decoder, one token at a time in a recorded graph with the choice on the device (step 9); the routed experts of a MoE model handed to a placement (`ath_engine_open_tier`, step 12), and the placement updated between decoder steps; params flagged `ATH_P_HOST` stay in host memory (and, 2026-12-23, a MoE model's embedding table with an output matrix of its own goes to pinned host memory unless `ath_place_opts.embed_dev`: one row per token over the bus, its room given to experts: 76 to 93 per layer on Mistral 5), and with `ath_place_opts.dense_q8` the dense matmul weights `ath_engine_dense_q8` picks are quantized to Q8_0 on the way (step 16); the batched decoder (`ath_seqdec`, step 20): a step of up to 16 sequences in one pass (`ath_model_forward_seqs`), each with its sampler, the same tokens each gets alone | 8 (load, states, exec), 9 (decoder), 12, 16, 20 |
| `prefix.h`, `prefix.c` | snapshots of a sequence at prefixes of its tokens: trimmed states (`ath_state_snap_*`, `src/model/state.c`) in host memory and in a folder on disk, each under a byte budget, least recently used first out; the longest stored prefix of a prompt; files named by hash, written atomically, checked when read (below) | 14 |
| `state.c` | paged KV cache: not yet. The state of one sequence, on the host or on a device, is in `src/model/state.c` (steps 4 and 8), with its snapshots (step 14) | — |
| `sched.c` | request queue, small continuous batching for the server | 13 |
| `tier.h`, `tier.c` | MoE expert placement (`ath_placement`, step 12): every routed expert in pinned RAM, regrouped for the CPU; slots in VRAM for as many as fit; the tables a pass reads (`ath_exec.experts`); the slots follow use between passes; FP8 experts (Qwen4) quantized to Q8_0 on the way as the reference dequantizes them, or to bf16 when too small for Q8_0's groups (step 16). MXFP4 experts (Mistral 5) keep their bytes: two matrices, one copy per expert (step 19). Disk and a copy-or-compute cost model: not yet (below) | 12, 16 |
| `spec.h`, `spec.c` | speculative decoding with the model's draft head (the MTP head): a guess verified in the same pass as the next token, the tokens of plain decoding whatever the guesses; driven from the host, or (2026-12-23, Mistral 5; 2026-12-24, Qwen4) a recorded step on the GPU | 13, 19 |

## Sequence state

| Layer type | State | Size vs context |
| --- | --- | --- |
| Full attention (one in four) | paged KV cache, quantizable | linear |
| Gated DeltaNet (three in four) | recurrent matrix per head + conv state | constant |

Hybrid models make prefix snapshots small: three layers in four keep a fixed-size recurrent and conv state, and only the attention layers keep KV rows that grow with the prefix. A snapshot saved on disk survives a restart, so a harness that resends a long system prompt and tool list resumes it instead of recomputing it (step 14).

## Prefix snapshots (step 14)

A recurrent state cannot be rolled back, so a prompt that begins with tokens already run starts from a snapshot taken after them. `athanor serve` and `athanor chat` keep one on the device (step 13); `prefix.c` keeps more:

- **Trimmed.** A snapshot holds, of every KV buffer, the rows of the tokens it has (keys, values, and in int8 their scales), and every fixed buffer whole (`ath_state_snap_save`, `src/model/state.c`). Its bytes do not depend on the state's capacity, nor on the side: a snapshot of a device state loads into a host state and the other way round. Loaded into a state of the same model and dtypes, the sequence goes on with the same bits (`tests/test_prefix.c`, `tests/test_engine.c`).
- **Host memory** (default 8 GiB, `--snap-ram`) and **disk** (`--snapshots <dir>`, default 64 GiB, `--snap-disk`), each least recently used first out. A prompt starts from the longest prefix held by the state, the device's snapshot or the store.
- **Two snapshots per prompt.** The stable part (the conversation without the assistant's header: the next turn begins with it) and, when it is 1024 tokens or more and not stored yet, the shared part: the leading system messages and the tools with the next user header (`ath_model_chat_shared`), which an agent's next session begins with too. A new question on the same document or a new session of the same agent starts from the shared part.
- **What reaches the disk.** A snapshot goes there when it leaves host memory and when the program stops, unless it is superseded: a longer snapshot begins with its tokens, they were only ever followed one way, and it was not saved as shared. The earlier turns of a conversation are not written; its latest turn and the shared parts are (the flag is in the file's header). On a device with room for two states the snapshot there goes to the store only when a new one does not continue it, and when the program stops; without that room (a long context) every snapshot goes to the store.
- **Files.** One per snapshot, named by the SHA-256 of the store's identity and the tokens. A header (magic, version, identity, dtypes, token counts, payload size and XXH64, its own XXH64), the tokens, the payload. The identity is a hash of the model (family, config, every tensor's name, dtype, shape, size, and its first and last 4 KiB) and the state's dtypes. Written under a temporary name, synced, renamed; the files' times record the order of use. A file of another model or other dtypes is left alone; a damaged or truncated one is not used, and one whose payload does not check out when loaded is deleted.

## MoE placement (step 12)

Measured on Qwen3.6-35B-A3B, removed from the machine on 2026-12-22 (step 15); until Qwen4's experts are placed (step 17) tiering is tested on tiny checkpoints and at op level (`tests/README.md`, Step 15). A MoE model larger than the GPU (Qwen3.6-35B-A3B in Q8_0: 2.6 GB of attention, Gated DeltaNet, shared experts, embeddings and head, 34.2 GB of routed experts) keeps its routed experts in RAM and a share of them in VRAM. `tier.c` (`ath_placement`):

Step 17, prompts (`ath_place_opts.stream_tokens`, 64 tokens or more): every routed expert runs on the GPU, the ones away from it copied from pinned memory into a ring of `ATH_PLACE_RING` (96) experts, reserved before the slots are counted; the tier links each layer to the next (`ath_moe_experts.next`) so that the ring copies the next layer's first experts while the attention between the two runs. On Qwen4-35B-A3B: 72 of 256 experts per layer in device memory, 24 GB copied per call (`src/ops/README.md`, `docs/STATUS.md`).

| Where | Holds |
| --- | --- |
| VRAM, the engine's copies | every param but the routed experts |
| VRAM, slots | as many experts per layer as fit after a reserve (2 GiB by default, for states and working memory), the same number in every layer: 73 to 75 of 256 on the RTX 5080 |
| Pinned RAM | every routed expert, in Q8_0_R16 (core/tensor.h: the CPU's layout, which the GPU reads too, so that moving an expert into a slot is one asynchronous copy) |

A pass computes the experts in slots on the GPU and the others on the CPU from pinned RAM, in parallel (`ath_moe_experts_split`, `src/ops/moe.c`; since 2026-12-24 a recorded step calls the CPU through a count in pinned memory, and the thread that launched the step serves it: `ath_moe_serve`), with the same bits whichever computes an expert (AGENTS.md invariant 7, option (b)): the logits do not depend on the number of slots or on what they hold (`tests/test_engine.c`, `engine_moe_placement`). The CPU's share counts how often each expert is chosen; after every pass (`ath_place_update`, called by the decoder between steps; `period` for fewer) the most chosen experts of a layer move into the slots of the least chosen, at most `moves` (16) at a time. What ranks them is a score (2026-12-24, `ath_place_age`, `ath_place_pick`): a choice adds 256, every update takes 1/32 away, and a move must win by one choice and a half. The whole counts before it, less a quarter every 4 passes, never fell below 3, so a server's slots froze on its earlier texts (`docs/results/2026-12-24-expert-cache/`). A move is a copy on the host-to-device stream and a change of two tables (the device's, which the kernels read, and the host's flags, which the CPU reads); no pass is running then, so a captured decode step simply sees the new places at its next replay. Since 2026-12-22 (item B of `docs/PLAN.md` §12) the device never waits for a move: the expert going out leaves both tables at once (the CPU computes it from then on), the one coming in is copied into its slot on the host-to-device stream while the next passes run, each layer's copies followed by an event (`ath_event_done`), and the first update that finds a layer's event done puts its experts in; the table goes to the device before the next pass. Since 2026-12-23 the table is copied from pinned memory on the host-to-device stream ahead of the new moves' copies, and the compute stream waits for that copy alone: queued on the compute stream from pageable memory, it had waited behind the copies of the moves (3.5 ms every fourth Mistral 5 token). No new moves start while copies are under way. The bus (2026-12-23, `ath_place_opts.bus`, MXFP4 experts only): the device reads a share of the experts away from it where they are, in pinned memory, while the CPU computes the others (`ATH_MOE_BUS_PICK` in `src/ops/ops.h`); the tier gives each layer the host copies' table in device memory (`bus_tab`) and a table per pass (`bus_pass`). Since the experts run beside the mixer (later on 2026-12-23) the bus is off by default (`ATH_PLACE_BUS` 0): the side stream's kernels that read over the bus hold SMs while they wait on it and slow the mixer's kernels more than the CPU's share saves (Mistral 5 after 4096 tokens: 91.4 tokens/s without, 87.2 with 15%, 85.0 with 33%). The CPU's pool has one thread fewer than the CPUs, so that the thread waiting for the GPU keeps a core (83.5 tokens/s with every CPU, 89 to 92 with 5 to 7). The decoder's choices are the only counts: a prompt's, counted on the device beside the sort of a streamed pass, made the slots worse (prompts choose other experts than the tokens decoded after them; `docs/STATUS.md`).

Not done in step 12: a disk tier (a model whose experts do not fit in RAM), a cost model choosing between copying an expert and computing it on the CPU (prompts compute the experts outside VRAM on the CPU too, which is slow for long prompts), prefetching the next layer's experts from the router's choice.

## Interfaces

C API in `include/athanor.h` (load, session, prefill, decode, sample, free); `athanor chat`; `athanor serve` through `src/net`.

## The engine (step 8)

```c
ath_engine e;                                          /* must stay where it is while open */
ATH_CHECK(ath_engine_open(&e, &model, 0, &arena));     /* device 0; 1.40 GiB for Qwen3.5-0.8B */
ath_state s;
ATH_CHECK(ath_engine_state(&e, &s, ATH_DTYPE_BF16, 8192, &arena));
ATH_CHECK(ath_model_forward(&model, &batch, &s, NULL, &scratch, &e.exec));
ath_engine_close(&e);
```

- **Weights.** Every param not flagged `ATH_P_UNUSED` is copied from the memory-mapped checkpoint to the device, once, with its dtype and bytes unchanged (bf16). The copies are indexed like `m->params`, which is how a family's forward pass finds them (`ath_exec.weights`). The vision encoder stays on the host, and so does the draft head (`ATH_P_DRAFT`, step 13) unless the engine is opened with `ath_place_opts.draft`, which also places its layer's routed experts with the others.
- **Memory.** Three device arenas: the weights for the engine's life, the states, and the scratch memory of one pass, released after every call.
- **One sequence per batch.** Batches of several sequences, paged KV memory, graph capture and sampling on the GPU come with fast decode and the server (steps 9 and 13).
- **Checked** by `tests/test_engine.c` (the copies byte for byte, states on the device, sequences in pieces, and the gate: greedy generation against the reference on 50 prompts of 256 tokens) and by the GPU runs of `tests/test_forward.c` (`tests/README.md`, Engine).

## The decoder (step 9)

`ath_decoder` runs one token at a time on the engine's device. A step is the forward pass of the token as a device batch (`ATH_BATCH_DEVICE`: token, position and logits in device memory, so nothing in the pass depends on how many tokens the state holds) followed by the choice of the next token on the GPU (`ath_sample_gpu`, greedy or top-k up to 64; otherwise the logits are copied to pinned memory and `ath_sample_ref` chooses on the host). The first step runs that work directly, which also sizes the scratch memory; the second records it in a graph (`ath_graph`, `src/backend/README.md`); every later step writes the token, its position and the uniform number into pinned memory, launches the graph and reads 4 bytes back. A replayed step advances `n_past` as `ath_model_forward` would.

- **One launch per token.** Some 300 kernels, recorded once. The step 8 decode launched them one by one from the host and waited for the logits at every token.
- **The same bits.** A replayed step gives the logits of the same step run directly (`tests/test_engine.c`, `engine_decoder`), and the tokens `ath_sample_ref` chooses with the same uniform numbers.
- **What may change between steps.** The state may be reset or copied into, and other forward calls on it may come between steps: its buffers and the engine's scratch memory stay where they are, which is what the recording relies on. Another state or another sampler needs another decoder.

## Several sequences (step 20)

`ath_seqdec` decodes up to 16 sequences together: a step runs the next token of each in one forward pass (`ath_model_forward_seqs`: the weights read once for all; the ops with a state a row at a time, each on its own state), then each row's choice with its own sampler and presence buffer, on the device when the sampler allows it. Each sequence gets the tokens a decoder of it alone gives (`test_engine engine_seqs`). The step is recorded the second time the same rows (states, samplers, presence buffers, and each row's side of graph_until) come in a row, and replayed until they change. A server's slots are its users (`src/net/README.md`, Several users at once); `athanor bench --seqs n` measures it. Qwen4 after 4096 tokens: 115.9, 167.3, 230.8 and 278.8 tokens/s of all the sequences for 1, 2, 4 and 8; Mistral 5, whose experts are mostly in host memory, 95.3, 123.4, 127.6, 91.5 (`docs/results/2026-12-23-step20-multiuser/`).

## Speculative decoding (step 13)

`ath_spec` (`spec.h`) decodes with the model's draft head (multi-token prediction: `ath_model_draft`, `docs/contract/qwen35-0.8b.md`, Draft head). A step runs the next token and the head's guess at the token after it through the main model in one pass, chooses the token after the next token from the first row's logits as plain decoding would (the same sampler, the same uniform number), and keeps the second row's choice too when the first choice equals the guess. So the tokens are plain decoding's, whatever the guesses: `tests/test_spec.c` checks it bit for bit on the CPU and the GPU, greedy, sampled and with a presence penalty. It holds because a pass of two or three tokens gives each row the bits of a pass of one: the GEMV kernels take up to 8 rows with each row's arithmetic unchanged, and the Gated DeltaNet runs its recurrent kernel below `ATH_GDN_CHUNK_MIN_T` tokens.

| Case | What happens |
| --- | --- |
| guess kept | two tokens for one pass; the head then runs over the pass's positions and guesses again |
| guess wrong | one token; the convolution and recurrent states and the head's waiting input are copied back from before the pass (the attention caches need nothing: rows past `n_past` are never read); the next pass runs the pending token, the new one and the next guess (three tokens) |
| wrong twice in a row | the two pending tokens run in a pass of their own, so that a pass never holds more than three |

`ath_spec_feed` runs a prompt through the main model and the head, so that the head's cache covers it; the state keeps where the head stands (`n_draft`, `ATH_STATE_HIDDEN`), which makes snapshots work unchanged.

Measured on the RTX 5080 (greedy, a coding prompt of 63 tokens, 256 and 128 generated tokens; `docs/results/2026-11-25-step13-server/`):

| Model | guesses kept | speculative (host-driven) | plain, host-driven (`--direct`) | plain, decoder (recorded graph) |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 86% | 427 tok/s | 357 tok/s | 438 tok/s |
| Qwen3.6-35B-A3B | 98% | 54.9 tok/s | 44.4 tok/s | 79.1 tok/s |

Against the plain decode of the same kind (forward calls from the host), speculative decoding is 1.2× faster; against the decoder's recorded graph it is not yet, since each of its passes pays the launches the graph saves. Recording the verifying and drafting passes (four shapes: 2 or 3 tokens, 1 to 3 rows of the head) is the next step for it (`docs/STATUS.md`, Possible later work). On the 35B a pass of two tokens also reads up to twice the routed experts on the CPU, which limits what a guess can save.

The recorded step (2026-12-23, `spec.h`): on a GPU, for a family whose pass writes its fixed-size states as they are after its first token (`ath_batch.snap`, `ath_family.snap`: Mistral 5, Qwen4, whose n-gram token ids are kept in host memory too) and whose draft head takes device rows, with a sampler the device applies (no presence penalty), a step is one graph: the pending token and the guess in a pass of two, both choices on the device, the draft head on its two rows (the first is right either way) with both guesses chosen there, 16 bytes back. A wrong guess costs a copy of the states from the side and leaves the draft's second row to be rewritten; nothing runs twice. Mistral 5 after 4096 tokens: 73.0 tokens/s with 68% of the guesses kept, against 68.5 without the head (29.1 host-driven); greedy chat gives the same text with and without it.
