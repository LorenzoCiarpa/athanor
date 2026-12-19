# Qwen4-35B-A3B on the CPU (steps C9 and C10)

2026-12-19, branch `c9-qwen4`. athanor runs Qwen4-35B-A3B (`qwen4_moe`, released 2026-12-04) from its official FP8 checkpoint, `Qwen/Qwen4-35B-A3B-FP8` (revision `96ea0a85`, 33 shards, 60.2 GB): the routed experts and the n-gram table in F8_E4M3 with scales, every other weight bf16. Its MTP head is athanor's draft head (step C10).

Machine: Ryzen 7 9800X3D (8 cores, AVX-512 with BF16), 64 GB DDR5 (59 usable; measured bandwidth 62.7 GB/s). Greedy, 8 threads, bf16 activations. Scripts: `run.sh` (chat on the six prompts of steps C6 and C7 and the bench), `summary.sh`; output in `run1/`.

## Correctness

Against the pinned reference (transformers `71c2a8c1ddbf`), run layer by layer (`tests/golden/dump_qwen4.py`: the model in bf16 does not fit in memory), on a 35-token chat prompt and 3 greedy tokens (`tests/test_qwen4`, `qwen4_real_golden`):

| | athanor | the reference in bf16 |
| --- | --- | --- |
| mean KL against the reference in f32 | 6.019e-02 | 6.043e-02 |
| greedy tokens as f32's | 34 of 38 | 31 of 38 |
| relative RMS of the residual against f32, layers 1 / 16 / final mix's input | 0.016 / 0.044 / 0.129 | 0.012 / 0.046 / 0.151 |
| the draft head on the f32 reference's rows: mean KL against the reference's head in f32 | 1.99e-03 | 3.17e-02 (on its own rows) |

bf16 costs this model a mean KL of 0.06 against f32, about 300 times what it costs Qwen3.5-0.8B: the residual of four branches grows to |x| = 128 by the last layer, and the experts' weights, FP8 times an f32 scale, lose bits when rounded to bf16 (as transformers' loader rounds them). athanor sits where the reference does.

The text side: the chat encoding of the checkpoint's `encoding_qwen4.py` byte for byte on 26 conversations, its parser on 9 outputs, and the tokenizer (`tokenizer-compat/tokenizer.json`) on 28.3 million tokens of `text.py`'s corpus, with the ids of the tokenizers library (`tests/golden/text_qwen4.py`).

Speculative decoding gives the tokens of plain decoding: the answers below are byte-identical with and without `--mtp`.

## Speed

### Chat (256 tokens, thinking off)

tokens/s; `g1`: one guess per pass (`--mtp --mtp-guesses 1`); `chain`: the default chains (up to 6 guesses, cut below 0.3).

| # | prompt | plain | g1 | chain | g1: guesses kept | chain: passes, guesses kept |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Python function (CSV) | 8.6 | 14.3 | 18.5 | 92% | 61 passes, 58% of 337 |
| 2 | short story | 8.7 | 11.2 | 11.0 | 53% | 128 passes, 30% of 428 |
| 3 | photosynthesis (Italian) | 8.7 | 12.6 | 11.7 | 67% | 114 passes, 30% of 477 |
| 4 | JSON array | 8.8 | 14.5 | 23.5 | 95% | 44 passes, 74% of 255 |
| 5 | formal letter (Italian) | 8.6 | 10.9 | 9.0 | 48% | 148 passes, 21% of 526 |
| 6 | TCP and UDP | 8.1 | 13.0 | 13.9 | 77% | 85 passes, 40% of 426 |
| | mean | 8.6 | 12.8 | 14.6 | | |

On a MoE, a pass that verifies k guesses reads the experts of every one of its tokens: a token reads 8 of 256 per layer, a pass of 6 up to 48 (about 190 ms against 110 for one token). Long chains pay where they are kept (code, JSON) and lose where they are not (prose: chains below one guess on prompts 2, 3 and 5); on Qwen3.5-0.8B, dense, a longer pass cost almost nothing more.

### Bench (pseudo-random token ids)

| test | tokens/s | |
| --- | --- | --- |
| pp512 | 308.8 | TTFT 1.66 s |
| pp4096 | 226.2 | TTFT 18.1 s: past 2051 tokens attention is sparse, one query at a time (13.4 s of the 18) |
| tg128@d0 | 9.1 | 109.6 ms per token |
| tg128@d4096 | 8.7 | 114.6 ms per token, sparse attention 4 ms |
| tg128@d0, `--mtp` | 25.5 | 5.33 tokens per pass: the continuation of random ids repeats itself, the head guesses it (89% kept); not a chat figure |

A decoded token (tg128@d0, profile per call): matmul 88.3 ms (the bf16 weights but the head, packed, 3.6 GB at about 56 GB/s, and 8 experts per layer in FP8, about 1 GB, at about 40 GB/s), output head 16.4 ms (1 GB at the full 62 GB/s), the rest 6 ms.

### Against the estimate

Before the work, decode was estimated at about 11 tokens/s: 5.6 GB read per token at 62.7 GB/s. athanor is at 9.1, 83% of it; the FP8 experts are the gap (about 26 ms where the bandwidth allows 16): their kernel reads 16 rows of the checkpoint's layout at once, where the bf16 weights are packed into one stream per panel.

## What changed on the way (same bits throughout)

| change | effect |
| --- | --- |
| the experts' pages mapped at `prepare` (`MADV_POPULATE_READ`) | chat 6.1 → 7.1 tokens/s, 7.5 → 9.1 with `--mtp`: a token faulted in a quarter of a million pages the first time each was read |
| one FP8 scale per 16-row block and 128 columns, rows prefetched ahead | tg 8.0 → 8.6 |
| the gated residual's elementwise ops on AVX-512 | elementwise 6.4 → 1.0 ms per token; tg 8.6 → 9.0 |
| weights of fewer than 16 rows: 16 rows of x per register | the injection weights [4, 8192] took 1.16 s of a 512-token prompt on one thread: pp512 184 → 303 |
| the injection weight padded to 16 rows, with down in one call | tg 110.9 → 109.4 ms |
| experts with at most 8 rows in one run of the pool, the others alone | pp512 179 → 184 |

## Not done

- llama.cpp on a GGUF of Qwen4: only the official checkpoint was downloaded, at the maintainer's request.
- A golden run past 2051 tokens (sparse attention against the reference on the real model; the tiny checkpoints cover it with a budget of 4 tokens).
- Sparse attention in the prefill runs one query at a time: 13.4 s of a 4096-token prompt's 18.1.
- The FP8 experts in a packed layout (one stream per 16-row panel, as the bf16 weights): the last 10 ms of decode, at the price of a 32 GB copy when the model opens.
