# Qwen4-35B-A3B with its dense weights in Q8_0 (step C11)

2026-12-19, branch `c11-q8` (from `c9-qwen4`). The same checkpoint as step C9 (`Qwen/Qwen4-35B-A3B-FP8`, revision `96ea0a85`); `--weights q8_0` quantizes its dense matmul weights to Q8_0 when the model opens (441 weights, 2.49 GB, about 1.2 s), and the routed experts, FP8 as published, are read in panels from `athanor-experts-p16.bin`, a file `prepare` writes beside the checkpoint the first time (33.0 GB, 57 s) and maps from then on.

Machine: Ryzen 7 9800X3D (8 cores, AVX-512 with BF16), 64 GB DDR5 (59 usable; measured bandwidth 62.7 GB/s), NVMe SSD. Greedy, 8 threads, bf16 activations; each run in its own cgroup capped at 50 GB (`systemd-run --user --scope -p MemoryMax=50G`). Scripts: `run.sh` (the six chat prompts of steps C6, C7 and C9, the bench, and the bench with the dense weights in bf16), `summary.sh`; output in `run1/`. The chats and the tg tests ran at `61b3262`; the pp tests again at `9fd1cc6`, which changes how the experts of more than 8 rows run (prompts only, the same bits; below). The desktop was in use (a browser, about 10 % of a core): the repetitions of a test differ by up to 10 % (below).

## Correctness

Against the pinned reference of step C9 (transformers `71c2a8c1ddbf`, layer by layer, a 35-token chat prompt and 3 greedy tokens; `tests/test_qwen4`, `qwen4_real_golden`):

| | mean KL against the reference in f32 | greedy tokens as f32's |
| --- | --- | --- |
| the reference in bf16 | 6.043e-02 | 31 of 38 |
| athanor, the checkpoint's weights (panels or not: the same bits) | 6.019e-02 | 34 of 38 |
| athanor, `--weights q8_0` | 9.023e-02 (1.49 × the bf16 reference's; gate 8 ×) | 31 of 38 |
| athanor's draft head with `--weights q8_0`, on the reference's rows | 2.446e-03 (bf16 reference 3.171e-02) | 35 of 37 |

On this model the measure moves with small choices: with the decay and beta projections also in Q8_0 the mean KL was 6.10e-02, with every gate matmul in bf16 3.66e-02. A 40-layer residual of four branches in bf16 already costs 6.0e-02 (step C9); Q8_0 sits in the same band. On Qwen3.5-0.8B, `--weights q8_0` gives 1.853e-03 against the bf16 reference's 5.005e-04 (`test_forward`, `forward_golden_q8`, gate 4 ×).

Every fast path has its reference's bits (`test_ops`): the Q8_0 matmul in both layouts, prompts and decode; the FP8 matmul from the table and in panels, 1 to 30 rows. Prefill, pieces and decode give the same bits with `--weights q8_0` too. Speculative decoding gives plain decoding's text: the six answers below are byte-identical with and without `--mtp`. They differ from step C9's from a few words in (Q8_0 changes the numbers) and read as well.

## Speed

### Chat (256 tokens, thinking off), tokens/s

`g1`: one guess per pass; `chain`: the default chains (up to 6 guesses, cut below 0.3). Step C9 in brackets.

| # | prompt | plain | g1 | chain | g1: guesses kept | chain: passes, guesses kept |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Python function (CSV) | 14.4 (8.6) | 22.7 (14.3) | 26.7 (18.5) | 92% | 65 passes, 54% of 357 |
| 2 | short story | 14.7 (8.7) | 17.4 (11.2) | 15.9 (11.0) | 51% | 132 passes, 27% of 460 |
| 3 | photosynthesis (Italian) | 14.2 (8.7) | 19.3 (12.6) | 18.9 (11.7) | 67% | 105 passes, 32% of 467 |
| 4 | JSON array | 14.7 (8.8) | 23.3 (14.5) | 33.6 (23.5) | 93% | 53 passes, 69% of 288 |
| 5 | formal letter (Italian) | 14.8 (8.6) | 18.5 (10.9) | 15.5 (9.0) | 53% | 141 passes, 23% of 510 |
| 6 | TCP and UDP | 15.2 (8.1) | 21.9 (13.0) | 21.9 (13.9) | 82% | 83 passes, 43% of 406 |
| | mean | **14.7** (8.6) | **20.5** (12.8) | **22.1** (14.6) | | |

### Bench (pseudo-random token ids)

| test | `--weights q8_0` | dense weights bf16 | step C9 |
| --- | --- | --- | --- |
| tg128@d0 | **15.4** tokens/s, 65.0 ms | 10.1, 99.4 ms | 9.1, 109.6 ms |
| tg128@d4096 | 14.4, 69.5 ms | | 8.7, 114.6 ms |
| tg128@d0, `--mtp` | 39.0 (5.12 tokens per pass) | | 25.5 |
| tg128@d4096, `--mtp` | 36.7 (6.40 tokens per pass) | | 27.5 |
| pp512 | 341.9 (TTFT 1.50 s) | 346.2 | 322.4 * |
| pp4096 | 214.7 (TTFT 19.1 s) | 234.9 | 238.7 * |

\* step C9's binary measured in the same session as the C11 columns (`git worktree` of `c9-qwen4`); its report gave 308.8 and 226.2 in another session. The `--mtp` bench decodes pseudo-random ids, whose continuation the head guesses (84 to 100 % kept): not a chat figure.

A decoded token (tg128@d0, `--weights q8_0`, profile per call): matmul 51.7 ms (the dense weights in Q8_0, about 1.9 GB, and 8 experts per layer in panels, about 1 GB), output head 8.7 ms (0.54 GB in Q8_0 at 62 GB/s), the rest 5 ms. About 3.4 GB read per token, 54 ms at the measured 62.7 GB/s: athanor is at 84 % of it.

### Where the gain comes from

| change | tg128@d0 |
| --- | --- |
| step C9 | 109.6 ms (9.1 tokens/s) |
| the FP8 weights' bf16 values from a table per block of scale, the next rows prefetched as one stream, the experts in panels (the same bits) | 99.4 ms (10.1) |
| the dense weights in Q8_0 (`--weights q8_0`: the bytes of the dense part and the head about halved) | 65.0 ms (15.4) |

The experts alone (one layer's 8 experts, a microbenchmark over 40 layers' worth of cold weights): 23 ms per token from the checkpoint's layout, 16 ms in panels (62 GB/s, the memory's rate).

### The prefill

With the dense weights in bf16, prefill gains at 512 tokens (322 → 346 tokens/s) and stays at step C9's rate at 4096 (239 → 235): the experts in panels are faster up to about 128 rows each (microbenchmark), and the n-gram rows are asked for before they are read. Two things were found on the way:

- In one run of the pool, an expert of hundreds of rows held its threads while the others waited (pp4096 224 tokens/s). As in step C9, only the experts with at most 8 rows share a run; the others run alone on every thread.
- `--weights q8_0` costs long prompts about 10 % (pp4096 235 → 215): the Q8_0 kernel converts each panel's int8 values to bf16 again for every 12 rows of x, where the bf16 weights' tiles reuse them. Left for later (below).

### The n-gram tables on the disk

The tables (20 GB) are read where they lie, in the checkpoint's mapping: a token reads 16 rows of 128 bytes. Cold (their pages dropped first), a microbenchmark of random rows:

| | one after another | asked for together (`MADV_WILLNEED`) |
| --- | --- | --- |
| the 16 rows of a token | 5.0 ms | 0.4 ms |
| the 8192 rows of a 512-token prompt | 2.46 s | 51 ms |

The bench reads the same pseudo-random sequence in every run, so its rows are cached after the warm-up; the gain shows in a conversation whose text brings new n-grams, and in the first prompt after a start.

### Memory

The panels (33.0 GB) live in a file beside the checkpoint, written by the first run in 57 s and mapped by the later ones; the run that writes it peaked at about 10 GB of anonymous memory, with no memory pressure (`/proc/pressure/memory` at 0). A first version kept them in the process's memory: the 32 GB copy and the checkpoint's pages passing through the page cache filled the machine, and `systemd-oomd` closed the session. A mapped file is page cache the kernel can drop and read again, as it does the checkpoint's pages.

## Not done

- A Q8_0 prefill kernel that converts each panel once per task (the 10 % of long prompts above).
- The remaining 16 % of decode: the dense Q8_0 matmuls run at about 55 GB/s in the model against 65 alone (many small matmuls, one pool run each).
- llama.cpp on a GGUF of Qwen4 (not downloaded).
