# Step C7: chains of guesses of the MTP draft head, athanor against llama.cpp

Report for step C7 of the `cpu-only` line (`docs/STATUS.md`, `docs/PLAN.md` §11), as `docs/BENCHMARKS.md` asks.

One session on 2026-12-18, on a machine otherwise idle: `run.sh` (outputs in `run1/`, tables by `summary.sh`).

- athanor: commit `e8d79a6`.
- llama.cpp: `5220a2d`, built without CUDA, `llama-cli`.
- Machine, software and model files: as in the step C6 report (`docs/results/2026-12-18-cpu-mtp/README.md`).

## What changed since step C6

1. **No reruns.**
   - Before: a pass of the main model that rejected a guess restored the state from before the pass, and the token chosen ran with the next pass. After a second rejection in a row, two tokens ran in a pass of their own, and that pass yielded no new token.
   - Now: the pass leaves the convolution and recurrent states after each of its tokens (`ath_batch.steps`, `ath_gdn_steps_fast`). A rejection restores the state after the last token kept, so one token is always pending.
2. **Chains of guesses.**
   - The draft head runs again on its own output, its row after its final norm, as vLLM feeds it back. Each step guesses one token further, up to 6 guesses.
   - The main model verifies the whole chain in one pass. The pass yields 1 + the guesses kept up to the first wrong one.
   - The chain stops where the head gives it less than 0.3 probability of being right: the product of its probabilities of the guesses, a softmax over the ids it scores.

The tokens stay those of plain decoding, bit for bit, greedy and sampled: `tests/test_spec.c`, and the answers below.

## Results

### Chat prompts

The six prompts of step C6 (`prompts.txt`): greedy, at most 256 tokens, thinking off, 8 threads. Tokens/s of the answer; llama.cpp's "Generation".

| # | Prompt | athanor | MTP, 1 guess | MTP, chains (default) | llama.cpp | llama.cpp MTP, 1 | MTP, 3 (its default) | MTP, 3, p-min 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | code | 37.5 | 61.8 | **86.2** | 34.8 | 43.7 | 49.6 | 48.7 |
| 2 | story | 37.5 | 50.7 | **55.4** | 34.4 | 40.4 | 33.0 | 32.4 |
| 3 | photosynthesis (it) | 37.6 | 51.1 | **53.2** | 34.6 | 38.0 | 30.7 | 33.2 |
| 4 | JSON | 37.4 | 62.2 | **98.1** | 34.8 | 46.0 | 50.9 | 49.0 |
| 5 | letter (it) | 37.6 | 58.0 | **75.5** | 35.0 | 39.2 | 33.9 | 43.7 |
| 6 | TCP and UDP | 37.6 | 57.1 | **70.3** | 34.2 | 43.6 | 42.0 | 41.0 |
| | mean | 37.5 | 56.8 | **73.1** | 34.6 | 41.8 | 40.0 | 41.3 |

athanor's answer is byte-identical with and without MTP on every prompt (`summary.sh`).

- **Speed.** MTP with chains decodes 1.95 times faster than plain decoding on average: 2.3 times on code, 2.6 on JSON, 1.4 to 1.5 on prose. At the end of step C6 the mean was 53.6.
- **No reruns.** One guess per pass is now 56.8 tokens/s on average, against 53.6 at the end of C6 (C6 report). Prose gains most, because two rejections in a row are frequent there: story 46.9 → 50.7, photosynthesis 45.5 → 51.1.
- **Chains.**
  - On code and JSON a pass verifies 3.7 to 3.9 guesses and yields 3.2 to 3.7 tokens: 80 and 66 passes for 256 and 243 tokens.
  - On prose the threshold keeps the chains short. The guesses kept fall from 51–53 % to 39–47 % of more guesses, and decoding gains 4 to 9 %.
- **Against llama.cpp.** athanor is 1.37 to 1.93 times faster than llama.cpp's best setting on each prompt, 1.65 times on average (44.4 tokens/s).

Settings tried for llama.cpp:
- 1, 3 and 6 drafted tokens;
- `--spec-draft-p-min` 0 (its default), 0.5 and 0.75.

Its chains gain on code and JSON and lose on prose. A probability threshold of 0.5 does not change that much: 41.3 on average. Six drafted tokens with p-min 0.5 or 0.75 were no better than three in a check the same evening (45.0 and 44.4 on code, 53.7 and 51.6 on JSON).

### Choosing the chain's length and threshold

The same prompts, tokens/s; in brackets the passes for the answer. Two sessions before the final one, the same evening.

| Setting | 1 | 2 | 3 | 4 | 5 | 6 | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 guess | 63.8 (138) | 51.7 (167) | 51.5 (169) | 63.1 (132) | 58.7 (149) | 58.2 (150) | 57.8 |
| 2 guesses | 79.2 (100) | 55.8 (141) | 53.2 (148) | 75.6 (100) | 65.2 (120) | 64.8 (122) | 65.6 |
| 3 guesses | 84.6 (88) | 53.9 (137) | 54.0 (137) | 83.9 (84) | 71.5 (104) | 68.2 (109) | 69.4 |
| 4, each guess ≥ 0.5 | 87.4 (84) | 55.3 (148) | 55.4 (144) | 89.4 (79) | 75.5 (102) | 70.2 (111) | 72.2 |
| 6, each guess ≥ 0.5 | 89.4 (81) | 55.5 (148) | 55.8 (142) | 102.7 (66) | 78.8 (96) | 68.3 (107) | 75.1 |
| 6, each guess ≥ 0.7 | 86.4 (88) | 54.3 (154) | 54.6 (147) | 99.8 (69) | 76.2 (102) | 70.1 (112) | 73.6 |
| 6, the chain ≥ 0.1 | 89.4 (75) | 54.8 (138) | 54.6 (134) | 101.3 (63) | 74.6 (94) | 69.8 (101) | 74.1 |
| 6, the chain ≥ 0.2 | 90.3 (76) | 56.1 (140) | 55.3 (134) | 100.9 (65) | 75.6 (96) | 70.6 (104) | 74.8 |
| **6, the chain ≥ 0.3** | 88.7 (80) | 56.4 (142) | 55.9 (139) | 101.5 (66) | 76.6 (97) | 72.3 (104) | **75.2** |
| 6, the chain ≥ 0.4 | 89.8 (81) | 55.6 (146) | 53.9 (142) | 102.0 (66) | 78.0 (97) | 72.2 (105) | 75.3 |

- Without a threshold, longer chains cost on prose: 3 guesses take the story from 55.8 to 53.9.
- A threshold on each guess and one on the whole chain give the same speed. The chain's is the default: it reads as the head's probability that the next pass keeps all its guesses.
- Between 0.2 and 0.4 the mean does not move beyond the noise.

### Bench (pseudo-random ids)

| Test | athanor | MTP, 1 guess | MTP, chains | tokens per pass | per pass: main | per pass: draft |
| --- | --- | --- | --- | --- | --- | --- |
| tg128@d0 | 37.8 | 63.8 | **90.6** | 3.46 | 30.56 ms | 6.07 ms |
| tg128@d4096 | 35.3 | 60.5 | **119.9** | 5.57 | 33.96 ms | 10.91 ms |

On pseudo-random context the model soon repeats itself, and at depth 4096 the head guesses almost every token of the repetition (96 % of 4.9 guesses kept): use the chat table for what a conversation gets.

A pass of the main model costs about 27 ms with 2 tokens, 28.4 with 3 and 29.9 with 5 (bench, depth 0): about 0.75 ms per token more. The states the pass leaves after each token cost almost nothing: a pass of 2 tokens took 27.05 ms here, against 26.99 ms in C6 without them.

## Files

| File | Content |
| --- | --- |
| `prompts.txt` | the six prompts of step C6 |
| `run.sh` | the session: athanor's three settings and llama.cpp's four per prompt, then the three bench runs |
| `summary.sh` | the table above from a run directory, the passes and guesses kept, whether athanor's answers are the same |
| `run1/` | the session's outputs |
