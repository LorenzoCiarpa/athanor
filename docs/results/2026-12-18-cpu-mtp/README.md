# Step C6: decode with the MTP draft head, athanor against llama.cpp

Report for step C6 of the `cpu-only` line (`docs/STATUS.md`, `docs/PLAN.md` §11), as `docs/BENCHMARKS.md` asks.

One session on 2026-12-18 from 21:21 to 21:28, nothing else running: `run.sh` (outputs in `run1/`, tables by `summary.sh`).

- athanor: the code of commit `1c0a88e`. The bench reports record `146d0a3-dirty`, because the binary was built from that tree just before the commit.
- llama.cpp: `5220a2d`, built without CUDA, `llama-cli`.
- Machine, software, model files and their hashes: as in the step C2 report (`docs/results/2026-12-17-c2-cpu-compare/README.md`). Ryzen 7 9800X3D (8 cores, SMT off), 64 GB DDR5, gcc 15.2.0; Qwen3.5-0.8B bf16 (safetensors for athanor, the bf16 GGUF for llama.cpp, whose block 24 is the MTP head).

## What was measured

Decoding with the model's multi-token prediction (MTP) head works like this:

- From the main model's output at position p and the token after it, the head guesses the token after that.
- One pass of the main model runs the next token together with the guess. At batch 1 a pass of 2 tokens costs about one of 1: the weights are read once.
- When the model chooses the guessed token, the pass yields two tokens.
- The tokens are those of plain decoding, bit for bit: the guess decides how many tokens a pass keeps, never which.

**Chat**: six prompts (`prompts.txt`: code, a story, an explanation in Italian, JSON, a letter in Italian, an explanation in English), greedy, at most 256 tokens, thinking off, 8 threads.

athanor (`athanor chat --temp 0 --max-tokens 256 --stats`) ran:

- without MTP;
- with `--mtp`: the guess over the ids [0, 32768) and those of the conversation, the default;
- with `--mtp --mtp-vocab 0`: the guess over the whole vocabulary.

llama.cpp (`llama-cli -n 256 --temp 0 -rea off`) ran:

- without speculation;
- with `--spec-type draft-mtp` and 1 drafted token;
- with `--spec-type draft-mtp` and 3 drafted tokens, its default, the head run again on its own output.

The speeds are each engine's own decode figures: tokens/s of the answer, and "Generation" for llama.cpp.

**Bench**: `athanor bench -p 0 -n 128 -d 0,4096 -r 3 --warmup 1`, without and with `--mtp`, on pseudo-random ids.

## Results

### Chat prompts

Tokens/s of the answer. "Kept" is the share of passes whose guess the model chose.

| # | Prompt | athanor | athanor MTP (32k) | athanor MTP (whole vocabulary) | kept | llama.cpp | llama.cpp MTP, 1 | llama.cpp MTP, 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | code | 37.6 | **61.6** | 50.4 | 86 % | 34.3 | 46.4 | 49.3 |
| 2 | story | 37.4 | **46.9** | 38.3 | 53 % | 34.6 | 40.3 | 32.7 |
| 3 | photosynthesis (it) | 37.4 | **45.5** | 38.7 | 51 % | 34.5 | 38.2 | 28.9 |
| 4 | JSON | 37.2 | **59.7** | 48.7 | 84 % | 33.9 | 46.1 | 51.0 |
| 5 | letter (it) | 37.4 | **54.0** | 45.7 | 72 % | 34.8 | 40.4 | 37.6 |
| 6 | TCP and UDP | 36.8 | **54.1** | 45.1 | 70 % | 34.8 | 39.4 | 42.2 |
| | mean | 37.3 | **53.6** | 44.5 | | 34.5 | 41.8 | 40.3 |

- **Same text.** athanor's answer is byte-identical with and without MTP on every prompt, also over the whole vocabulary (`summary.sh` compares the files). With thinking off, llama.cpp's answers begin as athanor's (checked on prompt 1).
- **Gain.** MTP makes athanor 1.44 times faster on average: 1.6 times on code and JSON, where the head guesses right 84 to 86 % of the time, and 1.2 to 1.25 times on prose, about 50 % right.
- **Against llama.cpp.** athanor with MTP is 28 % faster than llama.cpp with MTP at 1 token on average. It is 16 to 34 % faster than llama.cpp's best setting on each prompt: 1 drafted token on prose, 3 on code and JSON.
- **Chained guesses.** llama.cpp's chain of 3 guesses gains on code and JSON (+6 % and +11 % over 1 guess) and loses on prose (−19 % and −24 %): the second and third guesses are seldom right there.
- **The cheaper guess.** Scoring 32768 ids instead of 248320 loses 1 to 6 points of the share kept, and gains 20 % on average (44.5 → 53.6 tokens/s).

### Bench (pseudo-random ids)

| Test | athanor | athanor MTP | kept | tokens per pass | per pass: main model | per pass: draft head |
| --- | --- | --- | --- | --- | --- | --- |
| tg128@d0 | 38.0 | **62.5** | 87 % | 1.88 | 26.99 ms | 1.77 ms |
| tg128@d4096 | 35.2 | **59.6** | 95 % | 1.97 | 28.85 ms | 2.80 ms |

On pseudo-random context the model soon repeats itself and the head follows: the share kept is higher than on text. Use the chat table for what a conversation gets. A pass of two or three tokens costs about 27 ms, against 26.3 for one token of plain decoding.

At depth 4096 the guess also scores the ids of the 4096-token context from 32768 up, about 3500 of them, which costs 1 ms more.

## The cheaper guess

The head computes, per guess:

- the full-attention layer with its MLP (37 MB);
- `fc` (4 MB);
- the tied output projection: 248320 × 1024 bf16, 509 MB.

So a guess over the whole vocabulary read 550 MB, 8.9 ms of a 36 ms pass.

A byte-level BPE numbers its tokens in the order of its merges, which roughly follows frequency. On the six athanor answers, tokenized:

| Ids | Share of the answers' tokens | With the ids of the prompt and of the answer so far |
| --- | --- | --- |
| below 8192 | 73.1 % | 83.5 % |
| below 16384 | 80.8 % | 88.7 % |
| below 32768 | 85.5 % | 91.8 % |
| below 65536 | 91.8 % | 95.3 % |

With `--mtp-vocab n` the guess scores:

- the ids [0, n): the first n/16 panels of the packed head, nothing copied;
- every id of the sequence from n up, through `ath_matmul_rows_fast`, a dot product per id.

Each logit has the bits the whole head would give it. So the guess equals the whole head's whenever the whole head's guess is among those ids.

Sweep of n in an earlier session the same day (tokens/s, the six prompts in order):

| n | 1 | 2 | 3 | 4 | 5 | 6 | mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| whole vocabulary | 51.2 | 38.9 | 40.0 | 49.3 | 45.0 | 45.6 | 45.0 |
| 65536 | 60.8 | 46.1 | 45.7 | 59.1 | 54.8 | 53.5 | 53.3 |
| 32768 | 62.7 | 47.8 | 46.0 | 60.7 | 54.6 | 55.3 | 54.5 |
| 16384 | 64.2 | 47.3 | 47.2 | 62.0 | 52.3 | 54.3 | 54.6 |
| 8192 | 62.0 | 47.2 | 46.3 | 59.9 | 53.0 | 53.2 | 53.6 |

32768 is the default: as fast as 16384 on average, with fewer guesses lost on the letter and the TCP prompt.

## Without AVX-512

`ATH_NO_AVX512=1` gives the same tokens, but speculation is slower than plain decoding there: the Qwen3.5-0.8B test took 17.3 s against 11.6 s over 96 tokens.

The scalar matmul path is bound by compute, so a pass of two rows costs about two of one. MTP pays only where a pass of two tokens costs about one: AVX512_BF16, whose 16-output panels read the weights once for every row.

## Files

| File | Content |
| --- | --- |
| `prompts.txt` | the six prompts |
| `run.sh` | the session: athanor's three settings and llama.cpp's three per prompt, then the two bench runs |
| `summary.sh` | the table above from a run directory, and whether athanor's answers are the same |
| `run1/` | the session's outputs: the answers, the `--stats` lines, llama.cpp's logs, the bench tables and JSON reports |
