# Qwen4's draft head, and drafts that respect the request's sampling

2026-12-24, the last of three steps after `../2026-12-24-generation/` (`../2026-12-24-expert-cache/`, `../2026-12-24-bell/`). RTX 5080, Ryzen 7 9800X3D, `--weights q8_0`.

## Result

Decode, tokens per second, median [min-max]; one user on `athanor serve --ctx 8192 --parallel 1`, temperature 0, 256 tokens, `../2026-12-24-generation/genbench.py`. Strata's rows are that report's, of the same day:

| | new text | same text repeated |
| --- | --- | --- |
| Qwen4, athanor this morning | 68.8 to 72.4 | 71.1 |
| Qwen4, athanor | 103.1 [96.1-108.3] | 109.6 [105.8-113.2] |
| Qwen4, athanor `--mtp` | **115.1** [108.2-122.6] | **127.4** [121.5-133.2] |
| Qwen4, Strata without MTP | 122.6 [109.6-127.4] | 131.0 [123.1-138.3] |
| Qwen4, Strata with MTP | 163.4 [141.3-189.6] | 182.3 [162.0-206.9] |
| Mistral 5, athanor this morning | 76.9 to 77.6 | 76.8 to 78.4 |
| Mistral 5, athanor | 93.7 [90.9-95.6] | 94.6 [94.0-96.9] |
| Mistral 5, athanor `--mtp` | **96.3** [88.5-101.6] | **96.3** [92.1-102.3] |
| Mistral 5, Strata without / with MTP | 51.8 / 45.7 | 53.1 / 49.0 |

A request that leaves the presence penalty out gets the model card's, 1.5, from athanor, and from Strata on Qwen4. With 0 asked for, athanor gives 103.4 and 117.9 with `--mtp` on Qwen4 (new text), 94.0 and 97.8 on Mistral 5 (`runs/p0-*`).

Agents, `--mtp`, 65,536 tokens of context, the 5 tasks of `tests/conformance`, seconds in all, 3 rounds; 60 of 60 pass. Before: `../2026-12-24-comparison/` (medians), without drafts:

| | Claude Code | Codex |
| --- | --- | --- |
| Qwen4 | 64 → **50** (51, 48, 50) | 47 → **36** (39, 36, 35) |
| Mistral 5 | 96 → **80** (80, 74, 88) | 100 → **72** (86, 72, 72) |

The agents' decode went from 63.3 to 108.1 tokens/s on Qwen4 and from 72.0 to 100.9 on Mistral 5. Reading prompts takes what it took (151 s of the 30 sessions on Qwen4) and is now the larger part.

Four users (no drafts with slots): Qwen4 124.1, 130.1, 135.1 tokens/s (114.1 before the three steps), Mistral 5 99.4, 101.6, 108.0 (92.1).

## The draft head

`ath_qwen4_draft` (contract, The MTP head), from the cpu-only line's step C10, on both devices: the main model's four branches and the next token's embedding into one sparse-attention MoE layer, positions one past the rows', its own final mix. The pass writes its states as they are after the first token (`ath_batch.snap`: the convolutions, the recurrences, the n-grams' ids in host memory and their convolution), so the recorded step undoes a wrong guess with a copy.

- Against the reference's head on the reference's rows: mean KL 1.92e-3 on the GPU in Q8_0, 1.86e-3 on the CPU in bf16; the bf16 reference is at 3.17e-2 from its own f32. The guess is the reference's for 35 of 37 tokens.
- On new text a pass gives 1.78 tokens and takes 15.5 ms, against 9.7 for one token: two tokens ask for different experts, 3 to 5 per layer away from the device. That is why it gives 11% here and 24% where the slots fit the text (`bench`, 116.5 to 145.0).

## A defect found on the way: the first request's sampling for all

With `--mtp` the server gave other texts than without, and other ones at every repetition, at temperature 0. The recorded step has the choice of the tokens in it, and the server changed the sampler without recording again: every answer was sampled with the settings of the first request the server got. A presence penalty was ignored too. It dates from the recorded step (step 19.6, Mistral 5); the tests used one sampler per decoder.

- `ath_spec_sampler` records again when the sampler changes; the penalty is in the recorded step, as in the decoder.
- `qwen4_tiny_spec` gives six answers from one decoder, sampled, greedy and with a penalty in turn: the tokens of plain decoding.
- On the real models, 30 texts of 256 tokens: the same with and without `--mtp`, 30 of 30 on both, with the penalty and without.
- Plain decoding was not touched: its texts are the same before and after the first two steps, 30 of 30 on both models.

The rows "Mistral 5, `--mtp`" of the three earlier reports of this day were measured with the defect.

## Also

- **No second state on the device** (`src/net/gen.c`) when some experts are away: the conversation's snapshot goes to host memory, as it did with slots, and its room to the experts: at 65,536 tokens 65 per layer with `--mtp`, 52 before.
- **Not kept: Q8_0 experts over the bus**, again. `ATH_MOE_BUS_PICK` gives the bus the first expert away whatever the percent; giving it only the third or fourth is slower too (115.3 tokens/s without, 100.9 at 25%): kernels read host memory at about 10 GB/s here. A kernel that only copies, as Strata's, reads at some 30 GB/s; estimated gain 4%, not tried.
- **Device memory**: at the peak of a 62,000-token prompt 700 MiB are left, so the 2 GiB reserve stays.

## Checks

153 of 153 cases of the suite; `test_net` 12 passed and its same answers on both real models; before the sampler's fix, on the same passes: `engine_moe_placement` on Qwen4 0 of 12,912,640 logits differ, `engine_seqs` 0 on both.
