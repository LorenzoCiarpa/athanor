# The expert cache follows a text that changes

2026-12-24, after `../2026-12-24-generation/`: the counts that rank the experts lost a quarter every 4 passes in whole numbers, so a count of 3 or less never fell and a server's slots froze on its earlier texts. RTX 5080, Ryzen 7 9800X3D, both models with `--weights q8_0`.

## Result

Decode, tokens per second, median [min-max]; one user on `athanor serve --ctx 8192 --parallel 1`, greedy, 256 tokens, `../2026-12-24-generation/genbench.py` (12 prompts new to the server; then 3 of them, 5 times each):

| | new text, before | new text, after | repeated, before | repeated, after |
| --- | --- | --- | --- | --- |
| Qwen4 | 72.4 [66.1-82.4] | **89.7** [83.9-97.4] | 71.1 [69.3-72.6] | **95.2** [93.9-99.2] |
| Mistral 5 | 76.9 [63.0-81.1] | **90.8** [88.2-92.7] | 78.4 [63.7-81.4] | **92.8** [90.0-95.1] |
| Mistral 5, `--mtp` | 73.3 [54.8-82.4] | **92.5** [77.3-96.4] | 77.5 [58.1-86.1] | **94.7** [82.3-105.8] |

(Mistral 5 with `--mtp` was measured with a defect found later the same day: every answer took the first request's sampling, and the presence penalty was left out. `../2026-12-24-qwen4-mtp/` has the figures after the fix.)

Four users at once (`tools/dev/loadgen.py`, the seeds of `../2026-12-24-comparison/`), all users' tokens per second, 3 rounds: Qwen4 108.5, 111.2, 114.1 before and 121.5, 125.9, 124.1 after; Mistral 5 88.0, 87.9, 92.1 before and 96.2, 99.4, 100.2 after. The rows before are of the night of 2026-12-24, before a restart of the machine.

**What gets slower.** `athanor bench` repeats one text of 128 tokens until the slots settle on it, and there a longer memory is better: Qwen4 after 4096 tokens 117.0 before, 112.6 [112.1-112.7] after (-4%).

## The rule

`ath_place_age`, `ath_place_pick` (`src/infer/tier.h`): a choice adds 256 to an expert's score, every pass takes 1/32 away, and after every pass (it was every 4) an expert without a slot takes the place of the lowest score when it leads by one choice and a half; at most 16 moves per layer and pass (it was 2).

It was chosen by replaying recorded choices, not by runs on the GPU. A copy of the engine wrote the experts chosen in every pass of the workload above (7,780 decoded tokens per model), and `sim.c` replays them against a rule. Experts per layer away from the device:

| Qwen4, 77 slots per layer | simulated, new / repeated | measured |
| --- | --- | --- |
| before | 2.55 / 2.70 | 2.71 / 2.73 |
| 1/32 every 4 passes, 2 moves | 1.71 / 1.12 | 1.81 / 1.04 |
| Strata's rule | 1.40 / 1.16 | |
| **1/32 every pass, 16 moves, a lead of 1.5** | 1.32 / 1.14 | |

It predicted 90.4 and 94.8 tokens/s for the last row; the measure gave 89.7 and 95.2. Tried in the simulator and left out: slots shared by all the layers (1.27, about 1% more speed), a second, slower score (no better on Qwen4, below 1% on Mistral 5).

## Checks

- Placement does not change results: `engine_moe_placement` on Qwen4, 0 of 12,912,640 logits differ with 0, 24 and 66 slots, with moves after every pass.
- `engine_seqs`: 0 logits differ on Mistral 5 and on Qwen4. On Qwen4 the test ran out of device memory, before this change too; it now leaves room for its states.
- `engine_place_rule`, new: the rule without a device.
- 151 of 151 cases of the suite, `test_net` 12 passed.

`runs/` has the summaries, `sim.c` the simulator, `trace.txt` how to record a trace.
