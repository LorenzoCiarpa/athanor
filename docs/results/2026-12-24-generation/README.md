# Decode speed only: athanor against Strata, with and without MTP

At the maintainer's request (2026-12-24): generation alone, Qwen4-35B-A3B and Mistral 5 Nano, on the RTX 5080. The question behind it: `athanor bench` had shown Qwen4 at 108 to 117 tokens/s, and the comparison of the same day (`../2026-12-24-comparison/`) showed 79.5 in the server.

## Result

Both engines through their servers, one user, greedy, 256 tokens out, the same prompts in the same order. Tokens per second after the first token, median [min-max]:

| model | engine | MTP | new text (12 prompts) | same text repeated (15 runs) |
| --- | --- | --- | --- | --- |
| Qwen4 | athanor `dec3dbb` | none: no draft head yet | 68.8 [65.6-78.2] | 71.2 [69.5-73.4] |
| Qwen4 | Strata | off (`--spec 2`: lookup drafts only) | 122.6 [109.6-127.4] | 131.0 [123.1-138.3] |
| Qwen4 | Strata | on (`--spec 3`) | **163.4** [141.3-189.6] | **182.3** [162.0-206.9] |
| Mistral 5 | athanor `dec3dbb` | off | 77.6 [73.6-83.3] | 76.8 [74.7-81.0] |
| Mistral 5 | athanor `dec3dbb` | on | **79.1** [74.6-88.5] | **79.2** [70.1-84.4] |
| Mistral 5 | Strata | off | 51.8 [48.7-60.8] | 53.1 [52.1-59.1] |
| Mistral 5 | Strata | on (`--mtp-depth 2`) | 45.7 [41.0-70.3] | 49.0 [44.9-68.5] |

(Mistral 5 with `--mtp` was measured with a defect found later the same day: every answer took the first request's sampling, and the presence penalty was left out. `../2026-12-24-qwen4-mtp/` has the figures after the fix.)

- Qwen4: Strata is 1.8 times athanor without MTP and 2.4 times with it. `src/models/qwen4/` has no draft head (step 18): `serve --mtp` warns and decodes without one.
- Mistral 5: athanor is 1.5 times Strata without MTP. MTP gives athanor nothing beyond the noise here, and makes Strata slower except on code (59.2 against 56.4).

## Why the bench said 117

`athanor bench` with the prompt of `../2026-12-22-vs-strata-qwen4/` still gives 117.0 tokens/s (115.8-117.2) after 4096 tokens. Two things separate it from the server's 69 to 71:

1. **The bench's text is a favourable one.** It decodes the same 128 tokens in every run, so the slots settle on them (0.37 of 8 experts per layer on the CPU). The same prompt with 512 tokens gives 83.7 (1.77 on the CPU). The bench on this report's prompts: 100.0 (prose), 100.0 (code), 90.5 (question).
2. **The expert cache freezes as the server's texts change.** A fresh server repeats the first prompt at 93.5, the second at 78.1, the third at 73.6.

### The defect

`ath_place_update` (`src/infer/tier.c:511`) ages the counts that rank the experts with `uses -= uses / 4`, in integers. A count of 3 or less loses nothing, so it never ages. Experts of old texts keep their slots, and since a move asks for more than the least used one plus one, an expert chosen once every four tokens can never take the place of one stuck at 3.

Tried on a copy (`experiment/patch.py`, not in the tree): counts with 8 fractional bits, aged by 1/2^k every 4 tokens. The same workload:

| counts | Qwen4, new | Qwen4, repeated | experts per layer on the CPU, Qwen4, new / repeated | Mistral 5, new | Mistral 5, repeated |
| --- | --- | --- | --- | --- | --- |
| as they are | 72.4 | 71.1 | 2.71 / 2.73 | 76.9 | 78.4 |
| k = 4 | 87.8 | 96.8 | 1.70 / 1.15 | 86.4 | 91.6 |
| **k = 5** | **87.2** | **102.1** | 1.81 / 1.04 | **87.2** | **94.4** |
| k = 6 | 85.8 | 104.3 | 2.00 / 1.02 | 85.3 | 95.6 |

(Corrected the same day: the column of experts on the CPU said 2.07, 1.17, 1.03 and 1.03. `mix.sh` averaged it with awk under an Italian locale, which cut the decimals. The speeds were not touched.)

- Mistral 5 with MTP: 73.3 to 78.7 (new), 77.5 to 95.0 (repeated) with k = 5.
- The old bench (4096 + 128): 117.0 as it is, 115.6 with k = 5, 116.0 with k = 6: 1% less.
- With k = 5 or 6, four moves per update instead of two, or an update every 2 tokens instead of 4, change nothing (`k5m4`, `k6m4`; the log named `k5p2` ran k = 6 with a period of 2).
- Placement never changes results (invariant 7), so this is speed only. The regression suite was not run on the experiment.
- Even with it, Strata without MTP stays ahead on Qwen4: 122.6 against 87.2.

## Why Strata is faster on Qwen4

Asked by the maintainer the same day. Logs, scripts and tables in `why/`.

Time per token against the experts per layer computed on the CPU is a line in both engines (athanor: 7 runs of the bench; Strata: 15 requests of `q4-strata-off`):

| | everything else | per expert and layer on the CPU |
| --- | --- | --- |
| athanor | 7.57 ms | 2.32 ms |
| Strata | 5.33 ms | 2.42 ms |

An expert on the CPU costs both the same: 134 MB per token over 40 layers, near the memory's bandwidth. On new text without MTP (13.8 ms per token against 8.2):

1. **Fewer experts away from the device: about 3.5 of the 5.6 ms.** Strata computes 1.15 per layer on the CPU, athanor 2.71 (1.81 with the counts that age). Its rule (`engine/src/program/generate.cpp`): counts in floating point, times 0.92 every 2 tokens; up to 192 swaps a round, ranked by gain over all the layers; a swap asks for 1.5 more than the expert it evicts. It also holds 83 experts per layer, athanor 77. With adaptation off (`noadapt`) Strata falls from 122.6 to 65.1 tokens/s and 4.46 experts per layer.
2. **Work done side by side: about 2.2 ms.** The kernels take the same time in both: 6.88 ms per token in athanor, 6.98 in Strata without its waits and its reads over PCIe. athanor runs them one after the other, and in a layer with an expert away the device then waits for the CPU: 2.3 ms per token with 0.99 experts away. Strata overlaps 1.2 ms of kernels: the shared expert runs beside the routed ones while the CPU computes. Between tokens athanor's device is idle for 0.34 ms.
3. **MTP**, on top: 122.6 to 163.4. 72% of the drafts are kept, about 2.2 tokens per pass.

One thing off at a time, Strata without MTP, new text: adaptation 65.1; all its Blackwell switches 115.6; the mixer's side branches 119.7; experts fetched into slots 124.0; no reads over PCIe 123.5; `--shared-late` 123.9; nothing off 122.6. The last three are within the noise.

Not settled: the 2.2 ms is the difference of two fits, and the pieces measured add up to about 1.9; the profiles were traced node by node, which slows Strata (99.9 tokens/s) and not athanor; `--shared-late` changing nothing leaves open how much the shared expert's overlap is worth; why athanor still misses more than Strata with k = 5 was not separated into slots and speed of adaptation.

## Method and limits

- `genbench.py`: a warm-up, 12 prompts new to the server (4 prose, 4 code, 4 short questions; 46 to about 1,740 tokens), then the first of each kind 6 times in a row, the first left out. Speed is (tokens - 1) / (last chunk - first chunk). Answers under 100 tokens would be left out (none was).
- `gen.sh`: the servers' commands. Context 8192, one slot. athanor `--weights q8_0`; Strata `dcdffb052` with the arguments of `../2026-12-24-comparison/`, less its MTP arguments when off.
- The runs per kind of text are in each `summary.txt`.
- On Mistral 5 athanor's answers begin with reasoning although the request asks for none; Strata's do not. The two decode different texts there.
- Strata's own `--lookup 3` and `--cuda-graph 1` for Mistral 5 (off by default) were not tried.
- The machine was restarted between the comparison (night of 2026-12-24) and this report. Strata's Qwen4 speed is the same before and after (163.2 and 163.4).
