# athanor against llama.cpp, Strata and vLLM: several users, and coding agents

The comparison the maintainer asked for at the end of the multi-user and agents work (2026-12-24: "a comparison test between athanor and the chosen competitors, both multi-user and agents"). One program at a time on the development machine, 01:02 to 03:44 on 2026-12-24.

**In short**

- **Mistral 5**: athanor gives 1.9 times Strata's tokens with one user and 2.7 times with 4, and finishes the agents' tasks in about two thirds of the time. llama.cpp does not know the model, and vLLM did not fit in this machine's memory.
- **Qwen4**: Strata is first. It gives 1.7 times athanor's tokens with one user and 1.2 times with 4, and finishes the agents' tasks in less than half the time. athanor is second and has the shortest wait for the first token: with 4 users, 2.1 times llama-server's tokens and 2.2 times vLLM's.

## Setup

- **Machine**: RTX 5080 16 GB (driver 580.196.07, PCIe 5.0 x16), Ryzen 7 9800X3D, 59 GB of RAM, a desktop session open.
- **Models**: Qwen4-35B-A3B, Q8_0 for athanor, llama-server and Strata (athanor converts the FP8 release at load; the other two read the GGUF), the FP8 release for vLLM. Mistral 5 (NemoChonk-Nano-95B-A7B-Preview), the released weights.

| engine | version | configuration |
| --- | --- | --- |
| athanor | `75f3d5f` | `serve --weights q8_0 --ctx C --parallel S`; no `--mtp` (Qwen4 has no draft head in athanor yet, step 18; on Mistral 5 it gave 88.6 tok/s against 90.2, one round each) |
| llama-server | `de66854b` | `-ngl 99 -fa on --jinja --n-cpu-moe 28 -b 4096 -ub 2048 -t 7`, the best of 8 settings; does not know Mistral 5 |
| Strata | `dcdffb052` | Qwen4: `strata-q4-lite`, expert cache `auto`, its expert profile, MTP drafts (`--spec 3 --spec-min-p 0.5`), KV fp16; Mistral 5: `strata-nemochonk`, `--promote 3 --chunk 2048 --mtp-depth 2`, `STRATA_PCIE_COLD_PREFILL=1` |
| vLLM | nightly `0.36.0rc1.dev741+gd813496fe` | Qwen4 only: the experts in pinned host memory, read over PCIe (`--cpu-offload-params experts --cpu-offload-gb 27`, 30 for the agents' longer context), the n-gram tables read from disk (`--engram-config`), MTP with 3 draft tokens as its recipe says, `--gpu-memory-utilization 0.95 --language-model-only`, `VLLM_USE_DEEP_GEMM=0`; the best of 8 settings |

- **Several users**: `tools/dev/loadgen.py`, 4 slots of 8,192 tokens. Each user sends 2 streamed chat requests one after the other: a prompt of about 1,100 to 1,700 tokens of its own (a slice of `docs/STATUS.md` as of `75f3d5f`), 256 tokens out, greedy, thinking off. 5 rounds after a warm-up, each with 1 user and then 4 at once; every round has prompts new to the server and the same for every engine (`--seed`).
- **Agents**: the conformance set (`tests/conformance/`, 5 tasks) through Claude Code 2.1.354 and Codex CLI 0.167.0, 1 slot of 65,536 tokens, 3 rounds. Codex asks for reasoning effort "high" from every engine (llama-server's template refuses "medium").
- `scripts/compare.sh` runs one engine; `all.sh`, `vfinal.sh` and `vcodex2.sh` are the queues. Every run is a line of `all.log`, the medians are in `summary.txt`.

## Several users

Medians of 5 rounds, [min-max]. "All users" is output tokens over the wall time, prompts included; "one request" is a request's decode speed.

| model | engine | users | all users, tok/s | first token, s | one request, tok/s |
| --- | --- | --- | --- | --- | --- |
| Qwen4 | athanor | 1 | 67.2 [66.3-68.2] | **0.60** [0.56-0.68] | 79.5 [77.4-83.1] |
| | Strata | 1 | **113.8** [108.6-115.8] | 0.69 [0.67-0.78] | **163.2** [159.6-168.7] |
| | llama-server | 1 | 39.8 [37.8-41.3] | 1.24 [1.20-1.40] | 48.9 [46.4-51.4] |
| | vLLM | 1 | 36.1 [35.1-36.6] | 1.16 [1.04-1.18] | 42.6 [41.6-43.7] |
| | athanor | 4 | 114.1 [108.5-116.7] | **0.71** [0.66-0.80] | 30.7 [29.6-31.5] |
| | Strata | 4 | **141.7** [132.9-148.4] | 1.20 [1.18-1.48] | **42.7** [39.9-44.6] |
| | llama-server | 4 | 54.1 [52.0-54.6] | 6.01 [5.71-6.68] | 19.6 [19.4-19.7] |
| | vLLM | 4 | 50.8 [49.3-52.0] | 2.56 [1.77-2.94] | 14.9 [14.5-15.2] |
| Mistral 5 | athanor | 1 | **65.7** [63.0-68.2] | **0.83** [0.82-0.84] | **83.2** [79.0-87.6] |
| | athanor `--bus 25` | 1 | 64.7 [63.0-65.2] | 0.83 [0.82-0.85] | 81.3 [78.9-83.0] |
| | Strata | 1 | 35.1 [32.5-35.8] | 1.50 [1.45-1.90] | 44.3 [43.7-45.1] |
| | athanor | 4 | 92.1 [87.9-94.0] | 2.52 [2.46-2.53] | 28.5 [27.3-29.4] |
| | athanor `--bus 25` | 4 | **96.5** [93.3-99.6] | **2.50** [2.48-2.54] | 30.9 [29.6-32.9] |
| | Strata | 4 | 33.7 [32.8-34.7] | 9.53 [9.05-14.99] | 44.3 [43.4-45.3] |

Strata runs Mistral 5 one request at a time, so a request decodes at full speed and the others wait. Some of its Mistral 5 answers end before 256 tokens (376 to 512 tokens per round with 1 user, 1,818 to 2,006 with 4), which lowers its tokens per second a little: its decode speed and first token are the fairer columns. Measured later the same day, Strata decodes Mistral 5 faster without MTP (51.8 against 45.7 tok/s with one user, `../2026-12-24-generation/`), so its rows here are not its best setting; athanor stays ahead.

## Coding agents

Every run passes, 15 of 15 for each engine and harness (vLLM with Codex after a change, below). Seconds for the 5 tasks, median of 3 rounds, [min-max].

| model | engine | Claude Code | Codex |
| --- | --- | --- | --- |
| Qwen4 | athanor | 64 [64-65] | 47 [47-49] |
| | Strata | **24** [22-29] | **21** [20-22] |
| | llama-server | 96 [96-105] | 53 [50-58] |
| | vLLM | 78 [66-111] | 83 [56-97] |
| Mistral 5 | athanor | **96** [85-98] | **100** [78-130] |
| | Strata | 147 [133-163] | 159 [157-194] |

vLLM's Rust frontend, the only one that takes Qwen4's chat format, refuses the request of Codex because it declares the hosted `web_search` tool: the first 15 runs failed at once (`agents/vllm-q4/`). The runs in the table start Codex with `web_search="disabled"` (`bin/codex`); no local server can run that tool, so the tasks are the same.

Where the time of the 30 sessions on Qwen4 went, from the servers' logs (`agents/breakdown.txt`; vLLM's log has no line per request):

| engine | prompt tokens read | in | tokens generated | in | decode, tok/s |
| --- | --- | --- | --- | --- | --- |
| athanor | 304,389 | 150.8 s | 10,949 | 173.1 s | 63 |
| Strata | 160,348 | 59.4 s | 10,310 | 64.8 s | 159 |
| llama-server | 243,770 | 218.5 s | 11,498 | 225.0 s | 51 |

The model does about the same work with these three (10,300 to 11,500 tokens generated), so the gap to Strata is speed, in two parts:

- **Decode, 108 s of the 200.** Strata drafts tokens with the model's MTP head and with repeated text, and 78% of the drafts were kept (6,572 of 8,401). Agents' text (code, tool calls, paths) is easy to draft. athanor has no draft head for Qwen4 yet (step 18). (Corrected the same day: this said that `--mtp` gives nothing in the server and why was not known. The server had warned "the model has no draft head".) athanor's own decode is also slower than it should be: its expert cache freezes as the texts change (`../2026-12-24-generation/`).
- **Prompts, 91 s**: 68 in the first request of each session (112.8 s against 44.7), 23 in the turns after it (38.0 against 14.6). Strata starts a new session from the part it shares with an earlier one: of Claude Code's 13,070 tokens it reads about 4,100, because the tools (the same in every session) come before the text that names the project's folder. athanor keeps one shared part, the tools and the whole system text, and here every task has a folder of its own, so it reads every session's prompt whole. In one project athanor should reuse it too: this set shows the worst case.

With Codex the others share even more. Prompt tokens read for the 5 tasks, by Codex's own count, in the three rounds (`agents/usage.txt`):

| athanor | Strata | llama-server | vLLM |
| --- | --- | --- | --- |
| 34,311, 34,858, 34,697 | 28,484, 28,467, 28,900 | 16,553, 11,793, 12,741 | 28,402, 15,743, 14,092 |

Codex's prompts are not the same length everywhere: about 6,500 tokens at the start of a session with athanor, 8,830 with Strata. The servers do not write all of its tools the same way; not looked into, and it favours athanor.

## The bus for Q8_0 experts, measured again

The comparison of 2026-12-24 in the agents report was not valid (one server had prompts in its cache). A build with the bus open to Q8_0 (`athanor-q4-q8bus*`), Qwen4, the load above:

| `--bus` | 1 user, one request | 4 users, all |
| --- | --- | --- |
| 0 | 79.7 [77.1-80.9] | 113.7 [110.4-118.0] |
| 10 | 49.8 [48.9-50.5] | 102.3 [101.5-103.5] |
| 25 | 49.6 [48.6-51.1] | 92.7 [91.6-94.2] |

Slower everywhere: it stays off for Q8_0.

## What this does not show

- The competitors were tuned here, not by their own authors. The settings tried are in `tuning/`.
- Strata recommends its own `.strata` packs for small cards. They are another quantization and did not fit the free disk: not measured.
- vLLM is made for models that fit the card: its recipes list no 16 GB GPU, the version is a nightly, and it has no cache of the experts in use. This is what it does here, not what it can do on a larger card.
- vLLM on Mistral 5: its experts take 46 GiB of the 59 GB of RAM, pinned. The load was stopped by a guard with 2.2 GiB left, before the end (`tuning/`). It may fit without a desktop session.
- Answers were checked by the conformance set only; quality between engines was not compared.
- One machine, one corpus, prompts of about 1,400 tokens and agents of about 13,000.

## Next, by what it would give

1. **A snapshot where a new prompt leaves an old one** (or at the end of the tools): a new Claude Code session would read 4,100 tokens instead of 13,070, and Codex's would gain as well.
2. **Decode on Qwen4**: the expert cache's counts, then the MTP draft head (step 18). Strata's decode is twice athanor's, and that is most of the gap (`../2026-12-24-generation/`).
3. **The 2 GiB of device memory held back**: the server uses 14.1 GB where the others use 14.9 to 15.5, and more experts would fit.
