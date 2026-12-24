# Coding agents against `athanor serve --parallel 2`: Qwen4 and Mistral 5

The start of the agents phase (maintainer, 2026-12-23: "then tests and optimizations through use with agents, Claude Code or Codex"). The conformance set of step 13 (`tests/conformance/`, 5 tasks: csv-stats, find-constant, fix-bug, new-file, rename) through Claude Code and Codex CLI, each harness with a configuration folder of its own, against the server of step 20. Measured on 2026-12-23, 23:33 to 23:45, on the development machine (RTX 5080 16 GB, Ryzen 7 9800X3D, 59 GB).

## Setup

- `athanor serve <model> --weights q8_0 --ctx 65536 --parallel 2` (thinking as the harness asks: on), `agent1.sh`; then `tests/conformance/run.sh <harness> all <out>` with `ATHANOR_CTX=65536`.
- Claude Code 2.1.354 (Anthropic Messages), Codex CLI 0.167.0 (OpenAI Responses).
- The server's log line per request (`serve.log`); `turns.py` sums them per API: turns, prompt tokens and those that ran, time to the first token, tokens out and their time.

## Result

All 20 runs pass (5 tasks, 2 harnesses, 2 models; `*/results.txt`, diffs beside them).

| model | harness | seconds per task | turns | prompt tokens run / of all | time in prompts | out tokens | decode tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4 | Claude Code | 15, 11, 13, 12, 33 | 25 | 68,020 / 342,945 | 35.0 s | 2,959 | 62.1 |
| Qwen4 | Codex | 12, 7, 8, 9, 11 | 18 | 34,207 / 123,077 | 19.9 s | 1,425 | 62.1 |
| Mistral 5 | Claude Code | 30, 13, 15, 19, 22 | 25 | 65,967 / 336,388 | 42.0 s | 4,059 | 73.6 |
| Mistral 5 | Codex | 34, 15, 17, 15, 23 | 20 | 34,235 / 142,408 | 27.0 s | 5,318 | 71.7 |

- **Prompts are 40% of an agent's time.** The first request of each session runs the whole prompt: about 13,100 tokens for Claude Code (3.7 to 3.9 s on Qwen4, 4.9 on Mistral 5) and 6,500 for Codex. Claude Code's system prompt names the session's memory folder, which holds the project's path, 3,638 characters in: the conformance tasks each have a folder of their own, so no session starts from another's shared part. In one project they would. (Corrected on 2026-12-24: that is how athanor cuts the shared part, not a limit of the prompt; see the end.)
- **A turn resumed from its slot** runs the tool's output only. With fewer than 64 new tokens (the CPU computes the experts away from the device) it costs 0.32 s on Qwen4 and 0.36 s on Mistral 5. With 64 to 2,000 new tokens (the experts away from the device streamed to it) it costs 0.61 s and 0.78 s, whatever the length.
- **Decode** after 13,000 to 15,000 tokens: 62 tokens/s on Qwen4 (86 after 1,000 tokens with `--ctx 8192`: two states of 65,536 tokens leave fewer experts on the device, and attention reads more) and 72 to 74 on Mistral 5.

## Found and fixed on the way

- **Mistral 5's first answer token, one request at a time**: its template marks no answer's start, so a prompt's stable part (the conversation up to its last message) is the whole prompt. `prefill` ran it without logits and then fed nothing, so the first token came from the previous request's logits. Since step 19, every answer of `athanor serve` on Mistral 5 without `--parallel` began with a token chosen from stale logits. `test_net serve_parallel_same_answers` (with `ATH_SEQS_DIR`) found it: the slots' answers differed from the server's one at a time. Fixed: the last piece of a stable part that is the whole prompt gives the logits.
- **Mistral 5's snapshots with slots**: for the same reason, the slots never stored the stable part, and a turn whose answer did not render back as generated fell back to the shared part. Two of five Claude Code tasks did so: 10,341 tokens cached of 13,691, 1.9 s instead of 0.7. Now the whole prompt is stored when it is the stable part. Two runs of fix-bug and rename, and the set above, show no such fall.
- **Time to the first token in the log**: it was taken at the first text a client got, so an answer that begins with a tool call counted its decoding as prompt (46 tokens in 0.09 s, 502 tokens/s). With slots, the client heard of the start only after the first piece of the prompt (prompt times of 0.00 s). Now the engine records when it chose the first token, and a job begins before its first piece.

## Next

- Turns resumed with 64 to 2,000 new tokens cost 0.6 to 0.8 s each, the experts away from the device streamed whole. The CPU could compute part of them while the bus carries the rest: two paths to host memory.
- The prompt of a new session: the shared part ends at the memory folder in the system prompt. Within one project it would be stored; across projects nothing can be shared after it.
- Decode at depth with two large slots: `--kv q8`, or a single slot for one agent.

## Decode at depth, and the bus for Q8_0 experts (2026-12-24)

- `athanor bench` decodes Qwen4 at 120.6 tokens/s after 13,000 tokens (122.9 after 1,024), against the agents' 62: the depth is not the cause. With `--ctx 65536 --parallel 2` the server keeps 55 of 256 experts per layer on the device (72 with `--ctx 8192 --parallel 4`). The bench's measured runs also repeat the tokens its warm-up taught the slots, while an agent's text moves on.
- The bus with Q8_0 experts (the tier's MXFP4 condition lifted, same bits: `engine_moe_placement` on Qwen4, 0 of 12,912,640 logits differ with half the others over the bus) was slower every time: the set above at 39.6 to 39.8 tokens/s with `--bus 50` (`bus-Qwen4-35B-A3B-FP8-p2-2358/`) and 43.2 to 43.9 with `--bus 25` (`bus-…-0002/`), against 62.1; 4 users of `loadgen.py` 92.4 (`--bus 25`) and 104.5 (`--bus 10`) against 128.8. Not kept.

## Corrected on 2026-12-24

- **The 4-user figures of the bus were not comparable**: the 128.8 came from a server that had one user's prompts in its cache, the 92.4 and 104.5 from servers that did not. Measured again, 5 rounds, prompts new to every server: 4 users 113.7 tok/s without the bus, 102.3 with `--bus 10`, 92.7 with `--bus 25`; one user 79.7, 49.8, 49.6. The bus stays off for Q8_0.
- **Sessions in different folders can share most of the prompt.** Qwen4's prompt opens with a system message of its own (the reasoning effort, then the tools), and the client's system text follows (`src/models/qwen4/text.c`), so the project's folder comes after about 8,965 tokens of 13,070. Strata starts a new Claude Code session from there; athanor keeps one shared part, the tools and the whole system text, and starts from nothing (`docs/results/2026-12-24-comparison/`).
