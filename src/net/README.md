# src/net

`athanor serve`: the model behind the HTTP APIs of coding agents, on POSIX sockets. Step 13.

| File | Content |
| --- | --- |
| `http.c/.h` | HTTP/1.1: requests with a `Content-Length` or chunked body, `Expect: 100-continue`, keep-alive; whole responses or server-sent events in chunks; up to 32 connections, each with its own thread (step 20), so that a request runs while another one does |
| `api.c/.h` | the three APIs: each request parsed into one `ath_api_request` (`ath_api_parse`, tested on fixtures), the generation's events written back in the request's format, streamed or whole; each API's error shapes |
| `gen.c/.h` | generation for the server, whatever the API: the prompt (from a snapshot when it extends one: the device's, or one of the store's in host memory and on disk, step 14), decoding (the GPU decoder, or the draft head's speculative decoder with `--mtp`; with `--parallel`, several requests decoded together, step 20), stop strings, whole UTF-8 characters, cancellation when the client goes away |

## Endpoints

| Endpoint | API | Used by |
| --- | --- | --- |
| `POST /v1/messages` | Anthropic Messages: `text`, `thinking` and `tool_use` content blocks, streamed as `message_start`, `content_block_*`, `message_delta`, `message_stop` (and `ping` while a long prompt runs) | Claude Code 2.1.332 |
| `POST /v1/messages/count_tokens` | its token count | Claude Code |
| `POST /v1/responses` | OpenAI Responses: `reasoning`, `message`, `function_call` and `custom_tool_call` output items, streamed as `response.*` events with sequence numbers | Codex CLI 0.167.0 (`wire_api = "responses"`) |
| `POST /v1/chat/completions` | OpenAI Chat Completions: `content`, `reasoning_content` and `tool_calls` deltas, `[DONE]`, usage with `stream_options.include_usage` | OpenCode 1.19.6 and most other clients |
| `GET /v1/models`, `/v1/models/<id>` | the one model, in a shape both families of clients read | all |
| `GET /health` | `{"status": "ok"}` | |

Paths work with and without the `/v1` prefix; a query string is ignored (Claude Code appends `?beta=true`).

## Requests into messages

- **System messages.** The chat template takes one system message, first. System and developer messages before any other (Anthropic's `system` blocks, OpenAI's `system` and `developer` messages, Responses' `instructions` and leading `developer` items) are joined into it; one later in the conversation becomes a user message where it stands (Claude Code 2.1.332 sends its environment as a `system` message after the first user message). Claude Code's `x-anthropic-billing-header` line, which Anthropic's API takes out of the prompt, is dropped.
- **Content.** The texts of a content array are joined as the template joins them (directly); images and documents become a one-line note (the server runs the model on text).
- **Tool calls and results.** Anthropic `tool_use` and `tool_result` blocks, OpenAI `tool_calls` and `tool` messages, Responses `function_call` / `function_call_output` and `custom_tool_call` / `custom_tool_call_output` items become `ath_tool_call`s and `ATH_MSG_TOOL` messages. Responses' reasoning items come back as the assistant's thinking (their `content`, else their `summary`). Arguments that are not a JSON object become `{}`, with a warning.
- **Tools.** Function tools are passed to the family's chat template. A Responses `custom` (freeform) tool is declared to the model with one string parameter `input`, and the model's call comes back as a `custom_tool_call` with that string. Server tools (web search, `namespace` groups) are not passed. `tool_choice: none` passes no tools; forcing a tool is not supported (no constrained decoding).
- **Thinking.** Anthropic `thinking.type` (`enabled`, `adaptive`, `disabled`), OpenAI `chat_template_kwargs.enable_thinking` then `reasoning_effort` (`none` turns it off), Responses `reasoning.effort` (`none` and `minimal` turn it off); otherwise the server's default (`--no-think`).
- **Sampling.** `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, and what a request leaves out from the model card: with thinking 0.6, 0.95, 20, presence 0; without 0.7, 0.8, 20, presence 1.5. `--server-sampling` ignores the requests' values. Limits: `max_tokens`, `max_completion_tokens`, `max_output_tokens`; stop strings: `stop_sequences`, `stop` (8 at most).

## The prompt's state

A recurrent state cannot be rolled back, so `gen.c` keeps a snapshot after each prompt's stable part (the conversation up to its last message, as `athanor chat` does; with a template that marks no answer's start, Mistral 5's, the whole prompt) and a request goes on from:

1. the state itself, when it holds a prefix of the new prompt (an agent's loop of tool calls usually does: the model's turn renders back as it was generated);
2. else the longest prefix of the new prompt among the snapshot on the device and the store's snapshots (step 14: `src/infer/prefix.h`, in host memory and, with `--snapshots <dir>`, on disk across restarts);
3. else the start.

A prompt under a quarter of the snapshot's length (an agent's side request: OpenCode's title, a summary) does not replace it, unless the snapshot went unused twice in a row (another conversation). With Claude Code, Codex CLI and OpenCode the first request of a session runs its whole prompt (13k, 7k and 11k tokens with Qwen3.6-35B-A3B: about a minute at the 35B's prefill speed), and every later one runs only what it adds. Since step 14 the store keeps more snapshots: the device's goes there when a new one does not continue it (another conversation) and when the server stops, and the shared part of a prompt (its system messages and tools, 1024 tokens or more) goes there once. A new session of the same agent then starts from its system prompt, and a restarted server from what it had (`--snapshots <dir>`; `src/infer/README.md`, Prefix snapshots). Measured at 128k on Qwen3.5-9B: a new question on a 123,800-token document, after a restart, runs its prompt in 0.96 s instead of 187 s (`docs/results/2026-11-26-step14-long-context/`).

## Running it

```sh
athanor serve models/Qwen3.5-0.8B --ctx 65536               # http://127.0.0.1:8080
```

The server keeps two states of `--ctx` tokens on the GPU (state and snapshot: 1.31 GiB each at 64k for Qwen3.6-35B-A3B, step 12) and gives the experts the rest. When a second one does not fit (Qwen3.5-9B at 128k: 4 GiB each), there is no snapshot on the device and the snapshots go to host memory. The KV cache can be int8 (`--kv q8`, a scale per 32 values: 18 KiB per token on the 9B instead of 32). A prompt runs in pieces of `--chunk` tokens (4096), whose working memory grows with them at about the same speed: at 128k in bf16 on the 9B, `--chunk 1024`. Clients, with their configuration kept apart from the user's (as `tests/conformance/run.sh` does):

```sh
# Claude Code
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local ANTHROPIC_MODEL=qwen3.6-35b-a3b \
ANTHROPIC_SMALL_FAST_MODEL=qwen3.6-35b-a3b claude

# Codex CLI: in $CODEX_HOME/config.toml
#   model = "qwen3.6-35b-a3b"
#   model_provider = "athanor"
#   [model_providers.athanor]
#   base_url = "http://127.0.0.1:8080/v1"
#   wire_api = "responses"
#   env_key = "ATHANOR_KEY"

# OpenCode: a provider in opencode.json
#   "athanor": {"npm": "@ai-sdk/openai-compatible",
#               "options": {"baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local"},
#               "models": {"qwen3.6-35b-a3b": {"reasoning": true, "tool_call": true}}}
```

`--dump <dir>` saves every request body, to see what a client sends. A line per request on stderr gives the prompt's tokens (and how many came from the state), the prefill time, the answer's tokens and speed, and how it ended.

## Several users at once (step 20)

`--parallel <n>` (up to 16) serves n requests at once. The server keeps n slots, each a state of `--ctx` tokens on the device, and one thread of the engine does all the work there: it gives a waiting request a free slot (the one whose state its prompt continues, else the one unused the longest), runs a piece of one slot's prompt per round (up to `--chunk` tokens: with experts away from the device a piece costs about the same whatever its length, the experts it streams, 0.45 s on Qwen4 and 0.8 s on Mistral 5, so a prompt is not cut smaller for the others' sake), and one step of every decoding slot at once, a single forward pass over their tokens (`ath_model_forward_seqs`, `ath_seqdec` in `src/infer/engine.h`). The weights are read once for all of them, and each user gets, bit for bit, the tokens the model gives them alone. Each connection's thread renders and tokenizes its request and turns the tokens that come back into its API's events; a request that waits for a slot is cancelled if its client goes away. Snapshots go to the store (the shared part, the stable part of each prompt): the slots' states are the only ones on the device. Without `--parallel` (or with a family that runs one sequence at a time) requests run one after the other, as before; `--mtp` decodes one sequence and is ignored with `--parallel`.

## Conformance (13.7)

`tests/conformance/`: five tasks (fix a failing test, write a file and run it, rename a function across files, find a constant and write the answer, compute a mean from a CSV), each with a script that checks the outcome, run through each harness by `run.sh`. With Qwen3.6-35B-A3B on an RTX 5080: 15 of 15 pass (`docs/results/2026-11-25-step13-server/`).

## Limits

Without `--parallel`, one sequence at a time: requests that arrive while one runs wait for it. With it, slots of a fixed size (`--ctx` each, no paged KV memory yet), and only families with `forward_seqs` (Mistral 5, Qwen4). No TLS and no keys: it listens on 127.0.0.1 unless `--host` says otherwise; put a reverse proxy in front for remote access. The server never runs a tool (AGENTS.md, invariant 10): the harness does, and sends the results back.
