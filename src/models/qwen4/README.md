# src/models/qwen4

The Qwen4 family (Qwen4-35B-A3B, `model_type` `qwen4_moe`), step C9 of the `cpu-only` line. The only directory that knows this family exists. Contract: [docs/contract/qwen4-35b-a3b.md](../../../docs/contract/qwen4-35b-a3b.md).

Qwen4 keeps Qwen3.6-35B-A3B's MoE and Gated DeltaNet and adds four blocks: a residual of `hc_count` branches mixed before every block and fed by its output (gated residuals, hyper-connections), sparse attention (an indexer picks the keys a query attends to), hashed n-gram embeddings at the input of one layer, and an MTP head (step C10). athanor reads the official FP8 checkpoint: routed experts and n-gram tables in F8_E4M3 with scales, the rest bf16.

| File | Content | Step |
| --- | --- | --- |
| `qwen4.h` | `ath_qwen4_config`; `ath_qwen4_hc` (a gated residual's params), `ath_qwen4_w` (a weight and its FP8 scales), `ath_qwen4_layer`, `ath_qwen4_ple` (an n-gram layer: shards, the hash's constants, projections, its states), `ath_qwen4_model`; private to this directory and its tests | C9 |
| `config.c` | `config.json` → `ath_qwen4_config`; `match` on `qwen4_moe` / `qwen4_moe_text`; rejects values the reference assumes otherwise (gate types, activation, rope type, FP8 blocks that are not square) | C9 |
| `weights.c` | checkpoint tensors → params: the gated residuals (role gate, their norms norm), Gated DeltaNet, attention and its indexer, the router, each expert's FP8 projections followed by their scales (flag `scale`), the shared expert, the n-gram shards and projections; the hash's constants computed from the config (splitmix64 multipliers, primes after `ngram_vocab_size_base`) and checked against the checkpoint's I64 buffers; the vision encoder and the MTP head as ignored groups | C9 |
| `family.c` | `ath_family_qwen4`: `load` (the layer schedule, binding, the state specs: KV, the indexer's keys and compressed keys per attention layer; conv and recurrent per Gated DeltaNet layer; the last token ids and the convolution's rows for the n-gram layer), `prepare` (every bf16 matmul weight packed, its checkpoint pages released), `forward` | C9 |
| `forward.c` | the forward pass: embedding into every branch; per layer the n-gram embeddings (layer 1), the attention block's gated residual, Gated DeltaNet (sigmoid-gated norm) or sparse attention, its injection, the MoE block's gated residual, the MoE (router, the chosen experts' gate and up in one call and down in one, added in increasing id, the shared expert), its injection; the final mix and the output head | C9 |

Not yet: the chat template and output parser (Qwen4's own encoding, `encoding_qwen4.py`), the MTP head (step C10).
