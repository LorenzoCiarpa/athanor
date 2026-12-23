# src/models/mistral5

The Mistral 5 family (Mistral 5 Nano, "NemoChonk 95B A7B"), step 19. The only directory that knows this family exists. Contract: [docs/contract/mistral5-nano.md](../../../docs/contract/mistral5-nano.md).

A checkpoint in Mistral's own layout: `params.json`, `consolidated-*.safetensors`, `tekken.json`. 40 blocks (a mixer and at most one FFN) over a residual of three streams; a layer of the model contract is a block.

| File | Content | Step |
| --- | --- | --- |
| `mistral5.h` | `ath_m5_config`, `ath_m5_layer` (a block's params and states), `ath_m5_w` (a weight and its scales), `ath_m5_conn` (the residual's logits), `ath_m5_model`; private to this directory and its tests | 19.1 |
| `config.c` | `params.json` → `ath_m5_config`; `match` on `hybrid_layer_pattern` and `gdp`; the pattern read into blocks; values the family does not implement rejected | 19.1 |
| `weights.c` | checkpoint tensors → params, each weight followed by its scales (`ATH_P_SCALE`): MXFP8 (BF16 with F32 scales), MXFP4 (U8 with U8 scales); the MTP head as draft params, the vision encoder as ignored groups | 19.1 |
| `family.c` | `ath_family_mistral5`: `load` (schedule, binding, state specs), the tokenizer file, the stop token | 19.1 |
| `forward.c` | the forward pass on the CPU or a GPU: the three streams, Gated DeltaProduct, sparse attention (dense for the first `ix_topk` tokens), the dense FFN, the MoE in its latent space; MXFP8 products as bf16 products of values on the e4m3 grid (`ATH_P_E4M3`); the draft head, one guess per row; a MoE block routes before its mixer (the router reads the streams), starts its experts (`ath_moe_experts_begin`: the device's on the side stream, the CPU's share on the host) and merges them after the mixer and the shared expert; the wide read and the norm in one call (`ath_wide_read_rmsnorm`) | 19.4, 19.6 |
| `text.c` | the pre-tokenizer (words split where the case changes, digits in groups of three from the right), the prompt of `mistral_common`'s v15, the output parser | 19.1 |

Control tokens are written as `ATH_CONTROL_BYTE` and their name in rendered prompts and decoded output (`src/text/bpe.h`), so the text of a message cannot spell one.

The prompt states a reasoning effort: `high` with `ATH_CHAT_THINKING`, `max` with `ATH_CHAT_EFFORT_MAX`, `low` with `ATH_CHAT_EFFORT_LOW` or without thinking (the model has no way to turn it off).
