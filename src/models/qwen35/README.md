# src/models/qwen35

The Qwen hybrid family (Qwen3.5, Qwen3.6, Qwen3.8 dense and MoE). The only directory in athanor that knows this family exists.

| File | Content | Step |
| --- | --- | --- |
| `qwen35.h` | `ath_qwen35_config`; `ath_qwen35_layer` (the params of a layer by what the forward pass does with them, and its state indices) and `ath_qwen35_model` (the family data: config, layer table, embedding, final norm, output head); the functions shared by the files below; private to this directory (and the family's tests) | 2, 4 |
| `family.c` | `ath_family_qwen35`: `load` = parse the config, fill dimensions and the layer schedule, bind, declare the state specs (KV per attention layer, conv and recurrent per Gated DeltaNet layer), list each layer's matmul weights (`ath_qwen35_layer.mm`); with an MTP head, its layer's KV cache and `ATH_STATE_HIDDEN` (step C6); `prepare` = pack them, the draft head's, and the output head for the CPU's vector paths (`ath_matmul_pack`) and release the checkpoint's pages of them (step C4); `forward` | 2, 4, C4 |
| `config.c` | `config.json` → dimensions, layer schedule (Gated DeltaNet / full attention), MLP or MoE parameters; `match` on `model_type`; rejects keys the reference does not support | 2 |
| `weights.c` | checkpoint tensor names → `ath_param` with role, layer, expert, flags; dtype and shape checked against the config; fused experts become one view per expert; vision encoder an ignored group, its tensors bound last as params flagged `ATH_P_UNUSED`; the MTP head the draft head when the config has `mtp_num_hidden_layers` (params flagged `ATH_P_DRAFT`, layer 24 for Qwen3.5-0.8B; step C6), an ignored group otherwise; every param recorded in the layer table for the forward pass | 2, 4 |
| `forward.c` | the forward pass from the CPU reference ops, with the fast CPU paths on the caller's pool, which give the same bits as their references (`ath_matmul_fast` for the matmuls; since step C1 `ath_attn_fast` and `ath_gdn_fast` for attention and the recurrence): embedding, per layer the Gated DeltaNet or attention mixer and the MLP with their norms and residual additions, final norm, fp32 logits; one path for prefill, pieces and decode; KV, conv and recurrent state in the buffers of the state specs; activations in the state's dtype; calls `on_residual` at every layer boundary; every token's output after the final norm into `ath_batch.hidden` when asked; `ath_qwen35_draft`, the draft head: fc of the normalized embedding and hidden row, its full-attention layer and MLP, its norm and the main head, over the whole vocabulary or its first `head_rows` ids (the first panels of the packed head) and `extra` ids (`ath_matmul_rows_fast`) (step C6). MoE layers fail with `ATH_ERR_UNSUPPORTED` until step 12 | 4, C6 |
| `text.c` | pre-tokenization (the `tokenizer.json` regex by hand, `ath_qwen35_pretokenize_regex`), chat template with tool definitions and thinking switch (`chat_template.jinja` by hand), incremental output parser (thinking blocks, tool calls with arguments typed by the tool's schema) | 5 |
| `backward.c` | per-block backward | T1 |
| `fused.cu` | optional fused kernels, admitted only with a benchmark | 9+ |

The exact markup of the chat template (roles, tool definitions, tool calls and results, thinking blocks) must be taken from the reference chat template shipped with the checkpoint (`tokenizer_config.json` or `chat_template.jinja`) and recorded in `docs/contract/`, never guessed; the rendered prompts are compared byte for byte with the reference's (`tests/test_text.c`).

## Forward pass

`forward.c` follows the contract of `docs/contract/qwen35-0.8b.md` op by op. Activations are stored in the state's dtype: bf16 rounds each op's output once, f32 keeps everything in fp32. The values the reference keeps in fp32 whatever the activation dtype stay fp32: the L2-normalized q and k, the decay `g`, the recurrent state and the logits. Strided slices (query and gate interleaved per head in `q_proj`) are copied out into contiguous tensors, because the ops take contiguous tensors only; the copies are exact, and a prompt's run on the pool by ranges of rows (step C4). In Gated DeltaNet, q, k and v are never copied (step C4): `qkv_proj`'s rows and the convolution's channels are split into three views (`ath_qwen35_layer.qkv_part`, `conv_part`), so three matmuls and three convolutions give q, k and v apart; the conv state keeps the last K − 1 inputs per part, `[K − 1, key_dim]` for q, the same for k, then `[K − 1, value_dim]` for v, the same size as one `[K − 1, conv_dim]`. Values go straight into the KV cache from `v_proj`, keys after QK-norm and RoPE. Working tensors come from the scratch arena and are released after every layer: one layer's worth for the tokens of the call.

| State buffer | Layout | Qwen3.5-0.8B, bf16 |
| --- | --- | --- |
| KV | `[capacity, n_kv_heads, head_dim]` keys, then the same for values | 2 KiB per token per attention layer |
| conv | `[K − 1, conv_dim]`, the last K − 1 inputs of the convolution | 36 KiB per Gated DeltaNet layer |
| recurrent | `[n_v_heads, k_dim, v_dim]` fp32 | 1 MiB per Gated DeltaNet layer |

## Layout reminder

Three Gated DeltaNet layers for every full-attention layer; SwiGLU MLP or MoE (routed plus shared experts) after each mixing block; MTP head for speculative decoding. Exact op math, dtypes and **verify** items: `docs/MODELS.md` and `docs/contract/`.

## Supported checkpoints

Text path of Qwen3.5 dense (0.8B, 2B, 4B, 9B, 27B) and MoE (35B-A3B, 122B-A10B), Qwen3.6 (27B, 35B-A3B), Qwen3.8-27B. Qwen3.8-Flash-Next needs additional ops and is a separate milestone. The vision encoder is out of scope for now.

## Checkpoint layouts

| `model_type` | Keys | Tensor prefix | Notes |
| --- | --- | --- | --- |
| `qwen3_5`, `qwen3_5_moe` | under `text_config` | `model.language_model.` | vision-language checkpoints as published; `model.visual.` is an ignored group (params flagged `ATH_P_UNUSED`); `mtp.` is the draft head of a dense model with `mtp_num_hidden_layers` (step C6), an ignored group otherwise |
| `qwen3_5_text`, `qwen3_5_moe_text` | top level | `model.` | text-only checkpoints saved by `Qwen3_5ForCausalLM` |

`lm_head.weight` is a top-level tensor in both layouts and exists only when `tie_word_embeddings` is false. MoE checkpoints store each layer's routed experts fused (`mlp.experts.gate_up_proj` [E, 2·I, H], `mlp.experts.down_proj` [E, H, I]); per-expert tensors (as in the MTP head) are not accepted for the language model. Roles and flags of every tensor: `docs/contract/qwen35-0.8b.md` and `docs/contract/qwen35-35b-a3b.md`, section Parameter binding.
