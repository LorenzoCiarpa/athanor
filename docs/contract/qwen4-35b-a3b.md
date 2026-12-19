# Contract: Qwen4-35B-A3B

Step C9 of the `cpu-only` line (`docs/STATUS.md`). Qwen4-35B-A3B keeps the MoE of [Qwen3.6-35B-A3B](qwen35-35b-a3b.md) and the Gated DeltaNet of [Qwen3.5](qwen35-0.8b.md), and adds four blocks: a residual of four branches, sparse attention, n-gram embeddings and its own MTP head. Everything below was read from the pinned reference and the checkpoint's files, and checked against the checkpoint once it was local (2026-12-19: the binding, the golden data of `tests/golden/dump_qwen4.py`); the item still marked **verify** needs a prompt past 2051 tokens against the reference.

## Checkpoint and reference

| Item | Value |
| --- | --- |
| Repository | [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), the official FP8 checkpoint |
| Revision | `96ea0a8503cae69ab63ba4710bce595e50d2998e` (2026-12-08) |
| Layout | 33 shards, 64,361 tensors, `metadata.total_size` 60,156,564,986 bytes |
| BF16 sibling | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B): 33 shards, 1,466 tensors, 113,646,523,896 bytes (does not fit in this machine's memory) |
| Reference implementation | transformers at commit `71c2a8c1ddbf` of its main branch (5.26.0.dev0; no release has `models/qwen4_moe` yet): `modeling_qwen4_moe.py` sha256 `9ff17dd92320b081b148e2352faa71d75ced1ae7f091bd5929bbba84869bc947`, `configuration_qwen4_moe.py` sha256 `5d714f2a1eed524da9b0d74daf425641733fb5028efb2868760b60660fd7334a`; environment `tests/golden/requirements-qwen4.txt` |
| MTP reference | the same commit: `transformers/modeling_layers.py` (sha256 `e97a83d20b0c524f…`), `MtpLayerHC` (line 335) as `MtpModel` (line 434) builds it for a model with a `hyper_connection_mixer`; `generation/candidate_generator.py` (sha256 `d31f907d454cf198…`) feeds it `hidden_states[-1]` with `tie_last_hidden_states` False (line 1447); `conversion_mapping.py` (sha256 `c229a370d940c7d8…`) renames the checkpoint's tensors (`mapping["MtpModel"]`, line 2764) |

| File | sha256 |
| --- | --- |
| `config.json` | `fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f` |
| `model.safetensors.index.json` | `2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28` |

## Config

`model_type` `qwen4_moe`, `text_config.model_type` `qwen4_moe_text`. Read by the family:

| Key | Value | Meaning |
| --- | --- | --- |
| `num_hidden_layers` | 40 | `layer_types`: 3 `linear_attention`, then 1 `full_attention`, ten times |
| `hidden_size` | 2048 | one branch of the residual |
| `hc_count`, `hc_lowrank` | 4, 256 | branches of the residual (hyper-connections), rank of their mix |
| `num_attention_heads`, `num_key_value_heads`, `head_dim` | 16, 2, 256 | full attention; `q_proj` holds query and output gate interleaved per head, as Qwen3.5 |
| `partial_rotary_factor`, `rope_theta` | 0.25, 1e7 | RoPE on the first 64 dimensions of a head (rotate-half); `mrope_section` [11, 11, 10] reduces to plain RoPE for text (the three positions are equal) |
| `indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim` | 4, 1, 128 | the indexer of sparse attention |
| `indexer_compress_ratio`, `indexer_budget` | 4, 2048 | tokens per compressed group; tokens attended (512 groups) besides the unfinished group |
| `linear_num_key_heads`, `linear_num_value_heads`, `linear_key_head_dim`, `linear_value_head_dim`, `linear_conv_kernel_dim` | 16, 32, 128, 128, 4 | Gated DeltaNet, as Qwen3.6-35B-A3B |
| `output_gate_type` | `sigmoid` | the Gated DeltaNet's gated norm uses sigmoid(z), not silu(z) (Qwen3.5) |
| `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `shared_expert_intermediate_size` | 256, 8, 512, 512 | MoE, as Qwen3.6-35B-A3B; `norm_topk_prob` true (the configuration's default) |
| `ple_layer_ids`, `ple_embed_dim`, `ple_conv_kernel_size` | [2], 2048, 4 | n-gram embeddings added at the input of layer index 1 (`ple_layer_ids` counts from 1) |
| `ngram_size`, `heads_per_ngram`, `ngram_vocab_size_base`, `make_ngram_vocab_size_divisible_by`, `split_ngram_parts`, `seed` | 3, 8, 10,000,000, 512, 128, 1234 | bigrams and trigrams, 8 hashed tables each; `seed` is the configuration's default |
| `vocab_size`, `tie_word_embeddings` | 248320, false | Qwen3.5's vocabulary (checked: `tokenizer-compat/tokenizer.json`, below) |
| `eos_token_id` | 248044 | also the n-gram padding |
| `rms_norm_eps` | 1e-6 | every norm |
| `max_position_embeddings` | 1,048,576 | |
| `mtp_num_hidden_layers` | 1 | MTP head (step C10) |

## Tensors

Under `model.language_model.`, except `lm_head.weight`. bf16 unless noted; shapes from the config, checked against the checkpoint's headers by the binding (2026-12-19: every one of the 64,361 tensors bound, `inspect --roles`). `A_log` and the Gated DeltaNet norm are bf16 in this checkpoint.

| Tensor | Shape | Note |
| --- | --- | --- |
| `embed_tokens.weight` | [248320, 2048] | |
| `lm_head.weight` | [248320, 2048] | untied |
| `hyper_connection_mixer.hc_norm.weight` | [8192] | zero-centered, a group of 2048 per branch |
| `hyper_connection_mixer.input_mix_weight_down.weight`, `…_up.weight` | [256, 8192], [8192, 256] | the final mixer (no `block_inject_weight`) |
| `layers.N.{attn,mlp}_hyper_connection.hc_norm.weight` | [8192] | before the mixer, before the MoE |
| `layers.N.{attn,mlp}_hyper_connection.input_mix_weight_down.weight`, `…_up.weight` | [256, 8192], [8192, 256] | |
| `layers.N.{attn,mlp}_hyper_connection.block_inject_weight.weight` | [4, 8192] | |
| `layers.N.linear_attn.*` (30 layers) | as Qwen3.6-35B-A3B: `in_proj_qkv` [8192, 2048], `in_proj_z` [4096, 2048], `in_proj_a`, `in_proj_b` [32, 2048], `conv1d` [8192, 1, 4], `A_log`, `dt_bias` [32], `norm` [128], `out_proj` [2048, 4096] | |
| `layers.N.self_attn.{q,k,v,o}_proj.weight` (10 layers) | [8192, 2048], [512, 2048], [512, 2048], [2048, 4096] | |
| `layers.N.self_attn.{q,k}_norm.weight` | [256] | zero-centered per head |
| `layers.N.self_attn.indexer.index_qk_proj.weight` | [640, 2048] | 4 query heads of 128, then 1 key head of 128 |
| `layers.N.self_attn.indexer.{q,k}_layernorm.weight` | [128] | zero-centered |
| `layers.N.mlp.gate.weight` | [256, 2048] | router |
| `layers.N.mlp.experts.E.{gate,up}_proj.weight` | [512, 2048] F8_E4M3 | one tensor per expert in the FP8 checkpoint (the bf16 one fuses them: `gate_up_proj` [256, 1024, 2048]) |
| `layers.N.mlp.experts.E.down_proj.weight` | [2048, 512] F8_E4M3 | |
| `layers.N.mlp.experts.E.{gate,up,down}_proj.weight_scale_inv` | [4, 16], [4, 16], [16, 4] | f32: one scale per block of 128 × 128 |
| `layers.N.mlp.shared_expert.{gate,up}_proj.weight`, `down_proj.weight` | [512, 2048], [2048, 512] | bf16 in the FP8 checkpoint |
| `layers.N.mlp.shared_expert_gate.weight` | [1, 2048] | |
| `layers.1.ple.ple_embedding.ngram_embedding.shard_S.weight` (S < 128) | 1,250,028 × 128, F8_E4M3 | the 16 n-gram tables, padded to a multiple of 512 rows, split in 128 shards |
| `layers.1.ple.ple_embedding.ngram_embedding.weight_scale` | [1], bf16 | the tables' FP8 scale: a row is (fp8 → bf16) × scale, rounded to bf16, which athanor computes exactly |
| `layers.1.ple.ple_embedding.layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes` | [3], [16], [16] I64 | the hash's constants, recomputable from the config (checked when bound) |
| `layers.1.ple.{key,value}_proj.weight` | [8192, 2048], [2048, 2048] | |
| `layers.1.ple.norm_{key,query,conv}.weight` | [8192] | zero-centered, groups of 2048 |
| `layers.1.ple.conv1d.weight` | [8192, 1, 4] | depthwise, dilation 3 |
| `mtp.*` | | the MTP head (step C10, below): the draft head, its params flagged `ATH_P_DRAFT`, layer 40 for `mtp.layers.0.*`, −1 for the others; an ignored group when config.json has no `mtp_num_hidden_layers` |
| `model.visual.*` | | the vision encoder: an ignored group |

FP8: e4m3fn (no infinities, NaN at 0x7F/0xFF, largest 448). On the CPU the reference loads the checkpoint with `FineGrainedFP8Config(dequantize=True)`: each FP8 matmul weight becomes `(fp8 → f32) × (scale → f32)`, the product rounded to f32, then to bf16 (`Fp8Dequantize._dequantize_one`, `integrations/finegrained_fp8.py`); athanor computes each weight the same way, in the matmul. The n-gram tables stay FP8 (`FP8Embedding`): a looked-up row is `row → dtype of weight_scale` times `weight_scale` (one value for the whole table). A weight is fp8 × `weight_scale_inv[i / 128][j / 128]` (`quantization_config`: `weight_block_size` [128, 128], `activation_scheme` dynamic: the serving engines also quantize activations; the reference on the CPU does not, and neither does athanor). Every e4m3 value is exactly a bf16 value. `modules_to_not_convert` lists every bf16 module.

## Op contract

Line numbers are in the pinned `modeling_qwen4_moe.py`. Dtypes: the reference runs in bf16, and every module's output is rounded to bf16; the notes say where it computes in fp32 inside.

### The residual of four branches (`Qwen4MoeTextGatedResidual`, line 1511)

The residual stream is X [T, 4 · 2048]: four branches of 2048. It starts as the token's embedding in every branch (`hidden_states.repeat(1, 1, hc_count)`, line 1683).

```
n  = rmsnorm_groups(X, hc_norm)          fp32 per group of 2048, × (1 + w), rounded to bf16
a  = silu(down(n) / 4)                   down: [8192] → [256]; / hc_count
m  = sigmoid(up(a))                      up: [256] → [8192]
h  = mean over the 4 branches of m ⊙ n   [2048]: the block's input
w  = 2 · sigmoid(inject(n) / 4)          inject: [8192] → [4]
... the block computes y [2048] from h ...
X  = X + (w_b · y for each branch b)     the branch b of X gets w_b · y
```

There are no `input_layernorm` and `post_attention_layernorm`: `hc_norm` is the block's input norm. A layer is

```
X = X + ple(X, ids)                                  layer 1 only (below)
h, w = residual_attn(X);  y = mixer(h);   X = X + w ⊗ y
h, w = residual_mlp(X);   y = moe(h);     X = X + w ⊗ y
```

and after the last layer the mixer (`hyper_connection_mixer`, `use_combine=False`) gives h [2048] for the output head: it replaces the final norm. The logits are `lm_head(h)`.

### Mixers and the MoE

- **Gated DeltaNet**: as Qwen3.5 ([qwen35-0.8b.md](qwen35-0.8b.md)), except the gated RMSNorm: `norm(o) · sigmoid(z)` (`activation=config.output_gate_type`, line 491), not silu.
- **MoE** (`Qwen4MoeTextSparseMoeBlock`, line 721): router logits `gate(h)` in bf16, softmax in fp32, the top 8, renormalized to sum 1, rounded to bf16; each chosen expert `down(silu(gate(h)) · up(h)) · weight`, added into the output in increasing expert index (`index_add_` in bf16); the shared expert `down(silu(gate(h)) · up(h))` times `sigmoid(shared_expert_gate(h))`, added last. With FP8 experts each projection is a matmul against the dequantized weight.

### Sparse attention (`Qwen4MoeTextAttention`, line 1419; `Qwen4MoeTextQSAIndexer`, line 1316)

Query, output gate, keys, values, QK-norm and RoPE as Qwen3.5. Then the indexer picks the keys each query attends to, and attention (eager: scores in bf16, softmax in fp32) runs over those only; the output times sigmoid(gate), then `o_proj`.

The indexer, per token t:

```
qi, ki = split(index_qk_proj(h))         qi: 4 heads of 128, ki: 1 head of 128
qi     = rope(q_layernorm(qi), t)        per head, zero-centered, RoPE on the first 64 dimensions
group g = tokens 4g … 4g + 3             complete when all four have come
kg     = rope(k_layernorm(mean(ki of its 4 tokens)), 4g)   mean in fp32; RoPE at the group's first position
score(t, g) = Σ over the 4 heads of relu(qi · kg) / √128      fp32
```

Token t attends to the tokens of its 512 best complete groups (fewer if there are fewer) and to the tokens of the unfinished group up to t (`select_compression_indices`, line 1111). **A token with at most 2048 complete tokens before its unfinished group attends to every token up to itself**: up to 2051 tokens of context the attention is dense, and the indexer changes nothing. Ties among scores: `topk` (not stable); never an issue with real scores (**verify** on long prompts).

The cache of a layer: the keys and values of every token (as Qwen3.5), the compressed key of every complete group (128 values), and the unfinished group's raw keys with the cos and sin of its first token.

### N-gram embeddings (`Qwen4MoeTextNGramEmbedding`, line 789; `Qwen4MoeTextPLELayer`, line 905)

At the input of layer 1. For each token, the ids of the token and of the 2 before it; at the start of a sequence, and across an end of text (id 248044), the missing ones are 248044 (`_shift_right_ignore_eos`). With m_0, m_1, m_2 the layer's multipliers (`_build_layer_multipliers`, line 757: from splitmix64 of the seed, odd, below (2^63 − 1) / 248320):

```
bigram  b = (t_0 · m_0) xor (t_1 · m_1)                  int64, wrapping
trigram c = b xor (t_2 · m_2)
row of head i (i < 8)       = b mod p_i      + offset_i    p_i: the (i + 1)-th prime after 10,000,000 − 1
row of head 8 + i (i < 8)   = c mod p_{8+i}  + offset_{8+i}   offsets: the sums of the sizes before
e = concat of the 16 rows   [16 × 128] = [2048]
```

(`torch.remainder` of a negative product gives a non-negative row.) Then

```
k = rmsnorm_groups(key_proj(e), norm_key)        [4 × 2048]
v = value_proj(e)                                [2048]
q = rmsnorm_groups(X, norm_query)                [4 × 2048]: the residual entering layer 1
s_b = (k_b · q_b) / √2048;  s_b = sign(s_b) · √max(|s_b|, 1e-6)      per branch b
g_b = sigmoid(s_b) · v                           [4 × 2048]
out = g + silu(conv(rmsnorm_groups(g, norm_conv)))     depthwise, kernel 4, dilation 3, causal
X   = X + out
```

The convolution reads the normalized gated values of tokens t, t − 3, t − 6, t − 9: its state is the last 9 rows of 8192.

### The state of a sequence

Per Gated DeltaNet layer (30): the convolution's last 3 inputs [3, 8192] and the recurrent state [32, 128, 128] f32. Per attention layer (10): keys and values [2, 256] each per token; the compressed keys [128] per group of 4 tokens; the unfinished group (up to 3 raw keys of 128, the cos and sin of its first position). Layer 1's n-grams: the last 2 token ids, and the convolution's last 9 rows of 8192.

### Chat encoding (`encoding_qwen4.py`, sha256 in `tests/golden/data/qwen4-35b-a3b/text.json`)

The checkpoint ships its own encoder instead of a Jinja template (`tokenizer-compat/chat_template.jinja` is for compatibility). For text messages, `Qwen4ChatEncoder.encode` renders:

    <|im_start|>system\nReasoning effort is set to high.<|im_end|>\n      always first: high (ATH_CHAT_THINKING) or off;
                                                                       with tools: "\n\n# Tools ..." before <|im_end|>
    <|im_start|>system\nCONTENT<|im_end|>\n                               a system message, anywhere, as given
    <|im_start|>user\nCONTENT<|im_end|>\n                                 as given (no strip)
    <|im_start|>assistant\n<think>R</think>C[calls]<|im_end|>\n           R and C stripped (str.strip); every turn keeps its reasoning
    <|im_start|>tool\nCONTENT\n<|im_end|>\n                              a run of them in the order of the last assistant's calls
                                                                       when each names one (tool_call_id), else as given
    <|im_start|>assistant\n<think>                                       generation; off: <think></think>

A call is `<tool_call>\n<function=NAME>\n` then `<parameter=K>\nV\n</parameter>\n` per argument (a string's text, anything else json.dumps) and `</function>\n</tool_call>`, right after the content. The encoder tokenizes the messages' text with control tokens not recognized; athanor renders one string and its tokenizer recognizes them everywhere, as the compat template with a Hugging Face tokenizer does: the ids differ only for text that spells a control token (README-tokenizer.md, Compatibility). The tokenizer is `tokenizer-compat/tokenizer.json`: Qwen3.5's vocabulary, merges and Split regex, but no normalizer (no NFC, as tiktoken) and `ignore_merges` true (a piece that is a token is that token, as tiktoken); `<think>`, `</think>`, `<tool_call>` and `</tool_call>` are flagged special (Qwen3.5: not), which changes nothing for athanor (its decoder keeps every token). On `text.py`'s corpus (28.3 million tokens) athanor gives the tokenizers library's ids and decoded text; `ignore_merges` changes no id there.

The output parser follows `parse_assistant_response_ids`: the thinking up to `</think>` (the prompt opened it), the answer up to `<tool_call>`, then the calls; nothing stripped; a parameter value is the JSON value `json.loads` gives, or else the string. Text between or after calls, which the reference drops, comes out as text.

### The MTP head (step C10; `MtpLayerHC`, `modeling_layers.py` line 335)

The checkpoint's names, as `mapping["MtpModel"]` renames them: `mtp.pre_fc_norm_embedding` → `enorm` [2048], `mtp.fc_embedding` → `e_proj` [2048, 2048], `mtp.pre_fc_norm_hidden` → `hnorm` [8192] (groups of 2048), `mtp.fc_hidden` → `h_proj` [2048, 2048], `mtp.hyper_connection_mixer` → its mixer (no injection), `mtp.layers.0.*` → `mtp_block`, a decoder layer of the MTP config (`get_mtp_config`: layer type `indexed_attention`, no n-gram layer, the MoE): gated residuals, sparse attention with its indexer, MoE with FP8 experts.

Row p of the head reads the main model's branches at p before its final mix (`hidden_states[-1]`, [8192]) and the token at p + 1:

    e = e_proj(enorm(embed(token)))                      (zero-centered norm, eps 1e-6)
    n = hnorm(hidden)                                    (per branch of 2048)
    X_b = h_proj(n_b) + e                                (each branch b, the sum rounded to the dtype)
    X = mtp_block(X)                                     (as a main attention layer)
    logits = lm_head(mixer(X))

The row's RoPE positions (queries, keys, the indexer's queries) are p + 1 (the reference's `position_ids` are shifted by one); its caches are indexed by p, so the indexer's groups are rows 4g … 4g + 3 and the compressed key of group g takes the RoPE of its first row, position 4g + 1. athanor computes exactly this (`ath_qwen4_draft`, `rope_off`).

A guess one token further (step C7's chains) takes as its hidden row the head's own X before its mix: the reference has one MTP layer and no chain for this head, so this choice is athanor's; it decides how many guesses a pass keeps, never which tokens (`src/infer/spec.h`). The reference's MtpModel with several HC layers would pass the mixed output [2048] to the next layer, whose hnorm expects 8192, so it defines no such chain.

The state of the head: its layer's keys and values, indexer keys and compressed keys per position (positions past `n_past` are guesses ahead, overwritten when the position is run), and its input waiting for the next token (`ATH_STATE_HIDDEN`, 8192 values).

## Not in scope

The vision encoder (`model.visual.`), as for Qwen3.5.
