# Contract: Mistral 5 Nano (NemoChonk 95B A7B)

Step 19 of the plan (`docs/PLAN.md` §13). A hybrid text model: 40 blocks, 32 mixers of them linear (Gated DeltaProduct, GDP: Qwen's Gated DeltaNet with three updates per token), 8 sparse attention with one KV head; 28 blocks have a mixture of 512 experts that works in a latent space of 768 values. The experts are published in MXFP4. Everything below was read from the reference's code, `params.json` and the headers of the shards (2026-12-22).

## Checkpoint and reference

| Item | Value |
| --- | --- |
| Repository | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) |
| Layout | Mistral's: `params.json`, `consolidated-0000{1..4}-of-00004.safetensors`, `consolidated.safetensors.index.json`, `tekken.json`; 60,861 tensors, `metadata.total_size` 63,283,851,710 bytes |
| Reference implementation | Mistral's fork of vLLM, [`mistral/Mistral5-NemoChonk-Preview`](https://github.com/mistral/Mistral5-NemoChonk-Preview) at commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (2026-12-17), folder `vllm/models/mistral/mistral_large5/nvidia/` (the Nano is a size of the family the code calls `mistral_large5`). transformers has no implementation |
| Tokenizer and chat | `mistral_common` (version in `tests/golden/README.md`), tekken v15 |

| File | sha256 |
| --- | --- |
| `params.json` | `71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297` |
| `tekken.json` | `27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c` |
| `consolidated.safetensors.index.json` | `9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c` |
| reference `model.py` | `d946533e0630c027…` |
| reference `gdp.py`, `gdp_log_decay.py` | `9ebe8e459f49a91a…`, `ce991640f0eac4f7…` |
| reference `sparse_mqa.py`, `sparse_mqa_fp8_cache.py`, `indexer.py` | `f2f36f8eb172d2fc…`, `70d081f5ec0da860…`, `7e607d6784a87694…` |
| reference `moe.py`, `mxfp4_routed_experts.py`, `mlp.py`, `fp8_scales.py` | `4a1eeb196129d38a…`, `0fe6a4e0d48eb93d…`, `fa90acbee467dc96…`, `5b7e3b4b25637e22…` |
| reference `wide_residual.py`, `mtp.py` | `205ecdd61cec3f33…`, `e22d0aa85f029bf8…` |

## Config (`params.json`)

| Key | Value | Use |
| --- | --- | --- |
| `dim`, `vocab_size`, `tied_embeddings` | 3072, 262,144, false | |
| `n_layers`, `hybrid_layer_pattern` | 72, one character per sublayer | below |
| `layer_naming_convention` | `megatron` | tensor names, below |
| `norm_eps` | 1e-5 | every RMSNorm |
| `hidden_dim`, `ffn_type`, `squared_relu_tanh_clamp_scale` | 12288, `squared_relu`, 16 | dense FFN (4 blocks), activation of every FFN and expert |
| `head_dim`, `n_heads`, `n_kv_heads`, `nope` | 256, 16, 1, `nope` | attention without positions |
| `dsa` | `topk` 2048, 4 heads × 128, `norm_eps` 1e-6, `fp8_indexer`, `fp8_kv_cache` true, `sharing` | `full`: the sublayer has an indexer of its own. Every attention sublayer is `full`, every other `off`: nothing is shared |
| `moe` | 512 experts, 10 per token, `expert_hidden_dim` 4096, `expert_latent_dim` 768, `routed_scale` 3.16, `NORMALIZED_SIGMOID`, bias in `score` space, `shortcut_moe_pos1`, `mxfp4` | |
| `gdp` | 24 heads, keys 128, values 64, convolution 4, gate `mamba2`, decay `softplus` without lower bound, `num_householder` 3 | |
| `residual.wide_residual` | 3 streams, `max_forget` 0.1 | |
| `quantization` | e4m3 blocks of 32, activations dynamic | which tensors: those with a `qscale_weight` |
| `mtp` | 1 layer, `depth` 3, its KV cache not FP8 | the draft head, below; without `mtp_*` tensors there is none |
| `max_position_embeddings` | 1,048,576 | no positions are computed: a limit only |

**The pattern.** `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`: `M` GDP, `*` sparse attention, `-` dense FFN, `E` MoE. A block is a mixer (`M` or `*`) and the FFN right after it, if there is one: 40 blocks, 28 with a MoE, 4 with a dense FFN, 8 with none (the `M` before each `*`). Tensor names keep sublayer indices: a mixer's tensors are under its own index; **a MoE's tensors are under its mixer's index** (`layers.5` holds attention and MoE, and `layers.6` does not exist); a dense FFN's are under its own (`layers.1.ffn`). Attention is at 5, 12, 21, 30, 39, 48, 57, 64. Checked against the index (2026-12-22).

## Tensors

BF16 unless said; `qs` is a `qscale_weight` (F32, [rows, columns / 32]) beside the weight.

| Tensor (`layers.K.`) | Shape | Count |
| --- | --- | --- |
| `attention_norm.weight` | [3072] | 40 |
| `attention_connection.reader.read_logit`, `.writer.write_logit`, `.writer.discount.retention_logit` | [3] | 40 each |
| GDP: `attention.wq`, `wk`, `wv`, `wo_gate` `.weight` | [3072 / 9216 / 4608 / 1536, 3072] | 32 each |
| `attention.wo.weight` | [3072, 1536] | 32 |
| `attention.w_decay`, `w_beta` `.weight` | [24 / 72, 3072] | 32 each |
| `attention.q_conv1d`, `k_conv1d`, `v_conv1d` `.weight` | [3072 / 9216 / 4608, 4] | 32 each |
| `attention.decay.A_log`, `attention.decay.dt_bias` | [24] | 32 each |
| `attention.o_norm.weight` | [1536] | 32 |
| Attention: `attention.wq`, `wk`, `wv` `.weight` + qs | [4096 / 256 / 256, 3072] | 8 each |
| `attention.wo.weight` + qs | [3072, 4096] | 8 |
| `attention.indexer.wq_b.weight` + qs | [512, 3072] | 8 |
| `attention.indexer.wk`, `weights_proj` `.weight` | [128 / 4, 3072] | 8 each |
| `attention.indexer.q_input_norm`, `k_norm` `.weight`, `.bias` | [3072], [128] | 8 each |
| `ffn_norm.weight`, `ffn_connection.*` (as `attention_connection`) | [3072], [3] | 32 each |
| `ffn.ffn.w1.weight`, `ffn.ffn.w2.weight` + qs | [12288, 3072], [3072, 12288] | 4 each |
| `shortcut_moe_reader.read_logit`, `shortcut_moe_pre_norm.weight` | [3], [3072] | 28 each |
| `gate.weight`; `router_biases` (F32) | [512, 3072]; [512] | 28 each |
| `shared_experts.w1.weight`, `w2.weight` + qs | [4096, 3072], [3072, 4096] | 28 each |
| `routed_expert_down_proj`, `routed_expert_up_proj` `.weight` | [768, 3072], [3072, 768] | 28 each |
| `routed_expert_norm.weight` | [768] | 28 |
| `experts.E.w1.weight`, `.weight_scale` (U8) | [4096, 384], [4096, 24] | 14,336 each |
| `experts.E.w2.weight`, `.weight_scale` (U8) | [768, 2048], [768, 128] | 14,336 each |

Outside the layers: `tok_embeddings.weight` and `output.weight` [262144, 3072], `norm.weight` [3072], `wide_residual_readout.read_logit` [3]. Ignored groups: `vision_encoder.`, `patch_merger.`, `pre_mm_projector_norm.`, `vision_language_adapter.` (images are out of scope). The draft head: `mtp_layers.0.` (an attention block with a MoE of 512 experts, named as above, without the residual's logits), `mtp_linear.weight` [3072, 6144] + qs, `mtp_norm`, `mtp_norm_e`, `mtp_norm_h` `.weight` [3072].

## Number formats

**e4m3 scales.** For a block with largest magnitude `a`: `s = 2^ceil(log2(a / 448))` (the smallest power of two that does not overflow), 0 for a block of zeros; `q = e4m3(clamp(x / s, ±448))`, to nearest, ties to even; the value is `q · s`, exact in bf16 and f32. (The reference puts a floor of 1e-10 under `a` in the KV cache and the indexer: no real block is that small.)

**MXFP8 weights.** Stored as BF16 with one scale per row and 32 columns; the weight is `e4m3(clamp(w / s, ±448)) · s`, exact in bf16. The BF16 values are not on that grid (about 94% change when quantized), so a reader must quantize them. The stored scale is the one the formula above gives for the BF16 block (checked on 15 weights of the partial shards, every block, 2026-12-23): quantizing a weight like an activation gives the same values.

**MXFP8 activations.** The input of every linear with a `qscale_weight`, and both inputs inside an expert, is quantized as above in blocks of 32 along the last dimension.

**MXFP4 weights.** Two values per byte, the even column in the low nibble. A nibble is a sign (bit 3) and a magnitude of {0, 0.5, 1, 1.5, 2, 3, 4, 6}. Each row's 32 columns share a scale byte `e`: `2^(e − 127)`. Row-major, nothing swizzled.

**What the engine reproduces.** The model was trained with these quantizations in the forward pass (`experts_fake_quant`), so the quantized activations are the model's function, not an approximation of it: athanor keeps them. The golden data have a second run without activation quantization, whose KL against the first says how much a kernel that skipped it would move the output.

## Op contract

bf16 between ops; "f32" marks what is computed in f32 and rounded once. `norm` is `x · rsqrt(mean(x²) + eps) · w`.

### The wide residual

Three streams `x_0, x_1, x_2`, all equal to the token's embedding at the start.

```
read(l)      = Σ_s bf16(sigmoid(l[s])) · x_s              f32 fma chain, s = 0, 1, 2; one rounding
retention_s  = 1 − 0.1 · sigmoid(−retention_logit[s])     f32
x_s          = 2 · sigmoid(write_logit[s]) · u + retention_s · x_s     f32, one rounding
```

With a MoE, `u` is routed + shared, added in f32. At the end: `norm(read(wide_residual_readout))`, then `output`; logits in f32.

### A block

```
h = attention_norm(read(attention_connection))
c = shortcut_moe_pre_norm(read(shortcut_moe_reader))      MoE only; the streams BEFORE the mixer's write
write(attention_connection, mixer(h))
f = ffn_norm(read(ffn_connection))                        the streams after it
write(ffn_connection, dense(f)   or   shared(f) + routed(c))
```

The router and the experts see `c`, the shared expert `f` ("shortcut MoE": the experts can start before the mixer is done).

### FFN and activation

`w2 · act(w1 · f)`, no gate, no bias; `act(x) = max(0, 16 · tanh(x / 16))²`, f32, one rounding. The shared expert is the same with 4096 hidden values.

### GDP

With `x` the block's `h`, 24 heads:

```
q = wq x        [24][128]          k = wk x   [24][3][128]          v = wv x   [24][3][64]
q, k, v         causal depthwise convolution of 4 per channel, then SiLU   (state: the last 3 raw rows)
g = exp(−exp(A_log) · softplus(w_decay x + dt_bias))      f32, per head, once per token
β = sigmoid(w_beta x)             [24][3]                 f32
S ← g · S                                                 S [24][64][128], f32
for j = 0, 1, 2:   k̂ = k_j / sqrt(Σ k_j² + 1e-6);   S ← S + β_j (v_j − S k̂) k̂ᵀ
o = S · q̂ / sqrt(128)                                     q̂ normalized as k̂; once, after the three updates
y = wo · groupnorm(o · silu(wo_gate x))                   RMSNorm per 64 values, weight [1536]
```

It is Qwen's Gated DeltaNet over a sequence three times as long: steps `3t + j`, decay 1 for `j > 0`, only the last output of three kept. The reference itself falls back on that form. `wq … wo` have no scales: bf16 weights, activations not quantized.

### Sparse attention

16 query heads of 256, one key and value head, no positions, scale 1/16, no norm on q and k. `wq, wk, wv, wo` are MXFP8. The cache holds K and V in e4m3 with one scale per 128 values.

The indexer picks the rows a query attends to, among all positions up to its own:

```
qi = wq_b(layernorm(h))  [4][128]     ki = layernorm(wk h)  [128]     w = weights_proj h  [4]
qi (per head) and ki quantized to e4m3, one scale per 128 values
score(t, s) = Σ_h w_h(t) · relu(qi_h(t) · ki(s)) / (sqrt(128) · sqrt(4))
```

The 2048 rows with the largest scores take part in the softmax (all of them up to 2048). LayerNorms have weight and bias, eps 1e-6. The reference breaks ties arbitrarily; athanor takes the lower position.

### MoE

```
p    = sigmoid(gate · c)                          f32, 512 values
top  = the 10 largest of p + router_biases        ties: the lower index
a_e  = 3.16 · p_e / Σ_top p                       without the biases
z    = routed_expert_down_proj · c                [768]
y    = Σ_top a_e · w2_e act(w1_e z)               the inputs of w1 and w2 quantized to MXFP8
routed = routed_expert_up_proj · norm(y)          norm: routed_expert_norm
```

### The MTP head

```
x  = mtp_linear([mtp_norm_e(embed(next token)), mtp_norm_h(hidden)])     MXFP8; hidden: the final norm's output
r  = x + attention(attention_norm(x))                                    keys and values cached in bf16, not FP8
x' = r + (shared(ffn_norm(r)) + routed(shortcut_moe_pre_norm(x)))        the routed experts read x, before the attention
logits = output · mtp_norm(x')
```

The reference applies it up to 3 times in a row, each time on its own output (`mtp_norm(x')` as `hidden`) and its own guess; athanor once (`src/infer/spec.h`).

## The state of a sequence

| What | Per | Size |
| --- | --- | --- |
| S | GDP block | 24 × 64 × 128 f32 = 786 KB |
| Convolution | GDP block | 3 rows of 16,896 values |
| K, V | attention block and token | 2 × (256 e4m3 + 2 scales) |
| Indexer keys | attention block and token | 128 e4m3 + 1 scale |

A token costs about 5.3 KB over the 8 attention blocks: 1M tokens are 5.4 GB.

## Text

`tekken.json`: byte-level BPE as tiktoken (the pair whose result has the lowest rank merges first; no merge list; a piece that is a token is that token), 1000 special ids first (id = rank + 1000), special text never recognized inside a message. The pre-tokenization pattern is `config.pattern` of the file.

The prompt is `mistral_common`'s v15 (1.13.1); `[NAME]` is one id:

```
<s>
[SYSTEM_PROMPT]…[/SYSTEM_PROMPT]                               each system message
[AVAILABLE_TOOLS][{"type": "function", "function": {"name", "description", "parameters"}}, …][/AVAILABLE_TOOLS]
[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]  low, high (default) or max
[INST]…[/INST]                                                 user messages in a row joined by \n\n
[THINK]…[/THINK]…[TOOL_CALLS]name[ARGS]{…}…</s>                assistant: thinking, text, calls
[TOOL_RESULTS]…[/TOOL_RESULTS]                                 one per result, in the order of the calls
```

Tools and settings come once, before the first user message. JSON is Python's `json.dumps` without ASCII escapes. Assistant messages in a row are one turn; a turn without thinking loses the spaces at its end. The model writes after `[/INST]` or `[/TOOL_RESULTS]`, with its own `[THINK]`. Checked: 28 million tokens and 21 conversations identical (`tests/test_mistral5.c`).

## Not in scope

Images; the MTP head's second and third application.
