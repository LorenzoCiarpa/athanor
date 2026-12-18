#!/usr/bin/env python3
"""dump_qwen4.py: golden data for Qwen4-35B-A3B, layer by layer (step C9 of
the cpu-only line). Development only.

The model in bf16 is 114 GB and does not fit in this machine's memory, so the
pinned reference (transformers at 71c2a8c1ddbf, docs/contract/qwen4-35b-a3b.md)
runs with its own forward pass, masks, positions and cache, but every decoder
layer is built only when the pass reaches it, with its weights read from the
official FP8 checkpoint, and freed after:

  - each FP8 weight dequantized as transformers' FP8 loader does with
    dequantize=True on the CPU: (fp8 → f32) × (scale → f32), then the model's
    dtype (Fp8Dequantize._dequantize_one); per-expert projections fused into
    gate_up_proj and down_proj as the checkpoint conversion fuses them;
  - the n-gram tables read row by row from their FP8 shards, as FP8Embedding
    computes a row: row → dtype of weight_scale, times weight_scale, the scale
    in the model's dtype (a bf16 model casts it; an f32 row would not reach
    the bf16 key_proj);
  - the f32 tensors of the checkpoint (if any: A_log, linear_attn.norm.weight)
    kept in f32, as athanor uses them and as dump.py does for Qwen3.5.

Two runs over the same tokens: the model in bf16 (the reference as it runs)
and in f32 (the exact model, the same weights upcast). Each runs a prompt as
one call, then a few tokens one call each (teacher forcing with the bf16
run's greedy tokens), and records the residual stream entering every layer
and the final mixer, and the logits of every position.

With the MTP head (step C10; --no-mtp to skip it), each run then runs the
reference's MtpLayerHC (transformers.modeling_layers, as MtpModel builds it
for an HC model, its weights renamed as conversion_mapping's "MtpModel"
renames them) over every position p but the last: the main model's branches
at p before its final mix (tie_last_hidden_states False) and the token at p +
1, at position p + 1, in one call; it records the head's logits per row.

    tests/golden/.venv-qwen4/bin/python tests/golden/dump_qwen4.py models/Qwen4-35B-A3B-FP8

writes tests/golden/data/qwen4-35b-a3b/{golden.safetensors,manifest.json}.
"""

import argparse
import gc
import hashlib
import json
import os
import sys
import time

import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen4_moe import modeling_qwen4_moe as ref
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

PINNED_COMMIT = "71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405"
PREFIX = "model.language_model."

# A chat prompt as encoding_qwen4.py renders it with thinking off (athanor's
# chat renders the same string, tests/test_qwen4.c); its ids are recorded in
# the manifest.
PROMPT = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
          "<|im_start|>user\nWhat is the capital of Italy? Answer in one sentence.<|im_end|>\n"
          "<|im_start|>assistant\n<think></think>")
DECODE_STEPS = 3


class Checkpoint:
    """The FP8 checkpoint's tensors by name, from its shards."""

    def __init__(self, model_dir):
        index = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                self.where = json.load(f)["weight_map"]
        else:   # one file (the tests' tiny checkpoints)
            with safe_open(os.path.join(model_dir, "model.safetensors"), framework="pt") as f:
                self.where = {k: "model.safetensors" for k in f.keys()}
        self.dir = model_dir
        self.files = {}

    def file(self, name):
        shard = self.where[name]
        if shard not in self.files:
            self.files[shard] = safe_open(os.path.join(self.dir, shard), framework="pt")
        return self.files[shard]

    def has(self, name):
        return name in self.where

    def get(self, name):
        return self.file(name).get_tensor(name)

    def row(self, name, r):
        return self.file(name).get_slice(name)[r : r + 1]


def dequant(w8, scale, dtype):
    """Fp8Dequantize._dequantize_one for 2-D weights: f32 product, then dtype."""
    rows, cols = w8.shape
    sr, sc = scale.shape
    q = w8.to(torch.float32).reshape(sr, rows // sr, sc, cols // sc)
    s = scale.to(torch.float32).reshape(sr, 1, sc, 1)
    return (q * s).to(dtype).reshape(rows, cols)


def weight(ck, name, dtype):
    """A matmul weight in dtype: dequantized if FP8, else cast (f32 tensors kept f32 in an f32 run)."""
    t = ck.get(name)
    if t.dtype == torch.float8_e4m3fn:
        return dequant(t, ck.get(name.replace(".weight", ".weight_scale_inv")), dtype)
    return t.to(dtype)


class Fp8Rows(torch.nn.Module):
    """FP8Embedding over the checkpoint's shards, without loading them."""

    def __init__(self, ck, layer, parts, shard_rows, dtype):
        super().__init__()
        stem = f"{PREFIX}layers.{layer}.ple.ple_embedding.ngram_embedding."
        self.ck, self.stem, self.parts, self.shard_rows = ck, stem, parts, shard_rows
        self.scale = ck.get(stem + "weight_scale").to(dtype)
        self.weight = torch.empty(0)   # the reference reads weight.device

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        rows = []
        for r in flat:
            s, i = divmod(int(r), self.shard_rows)
            rows.append(self.ck.row(f"{self.stem}shard_{s}.weight", i))
        out = torch.cat(rows, dim=0).to(self.scale.dtype) * self.scale
        return out.reshape(*ids.shape, -1)


class LazyLayer(torch.nn.Module):
    """A decoder layer built when the pass reaches it, its weights from the checkpoint, freed after."""

    def __init__(self, cfg, index, ck, dtype, keep_f32):
        super().__init__()
        self.cfg, self.index, self.ck, self.dtype, self.keep_f32 = cfg, index, ck, dtype, keep_f32
        self.inputs = []   # the residual entering the layer, per call

    def build(self):
        return build_layer(self.cfg, self.index, f"{PREFIX}layers.{self.index}.", self.ck, self.dtype, self.keep_f32)

    def forward(self, hidden_states, *args, **kwargs):
        self.inputs.append(hidden_states.detach().to(torch.float32).clone())
        layer = self.build()
        with torch.no_grad():
            out = layer(hidden_states, *args, **kwargs)
        del layer
        gc.collect()
        return out


def build_layer(cfg, i, stem, ck, dt, keep_f32):
    """Qwen4MoeTextDecoderLayer(cfg, i) with its weights from <stem>*."""
    with torch.device("meta"):
        layer = ref.Qwen4MoeTextDecoderLayer(cfg, i)
    sd = {}
    for name, _ in list(layer.named_parameters()) + list(layer.named_buffers()):
        if "ngram_embedding" in name and "multipliers" not in name and "heads" not in name:
            continue
        if name == "mlp.experts.gate_up_proj":
            sd[name] = torch.stack([torch.cat([weight(ck, f"{stem}mlp.experts.{e}.gate_proj.weight", dt),
                                               weight(ck, f"{stem}mlp.experts.{e}.up_proj.weight", dt)], 0)
                                    for e in range(cfg.num_experts)])
            continue
        if name == "mlp.experts.down_proj":
            sd[name] = torch.stack([weight(ck, f"{stem}mlp.experts.{e}.down_proj.weight", dt)
                                    for e in range(cfg.num_experts)])
            continue
        full = stem + name
        if not ck.has(full) and ck.has(full + ".weight"):
            full += ".weight"
        t = ck.get(full)
        if t.dtype == torch.float8_e4m3fn:
            sd[name] = weight(ck, full, dt)
        elif t.dtype == torch.float32 and keep_f32:
            sd[name] = t
        elif t.is_floating_point():
            sd[name] = t.to(dt)
        else:
            sd[name] = t
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if "ngram_embedding.weight" not in m]
    assert not missing and not unexpected, (missing, unexpected)
    if layer.ple is not None:
        e = layer.ple.ple_embedding
        rows = (e.total_vocab_size + cfg.make_ngram_vocab_size_divisible_by - 1) \
            // cfg.make_ngram_vocab_size_divisible_by * cfg.make_ngram_vocab_size_divisible_by
        e.ngram_embedding = Fp8Rows(ck, i, cfg.split_ngram_parts, rows // cfg.split_ngram_parts, dt)
    return layer.eval()


def build_model(cfg, ck, dtype):
    """Qwen4MoeTextModel with lazy layers, and the output head."""
    with torch.device("meta"):
        model = ref.Qwen4MoeTextModel(cfg)
    model.embed_tokens = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size)
    model.embed_tokens.weight = torch.nn.Parameter(ck.get(PREFIX + "embed_tokens.weight").to(dtype), requires_grad=False)
    mixer = ref.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    mixer.load_state_dict({
        "hc_norm.weight": ck.get(PREFIX + "hyper_connection_mixer.hc_norm.weight").to(dtype),
        "input_mix_weight_down.weight": ck.get(PREFIX + "hyper_connection_mixer.input_mix_weight_down.weight").to(dtype),
        "input_mix_weight_up.weight": ck.get(PREFIX + "hyper_connection_mixer.input_mix_weight_up.weight").to(dtype),
    })
    model.hyper_connection_mixer = mixer.to(dtype)
    model.rotary_emb = ref.Qwen4MoeTextRotaryEmbedding(config=cfg)
    model.layers = torch.nn.ModuleList([LazyLayer(cfg, i, ck, dtype, keep_f32=True)
                                        for i in range(cfg.num_hidden_layers)])
    head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    head.weight = torch.nn.Parameter(ck.get("lm_head.weight").to(dtype), requires_grad=False)
    final_inputs = []
    model.hyper_connection_mixer.register_forward_pre_hook(
        lambda mod, args: final_inputs.append(args[0].detach().to(torch.float32).clone()))
    return model.eval(), head.eval(), final_inputs


def run(cfg, ck, dtype, prompt, decode_ids, steps):
    """The prompt in one call, then steps tokens one call each: decode_ids, or (None)
    the greedy choice of each call. Returns the logits [N, V] f32, the residual
    entering every layer [L][N, hc · H], the final mixer's input, the decode tokens."""
    model, head, final_inputs = build_model(cfg, ck, dtype)
    cache = transformers.DynamicCache(config=cfg)
    logits, ids, chosen = [], list(prompt), []
    for n in range(steps + 1):
        t0 = time.time()
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids]), cache=cache, use_cache=True)
            logits.append(head(out.last_hidden_state)[0].to(torch.float32))
        print(f"  {dtype}: call {n} ({len(ids)} tokens) {time.time() - t0:.1f} s", flush=True)
        if n == steps:
            break
        nxt = decode_ids[n] if decode_ids is not None else int(torch.argmax(logits[-1][-1]))
        chosen.append(nxt)
        ids = [nxt]
    residual = [torch.cat(layer.inputs, dim=1)[0] for layer in model.layers]
    final = torch.cat(final_inputs, dim=1)[0]
    return torch.cat(logits, dim=0), residual, final, chosen


def run_mtp(cfg, ck, dtype, tokens, final):
    """The reference's MTP head over positions 0 … N − 2: final [N, hc · H] (the
    main model's branches before its final mix), the tokens 1 … N − 1 at
    positions 1 … N − 1, one call. Returns the head's logits [N − 1, V] f32."""
    from transformers.modeling_layers import MtpLayerHC
    mcfg = cfg.get_mtp_config()
    mcfg._attn_implementation = "eager"
    with torch.device("meta"):
        mtp = MtpLayerHC(mcfg, ref.Qwen4MoeTextDecoderLayer, ref.Qwen4MoeTextRMSNorm,
                         mixer_cls=ref.Qwen4MoeTextGatedResidual, layer_idx=0)
    names = {"e_proj.": "mtp.fc_embedding.", "h_proj.": "mtp.fc_hidden.", "enorm.": "mtp.pre_fc_norm_embedding.",
             "hnorm.": "mtp.pre_fc_norm_hidden.", "hyper_connection_mixer.": "mtp.hyper_connection_mixer."}
    sd = {}
    for name, _ in mtp.named_parameters():
        if name.startswith("mtp_block."):
            continue
        k = next(k for k in names if name.startswith(k))
        sd[name] = ck.get(names[k] + name[len(k):]).to(dtype)
    mtp.load_state_dict(sd, strict=False, assign=True)
    mtp.mtp_block = build_layer(mcfg, 0, "mtp.layers.0.", ck, dtype, keep_f32=True)
    mtp = mtp.eval()
    embed = ck.get(PREFIX + "embed_tokens.weight").to(dtype)
    head = ck.get("lm_head.weight").to(dtype)
    n = len(tokens) - 1
    x = embed[torch.tensor(tokens[1:])][None]
    pos = torch.arange(1, n + 1)[None]
    rotary = ref.Qwen4MoeTextRotaryEmbedding(config=mcfg)
    cache = transformers.DynamicCache(config=mcfg)
    with torch.no_grad():
        mask = ref.create_compression_mask(config=mcfg, inputs_embeds=x, attention_mask=None, cache=cache)
        out = mtp(x, final[:n].to(dtype)[None], position_embeddings=rotary(x, pos), attention_mask=mask,
                  position_ids=pos, cache=cache)
        logits = (out[0] @ head.T).to(torch.float32)
    del mtp
    gc.collect()
    return logits


def kl(p_logits, q_logits):
    p = torch.log_softmax(p_logits.double(), -1)
    q = torch.log_softmax(q_logits.double(), -1)
    return (p.exp() * (p - q)).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out", default="tests/golden/data/qwen4-35b-a3b")
    ap.add_argument("--decode", type=int, default=DECODE_STEPS)
    ap.add_argument("--tokenizer", help="the checkpoint's tokenizer (default: <model_dir>/tokenizer-compat/tokenizer.json)")
    ap.add_argument("--ids", help="the prompt as comma-separated token ids, instead of the chat prompt")
    ap.add_argument("--no-mtp", action="store_true", help="skip the MTP head")
    args = ap.parse_args()
    with open(os.path.join(args.model_dir, "config.json")) as f:
        config = json.load(f)
    text = dict(config["text_config"])
    text.pop("model_type", None)
    cfg = Qwen4MoeTextConfig(**text)
    cfg._attn_implementation = "eager"
    ck = Checkpoint(args.model_dir)
    torch.set_num_threads(os.cpu_count())

    if args.ids:
        prompt = [int(t) for t in args.ids.split(",")]
    else:
        from tokenizers import Tokenizer
        path = args.tokenizer or os.path.join(args.model_dir, "tokenizer-compat", "tokenizer.json")
        prompt = Tokenizer.from_file(path).encode(PROMPT, add_special_tokens=False).ids
    print("bf16 run (greedy decode tokens)", flush=True)
    l16, r16, f16, decode = run(cfg, ck, torch.bfloat16, prompt, None, args.decode)
    print("f32 run (the same tokens)", flush=True)
    l32, r32, f32, _ = run(cfg, ck, torch.float32, prompt, decode, args.decode)
    mtp = not args.no_mtp and getattr(cfg, "num_mtp_layers", None) and ck.has("mtp.fc_embedding.weight")
    if mtp:
        print("MTP head, bf16 and f32", flush=True)
        m16 = run_mtp(cfg, ck, torch.bfloat16, prompt + decode, f16)
        m32 = run_mtp(cfg, ck, torch.float32, prompt + decode, f32)

    os.makedirs(args.out, exist_ok=True)
    rec = {"tokens": torch.tensor(prompt + decode, dtype=torch.int32),
           "calls": torch.tensor([len(prompt)] + [1] * len(decode), dtype=torch.int32),
           "logits": l16.contiguous(), "logits32": l32.contiguous(),
           "final": f16.to(torch.bfloat16).contiguous(), "final32": f32.contiguous()}
    for i in range(cfg.num_hidden_layers):
        rec[f"residual.{i}"] = r16[i].to(torch.bfloat16).contiguous()
        rec[f"residual32.{i}"] = r32[i].contiguous()
    if mtp:
        rec["mtp_logits"], rec["mtp_logits32"] = m16.contiguous(), m32.contiguous()
    save_file(rec, os.path.join(args.out, "golden.safetensors"))
    k = kl(l32, l16)
    manifest = {
        "model_dir": os.path.abspath(args.model_dir),
        "transformers": transformers.__version__, "transformers_commit": PINNED_COMMIT,
        "torch": torch.__version__, "prompt": prompt, "decode": decode,
        "kl_bf16_vs_f32": {"mean": float(k.mean()), "max": float(k.max())},
        "greedy_bf16": [int(t) for t in torch.argmax(l16, -1)], "greedy_f32": [int(t) for t in torch.argmax(l32, -1)],
    }
    if mtp:
        km = kl(m32, m16)
        manifest["mtp_kl_bf16_vs_f32"] = {"mean": float(km.mean()), "max": float(km.max())}
        manifest["mtp_greedy_f32"] = [int(t) for t in torch.argmax(m32, -1)]
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(manifest["kl_bf16_vs_f32"]))


if __name__ == "__main__":
    sys.exit(main())
