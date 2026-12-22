#!/usr/bin/env python3
"""dump_mistral5.py: forward records of Mistral 5 Nano, and a tiny model like it. Development only.

The reference (Mistral's fork of vLLM) needs a GPU larger than ours and
kernels that are not published as source, so this is the model of
docs/contract/mistral5-nano.md written again in torch, from the contract and
not from athanor's C: one block at a time, every weight read from the mapped
shards when it is needed and dropped (the checkpoint does not fit in memory).

Every prompt runs three times, sharing the decoded weights:

  - f32: every op in fp32; the quantizations the model was trained with
    (MXFP8 weights, e4m3 activations, FP8 KV cache and indexer) stay;
  - bf16: the same, the output of every op rounded to bf16, as the reference
    serves it. Its KL against f32 is the scale of the KL gate;
  - noq: f32 without the quantization of activations. Only its KL is kept:
    what a kernel that skipped it would cost.

The mean negative log-likelihood of each prompt is printed: a model read
wrongly does not predict prose.

    tests/golden/.venv/bin/python -I tests/golden/dump_mistral5.py models/Mistral5-Nano-95B-A7B
    tests/golden/.venv/bin/python -I tests/golden/dump_mistral5.py --tiny

write tests/golden/data/mistral5-nano/{golden.safetensors,manifest.json} and
tests/golden/data/tiny-mistral5/{model/,golden.safetensors,manifest.json}.
Per prompt <p>: <p>.tokens, <p>.calls (the sizes of the calls: the prompt,
then one token at a time), <p>.logits (the bf16 run, kept in f32), <p>.logits32 [T, vocab]; for
the prompt named by `residual` in the manifest also <p>.residual32
[blocks + 1, T, 3 hidden], the streams entering every block and the readout;
<p>.draft, <p>.draft32 [T - 1, vocab]: the MTP head's logits from row t of the
main model and token t + 1.
"""

import argparse
import json
import math
import os
import platform
import sys
import time

import numpy as np
import torch
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
DTYPES = {"BF16": (np.uint16, 2), "F32": (np.float32, 4), "U8": (np.uint8, 1)}

# Token ids by mistral_common 1.13.1.
PROMPTS = {
    # "The athanor was the alchemist's furnace: a tower of brick or clay that kept a slow, even heat for
    # weeks, so that a long work could go on without the fire ever going out. Its name comes from the
    # Arabic al-tannur, an oven."
    "prose": [1, 2599, 36507, 1271, 1270, 2117, 1327, 1456, 52192, 1422, 2083, 126132, 1058, 1263, 64081, 1398, 87193,
              1717, 79371, 1721, 36776, 1263, 19567, 1044, 5222, 20393, 1476, 24024, 1044, 1761, 1721, 1263, 3779,
              3297, 5162, 2473, 1517, 6702, 1327, 13219, 17799, 10468, 2375, 1046, 26004, 2715, 17907, 1848, 1327,
              93975, 1456, 3772, 1969, 1319, 1044, 1351, 67443, 1046],
    # settings (effort low), "What is the capital of France?", "The capital of France is Paris."
    "chat": [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 14603, 1460, 1327, 9056,
             1398, 10188, 1063, 4, 2599, 9056, 1398, 10188, 1460, 13125, 1046, 2],
    # the first lines of a binary search in Python
    "code": [1, 2884, 27825, 9105, 3978, 1115, 1044, 6672, 3620, 1284, 2254, 1044, 8892, 1354, 1032, 1048, 1044, 8787,
             3978, 1115, 1041, 1389, 1032, 1049, 1010, 1284, 4770, 2254, 9076, 8892, 1708, 1358, 15286],
}
DECODE = 4                # the last tokens of every prompt go one per call
RESIDUAL = "chat"


# ---- the checkpoint ------------------------------------------------------------------

class Ckpt:
    """The tensors of a folder of safetensors files, mapped, by name."""

    def __init__(self, path):
        self.t = {}
        for f in sorted(os.listdir(path)):
            if not f.endswith(".safetensors"):
                continue
            mm = np.memmap(os.path.join(path, f), dtype=np.uint8, mode="r")
            n = int(mm[:8].view(np.uint64)[0])
            for name, e in json.loads(bytes(mm[8:8 + n])).items():
                if name != "__metadata__":
                    self.t[name] = (mm, 8 + n + e["data_offsets"][0], e["dtype"], e["shape"])

    def raw(self, name):
        mm, off, dt, shape = self.t[name]
        ty, size = DTYPES[dt]
        return np.frombuffer(mm, np.uint8, math.prod(shape) * size, off).copy().view(ty).reshape(shape)

    def get(self, name):
        """A BF16 or F32 tensor, in fp32."""
        a = self.raw(name)
        if a.dtype == np.uint16:
            a = (a.astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(a)


# ---- number formats --------------------------------------------------------------------

def bf16(x):
    return x.to(torch.bfloat16).float()


def e4m3(x):
    """The nearest e4m3 value (ties to even) of |x| <= 448."""
    _, e = torch.frexp(x)                               # |x| = m 2^e, m in [1/2, 1)
    step = torch.ldexp(torch.ones_like(x), torch.clamp(e - 1, min=-6) - 3)
    return torch.round(x / step) * step


def scales(x, n):
    """2^ceil(log2(max |x| / 448)) of every n values of the last dimension, 0 for zeros."""
    a = x.unflatten(-1, (-1, n)).abs().amax(-1).double() / 448.0
    m, e = torch.frexp(a)
    e = torch.where(m == 0.5, e - 1, e)
    return torch.where(a > 0, torch.ldexp(torch.ones_like(a), e), 0.0).float()


def quant(x, n, s=None):
    """x through e4m3 with a scale per n values of the last dimension."""
    s = scales(x, n) if s is None else s
    y = x.unflatten(-1, (-1, n))
    s = s.unsqueeze(-1)
    q = e4m3(torch.clamp(torch.where(s > 0, y / torch.where(s > 0, s, 1.0), 0.0), -448.0, 448.0))
    return (q * s).flatten(-2)


FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def fp4(ck, stem):
    b = torch.from_numpy(ck.raw(stem + ".weight")).long()
    e = torch.from_numpy(ck.raw(stem + ".weight_scale")).int() - 127
    v = torch.stack([FP4[b & 15], FP4[b >> 4]], -1).flatten(-2)
    return (v.unflatten(-1, (-1, 32)) * torch.ldexp(torch.ones(e.shape), e).unsqueeze(-1)).flatten(-2)


# ---- the model ---------------------------------------------------------------------------

class Run:
    """One of the three arithmetics: r rounds an op's output, q quantizes activations."""

    def __init__(self, name):
        self.name = name
        self.r = bf16 if name == "bf16" else (lambda x: x)
        self.q = (lambda x: x) if name == "noq" else (lambda x: quant(x, 32))


class Model:
    def __init__(self, path):
        with open(os.path.join(path, "params.json")) as f:
            self.p = json.load(f)
        self.ck = Ckpt(path)
        p = self.p
        self.eps, self.clamp = p["norm_eps"], p["squared_relu_tanh_clamp_scale"]
        self.forget = p["residual"]["wide_residual"]["retention"]["max_forget"]
        self.blocks = []
        s = p["hybrid_layer_pattern"]
        for i, ch in enumerate(s):
            if ch in "M*":
                self.blocks.append((i, ch, s[i + 1] if i + 1 < len(s) and s[i + 1] in "E-" else None))

    def fp8(self, stem):
        """A weight that runs in MXFP8, on its stored scales."""
        return quant(self.ck.get(stem + ".weight"), 32, self.ck.get(stem + ".qscale_weight"))

    def norm(self, R, x, w):
        return R.r(x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps) * w)

    def act(self, R, x):
        return R.r(torch.clamp(self.clamp * torch.tanh(x / self.clamp), min=0.0) ** 2)

    # The wide residual: x [T, 3, hidden]
    def read(self, R, l, x):
        return R.r((R.r(torch.sigmoid(l))[None, :, None] * x).sum(1))

    def write(self, R, stem, x, u):
        w = 2.0 * torch.sigmoid(self.ck.get(stem + ".writer.write_logit"))
        k = 1.0 - self.forget * torch.sigmoid(-self.ck.get(stem + ".writer.discount.retention_logit"))
        return R.r(w[None, :, None] * u[:, None, :] + k[None, :, None] * x)

    # Every mixer and FFN takes the list of (Run, [T, hidden]) of a prompt set and gives its outputs.
    def gdp(self, at, xs):
        g, ck, pre = self.p["gdp"], self.ck, f"layers.{at}.attention."
        H, dk, dv, J = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
        W = {n: ck.get(pre + n + ".weight") for n in ("wq", "wk", "wv", "wo_gate", "wo", "w_decay", "w_beta",
                                                      "q_conv1d", "k_conv1d", "v_conv1d", "o_norm")}
        A, dt = ck.get(pre + "decay.A_log"), ck.get(pre + "decay.dt_bias")
        out = []
        for R, x in xs:
            T = x.shape[0]

            def conv(y, w):
                n = w.shape[1]
                y = torch.cat([torch.zeros(n - 1, y.shape[1]), y])
                c = R.r(sum(y[i:i + T] * w[:, i] for i in range(n)))
                return R.r(torch.nn.functional.silu(c))

            q = conv(R.r(x @ W["wq"].T), W["q_conv1d"]).view(T, H, dk)
            k = conv(R.r(x @ W["wk"].T), W["k_conv1d"]).view(T, H, J, dk)
            v = conv(R.r(x @ W["wv"].T), W["v_conv1d"]).view(T, H, J, dv)
            gd = torch.exp(-torch.exp(A) * torch.nn.functional.softplus(R.r(x @ W["w_decay"].T) + dt))
            beta = torch.sigmoid(R.r(x @ W["w_beta"].T)).view(T, H, J)
            q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
            k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            S, o = torch.zeros(H, dv, dk), []
            for t in range(T):
                S = gd[t][:, None, None] * S
                for j in range(J):
                    d = beta[t, :, j, None] * (v[t, :, j] - torch.einsum("hvk,hk->hv", S, k[t, :, j]))
                    S = S + d[:, :, None] * k[t, :, j, None, :]
                o.append(torch.einsum("hvk,hk->hv", S, q[t]) / math.sqrt(dk))
            o = R.r(torch.stack(o))
            z = R.r(o.flatten(1) * torch.nn.functional.silu(R.r(x @ W["wo_gate"].T)))
            z = self.norm(R, z.view(T, H, dv), W["o_norm"].view(H, dv)).flatten(1)
            out.append(R.r(z @ W["wo"].T))
        return out

    def attention(self, layer, xs, d):
        """`layer` "layers.5.", d its dsa settings."""
        p, ck, pre = self.p, self.ck, layer + "attention."
        ix = pre + "indexer."
        nh, hd, ih, idim, topk = p["n_heads"], p["head_dim"], d["n_heads"], d["head_dim"], d["topk"]
        W = {n: self.fp8(pre + n) for n in ("wq", "wk", "wv", "wo", "indexer.wq_b")}
        ik, iw = ck.get(ix + "wk.weight"), ck.get(ix + "weights_proj.weight")
        nq = ck.get(ix + "q_input_norm.weight"), ck.get(ix + "q_input_norm.bias")
        nk = ck.get(ix + "k_norm.weight"), ck.get(ix + "k_norm.bias")

        def layernorm(R, x, w, b):
            m = x.mean(-1, keepdim=True)
            var = ((x - m) ** 2).mean(-1, keepdim=True)
            return R.r((x - m) * torch.rsqrt(var + d["norm_eps"]) * w + b)

        out = []
        for R, x in xs:
            T = x.shape[0]
            xq = R.q(x)
            q = R.r(xq @ W["wq"].T).view(T, nh, hd)
            k, v = R.r(xq @ W["wk"].T), R.r(xq @ W["wv"].T)
            if d["fp8_kv_cache"]:
                k, v = quant(k, 128), quant(v, 128)
            qi = quant(R.r(R.q(layernorm(R, x, *nq)) @ W["indexer.wq_b"].T).view(T, ih, idim), 128)
            ki = quant(layernorm(R, R.r(x @ ik.T), *nk), 128)
            wi = R.r(x @ iw.T)
            score = (wi[:, :, None] * torch.relu(torch.einsum("thd,sd->ths", qi, ki))).sum(1) / math.sqrt(idim * ih)
            o = torch.empty(T, nh, hd)
            for t in range(T):
                s = torch.arange(t + 1)
                if t + 1 > topk:                        # equal scores: the lower position first
                    s = torch.sort(score[t, :t + 1], descending=True, stable=True).indices[:topk].sort().values
                pr = torch.softmax((q[t] @ k[s].T) / math.sqrt(hd), -1)
                o[t] = pr @ v[s]
            o = R.r(o).flatten(1)
            out.append(R.r(R.q(o) @ W["wo"].T))
        return out

    def dense(self, stem, xs):
        w1, w2 = self.fp8(stem + ".w1"), self.fp8(stem + ".w2")
        return [R.r(R.q(self.act(R, R.r(R.q(x) @ w1.T))) @ w2.T) for R, x in xs]

    def moe(self, pre, xs):
        m, ck = self.p["moe"], self.ck
        gate, bias = ck.get(pre + "gate.weight"), ck.get(pre + "router_biases")
        down, up = ck.get(pre + "routed_expert_down_proj.weight"), ck.get(pre + "routed_expert_up_proj.weight")
        nw = ck.get(pre + "routed_expert_norm.weight")
        todo = []
        for R, c in xs:
            pr = torch.sigmoid(R.r(c @ gate.T))
            top = torch.sort(pr + bias, dim=-1, descending=True, stable=True).indices[:, :m["num_experts_per_tok"]]
            a = pr.gather(1, top)
            a = m["routed_scale"] * a / a.sum(-1, keepdim=True)
            z = R.q(R.r(c @ down.T))
            todo.append((R, top, a, z, torch.zeros_like(z)))
        for e in torch.cat([t[1].flatten() for t in todo]).unique().tolist():
            w1, w2 = fp4(ck, f"{pre}experts.{e}.w1"), fp4(ck, f"{pre}experts.{e}.w2")
            for R, top, a, z, y in todo:
                r, c = (top == e).nonzero(as_tuple=True)
                if len(r):
                    y[r] += a[r, c, None] * R.r(R.q(self.act(R, R.r(z[r] @ w1.T))) @ w2.T)
        return [R.r(self.norm(R, R.r(y), nw) @ up.T) for R, _, _, _, y in todo]

    def draft(self, seqs, H):
        """The MTP head once over every prompt: row t reads token t + 1 and the final norm's output at t, and
        guesses token t + 2. Logits [T - 1, vocab] of every (run, prompt)."""
        ck, pre = self.ck, "mtp_layers.0."
        emb, w = ck.get("tok_embeddings.weight"), self.fp8("mtp_linear")
        ne, nh, no = (ck.get(f"mtp_norm{s}.weight") for s in ("_e", "_h", ""))
        Rs = [R for R, _, _ in seqs]

        def norms(name, X):
            n = ck.get(pre + name + ".weight")
            return [(R, self.norm(R, x, n)) for R, x in zip(Rs, X)]

        X = [R.r(R.q(torch.cat([self.norm(R, emb[torch.tensor(ids[1:])], ne), self.norm(R, h[:-1], nh)], -1)) @ w.T)
             for (R, _, ids), h in zip(seqs, H)]
        del emb, w
        c = norms("shortcut_moe_pre_norm", X)
        X = [R.r(x + y) for R, x, y in zip(Rs, X, self.attention(pre, norms("attention_norm", X), self.p["mtp"]["dsa"]))]
        f = self.dense(pre + "shared_experts", norms("ffn_norm", X))
        X = [R.r(x + R.r(a + b)) for R, x, a, b in zip(Rs, X, f, self.moe(pre, c))]
        head = ck.get("output.weight").T
        return {(R.name, n): R.r(self.norm(R, x, no) @ head) for (R, n, _), x in zip(seqs, X)}

    def forward(self, prompts, runs, log):
        """Logits of every (run, prompt), the draft head's, and the streams of RESIDUAL in f32."""
        ck = self.ck
        emb = ck.get("tok_embeddings.weight")
        seqs = [(R, n, ids) for R in runs for n, ids in prompts.items()]
        X = [emb[torch.tensor(ids)][:, None, :].repeat(1, 3, 1) for _, _, ids in seqs]
        del emb
        res = []

        def keep():
            for (R, n, _), x in zip(seqs, X):
                if R.name == "f32" and n == RESIDUAL:
                    res.append(x.flatten(1).clone())

        for b, (at, mixer, ffn) in enumerate(self.blocks):
            t0 = time.time()
            keep()
            pre = f"layers.{at}."

            def reads(what, norm, X):
                l, w = ck.get(what + ".read_logit"), ck.get(norm + ".weight")
                return [(R, self.norm(R, self.read(R, l, x), w)) for (R, _, _), x in zip(seqs, X)]

            h = reads(pre + "attention_connection.reader", pre + "attention_norm", X)
            c = reads(pre + "shortcut_moe_reader", pre + "shortcut_moe_pre_norm", X) if ffn == "E" else None
            u = self.gdp(at, h) if mixer == "M" else self.attention(pre, h, self.p["dsa"])
            X = [self.write(R, pre + "attention_connection", x, y) for (R, _, _), x, y in zip(seqs, X, u)]
            if ffn:
                fp = pre if ffn == "E" else f"layers.{at + 1}."
                f = reads(fp + "ffn_connection.reader", fp + "ffn_norm", X)
                if ffn == "E":
                    u = [s + r for s, r in zip(self.dense(pre + "shared_experts", f), self.moe(pre, c))]
                else:
                    u = self.dense(fp + "ffn.ffn", f)
                X = [self.write(R, fp + "ffn_connection", x, y) for (R, _, _), x, y in zip(seqs, X, u)]
            log(f"block {b} ({mixer}{ffn or ''}) {time.time() - t0:.1f} s, rms {X[0].pow(2).mean().sqrt():.3f}")
        keep()
        l, w = ck.get("wide_residual_readout.read_logit"), ck.get("norm.weight")
        head = ck.get("output.weight").T
        H = [self.norm(R, self.read(R, l, x), w) for (R, _, _), x in zip(seqs, X)]
        logits = {(R.name, n): R.r(h @ head) for (R, n, _), h in zip(seqs, H)}
        del head
        return logits, self.draft(seqs, H), torch.stack(res)


# ---- the tiny model ----------------------------------------------------------------------

TINY = {"dim": 64, "hidden_dim": 128, "n_heads": 2, "vocab_size": 256, "hybrid_layer_pattern": "M-M*EMEM*EM-"}
TINY_MOE = {"num_experts": 16, "num_experts_per_tok": 3, "expert_hidden_dim": 64, "expert_latent_dim": 32}
TINY_GDP = {"n_qk_heads": 4, "n_v_heads": 4, "qk_head_dim": 32, "v_head_dim": 16}


WRITE = -3.0


def tiny_params(full):
    p = json.loads(json.dumps(full))
    p.update(TINY)
    p["moe"].update(TINY_MOE)
    p["gdp"].update(TINY_GDP)
    pat = p["hybrid_layer_pattern"]
    p["n_layers"] = len(pat)
    p["mtp"]["dsa"].update(topk=8)
    p["dsa"].update(topk=8, sharing=",".join("full" if c == "*" else "off" for c in pat))
    return p


def tiny_model(p, path, seed):
    """Random weights in the layout of the published files (contract, Tensors)."""
    g = torch.Generator().manual_seed(seed)
    t = {}
    h, moe, gd, dsa = p["dim"], p["moe"], p["gdp"], p["dsa"]
    H, dk, dv, J = gd["n_qk_heads"], gd["qk_head_dim"], gd["v_head_dim"], gd["num_householder"]

    def mat(name, r, c, std=None):
        t[name + ".weight"] = (torch.randn(r, c, generator=g) * (std or 1.0 / math.sqrt(c))).to(torch.bfloat16)

    def fp8(name, r, c):
        mat(name, r, c)
        t[name + ".qscale_weight"] = scales(t[name + ".weight"].float(), 32)

    def fp4w(name, r, c, e):
        t[name + ".weight"] = torch.randint(0, 256, (r, c // 2), generator=g, dtype=torch.uint8)
        t[name + ".weight_scale"] = torch.randint(e - 1, e + 2, (r, c // 32), generator=g, dtype=torch.uint8)

    def ones(name, n):
        t[name] = (1.0 + 0.2 * torch.randn(n, generator=g)).to(torch.bfloat16)

    def vec(name, n, mean=0.0, std=1.0, dt=torch.bfloat16):
        t[name] = (mean + std * torch.randn(n, generator=g)).to(dt)

    def conn(name):
        vec(name + ".reader.read_logit", 3)
        vec(name + ".writer.write_logit", 3, WRITE, 0.5)       # small writes, as a trained model's
        vec(name + ".writer.discount.retention_logit", 3, 2.0)

    def attention(a):
        q = p["n_heads"] * p["head_dim"]
        fp8(a + "wq", q, h), fp8(a + "wk", p["head_dim"], h), fp8(a + "wv", p["head_dim"], h), fp8(a + "wo", h, q)
        a += "indexer."
        fp8(a + "wq_b", dsa["n_heads"] * dsa["head_dim"], h)
        mat(a + "wk", dsa["head_dim"], h), mat(a + "weights_proj", dsa["n_heads"], h)
        for n, s in (("q_input_norm", h), ("k_norm", dsa["head_dim"])):
            ones(a + n + ".weight", s), vec(a + n + ".bias", s, 0.0, 0.1)

    def experts(a):
        z, ie = moe["expert_latent_dim"], moe["expert_hidden_dim"]
        mat(a + "gate", moe["num_experts"], h)
        vec(a + "router_biases", moe["num_experts"], 0.0, 0.1, torch.float32)
        fp8(a + "shared_experts.w1", ie, h), fp8(a + "shared_experts.w2", h, ie)
        mat(a + "routed_expert_down_proj", z, h), mat(a + "routed_expert_up_proj", h, z)
        ones(a + "routed_expert_norm.weight", z)
        for e in range(moe["num_experts"]):
            fp4w(f"{a}experts.{e}.w1", ie, z, 123), fp4w(f"{a}experts.{e}.w2", z, ie, 122)

    for i, ch in enumerate(p["hybrid_layer_pattern"]):
        a = f"layers.{i}."
        if ch in "M*":
            mixer = i
            conn(a + "attention_connection")
            ones(a + "attention_norm.weight", h)
        if ch == "M":
            a += "attention."
            for n, r in (("wq", H * dk), ("wk", J * H * dk), ("wv", J * H * dv), ("wo_gate", H * dv), ("w_decay", H),
                         ("w_beta", J * H)):
                mat(a + n, r, h)
            mat(a + "wo", h, H * dv)
            for n, r in (("q_conv1d", H * dk), ("k_conv1d", J * H * dk), ("v_conv1d", J * H * dv)):
                mat(a + n, r, gd["conv_kernel_size"])
            vec(a + "decay.A_log", H, -1.0)
            vec(a + "decay.dt_bias", H, -1.0)
            ones(a + "o_norm.weight", H * dv)
        elif ch == "*":
            attention(a + "attention.")
        elif ch == "-":
            conn(a + "ffn_connection"), ones(a + "ffn_norm.weight", h)
            fp8(a + "ffn.ffn.w1", p["hidden_dim"], h), fp8(a + "ffn.ffn.w2", h, p["hidden_dim"])
        else:
            a = f"layers.{mixer}."
            conn(a + "ffn_connection"), ones(a + "ffn_norm.weight", h)
            vec(a + "shortcut_moe_reader.read_logit", 3), ones(a + "shortcut_moe_pre_norm.weight", h)
            experts(a)
    mat("tok_embeddings", p["vocab_size"], h, 1.0), mat("output", p["vocab_size"], h, 2.0 / math.sqrt(h))
    ones("norm.weight", h), vec("wide_residual_readout.read_logit", 3)
    fp8("mtp_linear", h, 2 * h)
    for n in ("mtp_norm", "mtp_norm_e", "mtp_norm_h", "mtp_layers.0.attention_norm", "mtp_layers.0.ffn_norm",
              "mtp_layers.0.shortcut_moe_pre_norm"):
        ones(n + ".weight", h)
    attention("mtp_layers.0.attention."), experts("mtp_layers.0.")
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "params.json"), "w") as f:
        json.dump(p, f, indent=1)
    save_file(t, os.path.join(path, "consolidated.safetensors"))


# ---- entry point ---------------------------------------------------------------------------

def kl(p, q):
    p, q = torch.log_softmax(p.double(), -1), torch.log_softmax(q.double(), -1)
    return (p.exp() * (p - q)).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=os.path.join(HERE, "../../models/Mistral5-Nano-95B-A7B"))
    ap.add_argument("--tiny", action="store_true", help="make the tiny model and its records")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    prompts, path, out = PROMPTS, a.model, os.path.join(HERE, "data", "mistral5-nano")
    if a.tiny:
        with open(os.path.join(a.model, "params.json")) as f:
            p = tiny_params(json.load(f))
        out = os.path.join(HERE, "data", "tiny-mistral5")
        path = os.path.join(out, "model")
        tiny_model(p, path, 19)
        g = torch.Generator().manual_seed(19)
        prompts = {n: torch.randint(0, p["vocab_size"], (T,), generator=g).tolist()
                   for n, T in (("prose", 100), ("chat", 24), ("code", 7))}
    m = Model(path)
    runs = [Run("f32"), Run("bf16"), Run("noq")]
    logits, drafts, res = m.forward(prompts, runs, (lambda s: None) if a.tiny else (lambda s: print(s, flush=True)))
    tensors, recs = {f"{RESIDUAL}.residual32": res}, []
    for n, ids in prompts.items():
        l32, l16, lnq = (logits[(r, n)] for r in ("f32", "bf16", "noq"))
        tensors[f"{n}.tokens"] = torch.tensor(ids, dtype=torch.int32)
        tensors[f"{n}.calls"] = torch.tensor([len(ids) - DECODE] + [1] * DECODE, dtype=torch.int32)
        tensors[f"{n}.logits"] = l16
        tensors[f"{n}.logits32"] = l32
        d32, d16 = drafts[("f32", n)], drafts[("bf16", n)]
        tensors[f"{n}.draft"], tensors[f"{n}.draft32"] = d16, d32
        kept = int((d32.argmax(-1) == l32[1:].argmax(-1)).sum())    # guesses that are the main model's choice
        nll = torch.nn.functional.cross_entropy(l32[:-1], torch.tensor(ids[1:])).item()
        k16, knq = kl(l32, l16), kl(l32, lnq)
        recs.append({"name": n, "drafts_kept": kept, "drafts": len(ids) - 1, "tokens": len(ids), "nll": nll, "kl_bf16_mean": k16.mean().item(),
                     "kl_bf16_max": k16.max().item(), "kl_noq_mean": knq.mean().item(),
                     "argmax_differs": int((l16.argmax(-1) != l32.argmax(-1)).sum())})
        print(f"dump_mistral5.py: {n}: {len(ids)} tokens, NLL {nll:.3f}; KL against f32: bf16 "
              f"{k16.mean().item():.3e}, without activation quantization {knq.mean().item():.3e}; "
              f"{kept} of {len(ids) - 1} drafts the model's choice")
    os.makedirs(out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(out, "golden.safetensors"))
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump({"format": 1, "about": "athanor: Mistral 5 forward records (tests/golden/dump_mistral5.py)",
                   "reference": {"contract": "docs/contract/mistral5-nano.md", "torch": torch.__version__,
                                 "python": platform.python_version()},
                   "residual": RESIDUAL, "forward": recs}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    sys.exit(main())
