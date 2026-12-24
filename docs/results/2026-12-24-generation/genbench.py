#!/usr/bin/env python3
"""genbench.py: decode speed only, one user, against an OpenAI-compatible server.

One greedy request at a time, thinking off, 256 tokens out. Decode speed is
(tokens - 1) / (last content chunk - first content chunk): the prompt is
left out. Two conditions:
  new     12 prompts the server has not seen (4 prose, 4 code, 4 short questions)
  repeat  3 of them (one of each kind), sent again 6 times in a row, the first left out:
          the expert caches have settled on the very text being generated
The same prompts in the same order for every engine.
"""
import argparse, http.client, json, statistics, time, urllib.parse

Q = ["Explain in detail how a modern CPU executes a program, from fetching an instruction to retiring it, with examples.",
     "Write a long story about a lighthouse keeper who finds a message in a bottle, with dialogue.",
     "Write a complete Python module that implements an LRU cache with expiry, with docstrings and unit tests.",
     "Explain how public-key cryptography works, step by step, and compare RSA with elliptic curves in detail."]


def prompts(prose, code):
    out = []
    n = 4400
    for i in range(4):
        s = 20000 + i * 61000
        out.append(("prose", "Read the text below and then write a long, detailed essay about it, section by section.\n\n"
                    + prose[s:s + n]))
        s = 3000 + i * 23000
        out.append(("code", "Below is part of a C source file. Rewrite it as Python 3 with NumPy, keeping the names, and "
                    "output only the code.\n\n```c\n" + code[s:s + n] + "\n```"))
        out.append(("question", Q[i]))
    return out


def ask(url, text, max_tokens):
    u = urllib.parse.urlparse(url)
    body = {"model": "default", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}
    t0 = time.monotonic()
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:200]!r}")
    times, usage, ptok, txt, buf = [], None, None, "", b""
    while True:
        chunk = r.read1(65536)
        if not chunk:
            break
        now = time.monotonic()
        buf += chunk
        while b"\n\n" in buf:
            ev, buf = buf.split(b"\n\n", 1)
            for line in ev.split(b"\n"):
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                j = json.loads(line[5:])
                if j.get("usage"):
                    usage, ptok = j["usage"].get("completion_tokens"), j["usage"].get("prompt_tokens")
                for ch in j.get("choices") or []:
                    d = ch.get("delta") or {}
                    s = (d.get("content") or "") + (d.get("reasoning_content") or "")
                    if s:
                        times.append(now)
                        txt += s
    c.close()
    n = usage or len(times)
    return {"prompt_tokens": ptok, "tokens": n, "ttft": times[0] - t0,
            "tps": (n - 1) / (times[-1] - times[0]), "text": txt}


ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--prose", required=True)
ap.add_argument("--code", required=True)
ap.add_argument("--json", required=True)
ap.add_argument("--max-tokens", type=int, default=256)
o = ap.parse_args()
P = prompts(open(o.prose, encoding="utf-8").read(), open(o.code, encoding="utf-8").read())
ask(o.url, "Write a long poem about the sea, the wind and the stars.", 128)   # warm-up
rec = []
for i, (k, t) in enumerate(P):
    r = ask(o.url, t, o.max_tokens)
    rec.append({"cond": "new", "kind": k, "i": i, **r})
for i in (0, 1, 2):
    for rep in range(6):
        r = ask(o.url, P[i][1], o.max_tokens)
        rec.append({"cond": "repeat" if rep else "repeat-first", "kind": P[i][0], "i": i, "rep": rep, **r})
json.dump(rec, open(o.json, "w"), indent=1)
for cond in ("new", "repeat"):
    for k in ("all", "prose", "code", "question"):
        v = [r["tps"] for r in rec if r["cond"] == cond and (k == "all" or r["kind"] == k) and r["tokens"] >= 100]
        if v:
            print(f"{cond:7s} {k:9s} median {statistics.median(v):6.1f} [{min(v):.1f}-{max(v):.1f}] tok/s, n={len(v)}")
print("tokens per request:", [r["tokens"] for r in rec if r["cond"] == "new"])
