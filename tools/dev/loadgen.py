#!/usr/bin/env python3
"""loadgen.py: several users at once against an OpenAI-compatible server.

Development only (step 20). Each of --users threads sends --requests
streamed chat completions one after the other, each with a prompt of its
own (a different slice of --corpus, so that no two share a prefix), and
records when the first token came, when each later one came, and how many
there were (the usage the server reports, else the content chunks).

  tools/dev/loadgen.py --url http://127.0.0.1:8080 --users 4 --requests 2 \
      --prompt-tokens 1024 --max-tokens 256 --corpus docs/STATUS.md

The same --seed gives the same prompts: runs against one server that has a
prompt cache need a seed each, and servers compared need the same seeds.

Prints one line per request and the totals: output tokens over the wall
time (the server's throughput), median time to first token, median time
between tokens, and each user's decode speed. --json writes them too.
Standard library only; works against athanor serve and llama-server.
"""
import argparse
import http.client
import json
import statistics
import sys
import threading
import time
import urllib.parse


def prompt_for(corpus, seed, user, req, chars):
    start = ((user * 7919 + req * 104729 + seed * 15485863) * 61) % max(1, len(corpus) - chars)
    text = corpus[start:start + chars]
    name = f"{seed}.{user}.{req}" if seed else f"{user}.{req}"
    return (f"Request {name}. Read the text below and then write a long, detailed essay "
            f"about it, section by section.\n\n{text}")


def one_request(o, corpus, user, req, out):
    u = urllib.parse.urlparse(o.url)
    body = {
        "model": o.model,
        "messages": [{"role": "user", "content": prompt_for(corpus, o.seed, user, req, o.prompt_tokens * 4)}],
        "max_tokens": o.max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if o.no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
        body["reasoning_effort"] = "none"
    if o.ignore_eos:
        body["ignore_eos"] = True
    t0 = time.monotonic()
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        out.append({"user": user, "req": req, "error": f"HTTP {resp.status}: {resp.read()[:200]!r}"})
        return
    times, usage, prompt_tokens = [], None, None
    buf = b""
    while True:
        chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(4096)
        if not chunk:
            break
        buf += chunk
        while b"\n\n" in buf:
            ev, buf = buf.split(b"\n\n", 1)
            for line in ev.split(b"\n"):
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    continue
                try:
                    j = json.loads(data)
                except ValueError:
                    continue
                if j.get("usage"):
                    usage = j["usage"].get("completion_tokens")
                    prompt_tokens = j["usage"].get("prompt_tokens")
                for c in j.get("choices") or []:
                    d = c.get("delta") or {}
                    if d.get("content") or d.get("reasoning_content"):
                        times.append(time.monotonic())
    conn.close()
    t1 = time.monotonic()
    n = usage if usage else len(times)
    rec = {"user": user, "req": req, "start": t0, "end": t1, "tokens": n, "prompt_tokens": prompt_tokens,
           "ttft": (times[0] - t0) if times else None,
           "decode_tps": (n - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else None,
           "itl": [b - a for a, b in zip(times, times[1:])]}
    out.append(rec)


def user_loop(o, corpus, user, out):
    for r in range(o.requests):
        try:
            one_request(o, corpus, user, r, out)
        except Exception as e:  # noqa: BLE001 (a dev tool: report and go on)
            out.append({"user": user, "req": r, "error": repr(e)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="default")
    ap.add_argument("--users", type=int, default=1)
    ap.add_argument("--requests", type=int, default=1, help="requests per user, one after the other")
    ap.add_argument("--prompt-tokens", type=int, default=512, help="about this many tokens of corpus per prompt")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--corpus", required=True, help="a text file the prompts are cut from")
    ap.add_argument("--seed", type=int, default=0,
                    help="other prompts: a server that has seen a seed answers it from its prompt cache")
    ap.add_argument("--no-think", action="store_true", help="ask the server not to think")
    ap.add_argument("--ignore-eos", action="store_true", help="llama-server: generate max-tokens always")
    ap.add_argument("--json", help="write the records and totals here")
    o = ap.parse_args()
    corpus = open(o.corpus, encoding="utf-8", errors="replace").read()
    out = []
    threads = [threading.Thread(target=user_loop, args=(o, corpus, u, out)) for u in range(o.users)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0
    ok = [r for r in out if "error" not in r]
    for r in sorted(out, key=lambda r: (r["user"], r["req"])):
        if "error" in r:
            print(f"user {r['user']} req {r['req']}: {r['error']}")
        else:
            print(f"user {r['user']} req {r['req']}: prompt {r['prompt_tokens']} tokens, {r['tokens']} out, "
                  f"TTFT {r['ttft']:.2f} s, decode {r['decode_tps'] or 0:.1f} tok/s, "
                  f"{r['end'] - r['start']:.1f} s in all")
    toks = sum(r["tokens"] for r in ok)
    itl = [x for r in ok for x in r["itl"]]
    tot = {"users": o.users, "requests": len(out), "errors": len(out) - len(ok), "wall_s": wall,
           "output_tokens": toks, "throughput_tps": toks / wall if wall > 0 else 0,
           "ttft_median_s": statistics.median([r["ttft"] for r in ok if r["ttft"] is not None]) if ok else None,
           "itl_median_ms": statistics.median(itl) * 1e3 if itl else None,
           "decode_tps_median": statistics.median([r["decode_tps"] for r in ok if r["decode_tps"]]) if ok else None}
    print(f"{o.users} users: {toks} tokens in {wall:.1f} s = {tot['throughput_tps']:.1f} tok/s; "
          f"TTFT median {tot['ttft_median_s'] or 0:.2f} s; between tokens median {tot['itl_median_ms'] or 0:.1f} ms; "
          f"a user's decode median {tot['decode_tps_median'] or 0:.1f} tok/s; errors {tot['errors']}")
    if o.json:
        with open(o.json, "w") as f:
            json.dump({"totals": tot, "records": [{k: v for k, v in r.items() if k != "itl"} for r in out]}, f, indent=1)
    return 1 if tot["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
