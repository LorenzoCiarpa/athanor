"""ollama: ppN and tgN@dD through /api/generate, raw prompts of exact length.

A prompt is "R<k>:" plus " hello" repeated, k a counter unique over the
whole run, so the prompt cache of ollama's llama-server never reuses a
previous prompt (Qwen splits digits: the prefix is 2 + len(str(k)) tokens).
ppN:    prompt_eval_count / prompt_eval_duration with num_predict 1.
tgN@dD: eval_count / eval_duration after a prompt of D tokens (D >= 4).
One JSON line per test.
"""
import json, statistics, sys, urllib.request

HOST = "http://127.0.0.1:11435"
k = 0


def gen(model, n_prompt, n_predict, opts):
    global k
    k += 1
    pre = f"R{k}:"
    n_pre = 2 + len(str(k))
    prompt = pre + " hello" * (n_prompt - n_pre)
    body = {"model": model, "prompt": prompt, "raw": True, "stream": False,
            "options": dict(opts, num_predict=n_predict, temperature=0)}
    req = urllib.request.Request(HOST + "/api/generate", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    if d.get("prompt_eval_count") != n_prompt:
        raise SystemExit(f"prompt of {d.get('prompt_eval_count')} tokens, wanted {n_prompt}")
    return d


def main():
    model = sys.argv[1]
    prompts = [int(x) for x in sys.argv[2].split(",") if x]
    depths = [int(x) for x in sys.argv[3].split(",") if x]
    n_gen, reps, warmup = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    ctx = max([p + 8 for p in prompts] + [d + n_gen + 8 for d in depths])
    opts = {"num_ctx": ctx, "num_thread": int(sys.argv[7]) if len(sys.argv) > 7 else 8}

    def report(name, v, extra=None):
        s = sorted(v)
        out = {"test": name, "tokens_per_s": {"median": statistics.median(v), "min": s[0], "max": s[-1], "runs": v}}
        if extra:
            out.update(extra)
        print(json.dumps(out), flush=True)

    gen(model, 16, 1, opts)   # load the model with this num_ctx
    for p in prompts:
        v = []
        for i in range(warmup + reps):
            d = gen(model, p, 1, opts)
            if i >= warmup:
                v.append(d["prompt_eval_count"] / (d["prompt_eval_duration"] / 1e9))
        report(f"pp{p}", v)
    for dep in depths:
        v, counts = [], []
        for i in range(warmup + reps):
            d = gen(model, dep, n_gen, opts)
            if i >= warmup:
                v.append(d["eval_count"] / (d["eval_duration"] / 1e9))
                counts.append(d["eval_count"])
        report(f"tg{n_gen}@d{dep}", v, {"eval_count": counts})


if __name__ == "__main__":
    main()
