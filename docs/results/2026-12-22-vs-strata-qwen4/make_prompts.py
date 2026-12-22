"""The prompts of the report: chat-formatted, thinking off, Qwen4's tokenizer (tokenizer-compat)."""
import pathlib, sys
from transformers import AutoTokenizer

repo = pathlib.Path(sys.argv[1])
model = repo / "models/Qwen4-35B-A3B-FP8/tokenizer-compat"
out = pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained(model)


def ids_for(text):
    msgs = [{"role": "user", "content": text}]
    r = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    return list(r["input_ids"]) if hasattr(r, "keys") else list(r)


short = ids_for("How does a hash table find a value? Answer in a few sentences.")
corpus = "\n\n".join((repo / p).read_text() for p in ("docs/ARCHITECTURE.md", "docs/PLAN.md", "docs/STATUS.md"))
body = tok(corpus, add_special_tokens=False)["input_ids"]
ask = "\n\nSummarize the text above in three sentences."


def padded(n):
    lo, hi = 0, len(body)
    while lo < hi:   # the longest prefix of the text whose prompt fits n tokens
        mid = (lo + hi + 1) // 2
        if len(ids_for(tok.decode(body[:mid]) + ask)) <= n:
            lo = mid
        else:
            hi = mid - 1
    ids = ids_for(tok.decode(body[:lo]) + ask)
    return ids


for name, ids in (("short", short), ("4096", padded(4096)), ("16384", padded(16384))):
    (out / f"prompt-{name}.ids").write_text(",".join(map(str, ids)) + "\n")
    print(name, len(ids), ids[:12], tok.decode(ids[-12:]))
