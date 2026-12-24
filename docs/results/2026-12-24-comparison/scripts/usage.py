# prompt tokens read, cached and generated, as Claude Code and Codex count them: usage.py <agents folder with the .jsonl>
import json,glob,sys
B=sys.argv[1]
for e in ("athanor-q4","strata-q4","llama-q4","vllm-q4","vllm-q4-codex","athanor-m5","strata-m5"):
    for h in ("claude","codex"):
        for r in "123":
            i=c=o=0
            for f in glob.glob(f"{B}/{e}/{r}/{h}-*.jsonl"):
                for l in open(f):
                    try: d=json.loads(l)
                    except ValueError: continue
                    u=d.get("usage")
                    if not u or d.get("type") not in ("result","turn.completed"): continue
                    if h=="codex": i+=u["input_tokens"]-u.get("cached_input_tokens",0); c+=u.get("cached_input_tokens",0)
                    else: i+=u.get("input_tokens",0)+u.get("cache_creation_input_tokens",0); c+=u.get("cache_read_input_tokens",0)
                    o+=u["output_tokens"]
            if i: print(f"{e} {h} round {r}: read {i}, cached {c}, out {o}")
