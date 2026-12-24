# sv.sh <label> <env assignments or -> [serve args]: Qwen4 on athanor's server, 3 repeated prompts x4
L=$1; E=$2; shift 2; [ "$E" = - ] && E=
cd ~/Desktop/github/projects/athanor; O=~/bench-final/gen/sv; mkdir -p $O
env $E ${BIN:-build/cuda/athanor} serve ${MODEL:-models/Qwen4-35B-A3B-FP8} --weights q8_0 --ctx 8192 --parallel 1 --port 8099 "$@" > $O/$L.log 2>&1 & SP=$!
until curl -sf -m 5 http://127.0.0.1:8099/v1/chat/completions -H 'content-type: application/json' -d '{"model":"default","messages":[{"role":"user","content":"Hi"}],"max_tokens":4}' > /dev/null 2>&1; do sleep 2; kill -0 $SP 2>/dev/null || { echo "$L died: $(tail -2 $O/$L.log)"; exit 1; }; done
[ -n "$HOOK" ] && eval "$HOOK"
python3 - "$L" <<'PY'
import os, statistics, sys
B = os.path.expanduser("~/bench-final")
ns = {}; exec(open(B + "/gen/genbench.py").read().split("ap = argparse")[0], ns)
P = ns["prompts"](open(B + "/corpus.md", encoding="utf-8").read(), open(B + "/gen/code.c", encoding="utf-8").read())
o = []
for i in (0, 1, 2):
    v = [ns["ask"]("http://127.0.0.1:8099", P[i][1], 256)["tps"] for _ in range(5)][1:]
    o.append(f"{P[i][0]} {statistics.median(v):.1f} [{min(v):.1f}-{max(v):.1f}]")
print(sys.argv[1], "|", "  ".join(o), flush=True)
PY
kill -INT $SP; wait $SP 2>/dev/null; grep -o "[0-9]* of [0-9]* experts per layer" $O/$L.log | head -1
sleep 3
