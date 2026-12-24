# abl.sh: Strata on Qwen4 without MTP, one thing off at a time (genbench: the same prompts as the report)
cd ~/bench-final/gen; S=~/opt/strata-q4
run() { L=$1; ENVJ=$2; EXTRA=$3; OUT=~/bench-final/gen/abl/$L; mkdir -p $OUT
python3 - "$OUT" "$ENVJ" "$EXTRA" <<'PY'
import json, os, sys
out, env, extra = sys.argv[1:]
c = json.loads(open(os.path.expanduser("~/opt/strata-q4/serve-q4.json")).read().replace("CTX", "8192").replace("PAR", "1"))
a = c["args"]
for f in ("--mtp", "--spec", "--spec-min-p"):
    i = a.index(f); del a[i:i+2]
c["args"] = a + ["--spec", "2"] + extra.split(); c["env"] = json.loads(env); c["log"] = out + "/engine.log"
json.dump(c, open(out + "/strata.json", "w"), indent=1)
PY
( cd ~/opt/strata-main/terminal; exec ~/opt/strata/terminal/.venv/bin/python -m serve.server --engine strata --config $OUT/strata.json --port 8099 ) > $OUT/server.log 2>&1 & SP=$!
until curl -sf -m 5 http://127.0.0.1:8099/v1/chat/completions -H 'content-type: application/json' -d '{"model":"default","messages":[{"role":"user","content":"Hi"}],"max_tokens":4}' > /dev/null 2>&1; do sleep 2; kill -0 $SP 2>/dev/null || { echo "$L died"; tail -3 $OUT/server.log; return; }; done
python3 genbench.py --url http://127.0.0.1:8099 --prose ~/bench-final/corpus.md --code code.c --json $OUT/run.json > $OUT/summary.txt
kill -INT $SP; for i in $(seq 20); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -0 $SP 2>/dev/null && { pkill -KILL -P $SP; kill -KILL $SP; }
echo "$L | $(grep -E '(new|repeat) +all' $OUT/summary.txt | sed 's/  */ /g' | tr '\n' '|') $(python3 - $OUT/engine.log <<'PY'
import re, sys, statistics as st
h = [8*(1-float(a)/100)*(1-float(b)/100) for a, b in re.findall(r"hit rate: ([\d.]+)%.*?\(([\d.]+)% of all", open(sys.argv[1]).read())]
print("CPU experts per layer: new %.2f, repeated %.2f" % (st.median(h[2:14]), st.median(h[14:])))
PY
)"; sleep 4; }
run base '{}' ""
run noadapt '{"STRATA_ADAPT_FETCH":"0"}' "--adapt-swaps 0"
run nofetch '{"STRATA_ADAPT_FETCH":"0"}' ""
run nopcie '{"STRATA_ADAPT_FETCH":"0"}' "--pcie-frac 0"
run noside '{"STRATA_SIDE_MIXER":"0"}' ""
run sharedlate '{}' "--shared-late"
run perf0 '{"STRATA_SM120_PERF":"0"}' ""
echo ABLDONE
