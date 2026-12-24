# gen.sh <config>: start one server, run genbench.py, stop it.
C=$1; R=~/Desktop/github/projects/athanor; B=~/bench-final/gen; OUT=$B/$C; mkdir -p $OUT; cd $R
PORT=8099; URL=http://127.0.0.1:$PORT; Q4=models/Qwen4-35B-A3B-FP8; M5=models/Mistral5-Nano-95B-A7B
ath() { m=$1; shift; exec build/cuda/athanor serve $m --weights q8_0 --ctx 8192 --parallel 1 --port $PORT "$@"; }
str() { cd ~/opt/strata-main/terminal; exec ~/opt/strata/terminal/.venv/bin/python -m serve.server --engine strata --config $OUT/strata.json --port $PORT; }
cfg() { python3 - "$1" "$OUT/strata.json" "$OUT/engine.log" "$2" <<'PY'
import json, re, sys
src, dst, log, mode = sys.argv[1:]
c = json.loads(open(src).read().replace("CTX", "8192").replace("PAR", "1"))
a = c["args"]
def drop(flag):
    if flag in a:
        i = a.index(flag); del a[i:i + 2]
if mode.startswith("off"):
    for f in ("--mtp", "--spec", "--spec-min-p", "--mtp-dir", "--mtp-depth"): drop(f)
    if "--native" in a: a += ["--spec", "2"]
if "+" in mode: a += mode.split("+")[1].split("_")
c["log"] = log
json.dump(c, open(dst, "w"), indent=1)
PY
}
S=~/opt/strata-q4
start() { case $C in
  q4-ath-off) ath $Q4 ;;
  q4-ath-off-x*) ath $Q4 --experts ${C##*-x} ;;
  q4-strata-off) cfg $S/serve-q4.json off; str ;;
  q4-strata-mtp) cfg $S/serve-q4.json mtp; str ;;
  m5-ath-off) ath $M5 ;;
  m5-ath-mtp) ath $M5 --mtp ;;
  m5-ath-off-x*) ath $M5 --experts ${C##*-x} ;;
  m5-ath-mtp-x*) ath $M5 --mtp --experts ${C##*-x} ;;
  m5-strata-off) cfg $S/serve-m5.json off; str ;;
  m5-strata-mtp) cfg $S/serve-m5.json mtp; str ;;
  m5-strata-mtp-lookup) cfg $S/serve-m5.json mtp+--lookup_3; str ;;
  m5-strata-mtp-graph) cfg $S/serve-m5.json mtp+--cuda-graph_1; str ;;
  m5-strata-off-graph) cfg $S/serve-m5.json off+--cuda-graph_1; str ;;
esac; }
( start ) > $OUT/server.log 2>&1 & SP=$!
t0=$(date +%s)
until curl -sf -m 5 $URL/v1/chat/completions -H 'content-type: application/json' -d '{"model":"default","messages":[{"role":"user","content":"Hi"}],"max_tokens":4}' > $OUT/first.json 2>/dev/null; do
  sleep 2; kill -0 $SP 2>/dev/null || { echo "$C: server ended: $(tail -3 $OUT/server.log | cut -c1-300)"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 400 ] && { echo "$C: not ready"; pkill -KILL -P $SP; kill -KILL $SP; exit 1; }
done
echo "== $C ready after $(( $(date +%s) - t0 )) s"
python3 $B/genbench.py --url $URL --prose ~/bench-final/corpus.md --code $B/code.c --json $OUT/run.json 2>&1 | tee $OUT/summary.txt
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee $OUT/vram.txt
pkill -INT -P $SP; kill -INT $SP 2>/dev/null
for i in $(seq 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done
kill -0 $SP 2>/dev/null && { pkill -KILL -P $SP; kill -KILL $SP; }
sleep 5
