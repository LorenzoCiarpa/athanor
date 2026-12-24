# mix.sh <label> <ENV=.. ENV=..|-> [serve args]: 12 new prompts then 3 repeated (as genbench), summary only
L=$1; E=$2; shift 2; [ "$E" = - ] && E=
O=~/bench-final/gen/mix; mkdir -p $O; cd ~/Desktop/github/projects/athanor
env ATH_DBG=1 $E ${BIN:-$HOME/bench-final/exp/build/cuda/athanor} serve ${MODEL:-models/Qwen4-35B-A3B-FP8} --weights q8_0 --ctx 8192 --parallel 1 --port 8099 "$@" > $O/$L.log 2>&1 & SP=$!
until curl -sf -m 5 http://127.0.0.1:8099/v1/chat/completions -H 'content-type: application/json' -d '{"model":"default","messages":[{"role":"user","content":"Hi"}],"max_tokens":4}' > /dev/null 2>&1; do sleep 2; kill -0 $SP 2>/dev/null || { echo "$L died: $(tail -2 $O/$L.log)"; exit 1; }; done
python3 ~/bench-final/gen/genbench.py --url http://127.0.0.1:8099 --prose ~/bench-final/corpus.md --code ~/bench-final/gen/code.c --json $O/$L.json > $O/$L.txt
kill -INT $SP; wait $SP 2>/dev/null
echo "$L | $(grep -E '(new|repeat) +all' $O/$L.txt | sed 's/  */ /g' | tr '\n' '|') $(grep -o '[0-9.]* experts of [0-9]* on the CPU, [0-9]* moves' $O/$L.log | awk '{s+=$1;m+=$8;n++}END{printf "mean %.2f on the CPU, %.0f moves per 256 tokens", s/n, m/n}')"
sleep 3
