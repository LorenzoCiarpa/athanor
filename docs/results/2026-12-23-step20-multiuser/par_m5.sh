# usage: par_m5.sh <parallel> <users...>   (extra serve args in SERVE_ARGS)
cd ~/Desktop/github/projects/athanor
P=$1; shift
build/cuda/athanor serve models/Mistral5-Nano-95B-A7B --weights q8_0 --ctx 8192 --no-think --port 8090 --parallel $P $SERVE_ARGS > /tmp/serve_par.log 2>&1 &
SP=$!
until curl -s http://127.0.0.1:8090/health > /dev/null 2>&1; do sleep 2; if ! kill -0 $SP 2>/dev/null; then echo "server died"; tail -5 /tmp/serve_par.log; echo ALLDONE; exit 1; fi; done
# warm-up: the tier learns the decode's experts
python3 tools/dev/loadgen.py --url http://127.0.0.1:8090 --users $P --requests 1 --prompt-tokens 256 --max-tokens 64 --corpus docs/STATUS.md --no-think > /dev/null
for u in "$@"; do
  python3 tools/dev/loadgen.py --url http://127.0.0.1:8090 --users $u --requests 2 --prompt-tokens 1024 --max-tokens 256 --corpus docs/STATUS.md --no-think --json /tmp/lg_par_${P}_$u.json | tail -1
done
kill -INT $SP; wait $SP 2>/dev/null
echo "exit $?"
grep -c "serve: chat" /tmp/serve_par.log
echo ALLDONE
