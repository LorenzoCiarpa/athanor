cd ~/Desktop/github/projects/athanor
P=${P:-4}
build/cuda/athanor serve models/Qwen4-35B-A3B-FP8 --weights q8_0 --ctx 8192 --no-think --port 8091 --parallel $P $SERVE_ARGS > /tmp/ath_q4.log 2>&1 &
SP=$!
until curl -s http://127.0.0.1:8091/health > /dev/null 2>&1; do sleep 3; if ! kill -0 $SP 2>/dev/null; then echo "server died"; tail -5 /tmp/ath_q4.log; echo ALLDONE; exit 1; fi; done
python3 tools/dev/loadgen.py --url http://127.0.0.1:8091 --users 4 --requests 1 --prompt-tokens 256 --max-tokens 64 --corpus docs/STATUS.md --no-think > /dev/null
for u in ${USERS:-1 4}; do
  python3 tools/dev/loadgen.py --url http://127.0.0.1:8091 --users $u --requests 2 --prompt-tokens 1024 --max-tokens 256 --corpus docs/STATUS.md --no-think --json /tmp/lg_athq4_${P}_$u.json | tail -1
done
kill -INT $SP; wait $SP 2>/dev/null
grep "serve: chat" /tmp/ath_q4.log | tail -3
echo ALLDONE
