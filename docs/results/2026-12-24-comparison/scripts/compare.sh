# compare.sh users|agents <engine> <label>: one engine under the common load. Engines: see start().
# users:  5 rounds; in each 1 user, then 4 at once, 2 requests each, ~1100 prompt tokens, 256 out, greedy, thinking off,
#         prompts new to the server (a seed per round), the same for every engine.
# agents: the conformance set (5 tasks) through Claude Code and Codex, 3 times, one agent at a time, 65,536 tokens of context.
MODE=$1 E=$2 LABEL=$3
R=~/Desktop/github/projects/athanor; B=~/bench-final; OUT=$B/$MODE/$LABEL; mkdir -p $OUT; cd $R
export PATH=$HOME/.local/bin:$HOME/.nvm/versions/node/v24.21.0/bin:$PATH
[ -n "$WRAP" ] && export PATH=$B/bin:$PATH   # vLLM: Codex without web_search
PORT=8099; URL=http://127.0.0.1:$PORT
G=$R/models/Qwen4-35B-A3B-Q8_0-gguf
[ $MODE = users ] && { SLOTS=${SLOTS:-4}; CTX=${CTX:-8192}; } || { SLOTS=${SLOTS:-1}; CTX=${CTX:-65536}; }
start() {
  case $E in
  athanor-q4) build/cuda/athanor serve models/Qwen4-35B-A3B-FP8 --weights q8_0 --ctx $CTX --parallel $SLOTS --port $PORT $ARGS ;;
  athanor-q4bus) ~/bench-final/ath-bus/build/cuda/athanor serve models/Qwen4-35B-A3B-FP8 --weights q8_0 --ctx $CTX --parallel $SLOTS --port $PORT $ARGS ;;
  athanor-m5) build/cuda/athanor serve models/Mistral5-Nano-95B-A7B --weights q8_0 --ctx $CTX --parallel $SLOTS --port $PORT $ARGS ;;
  llama-q4) ~/opt/llama.cpp-de66854b/build-cuda/bin/llama-server -m $G/qwen4-35b-a3b-q8_0.gguf --ple $G/qwen4-35b-a3b-ple-q8_0.gguf \
      -ngl 99 -fa on -c $((CTX*SLOTS)) -np $SLOTS --port $PORT --jinja --no-webui $ARGS ;;
  strata-q4) sed "s/CTX/$CTX/; s/PAR/$SLOTS/" ~/opt/strata-q4/serve-q4.json > $OUT/strata.json
      cd ~/opt/strata-main/terminal && exec ~/opt/strata/terminal/.venv/bin/python -m serve.server --engine strata --config $OUT/strata.json --port $PORT $ARGS ;;
  vllm-q4|vllm-m5) V=~/opt/vllm-nightly/venv/bin; export PATH=$V:$PATH CUDA_HOME=$HOME/opt/cuda-13.5 VLLM_USE_RUST_FRONTEND=${RUST:-1} VLLM_ENGINE_READY_TIMEOUT_S=1800 HF_HUB_OFFLINE=1
      X="--host 127.0.0.1 --port $PORT --served-model-name default --max-model-len $CTX --max-num-seqs $SLOTS --gpu-memory-utilization ${GMU:-0.95} --enable-prefix-caching --disable-flashinfer-autotune --enable-auto-tool-choice --cpu-offload-params experts --cpu-offload-gb ${OFF:-34}"
      [ $E = vllm-q4 ] && exec $V/vllm serve $PWD/models/Qwen4-35B-A3B-FP8 $X --language-model-only --tool-call-parser qwen4 --reasoning-parser qwen4 --engram-config '{"cpu_offload":false,"disk_offload":true}' $ARGS
      export VLLM_USE_RUST_FRONTEND=0 # M5FE
      exec $V/vllm serve $PWD/models/Mistral5-Nano-95B-A7B $X --tokenizer-mode mistral --config-format mistral --load-format mistral --tool-call-parser mistral --reasoning-parser mistral $ARGS ;;
  strata-m5) sed "s/CTX/$CTX/" ~/opt/strata-q4/serve-m5.json > $OUT/strata.json
      cd ~/opt/strata-main/terminal && exec ~/opt/strata/terminal/.venv/bin/python -m serve.server --engine strata --config $OUT/strata.json --port $PORT $ARGS ;;
  esac
}
( start ) > $OUT/server.log 2>&1 &
SP=$!
t0=$(date +%s)
until curl -sf -m 5 $URL/v1/chat/completions -H 'content-type: application/json' -d '{"model":"default","messages":[{"role":"user","content":"Hi"}],"max_tokens":4}' > $OUT/first.json 2>/dev/null; do
  sleep 3; kill -0 $SP 2>/dev/null || { echo "$LABEL: server ended: $(tail -3 $OUT/server.log | cut -c1-300)"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 600 ] && { echo "$LABEL: not ready after 600 s"; pkill -TERM -P $SP; kill $SP; exit 1; }
done
echo "$LABEL ready after $(( $(date +%s) - t0 )) s, $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
if [ $MODE = users ]; then
  L="python3 tools/dev/loadgen.py --url $URL --corpus $B/corpus.md --no-think"
  [ $E = llama-q4 ] && L="$L --ignore-eos"
  $L --users 4 --requests 1 --prompt-tokens 256 --max-tokens 64 --seed 900 > $OUT/warmup.txt 2>&1
  for r in $(seq ${ROUNDS:-5}); do for u in ${USERS:-1 4}; do
    $L --users $u --requests 2 --prompt-tokens 1024 --max-tokens 256 --seed $((r*10+u)) --json $OUT/r$r-u$u.json > $OUT/r$r-u$u.txt 2>&1
    echo "$LABEL round $r: $(tail -1 $OUT/r$r-u$u.txt)"
  done; done
else
  for r in $(seq ${ROUNDS:-3}); do for h in ${HARNESSES:-claude codex}; do mkdir -p $OUT/$r
    ATHANOR_URL=$URL ATHANOR_MODEL=${MODEL:-default} ATHANOR_CTX=$CTX TMPDIR=/tmp sh tests/conformance/run.sh $h "${TASKS:-all}" $OUT/$r | sed "s/^/$LABEL round $r: /"
  done; done
fi
pkill -INT -P $SP; kill -INT $SP 2>/dev/null
for i in $(seq 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done
kill -0 $SP 2>/dev/null && { pkill -KILL -P $SP; kill -KILL $SP; }
echo "$LABEL done"
