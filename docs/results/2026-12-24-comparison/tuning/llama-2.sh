cd ~/Desktop/github/projects/athanor
L=~/opt/llama.cpp-de66854b/build-cuda/bin/llama-server; G=models/Qwen4-35B-A3B-Q8_0-gguf
one() { local name=$1; shift
  $L -m $G/qwen4-35b-a3b-q8_0.gguf --ple $G/qwen4-35b-a3b-ple-q8_0.gguf -fa on -c 32768 -np 4 -b 4096 --port 8092 --jinja --no-webui "$@" > /tmp/ls2_$name.log 2>&1 &
  local SP=$!
  until curl -s http://127.0.0.1:8092/health | grep -q ok; do sleep 2
    kill -0 $SP 2>/dev/null || { echo "$name: does not start: $(grep -E ' E ' /tmp/ls2_$name.log | head -1 | cut -c1-160)"; return; }; done
  python3 tools/dev/loadgen.py --url http://127.0.0.1:8092 --users 4 --requests 1 --prompt-tokens 256 --max-tokens 64 --corpus ~/bench-final/corpus.md --seed 900 --no-think --ignore-eos > /dev/null 2>&1
  echo "$name [$*]: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); $(python3 tools/dev/loadgen.py --url http://127.0.0.1:8092 --users 4 --requests 2 --prompt-tokens 1024 --max-tokens 256 --corpus ~/bench-final/corpus.md --seed 14 --no-think --ignore-eos 2>&1 | tail -1)"
  kill $SP; wait $SP 2>/dev/null; }
one ref -ngl 99 --n-cpu-moe 28 -ub 2048
one m27 -ngl 99 --n-cpu-moe 27 -ub 2048
one ub4096 -ngl 99 --n-cpu-moe 29 -ub 4096
one fit -ub 2048
one fit_tight -ub 2048 -fitt 256
one t8 -ngl 99 --n-cpu-moe 28 -ub 2048 -t 8
one t7 -ngl 99 --n-cpu-moe 28 -ub 2048 -t 7
echo ALLDONE
