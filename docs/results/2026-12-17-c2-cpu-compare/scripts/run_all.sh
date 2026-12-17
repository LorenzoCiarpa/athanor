#!/bin/sh
# Baseline of step C2: athanor, llama.cpp, vLLM CPU, ollama on the CPU, one at a time.
set -u
R=/tmp/claude-1000/s/451744050763/scratchpad/bench/results
A=/home/ciarpa/Desktop/github/projects/athanor
B=/tmp/claude-1000/s/451744050763/scratchpad/bench
mkdir -p $R
P=128,512,2048,8192
D=0,512,2048,8192
log() { echo "$(date +%H:%M:%S) $*" >> $R/progress.log; }

log athanor start
sleep 10
$A/build/athanor bench $A/models/Qwen3.5-0.8B -p $P -n 128 -d $D -r 5 --warmup 1 --json $R/athanor.json > $R/athanor.txt 2>&1
log athanor done $?

sleep 10
LB=$HOME/opt/llama.cpp/build-cpu/bin/llama-bench
$LB -m $A/models/Qwen3.5-0.8B-bf16.gguf -t 8 -fa 0,1 -ub 512,2048 -p $P -n 0 -r 5 -o json > $R/llamacpp_pp.json 2> $R/llamacpp_pp.err
log llama.cpp pp done $?
sleep 10
$LB -m $A/models/Qwen3.5-0.8B-bf16.gguf -t 7,8 -fa 0,1 -p 0 -n 128 -d $D -r 5 -o json > $R/llamacpp_tg.json 2> $R/llamacpp_tg.err
log llama.cpp tg done $?

for bind in auto 0-7; do
  sleep 10
  TRITON_DEFAULT_BACKEND=cpu VLLM_CPU_KVCACHE_SPACE=4 VLLM_CPU_OMP_THREADS_BIND=$bind \
    $HOME/opt/vllm-cpu-venv/bin/python $B/vllm_bench.py $A/models/Qwen3.5-0.8B $P 1,512,2048,8192 128 5 1 > $R/vllm_$bind.log 2>&1
  log vllm $bind done $?
done

sleep 10
python3 $B/ollama_bench.py qwen3.5:0.8b-bf16 $P 4,512,2048,8192 128 5 1 8 > $R/ollama.jsonl 2> $R/ollama.err
log ollama done $?
curl -s http://127.0.0.1:11435/api/generate -d '{"model":"qwen3.5:0.8b-bf16","keep_alive":0}' > /dev/null
log all done
