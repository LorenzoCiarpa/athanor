#!/bin/sh
# The CPU suite: athanor, llama.cpp and vLLM on Qwen3.5-0.8B bf16, one at a time,
# each sized to measure for under a minute. Usage: tools/dev/cpu_suite.sh <out_dir>
#
# Tests, named as llama-bench names them (3 measured runs, 1 warm-up):
#   pp128, pp512, pp4096   prefill of a prompt of N pseudo-random ids
#   tg64@d0, tg64@d4096    64 tokens decoded one by one after a prompt of D ids
# Each engine at its best known setting (steps C2 and C3):
#   athanor    8 threads for both;
#   llama.cpp  8 threads and -ub 512 for prefill, 7 threads for decode, -fa 1;
#   vLLM       8 threads (bind 0-7) for prefill, its default binding (7 threads)
#              for decode; a 1-id prompt fails in its CPU convolution, so its
#              d0 is a 2-id prompt (tg64@d1).
set -u
A=$(cd "$(dirname "$0")/../.." && pwd)
R=${1:?usage: cpu_suite.sh <out_dir>}
mkdir -p "$R"
M=$A/models/Qwen3.5-0.8B
G=$A/models/Qwen3.5-0.8B-bf16.gguf
LB=$HOME/opt/llama.cpp/build-cpu/bin/llama-bench
PY=$HOME/opt/vllm-cpu-venv/bin/python
log() { echo "$(date +%H:%M:%S) $*" >> "$R/progress.log"; }
t0() { T0=$(date +%s); }
t1() { log "$1 exit $2, $(( $(date +%s) - T0 )) s"; }

log start; sleep 10
t0; "$A/build/athanor" bench "$M" -p 128,512,4096 -n 64 -d 0,4096 -r 3 --warmup 1 --threads 8 \
  --json "$R/athanor.json" > "$R/athanor.txt" 2>&1
t1 athanor $?; sleep 10

t0; "$LB" -m "$G" -t 8 -fa 1 -ub 512 -p 128,512,4096 -n 0 -r 3 -o json \
  > "$R/llamacpp_pp.json" 2> "$R/llamacpp_pp.err"
t1 "llama.cpp pp" $?; sleep 10
t0; "$LB" -m "$G" -t 7 -fa 1 -p 0 -n 64 -d 0,4096 -r 3 -o json \
  > "$R/llamacpp_tg.json" 2> "$R/llamacpp_tg.err"
t1 "llama.cpp tg" $?; sleep 10

export TRITON_DEFAULT_BACKEND=cpu VLLM_CPU_KVCACHE_SPACE=4
t0; VLLM_CPU_OMP_THREADS_BIND=0-7 "$PY" "$A/tools/dev/vllm_cpu_bench.py" "$M" 128,512,4096 "" 64 3 1 \
  > "$R/vllm_pp.log" 2>&1
t1 "vLLM pp" $?; sleep 10
t0; VLLM_CPU_OMP_THREADS_BIND=auto "$PY" "$A/tools/dev/vllm_cpu_bench.py" "$M" "" 1,4096 64 3 1 \
  > "$R/vllm_tg.log" 2>&1
t1 "vLLM tg" $?
log done
