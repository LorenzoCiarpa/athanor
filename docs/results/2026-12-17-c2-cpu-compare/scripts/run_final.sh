#!/bin/sh
# Step C2 final: athanor and llama.cpp on the CPU, one at a time, same session.
set -u
A=/home/ciarpa/Desktop/github/projects/athanor
R=$A/docs/results/2026-12-17-c2-cpu-compare/final
mkdir -p $R
log() { echo "$(date +%H:%M:%S) $*" >> $R/progress.log; }
LB=$HOME/opt/llama.cpp/build-cpu/bin/llama-bench
log start; sleep 10
$A/build/athanor bench $A/models/Qwen3.5-0.8B -p 128,512,2048,8192 -n 128 -d 0,512,2048,8192 -r 5 --warmup 1 --json $R/athanor.json > $R/athanor.txt 2>&1
log athanor $?; sleep 10
$LB -m $A/models/Qwen3.5-0.8B-bf16.gguf -t 8 -fa 1 -ub 512,2048 -p 128,512,2048,8192 -n 0 -r 5 -o json > $R/llamacpp_pp.json 2> $R/llamacpp_pp.err
log llama.cpp pp $?; sleep 10
$LB -m $A/models/Qwen3.5-0.8B-bf16.gguf -t 7,8 -fa 1 -p 0 -n 128 -d 0,512,2048,8192 -r 5 -o json > $R/llamacpp_tg.json 2> $R/llamacpp_tg.err
log llama.cpp tg $?
log done
