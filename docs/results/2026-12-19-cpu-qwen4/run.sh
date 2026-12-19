#!/bin/sh
# Step C9 and C10: Qwen4-35B-A3B from its official FP8 checkpoint on the CPU,
# greedy, 8 threads. Run from the repository root on an idle machine:
#   sh docs/results/2026-12-19-cpu-qwen4/run.sh <out_dir>
# Per prompt of prompts.txt (the six of steps C6 and C7, thinking off, 256
# tokens at most): athanor chat without MTP, with one guess per pass
# (--mtp-guesses 1) and with the default chains (up to 6 guesses, cut below
# 0.3). Then athanor bench: pp512 and pp4096 (past 2051 tokens attention is
# sparse), tg128 at depths 0 and 4096 without MTP and with the chains.
set -e
OUT=${1:?usage: run.sh <out_dir>}
mkdir -p "$OUT"
D=$(dirname "$0")
M=models/Qwen4-35B-A3B-FP8
i=0
while IFS= read -r P; do
  i=$((i + 1))
  for c in plain g1 chain; do
    case $c in
      plain) a="" ;;
      g1) a="--mtp --mtp-guesses 1" ;;
      chain) a="--mtp" ;;
    esac
    ./build/athanor chat $M -p "$P" --temp 0 --max-tokens 256 --threads 8 --stats $a \
      > "$OUT/athanor-$i-$c.txt" 2> "$OUT/athanor-$i-$c.err"
  done
done < "$D/prompts.txt"
./build/athanor bench $M -p 512,4096 -n 0 -r 2 --warmup 1 --threads 8 --profile --json "$OUT/bench-pp.json" \
  > "$OUT/bench-pp.txt"
for c in plain chain; do
  case $c in
    plain) a="" ;;
    chain) a="--mtp" ;;
  esac
  ./build/athanor bench $M -p 0 -n 128 -d 0,4096 -r 2 --warmup 1 --threads 8 --profile $a --json "$OUT/bench-$c.json" \
    > "$OUT/bench-$c.txt"
done
