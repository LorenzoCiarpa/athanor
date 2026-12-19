#!/bin/sh
# Step C11: Qwen4-35B-A3B with its dense weights in Q8_0 (--weights q8_0) and
# its FP8 experts in panels (a file beside the checkpoint, written by the
# first run), greedy, 8 threads. Run from the repository root on an idle
# machine:
#   sh docs/results/2026-12-19-cpu-q8/run.sh <out_dir>
# The prompts and the configurations of step C9 (../2026-12-19-cpu-qwen4):
# per prompt athanor chat without MTP, with one guess per pass and with the
# default chains; then athanor bench: pp512 and pp4096, tg128 at depths 0
# and 4096 without MTP and with the chains; and pp512, pp4096 and tg128@d0
# with the dense weights in bf16 (the panels alone).
set -e
OUT=${1:?usage: run.sh <out_dir>}
mkdir -p "$OUT"
P=docs/results/2026-12-19-cpu-qwen4/prompts.txt
M=models/Qwen4-35B-A3B-FP8
Q="--weights q8_0"
i=0
while IFS= read -r PR; do
  i=$((i + 1))
  for c in plain g1 chain; do
    case $c in
      plain) a="" ;;
      g1) a="--mtp --mtp-guesses 1" ;;
      chain) a="--mtp" ;;
    esac
    ./build/athanor chat $M -p "$PR" --temp 0 --max-tokens 256 --threads 8 --stats $Q $a \
      > "$OUT/athanor-$i-$c.txt" 2> "$OUT/athanor-$i-$c.err"
  done
done < "$P"
./build/athanor bench $M -p 512,4096 -n 0 -r 2 --warmup 1 --threads 8 --profile $Q --json "$OUT/bench-pp.json" \
  > "$OUT/bench-pp.txt"
for c in plain chain; do
  case $c in
    plain) a="" ;;
    chain) a="--mtp" ;;
  esac
  ./build/athanor bench $M -p 0 -n 128 -d 0,4096 -r 2 --warmup 1 --threads 8 --profile $Q $a --json "$OUT/bench-$c.json" \
    > "$OUT/bench-$c.txt"
done
./build/athanor bench $M -p 512,4096 -n 0 -r 2 --warmup 1 --threads 8 --profile --json "$OUT/bench-pp-bf16.json" \
  > "$OUT/bench-pp-bf16.txt"
./build/athanor bench $M -p 0 -n 128 -d 0 -r 2 --warmup 1 --threads 8 --profile --json "$OUT/bench-bf16.json" \
  > "$OUT/bench-bf16.txt"
