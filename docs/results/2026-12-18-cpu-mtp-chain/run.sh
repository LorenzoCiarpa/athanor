#!/bin/sh
# Step C7: decode with chains of guesses of the MTP draft head, athanor and
# llama.cpp, on Qwen3.5-0.8B bf16, greedy, 8 threads. Run from the
# repository root on an idle machine:
#   sh docs/results/2026-12-18-cpu-mtp-chain/run.sh <out_dir>
# Per prompt of prompts.txt (thinking off, 256 tokens at most): athanor
# without MTP, with one guess per pass (--mtp-guesses 1), with the default
# chains (up to 6 guesses, cut below 0.3); llama.cpp without MTP and with
# --spec-type draft-mtp at 1 and 3 drafted tokens (3 is its default) and at
# 3 with --spec-draft-p-min 0.5. Then athanor bench tg128 at depths 0 and
# 4096 without MTP, with one guess and with the default chains.
set -e
OUT=${1:?usage: run.sh <out_dir>}
mkdir -p "$OUT"
D=$(dirname "$0")
M=models/Qwen3.5-0.8B
G=models/Qwen3.5-0.8B-bf16.gguf
LC=$HOME/opt/llama.cpp/build-cpu/bin/llama-cli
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
  for c in none n1 n3 n3p5; do
    case $c in
      none) a="--spec-type none" ;;
      n1) a="--spec-type draft-mtp --spec-draft-n-max 1" ;;
      n3) a="--spec-type draft-mtp --spec-draft-n-max 3" ;;
      n3p5) a="--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.5" ;;
    esac
    $LC -m $G -p "$P" -n 256 --temp 0 -st -t 8 -rea off --perf --simple-io $a < /dev/null > "$OUT/llama-$i-$c.txt" 2>&1
  done
done < "$D/prompts.txt"
for c in plain g1 chain; do
  case $c in
    plain) a="" ;;
    g1) a="--mtp --mtp-guesses 1" ;;
    chain) a="--mtp" ;;
  esac
  ./build/athanor bench $M -p 0 -n 128 -d 0,4096 -r 3 --warmup 1 --threads 8 $a --json "$OUT/bench-$c.json" \
    > "$OUT/bench-$c.txt"
done
