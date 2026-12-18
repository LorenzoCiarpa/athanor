#!/bin/sh
# Step C6: decode with and without the MTP draft head, athanor and llama.cpp,
# on Qwen3.5-0.8B bf16, greedy, 8 threads. Run from the repository root:
#   sh docs/results/2026-12-18-cpu-mtp/run.sh <out_dir>
# Per prompt of prompts.txt (thinking off, 256 tokens at most): athanor
# without MTP, with MTP (the guess over 32768 ids, the default), with MTP over
# the whole vocabulary; llama.cpp without MTP and with --spec-type draft-mtp
# at 1 and 3 drafted tokens (3 is its default). Then athanor bench tg128 at
# depths 0 and 4096 without and with MTP (pseudo-random ids).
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
  for c in plain mtp mtp-full; do
    case $c in
      plain) a="" ;;
      mtp) a="--mtp" ;;
      mtp-full) a="--mtp --mtp-vocab 0" ;;
    esac
    ./build/athanor chat $M -p "$P" --temp 0 --max-tokens 256 --threads 8 --stats $a \
      > "$OUT/athanor-$i-$c.txt" 2> "$OUT/athanor-$i-$c.err"
  done
  for c in none "draft-mtp --spec-draft-n-max 1" "draft-mtp --spec-draft-n-max 3"; do
    n=$(echo "$c" | sed 's/draft-mtp --spec-draft-n-max /mtp/')
    $LC -m $G -p "$P" -n 256 --temp 0 -st -t 8 -rea off --perf --simple-io --spec-type $c \
      < /dev/null > "$OUT/llama-$i-$n.txt" 2>&1
  done
done < "$D/prompts.txt"
./build/athanor bench $M -p 0 -n 128 -d 0,4096 -r 3 --warmup 1 --threads 8 --json "$OUT/bench-plain.json" \
  > "$OUT/bench-plain.txt"
./build/athanor bench $M -p 0 -n 128 -d 0,4096 -r 3 --warmup 1 --threads 8 --mtp --json "$OUT/bench-mtp.json" \
  > "$OUT/bench-mtp.txt"
