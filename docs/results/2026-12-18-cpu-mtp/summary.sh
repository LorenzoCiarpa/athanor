#!/bin/sh
# Tokens/s per prompt from a run.sh output directory, and whether athanor's
# answers are the same with and without MTP.
OUT=${1:?usage: summary.sh <out_dir>}
printf '%-3s %8s %8s %8s %8s %8s %8s  %s\n' "#" plain mtp32k mtpfull llama llmtp1 llmtp3 "same text"
for f in "$OUT"/athanor-*-plain.txt; do
  i=$(basename "$f" | cut -d- -f2)
  r() { sed -n 's/.*answer [0-9]* tokens, [0-9.]* s, \([0-9.]*\) tokens\/s.*/\1/p' "$OUT/athanor-$i-$1.err"; }
  k() { sed -n 's/.*passes, \([0-9]*\)% of the guesses kept.*/\1/p' "$OUT/athanor-$i-$1.err"; }
  l() { grep -o 'Generation: [0-9,]*' "$OUT/llama-$i-$1.txt" | tail -1 | sed 's/Generation: //; s/,/./'; }
  same=$(cmp -s "$OUT/athanor-$i-plain.txt" "$OUT/athanor-$i-mtp.txt" && cmp -s "$OUT/athanor-$i-plain.txt" "$OUT/athanor-$i-mtp-full.txt" && echo yes || echo NO)
  printf '%-3s %8s %8s %8s %8s %8s %8s  %s  (kept %s%%, %s%%)\n' "$i" "$(r plain)" "$(r mtp)" "$(r mtp-full)" "$(l none)" "$(l mtp1)" "$(l mtp3)" "$same" "$(k mtp)" "$(k mtp-full)"
done
