#!/bin/sh
# Tokens/s per prompt from a run.sh output directory, the guesses kept, and
# whether the answers are the same with and without MTP.
OUT=${1:?usage: summary.sh <out_dir>}
printf '%-3s %7s %7s %7s  %s\n' "#" plain g1 chain "same text; g1 and chain: passes, guesses kept"
for f in "$OUT"/athanor-*-plain.txt; do
  i=$(basename "$f" | cut -d- -f2)
  r() { sed -n 's/.*answer [0-9]* tokens, [0-9.]* s, \([0-9.]*\) tokens\/s.*/\1/p' "$OUT/athanor-$i-$1.err"; }
  k() { sed -n 's/.*; \([0-9]*\) passes, \([0-9]*\)% of \([0-9]*\) guesses kept.*/\1 passes, \2% of \3/p' "$OUT/athanor-$i-$1.err"; }
  same=$(cmp -s "$OUT/athanor-$i-plain.txt" "$OUT/athanor-$i-g1.txt" && cmp -s "$OUT/athanor-$i-plain.txt" "$OUT/athanor-$i-chain.txt" && echo yes || echo NO)
  printf '%-3s %7s %7s %7s  %s; %s; %s\n' "$i" "$(r plain)" "$(r g1)" "$(r chain)" "$same" "$(k g1)" "$(k chain)"
done
