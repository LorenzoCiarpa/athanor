#!/bin/sh
# Tokens/s per prompt from a run.sh output directory, the guesses kept, and
# whether athanor's answers are the same with and without MTP.
OUT=${1:?usage: summary.sh <out_dir>}
printf '%-3s %7s %7s %7s %7s %7s %7s %7s  %s\n' "#" plain g1 chain llama ll-n1 ll-n3 ll-n3p5 "same text; g1 and chain: passes, guesses kept"
for f in "$OUT"/athanor-*-plain.txt; do
  i=$(basename "$f" | cut -d- -f2)
  r() { sed -n 's/.*answer [0-9]* tokens, [0-9.]* s, \([0-9.]*\) tokens\/s.*/\1/p' "$OUT/athanor-$i-$1.err"; }
  k() { sed -n 's/.*; \([0-9]*\) passes, \([0-9]*\)% of \([0-9]*\) guesses kept.*/\1 passes, \2% of \3/p' "$OUT/athanor-$i-$1.err"; }
  l() { grep -o 'Generation: [0-9,]*' "$OUT/llama-$i-$1.txt" | tail -1 | sed 's/Generation: //; s/,/./'; }
  same=$(cmp -s "$OUT/athanor-$i-plain.txt" "$OUT/athanor-$i-g1.txt" && cmp -s "$OUT/athanor-$i-plain.txt" "$OUT/athanor-$i-chain.txt" && echo yes || echo NO)
  printf '%-3s %7s %7s %7s %7s %7s %7s %7s  %s; %s; %s\n' "$i" "$(r plain)" "$(r g1)" "$(r chain)" "$(l none)" "$(l n1)" "$(l n3)" "$(l n3p5)" "$same" "$(k g1)" "$(k chain)"
done
