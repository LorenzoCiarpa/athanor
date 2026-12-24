cd ~/bench-final; export ATHANOR_EFFORT=high
date
bash compare.sh users athanor-q4 athanor-q4
ARGS="--n-cpu-moe 28 -b 4096 -ub 2048 -t 7" bash compare.sh users llama-q4 llama-q4
bash compare.sh users strata-q4 strata-q4
bash compare.sh users athanor-m5 athanor-m5
ARGS="--bus 25" bash compare.sh users athanor-m5 athanor-m5-bus25
bash compare.sh users strata-m5 strata-m5
date
bash compare.sh agents athanor-q4 athanor-q4
ARGS="--n-cpu-moe 28 -b 4096 -ub 2048 -t 7" bash compare.sh agents llama-q4 llama-q4
bash compare.sh agents strata-q4 strata-q4
bash compare.sh agents athanor-m5 athanor-m5
bash compare.sh agents strata-m5 strata-m5
date
for b in 0 10 25; do ARGS="--bus $b" bash compare.sh users athanor-q4bus athanor-q4-q8bus$b; done
date; echo ALLDONE
