#!/bin/bash
cd $HOME/Desktop/github/projects/athanor
R=docs/results/2026-12-22-vs-strata-qwen4
M=models/Qwen4-35B-A3B-FP8
run() { name=$1; shift; date +%T > $R/athanor/$name.log; ( while true; do echo "MON $(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) avail=$(free -m | awk "/Mem/{print \$7}")"; sleep 2; done ) > /tmp/mon.$name & m=$!;
  /usr/bin/time -v build/cuda/athanor bench $M --weights q8_0 --no-hash --json $R/athanor/$name.json "$@" >> $R/athanor/$name.log 2>&1; echo "EXIT $?" >> $R/athanor/$name.log; kill $m; cat /tmp/mon.$name >> $R/athanor/$name.log; rm /tmp/mon.$name; }
run short --prompt-ids $R/prompt-short.ids -n 128 -r 3
run p4096 --prompt-ids $R/prompt-4096.ids -n 128 -r 3 --chunk 4096
run p16384 --prompt-ids $R/prompt-16384.ids -n 128 -r 2 --chunk 4096
echo ATH_DONE > $R/athanor/done
