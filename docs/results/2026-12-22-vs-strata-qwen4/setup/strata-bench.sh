#!/bin/bash
R=$HOME/Desktop/github/projects/athanor/docs/results/2026-12-22-vs-strata-qwen4
L=$R/strata; mkdir -p $L
A="--prefill 4096 --max-context 32768 --kv fp16 --spec 2"
for i in 1 2 3; do sleep 20; ~/opt/strata-scripts/run-q4.sh $R/prompt-short.ids 128 $L/short-spec2-$i.log $A; done
for i in 1 2; do sleep 20; ~/opt/strata-scripts/run-q4.sh $R/prompt-4096.ids 128 $L/p4096-spec2-$i.log $A; done
for i in 1 2; do sleep 20; ~/opt/strata-scripts/run-q4.sh $R/prompt-16384.ids 128 $L/p16384-spec2-$i.log $A; done
echo done > $L/done
