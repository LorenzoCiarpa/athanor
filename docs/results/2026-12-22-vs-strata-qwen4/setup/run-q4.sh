#!/bin/bash
# run-q4.sh <ids file> <max-new> <log> [extra strata args...]
G=$HOME/Desktop/github/projects/athanor/models/Qwen4-35B-A3B-Q8_0-gguf
O=$HOME/opt/strata-q4
ids=$1; n=$2; log=$3; shift 3
cd $HOME/opt/strata-main
( while true; do echo "MON $(date +%T) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) rss_free=$(free -m | awk "/Mem/{print \$7}")"; sleep 2; done ) >> $log.mon &
mon=$!
echo "CMD build-q4lite/strata --pack $O/pack-trunk40 --native $O/qwen4-35b-a3b-trunk40.gguf --native-dense-gguf $O/qwen4-35b-a3b-trunk40.gguf --ple-gguf $G/qwen4-35b-a3b-ple-q8_0.gguf --expert-profile $O/expert-profile.bin --expert-cache auto --tokens-file $ids --max-new $n $*" > $log
/usr/bin/time -v build-q4lite/strata --pack $O/pack-trunk40 --native $O/qwen4-35b-a3b-trunk40.gguf \
  --native-dense-gguf $O/qwen4-35b-a3b-trunk40.gguf --ple-gguf $G/qwen4-35b-a3b-ple-q8_0.gguf \
  --expert-profile $O/expert-profile.bin --expert-cache auto --tokens-file $ids --max-new $n "$@" >> $log 2>&1
echo "EXIT $?" >> $log
kill $mon
cat $log.mon >> $log; rm -f $log.mon
