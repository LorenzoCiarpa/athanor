cd ~/bench-final; export ATHANOR_EFFORT=high VLLM_USE_DEEP_GEMM=0
grep -q 'M5FE' compare.sh || sed -i 's|^      exec \$V/vllm serve \$PWD/models/Mistral5|      export VLLM_USE_RUST_FRONTEND=0 # M5FE\n&|' compare.sh
bash -n compare.sh || exit 1
MTP='--speculative-config {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
( while sleep 1; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  [ $a -lt 2500 ] && { echo "guard: $a MiB available: stopping vLLM"; pkill -KILL -f "vllm-nightly/venv/bin/vllm serve"; pkill -KILL -f "VLLM::EngineCore"; }; done ) & G=$!
ROUNDS=1 OFF=47 GMU=0.97 bash ./compare.sh users vllm-m5 tune-vllm-m5-off47b
kill $G
OFF=27 ARGS="$MTP" ROUNDS=5 bash ./compare.sh users vllm-q4 vllm-q4
OFF=30 ARGS="$MTP" ROUNDS=3 bash ./compare.sh agents vllm-q4 vllm-q4
echo VFINALDONE; date
