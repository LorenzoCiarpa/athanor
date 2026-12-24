cd ~/bench-final; export ROUNDS=1 VLLM_USE_DEEP_GEMM=0
OFF=25 bash ./compare.sh users vllm-q4 tune-vllm-off25-nodg
OFF=27 ARGS='--speculative-config {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' bash ./compare.sh users vllm-q4 tune-vllm-off27-nodg-mtp
# Mistral 5: 46 GiB of experts in host memory; stop vLLM (only ours, by its port) if the machine runs short of memory
( while sleep 1; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); s=$(awk '/SwapFree/{print int($2/1024)}' /proc/meminfo)
  [ $a -lt 2500 ] && { echo "guard: $a MiB available, $s MiB swap free: stopping vLLM"; pkill -KILL -f "vllm-nightly/venv/bin/vllm serve"; pkill -KILL -f "VLLM::EngineCore"; break; }; done ) & G=$!
OFF=47 GMU=0.97 bash ./compare.sh users vllm-m5 tune-vllm-m5-off47
kill $G 2>/dev/null
echo TUNE3DONE
