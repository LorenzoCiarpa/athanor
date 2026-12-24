kill -INT -- -$(cat ~/bench-final/vllm/pid) 2>/dev/null; sleep 8; kill -KILL -- -$(cat ~/bench-final/vllm/pid) 2>/dev/null
cd ~/bench-final; cp -n compare.sh compare.before-vllm.sh
python3 -I - <<'P'
import os
f=os.path.expanduser('~/bench-final/compare.sh'); s=open(f).read()
if 'vllm-q4)' not in s:
    s=s.replace("  strata-m5) sed", """  vllm-q4|vllm-m5) V=~/opt/vllm-nightly/venv/bin; export PATH=$V:$PATH CUDA_HOME=$HOME/opt/cuda-13.5 VLLM_USE_RUST_FRONTEND=1 VLLM_ENGINE_READY_TIMEOUT_S=1800 HF_HUB_OFFLINE=1
      X="--host 127.0.0.1 --port $PORT --served-model-name default --max-model-len $CTX --max-num-seqs $SLOTS --gpu-memory-utilization ${GMU:-0.95} --enable-prefix-caching --disable-flashinfer-autotune --enable-auto-tool-choice --cpu-offload-params experts --cpu-offload-gb ${OFF:-34}"
      [ $E = vllm-q4 ] && exec $V/vllm serve $PWD/models/Qwen4-35B-A3B-FP8 $X --language-model-only --tool-call-parser qwen4 --reasoning-parser qwen4 --engram-config '{"cpu_offload":false,"disk_offload":true}' $ARGS
      exec $V/vllm serve $PWD/models/Mistral5-Nano-95B-A7B $X --tokenizer-mode mistral --config-format mistral --load-format mistral --tool-call-parser mistral --reasoning-parser mistral $ARGS ;;
  strata-m5) sed""",1)
    open(f,'w').write(s)
P
bash -n compare.sh || exit 1
MTP='--speculative-config {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
export ROUNDS=1
OFF=34 bash ./compare.sh users vllm-q4 tune-vllm-off34
OFF=24 bash ./compare.sh users vllm-q4 tune-vllm-off24
OFF=26 ARGS="$MTP" bash ./compare.sh users vllm-q4 tune-vllm-off26-mtp
echo TUNEDONE
