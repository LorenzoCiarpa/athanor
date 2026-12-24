cd ~/bench-final; export ROUNDS=1
OFF=26 bash ./compare.sh users vllm-q4 tune-vllm-off26
OFF=28 bash ./compare.sh users vllm-q4 tune-vllm-off28
VLLM_USE_DEEP_GEMM=0 OFF=26 bash ./compare.sh users vllm-q4 tune-vllm-off26-nodg
echo TUNE2DONE
