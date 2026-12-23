cd ~/Desktop/github/projects/athanor
L=~/opt/llama.cpp-de66854b/build-cuda/bin/llama-server
$L -m models/Qwen4-35B-A3B-Q8_0-gguf/qwen4-35b-a3b-q8_0.gguf --ple models/Qwen4-35B-A3B-Q8_0-gguf/qwen4-35b-a3b-ple-q8_0.gguf -ngl 99 --n-cpu-moe ${NCMOE:-27} -fa on -c 32768 -np 4 --port 8092 --jinja --no-webui > /tmp/llama_srv.log 2>&1 &
SP=$!
until curl -s http://127.0.0.1:8092/health | grep -q ok; do sleep 3; if ! kill -0 $SP 2>/dev/null; then echo "server died"; grep -i "error\|fail" /tmp/llama_srv.log | tail -5; echo ALLDONE; exit 1; fi; done
python3 tools/dev/loadgen.py --url http://127.0.0.1:8092 --users 4 --requests 1 --prompt-tokens 256 --max-tokens 64 --corpus docs/STATUS.md --no-think --ignore-eos > /dev/null
for u in 1 4; do
  python3 tools/dev/loadgen.py --url http://127.0.0.1:8092 --users $u --requests 2 --prompt-tokens 1024 --max-tokens 256 --corpus docs/STATUS.md --no-think --ignore-eos --json /tmp/lg_llama_$u.json | tail -1
done
kill $SP; wait $SP 2>/dev/null
grep -i "offload\|CUDA0 model buffer\|CPU_Mapped model buffer\|n_ctx_seq" /tmp/llama_srv.log | head -6
echo ALLDONE
