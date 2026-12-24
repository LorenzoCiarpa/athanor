# llama-server's best setting on Qwen4 for 4 users: fewest expert layers on the CPU that fit, by micro-batch
cd ~/Desktop/github/projects/athanor
until grep -q "REGRESS_DONE\|BUILD_FAIL" /tmp/regress21.log; do sleep 5; done
L=~/opt/llama.cpp-de66854b/build-cuda/bin/llama-server
G=models/Qwen4-35B-A3B-Q8_0-gguf
one() {  # ub ncmoe
  $L -m $G/qwen4-35b-a3b-q8_0.gguf --ple $G/qwen4-35b-a3b-ple-q8_0.gguf -ngl 99 --n-cpu-moe $2 -fa on -c 32768 -np 4 -b 4096 -ub $1 --port 8092 --jinja --no-webui > /tmp/llama_sweep_$1_$2.log 2>&1 &
  local SP=$!
  until curl -s http://127.0.0.1:8092/health | grep -q ok; do
    sleep 2
    if ! kill -0 $SP 2>/dev/null; then echo "ub $1 ncmoe $2: does not start: $(grep -iE 'out of memory|failed|error' /tmp/llama_sweep_$1_$2.log | head -1 | cut -c1-120)"; return 1; fi
  done
  python3 tools/dev/loadgen.py --url http://127.0.0.1:8092 --users 4 --requests 1 --prompt-tokens 256 --max-tokens 64 --corpus docs/STATUS.md --no-think --ignore-eos > /dev/null 2>&1
  local r=$(python3 tools/dev/loadgen.py --url http://127.0.0.1:8092 --users 4 --requests 1 --prompt-tokens 1024 --max-tokens 256 --corpus docs/STATUS.md --no-think --ignore-eos 2>&1 | tail -1)
  echo "ub $1 ncmoe $2: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); $r"
  kill $SP; wait $SP 2>/dev/null
}
for ub in 512 2048; do
  for n in 28 26 25 24 23 22 21; do one $ub $n || { [ $n -le 26 ] && break; }; done
done
echo ALLDONE
