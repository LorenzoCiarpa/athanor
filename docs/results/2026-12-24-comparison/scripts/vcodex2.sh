cd ~/bench-final; mkdir -p bin
printf '#!/bin/sh\n# vLLM (Rust frontend) refuses the hosted web_search tool that Codex declares: leave it out\nexec %s/.local/bin/codex -c web_search=\\"disabled\\" "$@"\n' "$HOME" > bin/codex; chmod +x bin/codex
python3 -I - <<'P'
import os,re
f=os.path.expanduser('~/bench-final/compare.sh'); s=open(f).read()
i=s.index('  vllm-q4|vllm-m5)'); j=s.find('  vllm-q4|vllm-m5)',i+5)
if j>0: s=s[:i]+s[j:]
if 'WRAP' not in s:
    s=s.replace('PORT=8099;','[ -n "$WRAP" ] && export PATH=$B/bin:$PATH   # vLLM: Codex without web_search\nPORT=8099;',1)
open(f,'w').write(s)
P
bash -n compare.sh || exit 1; grep -c 'vllm-q4|vllm-m5)' compare.sh
export ATHANOR_EFFORT=high VLLM_USE_DEEP_GEMM=0 WRAP=1 OFF=30 HARNESSES=codex
export ARGS='--speculative-config {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
ROUNDS=3 bash ./compare.sh agents vllm-q4 vllm-q4-codex
echo VCODEX2DONE; date
