cd ~/opt/strata-main/terminal; PY=~/opt/strata/terminal/.venv/bin/python
M=~/Desktop/github/projects/athanor/models/Mistral5-Nano-95B-A7B
echo "== official plan"
$PY - <<PYEOF
import json, os
from strata_control import nemochonk_family as f
m=os.path.expanduser("~/Desktop/github/projects/athanor/models/Mistral5-Nano-95B-A7B")
for g in ({"index":0,"name":"NVIDIA GeForce RTX 5080","vram_gb":16.0,"free_gb":15.4,"total_mib":16303,"free_mib":15700,"memory_mib":16303,"arch":"sm_120"},):
    try:
        c=f.build_run_config(m, "x", [g], 59.0, ctx=8192, mtp=True); print(json.dumps({k:c[k] for k in ("args","ctx","mtp","mode","note")}, indent=1))
    except Exception as e: print("plan error", type(e).__name__, e)
PYEOF
echo "== Qwen4 tokenizer"
ls ~/Desktop/github/projects/athanor/models/Qwen4-35B-A3B-FP8 | grep -E "vocab.json|merges.txt|^tokenizer"; ls tools | grep -i tokeniz
echo "== bench variants"
X=~/opt/strata-main/build-nemochonk/strata-nemochonk
b() { local n=$1; shift; echo "-- $n: $*"; timeout 420 env $ENVV $X --model $M --gpus 1 --ctx 8192 "$@" --bench --pp 1100 --tg 256 --repeats 2 > /tmp/st_$n.log 2>&1; grep -iE "tok/s|slots/MoE|prefill O|Loaded" /tmp/st_$n.log | tail -7 | cut -c1-230; }
ENVV="A=1" b base --mtp-dir $M --mtp-depth 2 --promote 3
ENVV="STRATA_PCIE_COLD_PREFILL=1" b cold --mtp-dir $M --mtp-depth 2 --promote 3
ENVV="STRATA_PCIE_COLD_PREFILL=1" b cold_c2048 --mtp-dir $M --mtp-depth 2 --promote 3 --chunk 2048
ENVV="STRATA_PCIE_COLD_PREFILL=1" b cold_c2048_t8 --mtp-dir $M --mtp-depth 2 --promote 3 --chunk 2048 --cpu-threads 8
ENVV="STRATA_PCIE_COLD_PREFILL=1" b cold_c2048_nomtp --mtp 0 --promote 3 --chunk 2048 --cpu-threads 8
ENVV="STRATA_PCIE_COLD_PREFILL=1" b cold_c2048_p16 --mtp-dir $M --mtp-depth 2 --promote 16 --chunk 2048 --cpu-threads 8 --vram-reserve-gb 0.5
echo ALLDONE
