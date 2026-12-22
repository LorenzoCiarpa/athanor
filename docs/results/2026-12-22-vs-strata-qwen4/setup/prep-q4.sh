#!/bin/bash
set -e
G=$HOME/Desktop/github/projects/athanor/models/Qwen4-35B-A3B-Q8_0-gguf
O=$HOME/opt/strata-q4
PY=$HOME/opt/strata/terminal/.venv/bin/python
cd $HOME/opt/strata-main/terminal/tools
date
$PY qwen4_split_gguf.py --gguf $G/qwen4-35b-a3b-q8_0.gguf --out $O/qwen4-35b-a3b-trunk40.gguf
date
$PY iq_pack.py --gguf $O/qwen4-35b-a3b-trunk40.gguf --out $O/pack-trunk40 --compat-bf16
date
$PY make_profile.py --no-base --n-layer 40 --n-expert 256 --out $O/expert-profile.bin
date
echo PREP_DONE
