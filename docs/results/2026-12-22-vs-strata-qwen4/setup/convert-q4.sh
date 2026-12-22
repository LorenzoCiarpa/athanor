#!/bin/bash
set -e
M=$HOME/Desktop/github/projects/athanor/models
cd $HOME/opt/llama.cpp-de66854b
date
$HOME/opt/convert-venv/bin/python convert_hf_to_gguf.py $M/Qwen4-35B-A3B-FP8 --outtype q8_0 --no-ple --outfile $M/Qwen4-35B-A3B-Q8_0-gguf/qwen4-35b-a3b-q8_0.gguf
date
$HOME/opt/convert-venv/bin/python convert_hf_to_gguf.py $M/Qwen4-35B-A3B-FP8 --outtype q8_0 --ple-only --outfile $M/Qwen4-35B-A3B-Q8_0-gguf/qwen4-35b-a3b-ple-q8_0.gguf
date
echo CONVERT_DONE
