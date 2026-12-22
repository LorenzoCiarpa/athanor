#!/bin/bash
set -e
cd $HOME/opt/strata-main
date
cmake -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=OFF -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_CUDA_COMPILER=$HOME/opt/cuda-13.5/bin/nvcc -DCUDAToolkit_ROOT=$HOME/opt/cuda-13.5
cmake --build build-q4lite --target strata -j8
date
echo BUILD_DONE
