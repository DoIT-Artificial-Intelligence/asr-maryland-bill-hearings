#!/usr/bin/env bash
# Builds NeMo-Speech.cpp (CUDA server preset) from main for the GGUF variants.
set -euxo pipefail
sudo apt-get install -y ninja-build libsentencepiece-dev
export PATH=/usr/local/cuda-13.0/bin:$PATH
[ -d ~/nemo-speech-cpp ] || git clone https://github.com/NVIDIA/NeMo-Speech.cpp.git ~/nemo-speech-cpp
cd ~/nemo-speech-cpp
git rev-parse HEAD
git submodule update --init llama.cpp third_party/cpp-httplib
CUDACXX=/usr/local/cuda-13.0/bin/nvcc scripts/configure.sh cuda-server
cmake --build --preset cuda-server
find . -path '*bin/nemo-speech' -type f
echo BUILD_DONE
