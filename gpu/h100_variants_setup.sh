#!/usr/bin/env bash
# H100: CUDA 13 toolkit (nvcc for FlashInfer FP8 kernels), Nemotron FP8 / DFlash2 / GGUF
# downloads, and a CUDA build of NeMo-Speech.cpp.
set -x
export PATH=$HOME/.local/bin:$PATH
HF="uvx --from huggingface_hub[hf_xet] hf"
$HF download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8 --local-dir ~/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8 > ~/dl_fp8.log 2>&1 &
$HF download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-DFlash2 --local-dir ~/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-DFlash2 > ~/dl_dflash.log 2>&1 &
$HF download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF \
  NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf \
  --local-dir ~/gguf > ~/dl_gguf.log 2>&1 &
# CUDA 13 toolkit from NVIDIA's apt repo (keeps the image's 12.9 in place).
wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
sudo dpkg -i /tmp/cuda-keyring.deb
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y cuda-toolkit-13-0 cmake ninja-build
ls -d /usr/local/cuda-13.0 && /usr/local/cuda-13.0/bin/nvcc --version | tail -1
# NeMo-Speech.cpp (GGML + CUDA)
[ -d ~/NeMo-Speech.cpp ] || git clone --depth 1 https://github.com/NVIDIA/NeMo-Speech.cpp.git ~/NeMo-Speech.cpp
wait
echo DOWNLOADS_DONE
echo SETUP_DONE
