#!/usr/bin/env bash
# Sets up Nemotron 3.5 Transcribe NVFP4 (vLLM) and GGUF NVFP4 (NeMo-Speech.cpp) on a
# G4 (RTX PRO 6000 Blackwell) Deep Learning VM (common-cu129-ubuntu-2404-nvidia-580).
set -euxo pipefail
export PATH=$HOME/.local/bin:$PATH
sudo apt-get update && sudo apt-get install -y g++ ffmpeg git cmake build-essential
# CUDA 13 toolkit (nvcc) for FlashInfer's quantized kernels; the 580 driver supports CUDA 13.
if [ ! -x /usr/local/cuda-13.0/bin/nvcc ]; then
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update
  sudo apt-get install -y cuda-toolkit-13-0
fi
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
uvx --from "huggingface_hub[hf_xet]" hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4 \
  --local-dir ~/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4 > ~/dl_nvfp4.log 2>&1 &
uvx --from "huggingface_hub[hf_xet]" hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF \
  NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4.gguf NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf \
  --local-dir ~/gguf > ~/dl_gguf.log 2>&1 &
[ -d ~/nemo-speech ] || git clone --depth 1 https://github.com/NVIDIA-NeMo/Speech.git ~/nemo-speech
cd ~/nemo-speech
uv venv --python 3.13 .venv
UV_PROJECT_ENVIRONMENT=$PWD/.venv uv sync --extra asr --extra vllm --locked --no-install-project
uv pip install --python .venv/bin/python --no-deps -e .
uv pip install --python .venv/bin/python --no-deps av==19.0.2 opencv-python-headless==5.0.0.93
.venv/bin/python -c "import vllm; print('vllm', vllm.__version__)"
git -C ~/nemo-speech rev-parse HEAD
wait
echo SETUP_DONE
