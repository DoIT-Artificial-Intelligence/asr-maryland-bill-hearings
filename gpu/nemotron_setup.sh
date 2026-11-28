#!/usr/bin/env bash
# Sets up NVIDIA Nemotron 3.5 Transcribe behind vLLM on an H100 (Deep Learning VM
# common-cu129-ubuntu-2404-nvidia-580). Mirrors youtube-to-docs/scripts/nemotron_transcribe.
set -euxo pipefail
sudo apt-get update && sudo apt-get install -y g++ ffmpeg git
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
uvx --from "huggingface_hub[hf_xet]" hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --local-dir ~/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B &
DL=$!
[ -d ~/nemo-speech ] || git clone --depth 1 https://github.com/NVIDIA-NeMo/Speech.git ~/nemo-speech
cd ~/nemo-speech
uv venv --python 3.13 .venv
UV_PROJECT_ENVIRONMENT=$PWD/.venv uv sync --extra asr --extra vllm --locked --no-install-project
uv pip install --python .venv/bin/python --no-deps -e .
uv pip install --python .venv/bin/python --no-deps av==19.0.2 opencv-python-headless==5.0.0.93
wait $DL
nohup bash ~/nemotron_serve.sh > ~/serve.log 2>&1 &
echo SETUP_DONE
