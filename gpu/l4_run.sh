#!/usr/bin/env bash
set -x
export PATH=$HOME/.local/bin:$PATH
sudo apt-get update && sudo apt-get install -y ffmpeg
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
cd ~
uv run run_parakeet.py ~/data/1h ~/hyp > parakeet.log 2>&1
uv run run_whisper.py ~/data/1h ~/hyp > whisper.log 2>&1
echo ALL_DONE > done.flag
