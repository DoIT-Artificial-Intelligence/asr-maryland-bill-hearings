#!/usr/bin/env bash
# Fine-tune VM setup + data prep.
set -x
sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q ffmpeg python3.12-dev build-essential
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
uv run ~/ft/prepare_ft.py ~/ftdata > ~/prep.log 2>&1 && echo PREP_DONE >> ~/prep.log
# warm the NeMo env in parallel-safe order after prep
uv run ~/ft/finetune.py --help > ~/env.log 2>&1; echo ENV_EXIT=$? >> ~/env.log
echo SETUP_DONE
