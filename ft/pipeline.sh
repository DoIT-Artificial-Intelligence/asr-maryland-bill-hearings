#!/usr/bin/env bash
# Idempotent fine-tune pipeline; runs from the VM startup-script on every boot (spot preemption safe).
export PATH=$HOME/.local/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~
[ -f ~/EVAL_DONE ] && exit 0
if ! command -v uv >/dev/null || ! command -v ffmpeg >/dev/null || [ ! -f /usr/include/python3.12/Python.h ]; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -q
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q ffmpeg python3.12-dev build-essential
  command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
fi
until nvidia-smi >/dev/null 2>&1; do sleep 10; done
NG=$(nvidia-smi -L | wc -l)
[ -f ~/ftdata/stats.json ] || uv run ~/ft/prepare_ft.py ~/ftdata >> ~/prep.log 2>&1 || exit 1
echo "BOOT $(date -u +%T) gpus=$NG" >> ~/train.log
if [ ! -f ~/run_v2/final.nemo ]; then
  uv run ~/ft/finetune.py ~/ftdata ~/run_v2 --devices $NG --max-dur 136 --epochs 6 --batch 1 --accum $((16 / NG)) --lr 5e-5 >> ~/train.log 2>&1
  echo TRAIN_EXIT=$? >> ~/train.log
fi
[ -f ~/run_v2/final.nemo ] || exit 1
CUDA_VISIBLE_DEVICES=0 uv run ~/ft/eval_nemo.py ~/bench/1h ~/run_v2/final.nemo ~/parakeet-tdt-0.6b-v2-mdft.jsonl >> ~/train.log 2>&1 && touch ~/EVAL_DONE
echo EVAL_EXIT=$? >> ~/train.log
