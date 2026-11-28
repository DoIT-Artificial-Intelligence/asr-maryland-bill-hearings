#!/usr/bin/env bash
# Generic L4 job: bash l4_job.sh {parakeet-extras|whisper-large-old|whisper-en}
set -x
until nvidia-smi >/dev/null 2>&1; do sleep 10; done
sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
cd ~ && tar xzf data1h.tgz
case $1 in
  parakeet-extras)
    for m in nvidia/parakeet-tdt-1.1b nvidia/parakeet-rnnt-0.6b nvidia/parakeet-rnnt-1.1b \
             nvidia/parakeet-ctc-0.6b nvidia/parakeet-ctc-1.1b nvidia/parakeet-tdt_ctc-1.1b \
             nvidia/parakeet-tdt_ctc-110m nvidia/parakeet-unified-en-0.6b; do
      tag=${m#nvidia/}
      # Latest torch/NeMo first, then the torch 2.8 / NeMo 2.5 pin (safe loading on in both).
      uv run run_parakeet.py ~/data/1h ~/hyp $m > extra_$tag.log 2>&1 \
        || uv run run_parakeet_pinned.py ~/data/1h ~/hyp $m >> extra_$tag.log 2>&1 \
        || echo "FAILED $tag" >> extras_failed.txt
    done ;;
  whisper-large-old) uv run run_whisper.py ~/data/1h ~/hyp large-v1 large-v2 > job.log 2>&1 ;;
  whisper-en) uv run run_whisper.py ~/data/1h ~/hyp tiny.en base.en small.en medium.en > job.log 2>&1 ;;
esac
echo JOB_DONE > job.flag
