#!/usr/bin/env bash
# Nemotron 3.5 Transcribe BF16 with the DFlash2 draft model (instead of MTP), per the DFlash2
# card: dflash spec config (7 tokens, the card's recommended start), no --middleware, CTC
# timestamps disabled, V2 model runner.
set -euo pipefail
cd ~/nemo-speech
export PATH=$PWD/.venv/bin:/usr/local/cuda/bin:$PATH
export VLLM_PLUGINS=nemo_speechlm
export VLLM_MAX_AUDIO_DECODE_DURATION_S=3600
export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=180
unset VLLM_USE_V2_MODEL_RUNNER
exec .venv/bin/vllm serve ~/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --served-model-name nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
  --host 127.0.0.1 --port 8000 \
  --trust-remote-code --dtype bfloat16 --gpu-memory-utilization 0.94 \
  --max-model-len 65536 --max-num-batched-tokens 4096 --max-num-seqs 192 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --use-replayssm --mamba-backend flashinfer --mamba-cache-mode none \
  --mm-processor-cache-gb 0 --no-async-scheduling \
  --limit-mm-per-prompt '{"audio":{"count":6,"length":120000000}}' \
  --speculative-config "{\"method\":\"dflash\",\"num_speculative_tokens\":7,\"model\":\"$HOME/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-DFlash2\"}" \
  --hf-overrides '{"ctc_timestamps":{"enabled":false}}' \
  --reasoning-parser nemotron_v3 \
  --trust-request-mm-kwargs
