#!/usr/bin/env bash
# DFlash2 (already launched) -> FP8 (needs CUDA 13 + FP8 download) -> signal GGUF script.
set -x
until grep -qE "RUN_DONE|SERVER_DIED" ~/run_dflash.log; do sleep 15; done
until grep -q SETUP_DONE ~/variants_setup.log; do sleep 15; done
bash ~/h100_variants_run.sh nemotron_fp8_serve.sh nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8 nemotron-3.5-transcribe-fp8-verbatim > ~/run_fp8.log 2>&1
touch ~/vllm_runs.done
