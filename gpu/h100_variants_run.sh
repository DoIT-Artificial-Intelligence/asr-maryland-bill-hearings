#!/usr/bin/env bash
# Runs one vLLM variant: start server script, wait for readiness, transcribe, stop server.
# usage: h100_variants_run.sh SERVE_SCRIPT SERVED_MODEL OUT_NAME
set -x
export PATH=$HOME/.local/bin:$PATH
serve=$1; model=$2; name=$3
nohup bash ~/$serve > ~/serve_$name.log 2>&1 &
pid=$!
for i in $(seq 1 180); do  # up to 45 min for kernel compiles
  curl -sf localhost:8000/v1/models >/dev/null && break
  kill -0 $pid 2>/dev/null || { echo "SERVER_DIED $name"; exit 1; }
  sleep 15
done
uv run ~/run_nemotron_variant.py ~/data/1h ~/hyp --model "$model" --out-name "$name" > ~/client_$name.log 2>&1
kill $pid; sleep 10; pkill -f "vllm serve" ; sleep 10
echo "RUN_DONE $name"
