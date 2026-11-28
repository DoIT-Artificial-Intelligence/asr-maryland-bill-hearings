#!/usr/bin/env bash
# G4 (RTX PRO 6000 Blackwell) end-to-end: setup -> NVFP4 vLLM run -> build NeMo-Speech.cpp -> GGUF NVFP4 run.
# Not run yet (no G4 capacity at the time); kept for a future NVFP4 benchmark.
set -x
export PATH=$HOME/.local/bin:$PATH
bash ~/g4_setup.sh > ~/setup.log 2>&1 || { echo SETUP_FAILED; exit 1; }
until [ -f ~/data/1h/manifest.jsonl ]; do sleep 10; done
bash ~/g4_build_cpp.sh > ~/build.log 2>&1 &
build=$!
bash ~/g4_serve_nvfp4.sh > ~/serve_nvfp4.log 2>&1 &
pid=$!
for i in $(seq 1 240); do curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $pid || { echo NVFP4_SERVER_DIED; break; }; sleep 15; done
if curl -sf localhost:8000/v1/models >/dev/null; then
  uv run ~/g4_run_nemotron.py ~/data/1h ~/hyp/nemotron-3.5-transcribe-nvfp4-verbatim.jsonl nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4 > ~/client_nvfp4.log 2>&1
  echo NVFP4_EXIT=$?
fi
kill $pid; sleep 20; pkill -f "vllm serve"
wait $build; echo BUILD_EXIT=$?
BIN=$(find ~/nemo-speech-cpp -type f -name nemo-speech -perm -u+x | head -1)
"$BIN" serve --asr-model ~/gguf/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4.gguf --host 127.0.0.1 --port 8080 > ~/serve_gguf.log 2>&1 &
gp=$!
for i in $(seq 1 120); do curl -sf localhost:8080/v1/models >/dev/null && break; kill -0 $gp || { echo GGUF_SERVER_DIED; exit 1; }; sleep 10; done
uv run ~/g4_run_gguf.py ~/data/1h ~/hyp/nemotron-3.5-transcribe-gguf-nvfp4-verbatim.jsonl > ~/client_gguf.log 2>&1
echo GGUF_EXIT=$?
kill $gp
echo G4_ALL_DONE
