#!/usr/bin/env bash
# Builds NeMo-Speech.cpp (CUDA server preset) and runs Nemotron 3.5 Transcribe GGUF IQ4_NL
# (default MTP speculative decoding) through its /v1/chat/completions route.
set -x
export PATH=$HOME/.local/bin:/usr/local/cuda-12.9/bin:$PATH
export CUDACXX=/usr/local/cuda-12.9/bin/nvcc
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y libsentencepiece-dev cmake ninja-build
until grep -q SETUP_DONE ~/variants_setup.log; do sleep 15; done
cd ~/NeMo-Speech.cpp
git submodule update --init --depth 1 llama.cpp third_party/cpp-httplib
scripts/configure.sh cuda-server && cmake --build --preset cuda-server -j 16 || { echo BUILD_FAILED; exit 1; }
BIN=$(find ~/NeMo-Speech.cpp/build* -type f -name nemo-speech -perm -u+x | head -1)
echo "BIN=$BIN"
mkdir -p ~/data/1h/wav
for f in ~/data/1h/audio/*.flac; do b=$(basename $f .flac); [ -f ~/data/1h/wav/$b.wav ] || ffmpeg -loglevel error -i $f -ar 16000 -ac 1 -c:a pcm_s16le ~/data/1h/wav/$b.wav; done
# wait until no vLLM server is on the GPU
until [ -f ~/vllm_runs.done ]; do sleep 15; done; while pgrep -f "vllm serve" >/dev/null; do sleep 15; done
"$BIN" serve --asr-model ~/gguf/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf --host 127.0.0.1 --port 8080 > ~/serve_gguf.log 2>&1 &
pid=$!
for i in $(seq 1 120); do curl -sf localhost:8080/ready >/dev/null && break; kill -0 $pid || { echo SERVER_DIED; exit 1; }; sleep 10; done
uv run ~/run_nemotron_variant.py ~/data/1h ~/hyp --model salm --out-name nemotron-3.5-transcribe-gguf-iq4nl-verbatim \
  --url http://127.0.0.1:8080/v1 --no-vllm-extras --input-audio-wav > ~/client_gguf.log 2>&1
kill $pid
echo GGUF_DONE
