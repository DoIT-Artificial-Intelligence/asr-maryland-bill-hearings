#!/usr/bin/env bash
# Build sherpa-onnx (VAD + offline ASR) for WebAssembly, for the browser demo in web/.
# usage: bash web/build_wasm.sh BUILD_DIR TOKENS_TXT
# Uses emsdk 4.0.23 and sherpa-onnx v2.0.3 (the versions sherpa-onnx's CI uses).
# Two flag changes from upstream: export FS so the page can load model files fetched from
# Hugging Face at runtime, and allow up to 4 GB of wasm memory for the 623 MB encoder.
set -ex
B=$1; TOK=$(realpath "$2")
mkdir -p "$B" && cd "$B"
[ -d emsdk ] || git clone -q --depth 1 https://github.com/emscripten-core/emsdk.git
(cd emsdk && ./emsdk install 4.0.23 && ./emsdk activate 4.0.23)
source emsdk/emsdk_env.sh
[ -d sherpa-onnx ] || git clone -q --depth 1 --branch v2.0.3 https://github.com/k2-fsa/sherpa-onnx.git
cd sherpa-onnx
A=wasm/vad-asr/assets
[ -f $A/silero_vad.onnx ] || curl -sL -o $A/silero_vad.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
cp "$TOK" $A/tokens.txt   # CMake requires it; the model itself is fetched at runtime
grep -q "'FS'" wasm/vad-asr/CMakeLists.txt || sed -i "s/EXPORTED_RUNTIME_METHODS=\['ccall',/EXPORTED_RUNTIME_METHODS=['FS','ccall',/" wasm/vad-asr/CMakeLists.txt
grep -q MAXIMUM_MEMORY wasm/vad-asr/CMakeLists.txt || sed -i 's/-s ALLOW_MEMORY_GROWTH=1/-s ALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB/' wasm/vad-asr/CMakeLists.txt
sed -i 's/make -j2/make -j16/' build-wasm-simd-vad-asr.sh
./build-wasm-simd-vad-asr.sh
ls -lh build-wasm-simd-vad-asr/install/bin/wasm/vad-asr
