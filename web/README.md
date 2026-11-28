# Browser demo

The site in `site/` runs the fine-tuned model in the browser with sherpa-onnx compiled to WebAssembly.
It is published as a static Hugging Face Space: https://huggingface.co/spaces/stateofmaryland/maryland-bill-hearings-asr

## Build and run locally

1. Build the WebAssembly files: `bash web/build_wasm.sh ~/build results/onnx/int8-clean/tokens.txt`
2. Copy the build output into `site/`:
   `cp ~/build/sherpa-onnx/build-wasm-simd-vad-asr/install/bin/wasm/vad-asr/sherpa-onnx-* web/site/`
3. Serve it: `uv run python -m http.server 8765 --directory web/site`, then open http://localhost:8765

The page downloads the int8 model from the Hugging Face model repo and saves it in the browser cache.
