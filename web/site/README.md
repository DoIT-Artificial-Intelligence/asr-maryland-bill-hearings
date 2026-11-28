---
title: Maryland Bill Hearings Speech-to-Text
emoji: 🏛️
colorFrom: red
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
models:
- stateofmaryland/parakeet-tdt-0.6b-v2-maryland-bill-hearings
datasets:
- stateofmaryland/maryland-bill-hearings
short_description: Turn Maryland hearing recordings into text in your browser
---

# Maryland bill hearings speech-to-text

Try the [fine-tuned Parakeet model](https://huggingface.co/stateofmaryland/parakeet-tdt-0.6b-v2-maryland-bill-hearings) on your own recordings.
The model runs in your browser with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) compiled to WebAssembly, so audio never leaves your device.

The WebAssembly files are built with `web/build_wasm.sh` in the [benchmark repository](https://github.com/DoIT-Artificial-Intelligence/asr-maryland-bill-hearings).
