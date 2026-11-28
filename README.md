# ASR benchmark for Maryland bill hearings

This repository tests how well speech-to-text models transcribe Maryland General Assembly committee hearings. It also fine-tunes a small open model that runs on a laptop.

Automatic speech recognition (ASR) means software that turns speech into text.

**[Try the model in your browser.](https://huggingface.co/spaces/stateofmaryland/maryland-bill-hearings-asr)** Your audio stays on your device.

## Main results

We tested models on the 1-hour benchmark set of the [Maryland bill hearings dataset](https://huggingface.co/datasets/stateofmaryland/maryland-bill-hearings). The set has 30 clips from 10 hearings.

- **Word error rate (WER)** is the share of words a model gets wrong. Lower is better.
- **Real-time factor (RTF)** is processing time divided by audio length. An RTF of 0.05 means 1 hour of audio takes 3 minutes.

| Model | WER | WER single (24) | WER overlap (6) | CER | S / D / I | Mean latency (s) | RTF | Failed |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| mai-transcribe-2 | 1.02% | 1.08% | 0.82% | 0.58% | 45 / 19 / 33 | 2.3 | 0.019 | 0 |
| nemotron-3.5-transcribe-verbatim | 2.81% | 2.59% | 3.64% | 1.55% | 98 / 92 / 76 | 1.13 | 0.0093 | 0 |
| nemotron-3.5-transcribe-gguf-iq4nl-verbatim | 3.03% | 2.80% | 3.89% | 1.69% | 117 / 97 / 73 | 0.8 | 0.0066 | 0 |
| parakeet-tdt-0.6b-v2-mdft | 3.06% | 2.50% | 5.23% | 1.86% | 107 / 91 / 92 | 0.22 | 0.0018 | 0 |
| model-x | 3.12% | 2.82% | 4.30% | 1.93% | 110 / 121 / 65 | 3.85 | 0.0318 | 0 |
| gemini-3.5-transcribe | 3.26% | 2.74% | 5.28% | 2.07% | 103 / 101 / 105 | 4.89 | 0.0404 | 0 |
| parakeet-tdt-0.6b-v2-mdft-onnx-int8-cpu | 3.39% | 3.03% | 4.76% | 2.01% | 125 / 119 / 77 | 6.27 | 0.0517 | 0 |
| youtube-auto-captions | 5.04% | 4.72% | 6.30% | 3.54% | 157 / 199 / 122 | None | None | 0 |
| parakeet-tdt-0.6b-v2 | 5.52% | 4.69% | 8.71% | 3.66% | 116 / 368 / 39 | 0.51 | 0.0042 | 0 |
| whisper-medium.en | 6.25% | 5.91% | 7.53% | 4.14% | 178 / 319 / 95 | 14.73 | 0.1215 | 0 |
| whisper-large-v3 | 10.37% | 9.13% | 15.16% | 8.44% | 96 / 350 / 537 | 31.04 | 0.2561 | 0 |

Selected rows. See [results/summary.md](results/summary.md) for all 32 models and runs. "model-x" is an early-access model we can't name.

Key findings:

- Our fine-tuned model (`parakeet-tdt-0.6b-v2-mdft`) cuts errors from 5.52% to 3.06%. It matches models more than 50 times its size.
- On a laptop CPU, the compressed (int8) version scores 3.39%. It transcribes 1 hour of audio in about 3 minutes.
- YouTube's automatic captions score 5.04%. Our fine-tuned model makes about 40% fewer errors. Captions come from `scripts/run_youtube.py`, which cuts each video's captions to the clip's time window.
- The fine-tuned model still struggles most when people talk over each other ("overlap" column).

## How we kept the test fair

The benchmark clips also appear in the dataset's 100-hour set. We removed every hearing in the benchmark from the training data. We also held out 3 more hearings to check progress during training. No benchmark hearing was used for training.

## Repository layout

| Folder | What it holds |
|:--|:--|
| `scripts/` | Download data, call API models, get YouTube captions, and score results |
| `gpu/` | Run open models (Whisper, Parakeet, Nemotron) on cloud GPUs |
| `ft/` | Fine-tune Parakeet, export it for CPU, and test it |
| `results/` | Transcripts from every model (`hyp/`), scores, and training logs |
| `web/` | The browser demo (runs the model with WebAssembly) and its build script |
| `gradio-app/` | A server version of the demo, for Hugging Face plans that host Gradio apps |

## Reproduce the results

You need [uv](https://docs.astral.sh/uv/). Each script lists its own dependencies, so uv installs them for you.

1. Download the benchmark audio: `uv run scripts/prepare_data.py`
2. Transcribe with a model. For example: `uv run scripts/run_api.py mai-transcribe-2`
3. Score every model in `results/hyp/`: `uv run scripts/score.py`

API models read their keys from environment variables. See the top of each script.

### Fine-tune the model

1. Build the training data on a GPU machine: `uv run ft/prepare_ft.py ~/ftdata`
2. Train: `uv run ft/finetune.py ~/ftdata ~/run --devices 8 --batch 1 --accum 2 --max-dur 136`
3. Test on the benchmark: `uv run ft/eval_nemo.py data/1h ~/run/final.nemo out.jsonl`

We trained on 8 NVIDIA H100 GPUs for about 35 minutes. `ft/pipeline.sh` runs every step and resumes after an interruption.

### Run the model on a laptop CPU

1. Export to ONNX: `uv run ft/export_onnx.py final.nemo onnx/`
2. Transcribe the benchmark: `uv run ft/eval_onnx.py onnx/ out.jsonl --int8`

## How we score

We use the same text cleanup as the Open ASR Leaderboard before counting errors. It removes differences in case and punctuation. It also standardizes spellings like numbers.

## License

The code is released under the [MIT License](LICENSE). The dataset is CC0.

The fine-tuned model is published at [stateofmaryland/parakeet-tdt-0.6b-v2-maryland-bill-hearings](https://huggingface.co/stateofmaryland/parakeet-tdt-0.6b-v2-maryland-bill-hearings). It is based on [nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), so it uses the same CC-BY-4.0 license.
