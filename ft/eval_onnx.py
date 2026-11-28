# /// script
# requires-python = ">=3.10"
# dependencies = ["sherpa-onnx", "soundfile", "numpy"]
# ///
"""Transcribe the 1h benchmark on CPU with a sherpa-onnx Parakeet TDT export.

usage: uv run ft/eval_onnx.py ONNX_DIR OUT.jsonl [--int8] [--threads N]
Same output format as the other runners (sample_id, text, latency_s, error).
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("onnx_dir"); ap.add_argument("out")
ap.add_argument("--int8", action="store_true"); ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
d, sfx = Path(a.onnx_dir), (".int8.onnx" if a.int8 else ".onnx")
rec = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=str(d / f"encoder{sfx}"), decoder=str(d / f"decoder{sfx}"), joiner=str(d / f"joiner{sfx}"),
    tokens=str(d / "tokens.txt"), num_threads=a.threads, model_type="nemo_transducer",
    decoding_method="greedy_search")
res, audio_s = [], 0.0
for r in map(json.loads, open(ROOT / "data/1h/manifest.jsonl")):
    wav, sr = sf.read(ROOT / "data/1h/audio" / f"{r['sample_id']}.flac", dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    audio_s += len(wav) / sr
    t0 = time.perf_counter()
    s = rec.create_stream(); s.accept_waveform(sr, wav); rec.decode_stream(s)
    res.append({"sample_id": r["sample_id"], "text": s.result.text.strip(),
                "latency_s": round(time.perf_counter() - t0, 3), "error": None})
Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in res))
tot = sum(x["latency_s"] for x in res)
print(f"EVAL_ONNX_DONE {a.out} compute={tot:.1f}s audio={audio_s:.0f}s rtf={tot / audio_s:.4f} threads={a.threads}")
