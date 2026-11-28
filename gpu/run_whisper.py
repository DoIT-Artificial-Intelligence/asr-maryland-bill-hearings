# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["openai-whisper", "torch"]
# ///
"""Transcribe the 1h clips with OpenAI Whisper (reference long-form decoding).

usage: uv run run_whisper.py DATA_DIR OUT_DIR [model ...]
"""
import json, sys, time
from pathlib import Path

import torch
import whisper

data, out = Path(sys.argv[1]), Path(sys.argv[2])
models = sys.argv[3:] or ["tiny", "base", "small", "medium", "large-v3", "turbo"]
rows = [json.loads(l) for l in open(data / "manifest.jsonl")]
out.mkdir(parents=True, exist_ok=True)
for name in models:
    m = whisper.load_model(name, device="cuda")
    res = []
    for r in rows:
        t0 = time.perf_counter()
        text = m.transcribe(str(data / "audio" / f"{r['sample_id']}.flac"),
                            language="en", fp16=True)["text"].strip()
        torch.cuda.synchronize()
        res.append({"sample_id": r["sample_id"], "text": text,
                    "latency_s": round(time.perf_counter() - t0, 3), "error": None})
    with open(out / f"whisper-{name}.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in res)
    print(name, "done", sum(x["latency_s"] for x in res), flush=True)
    del m; torch.cuda.empty_cache()
