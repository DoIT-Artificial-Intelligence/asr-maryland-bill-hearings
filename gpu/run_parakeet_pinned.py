# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["nemo_toolkit[asr]==2.5.3", "torch==2.8.0", "torchaudio==2.8.0", "pyarrow<20", "datasets<4"]
# ///
"""Parakeet runner pinned to torch 2.8 / NeMo 2.5 (torch 2.15 safe loader rejects the v3 checkpoint).

usage: uv run run_parakeet.py DATA_DIR OUT_DIR [hf_model ...]
"""
import json, sys, time
from pathlib import Path

import torch
import nemo.collections.asr as nemo_asr

data, out = Path(sys.argv[1]), Path(sys.argv[2])
models = sys.argv[3:] or ["nvidia/parakeet-tdt-0.6b-v2", "nvidia/parakeet-tdt-0.6b-v3"]
rows = [json.loads(l) for l in open(data / "manifest.jsonl")]
out.mkdir(parents=True, exist_ok=True)
for name in models:
    m = nemo_asr.models.ASRModel.from_pretrained(name).cuda().eval()
    if m.cfg.get("validation_ds") is None:  # some checkpoints (unified-en) ship without it
        from omegaconf import open_dict
        with open_dict(m.cfg):
            m.cfg.validation_ds = {}
    res = []
    for r in rows:
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            hyp = m.transcribe([str(data / "audio" / f"{r['sample_id']}.flac")], verbose=False)[0]
        torch.cuda.synchronize()
        res.append({"sample_id": r["sample_id"], "text": getattr(hyp, "text", hyp),
                    "latency_s": round(time.perf_counter() - t0, 3), "error": None})
    tag = name.split("/")[-1]
    with open(out / f"{tag}.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in res)
    print(tag, "done", sum(x["latency_s"] for x in res), flush=True)
    del m; torch.cuda.empty_cache()
