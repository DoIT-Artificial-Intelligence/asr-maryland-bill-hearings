# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["nemo_toolkit[asr]>=2.4", "torch"]
# ///
"""Transcribe the 1h benchmark with a .nemo checkpoint; same loop as gpu/run_parakeet.py.

usage: uv run eval_nemo.py DATA_DIR MODEL.nemo OUT.jsonl
"""
import json, sys, time
from pathlib import Path

import torch
import nemo.collections.asr as nemo_asr

data, ckpt, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
m = nemo_asr.models.ASRModel.restore_from(ckpt).cuda().eval()
res = []
for r in map(json.loads, open(data / "manifest.jsonl")):
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        hyp = m.transcribe([str(data / "audio" / f"{r['sample_id']}.flac")], verbose=False)[0]
    torch.cuda.synchronize()
    res.append({"sample_id": r["sample_id"], "text": getattr(hyp, "text", hyp),
                "latency_s": round(time.perf_counter() - t0, 3), "error": None})
out.write_text("".join(json.dumps(x) + "\n" for x in res))
print("EVAL_DONE", out, sum(x["latency_s"] for x in res), flush=True)
