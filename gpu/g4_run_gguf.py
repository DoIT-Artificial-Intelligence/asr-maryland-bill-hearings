# /// script
# dependencies = ["requests"]
# ///
"""Nemotron 3.5 Transcribe GGUF via the NeMo-Speech.cpp server (verbatim prompt).

usage: uv run g4_run_gguf.py DATA_DIR OUT_FILE [URL]
NeMo-Speech.cpp's /v1/chat/completions takes an `input_audio` part and refuses
unknown fields, so the body differs from the vLLM client; prompt and greedy
decoding are the same.
"""
import base64, json, re, sys, time
from pathlib import Path

import requests

data, out = Path(sys.argv[1]), Path(sys.argv[2])
url = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8080/v1"
PROMPT = "Transcribe this audio with punctuation and capitalization."
model = requests.get(f"{url}/models", timeout=30).json()["data"][0]["id"]
rows = [json.loads(l) for l in open(data / "manifest.jsonl")]
res = []
for r in rows:
    audio = base64.b64encode((data / "audio" / f"{r['sample_id']}.flac").read_bytes()).decode()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "input_audio", "input_audio": {"data": audio, "format": "flac"}},
        ]}],
        "temperature": 0,
    }
    t0 = time.perf_counter()
    try:
        resp = requests.post(f"{url}/chat/completions", json=body, timeout=(30, 900))
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"] or ""
        text, err = re.sub(r"\s*<spk:\d+>\s*", " ", text).strip(), None
    except Exception as e:
        detail = getattr(getattr(e, "response", None), "text", "")
        text, err = "", f"{type(e).__name__}: {e} {detail}"[:500]
    res.append({"sample_id": r["sample_id"], "text": text,
                "latency_s": round(time.perf_counter() - t0, 3), "error": err})
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w") as f:
    f.writelines(json.dumps(x) + "\n" for x in res)
print(out.name, "model", model, "done", sum(1 for x in res if not x["error"]), "/", len(res), flush=True)
