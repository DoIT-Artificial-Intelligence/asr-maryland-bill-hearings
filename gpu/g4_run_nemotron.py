# /// script
# dependencies = ["requests"]
# ///
"""Nemotron 3.5 Transcribe (verbatim prompt) against an OpenAI-compatible server.

usage: uv run g4_run_nemotron.py DATA_DIR OUT_FILE MODEL_NAME [URL]
Sequential requests, same body/prompt as gpu/run_nemotron.py's verbatim run.
"""
import base64, json, re, sys, time
from pathlib import Path

import requests

data, out, model = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
url = sys.argv[4] if len(sys.argv) > 4 else "http://127.0.0.1:8000/v1"
PROMPT = "Transcribe this audio with punctuation and capitalization."
rows = [json.loads(l) for l in open(data / "manifest.jsonl")]
res = []
for r in rows:
    audio = base64.b64encode((data / "audio" / f"{r['sample_id']}.flac").read_bytes()).decode()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "audio_url", "audio_url": {"url": f"data:audio/flac;base64,{audio}"}},
        ]}],
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    try:
        resp = requests.post(f"{url}/chat/completions", json=body, timeout=(30, 900))
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"] or ""
        text, err = re.sub(r"\s*<spk:\d+>\s*", " ", text).strip(), None
    except Exception as e:
        text, err = "", f"{type(e).__name__}: {e}"[:500]
    res.append({"sample_id": r["sample_id"], "text": text,
                "latency_s": round(time.perf_counter() - t0, 3), "error": err})
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w") as f:
    f.writelines(json.dumps(x) + "\n" for x in res)
print(out.name, "done", sum(1 for x in res if not x["error"]), "/", len(res), flush=True)
