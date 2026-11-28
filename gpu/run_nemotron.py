# /// script
# dependencies = ["requests"]
# ///
"""Transcribe the 1h clips with Nemotron 3.5 Transcribe via a local vLLM server.

usage: uv run run_nemotron.py DATA_DIR OUT_DIR [URL]
Writes nemotron-3.5-transcribe-{verbatim,clean}.jsonl (sequential requests).
"""
import base64, json, re, sys, time
from pathlib import Path

import requests

data, out = Path(sys.argv[1]), Path(sys.argv[2])
url = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8000/v1"
PROMPTS = {
    "verbatim": "Transcribe this audio with punctuation and capitalization.",
    # youtube-to-docs NEMOTRON_PROMPT without speaker tags.
    "clean": ("Transcribe this audio with punctuation and capitalization. Omit fillers "
              "and accidental repetitions; keep the remaining spoken wording unchanged. "
              "Write numbers as digits and use standard abbreviations."),
}
rows = [json.loads(l) for l in open(data / "manifest.jsonl")]
out.mkdir(parents=True, exist_ok=True)
for tag, prompt in PROMPTS.items():
    res = []
    for r in rows:
        audio = base64.b64encode((data / "audio" / f"{r['sample_id']}.flac").read_bytes()).decode()
        body = {
            "model": "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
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
    with open(out / f"nemotron-3.5-transcribe-{tag}.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in res)
    print(tag, "done", sum(1 for x in res if not x["error"]), "/", len(res), flush=True)
