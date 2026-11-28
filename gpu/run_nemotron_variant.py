# /// script
# dependencies = ["requests"]
# ///
"""Transcribe the 1h clips with one Nemotron 3.5 Transcribe variant behind an
OpenAI-compatible /v1/chat/completions server (vLLM or NeMo-Speech.cpp).

usage: uv run run_nemotron_variant.py DATA_DIR OUT_DIR --model NAME --out-name NAME [--url URL] [--no-vllm-extras]
Verbatim prompt, temperature 0, thinking off, sequential requests.
"""
import argparse, base64, json, re, time
from pathlib import Path

import requests

PROMPT = "Transcribe this audio with punctuation and capitalization."

ap = argparse.ArgumentParser()
ap.add_argument("data", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--model", required=True)
ap.add_argument("--out-name", required=True)
ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
ap.add_argument("--no-vllm-extras", action="store_true",
                help="omit vLLM-only fields (chat_template_kwargs)")
ap.add_argument("--input-audio-wav", action="store_true",
                help="NeMo-Speech.cpp style: send DATA_DIR/wav/<id>.wav as an input_audio part")
args = ap.parse_args()

rows = [json.loads(l) for l in open(args.data / "manifest.jsonl")]
args.out.mkdir(parents=True, exist_ok=True)
res = []
for r in rows:
    if args.input_audio_wav:
        audio = base64.b64encode((args.data / "wav" / f"{r['sample_id']}.wav").read_bytes()).decode()
        part = {"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}}
    else:
        audio = base64.b64encode((args.data / "audio" / f"{r['sample_id']}.flac").read_bytes()).decode()
        part = {"type": "audio_url", "audio_url": {"url": f"data:audio/flac;base64,{audio}"}}
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": [{"type": "text", "text": PROMPT}, part]}],
        "temperature": 0,
    }
    if not args.no_vllm_extras:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    t0 = time.perf_counter()
    try:
        resp = requests.post(f"{args.url}/chat/completions", json=body, timeout=(30, 900))
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"] or ""
        text, err = re.sub(r"\s*<spk:\d+>\s*", " ", text).strip(), None
    except Exception as e:
        text, err = "", f"{type(e).__name__}: {e} {getattr(getattr(e, 'response', None), 'text', '')}"[:500]
    res.append({"sample_id": r["sample_id"], "text": text,
                "latency_s": round(time.perf_counter() - t0, 3), "error": err})
    print(r["sample_id"], res[-1]["latency_s"], (err or text[:60]), flush=True)
with open(args.out / f"{args.out_name}.jsonl", "w") as f:
    f.writelines(json.dumps(x) + "\n" for x in res)
print(args.out_name, "done", sum(1 for x in res if not x["error"]), "/", len(res), flush=True)
