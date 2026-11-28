# /// script
# dependencies = ["google-genai", "requests"]
# ///
"""Transcribe the 1h clips with an API model.

usage: uv run scripts/run_api.py {mai-transcribe-2,gemini-3.5-transcribe,model-x} [--workers N]
"model-x" is an early-access Gemini model; set MODEL_X_ID to its model name to run it.
Writes results/hyp/<model>.jsonl (sample_id, text, latency_s, error).
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "1h"


def mai(path: Path, model: str = "mai-transcribe-2") -> str:
    endpoint = os.environ["AZURE_TRANSCRIPTION_ENDPOINT"].rstrip("/")
    definition = {
        "locales": ["en-US"],
        "enhancedMode": {"enabled": True, "model": model},
    }
    with open(path, "rb") as f:
        r = requests.post(
            f"{endpoint}/speechtotext/transcriptions:transcribe",
            params={"api-version": "2025-10-15"},
            headers={"Ocp-Apim-Subscription-Key": os.environ["AZURE_TRANSCRIPTION_API_KEY"]},
            files={
                "audio": (path.name, f, "audio/flac"),
                "definition": (None, json.dumps(definition), "application/json"),
            },
            timeout=(30, 600),
        )
    r.raise_for_status()
    d = r.json()
    if d.get("combinedPhrases"):
        return " ".join(p["text"] for p in d["combinedPhrases"])
    return " ".join(p["text"] for p in d.get("phrases", []))


_gclient = None


def gemini(path: Path, model: str) -> str:
    global _gclient
    from google import genai
    from google.genai import types

    if _gclient is None:
        _gclient = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options={"api_version": "v1beta"},
        )
    resp = _gclient.models.generate_content(
        model=model,
        contents=[types.Content(role="user", parts=[
            types.Part.from_bytes(mime_type="audio/flac", data=path.read_bytes())])],
        config=types.GenerateContentConfig(
            audio_transcription_config=types.AudioTranscriptionConfig(language_codes=["en-US"]),
        ),
    )
    parts = resp.candidates[0].content.parts or []
    out = []
    for p in parts:
        t = getattr(p, "audio_transcription", None)
        out.append((t.text if t and t.text else p.text) or "")
    return " ".join(s.strip() for s in out if s and s.strip())


MODELS = {
    "mai-transcribe-2": lambda p: mai(p, "mai-transcribe-2"),
    "gemini-3.5-transcribe": lambda p: gemini(p, "gemini-3.5-transcribe"),
    "model-x": lambda p: gemini(p, os.environ["MODEL_X_ID"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(DATA / "manifest.jsonl")][: args.limit]
    fn = MODELS[args.model]

    def run(row):
        path = DATA / "audio" / f"{row['sample_id']}.flac"
        for attempt in range(4):
            t0 = time.perf_counter()
            try:
                text = fn(path)
                return {"sample_id": row["sample_id"], "text": text,
                        "latency_s": round(time.perf_counter() - t0, 3), "error": None}
            except Exception as e:  # retry transient failures
                err = f"{type(e).__name__}: {e}"[:500]
                time.sleep(2 ** attempt * 3)
        return {"sample_id": row["sample_id"], "text": "", "latency_s": None, "error": err}

    out = ROOT / "results" / "hyp" / f"{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(run, rows))
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    errs = [r for r in results if r["error"]]
    print(f"{args.model}: {len(results)-len(errs)}/{len(results)} ok -> {out}")
    for r in errs[:3]:
        print("  ERR", r["sample_id"], r["error"])


if __name__ == "__main__":
    main()
