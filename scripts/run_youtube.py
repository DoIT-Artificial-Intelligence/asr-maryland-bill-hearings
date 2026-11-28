# /// script
# dependencies = ["youtube-transcript-api>=1.0", "pyarrow"]
# ///
"""Benchmark YouTube's own captions on the 1h clips.

usage: uv run scripts/run_youtube.py
Fetches each benchmark video's English captions, keeps the caption lines whose midpoint falls
inside the clip's [start_sec, end_sec] window, and writes results/hyp/youtube-<kind>-captions.jsonl
(kind = auto for YouTube's speech recognition, manual for uploaded captions).
Clip boundaries sit in pauses, so the midpoint rule rarely splits a caption line wrongly.
"""
import glob, json
from pathlib import Path

import pyarrow.parquet as pq
from youtube_transcript_api import YouTubeTranscriptApi

ROOT = Path(__file__).resolve().parent.parent
f = glob.glob(str(ROOT / "data/raw/1h/data/*.parquet"))[0]
clips = pq.read_table(f, columns=["sample_id", "video_id", "start_sec", "end_sec"]).to_pylist()
api = YouTubeTranscriptApi()
caps = {}  # (video_id, kind) -> snippets
for vid in sorted({c["video_id"] for c in clips}):
    for t in api.list(vid):
        if not t.language_code.startswith("en"):
            continue
        kind = "auto" if t.is_generated else "manual"
        if (vid, kind) not in caps:
            caps[(vid, kind)] = t.fetch().snippets
    print(vid, sorted(k for v, k in caps if v == vid), flush=True)

for kind in ["auto", "manual"]:
    rows = []
    for c in clips:
        sn = caps.get((c["video_id"], kind))
        if sn is None:
            rows.append({"sample_id": c["sample_id"], "text": "", "latency_s": None, "error": f"no {kind} captions"})
            continue
        text = " ".join(s.text.replace("\n", " ") for s in sn
                        if c["start_sec"] <= s.start + s.duration / 2 < c["end_sec"])
        rows.append({"sample_id": c["sample_id"], "text": text, "latency_s": None, "error": None})
    if all(r["error"] for r in rows):
        print(f"no {kind} captions for any video; skipping")
        continue
    out = ROOT / "results/hyp" / f"youtube-{kind}-captions.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(kind, sum(not r["error"] for r in rows), "/", len(rows), "->", out)
