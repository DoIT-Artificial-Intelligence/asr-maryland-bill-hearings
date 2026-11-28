# /// script
# dependencies = ["huggingface_hub[hf_xet]", "pyarrow", "soundfile", "numpy"]
# ///
"""Build NeMo train/val manifests from the 100h config, holding out every hearing in 1h.

usage: uv run prepare_ft.py OUT_DIR
Writes OUT_DIR/wav/*.wav (16 kHz mono), train.jsonl, val.jsonl, stats.json.
Split is by video_id so no hearing appears in more than one of train / val / 1h benchmark.
"""
import json, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

out = Path(sys.argv[1]); (out / "wav").mkdir(parents=True, exist_ok=True)
repo = Path(snapshot_download("stateofmaryland/maryland-bill-hearings", repo_type="dataset",
                              allow_patterns=["1h/*", "100h/*"], local_dir=out / "raw"))
cols = ["sample_id", "video_id", "transcript", "duration_sec", "overlapping_speakers"]
bench = pq.read_table(next((repo / "1h/data").glob("*.parquet")), columns=cols).to_pylist()
bench_vids = {r["video_id"] for r in bench}
bench_ids = {r["sample_id"] for r in bench}

def convert(path_row):
    sid, audio = path_row
    dst = out / "wav" / f"{sid}.wav"
    if not dst.exists():
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", "pipe:0", "-ar", "16000", "-ac", "1",
                        "-c:a", "pcm_s16le", str(dst)], input=audio, check=True)
    return dst

rows, overlap_ids = [], 0
for shard in sorted((repo / "100h/data").glob("*.parquet")):
    t = pq.read_table(shard, columns=cols + ["audio"]).to_pylist()
    keep = []
    for r in t:
        overlap_ids += r["sample_id"] in bench_ids
        if r["video_id"] in bench_vids or not (r["transcript"] or "").strip():
            continue
        keep.append(r)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(convert, [(r["sample_id"], r["audio"]["bytes"]) for r in keep]))
    for r in keep:
        r.pop("audio"); rows.append(r)
    print(shard.name, len(rows), flush=True)

vids = sorted({r["video_id"] for r in rows}); random.Random(0).shuffle(vids)
val_vids = set(vids[: max(2, len(vids) // 20)])
splits = {"train": [], "val": []}
for r in rows:
    splits["val" if r["video_id"] in val_vids else "train"].append(
        {"audio_filepath": str(out / "wav" / f"{r['sample_id']}.wav"), "duration": r["duration_sec"],
         "text": r["transcript"].strip(), "video_id": r["video_id"]})
for k, v in splits.items():
    with open(out / f"{k}.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in v)
durs = sorted(r["duration_sec"] for r in rows)
stats = {"bench_videos": len(bench_vids), "bench_sample_ids_in_100h": overlap_ids,
         "videos_total": len(vids), "val_videos": len(val_vids),
         "train_clips": len(splits["train"]), "val_clips": len(splits["val"]),
         "train_hours": round(sum(x["duration"] for x in splits["train"]) / 3600, 2),
         "val_hours": round(sum(x["duration"] for x in splits["val"]) / 3600, 2),
         "dur_p50": durs[len(durs) // 2], "dur_p95": durs[int(len(durs) * .95)], "dur_max": durs[-1]}
json.dump(stats, open(out / "stats.json", "w"), indent=1); print(json.dumps(stats))
