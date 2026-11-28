# /// script
# dependencies = ["huggingface_hub", "pyarrow"]
# ///
"""Download the 1h config and write FLAC clips + a JSONL manifest of references."""
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "1h"
(OUT / "audio").mkdir(parents=True, exist_ok=True)

path = hf_hub_download(
    "stateofmaryland/maryland-bill-hearings",
    "1h/data/test-00000-of-00001.parquet",
    repo_type="dataset",
    local_dir=ROOT / "data" / "raw",
)
cols = ["audio", "transcript", "overlapping_speakers", "sample_id", "video_id",
        "committee", "duration_sec"]
table = pq.read_table(path, columns=cols).to_pylist()
with open(OUT / "manifest.jsonl", "w") as f:
    for row in table:
        audio = row.pop("audio")
        (OUT / "audio" / f"{row['sample_id']}.flac").write_bytes(audio["bytes"])
        f.write(json.dumps(row) + "\n")
print(f"{len(table)} clips, {sum(r['duration_sec'] for r in table)/60:.1f} min")
