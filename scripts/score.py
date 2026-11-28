# /// script
# dependencies = ["jiwer>=3.1", "whisper-normalizer"]
# ///
"""Score every results/hyp/*.jsonl against the 1h references.

Corpus-level WER/CER (total edits / total reference words) after the Whisper
EnglishTextNormalizer, the Open ASR Leaderboard convention. Writes
results/summary.csv, results/summary.md and results/per_clip.csv.
"""
import csv, json
from pathlib import Path

import jiwer
from whisper_normalizer.english import EnglishTextNormalizer

ROOT = Path(__file__).resolve().parent.parent
norm = EnglishTextNormalizer()
refs = {r["sample_id"]: r for r in map(json.loads, open(ROOT / "data/1h/manifest.jsonl"))}
SPLITS = {"overall": lambda r: True,
          "single": lambda r: not r["overlapping_speakers"],
          "overlap": lambda r: r["overlapping_speakers"]}

summary, per_clip = [], []
for f in sorted((ROOT / "results/hyp").glob("*.jsonl")):
    model = f.stem
    hyps = {h["sample_id"]: h for h in map(json.loads, open(f))}
    missing = [s for s in refs if s not in hyps or hyps[s]["error"]]
    row = {"model": model, "n_failed": len(missing)}
    for split, keep in SPLITS.items():
        ids = [s for s, r in refs.items() if keep(r)]
        R = [norm(refs[s]["transcript"]) for s in ids]
        H = [norm(hyps.get(s, {}).get("text", "") or "") for s in ids]
        w = jiwer.process_words(R, H)
        row[f"wer_{split}"] = round(100 * w.wer, 2)
        if split == "overall":
            row["cer_overall"] = round(100 * jiwer.cer(R, H), 2)
            row.update(sub=w.substitutions, dele=w.deletions, ins=w.insertions,
                       ref_words=sum(len(x.split()) for x in R))
            for s, r_, h_ in zip(ids, R, H):
                pw = jiwer.process_words(r_, h_) if r_ else None
                per_clip.append({"model": model, "sample_id": s,
                                 "overlapping": refs[s]["overlapping_speakers"],
                                 "wer": round(100 * pw.wer, 2) if pw else None,
                                 "latency_s": hyps.get(s, {}).get("latency_s")})
    lats = [h["latency_s"] for h in hyps.values() if h.get("latency_s")]
    dur = sum(refs[s]["duration_sec"] for s in hyps if hyps[s].get("latency_s"))
    row["mean_latency_s"] = round(sum(lats) / len(lats), 2) if lats else None
    row["rtf"] = round(sum(lats) / dur, 4) if lats else None
    summary.append(row)

summary.sort(key=lambda r: r["wer_overall"])
with open(ROOT / "results/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
with open(ROOT / "results/per_clip.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(per_clip[0])); w.writeheader(); w.writerows(per_clip)

n_single = sum(1 for r in refs.values() if not r["overlapping_speakers"])
hdr = ["Model", "WER", f"WER single ({n_single})", f"WER overlap ({len(refs)-n_single})",
       "CER", "S / D / I", "Mean latency (s)", "RTF", "Failed"]
lines = ["| " + " | ".join(hdr) + " |", "|" + "|".join([":--"] + ["--:"] * (len(hdr) - 1)) + "|"]
for r in summary:
    lines.append(f"| {r['model']} | {r['wer_overall']:.2f}% | {r['wer_single']:.2f}% | "
                 f"{r['wer_overlap']:.2f}% | {r['cer_overall']:.2f}% | "
                 f"{r['sub']} / {r['dele']} / {r['ins']} | {r['mean_latency_s']} | {r['rtf']} | {r['n_failed']} |")
(ROOT / "results/summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
