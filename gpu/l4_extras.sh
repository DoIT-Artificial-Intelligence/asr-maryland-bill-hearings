#!/usr/bin/env bash
# Extra Whisper / Parakeet variants, after the main L4 queue and the Parakeet v3 retry.
export PATH=$HOME/.local/bin:$PATH
until grep -q V3_EXIT ~/parakeet_v3.log 2>/dev/null; do sleep 20; done
for m in nvidia/parakeet-tdt-1.1b nvidia/parakeet-rnnt-0.6b nvidia/parakeet-rnnt-1.1b \
         nvidia/parakeet-ctc-0.6b nvidia/parakeet-ctc-1.1b nvidia/parakeet-tdt_ctc-1.1b \
         nvidia/parakeet-tdt_ctc-110m nvidia/parakeet-unified-en-0.6b; do
  tag=${m#nvidia/}
  # Latest torch/NeMo first; fall back to the torch 2.8 / NeMo 2.5 pin (safe loading on in both).
  uv run ~/run_parakeet.py ~/data/1h ~/hyp $m > ~/extra_$tag.log 2>&1 \
    || uv run ~/run_parakeet_pinned.py ~/data/1h ~/hyp $m >> ~/extra_$tag.log 2>&1 \
    || echo "FAILED $tag" >> ~/extras_failed.txt
done
uv run ~/run_whisper.py ~/data/1h ~/hyp tiny.en base.en small.en medium.en large-v1 large-v2 > ~/whisper_extras.log 2>&1
echo EXTRAS_DONE > ~/extras.flag
