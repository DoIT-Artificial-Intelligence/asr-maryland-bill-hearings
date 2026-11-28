# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["nemo_toolkit[asr]>=2.4", "torch", "torchaudio", "onnx", "onnxruntime"]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchaudio = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Export a fine-tuned Parakeet TDT .nemo to sherpa-onnx format (fp32 + int8), on CPU.

usage: uv run ft/export_onnx.py MODEL.nemo OUT_DIR
Follows k2-fsa/sherpa-onnx scripts/nemo/parakeet-tdt-0.6b-v2/export_onnx.py (transducer branch only).
Writes encoder/decoder/joiner(.int8).onnx and tokens.txt.
"""
import os, sys
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
import nemo.collections.asr as nemo_asr

src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
os.chdir(out)
m = nemo_asr.models.ASRModel.restore_from(str(src), map_location="cpu").eval()

with open("tokens.txt", "w", encoding="utf-8") as f:
    for i, s in enumerate(m.joint.vocabulary):
        f.write(f"{s} {i}\n")
    f.write(f"<blk> {i + 1}\n")

with torch.no_grad():
    m.encoder.export("encoder.onnx")
    m.decoder.export("decoder.onnx")
    m.joint.export("joiner.onnx")

norm = m.cfg.preprocessor.normalize
meta = {"vocab_size": m.decoder.vocab_size, "normalize_type": "" if norm == "NA" else norm,
        "pred_rnn_layers": m.decoder.pred_rnn_layers, "pred_hidden": m.decoder.pred_hidden,
        "subsampling_factor": 8, "model_type": "EncDecRNNTBPEModel", "version": "2",
        "model_author": "NeMo", "url": "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2",
        "comment": "Fine-tuned on Maryland bill hearings; transducer branch only", "feat_dim": 128}

def add_meta(fn):
    mo = onnx.load(fn)
    del mo.metadata_props[:]
    for k, v in meta.items():
        p = mo.metadata_props.add(); p.key, p.value = k, str(v)
    if fn == "encoder.onnx":  # fp32 encoder is over the 2 GB protobuf limit
        onnx.save(mo, fn, save_as_external_data=True, all_tensors_to_one_file=True, location="encoder.weights")
    else:  # int8 fits in one file; external data breaks loading from the Hugging Face cache (symlinks)
        onnx.save(mo, fn)

for name in ["encoder", "decoder", "joiner"]:
    quantize_dynamic(model_input=f"{name}.onnx", model_output=f"{name}.int8.onnx",
                     weight_type=QuantType.QUInt8 if name == "encoder" else QuantType.QInt8)
add_meta("encoder.int8.onnx"); add_meta("encoder.onnx")
os.system("ls -lh")
print("EXPORT_DONE", flush=True)
