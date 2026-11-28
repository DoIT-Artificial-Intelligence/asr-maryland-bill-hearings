# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["nemo_toolkit[asr]>=2.4", "torch", "numba-cuda[cu13]", "numpy<2.4"]
# ///
"""Fine-tune a Parakeet TDT model on the Maryland hearings train/val manifests.

usage: uv run finetune.py DATA_DIR RUN_DIR [--model nvidia/parakeet-tdt-0.6b-v2] [--epochs 6]
       [--lr 5e-5] [--batch 4] [--accum 4] [--max-dur 130] [--devices 1] [--smoke]
Effective batch = devices * batch * accum. With --devices > 1 it runs DDP (Lightning re-launches this script per GPU).
Resumes from RUN_DIR/ckpt/last.ckpt if present (spot preemption). Saves RUN_DIR/final.nemo.
"""
import argparse
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from omegaconf import OmegaConf, open_dict
import nemo.collections.asr as nemo_asr

p = argparse.ArgumentParser()
p.add_argument("data"); p.add_argument("run")
p.add_argument("--model", default="nvidia/parakeet-tdt-0.6b-v2")
p.add_argument("--epochs", type=int, default=6); p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--batch", type=int, default=4); p.add_argument("--accum", type=int, default=4)
p.add_argument("--max-dur", type=float, default=130); p.add_argument("--smoke", action="store_true")
p.add_argument("--devices", type=int, default=1)
a = p.parse_args()
data, run = Path(a.data), Path(a.run); run.mkdir(parents=True, exist_ok=True)
torch.set_float32_matmul_precision("high")

model = nemo_asr.models.ASRModel.from_pretrained(a.model)
ckpt_cb = ModelCheckpoint(dirpath=run / "ckpt", save_last=True, save_top_k=2, monitor="val_wer", mode="min")
# frequent "last.ckpt" so a spot preemption loses only a few minutes
step_cb = ModelCheckpoint(dirpath=run / "ckpt", save_last=True, every_n_train_steps=25, save_top_k=0)
trainer = pl.Trainer(devices=a.devices, accelerator="gpu",
                     strategy="ddp" if a.devices > 1 else "auto", use_distributed_sampler=True, precision="bf16-mixed", max_epochs=a.epochs,
                     accumulate_grad_batches=a.accum, gradient_clip_val=1.0, log_every_n_steps=10,
                     val_check_interval=1.0, logger=[CSVLogger(run, name="logs"), TensorBoardLogger(run, name="tb")],
                     callbacks=[ckpt_cb, step_cb, LearningRateMonitor()], enable_progress_bar=False,
                     limit_train_batches=20 if a.smoke else 1.0, limit_val_batches=5 if a.smoke else 1.0,
                     num_sanity_val_steps=0)
model.set_trainer(trainer)

def ds(manifest, shuffle):
    return OmegaConf.create({"manifest_filepath": str(manifest), "sample_rate": 16000,
        "batch_size": a.batch, "shuffle": shuffle, "num_workers": 8, "pin_memory": True,
        "max_duration": a.max_dur, "min_duration": 0.5, "trim_silence": False,
        "use_start_end_token": False, "is_tarred": False, "use_lhotse": False})
with open_dict(model.cfg):
    model.cfg.train_ds = ds(data / "train.jsonl", True)
    model.cfg.validation_ds = ds(data / "val.jsonl", False)
    model.cfg.spec_augment.freq_masks = 2; model.cfg.spec_augment.time_masks = 10
model.setup_training_data(model.cfg.train_ds)
model.setup_validation_data(model.cfg.validation_ds)
model.setup_optimization(OmegaConf.create({"name": "adamw", "lr": a.lr, "betas": [0.9, 0.98],
    "weight_decay": 1e-3, "sched": {"name": "CosineAnnealing", "warmup_ratio": 0.05, "min_lr": 1e-6}}))
if hasattr(model, "wer"):
    model.wer.log_prediction = False
# 2-min clips make the joint (B x T x U x V) tensor huge; compute joint+loss+WER per sample.
model.joint.set_fuse_loss_wer(True, loss=model.loss, metric=model.wer)
model.joint.set_fused_batch_size(1)

last = run / "ckpt" / "last.ckpt"
trainer.fit(model, ckpt_path=str(last) if last.exists() else None)
if not trainer.is_global_zero:
    raise SystemExit(0)
best = ckpt_cb.best_model_path or str(last)
print("BEST", best, ckpt_cb.best_model_score, flush=True)
if best and Path(best).exists():
    model.load_state_dict(torch.load(best, map_location="cpu", weights_only=False)["state_dict"])
model.save_to(str(run / "final.nemo"))
print("SAVED", run / "final.nemo", flush=True)
