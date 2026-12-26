#!/usr/bin/env python3
"""obuka's Hugging Face Trainer callback on CPU: one process, or 2 ranks.

    pip install -e 'python[hf]'
    # CPU wheels: pip install --index-url https://download.pytorch.org/whl/cpu torch

    python examples/hf_trainer_cpu.py                               # 1 process
    torchrun --nproc_per_node=2 examples/hf_trainer_cpu.py          # 2 gloo ranks

Without a running obuka agent, set OBUKA_EXAMPLE_MOCK=1 to use the SDK's
canned plans. On CPU this is plumbing only (see examples/lightning_cpu.py):
the plan's DDP bucket cap reaches TrainingArguments, metrics reach the agent,
FP8 is skipped, and the AGO comm hook uses a plain averaged all-reduce on
the two-rank DDP model (no CUDA stream to overlap on).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

if os.environ.get("OBUKA_EXAMPLE_MOCK") == "1":
    sys.modules["pynng"] = None  # type: ignore[assignment]  # SDK mock agent (#31)

import torch
from gpu_aware.integrations.hf import ObukaTrainerCallback
from torch import nn
from transformers import Trainer, TrainingArguments


class TinyRegressor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, labels=None):
        out = self.net(x)
        loss = nn.functional.mse_loss(out, labels) if labels is not None else None
        return {"loss": loss, "logits": out}


class Rows(torch.utils.data.Dataset):
    def __init__(self, n: int = 256) -> None:
        g = torch.Generator().manual_seed(1)
        self.x = torch.randn(n, 16, generator=g)
        self.y = self.x.sum(dim=1, keepdim=True)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"x": self.x[i], "labels": self.y[i]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="tac,ago,fp8")
    p.add_argument("--max-steps", type=int, default=4)
    p.add_argument("--out", default="")
    a = p.parse_args()
    features = tuple(f for f in a.features.split(",") if f)

    # Order matters: callback (TAC env), then TrainingArguments (process group),
    # then prepare_model (FP8 swap), Trainer (optimizer), then attach (AGO hook).
    obuka = ObukaTrainerCallback(run_id="hf-cpu-example", model_id="tiny-regressor",
                                 features=features, metrics_interval=1)
    ddp = {"ddp_backend": "gloo"} if int(os.environ.get("WORLD_SIZE", "1")) > 1 else {}
    with tempfile.TemporaryDirectory() as out_dir:
        args = TrainingArguments(output_dir=out_dir, max_steps=a.max_steps,
                                 per_device_train_batch_size=16, learning_rate=0.05,
                                 use_cpu=True, report_to=[],
                                 save_strategy="no", logging_steps=1, seed=0,
                                 disable_tqdm=True, **ddp, **obuka.training_args_kwargs())
        torch.manual_seed(0)
        model = obuka.prepare_model(TinyRegressor())
        trainer = Trainer(model=model, args=args, train_dataset=Rows(), callbacks=[obuka])
        obuka.attach(trainer)
        trainer.train()

    summary = {
        "world_size": args.world_size,
        "features": list(features),
        "feature_status": obuka.feature_status,
        "metrics_submitted": obuka.run.metrics_submitted,
    }
    if args.process_index == 0:
        print(json.dumps(summary, indent=2, default=str))
    if a.out:
        # Keep --out as the rank-0 summary; additional ranks write separate
        # files so tests can inspect every rank without a new collective.
        summary["weights"] = torch.cat([p.detach().cpu().reshape(-1)
                                        for p in trainer.model.parameters()]).tolist()
        out = a.out if args.process_index == 0 else f"{a.out}.rank{args.process_index}"
        with open(out, "w") as f:
            json.dump(summary, f, default=str)


if __name__ == "__main__":
    main()
