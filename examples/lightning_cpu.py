#!/usr/bin/env python3
"""obuka's Lightning callback on CPU: one process, or 2 ranks under torchrun.

    pip install -e 'python[lightning]'
    # CPU wheels: pip install --index-url https://download.pytorch.org/whl/cpu torch

    python examples/lightning_cpu.py                                # 1 process
    torchrun --nproc_per_node=2 examples/lightning_cpu.py           # 2 gloo ranks

Without a running obuka agent, set OBUKA_EXAMPLE_MOCK=1 to use the SDK's
canned plans (the same mock the unit tests use). On CPU this exercises the
plumbing only: TAC sets NCCL variables that gloo ignores, the AGO comm hook is
a plain averaged all-reduce (no CUDA stream, so no overlap), and FP8 is
skipped. It says nothing about speed.

Writes a JSON summary (feature status, world size, a checksum of the final
weights) to --out on rank 0.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

if os.environ.get("OBUKA_EXAMPLE_MOCK") == "1":
    os.environ["GPU_AWARE_MOCK"] = "1"
    sys.modules["pynng"] = None  # type: ignore[assignment]  # SDK mock agent (#31)

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    import lightning.pytorch as pl
    from lightning.pytorch.strategies import DDPStrategy
except ImportError:  # older package name
    import pytorch_lightning as pl
    from pytorch_lightning.strategies import DDPStrategy

from gpu_aware.integrations.lightning import ObukaCallback


class TinyRegressor(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1))

    def training_step(self, batch, batch_idx):
        x, y = batch
        return nn.functional.mse_loss(self.net(x), y)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.05)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", default="tac,ago,fp8",
                   help="comma-separated obuka features; empty for a plain DDP baseline")
    p.add_argument("--max-steps", type=int, default=4)
    p.add_argument("--out", default="")
    a = p.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    features = tuple(f for f in a.features.split(",") if f)

    # Construct the callback first: TAC must be set before the process group exists.
    obuka = ObukaCallback(run_id="lightning-cpu-example", model_id="tiny-regressor",
                          features=features, metrics_interval=1)

    pl.seed_everything(0, verbose=False)
    model = TinyRegressor()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(256, 16, generator=g)
    y = x.sum(dim=1, keepdim=True)
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)

    strategy = (DDPStrategy(process_group_backend="gloo", **obuka.ddp_kwargs())
                if world > 1 else "auto")
    trainer = pl.Trainer(accelerator="cpu", devices=world, strategy=strategy,
                         max_steps=a.max_steps, logger=False, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False,
                         callbacks=[obuka])
    trainer.fit(model, loader)

    summary = {
        "world_size": world,
        "features": list(features),
        "feature_status": obuka.feature_status,
        "metrics_submitted": obuka.run.metrics_submitted,
        "weight_checksum": float(sum(p.detach().double().sum() for p in model.parameters())),
    }
    if trainer.global_rank == 0:
        print(json.dumps(summary, indent=2, default=str))
        if a.out:
            with open(a.out, "w") as f:
                json.dump(summary, f, default=str)


if __name__ == "__main__":
    main()
