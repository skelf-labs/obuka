"""The AGO comm hook must average gradients like DDP's default hook.

A DDP comm hook replaces DDP's built-in all-reduce, which divides by the world
size. The AGO hook used to sum, so every gradient was scaled by the number of
ranks. Two gloo ranks on CPU are enough to see it.
"""

from __future__ import annotations

import os
import sys
import tempfile

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402


def _worker(rank: int, world: int, init_file: str, out_dir: str) -> None:
    sys.modules["pynng"] = None  # type: ignore[assignment]
    from torch.nn.parallel import DistributedDataParallel as DDP

    from gpu_aware.ago import register_comm_hook
    from gpu_aware.session import AgoConfig

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        grads = []
        for hook in (False, True):
            torch.manual_seed(0)
            model = DDP(torch.nn.Linear(4, 1))
            if hook:
                register_comm_hook(model, AgoConfig())
            torch.manual_seed(1 + rank)  # different data on each rank
            model(torch.randn(8, 4)).sum().backward()
            grads.append(model.module.weight.grad.clone())
        torch.save(grads, os.path.join(out_dir, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


def test_ago_hook_averages_like_ddp_default() -> None:
    world = 2
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(_worker, args=(world, init_file, tmp), nprocs=world, join=True)
        for rank in range(world):
            default, ago = torch.load(os.path.join(tmp, f"rank{rank}.pt"))
            torch.testing.assert_close(ago, default)
