#!/usr/bin/env python3
"""Distributed training example with GPU-aware optimizations.

This example demonstrates how to use GPU-aware optimizations with
PyTorch Distributed Data Parallel (DDP) training.

Usage:
    # Single node, 4 GPUs
    torchrun --nproc_per_node=4 distributed_training.py --run-id ddp-run

    # Multi-node (run on each node)
    torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 \
        --master_addr=<master> --master_port=29500 \
        distributed_training.py --run-id multi-node-run

Requirements:
    - GPU-aware agent running on each node
    - PyTorch >= 2.0 with NCCL backend
    - Multiple GPUs
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Iterator

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

# Import GPU-aware components
try:
    from gpu_aware import connect
    from gpu_aware.hooks import HookConfig, TrainingHooks, setup_distributed
    from gpu_aware.tac import apply_process_group
    from gpu_aware.ago import register_comm_hook

    GPU_AWARE_AVAILABLE = True
except ImportError:
    print("Warning: gpu_aware not installed")
    GPU_AWARE_AVAILABLE = False


class TransformerBlock(nn.Module):
    """Simple transformer block for demonstration."""

    def __init__(self, hidden_dim: int = 1024, num_heads: int = 16):
        super().__init__()
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out)

        # FFN
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        return x


class SimpleTransformer(nn.Module):
    """Simple transformer model for demonstration."""

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_dim: int = 1024,
        num_layers: int = 6,
        num_heads: int = 16,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)
        self.layers = nn.ModuleList(
            [TransformerBlock(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)

        x = self.embedding(x) + self.pos_embedding(positions)

        for layer in self.layers:
            x = layer(x)

        return self.output(x)


class RandomTokenDataset(Dataset):
    """Random token dataset for demonstration."""

    def __init__(self, size: int = 10000, seq_len: int = 512, vocab_size: int = 32000):
        self.size = size
        self.seq_len = seq_len
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = torch.randint(0, self.vocab_size, (self.seq_len,))
        # Shift by 1 for language modeling target
        labels = torch.roll(tokens, -1)
        return tokens, labels


def setup_distributed_training() -> tuple[int, int, int]:
    """Set up distributed training environment."""
    # Initialize from environment variables (set by torchrun)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    # Set device
    torch.cuda.set_device(local_rank)

    return rank, world_size, local_rank


def train_distributed(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    num_steps: int,
    run_id: str,
    rank: int,
    world_size: int,
) -> None:
    """Train with distributed data parallel and GPU-aware optimizations."""
    criterion = nn.CrossEntropyLoss()
    model.train()

    # Set up GPU-aware session if available
    session = None
    hooks = None

    if GPU_AWARE_AVAILABLE:
        try:
            agent = connect()
            session = agent.start_session(
                run_id=run_id,
                model_id="simple-transformer",
                features=["tac", "ago"],
            )

            # Apply TAC process group
            tac_config = session.get_tac_config()
            tac_group = apply_process_group(tac_config)
            if tac_group is not None and rank == 0:
                print(f"TAC: Using optimized process group with {len(tac_config.rings)} rings")

            # Apply AGO communication hook
            ago_config = session.get_ago_config()
            if hasattr(model, "register_comm_hook"):
                register_comm_hook(model, ago_config)
                if rank == 0:
                    print("AGO: Registered communication hook for gradient overlap")

            # Create training hooks for metrics
            config = HookConfig(log_interval=10 if rank == 0 else 0)
            hooks = TrainingHooks(session, config)

        except Exception as e:
            if rank == 0:
                print(f"Warning: Could not set up GPU-aware optimizations: {e}")

    data_iter: Iterator = iter(dataloader)
    step = 0

    if rank == 0:
        print(f"Starting distributed training for {num_steps} steps...")
        print(f"  World size: {world_size}")
        print(f"  Batch size per GPU: {dataloader.batch_size}")
        print(f"  Global batch size: {dataloader.batch_size * world_size}")

    start_time = time.time()

    while step < num_steps:
        try:
            tokens, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            tokens, labels = next(data_iter)

        tokens = tokens.cuda()
        labels = labels.cuda()

        if hooks is not None:
            with hooks.step(step):
                with hooks.forward():
                    output = model(tokens)
                    loss = criterion(output.view(-1, output.size(-1)), labels.view(-1))

                hooks.record_loss(loss.item())

                with hooks.backward():
                    loss.backward()

                with hooks.optimizer_step():
                    optimizer.step()
                    optimizer.zero_grad()

                # Record tokens processed
                batch_tokens = tokens.numel() * world_size
                hooks.record_tokens(batch_tokens)

                # Submit metrics
                if step % 100 == 0:
                    hooks.submit_metrics()
        else:
            output = model(tokens)
            loss = criterion(output.view(-1, output.size(-1)), labels.view(-1))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if rank == 0 and step % 10 == 0:
                elapsed = time.time() - start_time
                steps_per_sec = (step + 1) / elapsed if elapsed > 0 else 0
                tokens_per_sec = (step + 1) * tokens.numel() * world_size / elapsed
                print(
                    f"Step {step}: loss={loss.item():.4f}, "
                    f"steps/sec={steps_per_sec:.1f}, "
                    f"tokens/sec={tokens_per_sec:.0f}"
                )

        step += 1

    # Cleanup
    if session is not None:
        session.end()

    if rank == 0:
        total_time = time.time() - start_time
        total_tokens = num_steps * dataloader.batch_size * world_size * 512  # seq_len
        print(f"\nTraining complete!")
        print(f"  Total time: {total_time:.1f}s")
        print(f"  Average tokens/sec: {total_tokens / total_time:.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed training example")
    parser.add_argument("--run-id", default="distributed-run", help="Run identifier")
    parser.add_argument("--steps", type=int, default=100, help="Number of training steps")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size per GPU")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--hidden-dim", type=int, default=1024, help="Hidden dimension")
    parser.add_argument("--num-layers", type=int, default=6, help="Number of layers")
    args = parser.parse_args()

    # Setup distributed
    rank, world_size, local_rank = setup_distributed_training()

    if rank == 0:
        print(f"Distributed training with {world_size} GPUs")

    # Create model
    model = SimpleTransformer(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    ).cuda()

    # Wrap with DDP
    model = DDP(model, device_ids=[local_rank])

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Create dataloader with distributed sampler
    dataset = RandomTokenDataset()
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
    )

    # Train
    train_distributed(
        model,
        dataloader,
        optimizer,
        args.steps,
        args.run_id,
        rank,
        world_size,
    )

    # Cleanup
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
