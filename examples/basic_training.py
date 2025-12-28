#!/usr/bin/env python3
"""Basic training example with GPU-aware optimizations.

This example demonstrates the simplest way to integrate GPU-aware
optimizations into a PyTorch training loop.

Usage:
    python basic_training.py --run-id my-training-run

Requirements:
    - GPU-aware agent running locally
    - PyTorch >= 2.0
"""

from __future__ import annotations

import argparse
import time
from typing import Iterator

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Import GPU-aware hooks
try:
    from gpu_aware.hooks import HookConfig, create_hooks
except ImportError:
    print("Warning: gpu_aware not installed, using mock hooks")
    create_hooks = None


class SimpleModel(nn.Module):
    """Simple feedforward model for demonstration."""

    def __init__(self, input_dim: int = 1024, hidden_dim: int = 4096, output_dim: int = 1024):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class RandomDataset(Dataset):
    """Random dataset for demonstration."""

    def __init__(self, size: int = 10000, dim: int = 1024):
        self.size = size
        self.dim = dim

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(self.dim)
        y = torch.randn(self.dim)
        return x, y


def train_with_hooks(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    num_steps: int,
    run_id: str,
) -> None:
    """Train with GPU-aware hooks."""
    # Create hooks
    config = HookConfig(
        enable_tac=True,
        enable_ago=True,
        enable_fp8=False,  # Disable FP8 for basic example
        log_interval=10,
    )

    if create_hooks is not None:
        hooks = create_hooks(run_id=run_id, model_id="simple-model", config=config)
        model = hooks.wrap_model(model)
    else:
        hooks = None

    criterion = nn.MSELoss()
    model.train()

    data_iter: Iterator = iter(dataloader)
    step = 0

    print(f"Starting training for {num_steps} steps...")

    while step < num_steps:
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            x, y = next(data_iter)

        if torch.cuda.is_available():
            x = x.cuda()
            y = y.cuda()

        if hooks is not None:
            with hooks.step(step):
                with hooks.forward():
                    output = model(x)
                    loss = criterion(output, y)

                hooks.record_loss(loss.item())

                with hooks.backward():
                    loss.backward()

                with hooks.optimizer_step():
                    optimizer.step()
                    optimizer.zero_grad()

                # Record tokens (batch_size * seq_len equivalent)
                hooks.record_tokens(x.size(0) * x.size(1) if x.dim() > 1 else x.size(0))

                # Submit metrics every 100 steps
                if step % 100 == 0:
                    hooks.submit_metrics()
        else:
            # Training without hooks
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if step % 10 == 0:
                print(f"Step {step}: loss={loss.item():.4f}")

        step += 1

    print("Training complete!")


def train_without_hooks(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    num_steps: int,
) -> None:
    """Train without GPU-aware hooks (baseline)."""
    criterion = nn.MSELoss()
    model.train()

    data_iter: Iterator = iter(dataloader)
    step = 0

    print(f"Starting baseline training for {num_steps} steps...")
    start_time = time.time()

    while step < num_steps:
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            x, y = next(data_iter)

        if torch.cuda.is_available():
            x = x.cuda()
            y = y.cuda()

        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if step % 10 == 0:
            elapsed = time.time() - start_time
            steps_per_sec = (step + 1) / elapsed if elapsed > 0 else 0
            print(f"Step {step}: loss={loss.item():.4f}, steps/sec={steps_per_sec:.1f}")

        step += 1

    total_time = time.time() - start_time
    print(f"Training complete! Total time: {total_time:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Basic training example")
    parser.add_argument("--run-id", default="basic-training", help="Run identifier")
    parser.add_argument("--steps", type=int, default=100, help="Number of training steps")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--no-hooks", action="store_true", help="Train without GPU-aware hooks")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    args = parser.parse_args()

    # Create model
    model = SimpleModel()
    if torch.cuda.is_available():
        model = model.cuda()
        print(f"Using GPU: {torch.cuda.get_device_name()}")
    else:
        print("Using CPU")

    # Create optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Create dataloader
    dataset = RandomDataset()
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Train
    if args.no_hooks:
        train_without_hooks(model, dataloader, optimizer, args.steps)
    else:
        train_with_hooks(model, dataloader, optimizer, args.steps, args.run_id)


if __name__ == "__main__":
    main()
