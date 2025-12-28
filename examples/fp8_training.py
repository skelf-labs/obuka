#!/usr/bin/env python3
"""FP8 precision training example.

This example demonstrates how to use GPU-aware FP8 precision
management for efficient training on Hopper GPUs.

Usage:
    python fp8_training.py --run-id fp8-run

Requirements:
    - GPU-aware agent running locally
    - PyTorch >= 2.0
    - NVIDIA H100 or later GPU (compute capability 9.0+)
    - Optional: NVIDIA Transformer Engine for best performance
"""

from __future__ import annotations

import argparse
import time
from typing import Iterator

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Import GPU-aware FP8 components
try:
    from gpu_aware import connect
    from gpu_aware.fp8 import Fp8Manager, CalibrationContext, detect_fp8_support
    from gpu_aware.hooks import HookConfig, create_hooks

    GPU_AWARE_AVAILABLE = True
except ImportError:
    print("Warning: gpu_aware not installed")
    GPU_AWARE_AVAILABLE = False

# Try to import Transformer Engine for actual FP8 ops
try:
    import transformer_engine.pytorch as te

    TE_AVAILABLE = True
except ImportError:
    TE_AVAILABLE = False
    print("Note: NVIDIA Transformer Engine not available, using simulation mode")


class Fp8Linear(nn.Module):
    """FP8-capable linear layer.

    Uses Transformer Engine when available, otherwise falls back
    to standard linear with simulated FP8 behavior.
    """

    def __init__(self, in_features: int, out_features: int, use_fp8: bool = True):
        super().__init__()
        self.use_fp8 = use_fp8 and TE_AVAILABLE

        if self.use_fp8:
            self.linear = te.Linear(in_features, out_features)
        else:
            self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class Fp8TransformerBlock(nn.Module):
    """Transformer block with FP8 linear layers."""

    def __init__(self, hidden_dim: int = 1024, num_heads: int = 16, use_fp8: bool = True):
        super().__init__()
        self.use_fp8 = use_fp8

        if use_fp8 and TE_AVAILABLE:
            # Use Transformer Engine's optimized attention
            self.attention = te.MultiheadAttention(
                hidden_dim,
                num_heads,
                attention_dropout=0.0,
            )
            self.norm1 = te.LayerNorm(hidden_dim)
            self.ffn = nn.Sequential(
                te.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                te.Linear(hidden_dim * 4, hidden_dim),
            )
            self.norm2 = te.LayerNorm(hidden_dim)
        else:
            # Standard PyTorch layers
            self.attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.ffn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Linear(hidden_dim * 4, hidden_dim),
            )
            self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fp8 and TE_AVAILABLE:
            # TE attention signature is different
            attn_out = self.attention(x)
        else:
            attn_out, _ = self.attention(x, x, x)

        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x


class Fp8Transformer(nn.Module):
    """Transformer model with FP8 precision support."""

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_dim: int = 1024,
        num_layers: int = 6,
        num_heads: int = 16,
        max_seq_len: int = 512,
        use_fp8: bool = True,
    ):
        super().__init__()
        self.use_fp8 = use_fp8

        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)

        self.layers = nn.ModuleList(
            [Fp8TransformerBlock(hidden_dim, num_heads, use_fp8) for _ in range(num_layers)]
        )

        if use_fp8 and TE_AVAILABLE:
            self.output = te.Linear(hidden_dim, vocab_size)
        else:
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
        labels = torch.roll(tokens, -1)
        return tokens, labels


def run_calibration(
    model: nn.Module,
    dataloader: DataLoader,
    calibration_steps: int,
) -> None:
    """Run FP8 calibration to determine scale factors."""
    print(f"Running FP8 calibration for {calibration_steps} steps...")

    if TE_AVAILABLE:
        # Use Transformer Engine's calibration
        with te.fp8_autocast(enabled=True, calibrating=True):
            model.eval()
            data_iter = iter(dataloader)

            for step in range(calibration_steps):
                try:
                    tokens, _ = next(data_iter)
                except StopIteration:
                    data_iter = iter(dataloader)
                    tokens, _ = next(data_iter)

                tokens = tokens.cuda()

                with torch.no_grad():
                    _ = model(tokens)

                if (step + 1) % 100 == 0:
                    print(f"  Calibration step {step + 1}/{calibration_steps}")

    print("Calibration complete!")


def train_with_fp8(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    num_steps: int,
    run_id: str,
    use_gpu_aware: bool = True,
) -> None:
    """Train with FP8 precision."""
    criterion = nn.CrossEntropyLoss()
    model.train()

    # Set up GPU-aware hooks
    hooks = None
    if use_gpu_aware and GPU_AWARE_AVAILABLE:
        try:
            config = HookConfig(
                enable_tac=False,  # Not using distributed in this example
                enable_ago=False,
                enable_fp8=True,
                log_interval=10,
            )
            hooks = create_hooks(run_id=run_id, model_id="fp8-transformer", config=config)
        except Exception as e:
            print(f"Warning: Could not set up GPU-aware hooks: {e}")

    data_iter: Iterator = iter(dataloader)
    step = 0

    print(f"Starting FP8 training for {num_steps} steps...")
    start_time = time.time()

    # FP8 context for Transformer Engine
    fp8_enabled = TE_AVAILABLE and model.use_fp8

    while step < num_steps:
        try:
            tokens, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            tokens, labels = next(data_iter)

        tokens = tokens.cuda()
        labels = labels.cuda()

        # Use FP8 autocast if available
        if fp8_enabled:
            with te.fp8_autocast(enabled=True):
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

                        hooks.record_tokens(tokens.numel())
                else:
                    output = model(tokens)
                    loss = criterion(output.view(-1, output.size(-1)), labels.view(-1))
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
        else:
            # Standard training without FP8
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

                    hooks.record_tokens(tokens.numel())
            else:
                output = model(tokens)
                loss = criterion(output.view(-1, output.size(-1)), labels.view(-1))
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

        if step % 10 == 0 and hooks is None:
            elapsed = time.time() - start_time
            tokens_per_sec = (step + 1) * tokens.numel() / elapsed if elapsed > 0 else 0
            print(
                f"Step {step}: loss={loss.item():.4f}, "
                f"tokens/sec={tokens_per_sec:.0f}"
            )

        if hooks is not None and step % 100 == 0:
            hooks.submit_metrics()

        step += 1

    total_time = time.time() - start_time
    total_tokens = num_steps * dataloader.batch_size * 512
    print(f"\nTraining complete!")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Average tokens/sec: {total_tokens / total_time:.0f}")
    print(f"  FP8 enabled: {fp8_enabled}")


def main() -> None:
    parser = argparse.ArgumentParser(description="FP8 training example")
    parser.add_argument("--run-id", default="fp8-run", help="Run identifier")
    parser.add_argument("--steps", type=int, default=100, help="Number of training steps")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--calibration-steps", type=int, default=100, help="Calibration steps")
    parser.add_argument("--no-fp8", action="store_true", help="Disable FP8")
    parser.add_argument("--no-gpu-aware", action="store_true", help="Disable GPU-aware hooks")
    args = parser.parse_args()

    # Check FP8 support
    if GPU_AWARE_AVAILABLE:
        support = detect_fp8_support()
        print("FP8 Support:")
        for key, value in support.items():
            print(f"  {key}: {value}")
    else:
        print("GPU-aware not available, skipping FP8 support detection")

    # Create model
    use_fp8 = not args.no_fp8
    model = Fp8Transformer(use_fp8=use_fp8).cuda()

    print(f"\nModel created with FP8={use_fp8}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Create dataloader
    dataset = RandomTokenDataset()
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Run calibration if using FP8
    if use_fp8 and TE_AVAILABLE:
        run_calibration(model, dataloader, args.calibration_steps)

    # Train
    train_with_fp8(
        model,
        dataloader,
        optimizer,
        args.steps,
        args.run_id,
        use_gpu_aware=not args.no_gpu_aware,
    )


if __name__ == "__main__":
    main()
