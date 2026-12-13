"""Unified training hooks for GPU-aware optimization.

This module provides a unified hook system that integrates TAC, AGO, and FP8
optimizations with PyTorch training loops.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterator

if TYPE_CHECKING:
    import torch.nn as nn
    from torch.optim import Optimizer

    from gpu_aware.session import Session


@dataclass
class TrainingMetrics:
    """Metrics collected during training."""

    step: int = 0
    step_time_ms: float = 0.0
    forward_time_ms: float = 0.0
    backward_time_ms: float = 0.0
    optimizer_time_ms: float = 0.0
    comm_time_ms: float = 0.0
    tokens_per_sec: float = 0.0
    loss: float = 0.0
    grad_norm: float = 0.0
    fp8_overflow_count: int = 0
    memory_allocated_gb: float = 0.0
    memory_reserved_gb: float = 0.0


@dataclass
class HookConfig:
    """Configuration for training hooks."""

    # TAC settings
    enable_tac: bool = True
    tac_ring_backend: str = "nccl"

    # AGO settings
    enable_ago: bool = True
    ago_overlap: bool = True
    ago_bucket_size_mb: int = 25

    # FP8 settings
    enable_fp8: bool = True
    fp8_format: str = "E4M3"
    fp8_calibration_steps: int = 512

    # Metrics settings
    enable_metrics: bool = True
    metrics_interval: int = 10
    log_interval: int = 100

    # Watchdog settings
    enable_watchdog: bool = True
    watchdog_timeout_ms: int = 30000


class TrainingHooks:
    """Unified hook manager for GPU-aware training optimizations.

    This class provides hooks that can be integrated into any PyTorch
    training loop to enable TAC, AGO, and FP8 optimizations.

    Example:
        ```python
        import gpu_aware
        from gpu_aware.hooks import TrainingHooks

        # Connect to agent and start session
        agent = gpu_aware.connect()
        session = agent.start_session(run_id="my-run", model_id="gpt-7b")

        # Create hooks
        hooks = TrainingHooks(session)

        # Wrap model and optimizer
        model = hooks.wrap_model(model)
        optimizer = hooks.wrap_optimizer(optimizer)

        # Training loop
        for step, batch in enumerate(dataloader):
            with hooks.step(step):
                with hooks.forward():
                    loss = model(batch)

                with hooks.backward():
                    loss.backward()

                with hooks.optimizer_step():
                    optimizer.step()
                    optimizer.zero_grad()

            # Submit metrics periodically
            if step % 100 == 0:
                hooks.submit_metrics()
        ```
    """

    def __init__(
        self,
        session: Session,
        config: HookConfig | None = None,
    ) -> None:
        """Initialize training hooks.

        Args:
            session: Active training session.
            config: Hook configuration. Uses defaults if None.
        """
        self._session = session
        self._config = config or HookConfig()
        self._current_step = 0
        self._metrics = TrainingMetrics()
        self._step_start_time: float | None = None
        self._phase_start_time: float | None = None

        # Process group for TAC
        self._tac_group: Any = None

        # Communication hook for AGO
        self._ago_hook: Any = None

        # FP8 context
        self._fp8_context: Any = None

        # Callbacks
        self._pre_step_callbacks: list[Callable[[int], None]] = []
        self._post_step_callbacks: list[Callable[[int, TrainingMetrics], None]] = []

    @property
    def current_step(self) -> int:
        """Get the current training step."""
        return self._current_step

    @property
    def metrics(self) -> TrainingMetrics:
        """Get current metrics."""
        return self._metrics

    def wrap_model(self, model: nn.Module) -> nn.Module:
        """Wrap model with GPU-aware optimizations.

        Args:
            model: PyTorch model (can be raw, DDP, or FSDP).

        Returns:
            Model with optimizations applied.
        """
        try:
            from torch.nn.parallel import DistributedDataParallel as DDP
        except ImportError:
            return model

        # Apply TAC process group if using DDP
        if self._config.enable_tac and isinstance(model, DDP):
            self._setup_tac(model)

        # Apply AGO communication hook if using DDP
        if self._config.enable_ago and isinstance(model, DDP):
            self._setup_ago(model)

        # Apply FP8 if enabled
        if self._config.enable_fp8:
            model = self._setup_fp8(model)

        return model

    def wrap_optimizer(self, optimizer: Optimizer) -> Optimizer:
        """Wrap optimizer with GPU-aware optimizations.

        Args:
            optimizer: PyTorch optimizer.

        Returns:
            Optimizer with optimizations applied.
        """
        # For now, just return the optimizer
        # In a full implementation, this would apply ZeRO-style sharding
        return optimizer

    def _setup_tac(self, model: Any) -> None:
        """Set up TAC process groups."""
        try:
            import torch.distributed  # noqa: F401  (availability probe)

            from gpu_aware.tac import apply_process_group
        except ImportError:
            return

        tac_config = self._session.get_tac_config()
        self._tac_group = apply_process_group(tac_config, self._config.tac_ring_backend)

    def _setup_ago(self, model: Any) -> None:
        """Set up AGO communication hook."""
        try:
            from gpu_aware.ago import AgoCommHook
        except ImportError:
            return

        ago_config = self._session.get_ago_config()
        self._ago_hook = AgoCommHook(ago_config)
        model.register_comm_hook(state=None, hook=self._ago_hook)

    def _setup_fp8(self, model: Any) -> Any:
        """Set up FP8 precision."""
        try:
            from gpu_aware.fp8 import Fp8Manager  # noqa: F401  (availability probe)
        except ImportError:
            return model

        fp8_policy = self._session.get_fp8_policy()
        if not fp8_policy.enabled:
            return model

        # In a full implementation, this would wrap linear layers
        # with FP8-enabled versions using TransformerEngine or similar
        return model

    @contextmanager
    def step(self, step: int | None = None) -> Iterator[TrainingMetrics]:
        """Context manager for a training step.

        Args:
            step: Optional step number. Auto-increments if None.

        Yields:
            Training metrics for this step.
        """
        if step is not None:
            self._current_step = step
        else:
            self._current_step += 1

        # Reset step metrics
        self._metrics = TrainingMetrics(step=self._current_step)
        self._step_start_time = time.perf_counter()

        # Run pre-step callbacks
        for callback in self._pre_step_callbacks:
            callback(self._current_step)

        try:
            yield self._metrics
        finally:
            # Calculate step time
            if self._step_start_time is not None:
                elapsed = (time.perf_counter() - self._step_start_time) * 1000
                self._metrics.step_time_ms = elapsed

            # Collect memory stats
            self._collect_memory_stats()

            # Run post-step callbacks
            for callback in self._post_step_callbacks:
                callback(self._current_step, self._metrics)

            # Log if needed
            interval = self._config.log_interval
            if interval > 0 and self._current_step % interval == 0:
                self._log_metrics()

    @contextmanager
    def forward(self) -> Iterator[None]:
        """Context manager for forward pass timing."""
        self._phase_start_time = time.perf_counter()
        try:
            yield
        finally:
            if self._phase_start_time is not None:
                elapsed = (time.perf_counter() - self._phase_start_time) * 1000
                self._metrics.forward_time_ms = elapsed

    @contextmanager
    def backward(self) -> Iterator[None]:
        """Context manager for backward pass timing."""
        self._phase_start_time = time.perf_counter()
        try:
            yield
        finally:
            if self._phase_start_time is not None:
                elapsed = (time.perf_counter() - self._phase_start_time) * 1000
                self._metrics.backward_time_ms = elapsed

    @contextmanager
    def optimizer_step(self) -> Iterator[None]:
        """Context manager for optimizer step timing."""
        self._phase_start_time = time.perf_counter()
        try:
            yield
        finally:
            if self._phase_start_time is not None:
                elapsed = (time.perf_counter() - self._phase_start_time) * 1000
                self._metrics.optimizer_time_ms = elapsed

    def record_loss(self, loss: float) -> None:
        """Record the loss value.

        Args:
            loss: Loss value (can be tensor or float).
        """
        try:
            import torch

            if isinstance(loss, torch.Tensor):
                loss = loss.item()
        except ImportError:
            pass
        self._metrics.loss = float(loss)

    def record_grad_norm(self, grad_norm: float) -> None:
        """Record the gradient norm.

        Args:
            grad_norm: Gradient norm value.
        """
        try:
            import torch

            if isinstance(grad_norm, torch.Tensor):
                grad_norm = grad_norm.item()
        except ImportError:
            pass
        self._metrics.grad_norm = float(grad_norm)

    def record_tokens(self, tokens: int, batch_time_ms: float | None = None) -> None:
        """Record tokens processed.

        Args:
            tokens: Number of tokens in batch.
            batch_time_ms: Batch processing time. Uses step_time if None.
        """
        if batch_time_ms is None:
            batch_time_ms = self._metrics.step_time_ms
        if batch_time_ms > 0:
            self._metrics.tokens_per_sec = tokens / (batch_time_ms / 1000)

    def _collect_memory_stats(self) -> None:
        """Collect GPU memory statistics."""
        try:
            import torch

            if torch.cuda.is_available():
                self._metrics.memory_allocated_gb = torch.cuda.memory_allocated() / (1024**3)
                self._metrics.memory_reserved_gb = torch.cuda.memory_reserved() / (1024**3)
        except ImportError:
            pass

    def _log_metrics(self) -> None:
        """Log current metrics."""
        m = self._metrics
        print(
            f"Step {m.step}: "
            f"loss={m.loss:.4f}, "
            f"step_time={m.step_time_ms:.1f}ms, "
            f"tokens/s={m.tokens_per_sec:.0f}, "
            f"mem={m.memory_allocated_gb:.1f}GB"
        )

    def submit_metrics(self) -> None:
        """Submit metrics to the agent."""
        if not self._config.enable_metrics:
            return

        metrics_dict = {
            "step_time_ms": self._metrics.step_time_ms,
            "forward_time_ms": self._metrics.forward_time_ms,
            "backward_time_ms": self._metrics.backward_time_ms,
            "optimizer_time_ms": self._metrics.optimizer_time_ms,
            "comm_time_ms": self._metrics.comm_time_ms,
            "tokens_per_sec": self._metrics.tokens_per_sec,
            "loss": self._metrics.loss,
            "grad_norm": self._metrics.grad_norm,
            "fp8_overflow_count": self._metrics.fp8_overflow_count,
            "memory_allocated_gb": self._metrics.memory_allocated_gb,
            "memory_reserved_gb": self._metrics.memory_reserved_gb,
        }
        self._session.submit_metrics(self._current_step, metrics_dict)

    def add_pre_step_callback(self, callback: Callable[[int], None]) -> None:
        """Add a callback to run before each step.

        Args:
            callback: Function taking step number.
        """
        self._pre_step_callbacks.append(callback)

    def add_post_step_callback(
        self, callback: Callable[[int, TrainingMetrics], None]
    ) -> None:
        """Add a callback to run after each step.

        Args:
            callback: Function taking step number and metrics.
        """
        self._post_step_callbacks.append(callback)

    def check_for_plan_updates(self) -> bool:
        """Check if plans have been updated.

        Returns:
            True if any plans were updated.
        """
        # Request fresh configs
        old_tac = self._session._tac_config
        old_ago = self._session._ago_config
        old_fp8 = self._session._fp8_policy

        self._session.refresh_configs()

        new_tac = self._session._tac_config
        new_ago = self._session._ago_config
        new_fp8 = self._session._fp8_policy

        updated = False
        if old_tac and new_tac and old_tac.version != new_tac.version:
            updated = True
        if old_ago and new_ago and old_ago.version != new_ago.version:
            updated = True
        if old_fp8 and new_fp8 and old_fp8.version != new_fp8.version:
            updated = True

        return updated


def create_hooks(
    run_id: str,
    model_id: str,
    ipc_path: str | None = None,
    config: HookConfig | None = None,
) -> TrainingHooks:
    """Create training hooks with a new session.

    This is a convenience function that connects to the agent,
    starts a session, and creates hooks in one call.

    Args:
        run_id: Unique run identifier.
        model_id: Model identifier.
        ipc_path: Agent IPC path. Uses default if None.
        config: Hook configuration.

    Returns:
        Configured TrainingHooks instance.

    Example:
        ```python
        from gpu_aware.hooks import create_hooks

        hooks = create_hooks(run_id="run-123", model_id="llama-70b")
        model = hooks.wrap_model(model)

        for step, batch in enumerate(dataloader):
            with hooks.step(step):
                loss = model(batch)
                loss.backward()
                optimizer.step()
        ```
    """
    import gpu_aware

    agent = gpu_aware.connect(ipc_path)
    session = agent.start_session(run_id=run_id, model_id=model_id)
    return TrainingHooks(session, config)


@dataclass
class DistributedConfig:
    """Configuration for distributed training setup."""

    world_size: int = 1
    rank: int = 0
    local_rank: int = 0
    backend: str = "nccl"
    init_method: str = "env://"


def setup_distributed(
    config: DistributedConfig | None = None,
) -> DistributedConfig:
    """Set up distributed training with GPU-aware optimizations.

    Args:
        config: Distributed configuration. Auto-detects if None.

    Returns:
        Configuration used for setup.

    Example:
        ```python
        from gpu_aware.hooks import setup_distributed

        config = setup_distributed()
        print(f"Rank {config.rank} of {config.world_size}")
        ```
    """
    import os

    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        raise ImportError("PyTorch is required for distributed training")

    if config is None:
        # Auto-detect from environment
        config = DistributedConfig(
            world_size=int(os.environ.get("WORLD_SIZE", "1")),
            rank=int(os.environ.get("RANK", "0")),
            local_rank=int(os.environ.get("LOCAL_RANK", "0")),
            backend=os.environ.get("DISTRIBUTED_BACKEND", "nccl"),
            init_method=os.environ.get("MASTER_ADDR", "env://"),
        )

    # Set CUDA device
    if torch.cuda.is_available():
        torch.cuda.set_device(config.local_rank)

    # Initialize process group if not already done
    if not dist.is_initialized():
        dist.init_process_group(
            backend=config.backend,
            init_method=config.init_method,
            world_size=config.world_size,
            rank=config.rank,
        )

    return config
