"""FP8 precision integration for PyTorch.

This module provides utilities for applying FP8 precision policies
to PyTorch models across different vendor backends.
"""

from __future__ import annotations

import fnmatch
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

    from gpu_aware.agent import AgentClient
    from gpu_aware.session import Fp8Policy


class Fp8Context:
    """Context manager for FP8 execution.

    Manages FP8 precision for a training step, including
    scale management and fallback handling.
    """

    def __init__(
        self,
        policy: Fp8Policy,
        enabled: bool = True,
    ) -> None:
        """Initialize FP8 context.

        Args:
            policy: FP8 policy from the agent.
            enabled: Whether FP8 is enabled.
        """
        self._policy = policy
        self._enabled = enabled and policy.enabled
        self._overflow_count = 0
        self._in_fallback = False

    @property
    def enabled(self) -> bool:
        """Check if FP8 is enabled."""
        return self._enabled and not self._in_fallback

    @property
    def in_fallback(self) -> bool:
        """Check if currently in fallback mode."""
        return self._in_fallback

    @property
    def overflow_count(self) -> int:
        """Get the overflow count."""
        return self._overflow_count

    def record_overflow(self) -> None:
        """Record an overflow event."""
        self._overflow_count += 1

        # Check if we should trigger fallback
        if self._policy.fallback_on_overflow:
            # In a real implementation, this would check thresholds
            pass

    def trigger_fallback(self, reason: str = "manual") -> None:
        """Trigger fallback to BF16/FP16.

        Args:
            reason: Reason for fallback.
        """
        self._in_fallback = True

    def reset_fallback(self) -> None:
        """Reset fallback state."""
        self._in_fallback = False
        self._overflow_count = 0


def connect(ipc_path: str | None = None) -> Fp8Manager:
    """Connect to the agent and create an FP8 manager.

    Args:
        ipc_path: Path to agent IPC socket.

    Returns:
        FP8Manager instance.

    Example:
        ```python
        from gpu_aware import fp8

        manager = fp8.connect()
        policy = manager.request_policy(model_id="gpt-7b")
        model = manager.wrap_model(model, policy)
        ```
    """
    from gpu_aware.agent import connect as agent_connect

    agent = agent_connect(ipc_path)
    return Fp8Manager(agent)


class Fp8Manager:
    """Manager for FP8 precision configuration.

    Provides utilities for wrapping models with FP8 precision
    and managing calibration.
    """

    def __init__(self, agent: AgentClient) -> None:
        """Initialize the FP8 manager.

        Args:
            agent: Agent client for communication.
        """
        self._agent = agent
        self._session: Any = None
        self._context: Fp8Context | None = None

    def request_policy(self, model_id: str) -> Fp8Policy:
        """Request FP8 policy for a model.

        Args:
            model_id: Model identifier.

        Returns:
            FP8 policy from the coordinator.
        """
        if self._session is None:
            self._session = self._agent.start_session(
                run_id=f"fp8-{model_id}",
                model_id=model_id,
                features=["fp8"],
            )
        return self._session.get_fp8_policy()

    def wrap_model(
        self,
        model: nn.Module,
        policy: Fp8Policy,
    ) -> nn.Module:
        """Wrap a model with FP8 precision.

        This function applies FP8 precision to model layers
        based on the policy configuration.

        Args:
            model: PyTorch model to wrap.
            policy: FP8 policy from the agent.

        Returns:
            Model with FP8 precision applied.

        Example:
            ```python
            policy = manager.request_policy(model_id="gpt-7b")
            model = manager.wrap_model(model, policy)
            ```
        """
        if not policy.enabled:
            return model

        # Apply FP8 to matching layers
        for name, module in model.named_modules():
            if self._should_apply_fp8(name, module, policy):
                self._apply_fp8_to_module(module, policy)

        return model

    def _should_apply_fp8(
        self,
        name: str,
        module: nn.Module,
        policy: Fp8Policy,
    ) -> bool:
        """Check if FP8 should be applied to a module.

        Args:
            name: Module name.
            module: The module.
            policy: FP8 policy.

        Returns:
            True if FP8 should be applied.
        """
        try:
            import torch.nn as nn
        except ImportError:
            return False

        # Only apply to linear and matmul operations
        if not isinstance(module, (nn.Linear,)):
            return False

        # Check layer patterns
        for pattern in policy.layers:
            if pattern == "*" or fnmatch.fnmatch(name, pattern):
                return True

        return False

    def _apply_fp8_to_module(
        self,
        module: nn.Module,
        policy: Fp8Policy,
    ) -> None:
        """Apply FP8 configuration to a module.

        Args:
            module: Module to configure.
            policy: FP8 policy.
        """
        # In a real implementation, this would:
        # 1. Wrap with vendor-specific FP8 layers (TransformerEngine, etc.)
        # 2. Configure scale factors
        # 3. Set up calibration observers
        pass

    def start_calibration(
        self,
        calibration_steps: int = 512,
    ) -> CalibrationContext:
        """Start FP8 calibration.

        Args:
            calibration_steps: Number of steps for calibration.

        Returns:
            Calibration context manager.
        """
        return CalibrationContext(self, calibration_steps)

    @contextmanager
    def fp8_context(self, policy: Fp8Policy) -> Iterator[Fp8Context]:
        """Create FP8 execution context.

        Args:
            policy: FP8 policy.

        Yields:
            FP8 context for the training step.
        """
        self._context = Fp8Context(policy)
        try:
            yield self._context
        finally:
            self._context = None


class CalibrationContext:
    """Context for FP8 calibration.

    Manages the calibration phase where scale factors
    are computed from activation statistics.
    """

    def __init__(
        self,
        manager: Fp8Manager,
        steps: int,
    ) -> None:
        """Initialize calibration context.

        Args:
            manager: FP8 manager.
            steps: Number of calibration steps.
        """
        self._manager = manager
        self._total_steps = steps
        self._current_step = 0
        self._active = False
        self._stats: dict[str, Any] = {}

    @property
    def is_complete(self) -> bool:
        """Check if calibration is complete."""
        return self._current_step >= self._total_steps

    @property
    def progress(self) -> float:
        """Get calibration progress (0-1)."""
        return min(1.0, self._current_step / self._total_steps)

    def step(self) -> None:
        """Record a calibration step."""
        self._current_step += 1

    def __enter__(self) -> CalibrationContext:
        """Start calibration."""
        self._active = True
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """End calibration."""
        self._active = False


def detect_fp8_support() -> dict[str, bool]:
    """Detect FP8 hardware and software support.

    Returns:
        Dictionary with support flags for different backends.

    Example:
        ```python
        support = detect_fp8_support()
        if support["nvidia_te"]:
            print("NVIDIA Transformer Engine available")
        ```
    """
    support = {
        "nvidia_te": False,
        "amd_rocm": False,
        "intel_onednn": False,
        "cuda_compute_90": False,
    }

    try:
        import torch

        if torch.cuda.is_available():
            # Check for Hopper architecture (compute capability 9.0+)
            for i in range(torch.cuda.device_count()):
                cap = torch.cuda.get_device_capability(i)
                if cap[0] >= 9:
                    support["cuda_compute_90"] = True
                    break
    except ImportError:
        pass

    try:
        import transformer_engine

        support["nvidia_te"] = True
    except ImportError:
        pass

    return support
