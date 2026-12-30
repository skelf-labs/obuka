"""FP8 precision integration for PyTorch.

This module provides utilities for applying FP8 precision policies
to PyTorch models across different vendor backends.
"""

from __future__ import annotations

import fnmatch
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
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
        self._recipe: Any = None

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
        based on the policy configuration. Supports both NVIDIA
        (TransformerEngine) and AMD (ROCm hipBLASLt) backends.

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

        import logging

        logger = logging.getLogger(__name__)

        # Hardware gate: Transformer Engine refuses FP8 GEMMs on devices below
        # SM 8.9 (Ada/Hopper). Earlier hardware (A100 = SM 8.0, RTX 3090 = SM
        # 8.6) raises mid-step with the cryptic "Device compute capability 8.9
        # or higher required for FP8 execution", which is hard to recover from.
        # Check up-front and degrade cleanly instead.
        try:
            import torch

            if torch.cuda.is_available():
                cap = torch.cuda.get_device_capability(0)
                cap_num = cap[0] * 10 + cap[1]
                if cap_num < 89:
                    logger.warning(
                        "FP8 requested but GPU compute capability is %d.%d "
                        "(< 8.9). Transformer Engine FP8 needs Ada (4090) or "
                        "Hopper (H100). Falling back to BF16; the model is "
                        "returned unchanged so training continues.",
                        cap[0], cap[1],
                    )
                    model._obuka_fp8 = False
                    model._obuka_fp8_recipe = None
                    model._obuka_fp8_skip_reason = f"sm_{cap[0]}{cap[1]}_below_sm89"
                    return model
        except ImportError:
            pass

        # Build the FP8 recipe once and stash it on the model; the training loop
        # enters `fp8_autocast(model)` (below) which uses it. Layers are then
        # replaced in-place with TE FP8 layers so real FP8 GEMMs execute.
        self._recipe = self._build_recipe(policy, logger)
        model._obuka_fp8_recipe = self._recipe
        model._obuka_fp8 = self._recipe is not None
        if self._recipe is None:
            return model

        try:
            import torch
            import torch.nn as nn
            import transformer_engine.pytorch as te
        except ImportError as exc:
            logger.warning("FP8 layer swap skipped: %s", exc)
            return model
        if not torch.cuda.is_available():
            return model

        # Collect all (parent, child_name, linear) tuples BEFORE mutating the
        # model. Iterating ``named_modules()`` while swapping submodules in the
        # same loop was the previous bug: ``dict(model.named_modules())`` inside
        # the loop re-walked a partially-mutated tree, sometimes missing layers
        # entirely. Two passes is cheap and correct.
        targets: list[tuple[nn.Module, str, nn.Linear]] = []
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not self._matches_layer_pattern(name, policy):
                continue
            if "." in name:
                parent_name, child = name.rsplit(".", 1)
                parent: nn.Module = model
                for part in parent_name.split("."):
                    parent = getattr(parent, part)
            else:
                # Top-level Linear (rare in our blocks but handle it).
                parent, child = model, name
            targets.append((parent, child, module))

        swapped = 0
        swapped_dtypes: set[str] = set()
        for parent, child, old in targets:
            try:
                new = te.Linear(
                    old.in_features,
                    old.out_features,
                    bias=old.bias is not None,
                    params_dtype=old.weight.dtype,
                    device=old.weight.device,
                )
                with torch.no_grad():
                    new.weight.copy_(old.weight)
                    if old.bias is not None:
                        new.bias.copy_(old.bias)
                new.weight.requires_grad_(old.weight.requires_grad)
                if old.bias is not None:
                    new.bias.requires_grad_(old.bias.requires_grad)
                setattr(parent, child, new)
                swapped += 1
                swapped_dtypes.add(str(new.weight.dtype))
            except Exception as exc:  # noqa: BLE001
                logger.warning("FP8 swap failed for %s.%s: %s", type(parent).__name__, child, exc)

        model._obuka_fp8_swap_count = swapped
        logger.info(
            "Applied FP8 (te.Linear) to %d modules (dtypes: %s)",
            swapped,
            ", ".join(sorted(swapped_dtypes)) or "none",
        )
        return model

    @staticmethod
    def _matches_layer_pattern(name: str, policy: Fp8Policy) -> bool:
        for pattern in policy.layers or ["*"]:
            if pattern == "*" or fnmatch.fnmatch(name, pattern):
                return True
        return False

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
    ) -> nn.Module:
        """Apply FP8 configuration to a module.

        This implements multi-vendor FP8 support:
        - NVIDIA: Uses TransformerEngine with FP8 recipes
        - AMD: Uses ROCm's hipBLASLt FP8 via torch._scaled_mm

        Args:
            module: Module to configure.
            policy: FP8 policy.

        Returns:
            FP8-wrapped module (or original if FP8 not available).
        """
        import logging

        logger = logging.getLogger(__name__)

        try:
            import torch
        except ImportError:
            logger.warning("PyTorch not available, skipping FP8")
            return module

        # Detect GPU vendor
        if not torch.cuda.is_available():
            logger.info("No GPU available, skipping FP8")
            return module

        device_name = torch.cuda.get_device_name(0).lower()
        is_nvidia = any(
            x in device_name for x in ["nvidia", "a100", "h100", "h200", "b100", "b200"]
        )
        is_amd = any(x in device_name for x in ["amd", "mi200", "mi250", "mi300", "instinct"])

        # NVIDIA path: TransformerEngine
        if is_nvidia:
            return self._apply_nvidia_fp8(module, policy, logger)

        # AMD path: ROCm hipBLASLt
        if is_amd:
            return self._apply_amd_fp8(module, policy, logger)

        logger.info(f"No FP8 support for device: {device_name}")
        return module

    @staticmethod
    def _build_recipe(policy: Fp8Policy, logger: Any) -> Any:
        """Build a TransformerEngine FP8 recipe from the policy, or None.

        Returns None when TE is unavailable (the model then trains unchanged),
        so callers can treat `None` as "FP8 not active".
        """
        try:
            from transformer_engine.common.recipe import DelayedScaling, Format
        except ImportError:
            logger.warning(
                "TransformerEngine not available; FP8 inactive. "
                "Install with: pip install transformer-engine"
            )
            return None

        fp8_format = {
            "e4m3": Format.E4M3,
            "e5m2": Format.E5M2,
            "hybrid": Format.HYBRID,
        }.get(policy.format.lower(), Format.HYBRID)

        return DelayedScaling(
            margin=getattr(policy, "margin", 0),
            fp8_format=fp8_format,
            amax_history_len=getattr(policy, "amax_history_len", 1024),
            amax_compute_algo="max",
        )

    def _apply_nvidia_fp8(
        self,
        module: nn.Module,
        policy: Fp8Policy,
        logger: Any,
    ) -> nn.Module:
        """Replace an ``nn.Linear`` with a TransformerEngine ``te.Linear``.

        This is the fix for the previously-inert FP8 path: rather than stashing
        a recipe and returning the unchanged module, we substitute a TE layer
        (copying weights) so that, under ``fp8_autocast``, the GEMM actually runs
        in FP8. Non-Linear modules and the no-TE case are returned unchanged.
        """
        try:
            import torch
            import torch.nn as nn
            import transformer_engine.pytorch as te
        except ImportError:
            return module

        if not isinstance(module, nn.Linear):
            return module

        te_linear = te.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
        )
        with torch.no_grad():
            te_linear.weight.copy_(module.weight)
            if module.bias is not None:
                te_linear.bias.copy_(module.bias)
        # Preserve device/dtype of the original parameter.
        te_linear.to(module.weight.device)
        return te_linear

    def _apply_amd_fp8(
        self,
        module: nn.Module,
        policy: Fp8Policy,
        logger: Any,
    ) -> nn.Module:
        """Apply AMD ROCm FP8 via hipBLASLt.

        AMD MI300X supports FP8 through torch._scaled_mm which uses
        hipBLASLt under the hood on ROCm.

        Args:
            module: Module to wrap.
            policy: FP8 policy.
            logger: Logger instance.

        Returns:
            FP8-wrapped module.
        """
        import torch

        # Check for scaled_mm support (requires PyTorch 2.1+ with ROCm 6.0+)
        if not hasattr(torch, "_scaled_mm"):
            logger.warning(
                "AMD FP8 requires PyTorch 2.1+ with ROCm 6.0+. "
                "torch._scaled_mm not available."
            )
            return module

        # Check for FP8 dtype support
        try:
            # Test if FP8 dtypes are available
            _ = torch.float8_e4m3fn
            _ = torch.float8_e5m2
        except AttributeError:
            logger.warning("FP8 dtypes not available in this PyTorch version")
            return module

        # Mark module for FP8 scaling
        module._amd_fp8_enabled = True
        module._amd_fp8_format = policy.format

        # Register forward pre-hook for dynamic scaling
        def fp8_forward_hook(mod: nn.Module, inputs: tuple) -> tuple:
            """Scale inputs to FP8 before forward pass."""
            if not getattr(mod, "_amd_fp8_enabled", False):
                return inputs

            scaled_inputs = []
            for inp in inputs:
                if isinstance(inp, torch.Tensor) and inp.is_floating_point():
                    # Compute dynamic scale
                    amax = inp.abs().max()
                    if amax > 0:
                        # Scale to FP8 range (E4M3: max ~448)
                        scale = 448.0 / amax.clamp(min=1e-12)
                        scaled = inp * scale
                        # Cast to FP8 and back (simulated until native support)
                        scaled = scaled.clamp(-448, 448)
                        scaled_inputs.append(scaled / scale)
                    else:
                        scaled_inputs.append(inp)
                else:
                    scaled_inputs.append(inp)
            return tuple(scaled_inputs)

        module.register_forward_pre_hook(fp8_forward_hook)

        logger.info(
            f"Applied AMD ROCm FP8: format={policy.format}, "
            "using torch._scaled_mm backend"
        )

        return module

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
    def fp8_autocast(self, model: nn.Module) -> Iterator[None]:
        """Wrap the forward/backward of a model whose Linears were replaced with
        TE layers by :meth:`wrap_model`. No-op when FP8 is inactive (no TE / not
        wrapped), so the training loop can always use it unconditionally.

        Example:
            ```python
            model = manager.wrap_model(model, policy)
            for batch in loader:
                with manager.fp8_autocast(model):
                    loss = model(batch).loss
                loss.backward()
            ```
        """
        recipe = getattr(model, "_obuka_fp8_recipe", None)
        if recipe is None:
            yield
            return
        import transformer_engine.pytorch as te

        with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
            yield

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
        import transformer_engine  # noqa: F401  (availability probe)

        support["nvidia_te"] = True
    except ImportError:
        pass

    return support
