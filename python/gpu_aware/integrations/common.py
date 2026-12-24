"""Framework-neutral core shared by the Lightning and Hugging Face callbacks.

:class:`ObukaRun` connects to the local agent, starts a session and applies
each obuka feature at the point in the training lifecycle where it can take
effect. It mirrors the order in ``bench/runner.py``:

1. TAC: NCCL environment variables, set before ``init_process_group``.
2. FP8: ``te.Linear`` swap, before the optimizer is built (needs a CUDA device
   and Transformer Engine).
3. AGO: the DDP ``bucket_cap_mb`` the plan implies (only settable when DDP is
   constructed) and the AGO comm hook, registered on the DDP-wrapped model.

Every decision lands in :attr:`ObukaRun.feature_status`, so a run records which
features engaged and why the others did not.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from contextlib import nullcontext
from typing import Any

logger = logging.getLogger("gpu_aware.integrations")

ALL_FEATURES = ("tac", "ago", "fp8")


def _dist_initialized() -> bool:
    try:
        import torch.distributed as dist
    except ImportError:
        return False
    return dist.is_available() and dist.is_initialized()


class ObukaRun:
    """One training run's connection to the obuka agent.

    Args:
        run_id: Unique run identifier sent to the agent.
        model_id: Model identifier sent to the agent (e.g. ``"gpt-7b"``).
        ipc_path: Agent IPC path. Defaults to ``GPU_AWARE_AGENT_URI`` or
            ``/tmp/gpu-aware-agent.ipc``.
        features: Features to apply, any of ``"tac"``, ``"ago"``, ``"fp8"``.
        metrics_interval: Submit step metrics to the agent every N steps
            (0 disables submission).
        strict: If True, a failed agent connection raises. If False (the
            default) the run continues unchanged and the failure is recorded.

    Construct it *before* the framework creates the process group, so the TAC
    environment reaches NCCL.
    """

    def __init__(
        self,
        run_id: str,
        model_id: str,
        ipc_path: str | None = None,
        features: Iterable[str] = ALL_FEATURES,
        metrics_interval: int = 10,
        strict: bool = False,
    ) -> None:
        self.run_id = run_id
        self.model_id = model_id
        self.features = tuple(features)
        unknown = sorted(set(self.features) - set(ALL_FEATURES))
        if unknown:
            raise ValueError(
                f"unknown obuka features {unknown}; expected a subset of {ALL_FEATURES}"
            )
        self.metrics_interval = metrics_interval
        self.feature_status: dict[str, Any] = {}
        self.agent: Any = None
        self.agent_kind = "none"
        self.session: Any = None
        self._ago_config: Any = None
        self._fp8_mgr: Any = None
        self._fp8_model: Any = None
        self.metrics_submitted = 0

        try:
            from gpu_aware.agent import connect

            self.agent = connect(ipc_path)
            self.session = self.agent.start_session(
                run_id=run_id, model_id=model_id, features=list(self.features)
            )
        except Exception as exc:  # noqa: BLE001
            if strict:
                raise
            self.agent = None
            self.session = None
            self._record("session", f"unavailable: {exc}")
            for feature in self.features:
                self._record(feature, "skipped: no agent session")
            return

        # AgentClient falls back to canned responses when pynng is missing
        # (issue #31). Say so, so nobody mistakes a mock plan for a real one.
        mock = getattr(self.agent, "_socket", "unknown") is None
        self.agent_kind = "mock" if mock else "agent"
        self._record("session", "connected (mock agent: canned plans)" if mock else "connected")

        if "tac" in self.features:
            self._apply_tac_env()
        if "ago" in self.features:
            self._ago_config = self.session.get_ago_config()

    # ------------------------------------------------------------------ util
    @property
    def connected(self) -> bool:
        return self.session is not None

    def _record(self, key: str, value: Any) -> None:
        self.feature_status[key] = value
        if isinstance(value, str) and value.startswith(("skipped", "unavailable", "failed")):
            logger.warning("obuka %s: %s", key, value)
        else:
            logger.info("obuka %s: %s", key, value)

    # ------------------------------------------------------------------- TAC
    def _apply_tac_env(self) -> None:
        if _dist_initialized():
            self._record(
                "tac",
                "skipped: the process group already exists, so NCCL will not read the "
                "TAC environment; construct the callback before the Trainer "
                "(Lightning) or before TrainingArguments (Hugging Face)",
            )
            return
        from gpu_aware.tac import nccl_env_from_plan

        env = nccl_env_from_plan(self.session.get_tac_config())
        os.environ.update(env)
        self._record("tac", {"nccl_env": env})

    # ------------------------------------------------------------------- AGO
    @property
    def bucket_cap_mb(self) -> int | None:
        """DDP ``bucket_cap_mb`` implied by the AGO plan (None without AGO)."""
        if self._ago_config is None:
            return None
        from gpu_aware.ago import bucket_cap_mb_from_config

        return bucket_cap_mb_from_config(self._ago_config)

    def check_bucket_cap(self, actual_mb: float | None) -> None:
        """Record whether the framework's DDP bucket cap matches the plan."""
        want = self.bucket_cap_mb
        if want is None:
            return
        if actual_mb is not None and abs(float(actual_mb) - want) < 1e-6:
            self._record("ago_bucket_cap_mb", want)
        else:
            self._record(
                "ago_bucket_cap_mb",
                f"skipped: DDP was built with bucket_cap_mb={actual_mb}, the plan asks for "
                f"{want}; pass the callback's ddp_kwargs() / training_args_kwargs() when "
                "building the strategy or TrainingArguments",
            )

    def register_ago_hook(self, ddp_model: Any) -> None:
        """Register the AGO comm hook on a DDP-wrapped model."""
        if self._ago_config is None:
            return
        try:
            from torch.nn.parallel import DistributedDataParallel as DDP
        except ImportError:
            self._record("ago_hook", "skipped: PyTorch distributed unavailable")
            return
        if not isinstance(ddp_model, DDP):
            self._record(
                "ago_hook",
                f"skipped: the model is {type(ddp_model).__name__}, not DistributedDataParallel "
                "(a single process, or another strategy such as FSDP, see #34)",
            )
            return
        from gpu_aware.ago import register_comm_hook

        try:
            register_comm_hook(ddp_model, self._ago_config)
        except Exception as exc:  # noqa: BLE001
            self._record("ago_hook", f"failed: {exc}")
            return
        import torch

        mode = "overlap on a CUDA comm stream" if torch.cuda.is_available() else (
            "plain averaged all_reduce (no CUDA device, so no overlap)"
        )
        self._record("ago_hook", f"registered: {mode}")

    # ------------------------------------------------------------------- FP8
    def apply_fp8(self, model: Any) -> Any:
        """Swap ``nn.Linear`` layers for Transformer Engine FP8 layers.

        Call before the optimizer is built. Returns the (possibly changed)
        model; on CPU or without Transformer Engine it is returned unchanged
        and the reason is recorded.
        """
        if "fp8" not in self.features or not self.connected:
            return model
        try:
            import torch
        except ImportError:
            self._record("fp8", "skipped: PyTorch unavailable")
            return model
        if not torch.cuda.is_available():
            self._record(
                "fp8", "skipped: no CUDA device (FP8 needs SM 8.9+ and Transformer Engine)"
            )
            return model
        from gpu_aware.fp8 import Fp8Manager, detect_fp8_support

        if not detect_fp8_support()["nvidia_te"]:
            self._record("fp8", "skipped: transformer_engine is not installed (extra: fp8)")
            return model
        policy = self.session.get_fp8_policy()
        if not policy.enabled:
            self._record("fp8", "skipped: the agent's FP8 policy is disabled")
            return model
        self._fp8_mgr = Fp8Manager(self.agent)
        model = self._fp8_mgr.wrap_model(model, policy)
        self._fp8_model = model
        skip = getattr(model, "_obuka_fp8_skip_reason", None)
        if skip:
            self._record("fp8", f"skipped: {skip}")
        else:
            self._record("fp8", {"layers_swapped": getattr(model, "_obuka_fp8_swap_count", 0),
                                 "format": policy.format})
        return model

    def fp8_autocast(self) -> Any:
        """Context for one forward/backward; a no-op unless FP8 engaged."""
        if self._fp8_mgr is None or self._fp8_model is None:
            return nullcontext()
        return self._fp8_mgr.fp8_autocast(self._fp8_model)

    # --------------------------------------------------------------- metrics
    def maybe_submit(self, step: int, metrics: dict[str, Any]) -> bool:
        """Submit metrics every ``metrics_interval`` steps. Returns True if sent."""
        if not self.connected or self.metrics_interval <= 0:
            return False
        if step % self.metrics_interval != 0:
            return False
        try:
            self.session.submit_metrics(step, metrics)
        except Exception as exc:  # noqa: BLE001
            self._record("metrics", f"failed: {exc}")
            return False
        self.metrics_submitted += 1
        return True

    def end(self) -> None:
        """End the agent session (idempotent)."""
        if self.session is not None and self.session.is_active:
            try:
                self.session.end()
            except Exception as exc:  # noqa: BLE001
                logger.warning("obuka: ending the session failed: %s", exc)

