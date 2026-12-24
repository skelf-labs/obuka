"""Hugging Face ``Trainer`` callback that applies obuka plans.

Install with ``pip install 'gpu-aware[hf]'``.

Example::

    from transformers import Trainer, TrainingArguments
    from gpu_aware.integrations.hf import ObukaTrainerCallback

    obuka = ObukaTrainerCallback(run_id="run-1", model_id="gpt-7b")  # first
    args = TrainingArguments(output_dir="out", **obuka.training_args_kwargs())
    model = obuka.prepare_model(model)                                 # FP8 swap
    trainer = Trainer(model=model, args=args, train_dataset=ds, callbacks=[obuka])
    trainer.train()
    print(obuka.feature_status)

The ``Trainer`` owns more of the lifecycle than Lightning does, so three steps
happen outside the callback hooks:

- TAC: ``TrainingArguments`` creates the process group, so the callback must be
  constructed first (it sets the NCCL environment in ``__init__``).
- FP8: the ``Trainer`` builds the optimizer before ``on_train_begin``, so the
  layer swap is :meth:`ObukaTrainerCallback.prepare_model`, called before
  ``Trainer(...)``. FP8 autocast is entered per step, between
  ``on_step_begin`` and ``on_step_end``.
- AGO: the DDP wrap happens inside Accelerate, which accepts only its built-in
  comm hooks. The plan's bucket cap goes in through
  ``TrainingArguments(ddp_bucket_cap_mb=...)`` (:meth:`training_args_kwargs`);
  the AGO comm hook itself is recorded as skipped.
"""

from __future__ import annotations

import time
from typing import Any

from gpu_aware.integrations.common import ALL_FEATURES, ObukaRun

try:
    from transformers import TrainerCallback
except ImportError as exc:  # pragma: no cover - depends on what is installed
    raise ImportError(
        "gpu_aware.integrations.hf needs transformers: pip install 'gpu-aware[hf]'"
    ) from exc


class ObukaTrainerCallback(TrainerCallback):
    """Apply an obuka plan inside a Hugging Face ``Trainer``.

    Args:
        run_id, model_id, ipc_path, features, metrics_interval, strict: see
            :class:`gpu_aware.integrations.common.ObukaRun`.
    """

    def __init__(
        self,
        run_id: str,
        model_id: str,
        ipc_path: str | None = None,
        features: tuple[str, ...] = ALL_FEATURES,
        metrics_interval: int = 10,
        strict: bool = False,
    ) -> None:
        self.run = ObukaRun(run_id, model_id, ipc_path, features, metrics_interval, strict)
        self._prepared = False
        self._t0: float | None = None
        self._fp8_ctx: Any = None
        self._last_loss: float | None = None

    @property
    def feature_status(self) -> dict[str, Any]:
        return self.run.feature_status

    def training_args_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``TrainingArguments`` (the plan's bucket cap)."""
        cap = self.run.bucket_cap_mb
        return {} if cap is None else {"ddp_bucket_cap_mb": cap}

    def prepare_model(self, model: Any) -> Any:
        """FP8 layer swap; call before ``Trainer(...)`` builds the optimizer."""
        self._prepared = True
        return self.run.apply_fp8(model)

    # -------------------------------------------------------------- lifecycle
    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        run = self.run
        if not run.connected:
            return
        if "fp8" in run.features and not self._prepared:
            run._record(
                "fp8",
                "skipped: prepare_model() was not called before Trainer(...), and the "
                "Trainer has already built the optimizer",
            )
        if run._ago_config is not None:
            if getattr(args, "world_size", 1) > 1:
                run.check_bucket_cap(getattr(args, "ddp_bucket_cap_mb", None))
                run._record(
                    "ago_hook",
                    "skipped: Accelerate owns the DDP wrap and accepts only its built-in "
                    "comm hooks; use the Lightning callback or a hand-written loop for the "
                    "AGO hook",
                )
            else:
                run._record("ago_hook", "skipped: single process, no DDP")

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self._t0 = time.perf_counter()
        self._fp8_ctx = self.run.fp8_autocast()
        self._fp8_ctx.__enter__()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self._fp8_ctx is not None:
            self._fp8_ctx.__exit__(None, None, None)
            self._fp8_ctx = None
        metrics: dict[str, Any] = {}
        if self._t0 is not None:
            metrics["step_time_ms"] = (time.perf_counter() - self._t0) * 1000
        if self._last_loss is not None:
            metrics["loss"] = self._last_loss
        self.run.maybe_submit(state.global_step, metrics)

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
        if logs and "loss" in logs:
            try:
                self._last_loss = float(logs["loss"])
            except (TypeError, ValueError):
                pass

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.run.end()
