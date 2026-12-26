"""Hugging Face ``Trainer`` callback that applies obuka plans.

Install with ``pip install 'gpu-aware[hf]'``.

Example::

    from transformers import Trainer, TrainingArguments
    from gpu_aware.integrations.hf import ObukaTrainerCallback

    obuka = ObukaTrainerCallback(run_id="run-1", model_id="gpt-7b")  # first
    args = TrainingArguments(output_dir="out", **obuka.training_args_kwargs())
    model = obuka.prepare_model(model)                                 # FP8 swap
    trainer = Trainer(model=model, args=args, train_dataset=ds, callbacks=[obuka])
    obuka.attach(trainer)                                               # AGO hook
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
  :meth:`ObukaTrainerCallback.attach` gives the callback access to the
  Trainer's actual DDP wrapper, so the AGO hook can be registered at the first
  ``on_step_begin``, before backward.
"""

from __future__ import annotations

import time
from typing import Any
from weakref import ReferenceType, ref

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
        self._trainer_ref: ReferenceType[Any] | None = None
        self._ago_hook_pending = False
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

    def attach(self, trainer: Any) -> None:
        """Attach to the Trainer that owns this callback, before calling train().

        Pass the callback in Trainer(callbacks=...) as usual. Attachment lets
        us access model_wrapped after Accelerate has constructed DDP.
        """
        self._trainer_ref = ref(trainer)

    # -------------------------------------------------------------- lifecycle
    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        run = self.run
        self._ago_hook_pending = False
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
                if self._trainer_ref is not None and self._trainer_ref() is not None:
                    self._ago_hook_pending = True
                    run._record("ago_hook", "pending: awaiting the first training step")
                else:
                    run._record(
                        "ago_hook",
                        "skipped: call attach(trainer) before Trainer.train() to access "
                        "the DDP wrapper",
                    )
            else:
                run._record("ago_hook", "skipped: single process, no DDP")

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self._ago_hook_pending:
            # Accelerate now owns the final wrapper. Consume the registration
            # attempt once: DDP permits only one comm hook per model.
            self._ago_hook_pending = False
            trainer = self._trainer_ref() if self._trainer_ref is not None else None
            if trainer is None:
                self.run._record("ago_hook", "skipped: attached Trainer no longer exists")
            else:
                self.run.register_ago_hook(getattr(trainer, "model_wrapped", None))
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
