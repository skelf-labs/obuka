"""PyTorch Lightning callback that applies obuka plans.

Install with ``pip install 'gpu-aware[lightning]'``. Works with ``lightning``
(``lightning.pytorch``) or the older ``pytorch_lightning`` package.

Example::

    from lightning.pytorch import Trainer
    from lightning.pytorch.strategies import DDPStrategy
    from gpu_aware.integrations.lightning import ObukaCallback

    obuka = ObukaCallback(run_id="run-1", model_id="gpt-7b")  # before the Trainer
    trainer = Trainer(
        accelerator="gpu", devices=8,
        strategy=DDPStrategy(**obuka.ddp_kwargs()),
        callbacks=[obuka],
    )
    trainer.fit(model, datamodule)
    print(obuka.feature_status)

Lifecycle (Lightning 2.x ``Trainer._run``): the process group is created in
``strategy.setup_environment()``, then callbacks' ``setup``, then
``strategy.setup()`` wraps the model in DDP and builds the optimizers, then
``on_fit_start``. So TAC is applied when the callback is constructed, FP8 in
``setup`` (before the optimizer exists), and the AGO comm hook in
``on_fit_start`` (after the DDP wrap, before the first backward).
"""

from __future__ import annotations

import time
from typing import Any

from gpu_aware.integrations.common import ALL_FEATURES, ObukaRun

try:
    from lightning.pytorch.callbacks import Callback
except ImportError:  # pragma: no cover - depends on what is installed
    try:
        from pytorch_lightning.callbacks import Callback
    except ImportError as exc:
        raise ImportError(
            "gpu_aware.integrations.lightning needs PyTorch Lightning: "
            "pip install 'gpu-aware[lightning]'"
        ) from exc


def _loss_value(outputs: Any) -> float | None:
    loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
    if loss is None:
        return None
    try:
        return float(loss.detach().item()) if hasattr(loss, "detach") else float(loss)
    except (TypeError, ValueError, RuntimeError):
        return None


class ObukaCallback(Callback):
    """Apply an obuka plan (TAC, AGO, FP8) inside a Lightning ``Trainer``.

    Args:
        run_id, model_id, ipc_path, features, metrics_interval, strict: see
            :class:`gpu_aware.integrations.common.ObukaRun`.

    Construct the callback before ``Trainer(...)``: the TAC environment has to
    be in place before Lightning creates the process group. After ``fit``,
    :attr:`feature_status` says which features engaged and why the others
    did not.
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
        super().__init__()
        self.run = ObukaRun(run_id, model_id, ipc_path, features, metrics_interval, strict)
        self._t0: float | None = None
        self._fp8_ctx: Any = None

    @property
    def feature_status(self) -> dict[str, Any]:
        return self.run.feature_status

    def ddp_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``DDPStrategy`` (the plan's bucket cap)."""
        cap = self.run.bucket_cap_mb
        return {} if cap is None else {"bucket_cap_mb": cap}

    # -------------------------------------------------------------- lifecycle
    def setup(self, trainer: Any, pl_module: Any, stage: str) -> None:
        if stage == "fit":
            # In place: Lightning keeps its reference to pl_module.
            self.run.apply_fp8(pl_module)

    def on_fit_start(self, trainer: Any, pl_module: Any) -> None:
        if self.run._ago_config is None:
            return
        model = getattr(trainer.strategy, "model", None)
        try:
            from torch.nn.parallel import DistributedDataParallel as DDP
        except ImportError:
            DDP = ()  # type: ignore[assignment]  # noqa: N806
        if isinstance(model, DDP):
            self.run.check_bucket_cap(model.bucket_bytes_cap / (1024 * 1024))
        self.run.register_ago_hook(model)

    def on_train_batch_start(
        self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int
    ) -> None:
        self._t0 = time.perf_counter()
        self._fp8_ctx = self.run.fp8_autocast()
        self._fp8_ctx.__enter__()

    def on_train_batch_end(
        self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        if self._fp8_ctx is not None:
            self._fp8_ctx.__exit__(None, None, None)
            self._fp8_ctx = None
        metrics: dict[str, Any] = {}
        if self._t0 is not None:
            metrics["step_time_ms"] = (time.perf_counter() - self._t0) * 1000
        loss = _loss_value(outputs)
        if loss is not None:
            metrics["loss"] = loss
        self.run.maybe_submit(trainer.global_step, metrics)

    def teardown(self, trainer: Any, pl_module: Any, stage: str) -> None:
        if stage == "fit":
            self.run.end()
