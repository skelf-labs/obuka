"""Lightning and Hugging Face callbacks, on CPU with the SDK's mock agent.

The framework tests skip when the framework is not installed; CI installs the
``lightning`` and ``hf`` extras in a separate job.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from gpu_aware.integrations.common import ObukaRun  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


class Recorder:
    """Wrap a session's submit_metrics to see what reaches the agent."""

    def __init__(self, run: ObukaRun) -> None:
        self.calls: list[tuple[int, dict]] = []
        orig = run.session.submit_metrics

        def submit(step: int, metrics: dict) -> None:
            self.calls.append((step, dict(metrics)))
            orig(step, metrics)

        run.session.submit_metrics = submit


# ---------------------------------------------------------------- core
def test_core_mock_session_is_labelled() -> None:
    run = ObukaRun("r", "m")
    assert run.connected
    assert run.agent_kind == "mock"
    assert run.feature_status["session"].startswith("connected (mock agent")
    assert run.feature_status["tac"] == {"nccl_env": {}}  # mock plan has no rings
    assert run.bucket_cap_mb == 25  # mock plan has no buckets: DDP default


def test_core_fp8_skipped_on_cpu() -> None:
    if torch.cuda.is_available():
        pytest.skip("CPU-only check")
    run = ObukaRun("r", "m")
    model = torch.nn.Linear(2, 2)
    assert run.apply_fp8(model) is model
    assert run.feature_status["fp8"].startswith("skipped: no CUDA device")


def test_core_unknown_feature_rejected() -> None:
    with pytest.raises(ValueError, match="unknown obuka features"):
        ObukaRun("r", "m", features=("tac", "fp16"))


def test_core_connection_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import gpu_aware.agent as agent

    def boom(*a: object, **k: object) -> None:
        raise ConnectionError("no agent")

    monkeypatch.setattr(agent, "connect", boom)
    run = ObukaRun("r", "m")
    assert not run.connected
    assert run.feature_status["session"] == "unavailable: no agent"
    assert run.feature_status["ago"] == "skipped: no agent session"
    assert run.maybe_submit(0, {"loss": 1.0}) is False
    with pytest.raises(ConnectionError):
        ObukaRun("r", "m", strict=True)


def test_core_tac_skipped_after_process_group(tmp_path: Path) -> None:
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
    try:
        run = ObukaRun("r", "m")
        assert run.feature_status["tac"].startswith("skipped: the process group already exists")
    finally:
        dist.destroy_process_group()


def test_core_metrics_interval() -> None:
    run = ObukaRun("r", "m", metrics_interval=2)
    rec = Recorder(run)
    sent = [run.maybe_submit(s, {"loss": float(s)}) for s in range(1, 6)]
    assert sent == [False, True, False, True, False]
    assert [s for s, _ in rec.calls] == [2, 4]


def test_core_bucket_cap_mismatch_is_recorded() -> None:
    run = ObukaRun("r", "m")
    run.check_bucket_cap(25.0)
    assert run.feature_status["ago_bucket_cap_mb"] == 25
    run.check_bucket_cap(100.0)
    assert run.feature_status["ago_bucket_cap_mb"].startswith("skipped: DDP was built with")


# ----------------------------------------------------------- Lightning
def _tiny_loader() -> object:
    from torch.utils.data import DataLoader, TensorDataset

    g = torch.Generator().manual_seed(1)
    x = torch.randn(64, 8, generator=g)
    return DataLoader(TensorDataset(x, x.sum(1, keepdim=True)), batch_size=8)


def test_lightning_callback_cpu_two_steps() -> None:
    pl = pytest.importorskip("lightning.pytorch")
    from gpu_aware.integrations.lightning import ObukaCallback

    class Tiny(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.net = torch.nn.Linear(8, 1)

        def training_step(self, batch, batch_idx):  # noqa: ANN001, ANN201
            x, y = batch
            return torch.nn.functional.mse_loss(self.net(x), y)

        def configure_optimizers(self):  # noqa: ANN201
            return torch.optim.SGD(self.parameters(), lr=0.1)

    cb = ObukaCallback(run_id="pl", model_id="tiny", metrics_interval=1)
    rec = Recorder(cb.run)
    trainer = pl.Trainer(accelerator="cpu", max_steps=2, logger=False,
                         enable_checkpointing=False, enable_progress_bar=False,
                         enable_model_summary=False, callbacks=[cb])
    trainer.fit(Tiny(), _tiny_loader())

    st = cb.feature_status
    assert st["session"].startswith("connected (mock agent")
    assert st["fp8"].startswith("skipped")
    assert st["ago_hook"].startswith("skipped: the model is Tiny")
    assert cb.ddp_kwargs() == {"bucket_cap_mb": 25}
    assert [s for s, _ in rec.calls] == [1, 2]
    assert all("loss" in m and m["step_time_ms"] > 0 for _, m in rec.calls)
    assert not cb.run.session.is_active  # ended in teardown


def _torchrun(example: str, out: Path, features: str) -> dict:
    env = dict(os.environ, OBUKA_EXAMPLE_MOCK="1", OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2",
           "--standalone",
           str(REPO / "examples" / example), "--features", features, "--out", str(out)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads(out.read_text())


def test_lightning_two_gloo_ranks_ago_hook_matches_plain_ddp(tmp_path: Path) -> None:
    pytest.importorskip("lightning.pytorch")
    obuka = _torchrun("lightning_cpu.py", tmp_path / "obuka.json", "tac,ago,fp8")
    plain = _torchrun("lightning_cpu.py", tmp_path / "plain.json", "")
    st = obuka["feature_status"]
    assert obuka["world_size"] == 2
    assert st["ago_bucket_cap_mb"] == 25
    assert st["ago_hook"].startswith("registered: plain averaged all_reduce")
    assert obuka["metrics_submitted"] == 4
    # Same data, same seed: with the AGO hook the run must train exactly like
    # DDP's own averaged all-reduce.
    assert obuka["weight_checksum"] == pytest.approx(plain["weight_checksum"], rel=1e-6)


# --------------------------------------------------------- Hugging Face
def test_hf_trainer_callback_cpu_two_steps(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from transformers import Trainer, TrainingArguments

    from gpu_aware.integrations.hf import ObukaTrainerCallback

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = torch.nn.Linear(8, 1)

        def forward(self, x, labels=None):  # noqa: ANN001, ANN201
            out = self.net(x)
            return {"loss": torch.nn.functional.mse_loss(out, labels), "logits": out}

    class Rows(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 64

        def __getitem__(self, i: int) -> dict:
            x = torch.full((8,), float(i % 7) / 7)
            return {"x": x, "labels": x.sum().reshape(1)}

    cb = ObukaTrainerCallback(run_id="hf", model_id="tiny", metrics_interval=1)
    rec = Recorder(cb.run)
    args = TrainingArguments(output_dir=str(tmp_path), max_steps=2, per_device_train_batch_size=8,
                             use_cpu=True, report_to=[], save_strategy="no", logging_steps=1,
                             disable_tqdm=True, **cb.training_args_kwargs())
    assert args.ddp_bucket_cap_mb == 25
    model = cb.prepare_model(Tiny())
    trainer = Trainer(model=model, args=args, train_dataset=Rows(), callbacks=[cb])
    cb.attach(trainer)
    trainer.train()

    st = cb.feature_status
    assert st["fp8"].startswith("skipped")
    assert st["ago_hook"] == "skipped: single process, no DDP"
    assert [s for s, _ in rec.calls] == [1, 2]
    assert "loss" in rec.calls[-1][1]
    assert not cb.run.session.is_active


def test_hf_fp8_without_prepare_model_is_recorded(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    from gpu_aware.integrations.hf import ObukaTrainerCallback

    cb = ObukaTrainerCallback(run_id="hf", model_id="tiny")

    class Args:
        world_size = 1

    cb.on_train_begin(Args(), None, None)
    assert cb.feature_status["fp8"].startswith("skipped: prepare_model() was not called")


def test_hf_two_gloo_ranks_ago_hook_matches_plain_ddp(tmp_path: Path) -> None:
    pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    obuka_out = tmp_path / "obuka.json"
    plain_out = tmp_path / "plain.json"
    obuka = _torchrun("hf_trainer_cpu.py", obuka_out, "tac,ago,fp8")
    plain = _torchrun("hf_trainer_cpu.py", plain_out, "")
    obuka_rank1 = json.loads(Path(f"{obuka_out}.rank1").read_text())
    plain_rank1 = json.loads(Path(f"{plain_out}.rank1").read_text())

    reference = torch.tensor(plain["weights"])
    for actual, baseline in zip((obuka, obuka_rank1), (plain, plain_rank1)):
        assert actual["world_size"] == baseline["world_size"] == 2
        st = actual["feature_status"]
        assert st["ago_bucket_cap_mb"] == 25
        assert st["ago_hook"].startswith("registered: plain averaged all_reduce")
        assert "ago_hook" not in baseline["feature_status"]
        assert actual["metrics_submitted"] == baseline["metrics_submitted"] == 4
        torch.testing.assert_close(torch.tensor(actual["weights"]), reference)
        torch.testing.assert_close(torch.tensor(baseline["weights"]), reference)


def test_hf_ago_hook_registers_once_on_first_step(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("transformers")
    from gpu_aware.integrations.hf import ObukaTrainerCallback

    cb = ObukaTrainerCallback(run_id="hf", model_id="tiny", features=("ago",))
    args = SimpleNamespace(world_size=2, ddp_bucket_cap_mb=25)
    state = SimpleNamespace(global_step=1)

    class TrainerStub:
        model_wrapped = object()

    trainer = TrainerStub()
    cb.attach(trainer)
    calls = []
    monkeypatch.setattr(cb.run, "register_ago_hook", calls.append)

    cb.on_train_begin(args, state, None)
    assert calls == []
    assert cb.feature_status["ago_hook"].startswith("pending:")
    # The wrapper can change between train-begin and the first step.
    trainer.model_wrapped = object()
    cb.on_step_begin(args, state, None)
    assert calls == [trainer.model_wrapped]
    cb.on_step_end(args, state, None)
    cb.on_step_begin(args, state, None)
    cb.on_step_end(args, state, None)
    assert calls == [trainer.model_wrapped]


@pytest.mark.parametrize("features, attach, expected", [
    (("ago",), False, "skipped: call attach(trainer)"),
    (("ago",), True, "skipped: the model is Linear"),
    ((), True, None),
])
def test_hf_ago_hook_skip_paths(
    features: tuple[str, ...], attach: bool, expected: str | None,
) -> None:
    pytest.importorskip("transformers")
    from gpu_aware.integrations.hf import ObukaTrainerCallback

    cb = ObukaTrainerCallback(run_id="hf", model_id="tiny", features=features)
    args = SimpleNamespace(world_size=2, ddp_bucket_cap_mb=25)
    state = SimpleNamespace(global_step=1)

    class TrainerStub:
        model_wrapped = torch.nn.Linear(2, 2)

    trainer = TrainerStub()
    if attach:
        cb.attach(trainer)
    cb.on_train_begin(args, state, None)
    cb.on_step_begin(args, state, None)
    cb.on_step_end(args, state, None)
    if expected is None:
        assert "ago_hook" not in cb.feature_status
    else:
        assert cb.feature_status["ago_hook"].startswith(expected)
