#!/usr/bin/env python3
"""Instance-side experiment runner (executes on the rented vast.ai GPU box).

Responsibilities:
1. Read the arm config from the environment (which of TAC/AGO/FP8 are on, and
   whether to use the independent or joint planner).
2. Bring up the obuka control plane (coordinator + agent) so plans flow through
   the real system, and apply the gpu_aware SDK hooks for the enabled features.
3. Run a fixed-step training measurement of a small GPT and record step time,
   tokens/s, peak memory, GPU power/util (NVML), and the loss curve.
4. Upload results + a ``done.json`` sentinel to Hetzner object storage; the
   controller polls for that sentinel, then tears the instance down.

This file is intentionally dependency-light at import time so it can be
syntax-checked on the CPU dev box; torch/boto3 are imported lazily inside the
functions that need them.
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --- arm / experiment config from env ------------------------------------

RESULTS_DIR = Path(os.environ.get("OBUKA_RESULTS_DIR", "/tmp/obuka-results"))


@dataclass
class ArmConfig:
    run_id: str
    arm: str
    model: str
    world_size: int
    steps: int
    warmup_steps: int
    features: list[str] = field(default_factory=list)
    planner: str = "independent"
    seed: int = 0

    @classmethod
    def from_env(cls) -> "ArmConfig":
        feats = [f for f in ("tac", "ago", "fp8") if os.environ.get(f"OBUKA_{f.upper()}_ENABLED") == "1"]
        return cls(
            run_id=os.environ.get("OBUKA_RUN_ID", "local"),
            arm=os.environ.get("OBUKA_ARM", "baseline"),
            model=os.environ.get("OBUKA_MODEL", "gpt-350m"),
            world_size=int(os.environ.get("OBUKA_WORLD_SIZE", "1")),
            steps=int(os.environ.get("OBUKA_STEPS", "200")),
            warmup_steps=int(os.environ.get("OBUKA_WARMUP_STEPS", "20")),
            features=feats,
            planner=os.environ.get("OBUKA_PLANNER", "independent"),
            seed=int(os.environ.get("OBUKA_SEED", "0")),
        )


# Minimal model size registry (hidden, layers, heads). Token/param counts are
# derived; this keeps the runner self-contained without external model defs.
MODEL_REGISTRY: dict[str, dict[str, int]] = {
    # ``gpt-tiny`` is for smoke tests — fits comfortably on a shared 12 GB GPU,
    # runs in seconds. Use the larger entries for real measurement runs.
    "gpt-tiny": {"n_layer": 4, "n_embd": 256, "n_head": 4, "seq": 256, "batch": 4},
    "gpt-350m": {"n_layer": 24, "n_embd": 1024, "n_head": 16, "seq": 1024, "batch": 8},
    "gpt-1.3b": {"n_layer": 24, "n_embd": 2048, "n_head": 16, "seq": 1024, "batch": 4},
    "gpt-2.7b": {"n_layer": 32, "n_embd": 2560, "n_head": 20, "seq": 1024, "batch": 2},
}


def _nvml_sample() -> dict[str, float]:
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
        power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
        return {"gpu_util_pct": float(util), "gpu_power_w": float(power)}
    except Exception:  # noqa: BLE001
        return {}


def train_and_measure(cfg: ArmConfig) -> dict[str, Any]:
    """Run the measurement loop. Imports torch lazily (instance-only)."""
    import torch
    import torch.nn as nn

    spec = MODEL_REGISTRY[cfg.model]
    torch.manual_seed(cfg.seed)

    # Per-rank device — must be set BEFORE any tensor/model touches CUDA so DDP
    # doesn't try to wrap a model that's on cuda:0 from a rank pinned to cuda:1
    # (the NCCL "invalid usage" error we hit). With WORLD_SIZE=1 this is just
    # cuda:0 / cpu as before.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        if world > 1:
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
        else:
            device = "cuda"
    else:
        device = "cpu"

    # Initialise the process group early; if anything between here and the DDP
    # wrap touches CUDA (model.to, randn) on the wrong device, NCCL fails.
    if world > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            backend="nccl" if device.startswith("cuda") else "gloo",
            init_method="env://",
        )

    # --- apply enabled obuka features via the SDK ---------------------------
    feature_status: dict[str, Any] = {}
    fp8_mgr = None
    fp8_policy = None
    ago_config = None
    session = None
    try:
        from gpu_aware import connect  # type: ignore

        agent = connect()
        session = agent.start_session(run_id=cfg.run_id, model_id=cfg.model)
        feature_status["session"] = "connected"

        # TAC: NCCL env MUST be set before init_process_group / first NCCL call.
        if "tac" in cfg.features:
            from gpu_aware.tac import nccl_env_from_plan

            env = nccl_env_from_plan(session.get_tac_config())
            os.environ.update(env)
            feature_status["tac"] = {"nccl_env": env}

        if "ago" in cfg.features:
            ago_config = session.get_ago_config()
            feature_status["ago"] = {"buckets": len(ago_config.buckets)}

        if "fp8" in cfg.features:
            from gpu_aware.fp8 import Fp8Manager

            fp8_mgr = Fp8Manager(agent)
            fp8_policy = session.get_fp8_policy()
            # If the operator put fp8 in the arm features, they mean it — don't
            # let an inert policy from the agent silently degrade to baseline.
            if not fp8_policy.enabled:
                fp8_policy.enabled = True
            feature_status["fp8"] = {"format": fp8_policy.format, "enabled": fp8_policy.enabled}
    except Exception as exc:  # noqa: BLE001
        feature_status["session"] = f"unavailable: {exc}"

    coordinator_planner, planner_mismatch = _coordinator_planner_status(cfg.planner)

    # Minimal transformer block — Q/K/V are *explicit* nn.Linear modules so the
    # FP8 SDK can swap every GEMM (PyTorch's nn.MultiheadAttention stores QKV
    # as a single Parameter, not nn.Linear, so it can't be swapped — that
    # halves the FP8 coverage and was the bottleneck behind our earlier
    # 1.10x measurement vs simulator's 1.62x prediction).
    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d = spec["n_embd"]
            h = spec["n_head"]
            assert d % h == 0
            self.n_head = h
            self.head_dim = d // h
            self.ln1 = nn.LayerNorm(d)
            self.q = nn.Linear(d, d)
            self.k = nn.Linear(d, d)
            self.v = nn.Linear(d, d)
            self.attn_out = nn.Linear(d, d)
            self.ln2 = nn.LayerNorm(d)
            self.mlp = nn.Sequential(
                nn.Linear(d, 4 * d),
                nn.GELU(),
                nn.Linear(4 * d, d),
            )

        def forward(self, x):  # noqa: ANN001
            B, S, D = x.shape
            h_ = self.ln1(x)
            # (B,S,D) -> (B,n_head,S,head_dim) for each of Q/K/V
            q = self.q(h_).view(B, S, self.n_head, self.head_dim).transpose(1, 2)
            k = self.k(h_).view(B, S, self.n_head, self.head_dim).transpose(1, 2)
            v = self.v(h_).view(B, S, self.n_head, self.head_dim).transpose(1, 2)
            a = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            a = a.transpose(1, 2).contiguous().view(B, S, D)
            x = x + self.attn_out(a)
            return x + self.mlp(self.ln2(x))

    model = nn.Sequential(*[Block() for _ in range(spec["n_layer"])]).to(device)

    # FP8: replace Linear layers with TE FP8 layers (real FP8 GEMMs under autocast).
    if fp8_mgr is not None and fp8_policy is not None:
        model = fp8_mgr.wrap_model(model, fp8_policy)
        # Diagnostic: count how many layers are now TE-backed. Without this we
        # had no way to tell from the uploaded result whether FP8 actually
        # engaged or silently fell through to the no-op path.
        n_te = sum(
            1 for m in model.modules()
            if type(m).__module__.startswith("transformer_engine")
        )
        feature_status["fp8_layers_swapped"] = n_te
        feature_status["fp8_recipe_present"] = getattr(model, "_obuka_fp8_recipe", None) is not None
        skip = getattr(model, "_obuka_fp8_skip_reason", None)
        if skip:
            feature_status["fp8_skipped"] = skip
    from contextlib import nullcontext

    def autocast():
        return fp8_mgr.fp8_autocast(model) if fp8_mgr is not None else nullcontext()

    params = sum(p.numel() for p in model.parameters())

    # DDP wrap (multi-GPU): bucket cap comes from the (joint-)planned AGO config;
    # register the AGO overlap comm-hook when AGO is enabled.
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP

        from gpu_aware.ago import bucket_cap_mb_from_config, register_comm_hook

        cap = bucket_cap_mb_from_config(ago_config) if ago_config is not None else 25
        model = DDP(model, device_ids=[local_rank] if device.startswith("cuda") else None, bucket_cap_mb=cap)
        if ago_config is not None and "ago" in cfg.features:
            try:
                register_comm_hook(model, ago_config)
            except Exception as exc:  # noqa: BLE001
                feature_status["ago_hook"] = f"failed: {exc}"

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(spec["batch"], spec["seq"], spec["n_embd"], device=device)

    step_times: list[float] = []
    losses: list[float] = []
    nvml: list[dict[str, float]] = []
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(cfg.steps):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with autocast():  # FP8 autocast when enabled; no-op otherwise
            out = model(x)
            loss = out.float().pow(2).mean()  # placeholder objective for timing
        loss.backward()
        opt.step()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if step >= cfg.warmup_steps:
            step_times.append(dt)
            losses.append(float(loss.detach()))
            if step % 25 == 0:
                nvml.append(_nvml_sample())

    avg_step = sum(step_times) / max(len(step_times), 1)
    tokens_per_step = spec["batch"] * spec["seq"] * cfg.world_size
    peak_mem = (
        torch.cuda.max_memory_allocated(device) / 1e9 if device.startswith("cuda") else 0.0
    )

    return {
        "run_id": cfg.run_id,
        "arm": cfg.arm,
        "model": cfg.model,
        "world_size": cfg.world_size,
        "seed": cfg.seed,
        "features": cfg.features,
        "planner": cfg.planner,
        "coordinator_planner": coordinator_planner,
        "planner_mismatch": planner_mismatch,
        "device": device,
        "param_count": params,
        "avg_step_time_s": avg_step,
        "tokens_per_sec": tokens_per_step / avg_step if avg_step > 0 else 0.0,
        "peak_mem_gb": peak_mem,
        "final_loss": losses[-1] if losses else None,
        "loss_curve": losses,
        "nvml_samples": nvml,
        "feature_status": feature_status,
        "host": socket.gethostname(),
        "timestamp": time.time(),
    }


def _coordinator_planner_status(expected: str) -> tuple[str, bool]:
    """Read the planner mode the coordinator reports on ``/status``.

    Returns ``(coordinator_planner, planner_mismatch)``. If ``/status`` is
    unreachable the mode is ``"unavailable"`` and the run continues.
    """
    base = os.environ.get("OBUKA_COORDINATOR_ADMIN", "http://127.0.0.1:8080").rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/status", timeout=2) as resp:
            payload = json.loads(resp.read().decode())
        joint = bool(payload.get("joint_planning", True))
        reported = "joint" if joint else "independent"
        return reported, reported != expected
    except Exception:  # noqa: BLE001 - status is diagnostic; never fail the run
        return "unavailable", False


def _upload_results(cfg: ArmConfig, result: dict[str, Any]) -> None:
    """Upload result JSON + done sentinel to Hetzner (creds passed via env)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    # Suffix by rank so DDP ranks don't overwrite each other's result.
    local = RESULTS_DIR / f"{cfg.arm}-seed{cfg.seed}-rank{rank}.json"
    local.write_text(json.dumps(result, indent=2))

    endpoint = os.environ.get("HETZNER_S3_ENDPOINT")
    bucket = os.environ.get("HETZNER_S3_BUCKET")
    if not (endpoint and bucket):
        print(f"[runner] no Hetzner creds; result kept locally at {local}")
        return
    import boto3  # type: ignore

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=os.environ["HETZNER_S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["HETZNER_S3_SECRET_KEY"],
        region_name=os.environ.get("HETZNER_S3_REGION", "fsn1"),
    )
    prefix = os.environ.get("HETZNER_S3_PREFIX", "").strip("/")
    base = (f"{prefix}/" if prefix else "") + f"runs/{cfg.run_id}/results/{cfg.arm}"
    s3.upload_file(str(local), bucket, f"{base}/{local.name}")
    # Only rank 0 writes the done sentinel; the controller polls for it.
    if rank == 0:
        s3.put_object(Bucket=bucket, Key=f"{base}/done.json",
                      Body=json.dumps({"arm": cfg.arm, "ts": time.time()}).encode())
    print(f"[runner] uploaded rank={rank} results to s3://{bucket}/{base}/")


def main() -> int:
    cfg = ArmConfig.from_env()
    print(f"[runner] starting arm={cfg.arm} model={cfg.model} features={cfg.features} planner={cfg.planner}")
    try:
        result = train_and_measure(cfg)
        result["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - always emit a result so the sweep unblocks
        result = {"run_id": cfg.run_id, "arm": cfg.arm, "status": "error", "error": str(exc)}
        print(f"[runner] ERROR: {exc}")
    if "coordinator_planner" not in result:
        reported, mismatch = _coordinator_planner_status(cfg.planner)
        result["coordinator_planner"] = reported
        result["planner_mismatch"] = mismatch
    _upload_results(cfg, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
