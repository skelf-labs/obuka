"""Configuration and safety defaults for the obuka experiment harness.

The harness provisions paid GPU instances on vast.ai and stages artefacts on
Hetzner object storage. Because mistakes here cost real money, every safety
knob defaults to the conservative value:

- ``dry_run`` defaults to ``True`` — nothing is provisioned or destroyed until
  the operator explicitly passes ``--live``.
- ``budget_usd`` caps total estimated spend for a sweep.
- ``max_lifetime_min`` bounds how long any single instance may live; the reaper
  destroys anything older regardless of how the controller exited.

Credentials and endpoints are read from the environment so they never land in
the repo. See ``bench/README.md`` for the required variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

# Repo root = two levels up from this file (bench/obuka_bench/config.py -> repo).
REPO_ROOT = Path(__file__).resolve().parents[2]


class ConfigError(RuntimeError):
    """Raised when required configuration or credentials are missing."""


@dataclass(frozen=True)
class HetznerConfig:
    """Hetzner object storage (S3-compatible) connection settings."""

    endpoint: str  # e.g. https://fsn1.your-objectstorage.com
    access_key: str
    secret_key: str
    bucket: str
    region: str = "fsn1"
    # Optional key prefix so this harness can share a bucket with unrelated
    # content — every read/write is sandboxed under ``<prefix>/...``.
    prefix: str = ""

    @classmethod
    def from_env(cls) -> "HetznerConfig":
        missing = [
            name
            for name in (
                "HETZNER_S3_ENDPOINT",
                "HETZNER_S3_ACCESS_KEY",
                "HETZNER_S3_SECRET_KEY",
                "HETZNER_S3_BUCKET",
            )
            if not os.environ.get(name)
        ]
        if missing:
            raise ConfigError(
                "Missing Hetzner object-storage env vars: " + ", ".join(missing)
            )
        return cls(
            endpoint=os.environ["HETZNER_S3_ENDPOINT"],
            access_key=os.environ["HETZNER_S3_ACCESS_KEY"],
            secret_key=os.environ["HETZNER_S3_SECRET_KEY"],
            bucket=os.environ["HETZNER_S3_BUCKET"],
            region=os.environ.get("HETZNER_S3_REGION", "fsn1"),
            prefix=os.environ.get("HETZNER_S3_PREFIX", "").strip("/"),
        )


@dataclass(frozen=True)
class VastConfig:
    """vast.ai provisioning settings and offer filters."""

    api_key: str
    # Offer search filters.
    gpu_name: str = "H100_SXM"  # vast.ai gpu_name token; e.g. H100_SXM, A100_SXM4
    num_gpus: int = 8
    max_price_per_hour: float = 20.0  # $/hr ceiling for the whole instance
    min_reliability: float = 0.98
    # NGC PyTorch image: Transformer Engine + CUDA 12.5 + cuDNN 9 pre-installed
    # and tested. ~15 GB but skips the fragile pip-install-TE-from-source step
    # that fails on the smaller pytorch/pytorch image. Override via
    # ``obuka-bench run … --image pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel``
    # on multi-GPU boxes with slow inet, where the 15 GB pull dominates runtime.
    image: str = "nvcr.io/nvidia/pytorch:24.07-py3"
    disk_gb: int = 80
    region: str | None = None  # vast.ai geolocation filter, optional

    @classmethod
    def from_env(cls, **overrides: Any) -> "VastConfig":
        api_key = os.environ.get("VAST_API_KEY", "")
        if not api_key:
            raise ConfigError("Missing VAST_API_KEY env var")
        base = cls(api_key=api_key)
        return replace(base, **{k: v for k, v in overrides.items() if v is not None})


@dataclass(frozen=True)
class BenchConfig:
    """Top-level harness config: safety limits + sub-configs.

    Construct via :meth:`load`, which layers env vars under an optional YAML
    file and explicit overrides. Credentials are only required for live runs,
    so ``load`` tolerates their absence in dry-run mode.
    """

    dry_run: bool = True
    budget_usd: float = 50.0
    max_lifetime_min: int = 180
    poll_interval_sec: int = 30
    run_prefix: str = "obuka"
    hetzner: HetznerConfig | None = None
    vast: VastConfig | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        config_path: Path | None = None,
        *,
        dry_run: bool = True,
        budget_usd: float | None = None,
        max_lifetime_min: int | None = None,
        vast_overrides: dict[str, Any] | None = None,
    ) -> "BenchConfig":
        file_cfg: dict[str, Any] = {}
        if config_path is not None and config_path.exists():
            file_cfg = yaml.safe_load(config_path.read_text()) or {}

        # Credentials are mandatory only for a live run; dry-run can proceed
        # without them so the harness is fully developable offline.
        hetzner: HetznerConfig | None = None
        vast: VastConfig | None = None
        try:
            hetzner = HetznerConfig.from_env()
        except ConfigError:
            if not dry_run:
                raise
        try:
            vast = VastConfig.from_env(**(vast_overrides or {}))
        except ConfigError:
            if not dry_run:
                raise
            # Dry-run with no VAST_API_KEY: still construct a placeholder so
            # the CLI's --image / --gpu-name / --num-gpus overrides surface in
            # the previewed `vastai create` command instead of being silently
            # replaced by the on-disk defaults.
            placeholder = VastConfig(api_key="<dry-run>")
            vast = replace(
                placeholder,
                **{k: v for k, v in (vast_overrides or {}).items() if v is not None},
            )

        return cls(
            dry_run=dry_run,
            budget_usd=(
                budget_usd
                if budget_usd is not None
                else float(file_cfg.get("budget_usd", 50.0))
            ),
            max_lifetime_min=(
                max_lifetime_min
                if max_lifetime_min is not None
                else int(file_cfg.get("max_lifetime_min", 180))
            ),
            poll_interval_sec=int(file_cfg.get("poll_interval_sec", 30)),
            run_prefix=str(file_cfg.get("run_prefix", "obuka")),
            hetzner=hetzner,
            vast=vast,
            extra=file_cfg,
        )

    def require_live_creds(self) -> tuple[HetznerConfig, VastConfig]:
        """Return creds, raising if either is missing (used before any spend)."""
        if self.hetzner is None or self.vast is None:
            raise ConfigError(
                "Live run requires both Hetzner and vast.ai credentials in env"
            )
        return self.hetzner, self.vast
