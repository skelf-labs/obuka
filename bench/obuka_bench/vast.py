"""Thin wrapper around the vast.ai CLI.

We shell out to ``vastai`` (the documented, stable interface) rather than the
raw REST API, and parse its JSON output. Every mutating call honours
``dry_run``: it logs the exact command it *would* run and returns a synthetic
result, so the full provisioning/teardown flow can be exercised without an
account or any spend.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

from .config import BenchConfig, VastConfig

logger = logging.getLogger("obuka_bench.vast")


class VastError(RuntimeError):
    pass


@dataclass
class Offer:
    offer_id: str
    gpu_name: str
    num_gpus: int
    price_per_hour: float  # dph_total from vast.ai
    reliability: float
    raw: dict[str, Any]


class VastClient:
    def __init__(self, cfg: BenchConfig) -> None:
        self._cfg = cfg
        self._dry_run = cfg.dry_run
        self._vast: VastConfig | None = cfg.vast
        self._bin = shutil.which("vastai")

    def _run(self, args: list[str], *, mutating: bool) -> str:
        cmd = ["vastai", *args, "--raw"]
        printable = " ".join(cmd)
        if self._dry_run:
            if mutating:
                logger.info("[dry-run] would run: %s", printable)
                return ""
            # Dry-run never touches the real CLI — read-only calls always
            # synthesize so the preview is deterministic and works offline.
            # (The previous read-only-falls-through-to-real-CLI behaviour
            # broke ``--image`` and ``--gpu-name`` overrides in dry-run when
            # creds were missing-but-placeholdered.)
            if self._bin is None or self._vast is None or self._vast.api_key == "<dry-run>":
                logger.info("[dry-run] skipping read-only call: %s", printable)
                return ""
        if self._bin is None:
            raise VastError(
                "vastai CLI not found on PATH; install the bench extra "
                "(`pip install -e 'bench[vastai]'`, or `uv sync --extra vastai` in bench/) "
                "and set VAST_API_KEY"
            )
        # Rely on the persisted API key (~/.config/vastai/vast_api_key); the CLI
        # rejects the explicit ``--api-key`` flag on several endpoints. The
        # caller is responsible for `vastai set api-key <key>` ahead of time.
        logger.debug("exec: %s", printable)
        proc = subprocess.run(
            ["vastai", *args, "--raw"],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise VastError(f"vastai {args[0]} failed: {proc.stderr.strip()}")
        return proc.stdout

    # --- offer search -----------------------------------------------------

    def search_offers(self) -> list[Offer]:
        assert self._vast is not None or self._dry_run
        v = self._vast
        query_parts = []
        if v is not None:
            query_parts = [
                f"gpu_name={v.gpu_name}",
                f"num_gpus={v.num_gpus}",
                f"dph_total<{v.max_price_per_hour}",
                f"reliability>{v.min_reliability}",
                "rentable=true",
                "verified=true",
            ]
            if v.region:
                query_parts.append(f"geolocation={v.region}")
        query = " ".join(query_parts)
        out = self._run(
            ["search", "offers", query, "--order", "dph_total"], mutating=False
        )
        if not out:
            # dry-run (no creds): synthesise a plausible cheapest offer.
            gpu = v.gpu_name if v else "H100_SXM"
            n = v.num_gpus if v else 8
            return [
                Offer(
                    offer_id="dryrun-offer-1",
                    gpu_name=gpu,
                    num_gpus=n,
                    price_per_hour=(v.max_price_per_hour * 0.6) if v else 12.0,
                    reliability=0.99,
                    raw={"synthetic": True},
                )
            ]
        rows = json.loads(out)
        offers = [
            Offer(
                offer_id=str(r["id"]),
                gpu_name=r.get("gpu_name", ""),
                num_gpus=int(r.get("num_gpus", 0)),
                price_per_hour=float(r.get("dph_total", 0.0)),
                reliability=float(r.get("reliability2", r.get("reliability", 0.0))),
                raw=r,
            )
            for r in rows
        ]
        return offers

    def pick_cheapest(self) -> Offer:
        offers = self.search_offers()
        if not offers:
            raise VastError("no vast.ai offers matched the search filters")
        return min(offers, key=lambda o: o.price_per_hour)

    # --- lifecycle --------------------------------------------------------

    def create_instance(
        self,
        offer: Offer,
        *,
        image: str,
        disk_gb: int,
        onstart_cmd: str,
        env: dict[str, str],
        label: str,
    ) -> str:
        env_str = " ".join(f"-e {k}={v}" for k, v in env.items())
        # Labels must start with ``obuka-`` so the reaper / status commands can
        # safely distinguish our instances from anything else on this account.
        if not label.startswith("obuka-"):
            raise VastError(f"refusing to create instance without 'obuka-' label: {label!r}")
        args = [
            "create",
            "instance",
            offer.offer_id,
            "--image",
            image,
            "--disk",
            str(disk_gb),
            "--label",
            label,
            "--onstart-cmd",
            onstart_cmd,
            "--env",
            env_str,
        ]
        out = self._run(args, mutating=True)
        if self._dry_run or not out:
            return f"dryrun-instance-{offer.offer_id}"
        resp = json.loads(out)
        new_id = resp.get("new_contract") or resp.get("id")
        if not new_id:
            raise VastError(f"could not parse instance id from: {out}")
        return str(new_id)

    def show_instances(self) -> list[dict[str, Any]]:
        # ``show instances`` is deprecated and returns 403 on this CLI version;
        # the v1 form returns ``{"instances": [...]}``.
        out = self._run(["show", "instances-v1"], mutating=False)
        if not out:
            return []
        d = json.loads(out)
        if isinstance(d, dict):
            return d.get("instances", []) or []
        return d

    @staticmethod
    def is_obuka(inst: dict[str, Any]) -> bool:
        """True iff a vast.ai instance dict carries the harness's `obuka-` label.

        This is the safety predicate the reaper uses so we cannot accidentally
        touch instances we did not create.
        """
        label = (inst.get("label") or "")
        return isinstance(label, str) and label.startswith("obuka-")

    def logs(self, instance_id: str, tail: int = 200) -> str:
        out = self._run(["logs", str(instance_id), "--tail", str(tail)], mutating=False)
        return out or ""

    def start_instance(self, instance_id: str) -> None:
        """vast.ai CLI v1.x doesn't auto-start newly-created instances — the
        container stays in ``intended_status=stopped`` until we explicitly
        start it. Without this the onstart-cmd never runs."""
        self._run(["start", "instance", str(instance_id)], mutating=True)
        logger.info("started instance %s", instance_id)

    def destroy_instance(self, instance_id: str) -> None:
        # ``-y`` is required: ``vastai destroy instance`` is interactive by
        # default ("Are you sure?") and without -y our subprocess gets an
        # "Aborted" response while still appearing to succeed -> the instance
        # silently keeps running and racks up cost.
        self._run(["destroy", "instance", str(instance_id), "-y"], mutating=True)
        logger.info("destroyed instance %s", instance_id)
