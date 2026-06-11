"""Sweep orchestrator: package -> upload -> per-arm provision/run/collect/teardown.

Safety properties enforced here:
- **Budget cap**: before provisioning an arm, its worst-case cost (price/hr x
  max lifetime) is added to the running estimate; if it would exceed the
  configured budget, the arm is refused.
- **Record-before-anything**: the instance record is written to object storage
  immediately after creation, so the reaper can always find it.
- **Guaranteed teardown**: every provisioned instance is registered with an
  atexit hook and SIGINT/SIGTERM handler that destroys it; the per-arm path
  also destroys in a ``finally`` block. The reaper is the final backstop.
"""

from __future__ import annotations

import atexit
import logging
import signal
import time
import uuid
from pathlib import Path

from .config import BenchConfig
from .experiments import Experiment
from .manifest import InstanceRecord, RunManifest
from .package import build_bundle, git_sha
from .storage import HetznerStorage
from .vast import VastClient

logger = logging.getLogger("obuka_bench.sweep")


class Sweep:
    def __init__(self, cfg: BenchConfig) -> None:
        self._cfg = cfg
        self._storage = HetznerStorage(cfg)
        self._vast = VastClient(cfg)
        self._active: dict[str, InstanceRecord] = {}
        self._spent_estimate = 0.0
        self._install_safety_hooks()

    # --- safety -----------------------------------------------------------

    def _install_safety_hooks(self) -> None:
        atexit.register(self._destroy_all_active)
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, self._on_signal)
            except ValueError:
                pass  # not in main thread; atexit still covers us

    def _on_signal(self, signum, frame) -> None:  # noqa: ANN001
        logger.warning("signal %s received -> tearing down active instances", signum)
        self._destroy_all_active()
        raise SystemExit(1)

    def _destroy_all_active(self) -> None:
        for iid, rec in list(self._active.items()):
            try:
                self._vast.destroy_instance(iid)
                rec.status = "destroyed"
                self._storage.put_json(rec.key(), rec.to_dict())
            except Exception as exc:  # noqa: BLE001
                logger.error("teardown of %s failed (reaper will retry): %s", iid, exc)
            finally:
                self._active.pop(iid, None)

    # --- main flow --------------------------------------------------------

    def run(self, experiment: Experiment) -> str:
        run_id = f"{self._cfg.run_prefix}-{experiment.name}-{uuid.uuid4().hex[:8]}"
        sha = git_sha()
        manifest = RunManifest(
            run_id=run_id,
            git_sha=sha,
            budget_usd=self._cfg.budget_usd,
            max_lifetime_min=self._cfg.max_lifetime_min,
            experiments=[a.name for a in experiment.arms],
        )
        self._storage.put_json(manifest.key(), manifest.to_dict())

        bundle, bundle_sha = build_bundle()
        self._storage.upload_file(bundle, f"runs/{run_id}/bundle/obuka-bundle.tar.gz")
        self._storage.put_json(f"runs/{run_id}/bundle/bundle_sha.json", {"sha256": bundle_sha})

        logger.info("=== sweep %s: %d arm(s), budget $%.2f, dry_run=%s ===",
                    run_id, len(experiment.arms), self._cfg.budget_usd, self._cfg.dry_run)

        for arm in experiment.arms:
            try:
                self._run_arm(run_id, experiment, arm)
            except BudgetExceeded as exc:
                logger.error("stopping sweep: %s", exc)
                break
            except Exception as exc:  # noqa: BLE001
                logger.error("arm %s failed: %s", arm.name, exc)
        logger.info("=== sweep %s complete (est. spend $%.2f) ===", run_id, self._spent_estimate)
        return run_id

    def _run_arm(self, run_id: str, experiment: Experiment, arm) -> None:  # noqa: ANN001
        offer = self._vast.pick_cheapest()
        worst_case = offer.price_per_hour * (self._cfg.max_lifetime_min / 60.0)
        if self._spent_estimate + worst_case > self._cfg.budget_usd:
            raise BudgetExceeded(
                f"arm {arm.name} worst-case ${worst_case:.2f} would exceed budget "
                f"${self._cfg.budget_usd:.2f} (est. so far ${self._spent_estimate:.2f})"
            )

        env = {
            "OBUKA_RUN_ID": run_id,
            "OBUKA_ARM": arm.name,
            "OBUKA_MODEL": experiment.model,
            "OBUKA_WORLD_SIZE": str(experiment.world_size),
            "OBUKA_STEPS": str(experiment.steps),
            "OBUKA_WARMUP_STEPS": str(experiment.warmup_steps),
            **arm.env(),
        }
        # Forward the object-storage credentials so runner.py can upload results
        # back into the same prefix; the bundle itself comes via a presigned
        # URL (no creds embedded in the bootstrap path).
        hetz = self._cfg.hetzner
        if hetz is not None:
            bundle_key = f"runs/{run_id}/bundle/obuka-bundle.tar.gz"  # relative to prefix
            bundle_url = self._storage.presigned_url(bundle_key, expires_in_sec=3600)
            env.update({
                "HETZNER_S3_ENDPOINT": hetz.endpoint,
                "HETZNER_S3_BUCKET": hetz.bucket,
                "HETZNER_S3_ACCESS_KEY": hetz.access_key,
                "HETZNER_S3_SECRET_KEY": hetz.secret_key,
                "HETZNER_S3_REGION": hetz.region,
                "HETZNER_S3_PREFIX": hetz.prefix,
                "OBUKA_BUNDLE_URL": bundle_url,
            })
        onstart = self._onstart_cmd()
        v = self._cfg.vast
        image = v.image if v else "pytorch/pytorch"
        disk = v.disk_gb if v else 80

        # Label every instance so the reaper / status can identify ours and
        # never touch unrelated workloads on this account.
        short = run_id.split("-")[-1] if "-" in run_id else run_id[:8]
        label = f"obuka-{arm.name}-{short}"
        instance_id = self._vast.create_instance(
            offer, image=image, disk_gb=disk, onstart_cmd=onstart, env=env, label=label
        )
        # vast.ai CLI v1 leaves new instances in ``intended_status=stopped``;
        # the onstart-cmd only runs after an explicit start.
        try:
            self._vast.start_instance(instance_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("start_instance %s failed (continuing): %s", instance_id, exc)
        # Record BEFORE anything else can fail.
        rec = InstanceRecord(
            run_id=run_id,
            instance_id=instance_id,
            experiment=arm.name,
            price_per_hour=offer.price_per_hour,
            max_lifetime_min=self._cfg.max_lifetime_min,
            gpu_name=offer.gpu_name,
            num_gpus=offer.num_gpus,
        )
        self._storage.put_json(rec.key(), rec.to_dict())
        self._active[instance_id] = rec
        self._spent_estimate += worst_case

        try:
            self._await_completion(run_id, arm.name, instance_id, rec)
        finally:
            self._destroy_one(instance_id)

    def _await_completion(self, run_id: str, arm_name: str, instance_id: str, rec: InstanceRecord) -> None:
        """Poll object storage for the arm's result sentinel, bounded by lifetime."""
        if self._cfg.dry_run:
            logger.info("[dry-run] would await results for arm %s (instance %s)", arm_name, instance_id)
            return
        done_key = f"runs/{run_id}/results/{arm_name}/done.json"
        deadline = time.time() + self._cfg.max_lifetime_min * 60
        while time.time() < deadline:
            if self._storage.get_json(done_key) is not None:
                rec.status = "collected"
                self._storage.put_json(rec.key(), rec.to_dict())
                logger.info("arm %s completed; results collected", arm_name)
                return
            time.sleep(self._cfg.poll_interval_sec)
        logger.warning("arm %s hit max lifetime without a done sentinel", arm_name)

    def _destroy_one(self, instance_id: str) -> None:
        rec = self._active.pop(instance_id, None)
        try:
            self._vast.destroy_instance(instance_id)
            if rec is not None:
                rec.status = "destroyed"
                self._storage.put_json(rec.key(), rec.to_dict())
        except Exception as exc:  # noqa: BLE001
            logger.error("destroy %s failed (reaper backstop will handle): %s", instance_id, exc)

    def _onstart_cmd(self) -> str:
        """Inline shell vast.ai runs at boot: presigned-curl the bundle, untar,
        exec the in-bundle onstart.sh which builds + runs + uploads."""
        # All experiment params are in the env (`OBUKA_*`) the controller passes
        # via --env, so the command is the same for every arm.
        return (
            "bash -lc 'set -e; mkdir -p /opt/obuka && cd /opt/obuka && "
            "curl -fsSL \"$OBUKA_BUNDLE_URL\" -o bundle.tar.gz && "
            "tar -xzf bundle.tar.gz && exec bash bench/onstart.sh'"
        )


class BudgetExceeded(RuntimeError):
    pass
