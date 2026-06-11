"""Teardown backstop.

The reaper reads instance records from object storage (not controller memory)
and destroys any instance that has exceeded its allotted lifetime, plus
optionally *everything* for a run (``--kill-run``) or globally (``--kill-all``).
Run it from cron or by hand; it is the guarantee that a crashed or killed
controller can never leave a paid GPU running indefinitely.
"""

from __future__ import annotations

import logging

from .config import BenchConfig
from .manifest import InstanceRecord
from .storage import HetznerStorage
from .vast import VastClient

logger = logging.getLogger("obuka_bench.reaper")


def _load_records(storage: HetznerStorage, run_id: str | None) -> list[InstanceRecord]:
    prefix = f"runs/{run_id}/instances/" if run_id else "runs/"
    records: list[InstanceRecord] = []
    for key in storage.list_keys(prefix):
        if not key.endswith(".json") or "/instances/" not in key:
            continue
        data = storage.get_json(key)
        if data:
            records.append(InstanceRecord.from_dict(data))
    return records


def reap(
    cfg: BenchConfig,
    *,
    run_id: str | None = None,
    kill_run: bool = False,
    kill_all: bool = False,
) -> list[str]:
    """Destroy expired (or force-killed) instances. Returns destroyed ids."""
    storage = HetznerStorage(cfg)
    vast = VastClient(cfg)

    records = _load_records(storage, run_id)
    # Safety: only consider instances LABELED ``obuka-...`` — anything else
    # belongs to a different workload on this account and must not be touched.
    live = vast.show_instances()
    obuka_live = {str(i.get("id")): i for i in live if VastClient.is_obuka(i)}
    non_obuka = [i for i in live if not VastClient.is_obuka(i)]
    if non_obuka:
        logger.info("reaper ignoring %d non-obuka instance(s): %s",
                    len(non_obuka),
                    [(i.get("id"), i.get("label")) for i in non_obuka])

    destroyed: list[str] = []
    for rec in records:
        if rec.status == "destroyed":
            continue
        # Belt-and-suspenders: only act if the live vast.ai instance with this
        # id still carries the obuka label.
        live_inst = obuka_live.get(rec.instance_id)
        if live_inst is None:
            # Already gone (or never tagged) — mark destroyed and move on.
            rec.status = "destroyed"
            storage.put_json(rec.key(), rec.to_dict())
            continue
        should_kill = kill_all or kill_run or rec.is_expired()
        if not should_kill:
            continue
        reason = "kill-all" if kill_all else "kill-run" if kill_run else f"expired ({rec.age_min():.0f}m)"
        logger.warning("reaping instance %s [%s]: %s", rec.instance_id, rec.experiment, reason)
        try:
            vast.destroy_instance(rec.instance_id)
        except Exception as exc:  # noqa: BLE001
            logger.error("failed to destroy %s: %s", rec.instance_id, exc)
            continue
        rec.status = "destroyed"
        storage.put_json(rec.key(), rec.to_dict())
        destroyed.append(rec.instance_id)

    # Orphans: labeled obuka-* but no record found (controller died mid-create).
    if kill_all:
        recorded = {r.instance_id for r in records}
        for iid, inst in obuka_live.items():
            if iid in recorded:
                continue
            logger.warning("reaping UNRECORDED obuka orphan %s (label=%s)",
                           iid, inst.get("label"))
            try:
                vast.destroy_instance(iid)
                destroyed.append(iid)
            except Exception as exc:  # noqa: BLE001
                logger.error("failed to destroy orphan %s: %s", iid, exc)

    logger.info("reaper destroyed %d instance(s)", len(destroyed))
    return destroyed
