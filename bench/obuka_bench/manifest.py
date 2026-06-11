"""Run + instance manifests.

These records are the contract between the controller and the reaper. The
moment an instance is created, an :class:`InstanceRecord` is written to object
storage at ``runs/<run_id>/instances/<instance_id>.json`` *before* anything
else happens. If the controller crashes, the reaper can still enumerate every
paid instance from object storage and tear it down — object storage, not the
controller's memory, is the durable record of what is costing money.
"""

from __future__ import annotations

import socket
import time
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 1


def _now() -> float:
    return time.time()


@dataclass
class RunManifest:
    """Top-level description of a sweep, written once at run start."""

    run_id: str
    git_sha: str
    created_at: float = field(default_factory=_now)
    created_by: str = field(default_factory=socket.gethostname)
    budget_usd: float = 0.0
    max_lifetime_min: int = 0
    experiments: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def key(self) -> str:
        return f"runs/{self.run_id}/manifest.json"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InstanceRecord:
    """One provisioned vast.ai instance. Drives reaper teardown decisions."""

    run_id: str
    instance_id: str
    experiment: str
    price_per_hour: float
    max_lifetime_min: int
    created_at: float = field(default_factory=_now)
    gpu_name: str = ""
    num_gpus: int = 0
    status: str = "provisioning"  # provisioning|running|collected|destroyed
    destroyed_at: float | None = None
    schema_version: int = SCHEMA_VERSION

    def key(self) -> str:
        return f"runs/{self.run_id}/instances/{self.instance_id}.json"

    def age_min(self, now: float | None = None) -> float:
        return ((now or _now()) - self.created_at) / 60.0

    def estimated_max_cost(self) -> float:
        """Worst-case spend if this instance lives its full allotted lifetime."""
        return self.price_per_hour * (self.max_lifetime_min / 60.0)

    def is_expired(self, now: float | None = None) -> bool:
        return self.status != "destroyed" and self.age_min(now) >= self.max_lifetime_min

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "InstanceRecord":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}  # type: ignore[attr-defined]
        return cls(**known)
