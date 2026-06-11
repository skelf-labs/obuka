"""Experiment specifications.

An experiment file (``bench/experiments/*.yaml``) defines a set of *arms* — one
provisioned run each — sharing a base config. Arms toggle the three
optimizations and/or the joint planner, which is exactly what the ablation /
super-additivity figure needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Canonical ablation arms. ``planner`` selects independent vs joint planning so
# the headline "joint > sum of parts" comparison is a first-class concept.
KNOWN_FEATURES = ("tac", "ago", "fp8")


@dataclass
class Arm:
    name: str
    features: list[str] = field(default_factory=list)  # subset of KNOWN_FEATURES
    planner: str = "independent"  # "independent" | "joint"

    def env(self) -> dict[str, str]:
        """Per-feature enable flags + planner mode, consumed by runner.py."""
        e = {f"OBUKA_{f.upper()}_ENABLED": ("1" if f in self.features else "0") for f in KNOWN_FEATURES}
        e["OBUKA_PLANNER"] = self.planner
        return e


@dataclass
class Experiment:
    name: str
    model: str  # e.g. "gpt-1.3b"
    world_size: int  # = num_gpus on the single node
    steps: int = 200
    warmup_steps: int = 20
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    arms: list[Arm] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: Path) -> "Experiment":
        d = yaml.safe_load(path.read_text())
        arms = [
            Arm(
                name=a["name"],
                features=list(a.get("features", [])),
                planner=a.get("planner", "independent"),
            )
            for a in d.get("arms", [])
        ]
        return cls(
            name=d["name"],
            model=d["model"],
            world_size=int(d["world_size"]),
            steps=int(d.get("steps", 200)),
            warmup_steps=int(d.get("warmup_steps", 20)),
            seeds=list(d.get("seeds", [0, 1, 2])),
            arms=arms,
            raw=d,
        )


def default_ablation_arms() -> list[Arm]:
    """baseline -> singles -> pairs -> all-independent -> all-joint."""
    arms = [Arm("baseline", [])]
    arms += [Arm(f, [f]) for f in KNOWN_FEATURES]
    arms += [
        Arm("tac+ago", ["tac", "ago"]),
        Arm("tac+fp8", ["tac", "fp8"]),
        Arm("ago+fp8", ["ago", "fp8"]),
    ]
    arms.append(Arm("all-independent", list(KNOWN_FEATURES), planner="independent"))
    arms.append(Arm("all-joint", list(KNOWN_FEATURES), planner="joint"))
    return arms
