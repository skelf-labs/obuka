"""Tests for coordinator TOML generation from an arm's planner setting."""

from __future__ import annotations

import pytest

from obuka_bench.coordinator_toml import coordinator_toml
from obuka_bench.experiments import Arm


def test_independent_arm_disables_joint_planning() -> None:
    arm = Arm("all-independent", ["tac", "ago", "fp8"], planner="independent")
    planner = arm.env()["OBUKA_PLANNER"]
    toml = coordinator_toml(planner)
    assert planner == "independent"
    assert "joint_planning = false" in toml


def test_joint_arm_enables_joint_planning() -> None:
    arm = Arm("all-joint", ["tac", "ago", "fp8"], planner="joint")
    toml = coordinator_toml(arm.env()["OBUKA_PLANNER"])
    assert "joint_planning = true" in toml


def test_unknown_planner_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown planner"):
        coordinator_toml("hybrid")
