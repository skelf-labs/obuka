"""Shared pytest fixtures."""

import sys

import pytest


@pytest.fixture(autouse=True)
def _no_pynng(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force AgentClient onto its mock path.

    Explicitly opt into canned responses so tests do not dial an absent agent.
    Also make ``import pynng`` raise ImportError to cover missing-dependency
    behavior when a test clears the opt-in.
    """
    monkeypatch.setitem(sys.modules, "pynng", None)
    monkeypatch.setenv("GPU_AWARE_MOCK", "1")
