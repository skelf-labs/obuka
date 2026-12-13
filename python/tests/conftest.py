"""Shared pytest fixtures."""

import sys

import pytest


@pytest.fixture(autouse=True)
def _no_pynng(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force AgentClient onto its mock path.

    ``pynng`` is a hard dependency, so it is normally installed. Without this,
    ``AgentClient.connect()`` dials a real (absent) agent IPC socket and every
    request times out. Setting the module to ``None`` makes ``import pynng``
    raise ImportError, which selects the documented mock branch.
    """
    monkeypatch.setitem(sys.modules, "pynng", None)
