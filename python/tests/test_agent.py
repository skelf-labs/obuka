"""Tests for agent client."""

import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpu_aware.agent import AgentClient, AgentConfig


class TestAgentClient:
    """Tests for AgentClient."""

    def test_init(self) -> None:
        """Test client initialization."""
        config = AgentConfig(ipc_path="/tmp/test.ipc", timeout_ms=1000)
        client = AgentClient(config)

        assert not client.is_connected
        assert not client.is_mock
        assert client._config.ipc_path == "/tmp/test.ipc"
        assert client._config.timeout_ms == 1000

    @pytest.mark.parametrize("mock_env", [None, "0", "true"])
    def test_missing_pynng_requires_opt_in(
        self, monkeypatch: pytest.MonkeyPatch, mock_env: str | None
    ) -> None:
        """Missing pynng must not silently enable canned responses."""
        if mock_env is None:
            monkeypatch.delenv("GPU_AWARE_MOCK")
        else:
            monkeypatch.setenv("GPU_AWARE_MOCK", mock_env)
        client = AgentClient(AgentConfig())

        with pytest.raises(ConnectionError, match="pip install pynng") as exc:
            client.connect()

        assert isinstance(exc.value.__cause__, ImportError)
        assert not client.is_connected
        assert not client.is_mock
        with pytest.raises(ConnectionError, match="Not connected"):
            client.get_plans()

    def test_mock_connect(self, caplog: pytest.LogCaptureFixture) -> None:
        """The explicit environment opt-in enables the mock and warns once."""
        config = AgentConfig()
        client = AgentClient(config)

        client.connect()
        assert client.is_connected
        assert client.is_mock
        client.connect()
        assert client.get_plans() == {
            "type": "plans",
            "tac_version": 1,
            "ago_version": 1,
            "fp8_version": 1,
        }
        assert client.start_session("run", "model").session_id == "run-mock-session"
        assert caplog.record_tuples == [
            (
                "gpu_aware.agent",
                logging.WARNING,
                "Mock agent active: using canned responses; no obuka agent is connected",
            )
        ]
        client.close()
        assert not client.is_connected
        assert not client.is_mock
        with pytest.raises(ConnectionError, match="Not connected"):
            client.get_plans()

    @pytest.mark.parametrize("use_keyword", [False, True])
    def test_mock_bypasses_pynng(self, monkeypatch: pytest.MonkeyPatch, use_keyword: bool) -> None:
        """Explicit mock mode works even if pynng is installed."""
        req0 = Mock(side_effect=AssertionError("Mock mode must not open a socket"))
        monkeypatch.setitem(sys.modules, "pynng", SimpleNamespace(Req0=req0))
        if use_keyword:
            monkeypatch.delenv("GPU_AWARE_MOCK")
        client = AgentClient(AgentConfig())
        client.connect(mock=use_keyword)

        assert client.is_mock
        assert client.get_plans()["type"] == "plans"
        req0.assert_not_called()

    def test_real_connection_after_mock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Closing a mock connection must not keep later requests in mock mode."""
        client = AgentClient(AgentConfig())
        client.connect()
        client.close()
        monkeypatch.delenv("GPU_AWARE_MOCK")
        socket = Mock()
        socket.recv.return_value = b'{"type": "plans", "tac_version": 7}'
        monkeypatch.setitem(sys.modules, "pynng", SimpleNamespace(Req0=Mock(return_value=socket)))

        client.connect()
        assert client.is_connected
        assert not client.is_mock
        assert client.get_plans() == {"type": "plans", "tac_version": 7}
        socket.send.assert_called_once_with(b'{"type": "get_plans"}')
        client.close()
        socket.close.assert_called_once()

    def test_connection_failure_does_not_enable_mock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GPU_AWARE_MOCK")
        req0 = Mock(side_effect=RuntimeError("agent unavailable"))
        monkeypatch.setitem(sys.modules, "pynng", SimpleNamespace(Req0=req0))
        client = AgentClient(AgentConfig())

        with pytest.raises(ConnectionError, match="agent unavailable"):
            client.connect()

        assert not client.is_connected
        assert not client.is_mock

    def test_missing_socket_does_not_enable_mock(self) -> None:
        client = AgentClient(AgentConfig())
        client._connected = True

        with pytest.raises(ConnectionError, match="no socket"):
            client.get_plans()

    def test_mock_response_start_session(self) -> None:
        """Test mock response for start_session."""
        config = AgentConfig()
        client = AgentClient(config)
        client.connect()

        session = client.start_session(run_id="test-run", model_id="test-model")
        assert session.run_id == "test-run"
        assert session.model_id == "test-model"
        assert session.is_active

    def test_mock_response_get_plans(self) -> None:
        """Test mock response for get_plans."""
        config = AgentConfig()
        client = AgentClient(config)
        client.connect()

        plans = client.get_plans()
        assert "tac_version" in plans or plans.get("type") == "plans"

    def test_context_manager(self) -> None:
        """Test client as context manager."""
        config = AgentConfig()

        with AgentClient(config) as client:
            assert client.is_connected

        assert not client.is_connected


class TestConnect:
    """Tests for connect function."""

    def test_connect_explicit_mock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from gpu_aware.agent import connect

        monkeypatch.delenv("GPU_AWARE_MOCK")
        with connect(mock=True) as client:
            assert client.is_connected
            assert client.is_mock
            assert client.get_plans()["type"] == "plans"

    def test_connect_default(self) -> None:
        """Test connect with default settings."""
        from gpu_aware.agent import connect

        client = connect()
        assert client.is_connected
        client.close()

    def test_connect_custom_path(self) -> None:
        """Test connect with custom IPC path."""
        from gpu_aware.agent import connect

        client = connect(ipc_path="/tmp/custom.ipc")
        assert client.is_connected
        assert client._config.ipc_path == "/tmp/custom.ipc"
        client.close()
