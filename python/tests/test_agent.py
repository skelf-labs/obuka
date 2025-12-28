"""Tests for agent client."""

import pytest

from gpu_aware.agent import AgentClient, AgentConfig


class TestAgentClient:
    """Tests for AgentClient."""

    def test_init(self) -> None:
        """Test client initialization."""
        config = AgentConfig(ipc_path="/tmp/test.ipc", timeout_ms=1000)
        client = AgentClient(config)

        assert not client.is_connected
        assert client._config.ipc_path == "/tmp/test.ipc"
        assert client._config.timeout_ms == 1000

    def test_mock_connect(self) -> None:
        """Test mock connection (without pynng)."""
        config = AgentConfig()
        client = AgentClient(config)

        # This should succeed even without pynng
        client.connect()
        assert client.is_connected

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
