"""Agent client for communicating with the local GPU-aware agent."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any

from gpu_aware.session import Session

logger = logging.getLogger(__name__)


@dataclass
class AgentConfig:
    """Configuration for connecting to the agent."""

    ipc_path: str = "/tmp/gpu-aware-agent.ipc"
    timeout_ms: int = 5000


def connect(
    ipc_path: str | None = None,
    timeout_ms: int = 5000,
    *,
    mock: bool = False,
) -> AgentClient:
    """Connect to the local GPU-aware agent.

    Args:
        ipc_path: Path to the agent's IPC socket. Defaults to
            GPU_AWARE_AGENT_URI environment variable or /tmp/gpu-aware-agent.ipc.
        timeout_ms: Connection timeout in milliseconds.
        mock: Use canned responses without an agent. Also enabled by GPU_AWARE_MOCK=1.

    Returns:
        AgentClient instance connected to the agent.

    Raises:
        ConnectionError: If unable to connect to the agent.
    """
    if ipc_path is None:
        ipc_path = os.environ.get("GPU_AWARE_AGENT_URI", "/tmp/gpu-aware-agent.ipc")

    config = AgentConfig(ipc_path=ipc_path, timeout_ms=timeout_ms)
    client = AgentClient(config)
    client.connect(mock=mock)
    return client


class AgentClient:
    """Client for communicating with the local GPU-aware agent.

    The agent client provides a high-level interface for:
    - Starting and managing training sessions
    - Requesting TAC, AGO, and FP8 configurations
    - Submitting telemetry and metrics
    """

    def __init__(self, config: AgentConfig) -> None:
        """Initialize the agent client.

        Args:
            config: Agent connection configuration.
        """
        self._config = config
        self._socket: Any = None
        self._connected = False
        self._is_mock = False

    def connect(self, *, mock: bool = False) -> None:
        """Connect to the agent.

        Args:
            mock: Use canned responses without an agent. Also enabled by GPU_AWARE_MOCK=1.

        Raises:
            ConnectionError: If unable to connect to the agent.
        """
        if self._connected:
            return

        if mock or os.environ.get("GPU_AWARE_MOCK") == "1":
            self._is_mock = True
            self._connected = True
            logger.warning("Mock agent active: using canned responses; no obuka agent is connected")
            return

        try:
            import pynng

            self._socket = pynng.Req0(
                dial=f"ipc://{self._config.ipc_path}",
                recv_timeout=self._config.timeout_ms,
                send_timeout=self._config.timeout_ms,
            )
            self._connected = True
        except ImportError as e:
            raise ConnectionError(
                "pynng is required to connect to the agent. Install it with 'pip install pynng', "
                "or opt into the mock with GPU_AWARE_MOCK=1 or connect(mock=True)."
            ) from e
        except Exception as e:
            raise ConnectionError(f"Failed to connect to agent: {e}") from e

    def close(self) -> None:
        """Close the connection to the agent."""
        if self._socket is not None:
            self._socket.close()
            self._socket = None
        self._connected = False
        self._is_mock = False

    @property
    def is_connected(self) -> bool:
        """Check if connected to the agent."""
        return self._connected

    @property
    def is_mock(self) -> bool:
        """Check if the connection uses canned responses instead of a real agent."""
        return self._is_mock

    def start_session(
        self,
        run_id: str,
        model_id: str,
        features: list[str] | None = None,
    ) -> Session:
        """Start a training session.

        Args:
            run_id: Unique identifier for this training run.
            model_id: Model identifier (e.g., "gpt-7b").
            features: List of features to enable ("tac", "ago", "fp8").
                Defaults to all features.

        Returns:
            Session object for managing the training session.
        """
        if features is None:
            features = ["tac", "ago", "fp8"]

        request = {
            "type": "start_session",
            "run_id": run_id,
            "model_id": model_id,
            "features": features,
        }

        response = self._send_request(request)
        session_id = response.get("session_id", f"{run_id}-session")

        return Session(
            client=self,
            session_id=session_id,
            run_id=run_id,
            model_id=model_id,
        )

    def end_session(self, run_id: str) -> None:
        """End a training session.

        Args:
            run_id: Run identifier for the session to end.
        """
        request = {
            "type": "end_session",
            "run_id": run_id,
        }
        self._send_request(request)

    def get_plans(self) -> dict[str, Any]:
        """Get current plan versions.

        Returns:
            Dictionary with plan versions for tac, ago, and fp8.
        """
        request = {"type": "get_plans"}
        return self._send_request(request)

    def submit_metrics(
        self,
        run_id: str,
        step: int,
        metrics: dict[str, Any],
    ) -> None:
        """Submit training metrics.

        Args:
            run_id: Run identifier.
            step: Current training step.
            metrics: Dictionary of metric names to values.
        """
        request = {
            "type": "submit_metrics",
            "run_id": run_id,
            "step": step,
            "metrics": metrics,
        }
        self._send_request(request)

    def _send_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Send a request to the agent and wait for response.

        Args:
            request: Request dictionary to send.

        Returns:
            Response dictionary from the agent.

        Raises:
            ConnectionError: If not connected or communication fails.
        """
        if not self._connected:
            raise ConnectionError("Not connected to agent")

        if self._is_mock:
            return self._mock_response(request)

        if self._socket is None:
            raise ConnectionError("Not connected to agent: no socket")

        try:
            self._socket.send(json.dumps(request).encode())
            response_bytes = self._socket.recv()
            return json.loads(response_bytes.decode())
        except Exception as e:
            raise ConnectionError(f"Communication error: {e}") from e

    def _mock_response(self, request: dict[str, Any]) -> dict[str, Any]:
        """Generate mock response for development without agent.

        Args:
            request: The request that was sent.

        Returns:
            Mock response dictionary.
        """
        request_type = request.get("type", "")

        if request_type == "start_session":
            return {
                "type": "session_started",
                "session_id": f"{request['run_id']}-mock-session",
            }
        elif request_type == "get_plans":
            return {
                "type": "plans",
                "tac_version": 1,
                "ago_version": 1,
                "fp8_version": 1,
            }
        elif request_type == "get_tac_config":
            return {
                "type": "tac_config",
                "rings": [],
            }
        elif request_type == "get_ago_config":
            return {
                "type": "ago_config",
                "buckets": [],
            }
        elif request_type == "get_fp8_policy":
            return {
                "type": "fp8_policy",
                "enabled": True,
                "format": "E4M3",
                "layers": ["*"],
            }
        else:
            return {"type": "ack"}

    def __enter__(self) -> AgentClient:
        """Context manager entry."""
        if not self._connected:
            self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit."""
        self.close()
