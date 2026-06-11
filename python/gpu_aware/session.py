"""Training session management."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gpu_aware.agent import AgentClient


@dataclass
class TacRingConfig:
    """TAC ring configuration."""

    ring_id: str
    ranks: list[int]
    intra_node: bool


@dataclass
class TacConfig:
    """TAC configuration for process groups."""

    rings: list[TacRingConfig] = field(default_factory=list)
    version: int = 0


@dataclass
class AgoBucketConfig:
    """AGO bucket configuration."""

    bucket_id: int
    parameters: list[str]
    size_mb: int


@dataclass
class AgoConfig:
    """AGO configuration for gradient overlap."""

    enabled: bool = True
    buckets: list[AgoBucketConfig] = field(default_factory=list)
    version: int = 0
    stream_priority_rs: int = 0
    stream_priority_ag: int = 0


@dataclass
class Fp8Policy:
    """FP8 precision policy."""

    enabled: bool = True
    format: str = "E4M3"
    layers: list[str] = field(default_factory=lambda: ["*"])
    version: int = 0
    fallback_on_overflow: bool = True
    max_loss_spike: float = 0.08


class Session:
    """Training session for managing GPU-aware optimizations.

    A session represents a single training run and provides access to
    TAC, AGO, and FP8 configurations.
    """

    def __init__(
        self,
        client: AgentClient,
        session_id: str,
        run_id: str,
        model_id: str,
    ) -> None:
        """Initialize the session.

        Args:
            client: Agent client for communication.
            session_id: Unique session identifier.
            run_id: Training run identifier.
            model_id: Model identifier.
        """
        self._client = client
        self._session_id = session_id
        self._run_id = run_id
        self._model_id = model_id
        self._active = True

        # Cached configurations
        self._tac_config: TacConfig | None = None
        self._ago_config: AgoConfig | None = None
        self._fp8_policy: Fp8Policy | None = None

    @property
    def session_id(self) -> str:
        """Get the session ID."""
        return self._session_id

    @property
    def run_id(self) -> str:
        """Get the run ID."""
        return self._run_id

    @property
    def model_id(self) -> str:
        """Get the model ID."""
        return self._model_id

    @property
    def is_active(self) -> bool:
        """Check if the session is active."""
        return self._active

    def get_tac_config(self, refresh: bool = False) -> TacConfig:
        """Get TAC configuration.

        Args:
            refresh: Force refresh from agent.

        Returns:
            TAC configuration for process groups.
        """
        if self._tac_config is None or refresh:
            response = self._client._send_request({"type": "get_tac_config"})
            rings = [
                TacRingConfig(
                    ring_id=r.get("ring_id", ""),
                    ranks=r.get("ranks", []),
                    intra_node=r.get("intra_node", False),
                )
                for r in response.get("rings", [])
            ]
            self._tac_config = TacConfig(
                rings=rings,
                version=response.get("version", 0),
            )
        return self._tac_config

    def get_ago_config(self, refresh: bool = False) -> AgoConfig:
        """Get AGO configuration.

        Args:
            refresh: Force refresh from agent.

        Returns:
            AGO configuration for gradient overlap.
        """
        if self._ago_config is None or refresh:
            response = self._client._send_request({"type": "get_ago_config"})
            buckets = [
                AgoBucketConfig(
                    bucket_id=b.get("bucket_id", 0),
                    parameters=b.get("parameters", []),
                    size_mb=b.get("size_mb", 0),
                )
                for b in response.get("buckets", [])
            ]
            self._ago_config = AgoConfig(
                enabled=response.get("enabled", True),
                buckets=buckets,
                version=response.get("version", 0),
                stream_priority_rs=response.get("stream_priority_rs", 0),
                stream_priority_ag=response.get("stream_priority_ag", 0),
            )
        return self._ago_config

    def get_fp8_policy(self, refresh: bool = False) -> Fp8Policy:
        """Get FP8 policy.

        Args:
            refresh: Force refresh from agent.

        Returns:
            FP8 precision policy.
        """
        if self._fp8_policy is None or refresh:
            response = self._client._send_request({"type": "get_fp8_policy"})
            self._fp8_policy = Fp8Policy(
                enabled=response.get("enabled", True),
                format=response.get("format", "E4M3"),
                layers=response.get("layers", ["*"]),
                version=response.get("version", 0),
                fallback_on_overflow=response.get("fallback_on_overflow", True),
                max_loss_spike=response.get("max_loss_spike", 0.08),
            )
        return self._fp8_policy

    def submit_metrics(self, step: int, metrics: dict[str, Any]) -> None:
        """Submit training metrics for this session.

        Args:
            step: Current training step.
            metrics: Dictionary of metric names to values.
        """
        self._client.submit_metrics(self._run_id, step, metrics)

    def refresh_configs(self) -> None:
        """Refresh all cached configurations from the agent."""
        self.get_tac_config(refresh=True)
        self.get_ago_config(refresh=True)
        self.get_fp8_policy(refresh=True)

    def end(self) -> None:
        """End this training session."""
        if self._active:
            self._client.end_session(self._run_id)
            self._active = False

    def __enter__(self) -> Session:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit."""
        self.end()
