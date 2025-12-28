"""Tests for session management."""

import pytest

from gpu_aware.agent import AgentClient, AgentConfig
from gpu_aware.session import AgoConfig, Fp8Policy, Session, TacConfig


class TestSession:
    """Tests for Session class."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        config = AgentConfig()
        self.client = AgentClient(config)
        self.client.connect()

    def teardown_method(self) -> None:
        """Clean up."""
        self.client.close()

    def test_session_creation(self) -> None:
        """Test session creation."""
        session = Session(
            client=self.client,
            session_id="test-session",
            run_id="test-run",
            model_id="test-model",
        )

        assert session.session_id == "test-session"
        assert session.run_id == "test-run"
        assert session.model_id == "test-model"
        assert session.is_active

    def test_get_tac_config(self) -> None:
        """Test getting TAC configuration."""
        session = Session(
            client=self.client,
            session_id="test",
            run_id="test",
            model_id="test",
        )

        config = session.get_tac_config()
        assert isinstance(config, TacConfig)
        assert isinstance(config.rings, list)

    def test_get_ago_config(self) -> None:
        """Test getting AGO configuration."""
        session = Session(
            client=self.client,
            session_id="test",
            run_id="test",
            model_id="test",
        )

        config = session.get_ago_config()
        assert isinstance(config, AgoConfig)
        assert isinstance(config.buckets, list)

    def test_get_fp8_policy(self) -> None:
        """Test getting FP8 policy."""
        session = Session(
            client=self.client,
            session_id="test",
            run_id="test",
            model_id="test",
        )

        policy = session.get_fp8_policy()
        assert isinstance(policy, Fp8Policy)
        assert policy.enabled is True
        assert policy.format in ["E4M3", "E5M2", "Hybrid"]

    def test_session_context_manager(self) -> None:
        """Test session as context manager."""
        with Session(
            client=self.client,
            session_id="test",
            run_id="test",
            model_id="test",
        ) as session:
            assert session.is_active

        assert not session.is_active

    def test_refresh_configs(self) -> None:
        """Test refreshing configurations."""
        session = Session(
            client=self.client,
            session_id="test",
            run_id="test",
            model_id="test",
        )

        # Get initial configs
        tac1 = session.get_tac_config()
        ago1 = session.get_ago_config()
        fp81 = session.get_fp8_policy()

        # Refresh and verify no errors
        session.refresh_configs()

        tac2 = session.get_tac_config()
        ago2 = session.get_ago_config()
        fp82 = session.get_fp8_policy()

        # Configs should still be valid
        assert tac2 is not None
        assert ago2 is not None
        assert fp82 is not None


class TestDataClasses:
    """Tests for configuration dataclasses."""

    def test_tac_config_defaults(self) -> None:
        """Test TacConfig defaults."""
        config = TacConfig()
        assert config.rings == []
        assert config.version == 0

    def test_ago_config_defaults(self) -> None:
        """Test AgoConfig defaults."""
        config = AgoConfig()
        assert config.buckets == []
        assert config.version == 0

    def test_fp8_policy_defaults(self) -> None:
        """Test Fp8Policy defaults."""
        policy = Fp8Policy()
        assert policy.enabled is True
        assert policy.format == "E4M3"
        assert policy.layers == ["*"]
        assert policy.fallback_on_overflow is True
