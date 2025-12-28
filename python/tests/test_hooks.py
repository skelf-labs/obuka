"""Tests for training hooks."""

import pytest

from gpu_aware.agent import AgentClient, AgentConfig
from gpu_aware.hooks import HookConfig, TrainingHooks, TrainingMetrics
from gpu_aware.session import Session


class TestTrainingMetrics:
    """Tests for TrainingMetrics dataclass."""

    def test_defaults(self) -> None:
        """Test default values."""
        metrics = TrainingMetrics()
        assert metrics.step == 0
        assert metrics.step_time_ms == 0.0
        assert metrics.loss == 0.0
        assert metrics.tokens_per_sec == 0.0

    def test_custom_values(self) -> None:
        """Test custom values."""
        metrics = TrainingMetrics(
            step=100,
            step_time_ms=50.5,
            loss=0.5,
            tokens_per_sec=10000.0,
        )
        assert metrics.step == 100
        assert metrics.step_time_ms == 50.5
        assert metrics.loss == 0.5
        assert metrics.tokens_per_sec == 10000.0


class TestHookConfig:
    """Tests for HookConfig dataclass."""

    def test_defaults(self) -> None:
        """Test default configuration."""
        config = HookConfig()
        assert config.enable_tac is True
        assert config.enable_ago is True
        assert config.enable_fp8 is True
        assert config.enable_metrics is True
        assert config.ago_bucket_size_mb == 25

    def test_custom_config(self) -> None:
        """Test custom configuration."""
        config = HookConfig(
            enable_tac=False,
            enable_fp8=False,
            ago_bucket_size_mb=50,
        )
        assert config.enable_tac is False
        assert config.enable_fp8 is False
        assert config.ago_bucket_size_mb == 50


class TestTrainingHooks:
    """Tests for TrainingHooks class."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        config = AgentConfig()
        self.client = AgentClient(config)
        self.client.connect()
        self.session = Session(
            client=self.client,
            session_id="test",
            run_id="test",
            model_id="test",
        )

    def teardown_method(self) -> None:
        """Clean up."""
        self.client.close()

    def test_init(self) -> None:
        """Test hooks initialization."""
        hooks = TrainingHooks(self.session)
        assert hooks.current_step == 0
        assert hooks.metrics.step == 0

    def test_init_with_config(self) -> None:
        """Test hooks initialization with config."""
        config = HookConfig(enable_tac=False)
        hooks = TrainingHooks(self.session, config)
        assert hooks._config.enable_tac is False

    def test_step_context(self) -> None:
        """Test step context manager."""
        hooks = TrainingHooks(self.session)

        with hooks.step(1) as metrics:
            assert hooks.current_step == 1
            assert metrics.step == 1

        assert hooks.metrics.step_time_ms > 0

    def test_step_auto_increment(self) -> None:
        """Test step auto-increment."""
        hooks = TrainingHooks(self.session)

        with hooks.step():
            assert hooks.current_step == 1

        with hooks.step():
            assert hooks.current_step == 2

        with hooks.step():
            assert hooks.current_step == 3

    def test_forward_context(self) -> None:
        """Test forward pass timing."""
        hooks = TrainingHooks(self.session)

        with hooks.step(1):
            with hooks.forward():
                pass

        assert hooks.metrics.forward_time_ms >= 0

    def test_backward_context(self) -> None:
        """Test backward pass timing."""
        hooks = TrainingHooks(self.session)

        with hooks.step(1):
            with hooks.backward():
                pass

        assert hooks.metrics.backward_time_ms >= 0

    def test_optimizer_context(self) -> None:
        """Test optimizer step timing."""
        hooks = TrainingHooks(self.session)

        with hooks.step(1):
            with hooks.optimizer_step():
                pass

        assert hooks.metrics.optimizer_time_ms >= 0

    def test_record_loss(self) -> None:
        """Test recording loss."""
        hooks = TrainingHooks(self.session)

        with hooks.step(1):
            hooks.record_loss(0.5)

        assert hooks.metrics.loss == 0.5

    def test_record_grad_norm(self) -> None:
        """Test recording gradient norm."""
        hooks = TrainingHooks(self.session)

        with hooks.step(1):
            hooks.record_grad_norm(1.5)

        assert hooks.metrics.grad_norm == 1.5

    def test_record_tokens(self) -> None:
        """Test recording tokens."""
        hooks = TrainingHooks(self.session)

        with hooks.step(1):
            pass  # Let step complete to get step_time

        # Record tokens after step
        hooks.record_tokens(1000, batch_time_ms=100.0)
        assert hooks.metrics.tokens_per_sec == 10000.0

    def test_callbacks(self) -> None:
        """Test pre/post step callbacks."""
        hooks = TrainingHooks(self.session)
        pre_called = []
        post_called = []

        hooks.add_pre_step_callback(lambda step: pre_called.append(step))
        hooks.add_post_step_callback(lambda step, m: post_called.append((step, m.loss)))

        with hooks.step(1):
            hooks.record_loss(0.5)

        assert pre_called == [1]
        assert len(post_called) == 1
        assert post_called[0][0] == 1
        assert post_called[0][1] == 0.5


class TestCreateHooks:
    """Tests for create_hooks helper function."""

    def test_create_hooks(self) -> None:
        """Test creating hooks with helper function."""
        from gpu_aware.hooks import create_hooks

        hooks = create_hooks(run_id="test-run", model_id="test-model")
        assert hooks.current_step == 0
        assert hooks._session.run_id == "test-run"
        assert hooks._session.model_id == "test-model"
