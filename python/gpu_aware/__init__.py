"""GPU-aware training optimization for PyTorch.

This package provides integration with the GPU-aware training stack,
offering topology-aware collectives (TAC), async gradient overlap (AGO),
and unified FP8 precision support.

Example usage with hooks (recommended):
    ```python
    from gpu_aware.hooks import create_hooks

    # Create hooks and connect to agent
    hooks = create_hooks(run_id="my-run", model_id="gpt-7b")

    # Wrap model with optimizations
    model = hooks.wrap_model(model)

    # Training loop
    for step, batch in enumerate(dataloader):
        with hooks.step(step):
            with hooks.forward():
                loss = model(batch)
            with hooks.backward():
                loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        if step % 100 == 0:
            hooks.submit_metrics()
    ```

Example usage with manual configuration:
    ```python
    import gpu_aware
    from gpu_aware import tac, ago, fp8

    # Connect to local agent
    agent = gpu_aware.connect()

    # Start training session
    session = agent.start_session(run_id="my-run", model_id="gpt-7b")

    # Get TAC process group configuration
    tac_config = session.get_tac_config()

    # Get AGO bucket configuration
    ago_config = session.get_ago_config()

    # Get FP8 policy
    fp8_policy = session.get_fp8_policy()
    ```
"""

from gpu_aware.agent import AgentClient, connect
from gpu_aware.hooks import HookConfig, TrainingHooks, TrainingMetrics, create_hooks
from gpu_aware.session import Session
from gpu_aware.version import __version__

__all__ = [
    "__version__",
    "AgentClient",
    "HookConfig",
    "Session",
    "TrainingHooks",
    "TrainingMetrics",
    "connect",
    "create_hooks",
]
