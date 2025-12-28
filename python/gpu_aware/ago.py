"""Async Gradient Overlap (AGO) integration for PyTorch.

This module provides utilities for applying AGO configurations
to PyTorch DDP/FSDP training for overlapping communication with computation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from gpu_aware.session import AgoConfig


class AgoCommHook:
    """Communication hook for async gradient overlap.

    This hook intercepts gradient communication to enable
    overlapping with backward computation.
    """

    def __init__(
        self,
        config: AgoConfig,
        fallback_sync: bool = True,
    ) -> None:
        """Initialize the communication hook.

        Args:
            config: AGO configuration from the agent.
            fallback_sync: Whether to fall back to sync mode on errors.
        """
        self._config = config
        self._fallback_sync = fallback_sync
        self._step = 0
        self._overlap_ratio = 0.0

    @property
    def overlap_ratio(self) -> float:
        """Get the current overlap ratio (0-1)."""
        return self._overlap_ratio

    def __call__(
        self,
        state: Any,
        bucket: Any,
    ) -> Any:
        """Handle gradient bucket ready event.

        This is called by DDP when a gradient bucket is ready
        for communication.

        Args:
            state: DDP communication hook state.
            bucket: Gradient bucket.

        Returns:
            Future for the communication operation.
        """
        try:
            import torch.distributed as dist
        except ImportError:
            raise ImportError("PyTorch is required for AGO integration")

        # Get bucket index
        bucket_index = bucket.index()

        # Find matching bucket config
        bucket_config = None
        for bc in self._config.buckets:
            if bc.bucket_id == bucket_index:
                bucket_config = bc
                break

        if bucket_config is None:
            # Use default allreduce
            return dist.all_reduce(
                bucket.buffer(),
                async_op=True,
            ).get_future()

        # Apply configured bucket strategy
        # In a full implementation, this would:
        # 1. Use separate CUDA streams for communication
        # 2. Schedule reduce-scatter/all-gather based on config
        # 3. Track overlap metrics

        self._step += 1
        return dist.all_reduce(
            bucket.buffer(),
            async_op=True,
        ).get_future()


def register_comm_hook(
    model: nn.Module,
    config: AgoConfig,
    fallback_sync: bool = True,
) -> AgoCommHook:
    """Register AGO communication hook on a DDP model.

    Args:
        model: DDP-wrapped model.
        config: AGO configuration from the agent.
        fallback_sync: Whether to fall back to sync mode on errors.

    Returns:
        The registered hook instance.

    Example:
        ```python
        from gpu_aware import connect
        from gpu_aware.ago import register_comm_hook

        model = DDP(model)
        agent = connect()
        session = agent.start_session(run_id="run-1", model_id="gpt-7b")
        ago_config = session.get_ago_config()

        hook = register_comm_hook(model, ago_config)
        ```
    """
    try:
        from torch.nn.parallel import DistributedDataParallel as DDP
    except ImportError:
        raise ImportError("PyTorch is required for AGO integration")

    if not isinstance(model, DDP):
        raise TypeError("Model must be wrapped with DistributedDataParallel")

    hook = AgoCommHook(config, fallback_sync)
    model.register_comm_hook(state=None, hook=hook)
    return hook


def configure_fsdp_overlap(
    model: FSDP,
    config: AgoConfig,
) -> None:
    """Configure FSDP for async gradient overlap.

    Args:
        model: FSDP-wrapped model.
        config: AGO configuration from the agent.

    Example:
        ```python
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from gpu_aware.ago import configure_fsdp_overlap

        model = FSDP(model, ...)
        configure_fsdp_overlap(model, ago_config)
        ```
    """
    # FSDP overlap configuration is typically done at construction time
    # This function is a placeholder for runtime adjustments
    pass


class GradientBucketManager:
    """Manager for gradient bucket configurations.

    Provides utilities for organizing parameters into buckets
    for optimal communication overlap.
    """

    def __init__(self, config: AgoConfig) -> None:
        """Initialize the bucket manager.

        Args:
            config: AGO configuration.
        """
        self._config = config
        self._param_to_bucket: dict[str, int] = {}

        # Build parameter to bucket mapping
        for bucket in config.buckets:
            for param_name in bucket.parameters:
                self._param_to_bucket[param_name] = bucket.bucket_id

    def get_bucket_id(self, param_name: str) -> int | None:
        """Get bucket ID for a parameter.

        Args:
            param_name: Name of the parameter.

        Returns:
            Bucket ID or None if not mapped.
        """
        return self._param_to_bucket.get(param_name)

    def group_parameters(
        self,
        model: nn.Module,
    ) -> dict[int, list[torch.nn.Parameter]]:
        """Group model parameters by bucket.

        Args:
            model: The model to group parameters for.

        Returns:
            Dictionary mapping bucket IDs to parameter lists.
        """
        try:
            import torch.nn as nn
        except ImportError:
            raise ImportError("PyTorch is required")

        buckets: dict[int, list[Any]] = {}

        for name, param in model.named_parameters():
            bucket_id = self.get_bucket_id(name)
            if bucket_id is not None:
                if bucket_id not in buckets:
                    buckets[bucket_id] = []
                buckets[bucket_id].append(param)

        return buckets
