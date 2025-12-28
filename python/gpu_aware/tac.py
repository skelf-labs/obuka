"""Topology-Aware Collectives (TAC) integration for PyTorch.

This module provides utilities for applying TAC configurations
to PyTorch distributed process groups.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch.distributed as dist

    from gpu_aware.session import TacConfig


def apply_process_group(
    config: TacConfig,
    backend: str = "nccl",
) -> Any:
    """Apply TAC configuration to create optimized process groups.

    This function creates NCCL process groups based on the TAC plan,
    which arranges ranks to minimize cross-switch communication.

    Args:
        config: TAC configuration from the agent.
        backend: Distributed backend to use ("nccl" or "gloo").

    Returns:
        The configured process group, or None if no custom group needed.

    Example:
        ```python
        from gpu_aware import connect
        from gpu_aware.tac import apply_process_group

        agent = connect()
        session = agent.start_session(run_id="run-1", model_id="gpt-7b")
        tac_config = session.get_tac_config()

        # Apply TAC process group
        pg = apply_process_group(tac_config)
        if pg is not None:
            # Use custom process group for collectives
            dist.all_reduce(tensor, group=pg)
        ```
    """
    try:
        import torch.distributed as dist
    except ImportError:
        raise ImportError("PyTorch is required for TAC integration")

    if not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized first")

    if not config.rings:
        # No custom configuration, use default
        return None

    # Find the ring for this rank
    rank = dist.get_rank()
    for ring in config.rings:
        if rank in ring.ranks:
            # Create a process group with the ring's ranks
            if len(ring.ranks) > 1:
                return dist.new_group(ranks=ring.ranks, backend=backend)

    return None


def get_optimal_ring_order(world_size: int, local_size: int) -> list[int]:
    """Compute optimal ring order for a given cluster configuration.

    This is a utility function for manual TAC configuration when
    the agent is not available.

    Args:
        world_size: Total number of ranks.
        local_size: Number of ranks per node.

    Returns:
        Ordered list of ranks for ring collective.

    Example:
        ```python
        # 4 nodes with 8 GPUs each
        ring = get_optimal_ring_order(world_size=32, local_size=8)
        ```
    """
    if world_size <= local_size:
        # Single node, linear order
        return list(range(world_size))

    # Multi-node: interleave to balance cross-node communication
    num_nodes = world_size // local_size
    ring = []

    for local_rank in range(local_size):
        for node in range(num_nodes):
            ring.append(node * local_size + local_rank)

    return ring


class TacProcessGroupManager:
    """Manager for TAC-optimized process groups.

    Provides lifecycle management for custom process groups
    created based on TAC configurations.
    """

    def __init__(self) -> None:
        """Initialize the manager."""
        self._groups: dict[str, Any] = {}

    def get_or_create(
        self,
        config: TacConfig,
        name: str = "default",
        backend: str = "nccl",
    ) -> Any:
        """Get existing or create new process group.

        Args:
            config: TAC configuration.
            name: Name for the process group.
            backend: Distributed backend.

        Returns:
            The process group.
        """
        key = f"{name}:{config.version}"
        if key not in self._groups:
            self._groups[key] = apply_process_group(config, backend)
        return self._groups[key]

    def clear(self) -> None:
        """Clear all managed process groups."""
        # Note: PyTorch doesn't provide a way to destroy process groups
        # in older versions, so we just clear the references
        self._groups.clear()


# Global manager instance
_manager = TacProcessGroupManager()


def get_manager() -> TacProcessGroupManager:
    """Get the global TAC process group manager."""
    return _manager
