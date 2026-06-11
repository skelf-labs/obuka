"""Topology-Aware Collectives (TAC) integration for PyTorch.

This module provides utilities for applying TAC configurations
to PyTorch distributed process groups.

The key optimization is hierarchical collectives that exploit topology:
1. Intra-node communication uses NVLink/NVSwitch (fast)
2. Inter-node communication uses network (slower)

By doing a local reduce first, then a global reduce among node leaders,
we minimize slower cross-node traffic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch.distributed as dist

    from gpu_aware.session import TacConfig


logger = logging.getLogger(__name__)


@dataclass
class HierarchicalGroups:
    """Hierarchical process groups for two-level collectives.

    Attributes:
        intra_node: Process group for within-node communication (NVLink/NVSwitch).
        inter_node: Process group for cross-node communication (network).
                   Only node leaders (local_rank=0) are members.
        local_rank: Rank within the node.
        node_rank: Index of the node this rank belongs to.
        is_node_leader: Whether this rank is the leader for its node.
    """

    intra_node: Any
    inter_node: Any | None
    local_rank: int
    node_rank: int
    is_node_leader: bool


def create_hierarchical_groups(
    config: TacConfig,
    backend: str = "nccl",
) -> HierarchicalGroups:
    """Create two-level process groups for hierarchical collectives.

    This creates:
    1. An intra-node group for all ranks on the same node
    2. An inter-node group for node leaders (local_rank 0)

    This enables efficient hierarchical all-reduce:
    - First, reduce within each node (using fast NVLink/NVSwitch)
    - Then, reduce across node leaders (using network)
    - Finally, broadcast from leader to other local ranks

    Args:
        config: TAC configuration from the agent.
        backend: Distributed backend to use ("nccl" or "gloo").

    Returns:
        HierarchicalGroups with intra and inter node process groups.

    Example:
        ```python
        groups = create_hierarchical_groups(tac_config)

        # Hierarchical all-reduce
        # Step 1: Local reduce
        dist.reduce(tensor, dst=0, group=groups.intra_node)

        # Step 2: Global reduce among leaders
        if groups.is_node_leader and groups.inter_node is not None:
            dist.all_reduce(tensor, group=groups.inter_node)

        # Step 3: Broadcast to local ranks
        dist.broadcast(tensor, src=0, group=groups.intra_node)
        ```
    """
    try:
        import torch.distributed as dist
    except ImportError:
        raise ImportError("PyTorch is required for TAC integration")

    if not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized first")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # Determine local size from config or environment
    local_size = _get_local_size(config, world_size)
    num_nodes = world_size // local_size

    # Compute this rank's position
    node_rank = rank // local_size
    local_rank = rank % local_size
    is_leader = local_rank == 0

    logger.debug(
        f"Rank {rank}: node={node_rank}, local_rank={local_rank}, "
        f"is_leader={is_leader}, local_size={local_size}, num_nodes={num_nodes}"
    )

    # Create intra-node group
    intra_node_ranks = list(range(node_rank * local_size, (node_rank + 1) * local_size))
    intra_node = dist.new_group(ranks=intra_node_ranks, backend=backend)

    logger.info(f"Rank {rank}: Created intra-node group with ranks {intra_node_ranks}")

    # Create inter-node group (only for leaders, but all ranks must call new_group)
    inter_node = None
    if num_nodes > 1:
        leader_ranks = [n * local_size for n in range(num_nodes)]
        # All ranks must participate in new_group call
        inter_node_group = dist.new_group(ranks=leader_ranks, backend=backend)

        # Only leaders actually use this group
        if is_leader:
            inter_node = inter_node_group
            logger.info(f"Rank {rank}: Created inter-node group with ranks {leader_ranks}")
        else:
            # Non-leaders don't use this group but still participated in creation
            inter_node = None

    return HierarchicalGroups(
        intra_node=intra_node,
        inter_node=inter_node,
        local_rank=local_rank,
        node_rank=node_rank,
        is_node_leader=is_leader,
    )


def _get_local_size(config: TacConfig, world_size: int) -> int:
    """Determine local size (ranks per node) from config or heuristics.

    Args:
        config: TAC configuration.
        world_size: Total number of ranks.

    Returns:
        Number of ranks per node.
    """
    # Try to get from config rings (intra-node rings have a consistent size)
    if config.rings:
        for ring in config.rings:
            if hasattr(ring, "intra_node") and ring.intra_node:
                return len(ring.ranks)

        # If no intra_node flag, use first ring size as hint
        return len(config.rings[0].ranks) if config.rings else 1

    # Try environment variable
    import os

    local_size_env = os.environ.get("LOCAL_WORLD_SIZE")
    if local_size_env:
        return int(local_size_env)

    # Try CUDA device count as fallback
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.device_count()
    except ImportError:
        pass

    # Default to 8 (common GPU count per node)
    return min(8, world_size)


def hierarchical_all_reduce(
    tensor: Any,
    groups: HierarchicalGroups,
    op: Any = None,
) -> None:
    """Perform hierarchical all-reduce using two-level process groups.

    This is more efficient than a flat all-reduce when:
    - Intra-node bandwidth >> inter-node bandwidth
    - Number of nodes is significant

    Args:
        tensor: Tensor to all-reduce (modified in-place).
        groups: Hierarchical process groups from create_hierarchical_groups.
        op: Reduction operation (default: SUM).

    Example:
        ```python
        groups = create_hierarchical_groups(tac_config)

        # During training
        for grad in gradients:
            hierarchical_all_reduce(grad, groups)
        ```
    """
    try:
        import torch.distributed as dist
    except ImportError:
        raise ImportError("PyTorch is required")

    if op is None:
        op = dist.ReduceOp.SUM

    # Step 1: Reduce within node to leader
    # All ranks sum their gradients to local_rank 0
    dist.reduce(tensor, dst=0, op=op, group=groups.intra_node)

    # Step 2: All-reduce among node leaders
    if groups.is_node_leader and groups.inter_node is not None:
        dist.all_reduce(tensor, op=op, group=groups.inter_node)

    # Step 3: Broadcast result from leader to all local ranks
    dist.broadcast(tensor, src=0, group=groups.intra_node)


def hierarchical_reduce_scatter(
    output: Any,
    input_list: list[Any],
    groups: HierarchicalGroups,
    op: Any = None,
) -> None:
    """Perform hierarchical reduce-scatter.

    This is useful for FSDP where each rank gets a shard of the reduced result.

    Args:
        output: Output tensor (receives this rank's shard).
        input_list: List of input tensors to reduce and scatter.
        groups: Hierarchical process groups.
        op: Reduction operation.
    """
    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        raise ImportError("PyTorch is required")

    if op is None:
        op = dist.ReduceOp.SUM

    # For simplicity, fall back to standard reduce_scatter
    # A full implementation would do hierarchical optimization
    dist.reduce_scatter(output, input_list, op=op)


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


def nccl_env_from_plan(config: TacConfig) -> dict[str, str]:
    """Translate a TAC plan into NCCL environment variables.

    NCCL reads these only at communicator-creation time, so the caller MUST set
    them *before* ``init_process_group`` / the first NCCL collective:

        import os
        os.environ.update(nccl_env_from_plan(session.get_tac_config()))
        dist.init_process_group("nccl")

    This is the fix for TAC having been inert: previously the SDK created process
    groups but never told NCCL anything, so it used its defaults. We infer
    single-node vs multi-node-hierarchical from the plan's rings and set the
    matching algorithm/transport hints. Pure function — no torch needed.
    """
    rings = getattr(config, "rings", None) or []
    if not rings:
        return {}
    has_intra = any(getattr(r, "intra_node", False) for r in rings)
    has_inter = any(not getattr(r, "intra_node", False) for r in rings)
    multinode = has_intra and has_inter

    if multinode:
        # Hierarchical: keep bulk traffic on intra-node NVLink, use the
        # latency-friendly double-tree across nodes, permit crossing NICs.
        return {
            "NCCL_ALGO": "Tree",
            "NCCL_CROSS_NIC": "1",
            "NCCL_NVLS_ENABLE": "1",
            "NCCL_P2P_LEVEL": "NVL",
        }
    # Single node: a ring over NVLink is bandwidth-optimal.
    return {
        "NCCL_ALGO": "Ring",
        "NCCL_P2P_LEVEL": "NVL",
        "NCCL_NVLS_ENABLE": "1",
    }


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
