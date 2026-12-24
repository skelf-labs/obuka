"""Async Gradient Overlap (AGO) integration for PyTorch.

This module provides utilities for applying AGO configurations
to PyTorch DDP/FSDP training for overlapping communication with computation.

The key technique is using separate CUDA streams for communication,
allowing the GPU to execute communication operations in parallel with
ongoing backward pass computation.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from gpu_aware.session import AgoConfig


logger = logging.getLogger(__name__)


class AgoCommHook:
    """Communication hook for async gradient overlap.

    This hook intercepts gradient communication to enable
    overlapping with backward computation using separate CUDA streams.

    The overlap is achieved by:
    1. Creating a high-priority CUDA stream for communication
    2. Recording when gradients are ready (event in compute stream)
    3. Waiting for gradients in the comm stream, then executing allreduce
    4. Recording completion event for synchronization

    This allows backward pass computation to continue on the default
    stream while communication happens on the dedicated comm stream.
    """

    # PyTorch's ``_check_comm_hook`` introspects the hook as if it were a
    # function and accesses ``__name__`` AND ``__qualname__``. Set both as
    # class attributes so instances inherit them — otherwise we get
    # ``'AgoCommHook' object has no attribute '__name__'`` (then __qualname__).
    __name__ = "AgoCommHook"
    __qualname__ = "AgoCommHook"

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
        # PyTorch's ``_check_comm_hook`` reads ``__qualname__`` and Python's
        # type machinery doesn't fall through to the class attribute for
        # ``__qualname__`` on instances (unlike ``__name__``), so set it on
        # the instance directly.
        self.__qualname__ = type(self).__qualname__
        self._config = config
        self._fallback_sync = fallback_sync
        self._step = 0
        self._overlap_ratio = 0.0

        # Streams for async communication (lazily initialized)
        self._comm_stream: Any = None
        self._compute_stream: Any = None

        # Events for synchronization and timing
        self._grad_ready_events: dict[int, Any] = {}
        self._comm_done_events: dict[int, Any] = {}

        # Timing statistics for overlap measurement
        self._compute_times: list[float] = []
        self._comm_times: list[float] = []
        self._overlap_times: list[float] = []

    def _ensure_streams(self) -> None:
        """Initialize CUDA streams if not already done."""
        if self._comm_stream is not None:
            return

        try:
            import torch
        except ImportError:
            return

        if not torch.cuda.is_available():
            return

        # Create high-priority stream for communication (-1 is highest priority)
        # High priority helps communication preempt lower-priority compute
        self._comm_stream = torch.cuda.Stream(priority=-1)
        self._compute_stream = torch.cuda.current_stream()
        logger.debug("Initialized AGO communication stream with high priority")

    @property
    def overlap_ratio(self) -> float:
        """Get the current overlap ratio (0-1).

        This measures how much communication time was overlapped
        with computation. Higher is better.
        """
        return self._overlap_ratio

    @property
    def stats(self) -> dict[str, float]:
        """Get overlap statistics.

        Returns:
            Dictionary with timing statistics.
        """
        if not self._compute_times:
            return {
                "avg_compute_ms": 0.0,
                "avg_comm_ms": 0.0,
                "avg_overlap_ms": 0.0,
                "overlap_ratio": 0.0,
            }

        avg_compute = sum(self._compute_times) / len(self._compute_times)
        avg_comm = sum(self._comm_times) / len(self._comm_times)
        avg_overlap = sum(self._overlap_times) / len(self._overlap_times)

        return {
            "avg_compute_ms": avg_compute * 1000,
            "avg_comm_ms": avg_comm * 1000,
            "avg_overlap_ms": avg_overlap * 1000,
            "overlap_ratio": self._overlap_ratio,
        }

    def __call__(
        self,
        state: Any,
        # PyTorch DDP's ``register_comm_hook`` introspects this annotation and
        # rejects the hook with "bucket annotation should be dist.GradBucket"
        # unless it sees that exact type. Use a string ref so we don't have to
        # import torch at module-load time (the SDK stays CPU-importable).
        bucket: "torch.distributed.GradBucket",
    ) -> Any:
        """Handle gradient bucket ready event.

        This is called by DDP when a gradient bucket is ready
        for communication. We schedule the allreduce on a separate
        stream to overlap with ongoing backward computation.

        Args:
            state: DDP communication hook state.
            bucket: Gradient bucket.

        Returns:
            Future for the communication operation.
        """
        try:
            import torch
            import torch.distributed as dist
        except ImportError:
            raise ImportError("PyTorch is required for AGO integration")

        # Get bucket index
        bucket_index = bucket.index()

        # Overlap whenever AGO is enabled and CUDA is present. (Previously this
        # also required a matching per-bucket config entry, so an empty bucket
        # list silently reverted every bucket to synchronous all-reduce — the
        # bug that made AGO a no-op.)
        use_overlap = self._config.enabled and torch.cuda.is_available()

        # DDP's default hook averages gradients across ranks; a comm hook
        # replaces it, so it must average too. Summing (the old behaviour)
        # scaled every gradient by the world size.
        bucket.buffer().div_(dist.get_world_size())

        if not use_overlap:
            # Default async allreduce. The Work future's value() is a list of
            # tensors; PyTorch's DDP comm-hook protocol expects the returned
            # future to ultimately resolve to a single Tensor, so unwrap.
            fut = dist.all_reduce(bucket.buffer(), async_op=True).get_future()
            return fut.then(lambda f: f.value()[0])

        # Initialize streams if needed
        self._ensure_streams()

        if self._comm_stream is None:
            # CUDA not available, fall back to sync
            return dist.all_reduce(
                bucket.buffer(),
                async_op=True,
            ).get_future()

        # Record when gradients are ready in compute stream
        grad_ready = torch.cuda.Event(enable_timing=True)
        grad_ready.record(self._compute_stream)

        # Store for potential timing analysis
        self._grad_ready_events[bucket_index] = grad_ready

        # Create future to return
        fut = torch.futures.Future()
        buffer = bucket.buffer()

        # Schedule communication on separate stream
        def do_comm_async() -> None:
            """Execute allreduce on communication stream."""
            try:
                with torch.cuda.stream(self._comm_stream):
                    # Wait for gradients to be ready
                    grad_ready.wait(self._comm_stream)

                    # Record start of communication
                    comm_start = torch.cuda.Event(enable_timing=True)
                    comm_start.record()

                    # Execute allreduce (synchronous within this stream)
                    dist.all_reduce(buffer, async_op=False)

                    # Record completion
                    comm_done = torch.cuda.Event(enable_timing=True)
                    comm_done.record()

                    self._comm_done_events[bucket_index] = (comm_start, comm_done)

                # Synchronize to ensure allreduce is complete before future resolves
                self._comm_stream.synchronize()

                # Update overlap statistics (periodically)
                if self._step % 100 == 0 and bucket_index == 0:
                    self._update_overlap_stats()

                fut.set_result(buffer)

            except Exception as e:
                logger.warning(f"AGO comm failed for bucket {bucket_index}: {e}")
                if self._fallback_sync:
                    # Fall back to synchronous allreduce
                    dist.all_reduce(buffer, async_op=False)
                    fut.set_result(buffer)
                else:
                    fut.set_exception(e)

        # Launch async communication
        # Using torch.cuda.current_stream().synchronize() would defeat the purpose,
        # so we launch in a way that allows overlap
        import threading

        comm_thread = threading.Thread(target=do_comm_async)
        comm_thread.start()

        self._step += 1
        return fut

    def _update_overlap_stats(self) -> None:
        """Update overlap statistics from timing events."""
        try:
            import torch  # noqa: F401  (availability probe)
        except ImportError:
            return

        # Compute average overlap from recent events
        overlapped_time = 0.0
        total_comm_time = 0.0

        for bucket_idx, (comm_start, comm_done) in self._comm_done_events.items():
            if bucket_idx in self._grad_ready_events:
                grad_ready = self._grad_ready_events[bucket_idx]

                # Ensure events are recorded
                comm_done.synchronize()

                # Time from gradient ready to comm start (potential overlap)
                try:
                    wait_time = grad_ready.elapsed_time(comm_start) / 1000.0
                    comm_time = comm_start.elapsed_time(comm_done) / 1000.0

                    # Overlap is comm time that happens while gradients are still
                    # being computed for other buckets
                    # This is approximate - true overlap requires backward profiling
                    total_comm_time += comm_time
                    if wait_time < 0.001:  # Near-zero wait = good overlap
                        overlapped_time += comm_time * 0.8  # Estimate 80% overlap
                except Exception:
                    pass  # Timing may fail if events were overwritten

        if total_comm_time > 0:
            self._overlap_ratio = min(1.0, overlapped_time / total_comm_time)
            logger.debug(
                f"AGO overlap ratio: {self._overlap_ratio:.2%}, "
                f"total comm: {total_comm_time*1000:.1f}ms"
            )

        # Clear old events to prevent memory growth
        self._grad_ready_events.clear()
        self._comm_done_events.clear()

    def reset_stats(self) -> None:
        """Reset timing statistics."""
        self._compute_times.clear()
        self._comm_times.clear()
        self._overlap_times.clear()
        self._overlap_ratio = 0.0


def bucket_cap_mb_from_config(config: AgoConfig, default_mb: int = 25) -> int:
    """DDP gradient-bucket cap (MB) implied by the AGO plan.

    Pass this to ``DistributedDataParallel(bucket_cap_mb=...)`` so DDP's own
    gradient bucketing matches the size the (joint) planner chose. This is the
    primary, robust AGO lever — it ties DDP's overlap granularity directly to
    the co-designed plan, independent of the comm-hook path.
    """
    buckets = getattr(config, "buckets", None) or []
    sizes = [b.size_mb for b in buckets if getattr(b, "size_mb", 0) > 0]
    return max(sizes) if sizes else default_mb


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
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
    except ImportError:
        raise ImportError("PyTorch is required for AGO integration")

    if not isinstance(model, DDP):
        raise TypeError("Model must be wrapped with DistributedDataParallel")

    # PyTorch's ``register_comm_hook`` inspects both the ``bucket`` parameter
    # annotation and the return annotation, requiring the actual classes
    # (``dist.GradBucket`` and ``torch.futures.Future[torch.Tensor]``). With
    # ``from __future__ import annotations`` our written annotations stay as
    # strings at runtime, so we substitute the real types here.
    import torch
    AgoCommHook.__call__.__annotations__["bucket"] = dist.GradBucket
    AgoCommHook.__call__.__annotations__["return"] = torch.futures.Future[torch.Tensor]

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
            import torch.nn  # noqa: F401  (availability probe)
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
