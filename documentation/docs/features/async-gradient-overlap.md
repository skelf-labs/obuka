# Async Gradient Overlap (AGO)

Increase GPU utilization by overlapping gradient communication with backward compute and optimizer steps.

## Overview

**Goal**: Size DDP's gradient buckets so the allreduce overlaps the backward
pass. The SDK passes the planned `bucket_cap_mb` to
`DistributedDataParallel(…)` and (optionally) registers an overlap
comm-hook.

**What we measured**:

- 2×RTX 3090 (PCIe), gpt-350m: baseline 1.460 s vs +AGO 1.466 s — within
  noise. The cost model correctly predicted this null at 2-GPU scale where
  NCCL's default already overlaps and the bucket lever has no room
  ([`ago_2gpu_rtx3090`](../reference/measured-results.md)).
- 8×RTX 4090 (PCIe), gpt-350m: AGO contributes to the
  all-features-stacked 2.51× speedup, but we do not have a clean isolated
  AGO measurement at this scale.
- Cost-model projection: ~1.17× as a single feature on a 64-GPU
  oversubscribed cluster; reproduce with
  `gpu-aware-sim ablation --nodes 8 --gpus-per-node 8 --oversub 2`.

### The Problem

In synchronous distributed training, communication blocks compute:

```
Without Overlap:
┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
│ Forward  │ │ Backward │ │ AllReduce│ │ Optimizer│
│          │ │          │ │ (WAIT)   │ │          │
└──────────┘ └──────────┘ └──────────┘ └──────────┘
     │            │            │            │
─────┴────────────┴────────────┴────────────┴────────▶ time
                          GPU idle during AllReduce!
```

### The Solution

AGO overlaps communication with compute using separate CUDA streams:

```
With AGO Overlap:
┌──────────┐ ┌────────────────────────┐ ┌──────────┐
│ Forward  │ │       Backward         │ │ Optimizer│
│          │ │ ┌──────┐ ┌──────┐     │ │          │
└──────────┘ │ │Grad 1│ │Grad 2│ ... │ └──────────┘
             │ └──┬───┘ └──┬───┘     │
             │    ▼        ▼         │
             │ ┌──────┐ ┌──────┐     │
             │ │ RS 1 │ │ RS 2 │     │  ◀─ Overlapped!
             │ └──────┘ └──────┘     │
             └────────────────────────┘
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Coordinator                           │
│  ┌─────────────────┐    ┌─────────────────────────────────┐ │
│  │  Telemetry DB   │    │        AGO Autotuner            │ │
│  │  (sled+Raft)    │◀──▶│  • Bucket sizing               │ │
│  └────────┬────────┘    │  • Stream scheduling           │ │
│           │             │  • Priority assignment         │ │
│           │             └─────────────────────────────────┘ │
└───────────┼─────────────────────────────────────────────────┘
            │
     ┌──────┴──────┐
     │  Warm-up    │
     │  Telemetry  │
     └──────┬──────┘
            │
    ┌───────┼───────┐
    ▼       ▼       ▼
┌───────┐┌───────┐┌───────┐
│Agent 1││Agent 2││Agent 3│
│       ││       ││       │
│ Comm  ││ Comm  ││ Comm  │
│ Hook  ││ Hook  ││ Hook  │
└───────┘└───────┘└───────┘
```

## How It Works

### 1. Warm-up Telemetry

During warm-up steps, agents collect:

- Per-layer gradient sizes
- Backward computation duration
- Network transport latency

```python
# Automatic during first N steps
ago.enable_telemetry(warmup_steps=512)
```

### 2. Autotuning

The coordinator computes optimal:

- **Bucket sizes**: Group gradients for efficient transfer
- **Bucket ordering**: Prioritize layers by compute/comm ratio
- **Stream priorities**: Ensure communication doesn't starve compute

### 3. Plan Execution

Training jobs install communication hooks:

```python
from gpu_aware.ago import AgoHook

hook = AgoHook.from_agent()
model.register_comm_hook(state=None, hook=hook)
```

### 4. Runtime Monitoring

Agents continuously monitor and report:

- Queue depth
- Stream latency
- Overlap efficiency

## Configuration

### Coordinator Settings

```toml
[ago]
enabled = true

# Maximum bucket size in MB
bucket_cap_mb = 25

# Warm-up steps for telemetry collection
autotune_warmup_steps = 512

# CUDA stream priorities (-1 = high, 0 = default)
stream_priority_rs = -1  # Reduce-scatter
stream_priority_ag = -1  # All-gather

# Optimizer mode: "sharded" or "replicated"
optimizer_mode = "sharded"

# Reserved bandwidth for pipeline parallelism (percent)
pipeline_reserve_bw_pct = 20

# Stream stall detection threshold (ms)
watchdog_timeout_ms = 5000

# Telemetry reporting frequency
telemetry_interval_steps = 100
```

## Integration

### PyTorch DDP

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from gpu_aware.ago import AgoHook

# Initialize model with DDP
model = DDP(model)

# Register AGO communication hook
hook = AgoHook.from_agent()
model.register_comm_hook(state=None, hook=hook)

# Training proceeds with overlapped communication
for batch in dataloader:
    loss = model(batch)
    loss.backward()  # Communication overlapped here
    optimizer.step()
```

### PyTorch FSDP

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from gpu_aware.ago import AgoWrapper

# FSDP with AGO wrapper
model = FSDP(model)
ago = AgoWrapper.from_agent()
ago.wrap_fsdp(model)
```

### DeepSpeed ZeRO

```python
import deepspeed
from gpu_aware.ago import AgoDeepSpeedPlugin

# Configure DeepSpeed with AGO
ds_config = {
    "zero_optimization": {
        "stage": 2,
        # AGO handles overlap
    }
}

# Initialize with AGO plugin
ago_plugin = AgoDeepSpeedPlugin.from_agent()
model_engine, _, _, _ = deepspeed.initialize(
    model=model,
    config=ds_config,
)
ago_plugin.attach(model_engine)
```

## Metrics

| Metric | Description |
|--------|-------------|
| `ago_tokens_per_sec` | Throughput with overlap |
| `ago_rs_latency_ms` | Reduce-scatter latency |
| `ago_ag_latency_ms` | All-gather latency |
| `ago_overlap_ratio` | Compute/comm overlap percentage |
| `ago_watchdog_triggers` | Stall detection events |
| `ago_bucket_resizes` | Dynamic bucket adjustments |
| `ago_plan_version` | Current plan version |

```bash
# Query AGO metrics
curl http://localhost:8080/metrics | grep ago_
```

## Workflow

```mermaid
sequenceDiagram
    participant Job as Training Job
    participant Agent as Agent
    participant Coord as Coordinator

    Note over Job,Coord: Warm-up Phase
    loop 512 steps
        Job->>Agent: Telemetry (grad sizes, timing)
        Agent->>Coord: Aggregate metrics
    end

    Note over Job,Coord: Plan Generation
    Coord->>Coord: Autotuner computes plan
    Coord->>Agent: Broadcast AGO plan

    Note over Job,Coord: Execution Phase
    loop Training
        Job->>Job: Forward pass
        Job->>Job: Backward + overlapped comm
        Agent->>Coord: Runtime telemetry
    end

    Note over Job,Coord: Adaptation
    Coord->>Agent: Updated plan (if needed)
```

## Troubleshooting

### Low Overlap Ratio

```bash
# Check bucket sizing
curl http://localhost:8080/api/v1/plans/ago | jq '.buckets'

# Verify stream priorities
nvidia-smi dmon -s u  # Monitor GPU utilization
```

### Watchdog Triggers

Frequent watchdog triggers indicate communication stalls:

```bash
# Check network health
ibstat  # InfiniBand status
nvidia-smi nvlink -s  # NVLink status

# Review coordinator logs
grep "watchdog" /var/log/gpu-aware/coordinator.log
```

### Memory Pressure

If AGO causes OOM:

```toml
# Reduce bucket size
[ago]
bucket_cap_mb = 15  # Default is 25
```

## Compatibility

| Framework | Version | Notes |
|-----------|---------|-------|
| PyTorch DDP | 2.0+ | Full support |
| PyTorch FSDP | 2.0+ | Full support |
| DeepSpeed ZeRO-2 | 0.10+ | Full support |
| DeepSpeed ZeRO-3 | 0.10+ | Full support |
| Megatron-LM | Latest | Tensor/sequence parallel aware |

## Best Practices

1. **Allow full warm-up**: Don't skip the 512-step telemetry phase
2. **Monitor overlap ratio**: Target >50% overlap for good efficiency
3. **Tune bucket size**: Larger buckets = better bandwidth, more latency
4. **Reserve bandwidth for pipeline**: If using pipeline parallelism, set `pipeline_reserve_bw_pct`

## Next Steps

- [FP8](fp8-unification.md): Combine with precision optimization
- [TAC](topology-aware-collectives.md): Optimize collective topology
