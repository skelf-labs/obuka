# Topology-Aware Collectives (TAC)

Exploit real cluster topology (NVLink/NVSwitch, PCIe root complexes, InfiniBand fabrics) to minimize cross-switch hops and balance bandwidth during collective operations.

## Overview

**Goal**: Pick the allreduce algorithm (flat ring / hierarchical / tree)
that matches the cluster's physical fabric *and* the per-bucket message
size AGO ends up dispatching.

**What we measured**: TAC is single-axis on a one-node 8-GPU box (one ring,
no hierarchy), so we have no isolated TAC measurement. On multi-node /
oversubscribed fabrics the cost model predicts ~2.77× as a single feature
on a 64-GPU / 2× oversubscribed cluster — reproduce with
`gpu-aware-sim ablation --nodes 8 --gpus-per-node 8 --oversub 2`. See
[Measured results](../reference/measured-results.md) for the per-tier
calibration anchoring the cost model.

### The Problem

Default collective algorithms (ring all-reduce, tree all-reduce) ignore physical network structure:

- Cross-switch communication creates hotspots
- Unbalanced bandwidth utilization
- Suboptimal latency for large messages

### The Solution

TAC discovers your cluster's actual topology and generates optimized collective patterns:

```
Default Ring (8 GPUs across 2 nodes):
GPU0 → GPU1 → GPU2 → GPU3 → GPU4 → GPU5 → GPU6 → GPU7 → GPU0
      │                    │
      └── Cross-node hop ──┘ (slow!)

TAC-Optimized Hierarchical:
Node 0: GPU0 ↔ GPU1 ↔ GPU2 ↔ GPU3  (NVLink - fast!)
                     │
                 Inter-node (InfiniBand)
                     │
Node 1: GPU4 ↔ GPU5 ↔ GPU6 ↔ GPU7  (NVLink - fast!)
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Coordinator                           │
│  ┌─────────────────┐    ┌─────────────────────────────────┐ │
│  │ Topology Store  │    │         TAC Planner             │ │
│  │   (sled+Raft)   │◀──▶│  • Ring optimization           │ │
│  └────────┬────────┘    │  • Tree construction           │ │
│           │             │  • Hierarchical patterns       │ │
│           │             │  • Failure fallbacks           │ │
│           │             └─────────────────────────────────┘ │
└───────────┼─────────────────────────────────────────────────┘
            │
     ┌──────┴──────┐
     │  PUB/SUB    │
     │ Plan Dist   │
     └──────┬──────┘
            │
    ┌───────┼───────┐
    ▼       ▼       ▼
┌───────┐┌───────┐┌───────┐
│Agent 1││Agent 2││Agent 3│
│  │    ││  │    ││  │    │
│  ▼    ││  ▼    ││  ▼    │
│NVML   ││NVML   ││NVML   │
│NCCL   ││NCCL   ││NCCL   │
└───┬───┘└───┬───┘└───┬───┘
    │        │        │
    ▼        ▼        ▼
 Training  Training  Training
   Job       Job       Job
```

## How It Works

### 1. Topology Ingestion

Agents collect GPU/NIC mapping from multiple sources:

```python
# Agent collects topology via:
- NVML (nvidia-smi equivalent)
- NCCL TopoGetSystem
- Scheduler metadata (Slurm topology, K8s node labels)
```

### 2. Planning

The coordinator planner optimizes for:

- **NVLink/NVSwitch intra-node rings first** - fastest links
- **Balanced inter-node rings** - minimize oversubscribed switches
- **Redundant paths** - failure fallback

### 3. Plan Distribution

Plans are:
- Stored in sled (Raft-replicated)
- Broadcast via PUB/SUB with signatures
- Cached locally by agents

### 4. Execution

Training jobs apply plans through the Python SDK:

```python
from gpu_aware.tac import TacOptimizer

# Get TAC plan from agent
tac = TacOptimizer.from_agent()

# Apply to PyTorch distributed
tac.apply_to_distributed()

# Or manually configure NCCL process groups
pg = tac.create_process_group(ranks=[0, 1, 2, 3])
```

## Configuration

### Coordinator Settings

```toml
[tac]
enabled = true

# How often agents refresh topology (seconds)
topology_refresh_sec = 900

# Bandwidth imbalance threshold triggering replan (percent)
bandwidth_skew_pct = 15

# Fallback behavior: "auto", "retry", or "abort"
fallback_mode = "auto"

# Require signature verification for plans
plan_signature_required = true

# Percentage of collectives emitting detailed metrics
telemetry_sample_rate = 10
```

### Agent Settings

```toml
[tac]
# Local topology cache TTL
cache_ttl_sec = 3600

# NVML polling interval
nvml_poll_sec = 60
```

## Integration

### PyTorch DDP

```python
import torch.distributed as dist
from gpu_aware.tac import TacOptimizer

# Initialize distributed
dist.init_process_group(backend="nccl")

# Apply TAC optimization
tac = TacOptimizer.from_agent()
tac.apply_to_distributed()

# Training proceeds with optimized collectives
model = DDP(model)
```

### PyTorch FSDP

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from gpu_aware.tac import TacOptimizer

tac = TacOptimizer.from_agent()
process_group = tac.create_process_group()

model = FSDP(
    model,
    process_group=process_group,
    # ... other FSDP config
)
```

### DeepSpeed

```python
import deepspeed
from gpu_aware.tac import TacOptimizer

tac = TacOptimizer.from_agent()
tac.configure_deepspeed()

model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    config=ds_config,
)
```

## Metrics

| Metric | Description |
|--------|-------------|
| `tac_collective_latency_ms` | p50/p90/p99 latency |
| `tac_link_utilization` | Per-fabric port utilization |
| `tac_topology_replans` | Number of replanning events |
| `tac_fallback_events` | Fallback triggers with reason |
| `tac_throughput_tokens_per_sec` | Throughput by plan version |

```bash
# Query TAC metrics
curl http://localhost:8080/metrics | grep tac_
```

## Troubleshooting

### Topology Mismatch Alerts

```bash
# Check coordinator logs for stale snapshots
grep "topology" /var/log/gpu-aware/coordinator.log

# Verify scheduler inventory
scontrol show hostnames  # Slurm
kubectl get nodes --show-labels  # Kubernetes
```

### Sustained Retries

```bash
# Inspect IB fabric counters
ibstat
perfquery

# Check plan hash consistency
curl http://localhost:8080/api/v1/plans/tac | jq '.plan_hash'
```

### Validate Before Enabling

```bash
# Dry-run planner without applying
gpu-awarectl tac validate --topology <node>
```

## Dependencies

| Component | Requirement |
|-----------|-------------|
| NCCL | >= 2.17 |
| CUDA | >= 12.2 |
| Network | NVLink/NVSwitch (intra), 400Gb+ IB/RoCE (inter) |
| Storage | ~100 KB per plan in coordinator |

## Best Practices

1. **Run topology validation** before production deployment
2. **Monitor `tac_fallback_events`** - frequent fallbacks indicate topology issues
3. **Set `bandwidth_skew_pct`** based on your network's tolerance
4. **Enable `plan_signature_required`** in production for security

## Next Steps

- [AGO](async-gradient-overlap.md): Overlap communication with compute
- [Configuration](../operations/configuration.md): Full configuration reference
