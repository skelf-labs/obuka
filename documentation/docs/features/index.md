# Features

The GPU-Aware Training Stack combines three complementary optimizations to maximize training efficiency:

<div class="grid cards" markdown>

-   :material-sitemap:{ .lg .middle } __Topology-Aware Collectives (TAC)__

    ---

    Align communication patterns with physical network topology for 15-35% throughput gains.

    [:octicons-arrow-right-24: Learn more](topology-aware-collectives.md)

-   :material-sync:{ .lg .middle } __Async Gradient Overlap (AGO)__

    ---

    Overlap communication with compute for 10-30% throughput improvement.

    [:octicons-arrow-right-24: Learn more](async-gradient-overlap.md)

-   :material-numeric-8-box:{ .lg .middle } __FP8 Unification__

    ---

    Cross-vendor FP8 with automated calibration for 10-25% throughput gains.

    [:octicons-arrow-right-24: Learn more](fp8-unification.md)

</div>

## Feature Comparison

| Feature | Problem Solved | Throughput Gain | Complexity |
|---------|---------------|-----------------|------------|
| **TAC** | Cross-switch hotspots | 15-35% | Medium |
| **AGO** | Communication blocking | 10-30% | Low |
| **FP8** | Precision inefficiency | 10-25% | Low |
| **Combined** | All of the above | 40-70% | Medium |

## Synergy

The three features work together synergistically:

```
┌─────────────────────────────────────────────────────────┐
│                    Training Step                         │
├─────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐  │
│  │   Forward   │  │  Backward   │  │    Optimizer    │  │
│  │    (FP8)    │──│    (FP8)    │──│     (FP32)      │  │
│  └─────────────┘  └──────┬──────┘  └─────────────────┘  │
│                          │                               │
│         ┌────────────────┼────────────────┐              │
│         ▼                ▼                ▼              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐      │
│  │ Reduce-     │  │   Bucket    │  │  All-       │      │
│  │ Scatter     │  │   Overlap   │  │  Gather     │      │
│  │   (AGO)     │  │   (AGO)     │  │   (AGO)     │      │
│  └──────┬──────┘  └─────────────┘  └──────┬──────┘      │
│         │                                  │              │
│         └──────────────┬──────────────────┘              │
│                        ▼                                 │
│              ┌─────────────────┐                        │
│              │  Topology-Aware │                        │
│              │   Collectives   │                        │
│              │     (TAC)       │                        │
│              └─────────────────┘                        │
└─────────────────────────────────────────────────────────┘
```

1. **FP8** reduces memory bandwidth and compute requirements
2. **AGO** overlaps the reduced communication with compute
3. **TAC** ensures the communication uses optimal network paths

## Enable/Disable Features

Each feature can be independently enabled or disabled:

```toml
# coordinator.toml

[tac]
enabled = true

[ago]
enabled = true

[fp8]
enabled = true
```

## Requirements by Feature

### TAC Requirements

- NCCL >= 2.17
- CUDA >= 12.2
- NVLink/NVSwitch topology (benefits most)
- 400 Gb/s+ InfiniBand or RoCE for inter-node

### AGO Requirements

- PyTorch >= 2.0
- DDP, FSDP, or DeepSpeed
- Sufficient GPU memory for overlap buffers

### FP8 Requirements

| Vendor | Hardware | Software |
|--------|----------|----------|
| NVIDIA | H100, H200 | CUDA 12.2+, Transformer Engine 0.13+ |
| AMD | MI300X | ROCm 6.0+ |
| Intel | Gaudi 2, XPU | oneDNN Graph with FP8 |

## Monitoring Features

Each feature exposes metrics for monitoring effectiveness:

```bash
# TAC metrics
curl http://localhost:8080/metrics | grep tac_

# AGO metrics
curl http://localhost:8080/metrics | grep ago_

# FP8 metrics
curl http://localhost:8080/metrics | grep fp8_
```

See individual feature documentation for detailed metrics.
