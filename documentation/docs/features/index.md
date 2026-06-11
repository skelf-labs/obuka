# Features

obuka co-tunes three knobs in distributed PyTorch training. Each is a
single-axis optimization that is well-known in isolation; obuka's
contribution is planning them *jointly*.

<div class="grid cards" markdown>

-   :material-sitemap:{ .lg .middle } __Topology-Aware Collectives (TAC)__

    ---

    Select the allreduce algorithm from the cluster topology + the bucket
    size AGO ends up dispatching.

    [:octicons-arrow-right-24: Learn more](topology-aware-collectives.md)

-   :material-sync:{ .lg .middle } __Async Gradient Overlap (AGO)__

    ---

    Size DDP gradient buckets so the allreduce overlaps with the backward
    pass, aware of the collective TAC picked and FP8's byte-volume
    reduction.

    [:octicons-arrow-right-24: Learn more](async-gradient-overlap.md)

-   :material-numeric-8-box:{ .lg .middle } __FP8 Unification__

    ---

    `nn.Linear` → `te.Linear` with `te.fp8_autocast`, auto-gated to Ada /
    Hopper hardware so pre-SM-8.9 silently falls back to BF16.

    [:octicons-arrow-right-24: Learn more](fp8-unification.md)

</div>

## What we measured per feature

| Feature | Setup | Measured | Run ID |
|---|---|---:|---|
| **FP8** alone | 1× H100 SXM, gpt-350m, 144 layers swapped | **1.16×** speedup, **−14.3%** memory | [`fp8_1xh100_v6_full`](../reference/measured-results.md) |
| **AGO** alone | 2× RTX 3090 (PCIe), gpt-350m | within noise (cost model agreed: too small for overlap to matter) | [`ago_2gpu_rtx3090`](../reference/measured-results.md) |
| **TAC** alone | — | no isolation measurement (we did not rent multi-node fabric) | — |
| **All three** | 8× RTX 4090 (PCIe), gpt-350m | **2.51×** speedup, **−20%** memory | [`superadd_8x4090`](../reference/measured-results.md) |
| **Joint vs independent** | same | noisy on shared host; see notes | same |

For projections at scales we have not measured, the same cost model that
drives the joint planner is exposed as a binary:

```bash
gpu-aware-sim ablation --nodes 8 --gpus-per-node 8 --oversub 2 --params 1.3e9
gpu-aware-sim scaling  --max-nodes 64 --oversub 4 --params 1.3e9
```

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
