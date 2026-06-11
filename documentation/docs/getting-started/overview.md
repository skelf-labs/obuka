# Overview

obuka co-tunes three knobs that are normally tuned in isolation in
distributed training. A Rust control plane plans them jointly, and a Python
SDK applies the plan through standard PyTorch hooks. No model code changes.

## What it co-tunes

### 1. Topology-Aware Collectives (TAC)

Selects the all-reduce algorithm — flat ring, hierarchical, or tree — given
the cluster's physical topology and the per-bucket message size that AGO
ends up dispatching. Pre-`init_process_group`, the SDK writes
`NCCL_ALGO` + `NCCL_PROTO` + transport hints from the plan.

- **What's measured**: TAC is a no-op on single-node 8-GPU boxes (one ring,
  no hierarchy), so we have no direct measurement of TAC in isolation.
- **What the cost model projects**: At 64 GPUs / 2× oversubscribed fabric,
  switching from a flat ring to a hierarchical collective on a
  `gpt-1.3b`-class workload predicts a ~2.77× speedup over baseline. Run
  `gpu-aware-sim ablation --nodes 8 --gpus-per-node 8 --oversub 2` to
  reproduce.

### 2. Async Gradient Overlap (AGO)

Sizes DDP's gradient buckets so all-reduce overlaps with the backward pass.
The SDK passes `bucket_cap_mb` to `DistributedDataParallel(…)` from the plan
and registers an overlap comm-hook.

- **What's measured**: Null effect on 2×RTX 3090 PCIe with `gpt-350m` —
  baseline 1.460 s/step vs +AGO 1.466 s/step (run
  [`ago_2gpu_rtx3090`](../reference/measured-results.md)). The cost model
  correctly predicted this: at 2-GPU PCIe scale the NCCL default already
  overlaps well, and the bucket-size lever has no room to act. AGO's benefit
  surfaces when the cluster's bandwidth-delay product makes per-bucket
  overlap profitable.
- **What the cost model projects**: ~1.17× on a 64-GPU oversubscribed
  cluster as a single feature.

### 3. Unified FP8 Precision

Replaces `nn.Linear` modules with `te.Linear` (Transformer Engine) and runs
forward / backward under `te.fp8_autocast`. Auto-gated to SM ≥ 8.9
(Ada / Hopper) — pre-Ada hardware cleanly skips and the model is returned
unmodified with `model._obuka_fp8_skip_reason` set, so a downstream training
script can tell what happened.

- **What's measured**: 1.16× speedup with 14.3% peak-memory reduction on
  1×H100 SXM, all 144 `nn.Linear` modules in the model swapped (run
  [`fp8_1xh100_v6_full`](../reference/measured-results.md)). Memory drops
  from 16.88 GB to 14.46 GB.
- **What the cost model projects under different coverage assumptions**:
  partial coverage (MLP only, 72 layers) gives 1.10× measured; full coverage
  (incl. Q/K/V projections, 144 layers) gives 1.16× measured. The simulator's
  optimistic 1.62× assumes 100% of GEMMs are FP8 — in practice the attention
  *math* (SDPA softmax + Q·K^T + A·V) remains BF16 even when the projection
  Linears are swapped.

## Measured anchor points

| Hardware | Model | Arm | Step (ms) | Speedup | Run ID |
|---|---|---|---:|---:|---|
| 1× H100 SXM | gpt-350m | baseline | 173.0 | 1.00× | [`fp8_1xh100_v6_full`](../reference/measured-results.md) |
| 1× H100 SXM | gpt-350m | +FP8 (144 layers) | 149.5 | **1.16×** | same |
| 8× RTX 4090 (PCIe) | gpt-350m | baseline | 753.0 | 1.00× | [`superadd_8x4090`](../reference/measured-results.md) |
| 8× RTX 4090 (PCIe) | gpt-350m | +TAC +AGO +FP8 | 300.0 | **2.51×** | same |
| 2× RTX 3090 (PCIe) | gpt-350m | baseline / +AGO | 1\,460 / 1\,466 | 1.00× | [`ago_2gpu_rtx3090`](../reference/measured-results.md) |
| 1× A100 SXM4 | gpt-350m | baseline | 328.3 | 0.53× of H100 | [`calibration_baseline`](../reference/measured-results.md) |
| 1× RTX 4090 | gpt-350m | baseline | 443.6 | 0.39× of H100 | same |
| 1× RTX A6000 | gpt-350m | baseline | 780.0 | 0.22× of H100 | same |

## Cost-model projection (not measured)

For a 64-GPU cluster with 2× InfiniBand oversubscription running a
1.3B-parameter GPT, the joint planner projects:

- baseline → **6.72× speedup** with all three features co-designed
- compared to **6.26×** when the three are tuned independently (the
  "production bolt-together" baseline)
- super-additivity margin = **+7.3%** at this scale, growing with oversub

This is a closed-form cost-model output, not a measurement; we have not
rented infrastructure at that scale. Reproduce with:

```bash
gpu-aware-sim ablation --nodes 8 --gpus-per-node 8 --oversub 2 --params 1.3e9
gpu-aware-sim scaling  --max-nodes 64 --oversub 4 --params 1.3e9
```

The same cost model code path produces these numbers and drives the joint
planner — they cannot drift apart (see
`crates/costmodel/src/lib.rs`).

## Objectives

- **Drop-in modules**: Works with PyTorch 2.x stacks (DDP/FSDP, DeepSpeed ZeRO, Megatron) without bespoke codegen
- **Adaptive planning**: Topology service adapts to dynamic scheduler layouts (Slurm/Kubernetes)
- **Safe defaults**: FP8 with automated calibration and BF16 fallback
- **Observable**: Dashboards and acceptance tests proving numerics parity and performance gains
- **Fault-tolerant**: Embedded Raft consensus with async-nng messaging and sled storage

## Deliverables

1. **Feature implementations** (TAC, AGO, FP8) with documented APIs, configs, and integration guides
2. **Rust coordinator + agent binaries** with async-nng FFI integration to training frameworks
3. **Python SDK** for seamless integration with existing training code
4. **ROI tooling** with baseline assumptions so teams can quantify impact before rollout
5. **Monitoring dashboards** for real-time visibility into optimization effectiveness

## Stakeholders

| Team | Role |
|------|------|
| **Systems/Infra** | Networking and cluster admins providing topology inventory and scheduler hooks |
| **ML Platform** | Engineers integrating the stack into training pipelines |
| **Applied ML** | Teams validating numerics, convergence, and downstream eval metrics |
| **Finance/Ops** | Consumers of ROI outputs to forecast GPU spend reduction |

## Architecture Diagram

```
                    ┌──────────────────────────────────────────┐
                    │           Coordinator Cluster            │
                    │  ┌─────────┐ ┌─────────┐ ┌─────────┐    │
                    │  │ Node 1  │ │ Node 2  │ │ Node 3  │    │
                    │  │(Leader) │ │(Follower)│ │(Follower)│   │
                    │  └────┬────┘ └────┬────┘ └────┬────┘    │
                    │       └─────Raft Consensus─────┘         │
                    └──────────────────┬───────────────────────┘
                                       │
              ┌────────────────────────┼────────────────────────┐
              │                        │                        │
              ▼                        ▼                        ▼
    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
    │     Agent 1     │    │     Agent 2     │    │     Agent 3     │
    │   (GPU Node)    │    │   (GPU Node)    │    │   (GPU Node)    │
    └────────┬────────┘    └────────┬────────┘    └────────┬────────┘
             │                      │                      │
             ▼                      ▼                      ▼
    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
    │  Training Job   │    │  Training Job   │    │  Training Job   │
    │  (Python SDK)   │    │  (Python SDK)   │    │  (Python SDK)   │
    └─────────────────┘    └─────────────────┘    └─────────────────┘
```

## Control Flow

1. **Discovery**: Agents discover local GPU topology (NVML, NCCL TopoGetSystem)
2. **Reporting**: Agents submit topology snapshots to coordinator via NNG
3. **Planning**: Coordinator generates TAC, AGO, and FP8 plans
4. **Distribution**: Plans broadcast to agents via PUB/SUB
5. **Execution**: Training jobs request plans via IPC and apply optimizations
6. **Monitoring**: Agents stream telemetry back to coordinator

## Next Steps

- [Quickstart](quickstart.md): Get running in 5 minutes
- [Features](../features/index.md): Deep dive into each component
- [Configuration](../operations/configuration.md): Tune for your environment
