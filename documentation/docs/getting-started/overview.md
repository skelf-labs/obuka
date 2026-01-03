# Overview

The GPU-Aware Training Stack boosts throughput and lowers cost for large-scale model training by combining three complementary interventions, orchestrated by a Rust-based control plane.

## Core Components

### 1. Topology-Aware Collectives (TAC)

Aligns communication patterns with real cluster topology to eliminate cross-switch hot spots.

- **Problem**: Default collective algorithms ignore physical network structure
- **Solution**: Discover GPU/NIC topology, generate optimized rings and trees
- **Impact**: 15-35% throughput gains on 32+ GPU jobs

### 2. Async Gradient Overlap (AGO)

Overlaps reduce-scatter/all-gather with backprop and optimizer steps to keep GPUs busy.

- **Problem**: Communication blocks compute, leaving GPUs idle
- **Solution**: Schedule gradients in optimized buckets on separate CUDA streams
- **Impact**: 10-30% throughput improvement

### 3. Unified FP8 Precision

Standardizes safe FP8 usage across vendors with calibration, fallbacks, and numerics guardrails.

- **Problem**: FP8 support varies across vendors with no unified approach
- **Solution**: Single API with automated calibration and BF16 fallback
- **Impact**: 10-25% throughput gain vs BF16

## Performance Targets

| Metric | Target | Conditions |
|--------|--------|------------|
| Step throughput | +40-70% | Combined TAC + AGO + FP8 |
| Wall-clock time | -25-40% | 7B-100B parameter models |
| Training cost | -30-50% | 32+ GPU clusters |
| Energy reduction | -20-30% | Multi-week jobs |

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
