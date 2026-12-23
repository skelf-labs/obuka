# Overview

This repo packages a GPU-aware training stack that boosts throughput and lowers cost for large-scale model training by combining three complementary interventions, orchestrated by a Rust-based control plane:

1. **Topology-Aware Collectives (TAC)** — align communication patterns with real cluster topology to eliminate cross-switch hot spots.
2. **Async Gradient Overlap (AGO)** — overlap reduce-scatter / all-gather with backprop and optimizer steps to keep GPUs busy.
3. **Unified FP8 Precision** — one FP8 policy with calibration, fallbacks, and numerics guardrails. Real FP8 compute runs only on NVIDIA Ada/Hopper (Transformer Engine) today; the AMD path is simulated in full precision with no speedup, and there is no Intel path yet.

Together these components were designed to target **1.4×–1.7× step throughput**, **25–40 % shorter wall-clock**, and **30–50 % training cost savings** on 32+ GPU clusters running 7 B–100 B parameter models. These are design targets, not measurements: nothing has been run at that scale. For what has been measured (single runs on one to eight GPUs), see [CLAIMS.md](../CLAIMS.md).

## Objectives
- Deliver drop-in modules for PyTorch 2.x stacks (DDP/FSDP, DeepSpeed ZeRO, Megatron) without bespoke codegen.
- Provide a topology service and planner that adapts to dynamic scheduler layouts (Slurm/Kubernetes) via a resilient Rust control plane.
- Ship FP8 support that is safe-by-default with automated calibration and BF16 fallback.
- Supply dashboards and acceptance tests proving numerics parity and performance gains.
- Maintain a fault-tolerant coordinator using embedded Raft consensus with async-nng messaging, sled storage, and zero-copy rkyv serialization.

## Deliverables
- Feature implementations (TAC, AGO, FP8) with documented APIs, configs, and integration guides.
- Rust coordinator + agent binaries with async-nng FFI integration to training frameworks.
- A 12-week implementation plan defining milestones, owners, and success criteria.
- ROI tooling with baseline assumptions so teams can quantify impact before rollout.
- Risk register and mitigations for vendor kernel gaps, topology churn, and multi-stream deadlocks.

## Stakeholders
- **Systems/Infra**: networking and cluster admins providing topology inventory and scheduler hooks.
- **ML Platform**: engineers integrating the stack into training pipelines (PyTorch, DeepSpeed, Megatron).
- **Applied ML**: teams validating numerics, convergence, and downstream eval metrics.
- **Finance/Ops**: consumers of ROI outputs to forecast GPU spend reduction.

## Document Map

### Design & Architecture
- `docs/system-architecture.md` — unified control plane, agents, messaging, storage, and FFI interfaces.
- `docs/implementation-plan.md` — roadmap and governance.
- `docs/research-plan.md` — validation priorities, experiments, and decision checkpoints.

### Feature Documentation
- `docs/topology-aware-comms.md` — TAC design & ops considerations.
- `docs/async-gradient-overlap.md` — overlap engine architecture.
- `docs/fp8-unification.md` — FP8 policy, APIs, and testing.
- `docs/economics-and-roi.md` — economic model and measurement methodology.

### Operations & Deployment
- `docs/deployment.md` — deploying coordinator and agents in production.
- `docs/configuration.md` — configuration reference for all components.
- `docs/security.md` — authentication, encryption, and security hardening.
- `docs/api-reference.md` — HTTP API and NNG protocol reference.
- `docs/troubleshooting.md` — common issues and debugging guide.

### Development
- `docs/testing.md` — integration tests, E2E tests, and test utilities.
- `docs/infrastructure-access.md` — required environments, permissions, and tooling.

Use this overview as a landing page, then dive into feature-specific docs for implementation detail.
