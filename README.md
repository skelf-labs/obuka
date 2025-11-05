# GPU-Aware Training Stack

A cohesive comms + precision layer that lifts large-scale training efficiency by combining topology-aware collectives, asynchronous gradient overlap, and unified FP8 execution, coordinated by a fault-tolerant Rust control plane.

## Why it matters
- +40–70 % step throughput from synergistic comm/precision optimizations.
- 25–40 % shorter wall-clock on 7 B–100 B model runs.
- 30–50 % cost reduction and 20–30 % lower energy spend on multi-week jobs.

## What’s included
- `docs/overview.md` — executive and technical summary of the stack.
- `docs/system-architecture.md` — Rust-based control plane, agents, messaging, and storage design.
- `docs/implementation-plan.md` — 12-week plan with milestones, owners, and deliverables.
- `docs/topology-aware-comms.md` — design + integration guide for TAC.
- `docs/fp8-unification.md` — cross-vendor FP8 policy, APIs, fallbacks, testing.
- `docs/async-gradient-overlap.md` — overlap engine architecture and acceptance criteria.
- `docs/economics-and-roi.md` — detailed savings model and assumptions.
- `docs/research-plan.md` — prioritized investigations and success criteria.
- `docs/infrastructure-access.md` — hardware, software, and credential requirements for development and ops.

## Getting started
1. Read `docs/overview.md` for the high-level narrative and component map.
2. Review `docs/system-architecture.md` to understand the Rust control plane, async-nng messaging, sled storage, and rkyv serialization model.
3. Align on cluster + software targets, then walk through `docs/implementation-plan.md`.
4. Use the feature deep dives to unblock engineering teams during implementation.

## Contributing
- Share target cluster specs (GPU SKU, network fabric, scheduler) before starting TAC work.
- Validate FP8 numerics on a 1–7 B reference model and log drift metrics to the shared dashboard.
- File issues against feature docs when new vendor kernels or scheduler topologies appear.

---

Questions? Drop proposed configs (model size, GPU count, baseline throughput) into an issue and we’ll return tailored ROI projections plus recommended TAC/AGO/FP8 settings.
