# Implementation Plan

Twelve-week roadmap for delivering the GPU-aware stack with a Rust-based, fault-tolerant control plane. Phases are sequential but have overlapping activities; adjust dates relative to project kickoff (Week 0).

## Phase 0 — Alignment & Environment Prep (Week 0)
- **Goals:** Inventory target environments (bare metal + Kubernetes), confirm scheduler APIs, choose baseline workloads (1 B, 7 B, ≥30 B models), capture step-time/energy baselines, launch Tier 0 research experiments (see `docs/research-plan.md`).
- **Owners:** Systems/Infra (topology + scheduler integration), ML Platform (benchmark harness), Finance/Ops (cost inputs), Control Plane eng (research POCs).
- **Dependencies:** Access to Slurm REST/K8s API, Nsight/Perfetto telemetry pipeline, power monitoring, async-nng PoC harness.
- **Exit criteria:** Documented environment matrix, baseline metrics stored, architecture risks logged, Raft cluster sizing agreed (e.g., 3-node coordinator quorum), Tier 0 research success signals met or escalation path defined.

## Phase 1 — Control Plane Core (Weeks 1–3)
1. **Week 1:** Scaffold Rust workspace (`gpu-aware-coordinator`, `gpu-aware-agent`, shared crates). Integrate `tokio`, `async-nng`, `sled`, `rkyv`, and embedded Raft (e.g., `openraft`) crates; implement configuration loader.
2. **Week 2:** Build Raft-backed metadata store with sled as durable storage. Implement state machine for topology snapshots, plan catalog, and per-run manifests; derive rkyv archives for zero-copy reads.
3. **Week 3:** Stand up Raft cluster bootstrap + leader election; expose health endpoints (`/status`, `/metrics`) and gRPC/NNG admin interface for operator commands (force replan, topology dump). Close out Tier 0 research retrospectives and adjust backlog.

**Exit criteria:** Coordinator quorum survives leader failover, metadata mutations replicated across nodes, persistence validated via crash/restart tests.

## Phase 2 — Messaging, Agents, and FFI Bridge (Weeks 2–6)
1. **Weeks 2–3:** Implement async-nng messaging patterns: REQ/REP for control commands, PUB/SUB for telemetry, SURVEY for quorum checks. Define schema (rkyv enums) for planner outputs and policies.
2. **Weeks 3–4:** Build `gpu-aware-agent` that registers with coordinator, syncs plans, streams GPU/node inventory, and exposes FFI interface callable from Python (PyTorch) via NNG sockets (IPC/TCP).
3. **Weeks 4–5:** Provide Python bindings (`gpu_aware_py` module) that communicate with agent using async-nng. Implement integration adapters for TAC process group, AGO hook registration, FP8 policy injection.
4. **Week 6:** Harden agent lifecycle: reconnect logic, backoff, signature validation (ed25519) for plan blobs, watchdog heartbeats.

**Exit criteria:** Agents auto-register in both bare-metal and K8s deployments, Python bridge can request/receive plans over NNG FFI, telemetry flows to coordinator without message loss under fail/reconnect tests, Tier 1 research objectives validated or mitigation path documented.

## Phase 3 — Feature Enablement via Control Plane (Weeks 4–10)
### TAC Integration (Weeks 4–7)
- Port topology probe into agent (NVML + scheduler API), feed snapshots to coordinator.
- Coordinator runs TAC planner, stores rkyv-serialized plans in sled, replicates via Raft.
- Agents receive plan updates, program NCCL process groups through Python layer.
- Validate ≥20 % throughput uplift on ≥32 GPUs, verify replan on topology drift.

### AGO Integration (Weeks 5–9)
- Collect backward/comm profiling data via agent telemetry.
- Coordinator derives bucket configurations, dispatches via NNG.
- Agents apply AGO settings through Python hooks; watchdog monitors stream stalls.
- Demonstrate ≥15 % tokens/s gain on 8–64 GPUs with automatic fallback to sync mode.

### FP8 Integration (Weeks 6–10)
- Agents run calibration observers; deliver scale artifacts to coordinator for replication.
- Coordinator enforces policy (overflow thresholds, allowlists) and issues updates.
- Python layer switches kernels via vendor bridges; fallback triggers logged through control plane.
- Achieve ≤0.1 eval drift on long runs, ≤0.05 on short runs while delivering 10–25 % throughput uplift.

## Phase 4 — Reliability, Observability, Release (Weeks 10–12)
- Implement end-to-end regression suite (unit + integration + perf smoke) across coordinator/agent and Python bridge.
- Add telemetry aggregation (Prometheus exporters, tracing spans) and dashboards for Raft health, message lag, feature metrics.
- Package binaries (static MUSL for coordinator/agent), systemd units, K8s manifests, and CLI (`gpu-awarectl`).
- Finalize documentation, runbooks, and ROI updates; onboard design partners to preview release.
- Close Tier 2 research items (stress, topology churn, telemetry scaling) and feed outcomes into readiness review.

**Exit criteria:** Coordinator survives chaos tests (node loss, disk corruption), agents self-heal, regression suite green, documentation signed off, preview users executing integration playbooks.

## Cross-Cutting Workstreams
- **Security:** Plan blob signing, mutual authentication for agents, secrets rotation.
- **Compliance:** Audit logging for plan changes and operator commands.
- **DevEx:** Local dev harness with in-memory Raft cluster + fake agents.
- **Integration:** Ensure compatibility with both bare metal and Kubernetes (transport selection: IPC vs TCP).

## Risk Management
- **Kernel availability gaps:** Maintain capability matrix; auto-disable FP8/TAC features when backend missing.
- **Raft quorum loss:** Deploy 3–5 coordinator nodes, implement alerting for unhealthy quorum, provide manual recovery playbook.
- **Message fan-out scaling:** Benchmark async-nng transports; shard PUB/SUB topics by cluster to avoid head-of-line blocking.
- **Telemetry bloat:** Enforce sampling, bounds on payload sizes; roll summaries into sled.
- **Numerics drift:** Continuous comparison vs BF16 baselines; automatic rollback hooks.

## Reporting Cadence
- Weekly engineering sync (control plane, agents, feature teams).
- Bi-weekly steering review with ROI metrics and reliability status.
- Post-phase retrospectives feeding updates into documentation and runbooks.
