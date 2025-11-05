# System Architecture

Rust-based control plane and agent framework that orchestrates topology-aware collectives, async gradient overlap, and unified FP8 precision across heterogeneous training environments.

## Components
- **Coordinator Cluster (`gpu-aware-coordinator`)**
  - Runs as 3–5 node Raft quorum (embedded `openraft` over async-nng TCP).
  - Hosts state machine backed by `sled` for topology snapshots, planner outputs, calibration metadata, and run manifests.
  - Exposes admin API (HTTP/gRPC) and async-nng control endpoints for agents.
  - Handles plan generation (TAC, AGO, FP8) and policy enforcement.
- **Node Agent (`gpu-aware-agent`)**
  - Daemon deployed per training node (systemd or K8s DaemonSet).
  - Discovers local GPU/NIC topology (NVML, PCI) and training processes.
  - Communicates with coordinator via async-nng (IPC on bare metal, TCP in K8s).
  - Bridges into training jobs through FFI sockets available to Python integrations.
- **Python Integration Layer (`gpu_aware_py`)**
  - Lightweight module that connects to local agent over NNG REQ/REP.
  - Provides hooks for TAC process group configuration, AGO comm hook toggles, FP8 policy activation.
  - Requires no direct Rust binding; uses structured messages serialized with `rkyv`.

## Control Plane & Storage
- **Embedded Raft**
  - Ensures strong consistency of planner outputs and policy decisions.
  - Leader receives commands (e.g., `SubmitTopology`, `RequestPlan`), replicates log entries via async-nng transport.
  - Automatic leader election; snapshotting to `sled` to prune log growth.
- **State Machine**
  - Namespaces: `topologies/`, `plans/tac/`, `plans/ago/`, `plans/fp8/`, `calibration/`, `runs/`.
  - Entries stored as `rkyv` archives for zero-copy deserialization by agents.
  - Versioned envelopes with semantic hashes for change detection.
- **Persistence**
  - `sled` configured with write-ahead logging and periodic flushes.
  - Crash safety validated with chaos tests (kill leader, restart follower).
  - Optional replication to object storage for audit retention.

## Messaging Patterns (async-nng)
- **REQ/REP:** Python layer ↔ agent (`GetPlan`, `SubmitMetrics`).
- **PUB/SUB:** Coordinator → agents for plan updates, policy changes.
- **SURVEY:** Coordinator cluster health checks and quorum liveness detection.
- **BUS:** Agent-to-agent communication for local coordination (optional).
- Payloads encoded with `rkyv`; fallback JSON serialization behind debug flag for tooling.

## Data Flow
1. **Topology ingestion:** Agent gathers NVML + scheduler data → sends to coordinator (REQ/REP). Coordinator validates, stores snapshot, triggers planner.
2. **Plan generation:** Coordinator leader runs TAC/AGO/FP8 planners → writes to sled via Raft log → publishes plan version over PUB/SUB.
3. **Plan consumption:** Agent receives new plan, verifies signature, caches in-memory, exposes via FFI to training job.
4. **Telemetry & Feedback:** Agent streams metrics (throughput, overlap ratio, FP8 anomalies) via PUB/SUB or batched REQ/REP; coordinator stores summaries and raises alerts if policy thresholds breached.
5. **Fallback:** On anomaly, coordinator issues rollback command, agents revert to last known-good plan or baseline settings.

## Integration with Existing Runs
1. **Pre-flight:** Training launcher ensures agent is running on node; environment variables (`GPU_AWARE_AGENT_URI`) injected.
2. **Runtime init:** Python training script imports `gpu_aware_py`, requests session token from agent, fetches current plan bundle (TAC rings, AGO buckets, FP8 policy).
3. **Activation:** Integration layer applies TAC process group, attaches AGO comm hook, enables FP8 module based on plan payload.
4. **Heartbeat:** During training, Python layer periodically pushes stats and listens for plan updates (e.g., replan due to topology drift).
5. **Shutdown:** On job completion, Python sends `EndSession`, agent cleans cached state; coordinator marks run manifest complete.

## Deployment Modes
- **Bare Metal / Slurm**
  - Coordinator quorum on dedicated management nodes (static TCP addresses).
  - Agents run as systemd service (`gpu-aware-agent.service`); use NNG IPC for intra-node Python communication.
  - Scheduler hook (Slurm prolog) injects topology metadata into agent.
- **Kubernetes**
  - Coordinator runs as StatefulSet with persistent volumes.
  - Agents deployed as DaemonSet; use NNG TCP over cluster network.
  - Training pods sidecar container runs agent or connect via shared socket.

## Fault Tolerance & Recovery
- Raft ensures linearizable updates; follower promotion on leader loss within seconds.
- Agents maintain last good plan on disk; on coordinator outage they continue operating under cached settings.
- Heartbeat timeouts trigger automatic plan rollback to baseline (synchronous comms/BF16) to prevent instability.
- Coordinator exposes `/healthz` for liveness; integrates with alerting (PagerDuty).
- Snapshot & restore tooling for recovering from disk corruption or operator errors.

## Security Considerations
- Mutual authentication between agent and coordinator using mTLS (Rustls).
- Plan/signature envelope: ed25519 signature verified before applying updates.
- RBAC for admin API (force replan, manual overrides).
- Audit logs stored in sled and optionally exported to SIEM.

## Observability
- `tracing` instrumentation emits spans for Raft elections, plan generation, agent events.
- Prometheus metrics: `raft_leader`, `plan_version`, `agent_heartbeat_latency`, `ffi_request_duration`.
- Coordinated dashboards summarizing throughput gains, fallback events, and energy savings.

## Open Questions
- Requirements for multi-tenant clusters where agents share nodes across teams.
- Need for hierarchical coordination (regional coordinators federated to global layer).
- Strategy for long-term storage of calibration artifacts (object store vs sled snapshots).
