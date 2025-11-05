# Topology-Aware Collectives (TAC)

## Goal
Exploit real cluster topology (NVLink/NVSwitch, PCIe root complexes, InfiniBand fabrics) to minimize cross-switch hops and balance bandwidth during collective operations, yielding 15–35 % throughput gains on >32 GPU jobs.

## Architecture
- **Topology ingestion:** Node agents collect GPU/NIC mapping via NVML, NCCL `TopoGetSystem`, and scheduler metadata (Slurm topology or K8s node labels), then stream snapshots to the coordinator over async-nng REQ/REP.
- **Planner:** Coordinator consumes snapshots from sled (replicated by Raft) and emits per-collective plans (rings, trees, hierarchical patterns). Optimizes for:
  - NVLink/NVSwitch intra-node rings first.
  - Balanced inter-node rings minimizing oversubscribed switches.
  - Redundant paths for failure fallback.
- **Plan distribution:** Coordinator stores plan archives (rkyv) in sled and broadcasts plan hashes + signatures to agents via async-nng PUB/SUB.
- **Execution shim:** Agents expose plan bundles to training jobs through the Python FFI layer, which configures NCCL process groups accordingly.
- **Monitoring:** Agents stream Perfetto/Nsight counters back to coordinator; telemetry stored alongside plan versions.

## Integration Flow
1. Agent starts → gathers local topology → submits snapshot to coordinator.
2. Coordinator planner generates TAC plan, stores it (Raft + sled), and publishes plan version over PUB/SUB.
3. Training job connects to local agent via Python FFI, requests current TAC plan, and swaps the NCCL process group before the first collective.
4. Agents poll for updates; on topology change or invalid plan, coordinator issues new plan or fallback command which Python layer applies immediately.

## Configuration (Coordinator & Agent)
- `tac.topology_refresh_sec` — agent cadence for topology re-check (default 900 s).
- `tac.bandwidth_skew_pct` — threshold triggering replan (default 15 %).
- `tac.fallback_mode` — `auto` (revert to vendor default), `retry`, or `abort`.
- `tac.plan_signature_required` — enforce signature verification before applying plan.
- `tac.telemetry_sample_rate` — percentage of collectives emitting detailed metrics.

## Dependencies
- **Software:** NCCL ≥2.17, CUDA ≥12.2, NVML bindings, scheduler API access (Slurm REST, K8s), async-nng, sled, openraft.
- **Hardware:** NVLink/NVSwitch topologies benefit most; 400 Gb/s InfiniBand or 800 Gb/s RoCE for inter-node.
- **Storage:** Plan metadata persisted in coordinator sled (~100 KB per plan); agents cache last good plan locally.

## Testing
- **Unit:** Synthetic topologies verifying planner output (balanced ring segments, fallback ordering).
- **Integration:** 8/32/64 GPU clusters, failure injection (disable NIC, drop link).
- **Perf:** Compare step time baseline vs TAC across representative workloads (7 B, 30 B, 70 B models).
- **Regression:** CI job verifying planner compatibility when scheduler or CUDA versions change.

## Metrics & Logging
- `collective_latency_ms` (p50/p90/p99).
- `link_utilization` per fabric port.
- `topology_replans` count.
- `fallback_events` with reason codes.
- `throughput_tokens_per_sec` sliced by topology hash.

## Operational Runbook
- On topology mismatch alerts, inspect coordinator logs for stale snapshots and verify scheduler inventory (Slurm `scontrol show hostnames`, K8s labels).
- On sustained retries, inspect IB fabric counters and review plan hash consistency across agents.
- For new clusters, use `gpu-awarectl tac validate --topology <node>` to dry-run planner without enabling the plan.

## Open Questions
- Who owns the authoritative inventory for hybrid clusters (mixed GPU SKUs)?
- Do we need multi-tier caching for multi-tenant environments with frequent preemption?
- How do we expose TAC plan versions to downstream observability tooling? (e.g., tag Prometheus metrics with plan hash)
