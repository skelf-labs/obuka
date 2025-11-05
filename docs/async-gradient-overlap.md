# Async Gradient Overlap (AGO)

## Goal
Increase utilization by overlapping gradient communication with backward compute and optimizer steps, targeting 10–30 % tokens/sec gains on 8–64 GPU clusters.

## Architecture
- **Warm-up telemetry:** Agents collect per-layer gradient sizes, backward durations, and transport latency during warm-up steps; metrics stream to the coordinator over async-nng.
- **Coordinator autotuner:** Aggregates telemetry, computes bucket schedules (ordering, bucket size, stream priority), and persists `AGOPlan` archives (rkyv) in sled under Raft consensus.
- **Plan distribution:** Coordinator publishes plan version + signature via PUB/SUB; agents verify, cache, and expose plan bundles to training jobs.
- **Runtime execution:** Python integration requests current plan from agent, installs custom comm hooks to launch eager reduce-scatter and deferred all-gather on dedicated CUDA streams as dictated by plan metadata.
- **Shard-aware optimizer coordination:** Agents align ZeRO-style optimizer configs with plan directives to keep gradients sharded.
- **Pipeline/sequence parallel awareness:** Plans include reserved bandwidth hints to prevent starvation of pipeline comm lanes.

## Integration Targets
- **PyTorch DDP/FSDP:** Hooks registered through agent-supplied Python module.
- **DeepSpeed ZeRO-2/3:** Agent issues optimizer partition updates matching AGO plan.
- **Megatron-LM:** Plan metadata identifies tensor/sequence parallel groups for synchronized overlap.

## Configuration (Coordinator & Agent)
- `ago.bucket_cap_mb` — max bucket size (default 25 MB).
- `ago.autotune_warmup_steps` — telemetry sampling duration (default 512).
- `ago.stream_priority.rs` / `ago.stream_priority.ag` — CUDA stream priorities.
- `ago.optimizer_mode` — `sharded` (default) or `replicated`.
- `ago.pipeline_reserve_bw_pct` — reserved link bandwidth for pipeline comms.
- `ago.watchdog_timeout_ms` — stream stall threshold.
- `ago.telemetry_interval_steps` — frequency of feedback reports.

## Workflow
1. Warm-up: Python hooks send metrics → agent → coordinator.
2. Coordinator autotuner emits AGO plan; Raft replicates and PUB/SUB broadcasts plan hash.
3. Training job applies plan; agents monitor queue depth/latency and report telemetry.
4. Coordinator adjusts plan when thresholds breach; incremental updates pushed to agents.
5. Watchdog detects stalled streams; coordinator commands fallback to synchronous mode or last-known-good plan.

## Testing
- **Unit:** Plan schema serialization/deserialization, bucket sequencing, optimizer-shard alignment.
- **Integration:** 8/16/64 GPU runs validating coordinator → agent plan propagation, gradient parity, and fallback behavior.
- **Stress:** Inject comm delays, drop agent connections, and trigger coordinator failover to confirm watchdog + cached plan recovery.
- **Performance:** Compare coordinator autotuner vs static template buckets across 7 B and 30 B models.

## Telemetry
- `ago_tokens_per_sec`
- `ago_rs_latency_ms` / `ago_ag_latency_ms`
- `ago_overlap_ratio`
- `ago_watchdog_triggers`
- `ago_bucket_resizes`
- `ago_plan_version` (Raft log index + hash)

## Compatibility Notes
- Ensure checkpoint saving aligns with sharded optimizer state; coordinator tags plan with metadata so agents know when to gather state for checkpoints.
- Mixed precision (AMP) supported by keeping FP16/BF16 master grads per shard; agents coordinate gradient scaler state.
- Works alongside TAC by reusing TAC process group supplied via the same agent interface.

## Risk Mitigation
- **Deadlocks:** Coordinator enforces event ordering constraints within plan; watchdog fallback reverts to synchronous execution.
- **Scheduler conflicts:** Pipeline bandwidth reservations baked into plan metadata; agents enforce limits.
- **Memory pressure:** Bucket cap and staged buffer directives supplied centrally; agents refuse plans exceeding local limits.

## Open Questions
- Should the coordinator expose override hooks for manual bucket templates when autotuning fails?
- How do we incorporate vendor-provided async overlap libraries (e.g., NCCL Net Async) into the plan abstraction?
- What retention policy should apply to high-frequency telemetry stored in sled vs external observability stacks?
