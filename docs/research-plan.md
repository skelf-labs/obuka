# Research & Validation Plan

> **Program (2026):** obuka is being developed toward an **MLSys 2027** submission on the
> **cross-aware co-design** of TAC + AGO + FP8 (they compose super-additively). Full plan:
> `~/.claude/plans/binary-growing-thompson.md`.
>
> **Built and verified on CPU (pre-vast.ai):**
> - `crates/costmodel` — shared analytical step-time model (6 tests; encodes the FP8↔bucket↔topology
>   couplings; joint-vs-independent strictness asserted).
> - `crates/sim` — sweep simulator producing the predicted ablation + scaling numbers
>   (e.g. 64-GPU/2× oversub: singles TAC 2.77× / AGO 1.17× / FP8 1.89× → all-independent 6.26×,
>   **all-joint 6.72×**). Projections in [`receipts/sim-projection/`](../receipts/sim-projection/).
> - `crates/coordinator/src/planner/joint.rs` — `JointPlanner` co-tunes the AGO bucket via the cost
>   model; wired into `state.rs:trigger_replan`; end-to-end + ablation test in `state.rs`.
> - Per-feature `enabled` flags in `crates/common/src/config.rs` (ablation knobs).
> - Python SDK made functional (GPU-validation pending): FP8 now swaps `nn.Linear`→`te.Linear` + adds
>   `fp8_autocast` (`python/gpu_aware/fp8.py`); TAC emits NCCL env via `nccl_env_from_plan`
>   (`tac.py`); AGO no longer reverts to sync on empty buckets + `bucket_cap_mb_from_config`
>   (`ago.py`). Pure helpers covered by `python/tests/test_phase1_helpers.py`.
> - `bench/` — vast.ai + Hetzner harness (dry-run verified end-to-end, budget cap + reaper).
>
> **Remaining (needs vast.ai GPUs):** validate the simulator against real ≤8-GPU runs; measure the
> real per-feature + joint gains; FP8 loss-curve parity. Then the scaling figures come from the
> validated simulator. See Tiers below for lower-level validation items.

---

Prioritized investigations to de-risk the Rust-based control plane and the three optimization features. Focus on quick, high-impact experiments that confirm core abstractions before heavy implementation.

## Tier 0 — Immediate Prototypes (Weeks 0–2)
| Topic | Objective | Activity | Owner | Success Signal |
| --- | --- | --- | --- | --- |
| `async-nng` transport | Verify latency/throughput and backpressure behavior | Microbench agents issuing 1 k–10 k msg/s over IPC vs TCP; measure p99 latency and loss under load | Control plane eng | Latency <1 ms IPC, <3 ms TCP at 10 k msg/s, zero drops |
| Embedded Raft + sled | Confirm snapshot/restore & crash recovery | Stand up 3-node `openraft` cluster using sled; inject crash/fault scenarios | Control plane eng | Rejoins within 5 s, data intact post-restart |
| Python FFI bridge | Validate NNG REQ/REP overhead inside training loop | Prototype `gpu_aware_py` calling Rust agent stub; run synthetic gradient hook 1 k times/step | Integration eng | <50 µs overhead per call, no GIL stalls |

## Tier 1 — Feature Validation (Weeks 2–5)
| Topic | Objective | Activity | Owner | Success Signal |
| --- | --- | --- | --- | --- |
| TAC topology discovery | Ensure accurate GPU/NIC mapping on mixed hardware | Test agent probe on dual-socket H100 + H800 nodes, cross-check with NCCL topo dumps | TAC eng | 100 % match with vendor tools, detection under virtualization |
| AGO autotuning | Compare static vs adaptive bucket heuristics | Run 7 B/30 B workloads with scripted vs profiler-driven bucket plans | AGO eng | Adaptive plan ≥5 % throughput gain over static baseline |
| FP8 kernel parity | Confirm availability/functionality across vendors | Build minimal attention/MLP tests on Hopper, MI300X, Intel XPU | FP8 eng | All kernels execute with correct outputs; document gaps |
| Security bootstrap | Define mTLS bootstrapping + key rotation | PoC cert issuance via SPIRE/HashiCorp or custom CA; integrate with agent start | Platform sec | Automated cert renewals, mutual auth handshake success |

## Tier 2 — Stress & Integration (Weeks 4–8)
- **Coordinator failover soak:** Run long-lived workload with induced leader churn every 30 min; verify zero plan loss and agent continuity.
- **Topology churn simulation:** Use K8s preemption or Slurm drain to force node changes; measure replan latency and impact on step time.
- **Telemetry scaling:** Push synthetic metrics from 500 agents to test PUB/SUB fan-out, adjust sampling or batching strategies.
- **Numerics drift detection:** Execute FP8-enabled run while injecting distribution shift; validate loss spike alerts and automatic fallback.

## Research Outcomes
- Update capability matrix for vendor kernels and scheduler integrations.
- Confirm abstractions (plan envelope, agent FFI, telemetry pipelines) before coding feature-complete implementations.
- Document gaps requiring roadmap adjustments (e.g., fallback to gRPC if async-nng performance insufficient).

## Decision Checkpoints
- **End of Week 2:** Go/no-go on async-nng + Raft stack; fallback plan is tonic/gRPC + etcd.
- **End of Week 5:** Lock AGO autotuning strategy, confirm FP8 vendor coverage, finalize security model.
- **End of Week 8:** Sign off on reliability posture (failover, telemetry) before entering full feature integration.
