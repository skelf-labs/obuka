# Unified FP8 Precision

> **Status:** this is the design. Real FP8 compute runs only on NVIDIA Ada/Hopper via Transformer Engine; the AMD path is simulated in full precision with no speedup, and the Intel path is not implemented. Measured results: [CLAIMS.md](../CLAIMS.md).

## Goal
Deliver a vendor-agnostic FP8 execution layer with automated calibration and reliable fallbacks, providing 10–25 % throughput improvement vs BF16 while keeping accuracy drift within ≤0.1 on long runs.

## Design Principles
- **Safety-first:** FP8 activations & weights, BF16 gradients; automatic fallback to BF16 on anomalies.
- **Portability:** Single Python API works across NVIDIA Transformer Engine, AMD ROCm TE-like kernels, and Intel oneDNN Graph.
- **Observability:** Calibration artifacts, overflow counters, and comparison metrics stored per run.

## Components
1. **DType Wrapper:** `fp8(E4M3|E5M2)` tensor class storing scale metadata (global or per-channel). Provides conversion helpers (`to_fp8`, `to_bf16`) and integrates with agent-delivered policy bundles.
2. **Calibration Observers:** Pluggable observers (amax history, percentile clamp) run within training job for 200–1000 warm-up steps; agents stream aggregated stats to coordinator.
3. **Coordinator Policy Engine:** Computes per-layer scales, maintains allowlist/denylist, monitors overflow/underflow metrics, and triggers BF16 fallback directives replicated via Raft.
4. **Kernel Bridge Layer:** Adapters for vendor libraries:
   - **NVIDIA:** Transformer Engine ≥0.13 with Hopper kernels.
   - **AMD:** ROCm 6.x TE path with MI300X kernels.
   - **Intel:** oneDNN Graph FP8 primitives (Xeon/XPU).
5. **Numerics Guardrails:** Coordinator compares FP8 runs against BF16 baseline metrics, stores drift data in sled, and publishes alerts if thresholds exceeded.

## API Sketch
```python
from gpu_aware import fp8

agent = fp8.connect()  # local async-nng socket
policy_bundle = agent.request_policy(model_id="gpt-70b")
model = fp8.wrap_model(model, policy=policy_bundle.policy)
agent.start_calibration(calibration_steps=policy_bundle.calibration_steps)
```

## Configuration (Coordinator & Agent)
- `fp8.format` — `E4M3` (default) or `E5M2`.
- `fp8.calibration_steps` — warm-up sample size (200–1000, default 512).
- `fp8.scale_granularity` — `tensor` or `channel`.
- `fp8.fallback_on_overflow` — whether coordinator auto-reverts to BF16.
- `fp8.max_loss_spike` — relative change triggering fallback (default 0.08).
- `fp8.telemetry_interval_steps` — cadence for loss/overflow reporting.
- `fp8.policy_signature_required` — enforce signature check before activating policy.
- `fp8.checkpoint_precision` — ensures scales + metadata checkpointed alongside weights.

## Validation Workflow
1. Coordinator registers BF16 baseline metrics for target workload.
2. Agents start calibration observers; coordinator collects stats until `fp8.calibration_steps` reached.
3. Coordinator issues policy bundle; Python layer applies FP8 plan.
4. Agents stream loss/overflow metrics; coordinator compares vs baseline and triggers fallback if thresholds exceeded.
5. Workload marked FP8-approved once drift ≤ thresholds for consecutive evaluation windows.

## Testing
- **Unit:** Scale serialization, conversion accuracy, observer statistics.
- **Integration:** Run mini GPT (1 B, 7 B) on Hopper and MI300X, ensuring forward/backward parity.
- **Stress:** Long-run soak tests (≥72 h) capturing loss drift, overflow frequency.
- **Cross-vendor:** Validate same config across NVIDIA/AMD/Intel to confirm behavior parity.

## Tooling & Telemetry
- Prometheus/Grafana panels supplied by coordinator:
  - `fp8_overflow_events`
  - `fp8_fallback_active` (per layer)
  - `fp8_loss_delta` vs baseline
  - `fp8_throughput_tokens_per_sec`
- Calibration artifacts stored in coordinator sled (`calibration/<run_id>`), with optional export to object storage for long-term retention.

## Dependencies
- CUDA ≥12.2, Transformer Engine ≥0.13.
- ROCm ≥6.0 for MI300X kernels.
- oneDNN Graph build with FP8 enabled (Intel GPU/CPU).
- PyTorch ≥2.1 with `torch.compile` compatibility.
- Control plane runtime: async-nng, sled, openraft, ed25519 signature support.

## Risks & Mitigations
- **Kernel gaps:** Coordinator maintains capability matrix; agents auto-disable FP8 where backend support missing.
- **Numerics instability:** Conservative defaults, coordinator-enforced thresholds, automatic BF16 fallback commands.
- **Observer cost:** Limit calibration to warm-up window; coordinator reuses stored scales when resuming runs.

## Open Items
- Define policy negotiation when mixed vendor clusters require heterogeneous FP8 formats.
- Establish coordinator triggers for recalibration when data distribution shifts mid-run.
- Determine export pipeline for FP8 telemetry from sled to downstream research dashboards.
