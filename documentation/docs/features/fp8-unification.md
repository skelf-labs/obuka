# FP8 Unification

FP8 execution layer with automated calibration and reliable fallbacks.

!!! note "Vendor support today"
    Real FP8 compute runs only on NVIDIA Ada/Hopper through Transformer
    Engine. The AMD path is simulated in full precision and gives no speedup,
    and there is no Intel path yet. Cross-vendor portability below is a design
    goal, not a shipped capability.

## Overview

**Goal**: Replace `nn.Linear` modules with `te.Linear` (Transformer Engine)
and run forward / backward under `te.fp8_autocast`. Auto-gated to SM ≥ 8.9
(Ada / Hopper) — pre-Ada hardware silently falls back to BF16 with
`model._obuka_fp8_skip_reason` set, instead of crashing mid-step.

**What we measured (1× H100 SXM, gpt-350m, NGC `pytorch:24.07-py3` image):**

| Coverage | Layers swapped | Step time | Speedup | Peak mem | Run ID |
|---|---:|---:|---:|---:|---|
| MLP only | 72 | 176.4 ms | **1.10×** | −13.3% | [`fp8_1xh100_v5`](../reference/measured-results.md) |
| MLP + Q/K/V projections | 144 | 149.5 ms | **1.16×** | −14.3% | [`fp8_1xh100_v6_full`](../reference/measured-results.md) |

The increment from partial-coverage to full-coverage (1.10× → 1.16×)
validates the cost model's *structural* prediction that FP8 speedup scales
with covered fraction. The absolute multiplier sits below the model's
theoretical 1.62× because (a) FlashAttention math (Q·K^T, softmax, A·V)
remains BF16 even when projections are swapped, and (b) per-tensor amax
tracking and delayed scaling add overhead. Both effects are quantified in
[`fp8_1xh100_v6_full.json`](../reference/measured-results.md).

### The Problem

FP8 support varies wildly across vendors:

- NVIDIA: Transformer Engine with H100/H200
- AMD: ROCm TE-like kernels for MI300X
- Intel: oneDNN Graph for Gaudi/XPU

Each has different APIs, calibration requirements, and edge cases.

### The Solution

A single Python API with:

- Automated calibration observers
- Coordinator-managed scaling policies
- Automatic BF16 fallback on anomalies
- Cross-vendor portability (design goal; NVIDIA only today)

## Design Principles

| Principle | Implementation |
|-----------|----------------|
| **Safety-first** | FP8 activations & weights, BF16 gradients; auto-fallback |
| **Portability** | Single API designed for NVIDIA, AMD, Intel (only NVIDIA runs real FP8 today) |
| **Observability** | Calibration artifacts, overflow counters, comparison metrics |

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Coordinator                           │
│  ┌─────────────────┐    ┌─────────────────────────────────┐ │
│  │ Calibration DB  │    │       FP8 Policy Engine         │ │
│  │  (sled+Raft)    │◀──▶│  • Per-layer scale computation │ │
│  └────────┬────────┘    │  • Allow/deny list management  │ │
│           │             │  • Overflow monitoring         │ │
│           │             │  • BF16 fallback triggers      │ │
│           │             └─────────────────────────────────┘ │
└───────────┼─────────────────────────────────────────────────┘
            │
     ┌──────┴──────┐
     │  Calibration│
     │  Telemetry  │
     └──────┬──────┘
            │
    ┌───────┼───────┐
    ▼       ▼       ▼
┌───────┐┌───────┐┌───────┐
│Agent 1││Agent 2││Agent 3│
│       ││       ││       │
│Kernel ││Kernel ││Kernel │
│Bridge ││Bridge ││Bridge │
└───────┘└───────┘└───────┘
    │        │        │
    ▼        ▼        ▼
  NVIDIA   AMD     Intel
   TE     ROCm    oneDNN
```

## Components

### 1. DType Wrapper

```python
from gpu_aware.fp8 import FP8Tensor

# Create FP8 tensor with scale metadata
x_fp8 = FP8Tensor(x, format="E4M3", scale=1.0)

# Convert back to BF16
x_bf16 = x_fp8.to_bf16()
```

### 2. Calibration Observers

```python
from gpu_aware.fp8 import CalibrationObserver

# Pluggable observers
observer = CalibrationObserver(
    method="amax_history",  # or "percentile_clamp"
    history_len=1000,
)
```

### 3. Kernel Bridge Layer

Automatic vendor detection and adaptation:

| Vendor | Hardware | Kernel Library |
|--------|----------|----------------|
| NVIDIA | H100, H200 | Transformer Engine >= 0.13 |
| AMD | MI300X | ROCm 6.x TE path |
| Intel | Gaudi 2, XPU | oneDNN Graph |

## Configuration

### Coordinator Settings

```toml
[fp8]
enabled = true

# FP8 format: "E4M3" (default) or "E5M2"
format = "E4M3"

# Calibration warm-up steps
calibration_steps = 512

# Scale granularity: "tensor" or "channel"
scale_granularity = "tensor"

# Auto-revert to BF16 on overflow
fallback_on_overflow = true

# Loss spike threshold triggering fallback (relative)
max_loss_spike = 0.08

# Telemetry reporting frequency
telemetry_interval_steps = 100

# Require signature verification
policy_signature_required = true

# Save FP8 scales with checkpoints
checkpoint_precision = true
```

## Usage

### Basic Usage

```python
from gpu_aware.fp8 import Fp8Wrapper

# Connect to agent and get policy
wrapper = Fp8Wrapper.from_agent(model_id="llama-70b")

# Wrap model with FP8
model = wrapper.wrap(model)

# Start calibration (first N steps)
wrapper.start_calibration()

# Training loop
for step, batch in enumerate(dataloader):
    output = model(batch)
    loss = criterion(output, targets)
    loss.backward()
    optimizer.step()

    # End calibration after warm-up
    if step == wrapper.calibration_steps:
        wrapper.end_calibration()
```

### Manual Control

```python
from gpu_aware.fp8 import Fp8Config, Fp8Wrapper

# Custom configuration
config = Fp8Config(
    format="E4M3",
    scale_granularity="channel",
    fallback_layers=["lm_head"],  # Keep these in BF16
)

wrapper = Fp8Wrapper(config)
model = wrapper.wrap(model)
```

### With Transformer Engine (NVIDIA)

```python
import transformer_engine.pytorch as te
from gpu_aware.fp8 import Fp8Policy

# Get policy from coordinator
policy = Fp8Policy.from_agent()

# Use with Transformer Engine
with te.fp8_autocast(enabled=True, fp8_recipe=policy.to_te_recipe()):
    output = model(input)
```

## Validation Workflow

```mermaid
sequenceDiagram
    participant Job as Training Job
    participant Agent as Agent
    participant Coord as Coordinator

    Note over Job,Coord: 1. Baseline Registration
    Coord->>Coord: Store BF16 baseline metrics

    Note over Job,Coord: 2. Calibration Phase
    loop calibration_steps
        Job->>Agent: Activation statistics
        Agent->>Coord: Aggregate stats
    end

    Note over Job,Coord: 3. Policy Generation
    Coord->>Coord: Compute per-layer scales
    Coord->>Agent: Issue FP8 policy

    Note over Job,Coord: 4. Execution & Monitoring
    loop Training
        Job->>Job: FP8 forward/backward
        Agent->>Coord: Loss/overflow metrics
        Coord->>Coord: Compare vs baseline
    end

    alt Drift > Threshold
        Coord->>Agent: Trigger BF16 fallback
    end

    Note over Job,Coord: 5. Approval
    Coord->>Coord: Mark workload FP8-approved
```

## Metrics

| Metric | Description |
|--------|-------------|
| `fp8_overflow_events` | Overflow count per layer |
| `fp8_fallback_active` | Layers currently in BF16 |
| `fp8_loss_delta` | Loss drift vs BF16 baseline |
| `fp8_throughput_tokens_per_sec` | FP8 throughput |
| `fp8_scale_updates` | Scale adjustment count |

```bash
# Query FP8 metrics
curl http://localhost:8080/metrics | grep fp8_
```

## Troubleshooting

### High Overflow Events

```bash
# Check overflow metrics
curl http://localhost:8080/metrics | grep fp8_overflow

# Review layer-specific stats
curl http://localhost:8080/api/v1/plans/fp8 | jq '.layer_stats'
```

**Solutions**:
- Increase `max_loss_spike` threshold
- Add problematic layers to `fallback_layers`
- Use `E5M2` format (more dynamic range)

### Loss Drift

```bash
# Compare against baseline
curl http://localhost:8080/api/v1/fp8/baseline | jq
```

**Solutions**:
- Extend calibration period
- Use channel-wise scaling
- Review model architecture for FP8 compatibility

### Kernel Not Available

```python
# Check FP8 capability
from gpu_aware.fp8 import check_fp8_support

support = check_fp8_support()
print(f"FP8 supported: {support.available}")
print(f"Vendor: {support.vendor}")
print(f"Reason: {support.reason}")
```

## Format Comparison

| Format | Exponent | Mantissa | Range | Use Case |
|--------|----------|----------|-------|----------|
| E4M3 | 4 bits | 3 bits | ±240 | Default, most models |
| E5M2 | 5 bits | 2 bits | ±57344 | High dynamic range needed |

**Recommendation**: Start with E4M3, switch to E5M2 if overflow issues persist.

## Dependencies

| Component | Requirement |
|-----------|-------------|
| CUDA | >= 12.2 |
| Transformer Engine | >= 0.13 (NVIDIA) |
| ROCm | >= 6.0 (AMD) |
| oneDNN | FP8-enabled build (Intel) |
| PyTorch | >= 2.1 with torch.compile |

## Best Practices

1. **Always run calibration**: Don't skip the warm-up phase
2. **Monitor loss drift**: Set up alerts for `fp8_loss_delta`
3. **Start conservative**: Use tensor-wise scaling before channel-wise
4. **Keep fallback enabled**: `fallback_on_overflow = true` for safety
5. **Validate numerics**: Run evaluation after enabling FP8

## Next Steps

- [TAC](topology-aware-collectives.md): Optimize collective topology
- [AGO](async-gradient-overlap.md): Overlap communication
