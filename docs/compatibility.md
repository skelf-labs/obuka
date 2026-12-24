# Hardware and Software Compatibility

This page lists what obuka can and cannot run on, based on what we have
actually exercised. Where compatibility is partial, the SDK degrades cleanly
(returns the model unwrapped, logs a warning) rather than crashing mid-step.

## At a glance

| Component | Required | Recommended | Notes |
|---|---|---|---|
| Linux | Ubuntu 20.04 / Debian 11+ | Ubuntu 22.04 | Coordinator/agent assume `/proc` + sysfs layout for GPU/NIC discovery |
| Rust | stable | latest stable | Coordinator/agent/sim build cleanly on 1.82+ |
| Python | 3.11+ | 3.11 | 3.10 reached end of life in October 2026 and is no longer supported |
| PyTorch | 2.4+ | 2.4 ≤ x ≤ 2.5 | Newer versions may still pass `register_comm_hook`; pre-2.4 has different annotation requirements |
| NCCL | 2.18+ | bundled with PyTorch image | Required for the AGO comm-hook |
| CUDA | 12.0+ | 12.4 (pytorch/pytorch:2.4) or 12.5 (NGC 24.07) | `pkg-config` + `libssl-dev` needed for the coordinator build |

## GPUs and the three optimizations

| GPU class | Compute cap. | TAC (planning) | AGO (overlap) | FP8 (TE) | Tested? |
|---|---|---|---|---|---|
| H100 SXM (Hopper) | 9.0 | ✅ | ✅ | ✅ | yes (1×H100 single-node) |
| H100 PCIe (Hopper) | 9.0 | ✅ | ✅ | ✅ | not tested, expected to work |
| RTX 4090 / 4080 (Ada) | 8.9 | ✅ | ✅ | ✅ | yes (1×, 8×) |
| L40 / L4 (Ada) | 8.9 | ✅ | ✅ | ✅ | not tested |
| A100 SXM / PCIe (Ampere) | 8.0 | ✅ | ✅ | **❌ Hardware-gated** | yes — confirmed FP8 fails with "Device compute capability 8.9 or higher required" |
| RTX A6000 (Ampere) | 8.6 | ✅ | ✅ | ❌ Hardware-gated | yes |
| RTX 3090 / 3080 (Ampere) | 8.6 | ✅ | ✅ | ❌ Hardware-gated | yes (2×, 8×) |
| Older NVIDIA (Volta/Turing) | ≤ 7.5 | ⚠️ untested | ⚠️ untested | ❌ | no |
| AMD MI300X / MI250X (ROCm) | — | ⚠️ untested | ⚠️ untested | ⚠️ partial — see below | no |
| Intel XPU | — | ⚠️ untested | ⚠️ untested | ❌ | no |

**FP8 hardware gate.** The SDK now checks compute capability before
`wrap_model` touches anything. On any GPU below SM 8.9 (Ada / Hopper), the
FP8 path is skipped, `model._obuka_fp8` is set to `False`, and
`model._obuka_fp8_skip_reason` carries the SM number — so training continues
at BF16/FP32 rather than crashing mid-step.

**Why SM 8.9 specifically.** Transformer Engine's FP8 kernels require
the FP8 tensor-core path that Ada and Hopper introduced. Ampere (A100,
RTX 3090, A6000) has Transformer Engine *available* as a package and the
recipe builder + autocast contexts will accept it without complaint, but
the first FP8 GEMM raises `Device compute capability 8.9 or higher required
for FP8 execution`. This is upstream behaviour in Transformer Engine.

## Distributed configurations

| Setup | Status | Notes |
|---|---|---|
| Single-node, single GPU | ✅ | Best-tested path |
| Single-node, multi-GPU (DDP) | ✅ | The runner's `torchrun --standalone --nproc_per_node` path is exercised on 2× and 8× boxes |
| Single-node, multi-GPU (FSDP) | ⚠️ | FSDP overlap helper in `python/gpu_aware/ago.py:configure_fsdp_overlap` is a `pass` — DDP path is the only fully wired one |
| Multi-node (`torchrun --rdzv`) | ⚠️ untested | NCCL configuration (`MASTER_ADDR`/`MASTER_PORT`/sub-net IB device) is up to the operator; the SDK does not do node discovery |
| ROCm DDP | ⚠️ | NCCL replaced by RCCL; the AGO hook works since it uses `dist.all_reduce`, but FP8 path is no-op (see ROCm note below) |

## Container images

| Image | Size | TE available? | Best for | Caveats |
|---|---|---|---|---|
| `nvcr.io/nvidia/pytorch:24.07-py3` | ~15 GB | ✅ pre-installed | Hopper / Ada FP8 experiments | Pull is slow on hosts with capped registry bandwidth; budget ≥ 15 min for first pull |
| `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel` | ~6 GB | ❌ | Multi-GPU AGO / TAC experiments without FP8, or hosts with slow inet | `pip install transformer-engine` from source fails fast (~30 s) — install needs nvcc + libcudnn-dev that aren't in this image |
| `ghcr.io/skelf-labs/obuka-{coordinator,agent,sim}` | varies | — | Production deployment of the control plane itself | Not for the training runner |

Override via `obuka-bench run … --image <image>`. The default is the NGC
image because Transformer Engine is by far the most fragile thing to install
at boot.

## What we tested live and what's still hypothetical

| Tested live (single runs; results in [`receipts/measured/`](../receipts/measured/)) | Hypothetical (cost-model projection only) |
|---|---|
| Single-node baseline on H100 / A100 / RTX 4090 / RTX A6000 | Multi-node hierarchical TAC over fat-tree |
| 1×H100 FP8 with full Q/K/V coverage (144 layers, 1.16× speedup) | 64-GPU and 256-GPU scaling beyond the 8-GPU anchor |
| 2×RTX 3090 PCIe DDP + AGO comm-hook (null effect as predicted) | Spot-preemption replan latency at scale |
| 8×RTX 4090 PCIe baseline + features-enabled (2.51× speedup) | Joint-vs-independent magnitudes on dedicated hardware |
| Coordinator failover via the integration tests | Long-running stability (> 24h) |

## Known limitations

- **Shared vast.ai GPUs.** Cheap rentals (≤ \$0.20/hr) frequently share PCIe
  and even VRAM with other tenants. Step-time measurements have ±10-30%
  noise. For paper-grade numbers, prefer verified+dedicated offers.
- **`nn.MultiheadAttention` and FP8.** PyTorch's built-in attention stores
  Q/K/V as a single `Parameter`, not a `Linear` module, so the SDK's
  `wrap_model` cannot swap it. Either use explicit Q/K/V `Linear` layers
  (see `bench/runner.py:Block` for the pattern) or use
  `transformer_engine.pytorch.MultiheadAttention` directly.
- **Joint planner uses a default model profile.** The Rust `JointPlanner`
  defaults to a 1.3 B-parameter GPT profile (`bench/runner.py` does *not*
  push the actual model size to the coordinator yet). For workloads that
  differ markedly from a 1.3 B GPT, the joint bucket choice may be off.
- **ROCm.** The AMD FP8 code path in `python/gpu_aware/fp8.py:_apply_amd_fp8`
  *simulates* FP8 scaling in full precision (clamping to E4M3 range) — it
  does not call `torch._scaled_mm` or cast to FP8 dtype, so it provides
  no compute speedup. TAC and AGO should work via RCCL.
- **FSDP overlap.** `configure_fsdp_overlap` is currently a `pass` —
  AGO benefits are DDP-only.
- **Multi-node.** The coordinator + agent design supports it, but our
  bench harness only provisions single-node vast.ai instances; multi-node
  fabric setup is on the operator.
- **Plan signing keys** are persisted unencrypted in the sled store —
  protect the data dir with disk encryption or mode 0700.
- **HTTP write API** is unauthenticated by default. Always set
  `coordinator.api_key` in production.

## Reporting an incompatibility

If you hit a hardware/software combination that fails, please open an issue
with the exact `nvidia-smi`, `torch.__version__`, image, and one of: the
coordinator/agent logs, or the runner result JSON (`feature_status` is
designed to be the first thing to look at). See `CONTRIBUTING.md` for the
bug-report template.
