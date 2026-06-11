# Adoption: should you use obuka?

obuka is a *training-time* control plane for PyTorch DDP/FSDP stacks. It
fits a specific shape of team and workload. This page is the pre-flight
check — five questions that take ten minutes to answer and tell you
whether to read the rest of these docs.

## Five questions

### 1. Are you running PyTorch DDP or FSDP today?

| Stack | obuka fits? |
|---|---|
| PyTorch + DDP | **✅ Primary target.** AGO comm-hook, FP8 layer swap, NCCL env from TAC plan — all drop-in. |
| PyTorch + FSDP | ⚠️ Partial. FP8 + TAC env work; the AGO overlap helper (`configure_fsdp_overlap`) is currently a `pass` (FSDP already does prefetch). |
| DeepSpeed | ⚠️ FP8 layer swap is independent of DeepSpeed and would work, but you already have DeepSpeed's bucket tuning. We have not benchmarked obuka *under* DeepSpeed. |
| Megatron-LM | ❌ Megatron does its own pipeline + tensor parallel + bucket choice. obuka would conflict; no measurements. |
| JAX / TF / MLX | ❌ Not supported. |

### 2. Is your training communication-bottlenecked?

If `nvidia-smi dmon -s u` during a training step shows GPUs at ≥ 80%
utilization for the full backward pass, you are compute-bound and obuka
will help less than its measured numbers suggest. The strongest measured
result (2.51× on 8×RTX 4090) was on a PCIe-only cluster — exactly the
regime where comm dominates. On NVLink-rich clusters (8×H100 SXM,
DGX-style) the same model is closer to baseline; AGO has less to overlap.

### 3. What's your cluster shape?

| Setup | Expected obuka benefit |
|---|---|
| Single GPU | ❌ TAC is a no-op, AGO needs DDP (≥ 2 GPUs), FP8 helps but you can call `te.fp8_autocast` yourself in one line. |
| 2–8 GPU, NVLink (DGX-class) | Mostly FP8 (measured 1.16× on 1×H100; would extrapolate). AGO/TAC limited. |
| 2–8 GPU, PCIe-only | **All three features meaningful.** This is where we measured 2.51× ([`superadd_8x4090`](../reference/measured-results.md)). |
| 16+ GPU, NVLink within node + IB between | The "co-design" regime where the cost model projects super-additive gains (~6.7× at 64 GPUs / 2× oversub). Not measured by us; reproduce with `gpu-aware-sim scaling`. |
| Multi-node without RDMA | ⚠️ Untested. Network setup is on you. |

### 4. What GPUs do you have?

For full benefit you need **SM ≥ 8.9** (Ada / Hopper). See
[Hardware compatibility](https://github.com/Skelf-Research/obuka/blob/main/docs/compatibility.md).

| GPU | TAC | AGO | FP8 |
|---|---|---|---|
| H100 SXM/PCIe | ✅ | ✅ | ✅ |
| RTX 4090, 4080, L40 | ✅ | ✅ | ✅ |
| A100 SXM/PCIe | ✅ | ✅ | ❌ auto-skipped (CC 8.0 < 8.9) |
| RTX 3090, RTX A6000 | ✅ | ✅ | ❌ auto-skipped |
| Pre-Ampere (V100, T4) | ⚠️ untested | ⚠️ untested | ❌ |
| AMD MI300X / MI250X | ⚠️ AGO via RCCL only; FP8 simulation-only | ⚠️ | ❌ |

### 5. Do you have a coordinator-shaped hole in your stack?

obuka introduces a single coordinator process (Raft + sled + HTTP + NNG)
that needs:

- A long-lived host (one VM is fine; HA mode wants 3)
- An HTTP port (8080), a NNG port (9000), reachable from all training
  nodes
- A data directory (sled persistence)
- Operator-managed mTLS + API key in production

If that's incompatible with a strictly serverless / "every job is a fresh
container with no shared state" posture, obuka is the wrong tool — your
options would be DeepSpeed (no control plane) or raw NCCL+TE (you do the
tuning).

## Where obuka does *not* fit

- **Inference serving.** vLLM, TensorRT-LLM, and SGLang are inference
  systems. obuka does nothing for them.
- **Single-GPU experimentation.** Use Transformer Engine directly.
- **Data-bottlenecked workloads.** If your training is waiting on the
  dataloader / preprocessing, fix that first.
- **Stacks that already do compiler-level co-design.** XLA, torch.compile
  with their full effort, or Megatron's hand-tuned recipes already make
  some of these choices statically. obuka would conflict, and we have
  no joint measurements.
- **Workloads where re-tuning is more expensive than the gains.** Single
  short runs, throwaway experiments — instrumentation overhead wins.

## Next

If most of the above check out, the recommended next step is the
[Integration checklist](integration-checklist.md): a day-by-day,
one-sprint adoption plan that produces a real measurement on your
cluster before you commit any further engineering.

If you're evaluating against alternatives, see
[obuka vs DeepSpeed / Megatron / raw NCCL+TE](comparison.md).

If you need a hand at any point — multi-node fabric setup, planner
tuning for an unusual workload, sustained-load benchmarking — see
[Getting help](getting-help.md).
