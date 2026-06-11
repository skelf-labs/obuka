# obuka vs. alternatives

Honest comparison. obuka is a control plane that co-tunes collective +
overlap + precision; it does not replace your framework. What follows is
where it overlaps with other systems and where it doesn't.

## TL;DR comparison matrix

| Dimension | obuka | Raw NCCL + TE (DIY) | DeepSpeed | Megatron-LM |
|---|---|---|---|---|
| **What it is** | Control plane that picks the knobs | The knobs themselves | Memory-optimizing training library | Hand-tuned recipe + pipeline/tensor parallel |
| **Framework lock-in** | PyTorch DDP/FSDP, drop-in | None | DeepSpeed-specific APIs | Megatron-specific model classes |
| **Optimization level** | Runtime control plane | None (operator-tuned) | Library runtime | Static recipes, some autotune |
| **Joint vs independent tuning** | **Yes (joint planner)** | No | Per-knob | Hand-coupled in recipes |
| **FP8 coverage** | `te.Linear` swap, auto-gated to SM ≥ 8.9 | Operator wires `te.fp8_autocast` | DeepSpeed-FP8 support varies | Megatron-FP8 hand-tuned per recipe |
| **Topology-aware collectives** | Plan-driven `NCCL_ALGO` + bucket co-tuning | Operator sets NCCL env | Default NCCL | Default NCCL |
| **Overlap mechanism** | DDP comm-hook + plan-driven `bucket_cap_mb` | DDP default | DeepSpeed bucket-overlap | Custom |
| **Fault tolerance** | Raft coordinator, signed plans, agent re-register | None | App-level checkpoint | App-level checkpoint |
| **Multi-tenant** | One coordinator per cluster, per-run config flag | N/A | N/A | N/A |
| **Inference** | ❌ | N/A | ❌ | ❌ |
| **Pipeline parallel / TP** | ❌ (out of scope) | N/A | ✅ (PipeDream) | ✅ (canonical) |
| **Integration cost** | ~1 sprint (see [checklist](integration-checklist.md)) | Ongoing operator tuning | Significant rewrite | Full framework switch |

## Detailed comparisons

### obuka vs. raw NCCL + Transformer Engine (the DIY baseline)

If your team already manually sets `NCCL_ALGO`, manually chooses
`bucket_cap_mb`, and manually wraps with `te.fp8_autocast` — you are
already doing what obuka automates, just statically and in code review.

**obuka adds value when:**

- The optimal collective choice depends on the bucket size you pick,
  which depends on FP8's byte-volume reduction — and you do not have a
  systematic way to co-tune them.
- Your cluster topology changes (preemption, node maintenance, scheduler
  re-pack) and your operators have to re-tune by hand each time.
- You want every training job to inherit the same tuned setup without
  copy-pasting NCCL env vars across job manifests.

**obuka does NOT add value when:**

- You only ever run the same model on the same cluster shape and you
  already have a recipe that works.
- You don't trust an automated planner over a human operator's
  empirically-tuned numbers. (Fair — measure both before committing.)

### obuka vs. DeepSpeed

DeepSpeed is a training library that owns the optimizer state sharding,
gradient bucketing, and (with `DeepSpeed-FP8`) the precision policy. obuka
is at a different layer: it would *call* the same DDP/Transformer-Engine
primitives DeepSpeed wraps.

**Pick DeepSpeed if:** you want ZeRO-3 sharding, you want CPU/NVMe
offload, your model doesn't fit on the GPU, or you have an existing
DeepSpeed config you trust.

**Pick obuka if:** your model fits, you're already on plain
PyTorch DDP/FSDP, and you don't want to learn DeepSpeed's API surface or
config schema. You'd choose obuka because the integration cost is one
sprint instead of a quarter.

We have not benchmarked obuka *underneath* DeepSpeed (DeepSpeed's own
bucket choice would override AGO's), and we don't recommend stacking
them.

### obuka vs. Megatron-LM

Megatron is a complete training framework with hand-tuned recipes for
pipeline + tensor parallel. The recipes are excellent and represent years
of single-shot tuning.

**Pick Megatron if:** you're training models that benefit from pipeline
or tensor parallelism (typically ≥ 30B params, or memory-bound on Hopper),
the official recipes match your model shape, and you can live with the
porting effort.

**Pick obuka if:** you don't need pipeline/tensor parallelism, your
framework is plain PyTorch, and you want the optimization layer without
the framework-rewrite cost. obuka does not include pipeline parallelism —
this is out of scope.

These two systems target different points on the cost–benefit curve. We
do not recommend stacking them: Megatron's recipes are already coupled
to specific bucket/collective choices.

### obuka vs. compiler-level approaches (torch.compile + dynamo, XLA)

`torch.compile` and XLA make static, ahead-of-time decisions about
graph-level fusions; obuka is a runtime control plane that takes the
graph as given and chooses orchestration parameters. They're
complementary in principle, but we have not measured them together.
Stacking them in production needs a pilot — see
[Getting help](getting-help.md).

## What obuka does *not* do

To save you reading the rest of the docs if any of these is a deal-breaker:

- **No compiler**. We do not fuse kernels, lower to MLIR, or replace
  PyTorch's eager runtime.
- **No pipeline parallelism**. obuka assumes data-parallel +
  ZeRO-style sharding. Pipeline-stage assignment is on you.
- **No tensor parallelism**. Same.
- **No inference**. Different system shape; use vLLM / TensorRT-LLM /
  SGLang.
- **No automatic model conversion**. If your model uses
  `nn.MultiheadAttention`, the SDK only swaps the output projection to
  FP8 — Q/K/V is a `Parameter`, not a `Linear`, and TE cannot reach it.
  This is why our largest measured FP8 speedup (1.16×) is below the
  cost model's 1.62× ceiling. See
  [`fp8_1xh100_v6_full`](../reference/measured-results.md) for the
  workaround (explicit Q/K/V Linears).
- **No commercial-grade dashboard**. Prometheus metrics on
  `/metrics`; the Vue dashboard is a placeholder.
- **No managed service**. obuka is a binary. If you want it managed,
  see [Getting help](getting-help.md).

## Where to go next

- Already convinced? → [Integration checklist](integration-checklist.md)
- Need help dimensioning? → [Where it fits](where-it-fits.md)
- Want to talk to a human? → [Getting help](getting-help.md)
