# Where obuka fits

Three concrete use cases, in decreasing order of confidence based on what
we have actually measured.

## Use case 1 — Single-node training on rented Ada/Hopper boxes

The shape we have the most data on. You have one node with 1–8 GPUs (H100,
RTX 4090, or similar Ada), running 350M–7B parameter models. You're on a
rented box (vast.ai, Lambda Labs short-term, a Slurm slice) — so cost per
hour is real, not amortized.

**What we measured here:**

| Hardware | Model | Setup | Speedup | Memory |
|---|---|---|---:|---:|
| 1× H100 SXM | gpt-350m | +FP8 (144 layers swapped) | **1.16×** | −14.3% |
| 8× RTX 4090 (PCIe) | gpt-350m | +TAC +AGO +FP8 | **2.51×** | −20% |

Runs archived: [`fp8_1xh100_v6_full`](../reference/measured-results.md),
[`superadd_8x4090`](../reference/measured-results.md).

**How far to trust these:** each arm ran once on a shared rented host with
±10–30% step-time noise, against an FP32/TF32 baseline rather than BF16
autocast. The 2.51× is not attributed to any one feature, and the same
features under the joint planner measured 0.70× on a different host. See
[Claims](../project/claims.md) and
[What doesn't work yet](../project/limitations.md); measure on your own
hardware before you plan around either number.

**Before committing to this in production**, measure on your cluster:

1. Single arm `baseline` on your hardware. Compare to our calibration
   numbers ([`calibration_baseline`](../reference/measured-results.md)).
   If your measured baseline is far from ours for the matching hardware
   tier, your software stack is the variable to investigate first.
2. Single arm `+FP8` if you have Ada or Hopper. Our single runs measured
   1.10× with partial coverage (MLP layers only, as you get with
   `nn.MultiheadAttention`) and 1.16× with explicit Q/K/V projections.
3. Single arm `all-features` if you have ≥ 2 GPUs and they're PCIe-only
   between cards. NVLink-rich clusters will show less.

The full smoke loop is `obuka-bench run bench/experiments/smoke_1gpu.yaml`
(see the [Quickstart](../getting-started/quickstart.md)).

## Use case 2 — Multi-week pre-training of foundation models

7B–70B parameter pre-training runs that go on for weeks. You care about
$/training-run and time-to-first-checkpoint above all else.

**What the cost model projects** (we have not measured at this scale):

On a 64-GPU / 2× oversubscribed InfiniBand fabric training a
1.3B-parameter GPT-class model:

- baseline → all-three-features-independently: **6.26×**
- baseline → all-three-features-co-designed (joint planner): **6.72×**

Reproduce these projections on your assumed cluster spec:

```bash
gpu-aware-sim ablation \
  --nodes 8 --gpus-per-node 8 --oversub 2 --params 1.3e9
gpu-aware-sim scaling \
  --max-nodes 64 --oversub 4 --params 1.3e9
```

**Before committing this:**

1. Run the single-node calibration above. If it doesn't track, none of
   the multi-node projection is reliable.
2. On your full cluster, measure baseline step time for ten steps. Plug
   the per-GPU baseline into the simulator's hardware constants
   (see `crates/costmodel/src/lib.rs:Hardware`) and check the simulator
   reproduces your number.
3. **Only then** trust the projected gains.

This use case is in the "trust nothing you haven't measured" category. We
include it because the cost model is the same code path that drives the
joint planner — if the simulator under-projects your baseline, the
planner is also working from bad assumptions and you should tell us so we
can recalibrate.

## Use case 3 — Continuous fine-tuning at scale (inference-shaped)

You have a stable model in production, a constant trickle of fine-tuning
data, and you re-train weekly or daily. Cluster size is whatever the
finance team has approved; model size doesn't change.

**Why obuka fits here:** the joint plan is *stable* across runs of the
same model on the same cluster. You pay the planning cost once
(it's a closed-form cost-model evaluation), the plan is
distributed to agents and signed, and every subsequent training run
inherits it. The fault-tolerant coordinator handles spot-instance churn
without re-planning.

**What we have not measured:** long-haul stability over multi-month runs,
plan persistence after coordinator restart-recovery, replan latency under
real topology churn. The integration tests in `tests/` cover the
mechanism; production hardening will need a pilot.

**Talk to us if you want to be the first pilot for this shape** —
[Getting help](getting-help.md).

## What to measure on your cluster before committing

A common pattern across all three use cases:

1. **Baseline** — your existing PyTorch DDP run, no obuka, ten warm steps,
   record step time and tokens/s.
2. **+FP8 alone** — assuming Ada/Hopper hardware. The SDK auto-skips on
   pre-Ada so this is safe to try.
3. **+AGO alone** — only meaningful at ≥ 4 GPUs with PCIe-class
   interconnect. Our only AGO-alone run (2× RTX 3090 PCIe) was a null
   result (0.996×).
4. **All features (independent planning)** — turn everything on.
5. **All features (joint planning)** — only differs from (4) when the
   collective + bucket choice would change. On single-node 8-GPU it
   often won't.

Steps 1–3 are individually informative. Step 5 only changes things on
multi-node or oversubscribed fabric; if you don't have one, skip it.

If steps 2 and 4 don't show a lift, open an issue with the
`feature_status` JSON the runner emits — that field exists precisely so
operators can tell whether each optimization actually engaged or silently
fell back.
