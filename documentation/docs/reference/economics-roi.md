# Economics & ROI

How to model the cost impact of obuka on your own cluster — starting from
our measured floor, not an aspirational ceiling.

The honest framing: we have a handful of **single runs** (one run per arm,
on shared rented hosts with ±10–30% step-time noise, against an FP32/TF32
baseline rather than BF16): 2.51× on 8× RTX 4090 with all features requested
([`superadd_8x4090`](measured-results.md), not attributed to any one feature),
0.70× for the same features under the joint planner on a different host, and
1.16× for FP8 alone on 1× H100 ([`fp8_1xh100_v6_full`](measured-results.md)).
The [Claims](../project/claims.md) ledger lists each one with its receipt and
caveats. Everything else on this page is your input — your hardware, your
model, your multiplier. We give you the formula, not a number.

## How to use this page

1. Use the **table** below to see what we have measured or projected for
   setups like yours.
2. Plug that multiplier into the **ROI formula**.
3. Cross-check the projection by running `gpu-aware-sim scaling` with your
   cluster parameters.
4. **Then** measure on your real hardware before committing. See
   [Integration checklist](../adoption/integration-checklist.md).

## What we have measured and projected

| Expected step-throughput multiplier | When it applies | Source |
|---:|---|---|
| **1.10×** | Single Ada/Hopper GPU, FP8 alone, MLP-only swap | Measured ([`fp8_1xh100_v5`](measured-results.md), 72 layers) |
| **1.16×** | Single H100, FP8 alone, MLP + Q/K/V swap | Measured ([`fp8_1xh100_v6_full`](measured-results.md), 144 layers) |
| **0.996×** (no gain) | 2-GPU PCIe, AGO alone, small model | Measured ([`ago_2gpu_rtx3090`](measured-results.md)) |
| **2.51×** | 8× RTX 4090 PCIe, all features requested, gpt-350m-shape | Measured once ([`superadd_8x4090`](measured-results.md)); not attributed to any one feature |
| **0.70×** (slower) | 8× RTX 4090 PCIe, same features, joint planner, different host | Measured once ([`superadd_8x4090`](measured-results.md)) |
| **6.72×** | 64 GPUs, 2× oversubscribed, all three features, joint | Cost-model projection — `gpu-aware-sim ablation --nodes 8 --oversub 2 --params 1.3e9`. **Not measured.** Treat as an upper bound, not a budget line. |

**Rule of thumb**: until you have measured on your own hardware, do not
budget against any multiplier on this page.

## ROI formula

Given a multiplier `M` (from the table above):

```
time_reduction      = 1 - (1 / M)
new_monthly_cost    = baseline_monthly_cost × (1 - time_reduction)
monthly_savings     = baseline_monthly_cost - new_monthly_cost
annual_savings      = monthly_savings × 12
payback_months      = engineering_setup_cost / monthly_savings
```

That's it. No second multiplier for "utilization", no separate
"energy" or "reserved" multipliers — each of those is a layer of optionality
that compounds *after* you have actually measured the throughput speedup.
Stacking them up front is how people get to numbers their CFO won't believe.

## Worked example

Inputs (you fill these in; there are no defaults):

```python
gpus                       = ...  # GPUs in the cluster
gpu_hourly_cost            = ...  # USD, your negotiated rate
gpu_hours_per_month        = ...  # hours each GPU is busy
M                          = ...  # your measured multiplier
engineering_setup_cost     = ...  # fully-loaded cost of the integration work
```

Apply the formula:

```python
baseline_monthly_cost = gpus * gpu_hourly_cost * gpu_hours_per_month
time_reduction        = 1 - (1 / M)
new_monthly_cost      = baseline_monthly_cost * (1 - time_reduction)
monthly_savings       = baseline_monthly_cost - new_monthly_cost
annual_savings        = monthly_savings * 12
payback_months        = engineering_setup_cost / monthly_savings
```

To reproduce the projected M for this configuration:

```bash
gpu-aware-sim scaling \
  --max-nodes 8 \
  --gpus-per-node 8 \
  --oversub 2 \
  --params 1.3e9
```

The simulator's projected multiplier is not a measurement; **do not budget
against it until you have measured.**

## What you should NOT model

A list of failure modes we have seen people walk into when sizing this:

- **Stacking the multiplier with a utilization improvement.** Throughput
  improvement and utilization improvement are not independent — most of
  obuka's speedup *comes from* better utilization. You already counted it
  in `M`. Counting it again gets you a number that won't materialize.

- **Assuming the multiplier holds across model sizes.** Our 2.51× is one
  run on a synthetic gpt-350m on 8× RTX 4090 with PCIe. Smaller models will be more
  comm-bound (good for obuka but with diminishing absolute throughput);
  much larger models with better intrinsic compute-to-comm ratios may
  see less.

- **Assuming linear scaling to 1000-GPU clusters.** The simulator's
  ceiling projections (6.72× at 64 GPUs) come from extrapolation. They are useful for
  *ordering* options, not for sizing a contract.

- **Modelling FP8 throughput gains on pre-Ada hardware.** Pre-SM-8.9
  hardware silently falls back to BF16. FP8 contributes zero on
  A100, V100, T4, RTX 3090, MI200, Gaudi 1.

- **Ignoring re-tuning cost when the cluster changes.** If you swap
  fabric, change GPU mix, or change model architecture, the joint
  planner needs to rebuild profiles. Budget platform engineer time for
  each major cluster change.

- **Forgetting the FP8 single-GPU regime is only memory-bound speedup.**
  Single-GPU FP8 (the 1.16× measurement) helps because the model fits in
  fewer bytes and the per-tensor math is faster. There's no comm to
  overlap. Don't apply that 1.16× to a 64-GPU run — at 64 GPUs the
  *comm* improvements dominate and the FP8 contribution is a smaller
  fraction of the total.

- **Assuming spot/preemptible pricing on top.** Spot pricing and obuka's
  speedup *both* compete for the same dollar — if you are already on
  spot, you have already taken some of the savings. Model against the
  on-demand baseline you are actually paying.

## Component contribution — measured floor

| Feature | Where it helped in our measurements | What it cost |
|---|---|---|
| FP8 alone (1× H100) | 1.16× step throughput, −14.3% peak mem | Calibration setup, SM ≥ 8.9 requirement |
| AGO alone (2× RTX 3090 PCIe) | within noise — too few GPUs for overlap to matter | Negligible |
| TAC alone | not isolated — single-node 8-GPU does not exercise the multi-fabric axis | — |
| All three requested (8× RTX 4090 PCIe) | 2.51× step throughput, −20% peak mem, one run, not attributed | Joint-planner warm-up window |

For the per-feature breakdown of the 2.51× — i.e. how much of it was FP8 vs
AGO vs TAC at 8 GPUs — see the cost-model attribution in `crates/costmodel`.
We do not have clean isolation measurements at 8-GPU scale; the run-to-run
variance on shared rented hardware exceeded the per-feature delta.

## Measurement methodology — validate before scaling

Before signing a multi-month commitment based on an `M` value, do a one-week
A/B on production hardware:

1. **Week 0**: install obuka, get the bench harness running ([D1–D2 of the
   integration checklist](../adoption/integration-checklist.md)).
2. **Week 1, days 1–3**: baseline measurement on your actual training run
   without obuka. Capture tokens/sec, step time, peak memory.
3. **Week 1, days 4–7**: enable all three features, capture the same
   metrics.
4. **Compute the measured M** from your numbers.
5. **Re-run the ROI formula with measured M.**

If measured-M does not clear your own threshold for the integration and
running cost, obuka is not worth deploying on that workload + cluster
combination — go re-read [Where it fits](../adoption/where-it-fits.md).

## Coordinator overhead

What obuka *costs* to run. We have not measured these; price them for your
own environment:

| Item | What to budget for |
|---|---|
| Coordinator instance | one small VM (CPU only) |
| Agent processes | a sidecar on each training node |
| Plan storage | sled state on the coordinator's disk |
| Operator time | monitoring the coordinator and agents |

For HA, run three coordinators (Raft), which triples the coordinator line.
On small clusters the HA coordinator can be the largest fixed cost.

## Cross-references

- [Measured results](measured-results.md) — every JSON file referenced on this page, with links.
- [Where it fits](../adoption/where-it-fits.md) — three workload patterns and what we have measured or projected for each.
- [Integration checklist](../adoption/integration-checklist.md) — how to get from "interested" to "measured M" in one sprint.
- `crates/sim` and the `gpu-aware-sim` binary — the cost model whose projections are cited above. Same source of truth as the joint planner.
