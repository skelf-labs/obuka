# Economics & ROI

How to model the cost impact of obuka on your own cluster — starting from
our measured floor, not an aspirational ceiling.

The honest framing: we have **one strong measured anchor** (2.51× speedup
on 8× RTX 4090 with all features stacked, see
[`superadd_8x4090`](measured-results.md)), one strong **per-feature** anchor
(1.16× FP8 on 1× H100, see [`fp8_1xh100_v6_full`](measured-results.md)),
and a cost model calibrated against five hardware tiers
([`calibration_baseline`](measured-results.md)). Everything else on this page
is your input — your hardware, your model, your multiplier expectation. We
give you the formula, not a number.

## How to use this page

1. Use the **sensitivity table** below to find the multiplier band your
   workload is likely to land in. The bands are stratified by what we
   measured *or* projected at that point.
2. Plug that multiplier into the **ROI formula**.
3. Cross-check the projection by running `gpu-aware-sim scaling` with your
   cluster parameters.
4. **Then** measure on your real hardware before committing. See
   [Integration checklist](../adoption/integration-checklist.md).

## Sensitivity table — what multiplier should you assume?

| Expected step-throughput multiplier | When it applies | Source |
|---:|---|---|
| **1.10×** | Single Ada/Hopper GPU, FP8 alone, MLP-only swap | Measured ([`fp8_1xh100_v5`](measured-results.md), 72 layers) |
| **1.16×** | Single H100, FP8 alone, MLP + Q/K/V swap | Measured ([`fp8_1xh100_v6_full`](measured-results.md), 144 layers) |
| **~1.00×** (no gain) | 2-GPU PCIe, AGO alone, small model | Measured ([`ago_2gpu_rtx3090`](measured-results.md)) |
| **1.30×–1.60×** | 8 GPUs single node, comm-bottlenecked workload, one or two features | Cost-model projection — `gpu-aware-sim ablation --nodes 1 --gpus-per-node 8` |
| **2.00×** | 8 GPUs single node, fully co-tuned, comm-bound | Halfway between the 8×4090 measurement and projection — use only as a conservative "between anchors" estimate |
| **2.51×** | 8× RTX 4090 PCIe, all features stacked, gpt-350m-shape | Measured ([`superadd_8x4090`](measured-results.md)) |
| **3.0×–4.0×** | 16–32 GPUs multi-node, comm-bound, well-calibrated TAC + AGO + FP8 | Cost-model projection — `gpu-aware-sim ablation --nodes 4 --gpus-per-node 8 --oversub 2` |
| **6×+** | 64-GPU oversubscribed cluster, simulator-only | Cost-model projection — `gpu-aware-sim scaling --max-nodes 8 --oversub 4`. **Not measured.** Treat as upper bound, not a budget line. |

**Rule of thumb**: if you have not run the binary yourself yet, model
**1.30×**. That's the smallest multiplier that meaningfully changes a budget
conversation and is below the floor of what we have measured at 8-GPU
scale.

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

Inputs (you fill these in):

```python
gpus                       = 64
gpu_hourly_cost            = 3.00   # USD, your negotiated rate
gpu_hours_per_month        = 720    # full-utilisation upper bound
M                          = 1.30   # conservative; you have not measured yet
engineering_setup_weeks    = 2      # one ML platform eng, two weeks
engineering_weekly_cost    = 8000   # fully-loaded
```

Apply the formula:

```python
baseline_monthly_cost = 64 * 3.00 * 720          # = $138,240
time_reduction        = 1 - (1 / 1.30)           # = 0.2308
new_monthly_cost      = 138240 * (1 - 0.2308)    # = $106,338
monthly_savings       = 138240 - 106338          # = $31,902
annual_savings        = 31902 * 12               # = $382,824
engineering_setup     = 2 * 8000                 # = $16,000
payback_months        = 16000 / 31902            # = 0.50 months
```

To reproduce the projected M for this configuration:

```bash
gpu-aware-sim scaling \
  --max-nodes 8 \
  --gpus-per-node 8 \
  --oversub 2 \
  --params 1.3e9
```

If the simulator's projected multiplier is much higher than 1.30×, that's
your upside; **do not budget against it until you have measured.**

## What you should NOT model

A list of failure modes we have seen people walk into when sizing this:

- **Stacking the multiplier with a utilization improvement.** Throughput
  improvement and utilization improvement are not independent — most of
  obuka's speedup *comes from* better utilization. You already counted it
  in `M`. Counting it again gets you a number that won't materialize.

- **Assuming the multiplier holds across model sizes.** Our 2.51× is on
  gpt-350m on 8× RTX 4090 with PCIe. Smaller models will be more
  comm-bound (good for obuka but with diminishing absolute throughput);
  much larger models with better intrinsic compute-to-comm ratios may
  see less.

- **Assuming linear scaling to 1000-GPU clusters.** The simulator's
  ceiling projections (6×+) come from extrapolation. They are useful for
  *ordering* options, not for sizing a contract.

- **Modelling FP8 throughput gains on pre-Ada hardware.** Pre-SM-8.9
  hardware silently falls back to BF16. FP8 contributes zero on
  A100, V100, T4, RTX 3090, MI200, Gaudi 1.

- **Ignoring re-tuning cost when the cluster changes.** If you swap
  fabric, change GPU mix, or change model architecture, the joint
  planner needs to rebuild profiles. Budget ~1 week of platform engineer
  time per major cluster change.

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
| FP8 alone (1× H100) | +1.16× step throughput, −14.3% peak mem | Calibration setup, SM ≥ 8.9 requirement |
| AGO alone (2× RTX 3090 PCIe) | within noise — too few GPUs for overlap to matter | Negligible |
| TAC alone | not isolated — single-node 8-GPU does not exercise the multi-fabric axis | — |
| All three (8× RTX 4090 PCIe) | +2.51× step throughput, −20% peak mem | Joint-planner warm-up window |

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

If measured-M is < 1.10×, it's not worth deploying obuka on that
workload + cluster combination — go re-read
[Where it fits](../adoption/where-it-fits.md). If it's > 1.30×, you have
a real budget delta worth scaling.

## Coordinator overhead

What obuka *costs* to run, in dollars-per-month terms:

| Item | Cost |
|---|---|
| Coordinator instance (1× small cloud VM) | ~$50–100/month |
| Agent processes (sidecar on each training node) | < 1% of GPU instance cost |
| Plan storage (sled state) | < 1 GB per cluster |
| Operator time (steady-state) | ~2 hours/month for monitoring |

For HA, multiply coordinator cost by 3 (Raft 3-node), which gets you
~$200–300/month plus a small operations overhead. Below cluster sizes
of ~32 GPUs, the HA coordinator is the largest fixed cost.

## Cross-references

- [Measured results](measured-results.md) — every JSON file referenced on this page, with links.
- [Where it fits](../adoption/where-it-fits.md) — three workload patterns and the multiplier band each lands in.
- [Integration checklist](../adoption/integration-checklist.md) — how to get from "interested" to "measured M" in one sprint.
- `crates/sim` and the `gpu-aware-sim` binary — the cost model whose projections are cited above. Same source of truth as the joint planner.
