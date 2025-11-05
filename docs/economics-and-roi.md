# Economics & ROI

Quantifies the financial and energy impact of deploying the GPU-aware training stack. Use these formulas as a template; adjust with your actual baseline metrics.

## Key Metrics
- **Throughput gain:** 1.4×–1.7× step throughput from TAC + AGO + FP8 combined.
- **Cost reduction:** 30–50 % lower $/training run when gains translate into fewer GPU-hours.
- **Time-to-train:** 25–40 % shorter wall-clock for 7 B–100 B model runs.
- **Energy savings:** 20–30 % reduction in kWh per run assuming constant GPU efficiency.

## Baseline Assumptions
- GPU cluster: 512 × H100 SXM (700 W per GPU under load).
- Facility PUE: 1.15 (accounts for cooling + overhead).
- Baseline model: 70 B params, 4 k context, 40-day training run.
- Cloud cost: \$2.50 per GPU-hour (adjust per vendor contract).

## Example Calculation
| Parameter                           | Baseline             | Optimized (1.6× throughput) |
| ----------------------------------- | -------------------- | --------------------------- |
| Training time                       | 40 days              | 25 days                     |
| GPU-hours                           | 491,520              | 307,200                     |
| Cloud cost (\$2.50/hr)              | \$1.23 M             | \$0.77 M                    |
| Energy use (kWh)\*                  | 9,830 MWh            | 6,140 MWh                   |
| Energy cost (\$0.02/kWh)\*          | \$196 k              | \$123 k                     |
| Total savings                       | —                    | \$537 k/run                 |
| CO₂ avoided (0.4 kg/kWh)            | —                    | 1,476 t                     |

\*Energy calculations:  
`Power_per_GPU = 0.7 kW`  
`Cluster_power = GPUs × Power_per_GPU × PUE`  
`Energy = Cluster_power × Hours`

## Sensitivity Analysis
- Vary throughput gain (1.4×, 1.5×, 1.6×, 1.7×) to compute GPU-hour and cost deltas.
- Adjust GPU-hour pricing (on-prem vs cloud).
- Evaluate impact across model sizes (7 B, 30 B, 70 B). Smaller models see reduced absolute savings but similar percentage gains.

## Measurement Plan
1. Establish baselines: Collect step time, GPU utilization, GPU-hours, and energy consumption for representative runs.
2. Roll out features incrementally (TAC → AGO → FP8), logging throughput and energy after each stage.
3. Validate final combined run vs baseline; record improvements and confidence intervals.
4. Feed data into finance dashboards for quarterly planning.

## Reporting Template
- **Inputs:** GPU count, \$ per GPU-hour, baseline days, optimized days, energy price, PUE.
- **Outputs:** GPU-hours saved, \$ saved, kWh saved, CO₂ avoided.
- Use provided CSV templates (see spec) or integrate with internal BI systems.

## Considerations
- Include engineering cost (team-months) when calculating full ROI payback period.
- Revisit energy assumptions for facilities with different PUE or renewable offsets.
- When scheduling multiple concurrent runs, coordinate TAC planning to avoid topology contention that could dilute savings.
