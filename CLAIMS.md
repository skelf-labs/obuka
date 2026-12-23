# Claim ledger

Every number in the README and the measured-results page, with its evidence. Receipts live in [`receipts/`](receipts/); their origin and SHA256s are in [`receipts/SOURCES.md`](receipts/SOURCES.md).

**Read this first.** Every GPU measurement below is **one run per arm** (`seeds: [0]`) on a rented, shared vast.ai host, where our own docs report ±10–30% step-time noise ([`docs/compatibility.md`](docs/compatibility.md#known-limitations)). None has a repeat, a spread or a no-op control. The baseline arms run in FP32/TF32 without autocast, not BF16, and the model is a synthetic stack of transformer blocks on a fixed random input (`bench/runner.py`). At the current commit the agent cannot parse the coordinator's plans, so TAC rings and AGO buckets do not reach the SDK, and the "independent"/"joint" planner label is not passed to the coordinator; see the README's "What doesn't work yet". Treat the feature lists below as what each arm requested, not what is known to have acted. The obuka commit used for the GPU runs was not recorded; the runs were made on 2026-06-11 with the `bench/experiments/*.yaml` configs in the NGC image `nvcr.io/nvidia/pytorch:24.07-py3` (tag only, no digest).

## Measured on GPUs (single runs)

| Claim | Where | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|---|
| **2.51×** throughput, **−20.0%** peak memory: 300.0 ms vs 753.0 ms/step, 218,427 vs 87,033 tok/s, 14.43 vs 18.04 GB | README (Headline, table), measured-results | [`receipts/measured/superadd_8x4090.json`](receipts/measured/superadd_8x4090.json), run `obuka-superadd-8gpu-f63ecc70` | `obuka-bench run bench/experiments/superadd_8gpu.yaml --live` | not recorded | 8× RTX 4090, PCIe, vast.ai shared host |
| Joint planner, same features: 0.70× (1077.8 ms/step, 60,806 tok/s, 17.96 GB, final loss 1.20), different host | README (Headline, table, What doesn't work yet), measured-results | same file, run `obuka-superadd-8gpu-joint-03ef733b` | `obuka-bench run bench/experiments/superadd_8gpu_joint_only.yaml --live` | not recorded | 8× RTX 4090, different vast.ai host |
| FP8 on 144 Linear layers: **1.16×**, −14.3% memory (149.5 vs 173.0 ms; 54,794 vs 47,341 tok/s; 14.46 vs 16.88 GB) | README table, measured-results, `docs/compatibility.md` | [`receipts/measured/fp8_1xh100_v6_full.json`](receipts/measured/fp8_1xh100_v6_full.json), run `obuka-fp8-1xh100-c0c5e805` | `obuka-bench run bench/experiments/fp8_1xh100.yaml --live` | not recorded | 1× H100 SXM, vast.ai |
| FP8 on 72 MLP layers: 1.10×, −13.3% memory | measured-results | [`receipts/measured/fp8_1xh100_v5.json`](receipts/measured/fp8_1xh100_v5.json), run `obuka-fp8-1xh100-3ab24022` | same | not recorded | 1× H100 SXM, vast.ai |
| AGO: 0.996× (null): 1466.0 vs 1460.0 ms/step, 11,176 vs 11,222 tok/s, 20.46 GB both | README (table, What doesn't work yet), measured-results | [`receipts/measured/ago_2gpu_rtx3090.json`](receipts/measured/ago_2gpu_rtx3090.json), run `obuka-ago-2gpu-42367689` | `obuka-bench run bench/experiments/ago_2gpu.yaml --live` | not recorded | 2× RTX 3090, PCIe, vast.ai |
| Baseline step time: H100 173.0 ms, A100 328.3 ms, RTX 4090 443.6 ms, RTX A6000 780.0 ms; ratios 0.527 / 0.390 / 0.222; cost per million tokens $0.0110 / $0.0079 / $0.0060 / $0.0110 | measured-results | [`receipts/measured/calibration_baseline.json`](receipts/measured/calibration_baseline.json) | `obuka-bench run bench/experiments/baseline_calibration.yaml --live` | not recorded | 1 GPU of each type, vast.ai |

## Projections (cost model, not measured)

| Claim | Where | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|---|
| 6.72× all-joint (6.26× all-independent; TAC 2.77×, AGO 1.17×, FP8 1.89× alone) on 64 GPUs, 2× oversubscribed | README, measured-results, `docs/research-plan.md` | [`receipts/sim-projection/ablation_64gpu_oversub2.json`](receipts/sim-projection/ablation_64gpu_oversub2.json); reproduced exactly: [`ablation_64gpu_oversub2.local-3bbf101.csv`](receipts/sim-projection/ablation_64gpu_oversub2.local-3bbf101.csv) | `cargo run --release -p gpu-aware-sim -- ablation --nodes 8 --oversub 2 --params 1.3e9` | `3bbf101` | x86_64 CPU |
| Simulator predicted 1.62× for FP8 on 1× H100 (measured 1.16×) | measured-results | `fp8_1xh100_v6_full.json` (`simulator_predicted_speedup`) | — | not recorded | — |
| 8× H100 ablation and scaling sweep | `docs/` | [`receipts/sim-projection/ablation_8xh100.json`](receipts/sim-projection/ablation_8xh100.json), [`scaling.json`](receipts/sim-projection/scaling.json) | `gpu-aware-sim ablation ...`, `gpu-aware-sim scaling ...` | not recorded | — |

## Measured on CPU (tests)

| Claim | Where | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|---|
| All 7 CI jobs pass: 86 Rust tests, 38 Python tests, clippy, fmt, ruff, release build, bench dry-run | README (What doesn't work yet) | [`receipts/ci/2026-12-17-3bbf101.log`](receipts/ci/2026-12-17-3bbf101.log); at 0.1.1 from a fresh public clone without `dashboard/dist`: [`receipts/ci/2026-12-23-d63f974.log`](receipts/ci/2026-12-23-d63f974.log) | `bash receipts/ci/run-ci-local.sh <fresh clone>` | `3bbf101`, `d63f974` | x86_64 Ubuntu 26.04, no GPU |
| 6 agent-coordinator, 8 FFI/IPC, 5 end-to-end, 15 HTTP API integration tests | README (Testing) | same log (`test result` per target; plus 3 load tests) | same | `3bbf101` | same |
| The CPU quickstart works from a fresh clone in about 30 s | README (Try it on a CPU) | [`receipts/ci/2026-12-17-quickstart-cpu.log`](receipts/ci/2026-12-17-quickstart-cpu.log), [`receipts/ci/2026-12-23-quickstart-cpu-d63f974.log`](receipts/ci/2026-12-23-quickstart-cpu-d63f974.log) (12.5 s build) | the three commands in the README | `3bbf101` + `scripts/doctor.sh`, `d63f974` | same |

## Not results

| Claim | Where | What it is |
|---|---|---|
| ±10–30% step-time noise on shared hosts | README, `docs/compatibility.md` | operator observation; no measurement file |
| 1.4×–1.7× throughput, 25–40% shorter wall-clock, 30–50% cost savings on 32+ GPUs | `docs/overview.md` | design targets from before any run; never measured |
| 10–25% FP8 throughput improvement vs BF16 | `docs/fp8-unification.md` | design goal; the measured FP8 numbers are the 1.10× and 1.16× rows above |
| "~5 min on 8 cores" release build | README (Option B) | rough timing, not recorded |
| NVIDIA drivers 525+, CUDA 12.4+, SM 8.9+ for FP8 | README (Prerequisites) | requirements |
