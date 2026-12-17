# Where these receipts come from

## `measured/` and `sim-projection/*.json`

Copied unchanged on 2026-12-17 from the paper repository, which is private and outside the skelf-labs organisation, so readers of this repo could not check the headline before.

- Source: `github.com/sarkar-dipankar/obuka-paper`, branch `master`, commit `ad1abddc227433e236a09a648cb6cc8005ba1587` (2026-06-13), paths `results/measured/*.json` and `results/sim-projection/*.json`. Every file was last changed in that commit.
- Method: read-only `gh api repos/sarkar-dipankar/obuka-paper/contents/<path>?ref=<commit>` with the raw media type. Nothing in the source repo was changed.
- Integrity: SHA256 of each file is in [`SHA256SUMS`](SHA256SUMS) (`sha256sum -c SHA256SUMS` from this directory). The hashes match the bytes served by the source repo at that commit.
- The runs themselves (2026-06-11) were made with `obuka-bench run bench/experiments/<file>.yaml --live` on rented vast.ai hosts, in the NGC image `nvcr.io/nvidia/pytorch:24.07-py3` (pinned by tag, not by digest). The obuka commit used for each run is **not recorded** in the JSON files; the runs predate the move to this organisation. Raw per-run `result.json` files went to object storage under the run IDs inside each JSON; they are not in git.

| File | Experiment | Runs per arm |
|---|---|---|
| `measured/superadd_8x4090.json` | 8× RTX 4090 PCIe: baseline, TAC+AGO+FP8 independent (2.51×), same features with the joint planner on a different host (0.70×) | 1 |
| `measured/fp8_1xh100_v6_full.json` | 1× H100 SXM: FP8 on all 144 Linear layers (1.16×) | 1 |
| `measured/fp8_1xh100_v5.json` | 1× H100 SXM: FP8 on the 72 MLP layers only (1.10×) | 1 |
| `measured/ago_2gpu_rtx3090.json` | 2× RTX 3090 PCIe: AGO (0.996×, null) | 1 |
| `measured/calibration_baseline.json` | Baseline step time on H100, A100, RTX 4090, RTX A6000 | 1 per GPU type |
| `sim-projection/ablation_64gpu_oversub2.json` | Cost-model projection, 64 GPUs, 2× oversubscribed (6.72× all-joint) | model output |
| `sim-projection/ablation_8xh100.json` | Cost-model projection, 8× H100 | model output |
| `sim-projection/scaling.json` | Cost-model scaling sweep | model output |

## `sim-projection/ablation_64gpu_oversub2.local-3bbf101.csv`

Regenerated in this repo on 2026-12-17 with `gpu-aware-sim ablation --nodes 8 --oversub 2 --params 1.3e9` at commit `3bbf101` on an x86_64 CPU. Every arm matches the archived JSON to 4 decimal places, so the 6.72× projection reproduces from source.

## `ci/`

Local replays of `.github/workflows/ci.yml` (GitHub Actions is blocked for private repos by org billing), made with [`ci/run-ci-local.sh`](ci/run-ci-local.sh):

| Log | Commit | Result |
|---|---|---|
| `ci/2026-12-17-c4f3c07.log` | `c4f3c07` (Dependabot head) | all jobs pass except 7 Rust integration tests (Raft leader not yet elected on a loaded host) |
| `ci/2026-12-17-9152566.log` | `9152566` (waits for leader) | 1 integration test fails (port taken: "Address in use") |
| `ci/2026-12-17-3bbf101.log` | `3bbf101` (retries startup) | **all 7 jobs pass**: 86 Rust tests, 38 Python tests, ruff, clippy, fmt, release build, bench dry-run |
