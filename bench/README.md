# obuka-bench — vast.ai + Hetzner experiment harness

Provisions GPU instances on **vast.ai**, stages artefacts on **Hetzner object
storage** (S3-compatible), runs an experiment arm, collects results, and tears
the instance down. Built for the obuka MLSys co-design study (see
`../docs/research-plan.md`).

> **Cost safety first.** Every spending command defaults to **dry-run**. A real
> run needs the explicit `--live` flag, stays under a `--budget` cap, bounds each
> instance with `--max-lifetime`, and is backstopped by the `reap` command.

## Pieces

| Side | Files | Role |
|------|-------|------|
| Controller (this box) | `obuka_bench/{config,storage,vast,package,manifest,sweep,reaper,cli}.py` | plan + provision + collect + teardown |
| Instance (rented GPU) | `runner.py`, `onstart.sh` | bootstrap obuka, run the arm, upload results |
| Specs | `experiments/*.yaml` | ablation arms, model, world size, steps, seeds |

## Install

```bash
pip install -e bench           # installs the obuka-bench CLI (enough for dry-runs)
# for --live, status and reap, add the vast.ai CLI; with uv, from bench/:
uv sync --extra vastai         # vastai 1.15 with pillow 13 / cryptography 51 (locked)
# or with pip (keeps vastai's own pillow==12.2.0 / cryptography==49.0.0 pins):
pip install -e 'bench[vastai]'
```

Every vastai release pins `pillow==12.2.0` and `cryptography==49.0.0` exactly.
`bench/pyproject.toml` lifts those pins for uv with `[tool.uv]
override-dependencies`, because vastai 1.15 never imports `cryptography` and
imports PIL only in its invoice PDF renderer, which nothing else in vastai
loads. pip cannot apply that override, so prefer `uv sync --extra vastai`.

## Required environment (live runs only)

```bash
export VAST_API_KEY=...                       # vast.ai
export HETZNER_S3_ENDPOINT=https://fsn1.your-objectstorage.com
export HETZNER_S3_BUCKET=obuka-experiments
export HETZNER_S3_ACCESS_KEY=...
export HETZNER_S3_SECRET_KEY=...
export HETZNER_S3_REGION=fsn1
```

Dry-run needs none of these — develop and test the orchestration offline.

## Usage

```bash
obuka-bench package                                   # build bundle, print sha
obuka-bench run experiments/ablation_8xh100.yaml      # DRY-RUN plan (no spend)
obuka-bench run experiments/ablation_8xh100.yaml --live --budget 40 --max-lifetime 120
obuka-bench status                                    # list live instances
obuka-bench reap --kill-all --live                    # emergency teardown
```

## Teardown guarantees (defense in depth)

1. Per-arm `finally` destroys the instance after its results are collected.
2. `atexit` + SIGINT/SIGTERM handlers destroy all active instances if the
   controller exits or is interrupted.
3. The **reaper** reads instance records from object storage (the durable
   record of what is costing money) and destroys anything past `max_lifetime`,
   plus unrecorded orphans with `--kill-all`. Run it from cron as a safety net.
4. `onstart.sh` self-destructs the instance on exit if `VAST_API_KEY` is present.

## Flow

```
package ──> upload bundle ──> [per arm] pick cheapest offer ──> budget check
   │                                            │
   │                                            ▼
   │                              create instance ──> RECORD to object storage
   │                                            │
   │                                            ▼
   │                       onstart.sh: build obuka, run runner.py, upload results+done
   │                                            │
   ▼                                            ▼
analysis (offline)       <── results <── poll for done ──> destroy instance
```
