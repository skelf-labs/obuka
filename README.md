# obuka — GPU-Aware Training Stack

[![CI](https://github.com/skelf-labs/obuka/actions/workflows/ci.yml/badge.svg)](https://github.com/skelf-labs/obuka/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.100.1-orange.svg)](rust-toolchain.toml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://python.org/)

Makes multi-GPU PyTorch training faster and lighter on memory without changing model code.

**obuka** is a control plane that co-tunes three knobs PyTorch DDP/FSDP users
normally tune in isolation — collective topology, gradient overlap, and FP8
precision — and pushes the resulting plan to a Python SDK that wraps the
training loop. Drop-in: no model code changes, no framework migration.

## Headline result

**2.51× training throughput and −20% peak memory** on 8× RTX 4090 (PCIe), gpt-350m, with all three features on (TAC + AGO + FP8, independent planning) against plain PyTorch DDP: 300.0 ms vs 753.0 ms per step. Receipt: [`receipts/measured/superadd_8x4090.json`](receipts/measured/superadd_8x4090.json).

**This is one run per arm (n = 1), on a rented shared host, and our own docs measure ±10–30% step-time noise on such hosts.** There is no repeat run, no no-op control (SDK attached, features off) and no single-feature arm on this host, so the 2.51× cannot yet be attributed to any one feature. The same three features under the joint planner, run once on a different host, measured 0.70×. Treat 2.51× as a single observation, not an expected speedup.

## What we have measured

Every row is **one run per arm**. Step-time noise on these rented hosts is ±10–30% ([compatibility](docs/compatibility.md#known-limitations)), so the 1.16× is inside the noise band until it is repeated.

| Setup | Arm | Step time | Throughput | Peak mem | Speedup |
|---|---|---:|---:|---:|---:|
| 1× H100 SXM, gpt-350m | baseline | 173.0 ms | 47\,341 tok/s | 16.88 GB | 1.00× |
| 1× H100 SXM, gpt-350m | **+FP8 (144 layers swapped)** | 149.5 ms | 54\,794 tok/s | 14.46 GB | **1.16×, −14% memory** |
| 8× RTX 4090 (PCIe), gpt-350m | baseline | 753.0 ms | 87\,033 tok/s | 18.04 GB | 1.00× |
| 8× RTX 4090 (PCIe), gpt-350m | **+TAC +AGO +FP8** | 300.0 ms | 218\,427 tok/s | 14.43 GB | **2.51×, −20% memory** |

Raw run JSON (with run IDs you can re-pull from object storage) is in
[`receipts/measured/`](receipts/measured/), copied with SHA256s and provenance from
the paper repo ([`receipts/SOURCES.md`](receipts/SOURCES.md)). Every number is in
[CLAIMS.md](CLAIMS.md). Reproduce with `obuka-bench run bench/experiments/<file>.yaml --live …`
(needs rented GPUs).

**At larger scale** (a projection, not a measurement), the cost-model shared by the joint planner and the
`gpu-aware-sim` binary projects a 6.72× super-additive speedup on a 64-GPU /
2× oversubscribed cluster (baseline → all-joint). We have not rented
infrastructure of that scale; reproduce the projection with
`gpu-aware-sim ablation --nodes 8 --oversub 2 --params 1.3e9`
([local re-run](receipts/sim-projection/ablation_64gpu_oversub2.local-3bbf101.csv) matches the archived projection).

## Try it on a CPU (no GPU needed)

```bash
git clone https://github.com/skelf-labs/obuka.git && cd obuka
./scripts/doctor.sh                       # checks Rust, cargo, and the build libraries
cargo run --release -p gpu-aware-sim -- ablation --nodes 8 --oversub 2 --params 1.3e9
```

The last command prints the cost model's projected speedup for each feature combination
on a 64-GPU, 2× oversubscribed cluster (all-joint: 6.72×). These are projections, not
measurements.

## What doesn't work yet

- **The headline speedups are single runs.** Each arm ran once (`seeds: [0]`) on shared vast.ai hosts with ±10–30% step-time noise. The 1.16× FP8 win on 1× H100 is inside that band. No arm has a repeat, a spread, or a no-op control.
- **The 2.51× is not attributed.** There are no single-feature arms on the 8× RTX 4090 host. The paper notes call it "dominated by FP8", but FP8 alone measured 1.16× on an H100, so that attribution is a hypothesis.
- **The joint planner has not shown a win.** Its only live run measured 0.70× (1077.8 ms/step, final loss 1.20) on a different host from the 2.51× run. It also uses a default 1.3 B-parameter profile because `bench/runner.py` does not push the real model size, and the bucket list it delivers to the SDK is empty.
- **AGO alone gave no speedup** on 2× RTX 3090 PCIe (0.996×, a null result).
- **AMD FP8 is simulated.** `python/gpu_aware/fp8.py:_apply_amd_fp8` clamps to the E4M3 range in full precision; it gives no speedup. FP8 is real only on NVIDIA Ada/Hopper via Transformer Engine.
- **FSDP overlap is a no-op** (`configure_fsdp_overlap` is `pass`); AGO helps DDP only.
- **`nn.MultiheadAttention` blocks FP8 on Q/K/V**: its fused projection is a `Parameter`, not a `Linear`.
- **No multi-node run.** The bench harness provisions single-node hosts only; every multi-node and 64-GPU number is a cost-model projection.
- **Security defaults:** plan-signing keys are stored unencrypted, and the HTTP write API is unauthenticated unless `coordinator.api_key` is set.
- **The runs are not tied to a commit.** The receipts predate this repo's move to Skelf Labs and do not record the obuka commit used; the NGC image is pinned by tag, not digest.
- **CI on GitHub** is blocked for private repos by org billing; the latest full run is local: [`receipts/ci/2026-12-17-3bbf101.log`](receipts/ci/2026-12-17-3bbf101.log).

Full list: [docs/compatibility.md, Known limitations](docs/compatibility.md#known-limitations).

## Where obuka fits commercially

You're an **ML platform engineering team**, you have a PyTorch training stack
on ≥8 GPUs (Ada / Hopper for FP8), your training jobs are
communication-bottlenecked, and a re-tune is cheaper than swapping frameworks.
For who this is and isn't for, vs DeepSpeed/Megatron/raw NCCL+TE, and a
one-sprint integration checklist, see
[Adoption →](documentation/docs/adoption/index.md). For paid help with
multi-node fabric setup, planner tuning, or DeepSpeed/Megatron migration,
see [Getting help](documentation/docs/adoption/getting-help.md).

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Coordinator   │────▶│     Agent       │────▶│  Python Job     │
│  (1 per cluster)│     │  (1 per node)   │     │(training process)│
└─────────────────┘     └─────────────────┘     └─────────────────┘
        │                       │                       │
        ▼                       ▼                       ▼
   HTTP API              NNG (encrypted)           IPC Socket
   Port 8080             Port 9000                /tmp/gpu-aware.ipc
```

**Components:**
- **Coordinator**: Central control plane with Raft consensus, plan generation, and HTTP API
- **Agent**: Per-node daemon that discovers GPUs, communicates with coordinator, exposes IPC
- **Python SDK**: Training framework integration via IPC socket

## Quick Start

### Prerequisites

- Linux (Ubuntu 20.04+ or RHEL 8+)
- For building from source: Rust **1.100.1** (pinned in `rust-toolchain.toml`) + `libclang-dev libssl-dev pkg-config cmake`; `./scripts/doctor.sh` checks them
- For real GPU runs: NVIDIA GPUs with drivers 525+ and CUDA 12.4+
- For **FP8** specifically: Ada Lovelace (RTX 4090, L40, …) or Hopper (H100) GPUs — anything below SM 8.9 will be auto-detected and FP8 is skipped cleanly. See [docs/compatibility.md](docs/compatibility.md) for the full hardware/image/distributed-config matrix.

### Option A — Pre-built containers (recommended)

Each tagged release publishes images to GitHub Container Registry:

```bash
# Coordinator
docker pull ghcr.io/skelf-labs/obuka-coordinator:latest

# Per-node agent
docker pull ghcr.io/skelf-labs/obuka-agent:latest

# Offline sweep simulator (no GPU needed)
docker pull ghcr.io/skelf-labs/obuka-sim:latest
```

### Option B — Build from source

```bash
git clone https://github.com/skelf-labs/obuka.git
cd obuka

# One-time setup for the coordinator's embedded dashboard
mkdir -p dashboard/dist && echo '<!doctype html>' > dashboard/dist/index.html

# Build release binaries (coordinator + agent + sim, ~5 min on 8 cores)
cargo build --release --workspace

ls target/release/{gpu-aware-coordinator,gpu-aware-agent,gpu-aware-sim}
```

### Option C — Python SDK only

```bash
pip install -e python/[dev]
# Optional: FP8 support on NVIDIA Hopper
pip install transformer-engine
```

### Run Coordinator

```bash
# Create config
cat > coordinator.toml << 'EOF'
node_id = "coordinator-1"

[coordinator]
admin_addr = "0.0.0.0:8080"
nng_addr = "tcp://0.0.0.0:9000"

[storage]
data_dir = "/var/lib/gpu-aware/coordinator"

[tac]
enabled = true

[ago]
enabled = true

[fp8]
enabled = true
EOF

# Run
./target/release/gpu-aware-coordinator --config coordinator.toml serve
```

### Run Agent

```bash
# Create config
cat > agent.toml << 'EOF'
node_id = "gpu-node-1"

[agent]
coordinator_addr = "tcp://coordinator:9000"
ipc_path = "/tmp/gpu-aware.ipc"

[storage]
data_dir = "/var/lib/gpu-aware/agent"
EOF

# Run
./target/release/gpu-aware-agent --config agent.toml run
```

### Verify

```bash
# Check coordinator health
curl http://localhost:8080/healthz

# Check status
curl http://localhost:8080/status

# List connected agents
curl http://localhost:8080/api/v1/agents
```

## Testing

```bash
# Build debug binaries (required for tests)
cargo build

# Run all tests
cargo test

# Run integration tests
cargo test --test agent_coordinator_test
cargo test --test ffi_test
cargo test --test e2e_test

# Run with visible output
cargo test -- --nocapture
```

**Test Coverage:**
- 6 agent-coordinator integration tests
- 8 FFI/IPC server tests
- 5 end-to-end training simulation tests
- 15 HTTP API tests

## Repo map

| Path | What it is |
|---|---|
| `crates/coordinator/` | Coordinator binary: Raft consensus, planners (TAC, AGO, FP8, joint), HTTP API, embedded dashboard |
| `crates/agent/` | Per-node agent binary: GPU discovery, NNG link to the coordinator, IPC server for the SDK |
| `crates/common/`, `crates/protocol/` | Shared types and config; NNG protocol messages and plans |
| `crates/costmodel/` | Analytical step-time model shared by the joint planner and the simulator |
| `crates/sim/` | `gpu-aware-sim`: CPU-only sweep simulator that produces the projections |
| `python/` | Python SDK (`gpu_aware`) that wraps the training loop; `uv.lock` pins its dependencies |
| `bench/` | `obuka-bench`: rented-GPU benchmark harness and `experiments/*.yaml` that produced the receipts; `uv.lock` |
| `tests/` | Rust integration tests that start real coordinator and agent binaries |
| `dashboard/` | Vue.js monitoring dashboard (built into the coordinator) |
| `docs/` | Design, operations and compatibility docs |
| `documentation/` | MkDocs site, including the measured-results ledger |
| `deploy/` | Helm chart, Kubernetes manifests, Prometheus config |
| `scripts/` | `doctor.sh` (toolchain check), TLS cert generation, local Raft-cluster test |
| `examples/` | Example training scripts using the SDK |
| `receipts/` | Measured run JSON, simulator projections, local CI logs, provenance and SHA256s |
| `Dockerfile`, `docker-compose.yml` | Container build and local stack |
| `CLAIMS.md` | Every number in the README and docs, with evidence |
| `CITATION.cff` | How to cite this repo |
| `rust-toolchain.toml`, `Cargo.lock` | Pinned Rust 1.100.1 and locked Rust dependencies |

## Documentation

### Getting Started
- [Overview](docs/overview.md) — Executive and technical summary
- [System Architecture](docs/system-architecture.md) — Control plane design
- [**Hardware & Software Compatibility**](docs/compatibility.md) — Supported GPUs, images, distributed configs, and known limitations

### Operations
- [Deployment Guide](docs/deployment.md) — Production deployment
- [Configuration Reference](docs/configuration.md) — All configuration options
- [Security Guide](docs/security.md) — Authentication and encryption
- [API Reference](docs/api-reference.md) — HTTP and NNG APIs
- [Troubleshooting](docs/troubleshooting.md) — Common issues and solutions

### Features
- [Topology-Aware Collectives](docs/topology-aware-comms.md) — TAC design
- [Async Gradient Overlap](docs/async-gradient-overlap.md) — AGO architecture
- [FP8 Unification](docs/fp8-unification.md) — Cross-vendor FP8 policy

### Development
- [Testing Guide](docs/testing.md) — Running and writing tests
- [Implementation Plan](docs/implementation-plan.md) — Roadmap and milestones
- [Research Plan](docs/research-plan.md) — Validation priorities

## Features

### Topology-Aware Collectives (TAC)
Automatically aligns communication patterns with real cluster topology to eliminate cross-switch hotspots and optimize collective operations.

### Async Gradient Overlap (AGO)
Overlaps reduce-scatter/all-gather with backprop and optimizer steps to maximize GPU utilization and hide communication latency.

### Unified FP8 Precision
Standardizes safe FP8 usage with automated calibration, fallbacks, and numerics guardrails. Real FP8 compute runs on NVIDIA Ada/Hopper via Transformer Engine; the AMD path is simulated in full precision (no speedup yet).

## Contributing

1. Read `docs/overview.md` for the high-level narrative
2. Review `docs/system-architecture.md` for control plane design
3. Run tests before submitting changes: `cargo test`
4. Follow existing code style and add tests for new features

### Before Starting
- Share target cluster specs (GPU SKU, network fabric, scheduler)
- Validate FP8 numerics on a 1–7B reference model
- File issues when new vendor kernels or topologies appear

## Reproducibility pins

- Rust 1.100.1 (`rust-toolchain.toml`, also used by CI); Rust dependencies locked in `Cargo.lock`; Python dependencies locked in `python/uv.lock` and `bench/uv.lock`.
- Benchmark image: NGC `nvcr.io/nvidia/pytorch:24.07-py3`, pinned by tag only (no digest recorded for the 2026-06-11 runs).
- Seeds: the experiment YAMLs behind the receipts use `seeds: [0]` (one run per arm); `ablation_8xh100.yaml` lists `[0, 1, 2]` but has not been run live.

## License

MIT. Cite with [CITATION.cff](CITATION.cff). obuka is a Skelf Labs project.

---

Questions? Open an issue with your cluster configuration (model size, GPU count, baseline throughput) and we'll provide tailored ROI projections and recommended settings.
