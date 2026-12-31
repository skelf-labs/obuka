<p align="center">
  <img src="docs/assets/logo.svg" alt="obuka" width="120" height="120">
</p>

<h1 align="center">obuka</h1>

<p align="center">
  <strong>Makes multi-GPU PyTorch training faster and lighter on memory without changing model code.</strong>
</p>

<p align="center">
  <a href="https://github.com/skelf-labs/obuka/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/skelf-labs/obuka/ci.yml?branch=main&style=flat-square&logo=github" alt="CI"></a>
  <a href="https://skelf-labs.github.io/obuka/"><img src="https://github.com/skelf-labs/obuka/actions/workflows/docs.yml/badge.svg" alt="docs"></a>
  <a href="https://github.com/skelf-labs/obuka/releases"><img src="https://img.shields.io/github/v/release/skelf-labs/obuka?style=flat-square" alt="Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="License: MIT"></a>
  <a href="rust-toolchain.toml"><img src="https://img.shields.io/badge/rust-1.100.1-orange?style=flat-square&logo=rust" alt="Rust 1.100.1"></a>
  <a href="python/pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"></a>
</p>

<p align="center">
  <a href="#try-it-on-a-cpu-no-gpu-needed"><b>Quickstart</b></a> •
  <a href="CLAIMS.md">Claims</a> •
  <a href="#what-doesnt-work-yet">What doesn't work yet</a> •
  <a href="https://skelf-labs.github.io/obuka/"><b>Docs</b></a> •
  <a href="https://github.com/skelf-labs/obuka/issues">Issues</a> •
  <a href="https://github.com/skelf-labs">Skelf Labs</a>
</p>

**Integrations:** PyTorch DDP through the Python SDK (FSDP overlap is not implemented yet, [#34](https://github.com/skelf-labs/obuka/issues/34)) · [PyTorch Lightning and Hugging Face `Trainer` callbacks](documentation/docs/adoption/framework-callbacks.md) (CPU-tested with the mock agent; GPU path not yet run) · a Helm chart, Kubernetes manifests and a Prometheus config in [`deploy/`](deploy). **Contribute:** [distributed training engineer track](https://github.com/orgs/skelf-labs/discussions/20) · [good first issues](https://github.com/skelf-labs/obuka/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) · [all tracks](https://github.com/orgs/skelf-labs/discussions/26)

---

**obuka** is a communication and precision layer for large-scale training. A
fault-tolerant Rust control plane (a coordinator per cluster, an agent per node)
plans three things that PyTorch DDP/FSDP users normally tune separately: which
collective algorithm and topology to use (TAC), how gradient communication
overlaps with backprop (AGO), and which layers run in FP8. A Python SDK applies
the plan inside your training loop. There is also a rented-GPU benchmark
harness, a CPU-only simulator and a web dashboard.

## Headline result

**2.51× training throughput and −20% peak memory** on 8× RTX 4090 (PCIe), gpt-350m, with all three features requested (TAC + AGO + FP8) against plain PyTorch DDP in FP32: 300.0 ms vs 753.0 ms per step. Receipt: [`receipts/measured/superadd_8x4090.json`](receipts/measured/superadd_8x4090.json).

**This is one run per arm (n = 1), on a rented shared host, where we have seen ±10–30% step-time noise between runs.** There is no repeat run, no no-op control (SDK attached, features off) and no single-feature arm on this host, so the 2.51× cannot yet be attributed to any one feature; at this commit the TAC and AGO plans do not even reach the SDK, and the baseline is FP32 rather than BF16 (see [What doesn't work yet](#what-doesnt-work-yet)). The same three features under the joint planner, run once on a different host, measured 0.70×. Treat 2.51× as a single observation, not an expected speedup.

## What we have measured

Every row is **one run per arm**. Step-time noise on these rented hosts is ±10–30% ([compatibility](docs/compatibility.md#known-limitations)), so the 1.16× is inside the noise band until it is repeated.

| Setup | Arm | Step time | Throughput | Peak mem | Speedup |
|---|---|---:|---:|---:|---:|
| 1× H100 SXM, gpt-350m | baseline | 173.0 ms | 47\,341 tok/s | 16.88 GB | 1.00× |
| 1× H100 SXM, gpt-350m | **+FP8 (144 layers swapped)** | 149.5 ms | 54\,794 tok/s | 14.46 GB | **1.16×, −14% memory** |
| 8× RTX 4090 (PCIe), gpt-350m | baseline | 753.0 ms | 87\,033 tok/s | 18.04 GB | 1.00× |
| 8× RTX 4090 (PCIe), gpt-350m | **+TAC +AGO +FP8** | 300.0 ms | 218\,427 tok/s | 14.43 GB | **2.51×, −20% memory** |
| 8× RTX 4090 (PCIe), gpt-350m, different host | +TAC +AGO +FP8, joint planner | 1077.8 ms | 60\,806 tok/s | 17.96 GB | 0.70× (slower) |
| 2× RTX 3090 (PCIe), gpt-350m | baseline | 1460.0 ms | 11\,222 tok/s | 20.46 GB | 1.00× |
| 2× RTX 3090 (PCIe), gpt-350m | +AGO | 1466.0 ms | 11\,176 tok/s | 20.46 GB | 0.996× (null) |

Raw run JSON (with the run IDs each arm recorded) is in
[`receipts/measured/`](receipts/measured/), with SHA256s and provenance in
[`receipts/SOURCES.md`](receipts/SOURCES.md). Every number is in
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
- **The 2.51× is not attributed.** There are no single-feature arms on the 8× RTX 4090 host. Our run notes call it "dominated by FP8", but FP8 alone measured 1.16× on an H100, so that attribution is a hypothesis ([#37](https://github.com/skelf-labs/obuka/issues/37)).
- **The baseline is not mixed precision.** `bench/runner.py` builds the model in FP32 and the baseline arm runs without autocast (the NGC image enables TF32 by default). So the 1.16× and 2.51× compare FP8 GEMMs against FP32/TF32 GEMMs, not against the BF16 autocast most training jobs already use. A BF16 baseline arm is needed before either number can be read as a speedup over normal practice ([#24](https://github.com/skelf-labs/obuka/issues/24), [#36](https://github.com/skelf-labs/obuka/issues/36)).
- **The benchmark model is synthetic.** "gpt-350m" in `bench/runner.py` is 24 transformer blocks (302 M parameters) fed one fixed random tensor with a placeholder loss (`out.pow(2).mean()`); there is no embedding, LM head or data. The final losses in the receipts say nothing about training quality.
- **The coordinator's plans do not reach the SDK.** The coordinator serialises its planner structs (`crates/coordinator/src/planner/{tac,ago,fp8}.rs`), but the agent parses the bytes as the differently shaped `gpu_aware_protocol::plans` structs (`crates/agent/src/ffi.rs`) and swallows the parse error. At this commit the SDK therefore receives no TAC rings (so `nccl_env_from_plan` sets no NCCL variables), no AGO buckets (DDP keeps its 25 MB default) and a disabled FP8 policy (the bench runner forces FP8 on regardless). The receipts do not record which commit ran, so which of the three features actually acted in the 2.51× arm is not established; with this code it would be FP8 plus the AGO comm hook. Tracked in [#26](https://github.com/skelf-labs/obuka/issues/26).
- **The "independent" and "joint" arms are not configured differently.** `bench/runner.py` records `OBUKA_PLANNER`, but nothing passes it to the coordinator, which always plans jointly (`crates/coordinator/src/state.rs`). The 2.51× ("independent") and 0.70× ("joint") arms differ by host, not by planner ([#28](https://github.com/skelf-labs/obuka/issues/28)).
- **The joint planner has not shown a win.** Its only live run measured 0.70× (1077.8 ms/step, final loss 1.20) on a different host from the 2.51× run. It also uses a default 1.3 B-parameter profile because `bench/runner.py` does not push the real model size ([#35](https://github.com/skelf-labs/obuka/issues/35)). Its FP8 assumption follows `[fp8].enabled`. Only the AGO bucket is co-tuned; the modeled collective is not applied to TAC, which keeps its independently generated rings, trees and hierarchy. Predicted speedup describes the full modeled decision, not the applied plans.
- **AGO alone gave no speedup** on 2× RTX 3090 PCIe (0.996×, a null result).
- **AMD FP8 is simulated.** `python/gpu_aware/fp8.py:_apply_amd_fp8` clamps to the E4M3 range in full precision; it gives no speedup. FP8 is real only on NVIDIA Ada/Hopper via Transformer Engine.
- **FSDP overlap is a no-op** (`configure_fsdp_overlap` is `pass`); AGO helps DDP only ([#34](https://github.com/skelf-labs/obuka/issues/34)).
- **`nn.MultiheadAttention` blocks FP8 on Q/K/V**: its fused projection is a `Parameter`, not a `Linear`.
- **No multi-node run.** The bench harness provisions single-node hosts only; every multi-node and 64-GPU number is a cost-model projection.
- **Security defaults:** plan-signing keys are stored unencrypted, and the HTTP write API is unauthenticated unless `coordinator.api_key` is set.
- **The runs are not tied to a commit.** The receipts predate this repo's move to Skelf Labs and do not record the obuka commit used; the NGC image is pinned by tag, not digest.
- **Older CI receipts are local replays.** GitHub Actions was blocked while the repo was private. CI now runs on GitHub for every push; the 0.1.1 local replay from a fresh public clone is [`receipts/ci/2026-12-23-d63f974.log`](receipts/ci/2026-12-23-d63f974.log).
- **The container images are not public.** The release workflow builds images only on a manual run, and the images built for 0.1.0 are private. Build from source (Option B) for now.
- **The Vue dashboard is not built by CI.** Without `dashboard/dist/` the coordinator serves a simple built-in page; build the full dashboard with `cd dashboard && npm ci && npm run build` before `cargo build`.

Full list: [docs/compatibility.md, Known limitations](docs/compatibility.md#known-limitations).

## Where obuka fits commercially

You're an **ML platform engineering team**, you have a PyTorch training stack
on ≥8 GPUs (Ada / Hopper for FP8), your training jobs are
communication-bottlenecked, and a re-tune is cheaper than swapping frameworks.
For who this is and isn't for, vs DeepSpeed/Megatron/raw NCCL+TE, and a
one-sprint integration checklist, see
[Adoption →](https://skelf-labs.github.io/obuka/adoption/). For paid help with
multi-node fabric setup, planner tuning, or DeepSpeed/Megatron migration,
see [Getting help](https://skelf-labs.github.io/obuka/adoption/getting-help/).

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

### Option A — Pre-built containers

Maintainers publish images to GitHub Container Registry by running the release
workflow by hand. **The images are not public yet**, so these pulls fail for
now; use Option B.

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

./scripts/doctor.sh   # checks Rust, cargo and the build libraries

# Optional: build the Vue dashboard so the coordinator embeds it.
# Without it the coordinator serves a built-in fallback page.
# (cd dashboard && npm ci && npm run build)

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

Setting `[tac]`, `[ago]` or `[fp8]` `enabled = false` suppresses that feature's
plans. Feature-specific TAC/AGO fetches through the agent report a disabled error;
the FP8 policy reports `enabled: false`. Bulk plan fetches return enabled plans only.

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
| `documentation/` | MkDocs site published to https://skelf-labs.github.io/obuka/, including the measured-results ledger |
| `deploy/` | Helm chart, Kubernetes manifests, Prometheus config |
| `scripts/` | `doctor.sh` (toolchain check), TLS cert generation, local Raft-cluster test |
| `examples/` | Example training scripts using the SDK |
| `receipts/` | Measured run JSON, simulator projections, local CI logs, provenance and SHA256s |
| `Dockerfile`, `docker-compose.yml` | Container build and local stack |
| `CLAIMS.md` | Every number in the README and docs, with evidence |
| `CITATION.cff` | How to cite this repo |
| `rust-toolchain.toml`, `Cargo.lock` | Pinned Rust 1.100.1 and locked Rust dependencies |

## Documentation

The documentation site is **[skelf-labs.github.io/obuka](https://skelf-labs.github.io/obuka/)**
(built from [`documentation/`](documentation) with MkDocs; it includes the
[measured results](https://skelf-labs.github.io/obuka/reference/measured-results/),
the [claims ledger](https://skelf-labs.github.io/obuka/project/claims/) and a
[generated Python API reference](https://skelf-labs.github.io/obuka/reference/python-api/)).
The design notes below live in [`docs/`](docs).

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
- [FP8 Unification](docs/fp8-unification.md) — FP8 policy design (real FP8 on NVIDIA Ada/Hopper only today)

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

Start with [CONTRIBUTING.md](CONTRIBUTING.md). Issues labelled
[good first issue](https://github.com/skelf-labs/obuka/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
are scoped for a first PR and none of them need a GPU. The research reruns that
need rented GPUs are labelled `help wanted` and `benchmark`.

When you report a performance result, include your cluster specs (GPU SKU,
network fabric, scheduler) and the experiment YAML you ran.

## Reproducibility pins

- Rust 1.100.1 (`rust-toolchain.toml`, also used by CI); Rust dependencies locked in `Cargo.lock`; Python dependencies locked in `python/uv.lock` and `bench/uv.lock`.
- Benchmark image: NGC `nvcr.io/nvidia/pytorch:24.07-py3`, pinned by tag only (no digest recorded for the 2026-06-11 runs).
- Seeds: the experiment YAMLs behind the receipts use `seeds: [0]` (one run per arm); `ablation_8xh100.yaml` lists `[0, 1, 2]` but has not been run live.

## License

MIT, copyright the Skelf Labs contributors; see [LICENSE](LICENSE). Cite with [CITATION.cff](CITATION.cff).

## More from Skelf Labs

- [numaperf](https://github.com/skelf-labs/numaperf) ([docs](https://skelf-labs.github.io/numaperf/)): a NUMA-first runtime for latency-critical Rust applications.
- [gpuemu](https://github.com/skelf-labs/gpuemu) ([docs](https://skelf-labs.github.io/gpuemu/)): a GPU-less correctness oracle that catches silently-wrong deep-learning kernels before production.
- [smid](https://github.com/skelf-labs/smid) ([docs](https://skelf-labs.github.io/smid/)): compiles one fixed LLM deployment into an immutable .smid bundle and measures it against tuned vLLM.
- [gpuabi](https://github.com/skelf-labs/gpuabi) ([docs](https://skelf-labs.github.io/gpuabi/)): a small, versioned C++ interface between LLM serving front-ends and a GPU-resident inference loop (pre-alpha).
- Questions, ideas and show-and-tell: [Skelf Labs discussions](https://github.com/orgs/skelf-labs/discussions)

---

<p align="center"><sub>A public release from <a href="https://github.com/skelf-labs">Skelf Labs</a>, an open-research AI lab based in Scotland.</sub></p>
