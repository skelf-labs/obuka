# obuka — GPU-Aware Training Stack

[![CI](https://github.com/skelf-labs/obuka/actions/workflows/ci.yml/badge.svg)](https://github.com/skelf-labs/obuka/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-stable-orange.svg)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://python.org/)

**obuka** is a control plane that co-tunes three knobs PyTorch DDP/FSDP users
normally tune in isolation — collective topology, gradient overlap, and FP8
precision — and pushes the resulting plan to a Python SDK that wraps the
training loop. Drop-in: no model code changes, no framework migration.

## What we have measured

| Setup | Arm | Step time | Throughput | Peak mem | Speedup |
|---|---|---:|---:|---:|---:|
| 1× H100 SXM, gpt-350m | baseline | 173.0 ms | 47\,341 tok/s | 16.88 GB | 1.00× |
| 1× H100 SXM, gpt-350m | **+FP8 (144 layers swapped)** | 149.5 ms | 54\,794 tok/s | 14.46 GB | **1.16×, −14% memory** |
| 8× RTX 4090 (PCIe), gpt-350m | baseline | 753.0 ms | 87\,033 tok/s | 18.04 GB | 1.00× |
| 8× RTX 4090 (PCIe), gpt-350m | **+TAC +AGO +FP8** | 300.0 ms | 218\,427 tok/s | 14.43 GB | **2.51×, −20% memory** |

Raw run JSON (with run IDs you can re-pull from object storage):
[`obuka-paper/results/measured/`](https://github.com/sarkar-dipankar/obuka-paper/tree/master/results/measured).
Reproduce with `obuka-bench run bench/experiments/<file>.yaml --live …`.

**At larger scale**, the cost-model shared by the joint planner and the
`gpu-aware-sim` binary projects a 6.72× super-additive speedup on a 64-GPU /
2× oversubscribed cluster (baseline → all-joint). We have not rented
infrastructure of that scale; reproduce the projection with
`gpu-aware-sim ablation --nodes 8 --oversub 2 --params 1.3e9`.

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
- For building from source: Rust **stable** + `libclang-dev libssl-dev pkg-config cmake`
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

## Project Structure

```
obuka/
├── crates/
│   ├── coordinator/     # Coordinator binary and libraries
│   ├── agent/           # Agent binary and FFI server
│   ├── common/          # Shared types and utilities
│   └── protocol/        # NNG protocol messages and plans
├── python/              # Python SDK
├── dashboard/           # Vue.js monitoring dashboard
├── tests/               # Integration tests
│   ├── common/          # Test utilities
│   ├── agent_coordinator_test.rs
│   ├── ffi_test.rs
│   ├── e2e_test.rs
│   └── integration_test.rs
├── docs/                # Documentation
└── examples/            # Example configurations
```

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
Standardizes safe FP8 usage across vendors with automated calibration, fallbacks, and numerics guardrails.

## Contributing

1. Read `docs/overview.md` for the high-level narrative
2. Review `docs/system-architecture.md` for control plane design
3. Run tests before submitting changes: `cargo test`
4. Follow existing code style and add tests for new features

### Before Starting
- Share target cluster specs (GPU SKU, network fabric, scheduler)
- Validate FP8 numerics on a 1–7B reference model
- File issues when new vendor kernels or topologies appear

## License

MIT

---

Questions? Open an issue with your cluster configuration (model size, GPU count, baseline throughput) and we'll provide tailored ROI projections and recommended settings.
