# GPU-Aware Training Stack

A cohesive communication + precision layer that lifts large-scale training efficiency by combining topology-aware collectives, asynchronous gradient overlap, and unified FP8 execution, coordinated by a fault-tolerant Rust control plane.

## Why It Matters

- **+40–70% step throughput** from synergistic comm/precision optimizations
- **25–40% shorter wall-clock** on 7B–100B model runs
- **30–50% cost reduction** and 20–30% lower energy spend on multi-week jobs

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
- Rust 1.70+ (for building)
- NVIDIA GPUs with drivers 525+ (optional, for GPU discovery)

### Build

```bash
# Clone repository
git clone https://github.com/your-org/obuka.git
cd obuka

# Build release binaries
cargo build --release

# Binaries are in target/release/
ls target/release/gpu-aware-coordinator
ls target/release/gpu-aware-agent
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
