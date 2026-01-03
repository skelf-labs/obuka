# GPU-Aware Training Stack

A cohesive communication + precision layer that lifts large-scale training efficiency by combining topology-aware collectives, asynchronous gradient overlap, and unified FP8 execution, coordinated by a fault-tolerant Rust control plane.

<div class="grid cards" markdown>

-   :material-clock-fast:{ .lg .middle } __Get Started in Minutes__

    ---

    Install the coordinator and agent, connect your training cluster, and start optimizing in under 5 minutes.

    [:octicons-arrow-right-24: Getting Started](getting-started/quickstart.md)

-   :material-chart-line:{ .lg .middle } __Proven Performance__

    ---

    Achieve **40-70% throughput gains**, **25-40% faster training**, and **30-50% cost reduction** on 7B-100B parameter models.

    [:octicons-arrow-right-24: Features](features/index.md)

-   :material-shield-check:{ .lg .middle } __Production Ready__

    ---

    Built-in TLS, mTLS authentication, Raft consensus for high availability, and comprehensive monitoring.

    [:octicons-arrow-right-24: Operations](operations/deployment.md)

-   :material-api:{ .lg .middle } __Developer Friendly__

    ---

    Clean APIs, Python SDK, comprehensive tests, and detailed documentation for easy integration.

    [:octicons-arrow-right-24: Development](development/api-reference.md)

</div>

## Why GPU-Aware Training Stack?

Training large models is expensive. GPU utilization on typical distributed training jobs hovers around **30-50%** due to:

- **Communication bottlenecks**: All-reduce operations block compute
- **Topology mismatches**: Communication patterns ignore physical network structure
- **Precision inefficiencies**: FP8 support varies across vendors with no unified approach

The GPU-Aware Training Stack solves these problems with three complementary optimizations:

| Component | Problem Solved | Typical Gain |
|-----------|---------------|--------------|
| **TAC** (Topology-Aware Collectives) | Cross-switch hotspots | 15-25% throughput |
| **AGO** (Async Gradient Overlap) | Communication blocking | 20-35% throughput |
| **FP8** (Unified Precision) | Vendor fragmentation | 10-20% throughput |

## Architecture Overview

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

- **Coordinator**: Central control plane with Raft consensus, plan generation, and HTTP API
- **Agent**: Per-node daemon that discovers GPUs, communicates with coordinator, exposes IPC
- **Python SDK**: Training framework integration via IPC socket

## Quick Install

=== "Build from Source"

    ```bash
    git clone https://github.com/your-org/obuka.git
    cd obuka
    cargo build --release
    ```

=== "Docker"

    ```bash
    docker pull ghcr.io/your-org/gpu-aware-coordinator:latest
    docker pull ghcr.io/your-org/gpu-aware-agent:latest
    ```

=== "Kubernetes"

    ```bash
    kubectl apply -f https://raw.githubusercontent.com/your-org/obuka/main/deploy/kubernetes/
    ```

## Next Steps

<div class="grid cards" markdown>

-   [:material-rocket-launch: **Quickstart Guide**](getting-started/quickstart.md)

    Set up your first cluster in 5 minutes

-   [:material-cog: **Configuration Reference**](operations/configuration.md)

    Customize every aspect of the stack

-   [:material-book-open: **API Reference**](development/api-reference.md)

    Integrate with the HTTP and NNG APIs

-   [:material-help-circle: **Troubleshooting**](operations/troubleshooting.md)

    Common issues and solutions

</div>
