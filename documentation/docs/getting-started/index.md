# Getting Started

Welcome to the GPU-Aware Training Stack! This section will help you get up and running quickly.

## Prerequisites

Before you begin, ensure you have:

- **Linux**: Ubuntu 20.04+ or RHEL 8+
- **Rust**: 1.70+ (for building from source)
- **GPUs**: NVIDIA with drivers 525+ (optional, for GPU discovery)
- **Network**: TCP connectivity between coordinator and agents

## Installation Options

Choose the installation method that best fits your environment:

| Method | Best For | Time |
|--------|----------|------|
| [Build from Source](installation.md#build-from-source) | Development, customization | 5-10 min |
| [Docker](installation.md#docker) | Quick testing, containerized environments | 2-3 min |
| [Kubernetes](installation.md#kubernetes) | Production clusters | 5-15 min |

## Learning Path

<div class="grid cards" markdown>

-   :material-download:{ .lg .middle } __1. Installation__

    ---

    Get the binaries and dependencies installed on your system.

    [:octicons-arrow-right-24: Install Now](installation.md)

-   :material-play:{ .lg .middle } __2. Quickstart__

    ---

    Run your first coordinator and agent, verify connectivity.

    [:octicons-arrow-right-24: Quickstart](quickstart.md)

-   :material-book:{ .lg .middle } __3. Overview__

    ---

    Understand the architecture and design philosophy.

    [:octicons-arrow-right-24: Overview](overview.md)

</div>

## What's Next?

After completing the getting started guide, explore:

- [Features](../features/index.md): Deep dive into TAC, AGO, and FP8
- [Operations](../operations/index.md): Deploy to production
- [Development](../development/index.md): Build integrations
