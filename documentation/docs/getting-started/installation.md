# Installation

This guide covers all installation methods for the GPU-Aware Training Stack.

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 2 cores | 4+ cores |
| RAM | 2 GB | 8+ GB |
| Storage | 1 GB | 10+ GB |
| OS | Linux (glibc 2.17+) | Ubuntu 22.04 LTS |

## Build from Source

Building from source gives you the latest features and allows customization.

### Prerequisites

```bash
# Install Rust (if not already installed)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.cargo/env

# Verify Rust version (1.70+ required)
rustc --version
```

### Build Steps

```bash
# Clone the repository
git clone https://github.com/skelf-labs/obuka.git
cd obuka

# Build release binaries
cargo build --release

# Verify binaries
ls -la target/release/gpu-aware-coordinator
ls -la target/release/gpu-aware-agent
```

### Optional: Install System-wide

```bash
# Install to /usr/local/bin
sudo install -m 755 target/release/gpu-aware-coordinator /usr/local/bin/
sudo install -m 755 target/release/gpu-aware-agent /usr/local/bin/

# Verify installation
gpu-aware-coordinator --version
gpu-aware-agent --version
```

## Docker

Docker provides the easiest way to get started without building from source.

### Pull Images

!!! warning "The container images are not public yet"
    The release workflow builds images only on a manual run, and the images
    built so far are private, so the `ghcr.io/skelf-labs/obuka-*` pulls below
    fail for now. Build from source
    ([above](#build-from-source)) until they are published.

```bash
# Pull latest images
docker pull ghcr.io/skelf-labs/obuka-coordinator:latest
docker pull ghcr.io/skelf-labs/obuka-agent:latest
```

### Run with Docker Compose

Create a `docker-compose.yml`:

```yaml
version: '3.8'

services:
  coordinator:
    image: ghcr.io/skelf-labs/obuka-coordinator:latest
    ports:
      - "8080:8080"
      - "9000:9000"
    volumes:
      - coordinator-data:/var/lib/gpu-aware
    command: serve --bootstrap

  agent:
    image: ghcr.io/skelf-labs/obuka-agent:latest
    depends_on:
      - coordinator
    environment:
      - COORDINATOR_ADDR=tcp://coordinator:9000
    volumes:
      - /tmp:/tmp
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

volumes:
  coordinator-data:
```

Start the stack:

```bash
docker compose up -d
```

## Kubernetes

For production Kubernetes deployments, use the provided Helm chart or manifests.

### Using Helm

```bash
# The Helm chart repository is not published yet; until it is, install
# from the chart in a clone of the repo: deploy/helm/gpu-aware

# Install the coordinator
helm install coordinator gpu-aware/coordinator \
  --namespace gpu-aware \
  --create-namespace \
  --set replicaCount=3 \
  --set storage.class=fast-ssd

# Install the agent (as DaemonSet)
helm install agent gpu-aware/agent \
  --namespace gpu-aware \
  --set coordinator.address=coordinator.gpu-aware.svc:9000
```

### Using Raw Manifests

```bash
# Apply the manifests directly
kubectl apply -f https://raw.githubusercontent.com/skelf-labs/obuka/main/deploy/kubernetes/namespace.yaml
kubectl apply -f https://raw.githubusercontent.com/skelf-labs/obuka/main/deploy/kubernetes/coordinator-statefulset.yaml
kubectl apply -f https://raw.githubusercontent.com/skelf-labs/obuka/main/deploy/kubernetes/agent-daemonset.yaml
```

## Python SDK

Install the Python SDK for training framework integration:

```bash
# From PyPI (when published)
pip install gpu-aware

# From source
cd obuka/python
pip install -e .
```

## Verifying Installation

After installation, verify everything is working:

```bash
# Check coordinator health
curl http://localhost:8080/healthz
# Expected: {"status":"healthy"}

# Check coordinator status
curl http://localhost:8080/status
# Expected: JSON with cluster state

# List connected agents
curl http://localhost:8080/api/v1/agents
# Expected: List of registered agents
```

## Next Steps

- [Quickstart Guide](quickstart.md): Configure and run your first cluster
- [Configuration Reference](../operations/configuration.md): Customize settings
