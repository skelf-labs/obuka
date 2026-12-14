# GPU-Aware Training Stack Deployment Guide

This guide covers deploying the GPU-aware training coordinator and agents for production use.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    Coordinator Cluster (3-5 nodes)              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ Coordinator 1 │  │ Coordinator 2 │  │ Coordinator 3 │          │
│  │   (Leader)    │  │   (Follower)  │  │   (Follower)  │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                  │                  │                  │
│         └────────── Raft Consensus ──────────┘                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                        NNG (TCP/IPC)
                              │
┌─────────────────────────────────────────────────────────────────┐
│                      GPU Training Nodes                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐             │
│  │   Agent 1   │  │   Agent 2   │  │   Agent 3   │   ...       │
│  │   (8 GPUs)  │  │   (8 GPUs)  │  │   (8 GPUs)  │             │
│  └─────────────┘  └─────────────┘  └─────────────┘             │
└─────────────────────────────────────────────────────────────────┘
```

## Prerequisites

- Linux (Ubuntu 22.04+ or RHEL 8+)
- Docker 24+ and Docker Compose v2
- Kubernetes 1.28+ (for k8s deployment)
- Network connectivity between all nodes

## Quick Start (Docker Compose)

### 1. Clone and Build

```bash
git clone https://github.com/skelf-labs/obuka.git
cd obuka
docker compose build
```

### 2. Start 3-Node Cluster

```bash
# Start coordinator cluster and agents
docker compose up -d

# Check status
docker compose ps
curl http://localhost:8080/healthz
curl http://localhost:8080/status
```

### 3. Enable Monitoring (Optional)

```bash
# Start with Prometheus and Grafana
docker compose --profile monitoring up -d

# Access dashboards
# Grafana: http://localhost:3000 (admin/admin)
# Prometheus: http://localhost:9091
```

## Production Deployment

### Configuration

Create a configuration file at `/etc/gpu-aware/config.toml`:

```toml
node_id = "coordinator-1"

[coordinator]
admin_addr = "0.0.0.0:8080"
nng_addr = "tcp://0.0.0.0:9090"

# Enable TLS (recommended for production)
[coordinator.tls]
enabled = true
cert_path = "/etc/gpu-aware/certs/server.crt"
key_path = "/etc/gpu-aware/certs/server.key"
client_ca_path = "/etc/gpu-aware/certs/ca.crt"  # For mTLS

# API authentication
[coordinator.auth]
api_key = "${GPU_AWARE_API_KEY}"  # Use env var

[storage]
data_dir = "/var/lib/gpu-aware"

[tac]
enabled = true

[ago]
enabled = true

[fp8]
enabled = true
```

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GPU_AWARE_NODE_ID` | Unique node identifier | Required |
| `GPU_AWARE_ADMIN_ADDR` | HTTP API bind address | `0.0.0.0:8080` |
| `GPU_AWARE_NNG_ADDR` | NNG messaging address | `tcp://0.0.0.0:9090` |
| `GPU_AWARE_DATA_DIR` | Data storage directory | `/var/lib/gpu-aware` |
| `GPU_AWARE_API_KEY` | API authentication key | None (disabled) |
| `GPU_AWARE_BOOTSTRAP` | Bootstrap Raft cluster | `false` |
| `GPU_AWARE_JOIN_PEER` | Peer to join cluster | None |
| `RUST_LOG` | Log level | `info` |

### Starting the Coordinator

```bash
# Bootstrap first node
gpu-aware-coordinator \
  --config /etc/gpu-aware/config.toml \
  serve \
  --admin-addr 0.0.0.0:8080 \
  --nng-addr tcp://0.0.0.0:9090 \
  --bootstrap

# Join additional nodes
gpu-aware-coordinator \
  --config /etc/gpu-aware/config.toml \
  serve \
  --admin-addr 0.0.0.0:8080 \
  --nng-addr tcp://0.0.0.0:9090 \
  --join-peer http://coordinator-1:8080
```

### Starting the Agent

```bash
gpu-aware-agent \
  --config /etc/gpu-aware/agent.toml \
  run \
  --coordinator tcp://coordinator-1:9090 \
  --ipc-path /var/run/gpu-aware/agent.ipc
```

## High Availability

### Raft Cluster Setup

For production HA, deploy 3 or 5 coordinator nodes:

```bash
# Node 1 (bootstrap)
GPU_AWARE_BOOTSTRAP=true gpu-aware-coordinator serve

# Node 2 (join)
GPU_AWARE_JOIN_PEER=http://node1:8080 gpu-aware-coordinator serve

# Node 3 (join)
GPU_AWARE_JOIN_PEER=http://node1:8080 gpu-aware-coordinator serve
```

### Leader Election

- Automatic leader election via Raft consensus
- Election timeout: 1-2 seconds
- Heartbeat interval: 200ms

### Failover Behavior

| Scenario | Behavior |
|----------|----------|
| Leader fails | New leader elected in ~2s |
| Follower fails | Cluster continues with reduced redundancy |
| Network partition | Majority partition elects new leader |

## Security

### TLS Configuration

Generate certificates (for testing):

```bash
# Generate CA
openssl genrsa -out ca.key 4096
openssl req -new -x509 -days 365 -key ca.key -out ca.crt -subj "/CN=GPU-Aware CA"

# Generate server certificate
openssl genrsa -out server.key 2048
openssl req -new -key server.key -out server.csr -subj "/CN=coordinator"
openssl x509 -req -days 365 -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial -out server.crt
```

### API Authentication

Set the API key:

```bash
export GPU_AWARE_API_KEY=$(openssl rand -hex 32)
```

Agents must include the token in requests:
```toml
[agent]
auth_token = "${GPU_AWARE_API_KEY}"
```

## Monitoring

### Prometheus Metrics

Available at `/metrics`:

| Metric | Type | Description |
|--------|------|-------------|
| `gpu_aware_coordinator_up` | gauge | Coordinator is running |
| `gpu_aware_coordinator_is_leader` | gauge | Is Raft leader |
| `gpu_aware_connected_agents` | gauge | Number of connected agents |
| `gpu_aware_tac_plan_version` | gauge | Current TAC plan version |
| `gpu_aware_ago_plan_version` | gauge | Current AGO plan version |
| `gpu_aware_fp8_plan_version` | gauge | Current FP8 plan version |

### Health Endpoints

- `GET /healthz` - Liveness probe
- `GET /readyz` - Readiness probe (checks Raft state)
- `GET /status` - Detailed status JSON

### Logging

Configure log level via `RUST_LOG`:

```bash
# Verbose debugging
RUST_LOG=debug gpu-aware-coordinator serve

# Production
RUST_LOG=info,gpu_aware_coordinator=warn gpu-aware-coordinator serve
```

## Troubleshooting

### Coordinator won't start

1. Check port availability: `ss -tlnp | grep 8080`
2. Verify data directory permissions
3. Check logs: `docker compose logs coordinator-1`

### Agents can't connect

1. Verify NNG port is accessible: `nc -zv coordinator-1 9090`
2. Check coordinator logs for connection attempts
3. Verify agent config points to correct coordinator

### Raft cluster issues

1. Check cluster status: `curl http://localhost:8080/status`
2. Verify all nodes can reach each other
3. Check for clock skew between nodes

### Plan generation fails

1. Verify topology is submitted: `curl http://localhost:8080/api/v1/agents`
2. Trigger manual replan: `curl -X POST http://localhost:8080/api/v1/replan`
3. Check coordinator logs for planner errors

## API Reference

### Public Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/healthz` | GET | Health check |
| `/readyz` | GET | Readiness check |
| `/status` | GET | Cluster status |
| `/version` | GET | Version info |
| `/metrics` | GET | Prometheus metrics |

### Protected Endpoints (require auth)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/agents` | GET | List connected agents |
| `/api/v1/topology` | POST | Submit GPU topology |
| `/api/v1/replan` | POST | Trigger replanning |
| `/api/v1/plans` | GET | Get all plan summaries |
| `/api/v1/plans/tac` | GET | Get TAC plan |
| `/api/v1/plans/ago` | GET | Get AGO plan |
| `/api/v1/plans/fp8` | GET | Get FP8 plan |
