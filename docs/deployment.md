# Deployment Guide

This guide covers deploying the GPU-aware training stack in production environments.

## Prerequisites

- Linux (Ubuntu 20.04+ or RHEL 8+)
- NVIDIA GPUs with drivers 525+
- Rust 1.70+ (for building from source)
- Python 3.9+ (for training jobs)

## Architecture Overview

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Coordinator   │────▶│     Agent       │────▶│  Python Job     │
│   (1 per cluster)│     │  (1 per node)   │     │ (training process)│
└─────────────────┘     └─────────────────┘     └─────────────────┘
        │                       │                       │
        ▼                       ▼                       ▼
   HTTP API              NNG (encrypted)           IPC Socket
   Port 8080             Port 9000                /tmp/gpu-aware.ipc
```

## Building from Source

```bash
# Clone repository
git clone https://github.com/skelf-labs/obuka.git
cd obuka

# Build release binaries
cargo build --release

# Binaries are in target/release/
ls target/release/gpu-aware-coordinator
ls target/release/gpu-aware-agent
```

## Coordinator Deployment

### 1. Create Configuration

```bash
mkdir -p /etc/gpu-aware
cat > /etc/gpu-aware/coordinator.toml << 'EOF'
node_id = "coordinator-1"

[coordinator]
admin_addr = "0.0.0.0:8080"
nng_addr = "tcp://0.0.0.0:9000"
pubsub_addr = "tcp://0.0.0.0:9001"
api_key = "your-secure-api-key-here"  # Required for production

[storage]
data_dir = "/var/lib/gpu-aware/coordinator"

[tac]
enabled = true

[ago]
enabled = true

[fp8]
enabled = true
EOF
```

### 2. Create Data Directory

```bash
mkdir -p /var/lib/gpu-aware/coordinator
chown gpu-aware:gpu-aware /var/lib/gpu-aware/coordinator
```

### 3. Create Systemd Service

```bash
cat > /etc/systemd/system/gpu-aware-coordinator.service << 'EOF'
[Unit]
Description=GPU-Aware Training Coordinator
After=network.target

[Service]
Type=simple
User=gpu-aware
Group=gpu-aware
ExecStart=/usr/local/bin/gpu-aware-coordinator --config /etc/gpu-aware/coordinator.toml serve
Restart=always
RestartSec=5
Environment=RUST_LOG=info

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable gpu-aware-coordinator
systemctl start gpu-aware-coordinator
```

### 4. Verify Deployment

```bash
# Check health
curl http://localhost:8080/healthz

# Check readiness
curl http://localhost:8080/readyz

# Check status (requires API key)
curl -H "X-API-Key: your-secure-api-key-here" http://localhost:8080/status
```

## Agent Deployment

Deploy one agent per GPU node.

### 1. Create Configuration

```bash
mkdir -p /etc/gpu-aware
cat > /etc/gpu-aware/agent.toml << 'EOF'
node_id = "node-$(hostname)"

[agent]
coordinator_addr = "tcp://coordinator.example.com:9000"
ipc_path = "/tmp/gpu-aware.ipc"
heartbeat_interval_ms = 5000
auth_token = "your-secure-api-key-here"  # Must match coordinator's api_key

[storage]
data_dir = "/var/lib/gpu-aware/agent"
EOF
```

### 2. Create Systemd Service

```bash
cat > /etc/systemd/system/gpu-aware-agent.service << 'EOF'
[Unit]
Description=GPU-Aware Training Agent
After=network.target

[Service]
Type=simple
User=root  # Required for GPU access
ExecStart=/usr/local/bin/gpu-aware-agent --config /etc/gpu-aware/agent.toml run
Restart=always
RestartSec=5
Environment=RUST_LOG=info

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable gpu-aware-agent
systemctl start gpu-aware-agent
```

### 3. Verify Agent Registration

```bash
# Check coordinator for registered agents
curl -H "X-API-Key: your-api-key" http://coordinator:8080/api/v1/agents

# Check agent logs
journalctl -u gpu-aware-agent -f
```

## Python SDK Installation

```bash
# Install from local source
cd obuka/python
pip install -e .

# Or install from package
pip install gpu-aware
```

## Integration with Training Jobs

```python
from gpu_aware import Session

# Start session (connects to local agent via IPC)
with Session(run_id="training-run-1", model_id="llama-70b") as session:
    # Get TAC configuration for process groups
    tac_config = session.get_tac_config()

    # Get AGO bucket configuration
    ago_config = session.get_ago_config()

    # Get FP8 policy
    fp8_policy = session.get_fp8_policy()

    # Your training loop here
    for step in range(num_steps):
        # Training...

        # Optionally submit metrics
        session.submit_metrics(step, {"loss": loss_value})
```

## Network Requirements

| Source | Destination | Port | Protocol | Purpose |
|--------|-------------|------|----------|---------|
| Agents | Coordinator | 9000 | TCP | NNG REQ/REP (encrypted) |
| Agents | Coordinator | 9001 | TCP | NNG PUB/SUB (broadcasts) |
| Admin | Coordinator | 8080 | TCP | HTTP API |
| Python | Agent | IPC | Unix Socket | Local FFI |

## Firewall Configuration

```bash
# On coordinator
ufw allow 8080/tcp  # Admin API
ufw allow 9000/tcp  # Agent communication
ufw allow 9001/tcp  # Broadcasts

# On agents
# No inbound ports required (agents connect outbound)
```

## High Availability

For HA deployment, run multiple coordinators with Raft consensus (future feature). Currently, run a single coordinator with:

1. Persistent storage on reliable disk
2. Systemd restart policy
3. External health monitoring

## Monitoring

### Prometheus Metrics

The coordinator exposes Prometheus metrics at `/metrics`:

```bash
curl http://localhost:8080/metrics
```

Key metrics:
- `gpu_aware_agents_connected` - Number of connected agents
- `gpu_aware_plans_generated_total` - Plan generation count
- `gpu_aware_request_duration_seconds` - Request latency histogram

### Log Aggregation

Configure log shipping with your preferred solution:

```bash
# Example: journald to Loki
# Install promtail and configure to scrape journald
```

## Upgrading

### Rolling Upgrade (Zero Downtime)

1. Upgrade agents first (they reconnect automatically)
2. Upgrade coordinator last
3. Agents will re-register after coordinator restart

```bash
# On each agent node
systemctl stop gpu-aware-agent
cp new-binary /usr/local/bin/gpu-aware-agent
systemctl start gpu-aware-agent

# On coordinator (causes brief interruption)
systemctl stop gpu-aware-coordinator
cp new-binary /usr/local/bin/gpu-aware-coordinator
systemctl start gpu-aware-coordinator
```

## Troubleshooting

See [troubleshooting.md](troubleshooting.md) for common issues and solutions.
