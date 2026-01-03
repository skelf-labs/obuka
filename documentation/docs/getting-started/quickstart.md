# Quickstart

Get your GPU-Aware Training Stack running in under 5 minutes.

## Step 1: Start the Coordinator

The coordinator is the central control plane for your cluster.

### Create Configuration

```bash
mkdir -p /var/lib/gpu-aware/coordinator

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
```

### Start Coordinator

```bash
# Start in bootstrap mode (first node in cluster)
./gpu-aware-coordinator --config coordinator.toml serve --bootstrap
```

You should see:

```
INFO gpu_aware_coordinator: Starting coordinator node_id=coordinator-1
INFO gpu_aware_coordinator::server: Starting HTTP server addr=0.0.0.0:8080
INFO gpu_aware_coordinator::messaging: NNG server listening addr=tcp://0.0.0.0:9000
```

### Verify Coordinator

```bash
# Health check
curl http://localhost:8080/healthz
# {"status":"healthy"}

# Cluster status
curl http://localhost:8080/status | jq
```

## Step 2: Start an Agent

Run an agent on each GPU node in your cluster.

### Create Agent Configuration

```bash
mkdir -p /var/lib/gpu-aware/agent

cat > agent.toml << 'EOF'
node_id = "gpu-node-1"

[agent]
coordinator_addr = "tcp://COORDINATOR_IP:9000"
ipc_path = "/tmp/gpu-aware.ipc"

[storage]
data_dir = "/var/lib/gpu-aware/agent"
EOF
```

!!! note
    Replace `COORDINATOR_IP` with your coordinator's IP address.

### Start Agent

```bash
./gpu-aware-agent --config agent.toml run
```

You should see:

```
INFO gpu_aware_agent: Starting agent node_id=gpu-node-1
INFO gpu_aware_agent: Registering with coordinator
INFO gpu_aware_agent: Registration successful leader=Some("coordinator-1")
INFO gpu_aware_agent::ffi: FFI server listening ipc_path=/tmp/gpu-aware.ipc
```

### Verify Agent Registration

```bash
# List connected agents
curl http://COORDINATOR_IP:8080/api/v1/agents | jq
```

Expected output:

```json
{
  "agents": [
    {
      "node_id": "gpu-node-1",
      "hostname": "gpu-server-01",
      "status": "connected",
      "gpus": 8
    }
  ]
}
```

## Step 3: Submit GPU Topology

Agents automatically discover and report GPU topology. Verify:

```bash
# Get topologies
curl http://localhost:8080/api/v1/topologies | jq
```

## Step 4: Generate Plans

Once topology is submitted, the coordinator generates optimization plans:

```bash
# Trigger plan generation
curl -X POST http://localhost:8080/api/v1/plans/generate

# List available plans
curl http://localhost:8080/api/v1/plans | jq
```

Expected plans:

```json
{
  "plans": [
    {"plan_id": "tac-1-abc123", "type": "tac", "version": 1},
    {"plan_id": "ago-1", "type": "ago", "version": 1},
    {"plan_id": "fp8-1", "type": "fp8", "version": 1}
  ]
}
```

## Step 5: Integrate with Training

Use the Python SDK to integrate with your training code:

```python
from gpu_aware import GpuAwareClient

# Connect to local agent
client = GpuAwareClient()

# Get optimization plans
tac_plan = client.get_plan("tac")
ago_plan = client.get_plan("ago")
fp8_plan = client.get_plan("fp8")

# Apply to your model
from gpu_aware.tac import TacOptimizer
from gpu_aware.ago import AgoHook
from gpu_aware.fp8 import Fp8Wrapper

# TAC: Optimized process groups
tac = TacOptimizer(tac_plan)
tac.apply_to_distributed()

# AGO: Gradient overlap
ago_hook = AgoHook(ago_plan)
model.register_comm_hook(state=None, hook=ago_hook)

# FP8: Precision optimization
fp8 = Fp8Wrapper(fp8_plan)
model = fp8.wrap(model)
```

## Multi-Node Cluster

For a multi-node cluster with high availability:

### Node 1 (Bootstrap)

```bash
./gpu-aware-coordinator --config node1.toml serve \
  --admin-addr 10.0.0.1:8080 \
  --nng-addr tcp://10.0.0.1:9000 \
  --bootstrap
```

### Node 2 (Join)

```bash
./gpu-aware-coordinator --config node2.toml serve \
  --admin-addr 10.0.0.2:8080 \
  --nng-addr tcp://10.0.0.2:9000 \
  --join-peer http://10.0.0.1:8080
```

### Node 3 (Join)

```bash
./gpu-aware-coordinator --config node3.toml serve \
  --admin-addr 10.0.0.3:8080 \
  --nng-addr tcp://10.0.0.3:9000 \
  --join-peer http://10.0.0.1:8080
```

Verify the cluster:

```bash
curl http://10.0.0.1:8080/status | jq
# Shows 3 voters, leader elected
```

## Monitoring

### Health Endpoints

| Endpoint | Purpose |
|----------|---------|
| `GET /healthz` | Liveness probe |
| `GET /readyz` | Readiness probe |
| `GET /status` | Detailed cluster status |
| `GET /metrics` | Prometheus metrics |

### Prometheus Metrics

```bash
curl http://localhost:8080/metrics
```

Key metrics:

- `gpu_aware_coordinator_agents_total`: Connected agents
- `gpu_aware_coordinator_plans_generated_total`: Plans generated
- `gpu_aware_coordinator_raft_term`: Current Raft term
- `gpu_aware_coordinator_is_leader`: Leader status (1 or 0)

## Next Steps

- [Overview](overview.md): Understand the architecture
- [Configuration](../operations/configuration.md): Tune settings for your environment
- [Features](../features/index.md): Deep dive into TAC, AGO, and FP8
