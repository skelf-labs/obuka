# Deployment Guide

This guide covers deploying the GPU-Aware Training Stack in various environments.

## Deployment Architectures

### Single Coordinator

Best for small clusters (<50 GPUs) or development:

```
                    ┌─────────────────┐
                    │   Coordinator   │
                    │   (Standalone)  │
                    └────────┬────────┘
                             │
         ┌───────────────────┼───────────────────┐
         │                   │                   │
         ▼                   ▼                   ▼
    ┌─────────┐         ┌─────────┐         ┌─────────┐
    │ Agent 1 │         │ Agent 2 │         │ Agent N │
    └─────────┘         └─────────┘         └─────────┘
```

### HA Cluster

Recommended for production (50+ GPUs):

```
                    ┌──────────────────────────────┐
                    │     Coordinator Cluster      │
                    │  ┌────┐  ┌────┐  ┌────┐     │
                    │  │ C1 │──│ C2 │──│ C3 │     │
                    │  │Lead│  │Foll│  │Foll│     │
                    │  └────┘  └────┘  └────┘     │
                    └──────────────┬───────────────┘
                                   │
         ┌─────────────────────────┼─────────────────────────┐
         │                         │                         │
         ▼                         ▼                         ▼
    ┌─────────┐               ┌─────────┐               ┌─────────┐
    │ Agent 1 │               │ Agent 2 │               │ Agent N │
    └─────────┘               └─────────┘               └─────────┘
```

## Single Node

### Quick Start

```bash
# Create directories
sudo mkdir -p /var/lib/gpu-aware/{coordinator,agent}
sudo mkdir -p /etc/gpu-aware

# Create coordinator config
sudo cat > /etc/gpu-aware/coordinator.toml << 'EOF'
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

# Start coordinator
./gpu-aware-coordinator --config /etc/gpu-aware/coordinator.toml serve --bootstrap
```

## Docker Compose

!!! warning "The container images are not public yet"
    The release workflow builds images only on a manual run, and the images
    built so far are private, so the `ghcr.io/skelf-labs/obuka-*` pulls below
    fail for now. Build from source
    ([Installation](../getting-started/installation.md#build-from-source)) until they are published.

### docker-compose.yml

```yaml
version: '3.8'

services:
  coordinator:
    image: ghcr.io/skelf-labs/obuka-coordinator:latest
    container_name: gpu-coordinator
    ports:
      - "8080:8080"
      - "9000:9000"
      - "9001:9001"
    volumes:
      - coordinator-data:/var/lib/gpu-aware
      - ./coordinator.toml:/etc/gpu-aware/coordinator.toml:ro
    command: serve --bootstrap
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/healthz"]
      interval: 10s
      timeout: 5s
      retries: 3

  agent:
    image: ghcr.io/skelf-labs/obuka-agent:latest
    container_name: gpu-agent
    depends_on:
      coordinator:
        condition: service_healthy
    volumes:
      - agent-data:/var/lib/gpu-aware
      - ./agent.toml:/etc/gpu-aware/agent.toml:ro
      - /tmp:/tmp
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    command: run

volumes:
  coordinator-data:
  agent-data:
```

### Start the Stack

```bash
docker compose up -d

# Check logs
docker compose logs -f coordinator
docker compose logs -f agent

# Verify
curl http://localhost:8080/healthz
```

## Kubernetes

!!! warning "The container images are not public yet"
    The release workflow builds images only on a manual run, and the images
    built so far are private, so the `ghcr.io/skelf-labs/obuka-*` pulls below
    fail for now. Build from source
    ([Installation](../getting-started/installation.md#build-from-source)) until they are published.

### Namespace and RBAC

```yaml
# namespace.yaml
apiVersion: v1
kind: Namespace
metadata:
  name: gpu-aware
---
apiVersion: v1
kind: ServiceAccount
metadata:
  name: gpu-aware
  namespace: gpu-aware
```

### Coordinator StatefulSet

```yaml
# coordinator.yaml
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: coordinator
  namespace: gpu-aware
spec:
  serviceName: coordinator
  replicas: 3
  selector:
    matchLabels:
      app: coordinator
  template:
    metadata:
      labels:
        app: coordinator
    spec:
      serviceAccountName: gpu-aware
      containers:
      - name: coordinator
        image: ghcr.io/skelf-labs/obuka-coordinator:latest
        ports:
        - containerPort: 8080
          name: http
        - containerPort: 9000
          name: nng-reqrep
        - containerPort: 9001
          name: nng-pubsub
        env:
        - name: POD_NAME
          valueFrom:
            fieldRef:
              fieldPath: metadata.name
        - name: NODE_ID
          value: "$(POD_NAME)"
        args:
        - serve
        - --admin-addr=0.0.0.0:8080
        - --nng-addr=tcp://0.0.0.0:9000
        volumeMounts:
        - name: data
          mountPath: /var/lib/gpu-aware
        - name: config
          mountPath: /etc/gpu-aware
        readinessProbe:
          httpGet:
            path: /healthz
            port: 8080
          initialDelaySeconds: 5
          periodSeconds: 10
        livenessProbe:
          httpGet:
            path: /healthz
            port: 8080
          initialDelaySeconds: 15
          periodSeconds: 20
      volumes:
      - name: config
        configMap:
          name: coordinator-config
  volumeClaimTemplates:
  - metadata:
      name: data
    spec:
      accessModes: ["ReadWriteOnce"]
      resources:
        requests:
          storage: 10Gi
---
apiVersion: v1
kind: Service
metadata:
  name: coordinator
  namespace: gpu-aware
spec:
  clusterIP: None
  selector:
    app: coordinator
  ports:
  - name: http
    port: 8080
  - name: nng-reqrep
    port: 9000
  - name: nng-pubsub
    port: 9001
```

### Agent DaemonSet

```yaml
# agent.yaml
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: agent
  namespace: gpu-aware
spec:
  selector:
    matchLabels:
      app: agent
  template:
    metadata:
      labels:
        app: agent
    spec:
      serviceAccountName: gpu-aware
      nodeSelector:
        nvidia.com/gpu: "true"
      containers:
      - name: agent
        image: ghcr.io/skelf-labs/obuka-agent:latest
        env:
        - name: NODE_NAME
          valueFrom:
            fieldRef:
              fieldPath: spec.nodeName
        - name: COORDINATOR_ADDR
          value: "tcp://coordinator.gpu-aware.svc:9000"
        args:
        - run
        - --coordinator-addr=$(COORDINATOR_ADDR)
        - --node-id=$(NODE_NAME)
        volumeMounts:
        - name: data
          mountPath: /var/lib/gpu-aware
        - name: ipc
          mountPath: /tmp
        securityContext:
          privileged: true
        resources:
          limits:
            nvidia.com/gpu: 8
      volumes:
      - name: data
        hostPath:
          path: /var/lib/gpu-aware
      - name: ipc
        hostPath:
          path: /tmp
```

### Deploy to Kubernetes

```bash
kubectl apply -f namespace.yaml
kubectl apply -f coordinator.yaml
kubectl apply -f agent.yaml

# Check status
kubectl -n gpu-aware get pods
kubectl -n gpu-aware logs -f statefulset/coordinator
```

## High Availability

### 3-Node Coordinator Cluster

For HA, deploy 3 coordinator nodes with Raft consensus.

#### Node 1 (Bootstrap)

```bash
./gpu-aware-coordinator --config coordinator-1.toml serve \
    --admin-addr 10.0.0.1:8080 \
    --nng-addr tcp://10.0.0.1:9000 \
    --bootstrap
```

#### Node 2 (Join)

```bash
./gpu-aware-coordinator --config coordinator-2.toml serve \
    --admin-addr 10.0.0.2:8080 \
    --nng-addr tcp://10.0.0.2:9000 \
    --join-peer http://10.0.0.1:8080
```

#### Node 3 (Join)

```bash
./gpu-aware-coordinator --config coordinator-3.toml serve \
    --admin-addr 10.0.0.3:8080 \
    --nng-addr tcp://10.0.0.3:9000 \
    --join-peer http://10.0.0.1:8080
```

### Verify Cluster

```bash
# Check cluster status
curl http://10.0.0.1:8080/status | jq

# Expected output
{
  "node_id": "coordinator-1",
  "state": "leader",
  "is_leader": true,
  "voters": 3,
  "term": 5
}
```

### Failover Testing

```bash
# Kill the leader
kill $(pgrep -f "coordinator-1")

# Verify new leader elected (within 3 seconds)
sleep 5
curl http://10.0.0.2:8080/status | jq '.state'
# Should show "leader"
```

## Monitoring

### Prometheus

The coordinator exposes Prometheus metrics at `/metrics`:

```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'gpu-aware-coordinator'
    static_configs:
      - targets: ['coordinator:8080']
    metrics_path: /metrics
```

### Key Metrics

| Metric | Description |
|--------|-------------|
| `gpu_aware_coordinator_agents_total` | Connected agents |
| `gpu_aware_coordinator_plans_generated_total` | Plans generated |
| `gpu_aware_coordinator_raft_term` | Current Raft term |
| `gpu_aware_coordinator_is_leader` | Leader status |

### Grafana Dashboard

Import the provided dashboard:

```bash
# Download dashboard
curl -o gpu-aware-dashboard.json \
    https://raw.githubusercontent.com/skelf-labs/obuka/main/deploy/grafana/dashboard.json

# Import via Grafana API
curl -X POST -H "Content-Type: application/json" \
    -d @gpu-aware-dashboard.json \
    http://admin:admin@localhost:3000/api/dashboards/db
```

## Alerting

### Prometheus Alerts

```yaml
# alerts.yml
groups:
  - name: gpu-aware
    rules:
      - alert: CoordinatorDown
        expr: up{job="gpu-aware-coordinator"} == 0
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "GPU-Aware Coordinator is down"

      - alert: NoLeader
        expr: sum(gpu_aware_coordinator_is_leader) == 0
        for: 30s
        labels:
          severity: critical
        annotations:
          summary: "No Raft leader elected"

      - alert: AgentDisconnected
        expr: gpu_aware_coordinator_agents_total < 3
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "Fewer than 3 agents connected"
```

## Systemd Services

### Coordinator Service

```ini
# /etc/systemd/system/gpu-aware-coordinator.service
[Unit]
Description=GPU-Aware Training Stack Coordinator
After=network.target

[Service]
Type=simple
User=gpu-aware
ExecStart=/usr/local/bin/gpu-aware-coordinator \
    --config /etc/gpu-aware/coordinator.toml serve --bootstrap
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

### Agent Service

```ini
# /etc/systemd/system/gpu-aware-agent.service
[Unit]
Description=GPU-Aware Training Stack Agent
After=network.target

[Service]
Type=simple
User=gpu-aware
ExecStart=/usr/local/bin/gpu-aware-agent \
    --config /etc/gpu-aware/agent.toml run
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

### Enable Services

```bash
sudo systemctl daemon-reload
sudo systemctl enable gpu-aware-coordinator
sudo systemctl enable gpu-aware-agent
sudo systemctl start gpu-aware-coordinator
sudo systemctl start gpu-aware-agent
```

## Next Steps

- [Configuration Reference](configuration.md): Tune settings
- [Security Guide](security.md): Harden your deployment
- [Troubleshooting](troubleshooting.md): Debug common issues
