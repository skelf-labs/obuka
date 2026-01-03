# API Reference

Complete reference for HTTP API and NNG messaging protocol.

## HTTP API

Base URL: `http://coordinator:8080`

### Authentication

All endpoints require API key when configured:

```bash
curl -H "X-API-Key: your-api-key" http://coordinator:8080/api/v1/plans
```

---

## Health Endpoints

### GET /healthz

Liveness probe - returns 200 if coordinator is running.

**Response:**
```json
{"status": "healthy"}
```

### GET /readyz

Readiness probe - returns 200 if coordinator is ready to serve requests.

**Response:**
```json
{"status": "ready"}
```

### GET /status

Detailed cluster status.

**Response:**
```json
{
  "node_id": "coordinator-1",
  "state": "leader",
  "is_leader": true,
  "voters": 3,
  "term": 5,
  "agents_connected": 8,
  "plan_versions": {
    "tac": 3,
    "ago": 2,
    "fp8": 1
  }
}
```

### GET /version

Version information.

**Response:**
```json
{
  "version": "0.1.0",
  "name": "gpu-aware-coordinator"
}
```

---

## Agent Endpoints

### GET /api/v1/agents

List registered agents.

**Response:**
```json
{
  "agents": [
    {
      "node_id": "gpu-node-1",
      "hostname": "server-01",
      "status": "connected",
      "gpus": 8,
      "registered_at": "2024-01-15T10:30:00Z",
      "last_heartbeat": "2024-01-15T11:45:00Z"
    }
  ]
}
```

---

## Topology Endpoints

### GET /api/v1/topologies

List topology snapshots.

**Response:**
```json
{
  "topologies": [
    {
      "node_id": "gpu-node-1",
      "hash": "abc123...",
      "gpus": 8,
      "submitted_at": "2024-01-15T10:31:00Z"
    }
  ]
}
```

### GET /api/v1/topologies/{node_id}

Get topology for specific node.

**Response:**
```json
{
  "node_id": "gpu-node-1",
  "hostname": "server-01",
  "gpus": [
    {
      "index": 0,
      "uuid": "GPU-abc123",
      "name": "NVIDIA H100",
      "memory_bytes": 85899345920,
      "nvlink_peers": [1, 2, 3]
    }
  ],
  "nics": [
    {
      "name": "mlx5_0",
      "device_id": "0x1017",
      "numa_node": 0
    }
  ],
  "hash": "abc123..."
}
```

---

## Plan Endpoints

### GET /api/v1/plans

List available plans.

**Response:**
```json
{
  "plans": [
    {"plan_id": "tac-3-abc123", "type": "tac", "version": 3},
    {"plan_id": "ago-2", "type": "ago", "version": 2},
    {"plan_id": "fp8-1", "type": "fp8", "version": 1}
  ]
}
```

### POST /api/v1/plans/generate

Trigger plan regeneration.

**Request:** (empty body)

**Response:**
```json
{
  "success": true,
  "plans_generated": ["tac-4-def456", "ago-3", "fp8-2"]
}
```

### GET /api/v1/plans/tac

Get current TAC plan.

**Response:**
```json
{
  "plan_id": "tac-3-abc123",
  "version": 3,
  "rings": [
    {
      "ring_id": 0,
      "ranks": [0, 1, 2, 3, 4, 5, 6, 7],
      "intra_node": true
    }
  ],
  "trees": [...],
  "hierarchical": false,
  "signature": "base64..."
}
```

### GET /api/v1/plans/ago

Get current AGO plan.

**Response:**
```json
{
  "plan_id": "ago-2",
  "version": 2,
  "bucket_size_mb": 25,
  "buckets": [
    {
      "bucket_id": 0,
      "layers": ["layer.0.weight", "layer.0.bias"],
      "priority": 0
    }
  ],
  "stream_priorities": {
    "reduce_scatter": -1,
    "all_gather": -1
  },
  "signature": "base64..."
}
```

### GET /api/v1/plans/fp8

Get current FP8 plan.

**Response:**
```json
{
  "plan_id": "fp8-1",
  "version": 1,
  "format": "E4M3",
  "scale_granularity": "tensor",
  "layer_policies": {
    "default": {"enabled": true, "format": "E4M3"},
    "lm_head": {"enabled": false}
  },
  "calibration_steps": 512,
  "signature": "base64..."
}
```

---

## Metrics Endpoint

### GET /metrics

Prometheus-format metrics.

**Response:**
```
# HELP gpu_aware_coordinator_agents_total Total registered agents
# TYPE gpu_aware_coordinator_agents_total gauge
gpu_aware_coordinator_agents_total 8

# HELP gpu_aware_coordinator_is_leader Whether this node is the Raft leader
# TYPE gpu_aware_coordinator_is_leader gauge
gpu_aware_coordinator_is_leader 1

# HELP gpu_aware_coordinator_raft_term Current Raft term
# TYPE gpu_aware_coordinator_raft_term gauge
gpu_aware_coordinator_raft_term 5
```

---

## Raft Endpoints

### POST /raft/join

Request to join the Raft cluster.

**Request:**
```json
{
  "node_id": 1234567890,
  "addr": "http://10.0.0.2:8080"
}
```

**Response:**
```json
{
  "success": true,
  "members": [1234567890, 9876543210]
}
```

### POST /raft/vote

Internal Raft vote request.

### POST /raft/append

Internal Raft append entries.

---

## NNG Protocol

### REQ/REP (Port 9000)

Request-response pattern for agent ↔ coordinator communication.

#### Register Agent

**Request:**
```rust
AgentMessage::Register {
    node_id: String,
    version: String,
    hostname: String,
}
```

**Response:**
```rust
CoordinatorMessage::RegisterAck {
    success: bool,
    leader_id: Option<String>,
    verifying_key: Option<[u8; 32]>,
}
```

#### Submit Topology

**Request:**
```rust
AgentMessage::SubmitTopology {
    topology: TopologySnapshot,
}
```

**Response:**
```rust
CoordinatorMessage::TopologyAck {
    success: bool,
    version: u64,
}
```

#### Request Plan

**Request:**
```rust
AgentMessage::RequestPlan {
    plan_type: PlanType,
}
```

**Response:**
```rust
CoordinatorMessage::Plan {
    plan_type: PlanType,
    data: Vec<u8>,
    signature: [u8; 64],
}
```

### PUB/SUB (Port 9001)

Publish-subscribe for plan broadcasts.

**Published Message:**
```rust
BroadcastMessage::PlanUpdate {
    plan_type: PlanType,
    version: u64,
    plan_hash: [u8; 32],
}
```

---

## IPC Protocol (Agent ↔ Python)

Unix socket at `/tmp/gpu-aware.ipc`

### Get Plan

**Request:**
```json
{"type": "get_plan", "plan_type": "tac"}
```

**Response:**
```json
{
  "type": "plan",
  "plan_type": "tac",
  "data": {...},
  "signature": "base64..."
}
```

### Get Status

**Request:**
```json
{"type": "status"}
```

**Response:**
```json
{
  "type": "status",
  "connected": true,
  "leader": "coordinator-1",
  "plans_cached": ["tac", "ago", "fp8"]
}
```

---

## Error Responses

All endpoints return errors in consistent format:

```json
{
  "error": "Not found",
  "code": "NOT_FOUND",
  "details": "Plan 'tac' not found"
}
```

### HTTP Status Codes

| Code | Meaning |
|------|---------|
| 200 | Success |
| 400 | Bad request |
| 401 | Unauthorized |
| 404 | Not found |
| 500 | Internal error |
| 503 | Service unavailable |
