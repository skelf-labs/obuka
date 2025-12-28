# API Reference

Complete reference for the GPU-aware training stack HTTP API.

## Base URL

```
http://coordinator:8080
```

## Authentication

Protected endpoints require the `X-API-Key` header:

```bash
curl -H "X-API-Key: your-api-key" http://coordinator:8080/api/v1/plans
```

## Endpoints Overview

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/healthz` | GET | No | Liveness probe |
| `/readyz` | GET | No | Readiness probe |
| `/status` | GET | No | Cluster status |
| `/metrics` | GET | No | Prometheus metrics |
| `/api/v1/agents` | GET | Yes | List registered agents |
| `/api/v1/topology` | POST | Yes | Submit topology |
| `/api/v1/plans` | GET | Yes | Get all plans |
| `/api/v1/plans/tac` | GET | Yes | Get TAC plan |
| `/api/v1/plans/ago` | GET | Yes | Get AGO plan |
| `/api/v1/plans/fp8` | GET | Yes | Get FP8 plan |
| `/api/v1/replan` | POST | Yes | Trigger replanning |

---

## Health & Status

### GET /healthz

Kubernetes liveness probe. Returns 200 if the process is running.

**Response:**
```
200 OK
ok
```

### GET /readyz

Kubernetes readiness probe. Returns 200 if ready to serve traffic.

**Response (Ready):**
```
200 OK
ready
```

**Response (Not Ready):**
```
503 Service Unavailable
not ready
```

### GET /status

Get cluster status information.

**Response:**
```json
{
  "node_id": "coordinator-1",
  "state": "Standalone",
  "is_leader": true,
  "leader_id": "coordinator-1",
  "connected_agents": 4,
  "plan_versions": {
    "tac": 3,
    "ago": 2,
    "fp8": 1
  }
}
```

### GET /metrics

Prometheus metrics endpoint.

**Response:**
```prometheus
# HELP gpu_aware_coordinator_up Coordinator is up
# TYPE gpu_aware_coordinator_up gauge
gpu_aware_coordinator_up 1

# HELP gpu_aware_coordinator_is_leader Whether this node is the Raft leader
# TYPE gpu_aware_coordinator_is_leader gauge
gpu_aware_coordinator_is_leader 1

# HELP gpu_aware_connected_agents Number of connected agents
# TYPE gpu_aware_connected_agents gauge
gpu_aware_connected_agents 4

# HELP gpu_aware_plan_version Current plan version
# TYPE gpu_aware_plan_version gauge
gpu_aware_plan_version{plan_type="tac"} 3
gpu_aware_plan_version{plan_type="ago"} 2
gpu_aware_plan_version{plan_type="fp8"} 1
```

---

## Agents

### GET /api/v1/agents

List all registered agents.

**Headers:**
```
X-API-Key: your-api-key
```

**Response:**
```json
{
  "agents": [
    {
      "node_id": "gpu-node-001",
      "hostname": "gpu-node-001.cluster.local",
      "gpu_count": 8,
      "connected_at": 1703721600000,
      "last_heartbeat": 1703725200000
    },
    {
      "node_id": "gpu-node-002",
      "hostname": "gpu-node-002.cluster.local",
      "gpu_count": 8,
      "connected_at": 1703721605000,
      "last_heartbeat": 1703725200000
    }
  ]
}
```

---

## Topology

### POST /api/v1/topology

Submit a GPU topology snapshot.

**Headers:**
```
X-API-Key: your-api-key
Content-Type: application/json
```

**Request Body:**
```json
{
  "node_id": "gpu-node-001",
  "gpus": [
    {
      "index": 0,
      "vendor": "nvidia",
      "model": "A100",
      "memory_bytes": 85899345920,
      "pcie_bus_id": "0000:3b:00.0",
      "peer_connections": [1, 2, 3, 4, 5, 6, 7]
    },
    {
      "index": 1,
      "vendor": "nvidia",
      "model": "A100",
      "memory_bytes": 85899345920,
      "pcie_bus_id": "0000:86:00.0",
      "peer_connections": [0, 2, 3, 4, 5, 6, 7]
    }
  ],
  "nics": [
    {
      "name": "eth0",
      "speed_gbps": 100,
      "numa_node": 0
    }
  ],
  "has_nvswitch": true,
  "timestamp_ms": 1703725200000
}
```

**Response:**
```json
{
  "accepted": true,
  "version": 5,
  "replan_triggered": true
}
```

---

## Plans

### GET /api/v1/plans

Get all current plans.

**Headers:**
```
X-API-Key: your-api-key
```

**Response:**
```json
{
  "plans": {
    "tac": {
      "version": 3,
      "plan_id": "tac-3",
      "generated_at": 1703725200000
    },
    "ago": {
      "version": 2,
      "plan_id": "ago-2",
      "generated_at": 1703725100000
    },
    "fp8": {
      "version": 1,
      "plan_id": "fp8-1",
      "generated_at": 1703724000000
    }
  }
}
```

### GET /api/v1/plans/tac

Get the current TAC (Topology-Aware Collectives) plan.

**Headers:**
```
X-API-Key: your-api-key
```

**Response:**
```json
{
  "plan_id": "tac-3",
  "version": 3,
  "hash": "a1b2c3d4...",
  "rings": [
    {
      "ring_id": "ring-0",
      "collective_type": "all_reduce",
      "ranks": [0, 1, 2, 3, 4, 5, 6, 7],
      "node_assignments": ["node-1", "node-1", "node-1", "node-1", "node-2", "node-2", "node-2", "node-2"],
      "intra_node": false,
      "nvlink_optimized": true
    }
  ],
  "hierarchy": {
    "levels": [
      {
        "name": "gpu",
        "groups": [[0, 1, 2, 3], [4, 5, 6, 7]]
      },
      {
        "name": "node",
        "groups": [[0, 1]]
      }
    ],
    "algorithms": ["ring", "tree"]
  },
  "fallback": {
    "mode": "auto",
    "retry_count": 3,
    "timeout_ms": 5000
  }
}
```

**Response (No Plan):**
```
404 Not Found
{
  "error": "Plan not found",
  "message": "No TAC plan has been generated yet"
}
```

### GET /api/v1/plans/ago

Get the current AGO (Async Gradient Overlap) plan.

**Response:**
```json
{
  "plan_id": "ago-2",
  "version": 2,
  "hash": "b2c3d4e5...",
  "buckets": [
    {
      "bucket_id": 0,
      "parameters": ["layer1.weight", "layer1.bias"],
      "size_bytes": 26214400,
      "priority": 0,
      "use_reduce_scatter": true
    }
  ],
  "stream_config": {
    "rs_priority": 0,
    "ag_priority": 0,
    "num_streams": 2
  },
  "optimizer_config": {
    "mode": "sharded",
    "shard_assignments": []
  },
  "watchdog": {
    "enabled": true,
    "timeout_ms": 30000,
    "action": "fallback"
  }
}
```

### GET /api/v1/plans/fp8

Get the current FP8 precision plan.

**Response:**
```json
{
  "plan_id": "fp8-1",
  "version": 1,
  "hash": "c3d4e5f6...",
  "format": "E4M3",
  "layer_policies": [
    {
      "layer_pattern": "*.attention.*",
      "enabled": true,
      "format_override": null,
      "per_channel": false
    },
    {
      "layer_pattern": "*.mlp.*",
      "enabled": true,
      "format_override": "E5M2",
      "per_channel": true
    }
  ],
  "scales": [],
  "fallback": {
    "enabled": true,
    "max_loss_spike": 0.08,
    "max_overflow_rate": 0.01,
    "violation_threshold": 3,
    "cooldown_steps": 100
  },
  "checkpoint": {
    "save_scales": true,
    "save_amax_history": true,
    "weight_precision": "bf16"
  }
}
```

### POST /api/v1/replan

Trigger plan regeneration.

**Headers:**
```
X-API-Key: your-api-key
```

**Response:**
```json
{
  "success": true,
  "message": "Replanning triggered",
  "new_versions": {
    "tac": 4,
    "ago": 3,
    "fp8": 2
  }
}
```

---

## Error Responses

All error responses follow this format:

```json
{
  "error": "Error Type",
  "message": "Detailed error message"
}
```

### Common Error Codes

| Status | Error | Description |
|--------|-------|-------------|
| 400 | Bad Request | Invalid request body |
| 401 | Unauthorized | Missing or invalid API key |
| 404 | Not Found | Resource not found |
| 500 | Internal Server Error | Server error |

---

## Python SDK

The Python SDK provides a high-level interface:

```python
from gpu_aware import Session

# Connect to local agent (which connects to coordinator)
with Session(run_id="run-1", model_id="llama") as session:
    # Get TAC config
    tac = session.get_tac_config()
    print(f"Rings: {len(tac.rings)}")

    # Get AGO config
    ago = session.get_ago_config()
    print(f"Buckets: {len(ago.buckets)}")

    # Get FP8 policy
    fp8 = session.get_fp8_policy()
    print(f"FP8 enabled: {fp8.enabled}")
```

---

## NNG Protocol (Agent Communication)

Agents communicate with the coordinator via NNG REQ/REP sockets using JSON messages.

### Message Types

**Register:**
```json
{
  "type": "register",
  "node_id": "gpu-node-001",
  "version": "0.1.0",
  "hostname": "gpu-node-001.cluster.local",
  "topology": { ... },
  "auth_token": "api-key"
}
```

**Heartbeat:**
```json
{
  "type": "heartbeat",
  "node_id": "gpu-node-001",
  "state": "healthy",
  "topology_hash": "...",
  "active_runs": ["run-1"]
}
```

**Request Plans:**
```json
{
  "type": "request_plan",
  "node_id": "gpu-node-001",
  "plan_types": ["tac", "ago", "fp8"],
  "current_versions": [["tac", 2], ["ago", 1]]
}
```

All NNG messages are encrypted with AES-256-GCM when authentication is enabled.
