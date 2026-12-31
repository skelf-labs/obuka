# Configuration Reference

Complete reference for all configuration options in the GPU-aware training stack.

## Configuration File Format

Configuration files use TOML format. Both coordinator and agent use the same schema but different sections.

```toml
# Required
node_id = "unique-node-identifier"

[coordinator]
# Coordinator-specific settings

[agent]
# Agent-specific settings

[storage]
# Persistence settings

[tac]
# Topology-Aware Collectives settings

[ago]
# Async Gradient Overlap settings

[fp8]
# FP8 precision settings

[observability]
# Logging and metrics settings
```

## Core Settings

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `node_id` | string | **required** | Unique identifier for this node |

## Coordinator Section `[coordinator]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `admin_addr` | string | `"0.0.0.0:8080"` | HTTP API bind address |
| `nng_addr` | string | `"tcp://0.0.0.0:9000"` | NNG messaging bind address |
| `api_key` | string | `null` | API key for authentication. **Required for production** |
| `raft_peers` | array | `[]` | Peer addresses for Raft cluster (future) |
| `leader_only_writes` | bool | `true` | Only leader accepts writes |
| `joint_planning` | bool | `true` | Cross-aware joint planning. `false` runs the independent TAC/AGO/FP8 planners |
| `heartbeat_ms` | u64 | `500` | Raft heartbeat interval |
| `election_timeout_ms` | u64 | `2000` | Raft election timeout |

### Example

```toml
[coordinator]
admin_addr = "0.0.0.0:8080"
nng_addr = "tcp://0.0.0.0:9000"
joint_planning = true
api_key = "secure-random-key-here"
```

## Agent Section `[agent]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `coordinator_addr` | string | `"tcp://127.0.0.1:9000"` | Coordinator address to connect to |
| `ipc_path` | string | `"/tmp/gpu-aware-agent.ipc"` | Unix socket path for Python FFI |
| `auth_token` | string | `null` | Auth token (must match coordinator's `api_key`) |
| `reconnect_ms` | u64 | `5000` | Reconnect interval on disconnect |
| `heartbeat_ms` | u64 | `1000` | Heartbeat interval to coordinator |
| `discover_topology` | bool | `true` | Auto-discover GPU topology |

### Example

```toml
[agent]
coordinator_addr = "tcp://coordinator.example.com:9000"
ipc_path = "/tmp/gpu-aware.ipc"
auth_token = "secure-random-key-here"
heartbeat_ms = 5000
```

## Storage Section `[storage]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `data_dir` | string | `"/var/lib/gpu-aware"` | Directory for persistent data |
| `flush_interval_ms` | u64 | `1000` | Disk flush interval |
| `compression` | bool | `false` | Enable data compression |
| `cache_size` | u64 | `1073741824` | In-memory cache size (1GB) |

### Example

```toml
[storage]
data_dir = "/var/lib/gpu-aware/data"
flush_interval_ms = 500
cache_size = 2147483648  # 2GB
```

## TAC Section `[tac]`

Topology-Aware Collectives configuration.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | `true` | Enable TAC feature |
| `topology_refresh_sec` | u64 | `900` | Topology refresh interval (15 min) |
| `bandwidth_skew_pct` | f64 | `15.0` | Bandwidth skew threshold for replan |
| `fallback_mode` | string | `"auto"` | Fallback mode: `auto`, `retry`, `abort` |
| `plan_signature_required` | bool | `true` | Require signed plans |
| `telemetry_sample_rate` | f64 | `0.1` | Telemetry sampling rate (10%) |

### Example

```toml
[tac]
enabled = true
topology_refresh_sec = 600
bandwidth_skew_pct = 20.0
fallback_mode = "auto"
```

## AGO Section `[ago]`

Async Gradient Overlap configuration.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | `true` | Enable AGO feature |
| `bucket_cap_mb` | u64 | `25` | Maximum bucket size in MB |
| `autotune_warmup_steps` | u64 | `512` | Warmup steps before autotuning |
| `stream_priority_rs` | i32 | `0` | CUDA stream priority for reduce-scatter |
| `stream_priority_ag` | i32 | `0` | CUDA stream priority for all-gather |
| `optimizer_mode` | string | `"sharded"` | Optimizer mode: `sharded`, `replicated` |
| `pipeline_reserve_bw_pct` | f64 | `10.0` | Reserved bandwidth for pipeline comms |
| `watchdog_timeout_ms` | u64 | `30000` | Watchdog timeout (30s) |
| `telemetry_interval_steps` | u64 | `100` | Telemetry reporting interval |

### Example

```toml
[ago]
enabled = true
bucket_cap_mb = 50
optimizer_mode = "sharded"
watchdog_timeout_ms = 60000
```

## FP8 Section `[fp8]`

FP8 precision configuration.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `enabled` | bool | `true` | Enable FP8 feature |
| `format` | string | `"E4M3"` | FP8 format: `E4M3` or `E5M2` |
| `calibration_steps` | u64 | `512` | Calibration steps for scaling |
| `scale_granularity` | string | `"tensor"` | Scale granularity: `tensor`, `channel` |
| `fallback_on_overflow` | bool | `true` | Fallback to BF16 on overflow |
| `max_loss_spike` | f64 | `0.08` | Max loss spike before fallback (8%) |
| `telemetry_interval_steps` | u64 | `100` | Telemetry reporting interval |
| `policy_signature_required` | bool | `true` | Require signed policies |
| `checkpoint_precision` | bool | `true` | Use full precision in checkpoints |

### Example

```toml
[fp8]
enabled = true
format = "E4M3"
calibration_steps = 1024
max_loss_spike = 0.05
```

## Observability Section `[observability]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `tracing_enabled` | bool | `true` | Enable tracing |
| `log_level` | string | `"info"` | Log level: `trace`, `debug`, `info`, `warn`, `error` |
| `metrics_enabled` | bool | `true` | Enable Prometheus metrics |
| `metrics_addr` | string | `"0.0.0.0:9090"` | Metrics endpoint address |
| `json_logs` | bool | `false` | Use JSON log format |

### Example

```toml
[observability]
log_level = "debug"
json_logs = true
metrics_addr = "0.0.0.0:9090"
```

## Messaging Section `[messaging]`

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `send_timeout_ms` | u64 | `5000` | Message send timeout |
| `recv_timeout_ms` | u64 | `10000` | Message receive timeout |
| `max_message_size` | usize | `16777216` | Max message size (16MB) |
| `json_fallback` | bool | `false` | Use JSON instead of rkyv |

## Complete Example

### Coordinator Configuration

```toml
node_id = "coordinator-prod-1"

[coordinator]
admin_addr = "0.0.0.0:8080"
nng_addr = "tcp://0.0.0.0:9000"
api_key = "your-secure-api-key-32chars"

[storage]
data_dir = "/var/lib/gpu-aware/coordinator"
cache_size = 2147483648

[tac]
enabled = true
topology_refresh_sec = 600

[ago]
enabled = true
bucket_cap_mb = 50

[fp8]
enabled = true
format = "E4M3"

[observability]
log_level = "info"
json_logs = true
```

### Agent Configuration

```toml
node_id = "gpu-node-001"

[agent]
coordinator_addr = "tcp://coordinator.cluster.local:9000"
auth_token = "your-secure-api-key-32chars"
ipc_path = "/tmp/gpu-aware.ipc"
heartbeat_ms = 5000

[storage]
data_dir = "/var/lib/gpu-aware/agent"

[observability]
log_level = "info"
```

## Environment Variables

Configuration values can be overridden via environment variables:

| Variable | Description |
|----------|-------------|
| `RUST_LOG` | Override log level (e.g., `info`, `debug`) |
| `GPU_AWARE_CONFIG` | Path to config file |
| `GPU_AWARE_API_KEY` | Override API key |

## Security Considerations

1. **Always set `api_key`** in production
2. Keep config files readable only by the service user: `chmod 600 /etc/gpu-aware/*.toml`
3. Use a cryptographically random API key (32+ characters)
4. The `auth_token` on agents must match the coordinator's `api_key`
