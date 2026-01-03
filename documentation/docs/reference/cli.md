# CLI Reference

Command-line interface for the GPU-Aware Training Stack.

## gpu-aware-coordinator

Central control plane coordinator.

### Global Options

```
gpu-aware-coordinator [OPTIONS] <COMMAND>

Options:
  -c, --config <FILE>    Configuration file path
  -h, --help             Print help
  -V, --version          Print version
```

### serve

Start the coordinator server.

```bash
gpu-aware-coordinator serve [OPTIONS]
```

**Options:**

| Option | Description | Default |
|--------|-------------|---------|
| `--admin-addr <ADDR>` | HTTP API bind address | `0.0.0.0:8080` |
| `--nng-addr <ADDR>` | NNG messaging bind address | `tcp://0.0.0.0:9000` |
| `--bootstrap` | Bootstrap new Raft cluster | `false` |
| `--join-peer <URL>` | Join existing cluster via peer | - |

**Examples:**

```bash
# Bootstrap new cluster
gpu-aware-coordinator --config coordinator.toml serve --bootstrap

# Join existing cluster
gpu-aware-coordinator --config coordinator.toml serve \
    --join-peer http://10.0.0.1:8080

# Custom addresses
gpu-aware-coordinator serve \
    --admin-addr 0.0.0.0:9080 \
    --nng-addr tcp://0.0.0.0:9100 \
    --bootstrap
```

### validate

Validate configuration file.

```bash
gpu-aware-coordinator validate [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--config <FILE>` | Configuration file to validate |

**Example:**

```bash
gpu-aware-coordinator validate --config coordinator.toml
# Output: Configuration is valid
```

---

## gpu-aware-agent

Per-node GPU agent.

### Global Options

```
gpu-aware-agent [OPTIONS] <COMMAND>

Options:
  -c, --config <FILE>    Configuration file path
  -h, --help             Print help
  -V, --version          Print version
```

### run

Start the agent.

```bash
gpu-aware-agent run [OPTIONS]
```

**Options:**

| Option | Description | Default |
|--------|-------------|---------|
| `--coordinator-addr <ADDR>` | Coordinator NNG address | `tcp://127.0.0.1:9000` |
| `--ipc-path <PATH>` | Unix socket path for Python IPC | `/tmp/gpu-aware.ipc` |
| `--node-id <ID>` | Override node ID | From config or hostname |

**Examples:**

```bash
# Basic start
gpu-aware-agent --config agent.toml run

# Custom coordinator
gpu-aware-agent run --coordinator-addr tcp://coordinator:9000

# Custom IPC path (multi-user)
gpu-aware-agent run --ipc-path /run/user/1000/gpu-aware.ipc
```

### validate

Validate configuration file.

```bash
gpu-aware-agent validate [OPTIONS]
```

**Example:**

```bash
gpu-aware-agent validate --config agent.toml
# Output: Configuration is valid
```

---

## gpu-awarectl

Control utility for cluster management (planned).

### status

Show cluster status.

```bash
gpu-awarectl status [OPTIONS]
```

**Options:**

| Option | Description | Default |
|--------|-------------|---------|
| `--coordinator <URL>` | Coordinator address | `http://localhost:8080` |
| `--api-key <KEY>` | API key for authentication | - |

**Example:**

```bash
gpu-awarectl status --coordinator http://coordinator:8080
```

### agents

List registered agents.

```bash
gpu-awarectl agents [OPTIONS]
```

**Example:**

```bash
gpu-awarectl agents --coordinator http://coordinator:8080
```

### plans

Manage optimization plans.

```bash
gpu-awarectl plans <SUBCOMMAND>
```

**Subcommands:**

| Command | Description |
|---------|-------------|
| `list` | List all plans |
| `show <TYPE>` | Show specific plan (tac, ago, fp8) |
| `regenerate` | Trigger plan regeneration |

**Examples:**

```bash
# List plans
gpu-awarectl plans list

# Show TAC plan
gpu-awarectl plans show tac

# Regenerate plans
gpu-awarectl plans regenerate
```

### tac

TAC-specific commands.

```bash
gpu-awarectl tac <SUBCOMMAND>
```

**Subcommands:**

| Command | Description |
|---------|-------------|
| `validate --topology <NODE>` | Dry-run TAC planner for a node |

**Example:**

```bash
gpu-awarectl tac validate --topology gpu-node-1
```

---

## Environment Variables

| Variable | Description | Used By |
|----------|-------------|---------|
| `RUST_LOG` | Log level (trace, debug, info, warn, error) | Both |
| `GPU_AWARE_CONFIG` | Config file path | Both |
| `GPU_AWARE_API_KEY` | API key override | Both |
| `GPU_AWARE_NODE_ID` | Node ID override | Both |

**Examples:**

```bash
# Debug logging
RUST_LOG=debug gpu-aware-coordinator serve --bootstrap

# Specific module debugging
RUST_LOG=gpu_aware_coordinator::planner=debug gpu-aware-coordinator serve

# Environment-based config
GPU_AWARE_API_KEY=secret gpu-aware-agent run
```

---

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | General error |
| 2 | Configuration error |
| 3 | Connection error |
| 4 | Authentication error |

---

## Signals

| Signal | Behavior |
|--------|----------|
| `SIGTERM` | Graceful shutdown |
| `SIGINT` | Graceful shutdown |
| `SIGHUP` | Reload configuration (planned) |
