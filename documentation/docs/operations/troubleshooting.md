# Troubleshooting Guide

Common issues and solutions for the GPU-Aware Training Stack.

## Quick Diagnostics

```bash
# Health check
curl http://coordinator:8080/healthz

# Readiness check
curl http://coordinator:8080/readyz

# Cluster status
curl http://coordinator:8080/status | jq

# Coordinator logs
journalctl -u gpu-aware-coordinator -f

# Agent logs
journalctl -u gpu-aware-agent -f
```

## Connection Issues

### Agent Cannot Connect to Coordinator

**Symptoms:**

- Agent logs show "Failed to dial coordinator"
- No agents appear in `/api/v1/agents`

**Diagnosis:**

```bash
# Check coordinator is listening
netstat -tlnp | grep 9000

# Test network connectivity
nc -zv coordinator.example.com 9000

# Check agent config
cat /etc/gpu-aware/agent.toml | grep coordinator_addr
```

**Solutions:**

=== "Firewall"

    ```bash
    # On coordinator
    ufw allow 9000/tcp
    ```

=== "Wrong Address"

    ```toml
    # agent.toml
    [agent]
    coordinator_addr = "tcp://correct-hostname:9000"
    ```

=== "DNS Issues"

    ```toml
    # Use IP address instead
    coordinator_addr = "tcp://10.0.0.1:9000"
    ```

### Agent Keeps Reconnecting

**Symptoms:**

- Repeated "Connecting to coordinator" messages
- Agent registered count fluctuates

**Diagnosis:**

```bash
# Check for auth failures
journalctl -u gpu-aware-agent | grep -i "auth\|unauthorized"

# Check for timeouts
journalctl -u gpu-aware-agent | grep -i "timeout"
```

**Solutions:**

1. **Auth token mismatch** - ensure `auth_token` matches coordinator's `api_key`
2. **Increase timeouts**:
   ```toml
   [messaging]
   recv_timeout_ms = 30000
   send_timeout_ms = 10000
   ```

## Authentication Issues

### 401 Unauthorized on API Calls

**Symptoms:**

- API calls return 401
- "Invalid or missing API key" error

**Diagnosis:**

```bash
# Check if API key is configured
grep api_key /etc/gpu-aware/coordinator.toml

# Test with API key
curl -H "X-API-Key: your-key" http://coordinator:8080/api/v1/plans
```

**Solutions:**

```bash
# Include API key in requests
curl -H "X-API-Key: your-api-key" http://coordinator:8080/api/v1/plans
```

### Agent Authentication Fails

**Symptoms:**

- "authentication failed" in coordinator logs
- Agent can't register

**Solutions:**

1. Coordinator's `api_key` must equal agent's `auth_token`
2. Both must be set or both must be unset
3. Restart agent after config change

## Plan Issues

### No Plans Generated

**Symptoms:**

- `/api/v1/plans` returns empty
- "Plan not found" errors

**Diagnosis:**

```bash
# Check if topology was submitted
curl -H "X-API-Key: key" http://coordinator:8080/api/v1/agents

# Check coordinator logs
journalctl -u gpu-aware-coordinator | grep -i "error\|fail"
```

**Solutions:**

1. **Submit topology first** - plans require at least one topology
2. **Trigger replan manually**:
   ```bash
   curl -X POST -H "X-API-Key: key" http://coordinator:8080/api/v1/replan
   ```

### Plan Signature Verification Failed

**Symptoms:**

- "signature verification failed" in agent logs
- Plans rejected by agent

**Solutions:**

1. **Re-register agent** - restart to receive new verifying key
2. **Coordinator restart** - generates new signing key, agents must re-register

## Python SDK Issues

### Cannot Connect to Agent IPC

**Symptoms:**

- "Connection refused" from Python
- "Failed to connect to IPC socket"

**Diagnosis:**

```bash
# Check socket exists
ls -la /tmp/gpu-aware.ipc

# Check agent is running
systemctl status gpu-aware-agent
```

**Solutions:**

1. **Start agent first**:
   ```bash
   systemctl start gpu-aware-agent
   sleep 2  # Wait for IPC socket
   ```

2. **Check IPC path matches**:
   ```python
   from gpu_aware import Session
   session = Session(ipc_path="/tmp/gpu-aware.ipc")
   ```

3. **Permission issues** - run Python as same user as agent

### Session Timeout

**Symptoms:**

- Python hangs on `get_tac_config()`
- Timeout errors

**Solutions:**

```python
# Increase timeout
session = Session(timeout=30)  # 30 seconds
```

## Performance Issues

### Slow Plan Generation

**Symptoms:**

- Replan takes >10 seconds
- High CPU during replanning

**Diagnosis:**

```bash
# Check topology size
curl -H "X-API-Key: key" http://coordinator:8080/api/v1/agents | jq '.agents | length'

# Check coordinator resources
top -p $(pgrep gpu-aware-coordinator)
```

**Solutions:**

- Plan generation scales with node count
- Reduce topology refresh frequency for large clusters
- Allocate 2+ CPU cores for >16 nodes

### High Memory Usage

**Symptoms:**

- Coordinator memory grows over time
- OOM kills

**Solutions:**

```toml
[storage]
cache_size = 536870912  # 512MB instead of 1GB
```

Or clean old data:

```bash
systemctl stop gpu-aware-coordinator
rm -rf /var/lib/gpu-aware/coordinator/coordinator.db
systemctl start gpu-aware-coordinator
```

## Storage Issues

### Database Corruption

**Symptoms:**

- "Failed to open database" errors
- Coordinator won't start

**Solutions:**

=== "Recover from Backup"

    ```bash
    systemctl stop gpu-aware-coordinator
    rm -rf /var/lib/gpu-aware/coordinator/coordinator.db
    cp -r /backup/coordinator.db /var/lib/gpu-aware/coordinator/
    systemctl start gpu-aware-coordinator
    ```

=== "Start Fresh"

    ```bash
    systemctl stop gpu-aware-coordinator
    rm -rf /var/lib/gpu-aware/coordinator/coordinator.db
    systemctl start gpu-aware-coordinator
    # Agents will re-register automatically
    ```

## Debugging

### Enable Debug Logging

```bash
# Environment variable
export RUST_LOG=debug
./gpu-aware-coordinator serve

# Or in systemd
# /etc/systemd/system/gpu-aware-coordinator.service
Environment=RUST_LOG=debug
```

### Log Specific Components

```bash
# Only debug messaging
export RUST_LOG=gpu_aware_coordinator::messaging=debug

# Only debug planner
export RUST_LOG=gpu_aware_coordinator::planner=debug

# Trace level (very verbose)
export RUST_LOG=trace
```

## Test Failures

### Tests Fail with "Failed to start coordinator"

**Solutions:**

```bash
# Build binaries first
cargo build

# Check for compilation errors
cargo build 2>&1 | head -50
```

### Port Binding Errors

**Symptoms:**

- "Address already in use"
- Tests fail intermittently

**Solutions:**

```bash
# Kill orphan processes
pkill -f gpu-aware-coordinator
pkill -f gpu-aware-agent
```

## Getting Help

### Gather Diagnostics

```bash
# Create diagnostics bundle
mkdir /tmp/gpu-aware-diag
journalctl -u gpu-aware-coordinator > /tmp/gpu-aware-diag/coordinator.log
journalctl -u gpu-aware-agent > /tmp/gpu-aware-diag/agent.log
cp /etc/gpu-aware/*.toml /tmp/gpu-aware-diag/
curl http://coordinator:8080/status > /tmp/gpu-aware-diag/status.json
tar czf gpu-aware-diag.tar.gz /tmp/gpu-aware-diag
```

### Report Issues

Include:

- Logs and configuration (redact API keys)
- Steps to reproduce
- Version: `gpu-aware-coordinator --version`
