# Troubleshooting Guide

Common issues and solutions for the GPU-aware training stack.

## Quick Diagnostics

```bash
# Check coordinator health
curl http://coordinator:8080/healthz

# Check coordinator readiness
curl http://coordinator:8080/readyz

# Check coordinator status
curl http://coordinator:8080/status

# Check coordinator logs
journalctl -u gpu-aware-coordinator -f

# Check agent logs
journalctl -u gpu-aware-agent -f
```

---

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

1. **Firewall blocking port 9000:**
   ```bash
   # On coordinator
   ufw allow 9000/tcp
   ```

2. **Wrong coordinator address:**
   ```toml
   # agent.toml
   [agent]
   coordinator_addr = "tcp://correct-hostname:9000"
   ```

3. **DNS resolution failure:**
   ```bash
   # Use IP address instead
   coordinator_addr = "tcp://10.0.0.1:9000"
   ```

### Agent Keeps Reconnecting

**Symptoms:**
- Repeated "Connecting to coordinator" messages
- Agent registered count fluctuates

**Diagnosis:**
```bash
# Check for authentication failures
journalctl -u gpu-aware-agent | grep -i "auth\|unauthorized"

# Check for timeout issues
journalctl -u gpu-aware-agent | grep -i "timeout"
```

**Solutions:**

1. **Auth token mismatch:**
   ```toml
   # agent.toml - must match coordinator's api_key
   [agent]
   auth_token = "same-key-as-coordinator"
   ```

2. **Increase timeouts:**
   ```toml
   [messaging]
   recv_timeout_ms = 30000
   send_timeout_ms = 10000
   ```

---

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

1. **Include API key in requests:**
   ```bash
   curl -H "X-API-Key: your-api-key" http://coordinator:8080/api/v1/plans
   ```

2. **Check key matches:**
   ```bash
   # Compare keys (be careful with shell escaping)
   diff <(grep api_key /etc/gpu-aware/coordinator.toml) \
        <(grep auth_token /etc/gpu-aware/agent.toml)
   ```

### Agent Authentication Fails

**Symptoms:**
- "authentication failed" in coordinator logs
- Agent can't register

**Diagnosis:**
```bash
# Check coordinator logs
journalctl -u gpu-aware-coordinator | grep "authentication"
```

**Solutions:**

1. **Sync auth tokens:**
   - Coordinator's `api_key` must equal agent's `auth_token`
   - Both must be set or both must be unset

2. **Restart after config change:**
   ```bash
   systemctl restart gpu-aware-agent
   ```

---

## Plan Issues

### No Plans Generated

**Symptoms:**
- `/api/v1/plans` returns empty
- "Plan not found" errors

**Diagnosis:**
```bash
# Check if topology was submitted
curl -H "X-API-Key: key" http://coordinator:8080/api/v1/agents

# Check coordinator logs for errors
journalctl -u gpu-aware-coordinator | grep -i "error\|fail"
```

**Solutions:**

1. **Submit topology first:**
   - Plans require at least one topology submission
   - Agents auto-submit on startup

2. **Trigger replan manually:**
   ```bash
   curl -X POST -H "X-API-Key: key" http://coordinator:8080/api/v1/replan
   ```

3. **Check for planner errors:**
   ```bash
   journalctl -u gpu-aware-coordinator | grep -i "planner\|plan"
   ```

### Plan Signature Verification Failed

**Symptoms:**
- "signature verification failed" in agent logs
- Plans rejected by agent

**Diagnosis:**
```bash
journalctl -u gpu-aware-agent | grep "signature"
```

**Solutions:**

1. **Re-register agent:**
   ```bash
   systemctl restart gpu-aware-agent
   # Agent receives new verifying key on registration
   ```

2. **Check coordinator wasn't restarted:**
   - Coordinator generates new signing key on each start
   - Agents must re-register after coordinator restart

---

## Python SDK Issues

### Cannot Connect to Agent IPC

**Symptoms:**
- "Connection refused" from Python
- "Failed to connect to IPC socket"

**Diagnosis:**
```bash
# Check socket exists
ls -la /tmp/gpu-aware.ipc

# Check socket permissions
stat /tmp/gpu-aware.ipc

# Check agent is running
systemctl status gpu-aware-agent
```

**Solutions:**

1. **Start agent first:**
   ```bash
   systemctl start gpu-aware-agent
   # Wait for IPC socket to be created
   sleep 2
   ```

2. **Check IPC path matches:**
   ```python
   # Python
   from gpu_aware import Session
   session = Session(ipc_path="/tmp/gpu-aware.ipc")
   ```

3. **Permission issues:**
   ```bash
   # Run Python as same user as agent
   # Or adjust IPC path to user-accessible location
   ```

### Session Timeout

**Symptoms:**
- Python hangs on `get_tac_config()`
- Timeout errors

**Diagnosis:**
```bash
# Check agent logs
journalctl -u gpu-aware-agent | grep -i "ffi\|ipc"
```

**Solutions:**

1. **Increase timeout:**
   ```python
   session = Session(timeout=30)  # 30 seconds
   ```

2. **Check agent is connected:**
   ```bash
   curl http://coordinator:8080/api/v1/agents | grep $(hostname)
   ```

---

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

1. **Large cluster optimization:**
   - Plan generation scales with node count
   - Consider reducing topology refresh frequency

2. **Resource allocation:**
   ```bash
   # Increase coordinator resources
   # CPU: 2+ cores recommended for >16 nodes
   ```

### High Memory Usage

**Symptoms:**
- Coordinator memory grows over time
- OOM kills

**Diagnosis:**
```bash
# Check memory usage
ps aux | grep gpu-aware-coordinator

# Check sled database size
du -sh /var/lib/gpu-aware/coordinator/
```

**Solutions:**

1. **Adjust cache size:**
   ```toml
   [storage]
   cache_size = 536870912  # 512MB instead of 1GB
   ```

2. **Clean old data:**
   ```bash
   # Stop coordinator
   systemctl stop gpu-aware-coordinator
   # Remove old database (will lose history)
   rm -rf /var/lib/gpu-aware/coordinator/coordinator.db
   systemctl start gpu-aware-coordinator
   ```

---

## Storage Issues

### Database Corruption

**Symptoms:**
- "Failed to open database" errors
- Coordinator won't start

**Diagnosis:**
```bash
# Check database files
ls -la /var/lib/gpu-aware/coordinator/

# Check disk space
df -h /var/lib/gpu-aware/
```

**Solutions:**

1. **Recover from backup:**
   ```bash
   systemctl stop gpu-aware-coordinator
   rm -rf /var/lib/gpu-aware/coordinator/coordinator.db
   cp -r /backup/coordinator.db /var/lib/gpu-aware/coordinator/
   systemctl start gpu-aware-coordinator
   ```

2. **Start fresh (loses state):**
   ```bash
   systemctl stop gpu-aware-coordinator
   rm -rf /var/lib/gpu-aware/coordinator/coordinator.db
   systemctl start gpu-aware-coordinator
   # Agents will re-register automatically
   ```

---

## Debugging

### Enable Debug Logging

```bash
# Set environment variable
export RUST_LOG=debug

# Or in systemd service
# /etc/systemd/system/gpu-aware-coordinator.service
Environment=RUST_LOG=debug

systemctl daemon-reload
systemctl restart gpu-aware-coordinator
```

### Trace-Level Logging

```bash
export RUST_LOG=trace
# Warning: Very verbose, use only for debugging
```

### Log Specific Components

```bash
# Only debug messaging
export RUST_LOG=gpu_aware_coordinator::messaging=debug

# Only debug planner
export RUST_LOG=gpu_aware_coordinator::planner=debug
```

---

## Testing Issues

### Tests Fail with "Failed to start coordinator"

**Symptoms:**
- Integration tests fail immediately
- "Failed to start coordinator" or "Failed to start agent"

**Diagnosis:**
```bash
# Check binaries exist
ls target/debug/gpu-aware-coordinator
ls target/debug/gpu-aware-agent

# Try running manually
./target/debug/gpu-aware-coordinator --help
```

**Solutions:**

1. **Build binaries first:**
   ```bash
   cargo build
   ```

2. **Check for compilation errors:**
   ```bash
   cargo build 2>&1 | head -50
   ```

### Tests Fail with Port Binding Errors

**Symptoms:**
- "Address already in use"
- Tests fail intermittently

**Diagnosis:**
```bash
# Check for lingering processes
pgrep -f gpu-aware
```

**Solutions:**

1. **Kill orphan processes:**
   ```bash
   pkill -f gpu-aware-coordinator
   pkill -f gpu-aware-agent
   ```

2. **Wait and retry:**
   - Tests use random ports but may occasionally conflict
   - Re-running usually resolves this

### IPC Connection Fails in Tests

**Symptoms:**
- "Failed to connect to IPC"
- `wait_for_ipc` times out

**Diagnosis:**
```bash
# Run with output visible
cargo test --test ffi_test -- --nocapture
```

**Solutions:**

1. **Increase wait time:**
   ```rust
   common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(10)).await;
   ```

2. **Check agent started properly:**
   - Look for "FFI server listening" in test output

### Topology Submission Fails in Tests

**Symptoms:**
- `submit_topology` returns false
- "Topology submission should succeed" assertion fails

**Diagnosis:**
```bash
# Run single test with output
cargo test --test agent_coordinator_test test_topology_triggers -- --nocapture
```

**Solutions:**

1. **Check JSON format:**
   - TopologySnapshot requires all fields including `hash` as `[u8; 32]`
   - See `tests/common/mod.rs` for correct format

2. **Verify agent registered:**
   ```rust
   assert!(common::wait_for_agent(&coordinator.http_addr, node_id, timeout).await);
   ```

### Individual Plan Endpoints Return 404

**Note:** This is a known limitation, not a test failure.

**Symptoms:**
- `/api/v1/plans/tac`, `/api/v1/plans/ago`, `/api/v1/plans/fp8` return 404
- Plans are generated (visible in logs) but endpoints return empty

**Workaround:**

Use `/status` endpoint to check plan versions:
```bash
curl http://coordinator:8080/status | jq '.plan_versions'
```

Or use `/api/v1/plans` for plan summaries:
```bash
curl -H "X-API-Key: key" http://coordinator:8080/api/v1/plans
```

---

## Getting Help

1. **Check logs first:**
   ```bash
   journalctl -u gpu-aware-coordinator -n 100
   journalctl -u gpu-aware-agent -n 100
   ```

2. **Gather diagnostics:**
   ```bash
   # Create diagnostics bundle
   mkdir /tmp/gpu-aware-diag
   journalctl -u gpu-aware-coordinator > /tmp/gpu-aware-diag/coordinator.log
   journalctl -u gpu-aware-agent > /tmp/gpu-aware-diag/agent.log
   cp /etc/gpu-aware/*.toml /tmp/gpu-aware-diag/
   curl http://coordinator:8080/status > /tmp/gpu-aware-diag/status.json
   tar czf gpu-aware-diag.tar.gz /tmp/gpu-aware-diag
   ```

3. **Report issues:**
   - Include logs and configuration (redact API keys)
   - Describe steps to reproduce
   - Include version information: `gpu-aware-coordinator --version`
