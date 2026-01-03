# Testing Guide

How to run and write tests for the GPU-Aware Training Stack.

## Running Tests

### All Tests

```bash
# Build debug binaries (required for integration tests)
cargo build

# Run all tests
cargo test

# Run with output visible
cargo test -- --nocapture
```

### Specific Test Suites

```bash
# Unit tests only
cargo test --lib

# Integration tests
cargo test --test agent_coordinator_test
cargo test --test ffi_test
cargo test --test e2e_test

# Single test
cargo test test_agent_registers_with_coordinator -- --nocapture
```

### Test Coverage

| Test Suite | Tests | Description |
|------------|-------|-------------|
| `agent_coordinator_test` | 6 | Agent-coordinator communication |
| `ffi_test` | 8 | Python IPC server |
| `e2e_test` | 5 | End-to-end training simulation |
| `integration_test` | 15 | HTTP API |
| Load tests | 3 | Performance under load |

## Test Architecture

### Test Helpers

Tests use shared utilities in `tests/common/`:

```rust
use common::{CoordinatorHandle, AgentHandle, wait_for_agent};

// Start coordinator
let coordinator = CoordinatorHandle::spawn().await;

// Start agent
let agent = AgentHandle::spawn(&coordinator.nng_addr).await;

// Wait for registration
wait_for_agent(&coordinator.http_addr, "node-1", timeout).await;
```

### Port Allocation

Tests use random ports to avoid conflicts:

```rust
fn get_random_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}
```

## Writing Tests

### Integration Test Template

```rust
#[tokio::test]
async fn test_my_feature() {
    // 1. Start coordinator
    let coordinator = CoordinatorHandle::spawn().await;

    // 2. Wait for coordinator to be ready
    common::wait_for_health(&coordinator.http_addr, Duration::from_secs(5)).await;

    // 3. Start agent
    let agent = AgentHandle::spawn(&coordinator.nng_addr).await;

    // 4. Wait for agent registration
    common::wait_for_agent(
        &coordinator.http_addr,
        "test-agent",
        Duration::from_secs(10)
    ).await;

    // 5. Perform test actions
    let response = reqwest::get(format!(
        "http://{}/api/v1/agents",
        coordinator.http_addr
    )).await.unwrap();

    // 6. Assert results
    assert!(response.status().is_success());
    let agents: AgentsResponse = response.json().await.unwrap();
    assert_eq!(agents.agents.len(), 1);
}
```

### Unit Test Template

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_plan_generation() {
        let topology = create_test_topology(4); // 4 GPUs
        let planner = TacPlanner::new();

        let plan = planner.generate(&topology).unwrap();

        assert_eq!(plan.rings.len(), 1);
        assert_eq!(plan.rings[0].ranks.len(), 4);
    }

    #[test]
    fn test_signature_verification() {
        let (signing_key, verifying_key) = generate_keypair();
        let plan = create_test_plan();

        let signature = sign_plan(&plan, &signing_key);
        let verified = verify_signature(&plan, &signature, &verifying_key);

        assert!(verified);
    }
}
```

### Test Fixtures

Create test fixtures in `tests/fixtures/`:

```rust
pub fn create_test_topology(gpu_count: usize) -> TopologySnapshot {
    TopologySnapshot {
        hostname: "test-node".to_string(),
        gpus: (0..gpu_count).map(|i| GpuInfo {
            index: i,
            uuid: format!("GPU-{}", i),
            name: "Test GPU".to_string(),
            memory_bytes: 16 * 1024 * 1024 * 1024,
            nvlink_peers: vec![],
        }).collect(),
        nics: vec![],
        hash: [0u8; 32],
    }
}
```

## Test Categories

### Unit Tests

Test individual functions and modules:

```rust
// In crates/coordinator/src/planner/tac.rs
#[cfg(test)]
mod tests {
    #[test]
    fn test_ring_optimization() { ... }

    #[test]
    fn test_hierarchical_groups() { ... }
}
```

### Integration Tests

Test component interactions:

```rust
// In tests/agent_coordinator_test.rs
#[tokio::test]
async fn test_agent_registers_with_coordinator() { ... }

#[tokio::test]
async fn test_topology_triggers_plan_generation() { ... }
```

### End-to-End Tests

Test full workflows:

```rust
// In tests/e2e_test.rs
#[tokio::test]
async fn test_training_workflow() {
    // Start coordinator
    // Start agent
    // Submit topology
    // Get plans
    // Simulate training step
}
```

### Load Tests

Test performance under load:

```rust
// In tests/integration_test.rs
#[tokio::test]
async fn load_test_topology_submission() {
    // Submit 100 topologies concurrently
    let handles: Vec<_> = (0..100).map(|i| {
        tokio::spawn(submit_topology(i))
    }).collect();

    for handle in handles {
        handle.await.unwrap();
    }
}
```

## Debugging Tests

### Verbose Output

```bash
# Show test output
cargo test -- --nocapture

# Show only failed tests
cargo test -- --nocapture 2>&1 | grep -A 20 "FAILED"
```

### Debug Logging

```bash
# Enable debug logs
RUST_LOG=debug cargo test test_name -- --nocapture

# Enable trace logs
RUST_LOG=trace cargo test test_name -- --nocapture
```

### Single Test Debugging

```bash
# Run single test with backtrace
RUST_BACKTRACE=1 cargo test test_agent_registers -- --nocapture
```

## Common Issues

### Port Conflicts

```bash
# Kill orphan processes
pkill -f gpu-aware-coordinator
pkill -f gpu-aware-agent
```

### Timeout Failures

Increase timeouts in tests:

```rust
common::wait_for_agent(
    &coordinator.http_addr,
    "node-1",
    Duration::from_secs(30), // Increase from 10s
).await;
```

### Binary Not Found

```bash
# Ensure debug binaries are built
cargo build

# Verify binaries exist
ls target/debug/gpu-aware-coordinator
ls target/debug/gpu-aware-agent
```

## CI Integration

### GitHub Actions

```yaml
# .github/workflows/test.yml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: dtolnay/rust-toolchain@stable

      - name: Build
        run: cargo build

      - name: Run tests
        run: cargo test

      - name: Run clippy
        run: cargo clippy -- -D warnings
```

## Python Tests

### Run Python Tests

```bash
cd python
pip install -e .
pytest tests/ -v
```

### Python Test Structure

```python
# python/tests/test_client.py
import pytest
from gpu_aware import GpuAwareClient

def test_client_connects():
    # Requires agent running
    client = GpuAwareClient(ipc_path="/tmp/gpu-aware.ipc")
    assert client.is_connected()

def test_get_tac_plan():
    client = GpuAwareClient()
    plan = client.get_plan("tac")
    assert plan is not None
```
