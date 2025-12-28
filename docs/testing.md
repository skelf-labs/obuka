# Testing Guide

This guide covers the testing infrastructure for the GPU-aware training stack.

## Test Structure

```
tests/
├── common/
│   └── mod.rs           # Shared test utilities
├── agent_coordinator_test.rs   # Agent-Coordinator NNG tests
├── ffi_test.rs          # FFI/IPC server tests
├── e2e_test.rs          # Full end-to-end tests
├── integration_test.rs  # HTTP API tests
└── load_test.rs         # Performance tests
```

## Running Tests

### Build Prerequisites

Before running integration tests, build the binaries:

```bash
# Build debug binaries (required for tests)
cargo build

# Verify binaries exist
ls target/debug/gpu-aware-coordinator
ls target/debug/gpu-aware-agent
```

### Run All Tests

```bash
# Run all tests
cargo test

# Run with output visible
cargo test -- --nocapture

# Run specific test file
cargo test --test e2e_test

# Run specific test
cargo test --test ffi_test test_ffi_get_plans
```

### Test Categories

| Test File | Tests | Description |
|-----------|-------|-------------|
| `agent_coordinator_test.rs` | 6 | Agent-Coordinator NNG communication |
| `ffi_test.rs` | 8 | FFI/IPC server functionality |
| `e2e_test.rs` | 5 | Full stack integration |
| `integration_test.rs` | 15 | HTTP API endpoints |
| `load_test.rs` | 3 | Performance benchmarks |

## Integration Tests

### Agent-Coordinator Tests

Tests the NNG messaging layer between agents and coordinator:

```rust
#[tokio::test]
async fn test_agent_registers_with_coordinator() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "agent-1").await;

    let registered = common::wait_for_agent(
        &coordinator.http_addr,
        "agent-1",
        Duration::from_secs(5),
    ).await;

    assert!(registered, "Agent should register with coordinator");

    agent.shutdown().await;
    coordinator.shutdown().await;
}
```

**Test Coverage:**
- Agent registration via NNG
- Multiple agent registration
- Topology submission
- Plan version updates after replan
- Coordinator status accuracy
- IPC socket creation

### FFI/IPC Tests

Tests the IPC server that Python clients connect to:

```rust
#[tokio::test]
async fn test_ffi_get_plans() {
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "ffi-agent").await;

    // Wait for setup
    common::wait_for_ipc(&agent.ipc_path, Duration::from_secs(3)).await;

    // Connect IPC client
    let ipc_client = TestIpcClient::connect(&agent.ipc_path)
        .expect("Failed to connect to IPC");

    // Send request
    let response = ipc_client
        .send_request(&FfiRequest::GetPlans)
        .expect("Failed to send request");

    match response {
        FfiResponse::Plans { tac_version, ago_version, fp8_version } => {
            println!("Got plan versions: tac={}, ago={}, fp8={}",
                     tac_version, ago_version, fp8_version);
        }
        _ => panic!("Unexpected response"),
    }

    agent.shutdown().await;
    coordinator.shutdown().await;
}
```

**Test Coverage:**
- GetPlans request/response
- StartSession / EndSession
- GetTacConfig / GetAgoConfig / GetFp8Policy
- SubmitMetrics
- Invalid request handling

### End-to-End Tests

Tests the complete flow simulating real training jobs:

```rust
#[tokio::test]
async fn test_full_training_session_flow() {
    // 1. Start coordinator
    let coordinator = common::start_coordinator().await;

    // 2. Start agent
    let agent = common::start_agent(&coordinator.nng_addr, "gpu-node-1").await;

    // 3. Wait for registration
    common::wait_for_agent(&coordinator.http_addr, "gpu-node-1", Duration::from_secs(5)).await;

    // 4. Submit topology (8 GPUs)
    common::submit_topology(&coordinator.http_addr, "gpu-node-1", 8).await;
    common::trigger_replan(&coordinator.http_addr).await;

    // 5. Connect IPC client (simulating Python SDK)
    let ipc_client = TestIpcClient::connect(&agent.ipc_path).unwrap();

    // 6. Start training session
    ipc_client.send_request(&FfiRequest::StartSession {
        run_id: "training-run-1".to_string(),
        model_id: "llama-7b".to_string(),
    }).unwrap();

    // 7. Get configurations
    ipc_client.send_request(&FfiRequest::GetTacConfig).unwrap();
    ipc_client.send_request(&FfiRequest::GetAgoConfig).unwrap();

    // 8. Submit training metrics
    for step in [100, 200, 300] {
        ipc_client.send_request(&FfiRequest::SubmitMetrics {
            run_id: "training-run-1".to_string(),
            step,
            metrics: serde_json::json!({"loss": 0.5, "throughput": 1000.0}),
        }).unwrap();
    }

    // 9. End session
    ipc_client.send_request(&FfiRequest::EndSession {
        run_id: "training-run-1".to_string(),
    }).unwrap();

    agent.shutdown().await;
    coordinator.shutdown().await;
}
```

**Test Coverage:**
- Full training session lifecycle
- Multi-agent cluster (3 nodes, 24 GPUs)
- Plan refresh during active session
- Continuous metrics submission (50 iterations)
- Cluster status accuracy

## Test Utilities

### TestCoordinator

Spawns a coordinator process for testing:

```rust
pub struct TestCoordinator {
    pub http_addr: String,   // HTTP API address
    pub nng_addr: String,    // NNG messaging address
    process: Option<Child>,
    data_dir: tempfile::TempDir,
}

// Usage
let coordinator = common::start_coordinator().await;
println!("HTTP: {}", coordinator.http_addr);  // http://127.0.0.1:XXXXX
println!("NNG: {}", coordinator.nng_addr);    // tcp://127.0.0.1:XXXXX
coordinator.shutdown().await;
```

### TestAgent

Spawns an agent process for testing:

```rust
pub struct TestAgent {
    pub node_id: String,
    pub ipc_path: String,    // IPC socket path
    process: Option<Child>,
}

// Usage
let agent = common::start_agent(&coordinator.nng_addr, "my-agent").await;
println!("IPC: {}", agent.ipc_path);  // /tmp/.tmpXXXXX/agent.ipc
agent.shutdown().await;
```

### TestIpcClient

NNG IPC client for testing FFI server:

```rust
pub struct TestIpcClient {
    socket: nng::Socket,
}

impl TestIpcClient {
    pub fn connect(ipc_path: &str) -> Result<Self, nng::Error>;
    pub fn send_request(&self, request: &FfiRequest) -> Result<FfiResponse, String>;
}

// Usage
let client = TestIpcClient::connect(&agent.ipc_path)?;
let response = client.send_request(&FfiRequest::GetPlans)?;
```

### Helper Functions

```rust
// Wait for agent to appear in coordinator's agent list
pub async fn wait_for_agent(
    http_addr: &str,
    node_id: &str,
    timeout: Duration
) -> bool;

// Submit GPU topology for a node
pub async fn submit_topology(
    http_addr: &str,
    node_id: &str,
    gpu_count: usize
) -> bool;

// Trigger plan regeneration
pub async fn trigger_replan(http_addr: &str) -> bool;

// Wait for IPC socket to be available
pub async fn wait_for_ipc(ipc_path: &str, timeout: Duration) -> bool;
```

## FFI Message Types

### Requests

```rust
#[derive(Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FfiRequest {
    GetPlans,
    StartSession { run_id: String, model_id: String },
    EndSession { run_id: String },
    SubmitMetrics { run_id: String, step: u64, metrics: serde_json::Value },
    GetTacConfig,
    GetAgoConfig,
    GetFp8Policy,
}
```

### Responses

```rust
#[derive(Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FfiResponse {
    Plans { tac_version: u64, ago_version: u64, fp8_version: u64 },
    SessionStarted { session_id: String },
    SessionEnded,
    MetricsAck,
    TacConfig { rings: Vec<TacRingConfig> },
    AgoConfig { buckets: Vec<AgoBucketConfig> },
    Fp8Policy { enabled: bool, format: String, layers: Vec<String> },
    Error { message: String },
}
```

## Writing New Tests

### 1. Create Test File

```rust
// tests/my_test.rs
use std::time::Duration;

mod common;

#[tokio::test]
async fn test_my_feature() {
    // Start infrastructure
    let coordinator = common::start_coordinator().await;
    let agent = common::start_agent(&coordinator.nng_addr, "test-agent").await;

    // Wait for setup
    common::wait_for_agent(&coordinator.http_addr, "test-agent", Duration::from_secs(5)).await;

    // Your test logic here

    // Cleanup
    agent.shutdown().await;
    coordinator.shutdown().await;
}
```

### 2. Add Dependencies (if needed)

```toml
# Cargo.toml
[dev-dependencies]
tokio = { workspace = true }
nng = { workspace = true }
serde = { workspace = true }
serde_json = { workspace = true }
reqwest = { version = "0.12", features = ["json"] }
tempfile = "3"
```

### 3. Run Your Test

```bash
cargo test --test my_test -- --nocapture
```

## Test Configuration

Tests use temporary directories and random ports:

- **Data directories**: Created via `tempfile::tempdir()`
- **HTTP ports**: Allocated via `TcpListener::bind("127.0.0.1:0")`
- **NNG ports**: Allocated similarly with port+1 for pubsub
- **IPC sockets**: Created in temp directory

This ensures tests can run in parallel without conflicts.

## Debugging Tests

### Enable Trace Logging

```bash
RUST_LOG=debug cargo test --test e2e_test -- --nocapture
```

### Run Single Test

```bash
cargo test --test ffi_test test_ffi_get_plans -- --nocapture
```

### Check Process Output

Tests inherit stdout/stderr from child processes, so coordinator and agent logs are visible with `--nocapture`.

## Continuous Integration

Example CI configuration:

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
        run: cargo test --all
```

## Known Limitations

1. **Individual plan endpoints**: The `/api/v1/plans/tac`, `/api/v1/plans/ago`, `/api/v1/plans/fp8` endpoints return 404 even after plan generation. Use `/status` to check plan versions instead.

2. **Timing sensitivity**: Some tests use `sleep()` to wait for async operations. Increase timeouts if tests are flaky on slow systems.

3. **Port conflicts**: Tests use random ports but may occasionally conflict. Re-running usually resolves this.
