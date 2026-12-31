//! Common test utilities for integration tests.
//!
//! Each integration-test binary in this directory pulls this module in
//! independently, so any helper used by only a subset shows up as dead code in
//! the others. Silence those warnings here.
#![allow(dead_code)]

use nng::options::Options;
use serde::{Deserialize, Serialize};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;
use tokio::time::sleep;

/// Get the path to a binary in the target directory.
fn get_bin_path(name: &str) -> PathBuf {
    // Get the path relative to the test binary location
    // Test binary is at: target/debug/deps/test_name-hash
    // Binaries are at: target/debug/binary_name
    let current_exe = std::env::current_exe().expect("Failed to get current exe path");

    // Go from target/debug/deps/ to target/debug/
    let target_dir = current_exe
        .parent() // deps/
        .and_then(|p| p.parent()) // debug/
        .expect("Failed to get target/debug dir");

    let path = target_dir.join(name);

    if path.exists() {
        return path;
    }

    // Fallback: try to find via CARGO_MANIFEST_DIR
    if let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR") {
        let fallback = PathBuf::from(&manifest_dir)
            .join("target")
            .join("debug")
            .join(name);
        if fallback.exists() {
            return fallback;
        }
    }

    // Last resort: just return the expected path and let it fail with a clear message
    path
}

/// A running coordinator instance for testing.
pub struct TestCoordinator {
    /// HTTP address for API calls.
    pub http_addr: String,
    /// NNG address for agent communication.
    pub nng_addr: String,
    /// Child process handle.
    process: Option<Child>,
    /// Temporary data directory.
    data_dir: tempfile::TempDir,
}

impl TestCoordinator {
    /// Shutdown the coordinator.
    pub async fn shutdown(mut self) {
        if let Some(mut child) = self.process.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for TestCoordinator {
    fn drop(&mut self) {
        if let Some(mut child) = self.process.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Find an available port.
fn find_available_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("Failed to bind to random port");
    listener.local_addr().unwrap().port()
}

/// Start a coordinator for testing.
///
/// Ports come from `find_available_port`, which releases the port before the
/// coordinator binds it, so on a busy host another process can take it first
/// ("Address in use"). Retry with fresh ports if the process exits during
/// startup.
pub async fn start_coordinator() -> TestCoordinator {
    start_coordinator_with_feature_flags(true, true, true).await
}

pub async fn start_coordinator_with_feature_flags(
    tac: bool,
    ago: bool,
    fp8: bool,
) -> TestCoordinator {
    let mut last_err = String::new();
    for attempt in 1..=3 {
        match start_coordinator_once(tac, ago, fp8).await {
            Ok(coordinator) => return coordinator,
            Err(e) => {
                eprintln!("Coordinator start attempt {} failed: {}", attempt, e);
                last_err = e;
            }
        }
    }
    panic!("Coordinator failed to start after 3 attempts: {}", last_err);
}

async fn start_coordinator_once(
    tac: bool,
    ago: bool,
    fp8: bool,
) -> Result<TestCoordinator, String> {
    let http_port = find_available_port();
    let nng_port = find_available_port();

    let http_addr = format!("http://127.0.0.1:{}", http_port);
    let nng_addr = format!("tcp://127.0.0.1:{}", nng_port);

    let data_dir = tempfile::tempdir().expect("Failed to create temp dir");

    // Create config file
    let config_content = format!(
        r#"
node_id = "test-coordinator"

[coordinator]
admin_addr = "127.0.0.1:{}"
nng_addr = "tcp://127.0.0.1:{}"

[storage]
data_dir = "{}"

[tac]
enabled = {tac}

[ago]
enabled = {ago}

[fp8]
enabled = {fp8}
"#,
        http_port,
        nng_port,
        data_dir.path().display()
    );

    let config_path = data_dir.path().join("config.toml");
    std::fs::write(&config_path, config_content).expect("Failed to write config");

    // Start coordinator process
    let bin_path = get_bin_path("gpu-aware-coordinator");
    let admin_bind = format!("127.0.0.1:{}", http_port);
    let nng_bind = format!("tcp://127.0.0.1:{}", nng_port);
    eprintln!("Starting coordinator from: {:?}", bin_path);
    eprintln!("Admin bind: {}, NNG bind: {}", admin_bind, nng_bind);
    let mut process = Command::new(&bin_path)
        .args([
            "--config",
            config_path.to_str().unwrap(),
            "serve",
            "--admin-addr",
            &admin_bind,
            "--nng-addr",
            &nng_bind,
        ])
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap_or_else(|e| panic!("Failed to start coordinator at {:?}: {}", bin_path, e));

    // Wait for startup - give process time to initialize
    sleep(Duration::from_millis(500)).await;

    // Wait for HTTP health check to succeed
    let client = reqwest::Client::new();
    // Generous limits: on a loaded host the coordinator can take several
    // seconds to bind and to elect itself Raft leader.
    let mut http_ready = false;
    for i in 0..300 {
        if let Ok(Some(status)) = process.try_wait() {
            return Err(format!("coordinator exited during startup ({})", status));
        }
        if let Ok(response) = client.get(format!("{}/healthz", http_addr)).send().await {
            if response.status().is_success() {
                eprintln!("Coordinator HTTP ready after {}ms", (i + 1) * 100 + 500);
                http_ready = true;
                break;
            }
        }
        sleep(Duration::from_millis(100)).await;
    }
    if !http_ready {
        eprintln!("WARNING: Coordinator HTTP health check did not succeed");
    }

    // Wait for NNG and for the single-node Raft group to elect this node
    // leader. Until then every write returns 503 "No Leader", which made
    // these tests flaky on slow or loaded hosts.
    let mut leader_ready = false;
    for i in 0..300 {
        if let Ok(Some(status)) = process.try_wait() {
            return Err(format!("coordinator exited during startup ({})", status));
        }
        if let Ok(response) = client.get(format!("{}/status", http_addr)).send().await {
            if response.status().is_success() {
                let is_leader = response
                    .json::<serde_json::Value>()
                    .await
                    .ok()
                    .and_then(|v| v.get("is_leader").and_then(|b| b.as_bool()))
                    .unwrap_or(false);
                if is_leader {
                    eprintln!(
                        "Coordinator NNG ready and leader after additional {}ms",
                        (i + 1) * 100
                    );
                    leader_ready = true;
                    break;
                }
            }
        }
        sleep(Duration::from_millis(100)).await;
    }
    if !leader_ready {
        eprintln!("WARNING: Coordinator did not report itself leader");
    }

    // Additional grace period for NNG socket to accept connections
    sleep(Duration::from_millis(200)).await;

    Ok(TestCoordinator {
        http_addr,
        nng_addr,
        process: Some(process),
        data_dir,
    })
}

/// A running agent instance for testing.
pub struct TestAgent {
    /// Node ID.
    pub node_id: String,
    /// IPC path.
    pub ipc_path: String,
    /// Child process handle.
    process: Option<Child>,
    /// Temporary directory.
    _temp_dir: tempfile::TempDir,
}

impl TestAgent {
    /// Shutdown the agent.
    pub async fn shutdown(mut self) {
        if let Some(mut child) = self.process.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for TestAgent {
    fn drop(&mut self) {
        if let Some(mut child) = self.process.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Start an agent for testing.
pub async fn start_agent(coordinator_addr: &str, node_id: &str) -> TestAgent {
    start_agent_with_delay(coordinator_addr, node_id, Duration::from_millis(0)).await
}

/// Start an agent for testing with an initial delay.
/// Useful for staggered startup of multiple agents.
pub async fn start_agent_with_delay(
    coordinator_addr: &str,
    node_id: &str,
    initial_delay: Duration,
) -> TestAgent {
    // Apply initial delay for staggered startup
    if !initial_delay.is_zero() {
        sleep(initial_delay).await;
    }

    let temp_dir = tempfile::tempdir().expect("Failed to create temp dir");
    let ipc_path = temp_dir.path().join("agent.ipc");

    // Create config file
    let config_content = format!(
        r#"
node_id = "{}"

[agent]
coordinator_addr = "{}"
ipc_path = "{}"

[storage]
data_dir = "{}"
"#,
        node_id,
        coordinator_addr,
        ipc_path.display(),
        temp_dir.path().display()
    );

    let config_path = temp_dir.path().join("config.toml");
    std::fs::write(&config_path, config_content).expect("Failed to write config");

    // Start agent process
    let bin_path = get_bin_path("gpu-aware-agent");
    let ipc_path_str = ipc_path.to_string_lossy().to_string();
    eprintln!("Starting agent {} from: {:?}", node_id, bin_path);
    eprintln!(
        "Agent coordinator: {}, IPC: {}",
        coordinator_addr, ipc_path_str
    );
    let process = Command::new(&bin_path)
        .args([
            "--config",
            config_path.to_str().unwrap(),
            "run",
            "--coordinator",
            coordinator_addr,
            "--ipc-path",
            &ipc_path_str,
            "--no-discovery", // Skip GPU discovery in tests
        ])
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap_or_else(|e| panic!("Failed to start agent at {:?}: {}", bin_path, e));

    // Wait for startup - give process time to connect
    sleep(Duration::from_millis(500)).await;

    TestAgent {
        node_id: node_id.to_string(),
        ipc_path: ipc_path.to_string_lossy().to_string(),
        process: Some(process),
        _temp_dir: temp_dir,
    }
}

// === FFI Types (matching crates/agent/src/ffi.rs) ===

/// FFI request types for testing.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FfiRequest {
    GetPlans,
    StartSession {
        run_id: String,
        model_id: String,
    },
    EndSession {
        run_id: String,
    },
    SubmitMetrics {
        run_id: String,
        step: u64,
        metrics: serde_json::Value,
    },
    GetTacConfig,
    GetAgoConfig,
    GetFp8Policy,
}

/// FFI response types for testing.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FfiResponse {
    Plans {
        tac_version: u64,
        ago_version: u64,
        fp8_version: u64,
    },
    SessionStarted {
        session_id: String,
    },
    SessionEnded,
    MetricsAck,
    TacConfig {
        rings: Vec<TacRingConfig>,
    },
    AgoConfig {
        buckets: Vec<AgoBucketConfig>,
    },
    Fp8Policy {
        enabled: bool,
        format: String,
        layers: Vec<String>,
    },
    Error {
        message: String,
    },
}

/// TAC ring configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TacRingConfig {
    pub ring_id: String,
    pub ranks: Vec<u32>,
    pub intra_node: bool,
}

/// AGO bucket configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgoBucketConfig {
    pub bucket_id: u32,
    pub parameters: Vec<String>,
    pub size_mb: u64,
}

// === IPC Client for Testing ===

/// IPC client for testing the FFI server.
pub struct TestIpcClient {
    socket: nng::Socket,
}

impl TestIpcClient {
    /// Connect to an agent's IPC socket.
    pub fn connect(ipc_path: &str) -> Result<Self, nng::Error> {
        let socket = nng::Socket::new(nng::Protocol::Req0)?;
        socket.set_opt::<nng::options::SendTimeout>(Some(Duration::from_secs(5)))?;
        socket.set_opt::<nng::options::RecvTimeout>(Some(Duration::from_secs(10)))?;
        socket.dial(&format!("ipc://{}", ipc_path))?;
        Ok(Self { socket })
    }

    /// Send a request and receive a response.
    pub fn send_request(&self, request: &FfiRequest) -> Result<FfiResponse, String> {
        let data = serde_json::to_vec(request).map_err(|e| e.to_string())?;
        self.socket
            .send(nng::Message::from(&data[..]))
            .map_err(|e| format!("Send error: {:?}", e))?;
        let msg = self
            .socket
            .recv()
            .map_err(|e| format!("Recv error: {:?}", e))?;
        serde_json::from_slice(&msg).map_err(|e| format!("Parse error: {}", e))
    }
}

// === Helper Functions ===

/// Wait for an agent to appear in coordinator's agent list.
pub async fn wait_for_agent(http_addr: &str, node_id: &str, timeout: Duration) -> bool {
    let client = reqwest::Client::new();
    let start = std::time::Instant::now();

    while start.elapsed() < timeout {
        if let Ok(response) = client
            .get(format!("{}/api/v1/agents", http_addr))
            .send()
            .await
        {
            if let Ok(body) = response.json::<serde_json::Value>().await {
                // The endpoint returns a JSON array directly, not wrapped in an object
                if let Some(agents) = body.as_array() {
                    for agent in agents {
                        if agent.get("node_id").and_then(|n| n.as_str()) == Some(node_id) {
                            return true;
                        }
                    }
                }
            }
        }
        sleep(Duration::from_millis(100)).await;
    }
    false
}

/// Submit a GPU topology for a node.
pub async fn submit_topology(http_addr: &str, node_id: &str, gpu_count: usize) -> bool {
    let client = reqwest::Client::new();

    let mut gpus = vec![];
    for i in 0..gpu_count {
        let peers: Vec<u32> = (0..gpu_count as u32).filter(|&j| j != i as u32).collect();
        gpus.push(serde_json::json!({
            "index": i,
            "vendor": "nvidia",
            "model": "A100",
            "memory_bytes": 85899345920_u64,
            "pcie_bus_id": format!("0000:{:02x}:00.0", i),
            "peer_connections": peers
        }));
    }

    // TopologySnapshot structure - send flat (node_id inside topology)
    let topology = serde_json::json!({
        "node_id": node_id,
        "gpus": gpus,
        "nics": [],
        "numa_mapping": [],
        "has_nvswitch": gpu_count >= 8,
        "timestamp_ms": 1234567890_u64
    });

    match client
        .post(format!("{}/api/v1/topology", http_addr))
        .json(&topology)
        .send()
        .await
    {
        Ok(response) => {
            if response.status().is_success() {
                true
            } else {
                eprintln!(
                    "Topology submission failed with status: {}",
                    response.status()
                );
                if let Ok(body) = response.text().await {
                    eprintln!("Response body: {}", body);
                }
                false
            }
        }
        Err(e) => {
            eprintln!("Topology submission request error: {}", e);
            false
        }
    }
}

/// Trigger a replan on the coordinator.
pub async fn trigger_replan(http_addr: &str) -> bool {
    let client = reqwest::Client::new();
    match client
        .post(format!("{}/api/v1/replan", http_addr))
        .send()
        .await
    {
        Ok(response) => {
            if response.status().is_success() {
                true
            } else {
                eprintln!("Replan failed with status: {}", response.status());
                if let Ok(body) = response.text().await {
                    eprintln!("Replan body: {}", body);
                }
                false
            }
        }
        Err(e) => {
            eprintln!("Replan request error: {}", e);
            false
        }
    }
}

/// Wait for IPC socket to be available.
pub async fn wait_for_ipc(ipc_path: &str, timeout: Duration) -> bool {
    let start = std::time::Instant::now();

    while start.elapsed() < timeout {
        if std::path::Path::new(ipc_path).exists() {
            // Give the server a moment to be ready
            sleep(Duration::from_millis(100)).await;
            return true;
        }
        sleep(Duration::from_millis(50)).await;
    }
    false
}
