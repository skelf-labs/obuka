//! GPU-Aware Agent
//!
//! The agent runs on each training node, discovering GPU topology,
//! communicating with the coordinator, and exposing plans to training jobs.

use anyhow::Result;
use clap::{Parser, Subcommand};
use tracing::{info, Level};
use tracing_subscriber::{fmt, prelude::*, EnvFilter};

mod client;
mod discovery;
mod ffi;

use gpu_aware_common::Config;

/// GPU-Aware Training Agent
#[derive(Parser)]
#[command(name = "gpu-aware-agent")]
#[command(about = "Node agent for GPU-aware training optimization")]
#[command(version)]
struct Cli {
    /// Path to configuration file
    #[arg(short, long, env = "GPU_AWARE_CONFIG")]
    config: Option<String>,

    /// Node ID (overrides config, defaults to hostname)
    #[arg(long, env = "GPU_AWARE_NODE_ID")]
    node_id: Option<String>,

    /// Coordinator address
    #[arg(long, env = "GPU_AWARE_COORDINATOR")]
    coordinator: Option<String>,

    /// Log level
    #[arg(long, default_value = "info", env = "GPU_AWARE_LOG_LEVEL")]
    log_level: String,

    /// Enable JSON log format
    #[arg(long, env = "GPU_AWARE_JSON_LOGS")]
    json_logs: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the agent daemon
    Run {
        /// Coordinator address
        #[arg(long, default_value = "tcp://127.0.0.1:9000")]
        coordinator: String,

        /// IPC socket path for Python FFI
        #[arg(long, default_value = "/tmp/gpu-aware-agent.ipc")]
        ipc_path: String,

        /// Disable GPU topology discovery
        #[arg(long)]
        no_discovery: bool,
    },

    /// Discover and print local GPU topology
    Topology {
        /// Output format (json, table)
        #[arg(long, default_value = "table")]
        format: String,
    },

    /// Check agent status
    Status,

    /// Generate sample configuration
    Config,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // Set up logging
    setup_logging(&cli.log_level, cli.json_logs)?;

    match cli.command {
        Some(Commands::Run {
            coordinator,
            ipc_path,
            no_discovery,
        }) => {
            let config = load_config(cli.config, cli.node_id, Some(coordinator))?;
            info!(
                node_id = %config.node_id,
                coordinator = %config.agent.coordinator_addr,
                ipc_path = %ipc_path,
                "Starting agent"
            );

            run_agent(config, ipc_path, !no_discovery).await?;
        }

        Some(Commands::Topology { format }) => {
            let topology = discovery::discover_topology().map_err(|e| anyhow::anyhow!(e))?;
            match format.as_str() {
                "json" => {
                    println!("{}", serde_json::to_string_pretty(&topology)?);
                }
                _ => {
                    print_topology_table(&topology);
                }
            }
        }

        Some(Commands::Status) => {
            let status = get_agent_status().await?;
            println!("{}", serde_json::to_string_pretty(&status)?);
        }

        Some(Commands::Config) => {
            print_sample_config();
        }

        None => {
            // Default: run agent with config
            let config = load_config(cli.config, cli.node_id, cli.coordinator)?;
            info!(node_id = %config.node_id, "Starting agent with default settings");
            let ipc_path = config.agent.ipc_path.clone();
            run_agent(config, ipc_path, true).await?;
        }
    }

    Ok(())
}

async fn run_agent(config: Config, ipc_path: String, discover: bool) -> Result<()> {
    // Discover topology if enabled
    let topology = if discover {
        info!("Discovering GPU topology");
        Some(discovery::discover_topology().map_err(|e| anyhow::anyhow!(e))?)
    } else {
        None
    };

    if let Some(ref topo) = topology {
        info!(
            gpus = topo.gpus.len(),
            nics = topo.nics.len(),
            "Topology discovered"
        );
    }

    // Create coordinator client with full configuration
    let mut coordinator_client = client::CoordinatorClient::with_config(
        config.node_id.clone(),
        config.agent.coordinator_addr.clone(),
        config.agent.auth_token.clone(),
        config.messaging.send_timeout_ms,
        config.messaging.recv_timeout_ms,
    );

    // Register with coordinator
    info!("Registering with coordinator");
    coordinator_client
        .register(topology.clone())
        .await
        .map_err(|e| anyhow::anyhow!(e))?;

    // Start FFI server for Python integration
    info!(ipc_path = %ipc_path, "Starting FFI server");
    let ffi_handle = ffi::start_ffi_server(ipc_path, coordinator_client.clone());

    // Main loop with heartbeat failure tracking
    let mut heartbeat_interval =
        tokio::time::interval(std::time::Duration::from_millis(config.agent.heartbeat_ms));

    const MAX_HEARTBEAT_FAILURES: u32 = 10;
    let mut consecutive_failures: u32 = 0;

    loop {
        tokio::select! {
            _ = heartbeat_interval.tick() => {
                match coordinator_client.heartbeat().await {
                    Ok(()) => {
                        if consecutive_failures > 0 {
                            info!(previous_failures = consecutive_failures, "Heartbeat recovered");
                        }
                        consecutive_failures = 0;
                    }
                    Err(e) => {
                        consecutive_failures += 1;
                        tracing::warn!(
                            error = %e,
                            failures = consecutive_failures,
                            max = MAX_HEARTBEAT_FAILURES,
                            "Heartbeat failed"
                        );

                        if consecutive_failures >= MAX_HEARTBEAT_FAILURES {
                            tracing::error!(
                                "Max heartbeat failures ({}) reached, shutting down for restart",
                                MAX_HEARTBEAT_FAILURES
                            );
                            break;
                        }
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => {
                info!("Received shutdown signal");
                break;
            }
        }
    }

    // Graceful cleanup
    info!("Initiating graceful shutdown...");

    // Give FFI server time to complete pending requests
    let shutdown_timeout = tokio::time::Duration::from_secs(5);
    tokio::select! {
        _ = tokio::time::sleep(shutdown_timeout) => {
            info!("Shutdown timeout reached, aborting FFI server");
            ffi_handle.abort();
        }
        _ = async {
            // Signal FFI server to stop (it will exit on next timeout)
            ffi_handle.abort();
        } => {}
    }

    info!("Shutdown complete");
    Ok(())
}

async fn get_agent_status() -> Result<AgentStatus> {
    // In a real implementation, this would query the running agent
    Ok(AgentStatus {
        running: false,
        node_id: None,
        coordinator_connected: false,
        gpu_count: 0,
        active_sessions: 0,
    })
}

fn setup_logging(level: &str, json: bool) -> Result<()> {
    let level = match level.parse::<Level>() {
        Ok(l) => l,
        Err(_) => {
            eprintln!("Warning: Invalid log level '{}', defaulting to INFO", level);
            Level::INFO
        }
    };
    let filter = EnvFilter::from_default_env().add_directive(level.into());

    if json {
        tracing_subscriber::registry()
            .with(filter)
            .with(fmt::layer().json())
            .init();
    } else {
        tracing_subscriber::registry()
            .with(filter)
            .with(fmt::layer())
            .init();
    }

    Ok(())
}

fn load_config(
    config_path: Option<String>,
    node_id: Option<String>,
    coordinator: Option<String>,
) -> Result<Config> {
    let mut config = if let Some(path) = config_path {
        Config::from_file(&path)?
    } else {
        Config {
            node_id: gethostname().unwrap_or_else(|| "agent-1".to_string()),
            coordinator: Default::default(),
            agent: Default::default(),
            messaging: Default::default(),
            storage: Default::default(),
            tac: Default::default(),
            ago: Default::default(),
            fp8: Default::default(),
            observability: Default::default(),
        }
    };

    if let Some(id) = node_id {
        config.node_id = id;
    }

    if let Some(addr) = coordinator {
        config.agent.coordinator_addr = addr;
    }

    Ok(config)
}

fn gethostname() -> Option<String> {
    std::env::var("HOSTNAME").ok().or_else(|| {
        std::fs::read_to_string("/etc/hostname")
            .ok()
            .map(|s| s.trim().to_string())
    })
}

fn print_topology_table(topology: &gpu_aware_common::types::TopologySnapshot) {
    println!("Node: {}", topology.node_id);
    println!(
        "NVSwitch: {}",
        if topology.has_nvswitch { "Yes" } else { "No" }
    );
    println!();

    println!("GPUs:");
    println!(
        "{:<5} {:<10} {:<15} {:<20} {:<20}",
        "Idx", "Vendor", "Model", "Memory", "PCIe Bus"
    );
    println!("{}", "-".repeat(70));
    for gpu in &topology.gpus {
        let vendor = match gpu.vendor {
            gpu_aware_common::types::GpuVendor::Nvidia => "NVIDIA",
            gpu_aware_common::types::GpuVendor::Amd => "AMD",
            gpu_aware_common::types::GpuVendor::Intel => "Intel",
            gpu_aware_common::types::GpuVendor::Unknown => "Unknown",
        };
        let memory_gb = gpu.memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "{:<5} {:<10} {:<15} {:<20.1} GB {:<20}",
            gpu.index, vendor, gpu.model, memory_gb, gpu.pcie_bus_id
        );
    }

    if !topology.nics.is_empty() {
        println!();
        println!("NICs:");
        println!(
            "{:<15} {:<15} {:<10} {:<20}",
            "Name", "Type", "Speed", "PCIe Bus"
        );
        println!("{}", "-".repeat(60));
        for nic in &topology.nics {
            println!(
                "{:<15} {:<15} {:<10} Gbps {:<20}",
                nic.name, nic.nic_type, nic.speed_gbps, nic.pcie_bus_id
            );
        }
    }
}

fn print_sample_config() {
    let sample = r#"# GPU-Aware Agent Configuration
# =====================================
#
# This configuration file controls the GPU-aware training agent.
# The agent runs on each training node and handles:
# - GPU topology discovery
# - Communication with the coordinator
# - Plan distribution to training jobs
# - Metrics collection
#
# Environment variables can override most settings with GPU_AWARE_ prefix.
# Example: GPU_AWARE_NODE_ID=node-1

# Unique identifier for this agent node (defaults to hostname if not set)
node_id = "agent-1"

# =============================================================================
# Agent Settings
# =============================================================================
[agent]
# Coordinator NNG address (from coordinator's nng_addr setting)
coordinator_addr = "tcp://10.0.0.1:9000"

# Unix socket path for Python FFI communication
# Training scripts connect to this socket to receive plans
ipc_path = "/tmp/gpu-aware-agent.ipc"

# Reconnection interval when coordinator connection fails (milliseconds)
reconnect_ms = 5000

# Heartbeat interval to coordinator (milliseconds)
# Lower values = faster failure detection but more network traffic
heartbeat_ms = 1000

# Enable automatic GPU topology discovery on startup
discover_topology = true

# Maximum time to wait for coordinator registration (milliseconds)
registration_timeout_ms = 30000

# =============================================================================
# Storage Settings
# =============================================================================
[storage]
# Directory for local state (plan cache, metrics buffer)
data_dir = "/var/lib/gpu-aware/agent"

# Plan cache size (number of plans to keep)
plan_cache_size = 100

# =============================================================================
# TAC (Topology-Aware Collectives) Settings
# =============================================================================
[tac]
# How often to refresh topology and request new plans (seconds)
# Set to 0 to disable periodic refresh
topology_refresh_sec = 900

# Require cryptographic signatures on plans from coordinator
# Enable in production to prevent plan tampering
plan_signature_required = true

# Cache received TAC plans locally for offline operation
cache_plans = true

# =============================================================================
# AGO (Async Gradient Overlap) Settings
# =============================================================================
[ago]
# Watchdog timeout for detecting training hangs (milliseconds)
# If no progress for this duration, agent will report failure
watchdog_timeout_ms = 30000

# Enable local bucket autotuning metrics collection
collect_autotune_metrics = true

# Metrics submission interval (milliseconds)
metrics_interval_ms = 10000

# =============================================================================
# FP8 (8-bit Floating Point) Settings
# =============================================================================
[fp8]
# Require cryptographic signatures on FP8 policies
policy_signature_required = true

# Enable automatic scale factor reporting to coordinator
report_scale_factors = true

# Scale factor reporting interval (steps)
scale_report_interval = 100

# =============================================================================
# Observability Settings
# =============================================================================
[observability]
# Enable distributed tracing
tracing_enabled = true

# Log level: "trace", "debug", "info", "warn", "error"
log_level = "info"

# Enable JSON log format (recommended for production)
json_logs = false

# Enable Prometheus metrics endpoint
metrics_enabled = true

# Prometheus metrics bind address
metrics_addr = "0.0.0.0:9091"

# Enable CUDA profiling integration
cuda_profiling = false

# Enable OpenTelemetry export
otel_enabled = false
otel_endpoint = "http://localhost:4317"
"#;
    println!("{}", sample);
}

#[derive(Debug, serde::Serialize)]
struct AgentStatus {
    running: bool,
    node_id: Option<String>,
    coordinator_connected: bool,
    gpu_count: u32,
    active_sessions: u32,
}
