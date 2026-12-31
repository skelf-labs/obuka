//! GPU-Aware Coordinator
//!
//! The coordinator runs as a Raft cluster providing fault-tolerant plan generation
//! and distribution for topology-aware collectives, async gradient overlap, and FP8.

use anyhow::Result;
use clap::{Parser, Subcommand};
use tracing::{info, Level};
use tracing_subscriber::{fmt, prelude::*, EnvFilter};

mod dashboard;
mod messaging;
mod planner;
mod raft;
mod server;
mod state;
mod storage;

use gpu_aware_common::Config;

/// GPU-Aware Training Coordinator
#[derive(Parser)]
#[command(name = "gpu-aware-coordinator")]
#[command(about = "Coordinator for GPU-aware training optimization")]
#[command(version)]
struct Cli {
    /// Path to configuration file
    #[arg(short, long, env = "GPU_AWARE_CONFIG")]
    config: Option<String>,

    /// Node ID (overrides config)
    #[arg(long, env = "GPU_AWARE_NODE_ID")]
    node_id: Option<String>,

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
    /// Start the coordinator server
    Serve {
        /// Admin API bind address
        #[arg(long, default_value = "0.0.0.0:8080")]
        admin_addr: String,

        /// NNG control endpoint address
        #[arg(long, default_value = "tcp://0.0.0.0:9000")]
        nng_addr: String,

        /// Raft peer addresses (comma-separated)
        #[arg(long)]
        peers: Option<String>,

        /// Bootstrap a new Raft cluster (first node only)
        #[arg(long, default_value = "false")]
        bootstrap: bool,

        /// Join an existing cluster via this peer address
        #[arg(long)]
        join_peer: Option<String>,
    },

    /// Initialize a new coordinator cluster
    Init {
        /// Data directory for storage
        #[arg(long, default_value = "/var/lib/gpu-aware")]
        data_dir: String,
    },

    /// Join an existing coordinator cluster
    Join {
        /// Address of existing cluster member
        #[arg(long)]
        peer: String,
    },

    /// Check cluster status
    Status {
        /// Coordinator address to query
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        addr: String,
    },

    /// Generate sample configuration
    Config,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // Set up logging
    setup_logging(&cli.log_level, cli.json_logs)?;

    match cli.command {
        Some(Commands::Serve {
            admin_addr,
            nng_addr,
            peers,
            bootstrap,
            join_peer,
        }) => {
            let config = load_config(cli.config, cli.node_id)?;
            info!(
                node_id = %config.node_id,
                admin_addr = %admin_addr,
                nng_addr = %nng_addr,
                bootstrap = %bootstrap,
                join_peer = ?join_peer,
                "Starting coordinator"
            );

            let peer_list: Vec<String> = peers
                .map(|p| p.split(',').map(|s| s.trim().to_string()).collect())
                .unwrap_or_default();

            // Determine effective peers for bootstrap decision:
            // - Empty peers + bootstrap flag = bootstrap a new cluster
            // - join_peer specified = joining existing cluster (DON'T bootstrap)
            // - peers specified = known cluster members
            let effective_peers = if bootstrap {
                vec![] // Empty peers triggers bootstrap in server::run
            } else if let Some(ref peer) = join_peer {
                // When joining, pass the peer so we DON'T bootstrap
                vec![peer.clone()]
            } else {
                peer_list
            };

            // If joining, spawn a background task to send join request AFTER server starts
            // This avoids race condition where leader tries to replicate before we're listening
            let join_handle = if let Some(ref peer) = join_peer {
                let config_clone = config.clone();
                let peer_clone = peer.clone();
                let admin_addr_clone = admin_addr.clone();
                Some(tokio::spawn(async move {
                    // Wait for local server to start
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    info!(peer = %peer_clone, "Sending delayed join request after server startup");
                    if let Err(e) =
                        server::join_cluster(config_clone, &peer_clone, &admin_addr_clone).await
                    {
                        tracing::warn!(error = %e, "Join cluster returned error (may be expected)");
                    }
                }))
            } else {
                None
            };

            server::run(config, admin_addr, nng_addr, effective_peers).await?;

            // Wait for join task if it exists (this won't be reached since run blocks)
            if let Some(handle) = join_handle {
                let _ = handle.await;
            }
        }

        Some(Commands::Init { data_dir }) => {
            info!(data_dir = %data_dir, "Initializing coordinator storage");
            storage::init_storage(&data_dir)?;
            info!("Storage initialized successfully");
        }

        Some(Commands::Join { peer }) => {
            let config = load_config(cli.config, cli.node_id)?;
            info!(peer = %peer, "Joining existing cluster");
            // Use admin_addr from config for this subcommand
            server::join_cluster(config.clone(), &peer, &config.coordinator.admin_addr).await?;
        }

        Some(Commands::Status { addr }) => {
            let status = server::get_status(&addr).await?;
            println!("{}", serde_json::to_string_pretty(&status)?);
        }

        Some(Commands::Config) => {
            print_sample_config();
        }

        None => {
            // Default to serve with config file
            let config = load_config(cli.config, cli.node_id)?;
            info!(node_id = %config.node_id, "Starting coordinator with default settings");
            server::run(
                config.clone(),
                config.coordinator.admin_addr.clone(),
                config.coordinator.nng_addr.clone(),
                config.coordinator.raft_peers.clone(),
            )
            .await?;
        }
    }

    Ok(())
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

fn load_config(config_path: Option<String>, node_id: Option<String>) -> Result<Config> {
    let mut config = if let Some(path) = config_path {
        Config::from_file(&path)?
    } else {
        // Create default config
        Config {
            node_id: "coordinator-1".to_string(),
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

    // Override node_id if provided
    if let Some(id) = node_id {
        config.node_id = id;
    }

    Ok(config)
}

fn print_sample_config() {
    let sample = r#"# GPU-Aware Coordinator Configuration
# =====================================
#
# This configuration file controls the GPU-aware training coordinator.
# The coordinator manages plan generation and distribution for:
# - TAC (Topology-Aware Collectives)
# - AGO (Async Gradient Overlap)
# - FP8 (8-bit Floating Point precision)
#
# Environment variables can override most settings with GPU_AWARE_ prefix.
# Example: GPU_AWARE_NODE_ID=coordinator-1

# Unique identifier for this coordinator node
node_id = "coordinator-1"

# =============================================================================
# Coordinator Settings
# =============================================================================
[coordinator]
# HTTP admin API address for health checks, status, and management
admin_addr = "0.0.0.0:8080"

# NNG address for agent communication (REQ/REP pattern)
nng_addr = "tcp://0.0.0.0:9000"

# Raft peer addresses for cluster mode (leave empty for standalone)
# In production, run 3 or 5 coordinators for fault tolerance
raft_peers = []
# raft_peers = ["tcp://10.0.0.2:9001", "tcp://10.0.0.3:9001"]

# Raft heartbeat interval in milliseconds
heartbeat_ms = 500

# Raft election timeout in milliseconds (should be > heartbeat * 2)
election_timeout_ms = 2000

# Cross-aware joint planning (false = independent TAC/AGO/FP8 planners)
joint_planning = true

# =============================================================================
# Storage Settings
# =============================================================================
[storage]
# Directory for persistent state (sled database)
data_dir = "/var/lib/gpu-aware/coordinator"

# Flush interval for durability (milliseconds)
flush_interval_ms = 1000

# Cache size in bytes (default: 1 GB)
cache_size = 1073741824

# =============================================================================
# TAC (Topology-Aware Collectives) Settings
# =============================================================================
[tac]
# Enable TAC plan generation
enabled = true

# How often agents should refresh topology (seconds)
topology_refresh_sec = 900

# Maximum bandwidth skew before splitting rings (percentage)
bandwidth_skew_pct = 15.0

# Fallback mode: "auto", "flat_ring", or "none"
fallback_mode = "auto"

# Require cryptographic signatures on plans
plan_signature_required = true

# Prefer NVLink over PCIe when both available
prefer_nvlink = true

# Enable hierarchical collectives for multi-node
hierarchical_enabled = true

# =============================================================================
# AGO (Async Gradient Overlap) Settings
# =============================================================================
[ago]
# Enable AGO plan generation
enabled = true

# Default gradient bucket capacity (MB)
bucket_cap_mb = 25

# Minimum bucket size (MB)
min_bucket_mb = 1

# Maximum bucket size (MB)
max_bucket_mb = 100

# Number of warmup steps before autotuning
autotune_warmup_steps = 512

# Enable runtime autotuning
autotune_enabled = true

# Optimizer mode: "replicated", "sharded", or "full_sharded" (ZeRO stages)
optimizer_mode = "sharded"

# Watchdog timeout for hang detection (milliseconds)
watchdog_timeout_ms = 30000

# Enable gradient compression for large clusters
gradient_compression = false

# =============================================================================
# FP8 (8-bit Floating Point) Settings
# =============================================================================
[fp8]
# Enable FP8 plan generation
enabled = true

# FP8 format: "E4M3" (better precision), "E5M2" (larger range), or "Hybrid"
format = "E4M3"

# Number of calibration steps for scale factors
calibration_steps = 512

# Automatically fall back to BF16 on overflow
fallback_on_overflow = true

# Maximum loss spike (ratio) before triggering fallback
max_loss_spike = 0.08

# Enable per-layer scaling
per_layer_scaling = true

# History window for amax tracking
amax_history_window = 1024

# Enable dynamic recalibration during training
dynamic_recalibration = true

# Recalibration interval (steps)
recalibration_interval = 10000

# =============================================================================
# Observability Settings
# =============================================================================
[observability]
# Enable distributed tracing
tracing_enabled = true

# Log level: "trace", "debug", "info", "warn", "error"
log_level = "info"

# Enable JSON log format
json_logs = false

# Enable Prometheus metrics
metrics_enabled = true

# Prometheus metrics endpoint address
metrics_addr = "0.0.0.0:9090"

# Enable OpenTelemetry export
otel_enabled = false
otel_endpoint = "http://localhost:4317"
"#;
    println!("{}", sample);
}
