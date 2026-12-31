//! Configuration management for the GPU-aware training stack.

use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::error::{Error, Result};

/// Resolve environment variable references in a string.
/// Supports ${VAR} syntax - if VAR is set, replaces with its value.
/// If VAR is not set, leaves the reference unchanged.
fn resolve_env_vars(value: &str) -> String {
    let mut result = value.to_string();
    let mut start = 0;

    while let Some(dollar_pos) = result[start..].find("${") {
        let abs_pos = start + dollar_pos;
        if let Some(close_pos) = result[abs_pos..].find('}') {
            let var_start = abs_pos + 2;
            let var_end = abs_pos + close_pos;
            let var_name = &result[var_start..var_end];

            if let Ok(var_value) = std::env::var(var_name) {
                result = format!(
                    "{}{}{}",
                    &result[..abs_pos],
                    var_value,
                    &result[var_end + 1..]
                );
                start = abs_pos + var_value.len();
            } else {
                // Variable not set, skip past this reference
                start = var_end + 1;
            }
        } else {
            break;
        }
    }

    result
}

/// Resolve environment variables in optional string fields.
fn resolve_optional_env(value: &Option<String>) -> Option<String> {
    value.as_ref().map(|s| resolve_env_vars(s))
}

/// Main configuration structure.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    /// Node identifier.
    pub node_id: String,

    /// Coordinator configuration.
    #[serde(default)]
    pub coordinator: CoordinatorConfig,

    /// Agent configuration.
    #[serde(default)]
    pub agent: AgentConfig,

    /// Messaging configuration.
    #[serde(default)]
    pub messaging: MessagingConfig,

    /// Storage configuration.
    #[serde(default)]
    pub storage: StorageConfig,

    /// TAC (Topology-Aware Collectives) configuration.
    #[serde(default)]
    pub tac: TacConfig,

    /// AGO (Async Gradient Overlap) configuration.
    #[serde(default)]
    pub ago: AgoConfig,

    /// FP8 configuration.
    #[serde(default)]
    pub fp8: Fp8Config,

    /// Observability configuration.
    #[serde(default)]
    pub observability: ObservabilityConfig,
}

impl Config {
    /// Load configuration from a TOML file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            Error::config(format!(
                "failed to read config file {}: {}",
                path.as_ref().display(),
                e
            ))
        })?;
        Self::parse_toml(&content)
    }

    /// Parse configuration from a TOML string.
    pub fn parse_toml(content: &str) -> Result<Self> {
        let mut config: Config = toml::from_str(content)
            .map_err(|e| Error::config(format!("failed to parse config: {}", e)))?;
        config.resolve_env_vars();
        Ok(config)
    }

    /// Resolve environment variable references in secret fields.
    /// Supports ${VAR} syntax for api_key, auth_token, cert/key paths.
    pub fn resolve_env_vars(&mut self) {
        // Resolve coordinator secrets
        self.coordinator.api_key = resolve_optional_env(&self.coordinator.api_key);
        self.coordinator.tls.cert_path = resolve_optional_env(&self.coordinator.tls.cert_path);
        self.coordinator.tls.key_path = resolve_optional_env(&self.coordinator.tls.key_path);
        self.coordinator.tls.client_ca_path =
            resolve_optional_env(&self.coordinator.tls.client_ca_path);

        // Resolve agent secrets
        self.agent.auth_token = resolve_optional_env(&self.agent.auth_token);
    }
}

/// Coordinator-specific configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoordinatorConfig {
    /// Bind address for the admin HTTP API.
    #[serde(default = "default_admin_addr")]
    pub admin_addr: String,

    /// Bind address for the NNG control endpoint.
    #[serde(default = "default_nng_addr")]
    pub nng_addr: String,

    /// Raft peer addresses for the coordinator cluster.
    #[serde(default)]
    pub raft_peers: Vec<String>,

    /// Enable leader-only writes.
    #[serde(default = "default_true")]
    pub leader_only_writes: bool,

    /// Cross-aware joint planning (false = independent TAC/AGO/FP8 planners).
    #[serde(default = "default_true")]
    pub joint_planning: bool,

    /// Heartbeat interval in milliseconds.
    #[serde(default = "default_heartbeat_ms")]
    pub heartbeat_ms: u64,

    /// Election timeout in milliseconds.
    #[serde(default = "default_election_timeout_ms")]
    pub election_timeout_ms: u64,

    /// API key for admin API authentication.
    /// If not set, authentication is disabled.
    #[serde(default)]
    pub api_key: Option<String>,

    /// TLS configuration for HTTPS.
    #[serde(default)]
    pub tls: TlsConfig,
}

/// TLS configuration for HTTPS connections.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TlsConfig {
    /// Enable TLS for HTTP API.
    #[serde(default)]
    pub enabled: bool,

    /// Path to the TLS certificate file (PEM format).
    #[serde(default)]
    pub cert_path: Option<String>,

    /// Path to the TLS private key file (PEM format).
    #[serde(default)]
    pub key_path: Option<String>,

    /// Path to the CA certificate for client verification (mTLS).
    /// If set, client certificates will be required and verified.
    #[serde(default)]
    pub client_ca_path: Option<String>,

    /// Require client certificate (mTLS).
    #[serde(default)]
    pub require_client_cert: bool,
}

impl Default for CoordinatorConfig {
    fn default() -> Self {
        Self {
            admin_addr: default_admin_addr(),
            nng_addr: default_nng_addr(),
            raft_peers: Vec::new(),
            leader_only_writes: true,
            joint_planning: true,
            heartbeat_ms: default_heartbeat_ms(),
            election_timeout_ms: default_election_timeout_ms(),
            api_key: None,
            tls: TlsConfig::default(),
        }
    }
}

/// Agent-specific configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConfig {
    /// Coordinator address to connect to.
    #[serde(default = "default_coordinator_addr")]
    pub coordinator_addr: String,

    /// Local IPC socket path for Python FFI.
    #[serde(default = "default_ipc_path")]
    pub ipc_path: String,

    /// Reconnect interval in milliseconds.
    #[serde(default = "default_reconnect_ms")]
    pub reconnect_ms: u64,

    /// Heartbeat interval in milliseconds.
    #[serde(default = "default_agent_heartbeat_ms")]
    pub heartbeat_ms: u64,

    /// Enable GPU topology discovery.
    #[serde(default = "default_true")]
    pub discover_topology: bool,

    /// Authentication token for coordinator connection.
    /// Must match the coordinator's api_key if set.
    #[serde(default)]
    pub auth_token: Option<String>,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            coordinator_addr: default_coordinator_addr(),
            ipc_path: default_ipc_path(),
            reconnect_ms: default_reconnect_ms(),
            heartbeat_ms: default_agent_heartbeat_ms(),
            discover_topology: true,
            auth_token: None,
        }
    }
}

/// Messaging configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessagingConfig {
    /// Send timeout in milliseconds.
    #[serde(default = "default_send_timeout_ms")]
    pub send_timeout_ms: u64,

    /// Receive timeout in milliseconds.
    #[serde(default = "default_recv_timeout_ms")]
    pub recv_timeout_ms: u64,

    /// Maximum message size in bytes.
    #[serde(default = "default_max_message_size")]
    pub max_message_size: usize,

    /// Enable JSON fallback for debugging.
    #[serde(default)]
    pub json_fallback: bool,
}

impl Default for MessagingConfig {
    fn default() -> Self {
        Self {
            send_timeout_ms: default_send_timeout_ms(),
            recv_timeout_ms: default_recv_timeout_ms(),
            max_message_size: default_max_message_size(),
            json_fallback: false,
        }
    }
}

/// Storage configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageConfig {
    /// Path to the sled database directory.
    #[serde(default = "default_data_dir")]
    pub data_dir: String,

    /// Flush interval in milliseconds.
    #[serde(default = "default_flush_interval_ms")]
    pub flush_interval_ms: u64,

    /// Enable compression.
    #[serde(default)]
    pub compression: bool,

    /// Cache size in bytes.
    #[serde(default = "default_cache_size")]
    pub cache_size: u64,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            data_dir: default_data_dir(),
            flush_interval_ms: default_flush_interval_ms(),
            compression: false,
            cache_size: default_cache_size(),
        }
    }
}

/// TAC (Topology-Aware Collectives) configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TacConfig {
    /// Whether TAC is enabled (false disables it; used for ablation experiments).
    #[serde(default = "default_true")]
    pub enabled: bool,

    /// Topology refresh interval in seconds.
    #[serde(default = "default_topology_refresh_sec")]
    pub topology_refresh_sec: u64,

    /// Bandwidth skew percentage threshold for replan.
    #[serde(default = "default_bandwidth_skew_pct")]
    pub bandwidth_skew_pct: f64,

    /// Fallback mode: auto, retry, or abort.
    #[serde(default = "default_fallback_mode")]
    pub fallback_mode: String,

    /// Require plan signature verification.
    #[serde(default = "default_true")]
    pub plan_signature_required: bool,

    /// Telemetry sample rate (0.0 - 1.0).
    #[serde(default = "default_telemetry_sample_rate")]
    pub telemetry_sample_rate: f64,
}

impl Default for TacConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            topology_refresh_sec: default_topology_refresh_sec(),
            bandwidth_skew_pct: default_bandwidth_skew_pct(),
            fallback_mode: default_fallback_mode(),
            plan_signature_required: true,
            telemetry_sample_rate: default_telemetry_sample_rate(),
        }
    }
}

/// AGO (Async Gradient Overlap) configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgoConfig {
    /// Whether AGO is enabled (false disables it; used for ablation experiments).
    #[serde(default = "default_true")]
    pub enabled: bool,

    /// Maximum bucket size in MB.
    #[serde(default = "default_bucket_cap_mb")]
    pub bucket_cap_mb: u64,

    /// Autotune warmup steps.
    #[serde(default = "default_autotune_warmup_steps")]
    pub autotune_warmup_steps: u64,

    /// Reduce-scatter stream priority.
    #[serde(default)]
    pub stream_priority_rs: i32,

    /// All-gather stream priority.
    #[serde(default)]
    pub stream_priority_ag: i32,

    /// Optimizer mode: sharded or replicated.
    #[serde(default = "default_optimizer_mode")]
    pub optimizer_mode: String,

    /// Reserved bandwidth percentage for pipeline comms.
    #[serde(default = "default_pipeline_reserve_bw_pct")]
    pub pipeline_reserve_bw_pct: f64,

    /// Watchdog timeout in milliseconds.
    #[serde(default = "default_watchdog_timeout_ms")]
    pub watchdog_timeout_ms: u64,

    /// Telemetry interval in steps.
    #[serde(default = "default_telemetry_interval_steps")]
    pub telemetry_interval_steps: u64,
}

impl Default for AgoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            bucket_cap_mb: default_bucket_cap_mb(),
            autotune_warmup_steps: default_autotune_warmup_steps(),
            stream_priority_rs: 0,
            stream_priority_ag: 0,
            optimizer_mode: default_optimizer_mode(),
            pipeline_reserve_bw_pct: default_pipeline_reserve_bw_pct(),
            watchdog_timeout_ms: default_watchdog_timeout_ms(),
            telemetry_interval_steps: default_telemetry_interval_steps(),
        }
    }
}

/// FP8 configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fp8Config {
    /// Whether FP8 is enabled (false disables it; used for ablation experiments).
    #[serde(default = "default_true")]
    pub enabled: bool,

    /// FP8 format: E4M3 or E5M2.
    #[serde(default = "default_fp8_format")]
    pub format: String,

    /// Calibration steps.
    #[serde(default = "default_calibration_steps")]
    pub calibration_steps: u64,

    /// Scale granularity: tensor or channel.
    #[serde(default = "default_scale_granularity")]
    pub scale_granularity: String,

    /// Fallback to BF16 on overflow.
    #[serde(default = "default_true")]
    pub fallback_on_overflow: bool,

    /// Maximum loss spike threshold for fallback.
    #[serde(default = "default_max_loss_spike")]
    pub max_loss_spike: f64,

    /// Telemetry interval in steps.
    #[serde(default = "default_telemetry_interval_steps")]
    pub telemetry_interval_steps: u64,

    /// Require policy signature verification.
    #[serde(default = "default_true")]
    pub policy_signature_required: bool,

    /// Checkpoint precision handling.
    #[serde(default = "default_true")]
    pub checkpoint_precision: bool,
}

impl Default for Fp8Config {
    fn default() -> Self {
        Self {
            enabled: true,
            format: default_fp8_format(),
            calibration_steps: default_calibration_steps(),
            scale_granularity: default_scale_granularity(),
            fallback_on_overflow: true,
            max_loss_spike: default_max_loss_spike(),
            telemetry_interval_steps: default_telemetry_interval_steps(),
            policy_signature_required: true,
            checkpoint_precision: true,
        }
    }
}

/// Observability configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservabilityConfig {
    /// Enable tracing.
    #[serde(default = "default_true")]
    pub tracing_enabled: bool,

    /// Tracing level: trace, debug, info, warn, error.
    #[serde(default = "default_log_level")]
    pub log_level: String,

    /// Enable Prometheus metrics.
    #[serde(default = "default_true")]
    pub metrics_enabled: bool,

    /// Prometheus metrics bind address.
    #[serde(default = "default_metrics_addr")]
    pub metrics_addr: String,

    /// Enable JSON log format.
    #[serde(default)]
    pub json_logs: bool,
}

impl Default for ObservabilityConfig {
    fn default() -> Self {
        Self {
            tracing_enabled: true,
            log_level: default_log_level(),
            metrics_enabled: true,
            metrics_addr: default_metrics_addr(),
            json_logs: false,
        }
    }
}

// Default value functions
fn default_admin_addr() -> String {
    "0.0.0.0:8080".to_string()
}
fn default_nng_addr() -> String {
    "tcp://0.0.0.0:9000".to_string()
}
fn default_coordinator_addr() -> String {
    "tcp://127.0.0.1:9000".to_string()
}
fn default_ipc_path() -> String {
    "/tmp/gpu-aware-agent.ipc".to_string()
}
fn default_true() -> bool {
    true
}
fn default_heartbeat_ms() -> u64 {
    500
}
fn default_election_timeout_ms() -> u64 {
    2000
}
fn default_reconnect_ms() -> u64 {
    5000
}
fn default_agent_heartbeat_ms() -> u64 {
    1000
}
fn default_send_timeout_ms() -> u64 {
    5000
}
fn default_recv_timeout_ms() -> u64 {
    10000
}
fn default_max_message_size() -> usize {
    16 * 1024 * 1024 // 16 MB
}
fn default_data_dir() -> String {
    "/var/lib/gpu-aware".to_string()
}
fn default_flush_interval_ms() -> u64 {
    1000
}
fn default_cache_size() -> u64 {
    1024 * 1024 * 1024 // 1 GB
}
fn default_topology_refresh_sec() -> u64 {
    900
}
fn default_bandwidth_skew_pct() -> f64 {
    15.0
}
fn default_fallback_mode() -> String {
    "auto".to_string()
}
fn default_telemetry_sample_rate() -> f64 {
    0.1
}
fn default_bucket_cap_mb() -> u64 {
    25
}
fn default_autotune_warmup_steps() -> u64 {
    512
}
fn default_optimizer_mode() -> String {
    "sharded".to_string()
}
fn default_pipeline_reserve_bw_pct() -> f64 {
    10.0
}
fn default_watchdog_timeout_ms() -> u64 {
    30000
}
fn default_telemetry_interval_steps() -> u64 {
    100
}
fn default_fp8_format() -> String {
    "E4M3".to_string()
}
fn default_calibration_steps() -> u64 {
    512
}
fn default_scale_granularity() -> String {
    "tensor".to_string()
}
fn default_max_loss_spike() -> f64 {
    0.08
}
fn default_log_level() -> String {
    "info".to_string()
}
fn default_metrics_addr() -> String {
    "0.0.0.0:9090".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = Config {
            node_id: "test-node".to_string(),
            coordinator: CoordinatorConfig::default(),
            agent: AgentConfig::default(),
            messaging: MessagingConfig::default(),
            storage: StorageConfig::default(),
            tac: TacConfig::default(),
            ago: AgoConfig::default(),
            fp8: Fp8Config::default(),
            observability: ObservabilityConfig::default(),
        };

        assert_eq!(config.node_id, "test-node");
        assert_eq!(config.coordinator.admin_addr, "0.0.0.0:8080");
    }

    #[test]
    fn test_parse_config() {
        let toml = r#"
            node_id = "coordinator-1"

            [coordinator]
            admin_addr = "0.0.0.0:8081"
            raft_peers = ["tcp://10.0.0.2:9001", "tcp://10.0.0.3:9001"]

            [tac]
            topology_refresh_sec = 600
        "#;

        let config = Config::parse_toml(toml).unwrap();
        assert_eq!(config.node_id, "coordinator-1");
        assert_eq!(config.coordinator.admin_addr, "0.0.0.0:8081");
        assert_eq!(config.coordinator.raft_peers.len(), 2);
        assert_eq!(config.tac.topology_refresh_sec, 600);
        assert!(
            config.coordinator.joint_planning,
            "joint_planning defaults to true when the key is omitted"
        );
    }

    #[test]
    fn test_parse_joint_planning() {
        let without_key = r#"
            node_id = "coordinator-1"

            [coordinator]
            admin_addr = "0.0.0.0:8081"
        "#;
        let config = Config::parse_toml(without_key).unwrap();
        assert!(config.coordinator.joint_planning);

        let with_false = r#"
            node_id = "coordinator-1"

            [coordinator]
            joint_planning = false
        "#;
        let config = Config::parse_toml(with_false).unwrap();
        assert!(!config.coordinator.joint_planning);

        let with_true = r#"
            node_id = "coordinator-1"

            [coordinator]
            joint_planning = true
        "#;
        let config = Config::parse_toml(with_true).unwrap();
        assert!(config.coordinator.joint_planning);
    }

    #[test]
    fn test_resolve_env_vars() {
        // Test basic env var resolution
        std::env::set_var("TEST_API_KEY", "secret123");
        let result = resolve_env_vars("api_key=${TEST_API_KEY}");
        assert_eq!(result, "api_key=secret123");

        // Test multiple env vars
        std::env::set_var("TEST_USER", "admin");
        let result = resolve_env_vars("${TEST_USER}:${TEST_API_KEY}");
        assert_eq!(result, "admin:secret123");

        // Test missing env var (unchanged)
        let result = resolve_env_vars("key=${MISSING_VAR}");
        assert_eq!(result, "key=${MISSING_VAR}");

        // Clean up
        std::env::remove_var("TEST_API_KEY");
        std::env::remove_var("TEST_USER");
    }

    #[test]
    fn test_config_with_env_vars() {
        std::env::set_var("TEST_COORD_API_KEY", "my-secret-key");

        let toml = r#"
            node_id = "test"

            [coordinator]
            api_key = "${TEST_COORD_API_KEY}"
        "#;

        let config = Config::parse_toml(toml).unwrap();
        assert_eq!(
            config.coordinator.api_key,
            Some("my-secret-key".to_string())
        );

        std::env::remove_var("TEST_COORD_API_KEY");
    }
}
