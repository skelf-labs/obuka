//! FFI server for Python integration.
//!
//! This server listens on a Unix socket for requests from Python training jobs
//! and forwards them to the coordinator through the agent client.

use nng::{options::Options, Protocol, Socket};
use std::sync::Arc;
use tokio::task::JoinHandle;
use tracing::{debug, error, info, warn};

use crate::client::CoordinatorClient;

/// Start the FFI server for Python integration.
pub fn start_ffi_server(ipc_path: String, client: CoordinatorClient) -> JoinHandle<()> {
    tokio::spawn(async move {
        // Remove existing socket file if present
        let _ = std::fs::remove_file(&ipc_path);

        // Create NNG REP socket
        let socket = match Socket::new(Protocol::Rep0) {
            Ok(s) => s,
            Err(e) => {
                error!(error = %e, "Failed to create NNG socket");
                return;
            }
        };

        // Set socket options
        if let Err(e) =
            socket.set_opt::<nng::options::RecvTimeout>(Some(std::time::Duration::from_secs(60)))
        {
            warn!(error = %e, "Failed to set recv timeout");
        }
        if let Err(e) =
            socket.set_opt::<nng::options::SendTimeout>(Some(std::time::Duration::from_secs(5)))
        {
            warn!(error = %e, "Failed to set send timeout");
        }

        // Create parent directory if needed (Unix)
        #[cfg(unix)]
        {
            // Create parent directory with restricted permissions if needed
            if let Some(parent) = std::path::Path::new(&ipc_path).parent() {
                let _ = std::fs::create_dir_all(parent);
            }
        }

        // Listen on IPC path
        let ipc_addr = format!("ipc://{}", ipc_path);
        if let Err(e) = socket.listen(&ipc_addr) {
            error!(error = %e, addr = %ipc_addr, "Failed to listen on IPC socket");
            return;
        }

        // Set restrictive permissions on Unix immediately after socket creation
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // Set socket file permissions to owner-only (0600)
            match std::fs::set_permissions(&ipc_path, std::fs::Permissions::from_mode(0o600)) {
                Ok(()) => debug!(ipc_path = %ipc_path, "Set socket permissions to 0600"),
                Err(e) => {
                    error!(error = %e, ipc_path = %ipc_path, "Failed to set socket permissions - security risk!");
                    // Continue anyway but log the security issue
                }
            }
        }

        info!(ipc_path = %ipc_path, "FFI server listening");

        let client = Arc::new(client);

        // Main message loop
        loop {
            match socket.recv() {
                Ok(msg) => {
                    let response = handle_ffi_request(&msg, &client).await;
                    if let Err(e) = socket.send(nng::Message::from(&response[..])) {
                        warn!(error = ?e, "Failed to send FFI response");
                    }
                }
                Err(nng::Error::TimedOut) => {
                    // Timeout is expected, just continue
                    debug!("FFI server recv timeout");
                    continue;
                }
                Err(e) => {
                    warn!(error = %e, "FFI receive error");
                    // Small delay before retrying on error
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                }
            }
        }
    })
}

/// Handle an FFI request from Python.
async fn handle_ffi_request(data: &[u8], client: &Arc<CoordinatorClient>) -> Vec<u8> {
    let request: FfiRequest = match serde_json::from_slice(data) {
        Ok(req) => req,
        Err(e) => {
            warn!(error = %e, "Failed to parse FFI request");
            return error_response(&format!("Invalid request: {}", e));
        }
    };

    debug!(request = ?request, "Handling FFI request");

    let response = match request {
        FfiRequest::GetPlans => handle_get_plans(client).await,
        FfiRequest::StartSession { run_id, model_id } => {
            handle_start_session(client, &run_id, &model_id).await
        }
        FfiRequest::EndSession { run_id } => handle_end_session(client, &run_id).await,
        FfiRequest::SubmitMetrics {
            run_id: _,
            step: _,
            metrics: _,
        } => {
            // Metrics submission - acknowledge for now
            FfiResponse::MetricsAck
        }
        FfiRequest::GetTacConfig => handle_get_tac_config(client).await,
        FfiRequest::GetAgoConfig => handle_get_ago_config(client).await,
        FfiRequest::GetFp8Policy => handle_get_fp8_policy(client).await,
    };

    serde_json::to_vec(&response).unwrap_or_else(|_| error_response("Serialization error"))
}

async fn handle_get_plans(client: &Arc<CoordinatorClient>) -> FfiResponse {
    match client.request_plans().await {
        Ok(bundle) => FfiResponse::Plans {
            tac_version: bundle.tac_version,
            ago_version: bundle.ago_version,
            fp8_version: bundle.fp8_version,
        },
        Err(e) => FfiResponse::Error { message: e },
    }
}

async fn handle_start_session(
    client: &Arc<CoordinatorClient>,
    run_id: &str,
    model_id: &str,
) -> FfiResponse {
    match client.start_session(run_id, model_id).await {
        Ok(info) => FfiResponse::SessionStarted {
            session_id: info.session_id,
        },
        Err(e) => FfiResponse::Error { message: e },
    }
}

async fn handle_end_session(client: &Arc<CoordinatorClient>, run_id: &str) -> FfiResponse {
    match client.end_session(run_id).await {
        Ok(()) => FfiResponse::SessionEnded,
        Err(e) => FfiResponse::Error { message: e },
    }
}

async fn handle_get_tac_config(client: &Arc<CoordinatorClient>) -> FfiResponse {
    match client
        .request_plan(gpu_aware_common::types::PlanType::Tac)
        .await
    {
        Ok(bundle) => {
            // Parse TAC plan data if available
            let rings = if let Some(data) = bundle.tac_data {
                parse_tac_rings(&data)
            } else {
                vec![]
            };
            FfiResponse::TacConfig { rings }
        }
        Err(e) => FfiResponse::Error { message: e },
    }
}

async fn handle_get_ago_config(client: &Arc<CoordinatorClient>) -> FfiResponse {
    match client
        .request_plan(gpu_aware_common::types::PlanType::Ago)
        .await
    {
        Ok(bundle) => {
            // Parse AGO plan data if available
            let buckets = if let Some(data) = bundle.ago_data {
                parse_ago_buckets(&data)
            } else {
                vec![]
            };
            FfiResponse::AgoConfig { buckets }
        }
        Err(e) => FfiResponse::Error { message: e },
    }
}

async fn handle_get_fp8_policy(client: &Arc<CoordinatorClient>) -> FfiResponse {
    match client.request_plans().await {
        Ok(bundle) => {
            // Parse FP8 plan data if available
            if let Some(data) = bundle.fp8_data {
                parse_fp8_policy(&data)
            } else {
                FfiResponse::Fp8Policy {
                    enabled: false,
                    format: "e4m3".to_string(),
                    layers: vec![],
                }
            }
        }
        Err(e) => FfiResponse::Error { message: e },
    }
}

fn parse_tac_rings(data: &[u8]) -> Vec<TacRingConfig> {
    // Parse the TAC plan from JSON format
    if let Ok(plan) = serde_json::from_slice::<gpu_aware_protocol::plans::TacPlan>(data) {
        plan.rings
            .iter()
            .map(|ring| TacRingConfig {
                ring_id: ring.ring_id.clone(),
                ranks: ring.ranks.clone(),
                intra_node: ring.intra_node,
            })
            .collect()
    } else {
        vec![]
    }
}

fn parse_ago_buckets(data: &[u8]) -> Vec<AgoBucketConfig> {
    // Parse the AGO plan from JSON format
    if let Ok(plan) = serde_json::from_slice::<gpu_aware_protocol::plans::AgoPlan>(data) {
        plan.buckets
            .iter()
            .map(|bucket| AgoBucketConfig {
                bucket_id: bucket.bucket_id,
                parameters: bucket.parameters.clone(),
                size_mb: bucket.size_bytes / (1024 * 1024),
            })
            .collect()
    } else {
        vec![]
    }
}

fn parse_fp8_policy(data: &[u8]) -> FfiResponse {
    // Parse the FP8 plan from JSON format. The plan always carries a format;
    // ``layer_policies`` may be empty, which means "apply to all matching
    // linears" (the SDK pattern is ``["*"]``). The previous logic only
    // returned ``enabled: true`` when an explicit per-layer override existed,
    // so the default-policy path silently disabled FP8 for the runner.
    if let Ok(plan) = serde_json::from_slice::<gpu_aware_protocol::plans::Fp8Plan>(data) {
        let explicit = plan
            .layer_policies
            .iter()
            .filter(|p| p.enabled)
            .map(|p| p.layer_pattern.clone())
            .collect::<Vec<_>>();
        let layers = if explicit.is_empty() {
            vec!["*".to_string()]
        } else {
            explicit
        };
        FfiResponse::Fp8Policy {
            enabled: true,
            format: format!("{:?}", plan.format),
            layers,
        }
    } else {
        FfiResponse::Fp8Policy {
            enabled: false,
            format: "E4M3".to_string(),
            layers: vec![],
        }
    }
}

fn error_response(message: &str) -> Vec<u8> {
    let response = FfiResponse::Error {
        message: message.to_string(),
    };
    serde_json::to_vec(&response).unwrap_or_default()
}

/// FFI message types for Python communication.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FfiRequest {
    /// Get current plans.
    GetPlans,

    /// Start a training session.
    StartSession { run_id: String, model_id: String },

    /// End a training session.
    EndSession { run_id: String },

    /// Submit metrics.
    SubmitMetrics {
        run_id: String,
        step: u64,
        metrics: serde_json::Value,
    },

    /// Get TAC process group configuration.
    GetTacConfig,

    /// Get AGO bucket configuration.
    GetAgoConfig,

    /// Get FP8 policy.
    GetFp8Policy,
}

/// FFI response types.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FfiResponse {
    /// Plans response.
    Plans {
        tac_version: u64,
        ago_version: u64,
        fp8_version: u64,
    },

    /// Session started.
    SessionStarted { session_id: String },

    /// Session ended.
    SessionEnded,

    /// Metrics acknowledged.
    MetricsAck,

    /// TAC configuration.
    TacConfig { rings: Vec<TacRingConfig> },

    /// AGO configuration.
    AgoConfig { buckets: Vec<AgoBucketConfig> },

    /// FP8 policy.
    Fp8Policy {
        enabled: bool,
        format: String,
        layers: Vec<String>,
    },

    /// Error response.
    Error { message: String },
}

/// TAC ring configuration for Python.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TacRingConfig {
    pub ring_id: String,
    pub ranks: Vec<u32>,
    pub intra_node: bool,
}

/// AGO bucket configuration for Python.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AgoBucketConfig {
    pub bucket_id: u32,
    pub parameters: Vec<String>,
    pub size_mb: u64,
}
