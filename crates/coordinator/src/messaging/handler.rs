//! Message handler for processing agent requests.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use ed25519_dalek::Signer;
use gpu_aware_common::types::PlanType;
use gpu_aware_protocol::messages::{
    AgentRequest, CalibrationConfig, ClusterInfo, CoordinatorResponse, EndSessionRequest,
    ErrorCode, ErrorResponse, FeatureGains, HeartbeatAckResponse, HeartbeatRequest,
    MetricsAckResponse, PlanBundle, PlanResponse, RegisterAckResponse, RegisterRequest,
    RequestPlanRequest, RunSummary, SessionEndedResponse, SessionStartedResponse,
    StartSessionRequest, SubmitMetricsRequest, SubmitTopologyRequest, TopologyAckResponse,
};
use gpu_aware_protocol::signing::KeyPair;
use sha2::{Digest, Sha256};
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

use crate::raft::StateStore;
use crate::state::{AgentInfo, CoordinatorState};

/// Constant-time byte comparison to prevent timing attacks.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    // XOR all bytes together; if all match, result is 0
    let result = a
        .iter()
        .zip(b.iter())
        .fold(0u8, |acc, (x, y)| acc | (x ^ y));
    result == 0
}

/// Config key for stored signing key.
const CONFIG_SIGNING_KEY: &str = "signing_key";

/// Handler for processing agent messages.
pub struct MessageHandler {
    #[allow(dead_code)]
    store: Arc<StateStore>,
    coordinator: Arc<RwLock<CoordinatorState>>,
    /// Signing key for plan signatures.
    signing_key: KeyPair,
    /// Node ID for this coordinator.
    node_id: String,
    /// API key for authentication (if set, agents must provide matching auth_token).
    api_key: Option<String>,
}

impl MessageHandler {
    /// Create a new message handler.
    /// Loads existing signing key from store or generates a new one.
    pub async fn new(
        store: Arc<StateStore>,
        coordinator: Arc<RwLock<CoordinatorState>>,
        node_id: String,
        api_key: Option<String>,
    ) -> Self {
        // Try to load signing key from store
        let signing_key = if let Some(key_bytes) = store.get_config(CONFIG_SIGNING_KEY).await {
            // Convert Vec<u8> to [u8; 32]
            if key_bytes.len() == 32 {
                let mut key_array = [0u8; 32];
                key_array.copy_from_slice(&key_bytes);
                match KeyPair::from_bytes(&key_array) {
                    Ok(keypair) => {
                        info!(node_id = %node_id, "Loaded existing signing key from store");
                        keypair
                    }
                    Err(e) => {
                        warn!(error = %e, "Failed to load signing key, generating new one");
                        let keypair = KeyPair::generate();
                        // Store the new key
                        store
                            .store_config(
                                CONFIG_SIGNING_KEY.to_string(),
                                keypair.to_bytes().to_vec(),
                            )
                            .await;
                        info!(node_id = %node_id, "Generated and stored new signing key");
                        keypair
                    }
                }
            } else {
                warn!(
                    len = key_bytes.len(),
                    "Invalid signing key length in store, generating new one"
                );
                let keypair = KeyPair::generate();
                store
                    .store_config(CONFIG_SIGNING_KEY.to_string(), keypair.to_bytes().to_vec())
                    .await;
                info!(node_id = %node_id, "Generated and stored new signing key");
                keypair
            }
        } else {
            // No existing key, generate and store
            let keypair = KeyPair::generate();
            store
                .store_config(CONFIG_SIGNING_KEY.to_string(), keypair.to_bytes().to_vec())
                .await;
            info!(node_id = %node_id, "Generated and stored new signing key");
            keypair
        };

        info!(node_id = %node_id, auth_enabled = api_key.is_some(), "Signing key ready for plan authentication");
        Self {
            store,
            coordinator,
            signing_key,
            node_id,
            api_key,
        }
    }

    /// Generate a unique request ID for tracing.
    fn generate_request_id() -> String {
        use std::sync::atomic::{AtomicU64, Ordering};
        static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);
        let counter = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        format!("req-{:08x}", counter)
    }

    /// Validate authentication token against configured API key.
    /// Returns Ok(()) if auth is valid or not required, Err with message otherwise.
    fn validate_auth(&self, auth_token: &Option<String>) -> Result<(), String> {
        match (&self.api_key, auth_token) {
            // No API key configured, authentication not required
            (None, _) => Ok(()),
            // API key configured and token matches
            (Some(key), Some(token)) if constant_time_eq(key.as_bytes(), token.as_bytes()) => {
                Ok(())
            }
            // API key configured but no token provided
            (Some(_), None) => Err("authentication required".to_string()),
            // API key configured but token doesn't match
            (Some(_), Some(_)) => Err("invalid authentication token".to_string()),
        }
    }

    /// Compute SHA-256 hash of data.
    fn compute_hash(data: &[u8]) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(data);
        let result = hasher.finalize();
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&result);
        hash
    }

    /// Sign plan data and return (hash, signature).
    fn sign_plan(&self, data: &[u8]) -> ([u8; 32], Vec<u8>) {
        let hash = Self::compute_hash(data);
        let signature = self.signing_key.signing_key().sign(&hash);
        (hash, signature.to_bytes().to_vec())
    }

    /// Create a signed plan bundle.
    fn create_plan_bundle(&self, plan_type: PlanType, version: u64, data: Vec<u8>) -> PlanBundle {
        let (hash, signature) = self.sign_plan(&data);
        PlanBundle {
            plan_id: format!("{}-{}", plan_type, version),
            plan_type,
            version,
            data,
            hash,
            signature,
        }
    }

    /// Handle an incoming request.
    pub async fn handle_request(&self, data: &[u8]) -> Vec<u8> {
        // Generate request ID for tracing
        let request_id = Self::generate_request_id();

        // Try to parse as JSON
        let request: AgentRequest = match serde_json::from_slice(data) {
            Ok(req) => req,
            Err(e) => {
                warn!(request_id = %request_id, error = %e, "Failed to parse request");
                return self.error_response("invalid request format");
            }
        };

        debug!(request_id = %request_id, request_type = %self.request_type_name(&request), "Handling request");

        let response = match request {
            AgentRequest::Register(req) => self.handle_register(req).await,
            AgentRequest::Heartbeat(req) => self.handle_heartbeat(req).await,
            AgentRequest::SubmitTopology(req) => self.handle_submit_topology(req).await,
            AgentRequest::RequestPlan(req) => self.handle_request_plan(req).await,
            AgentRequest::StartSession(req) => self.handle_start_session(req).await,
            AgentRequest::EndSession(req) => self.handle_end_session(req).await,
            AgentRequest::SubmitMetrics(req) => self.handle_submit_metrics(req).await,
        };

        serde_json::to_vec(&response).unwrap_or_else(|e| {
            warn!(error = %e, "Failed to serialize response");
            self.error_response("response serialization failed")
        })
    }

    fn request_type_name(&self, request: &AgentRequest) -> &'static str {
        match request {
            AgentRequest::Register(_) => "register",
            AgentRequest::Heartbeat(_) => "heartbeat",
            AgentRequest::SubmitTopology(_) => "submit_topology",
            AgentRequest::RequestPlan(_) => "request_plan",
            AgentRequest::StartSession(_) => "start_session",
            AgentRequest::EndSession(_) => "end_session",
            AgentRequest::SubmitMetrics(_) => "submit_metrics",
        }
    }

    async fn handle_register(&self, req: RegisterRequest) -> CoordinatorResponse {
        // Validate authentication first
        if let Err(e) = self.validate_auth(&req.auth_token) {
            warn!(node_id = %req.node_id, error = %e, "Registration authentication failed");
            return CoordinatorResponse::Error(ErrorResponse {
                code: ErrorCode::Unauthorized,
                message: e,
                retryable: false,
            });
        }

        info!(node_id = %req.node_id, version = %req.version, hostname = %req.hostname, "Agent registering");

        // Generate cryptographically secure session token
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        // Use random bytes for unpredictable token
        let random_bytes: [u8; 16] = rand::random();
        let token = format!(
            "session-{}-{}-{}",
            req.node_id,
            timestamp,
            hex::encode(random_bytes)
        );

        // Register agent with coordinator state
        let agent_info = AgentInfo {
            node_id: req.node_id.clone(),
            hostname: req.hostname.clone(),
            connected_at: timestamp,
            last_heartbeat: timestamp,
            gpu_count: req
                .topology
                .as_ref()
                .map(|t| t.gpus.len() as u32)
                .unwrap_or(0),
        };

        {
            let mut coordinator = self.coordinator.write().await;
            coordinator.register_agent(agent_info);

            // If topology was provided, submit it
            if let Some(topology) = req.topology {
                if let Err(e) = coordinator.submit_topology(req.node_id.clone(), topology) {
                    warn!(error = %e, "Failed to submit initial topology");
                }
            }
        }

        // Get verifying key bytes as hex for JSON transmission
        let verifying_key_hex = hex::encode(self.signing_key.verifying_key().as_bytes());

        CoordinatorResponse::RegisterAck(RegisterAckResponse {
            success: true,
            session_token: token,
            cluster_info: ClusterInfo {
                coordinators: vec![self.node_id.clone()],
                leader_id: Some(self.node_id.clone()),
                cluster_version: env!("CARGO_PKG_VERSION").to_string(),
            },
            verifying_key: Some(verifying_key_hex),
        })
    }

    async fn handle_heartbeat(&self, req: HeartbeatRequest) -> CoordinatorResponse {
        debug!(node_id = %req.node_id, "Agent heartbeat");

        // Check if plans have been updated using coordinator state
        let coordinator = self.coordinator.read().await;
        let versions = coordinator.plan_versions();

        let tac_available = coordinator.get_generated_tac().is_some();
        let ago_available = coordinator.get_generated_ago().is_some();
        let fp8_available = coordinator.get_generated_fp8().is_some();

        let plans_updated = tac_available || ago_available || fp8_available;

        let mut updated_plan_types = Vec::new();
        if tac_available && versions.tac > 0 {
            updated_plan_types.push(PlanType::Tac);
        }
        if ago_available && versions.ago > 0 {
            updated_plan_types.push(PlanType::Ago);
        }
        if fp8_available && versions.fp8 > 0 {
            updated_plan_types.push(PlanType::Fp8);
        }

        CoordinatorResponse::HeartbeatAck(HeartbeatAckResponse {
            healthy: true,
            refresh_topology: false,
            plans_updated,
            updated_plan_types,
        })
    }

    async fn handle_submit_topology(&self, req: SubmitTopologyRequest) -> CoordinatorResponse {
        info!(node_id = %req.node_id, gpus = req.topology.gpus.len(), "Topology submitted");

        let mut coordinator = self.coordinator.write().await;
        match coordinator.submit_topology(req.node_id, req.topology) {
            Ok(version) => {
                // Trigger replanning after topology change
                let replan_triggered = coordinator.trigger_replan().is_ok();

                CoordinatorResponse::TopologyAck(TopologyAckResponse {
                    accepted: true,
                    version,
                    replan_triggered,
                })
            }
            Err(e) => {
                warn!(error = %e, "Failed to submit topology");
                CoordinatorResponse::Error(ErrorResponse {
                    code: ErrorCode::InvalidRequest,
                    message: e,
                    retryable: false,
                })
            }
        }
    }

    async fn handle_request_plan(&self, req: RequestPlanRequest) -> CoordinatorResponse {
        debug!(node_id = %req.node_id, plan_types = ?req.plan_types, "Plan requested");

        let mut plans = Vec::new();
        let mut changed = false;

        let coordinator = self.coordinator.read().await;
        let versions = coordinator.plan_versions();

        for plan_type in &req.plan_types {
            if !coordinator.feature_enabled(*plan_type) {
                // A feature-specific fetch can report why it has no plan using
                // the existing error shape. Bulk fetches still return enabled plans.
                if req.plan_types.len() == 1 {
                    return CoordinatorResponse::Error(ErrorResponse {
                        code: ErrorCode::PlanNotFound,
                        message: format!("{plan_type} is disabled by coordinator configuration"),
                        retryable: false,
                    });
                }
                continue;
            }

            let current_version = req
                .current_versions
                .iter()
                .find(|(t, _)| t == plan_type)
                .map(|(_, v)| *v)
                .unwrap_or(0);

            let (plan_version, plan_data) = match plan_type {
                PlanType::Tac => (versions.tac, coordinator.get_tac_plan_data()),
                PlanType::Ago => (versions.ago, coordinator.get_ago_plan_data()),
                PlanType::Fp8 => (versions.fp8, coordinator.get_fp8_plan_data()),
            };

            if plan_version > current_version {
                changed = true;
            }

            if let Some(data) = plan_data {
                plans.push(self.create_plan_bundle(*plan_type, plan_version, data));
            }
        }

        CoordinatorResponse::Plan(PlanResponse { plans, changed })
    }

    async fn handle_start_session(&self, req: StartSessionRequest) -> CoordinatorResponse {
        info!(
            node_id = %req.node_id,
            run_id = %req.run_id,
            model_id = %req.model_id,
            features = ?req.features,
            "Session starting"
        );

        // Get current plans for the requested features
        let mut plans = Vec::new();

        let coordinator = self.coordinator.read().await;
        let versions = coordinator.plan_versions();

        for feature in &req.features {
            let (plan_version, plan_data) = match feature {
                PlanType::Tac => (versions.tac, coordinator.get_tac_plan_data()),
                PlanType::Ago => (versions.ago, coordinator.get_ago_plan_data()),
                PlanType::Fp8 => (versions.fp8, coordinator.get_fp8_plan_data()),
            };

            if let Some(data) = plan_data {
                plans.push(self.create_plan_bundle(*feature, plan_version, data));
            }
        }

        let calibration_config = if coordinator.feature_enabled(PlanType::Fp8)
            && req.features.contains(&PlanType::Fp8)
        {
            Some(CalibrationConfig {
                steps: 512,
                layers: vec!["*".to_string()],
                observer_type: "amax_history".to_string(),
            })
        } else {
            None
        };

        CoordinatorResponse::SessionStarted(SessionStartedResponse {
            success: true,
            plans,
            calibration_config,
        })
    }

    async fn handle_end_session(&self, req: EndSessionRequest) -> CoordinatorResponse {
        info!(node_id = %req.node_id, run_id = %req.run_id, "Session ending");

        CoordinatorResponse::SessionEnded(SessionEndedResponse {
            success: true,
            summary: Some(RunSummary {
                total_steps: 0,
                total_tokens: 0,
                avg_tokens_per_sec: 0.0,
                total_time_sec: 0.0,
                feature_gains: FeatureGains {
                    tac_gain: None,
                    ago_gain: None,
                    fp8_gain: None,
                },
            }),
        })
    }

    async fn handle_submit_metrics(&self, req: SubmitMetricsRequest) -> CoordinatorResponse {
        debug!(node_id = %req.node_id, run_id = %req.run_id, "Metrics submitted");

        CoordinatorResponse::MetricsAck(MetricsAckResponse {
            accepted: true,
            alerts: vec![],
        })
    }

    fn error_response(&self, message: &str) -> Vec<u8> {
        let response = CoordinatorResponse::Error(ErrorResponse {
            code: ErrorCode::Internal,
            message: message.to_string(),
            retryable: true,
        });
        // If JSON serialization fails, return a minimal valid error JSON
        serde_json::to_vec(&response).unwrap_or_else(|e| {
            warn!(error = %e, "Failed to serialize error response");
            br#"{"type":"error","code":"internal","message":"serialization failed","retryable":true}"#.to_vec()
        })
    }
}
