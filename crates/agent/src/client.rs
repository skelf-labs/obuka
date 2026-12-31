//! Coordinator client for agent communication.

use gpu_aware_common::types::{NodeId, NodeState, PlanType, TopologySnapshot};
use gpu_aware_protocol::messages::{
    AgentRequest, CoordinatorResponse, EndSessionRequest, HeartbeatRequest, RegisterRequest,
    RequestPlanRequest, StartSessionRequest, SubmitTopologyRequest,
};
use gpu_aware_protocol::OptionalEncryption;
use nng::{options::Options, Protocol, Socket};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tracing::{debug, info, warn};

/// Default maximum retries for operations.
const DEFAULT_MAX_RETRIES: u32 = 3;

/// Default initial backoff in milliseconds.
const DEFAULT_INITIAL_BACKOFF_MS: u64 = 100;

/// Connection state bundled together to prevent race conditions.
struct ConnectionState {
    socket: Option<Socket>,
    connected: bool,
    session_token: Option<String>,
    /// Coordinator's verifying key for signature verification (32 bytes).
    verifying_key: Option<[u8; 32]>,
}

/// Default send timeout in milliseconds.
const DEFAULT_SEND_TIMEOUT_MS: u64 = 5000;

/// Default receive timeout in milliseconds.
const DEFAULT_RECV_TIMEOUT_MS: u64 = 10000;

/// Client for communicating with the coordinator.
#[derive(Clone)]
pub struct CoordinatorClient {
    node_id: NodeId,
    coordinator_addr: String,
    /// All connection state in a single lock to prevent races
    state: Arc<Mutex<ConnectionState>>,
    /// Authentication token for coordinator.
    auth_token: Option<String>,
    /// Send timeout in milliseconds.
    send_timeout_ms: u64,
    /// Receive timeout in milliseconds.
    recv_timeout_ms: u64,
    /// Message encryption (uses auth_token as shared secret).
    encryption: Arc<OptionalEncryption>,
}

impl CoordinatorClient {
    /// Create a new coordinator client without authentication.
    #[allow(dead_code)]
    pub fn new(node_id: NodeId, coordinator_addr: String) -> Self {
        // No encryption when no auth token
        let encryption = OptionalEncryption::new(None).expect("Empty encryption should not fail");
        Self {
            node_id,
            coordinator_addr,
            state: Arc::new(Mutex::new(ConnectionState {
                socket: None,
                connected: false,
                session_token: None,
                verifying_key: None,
            })),
            auth_token: None,
            send_timeout_ms: DEFAULT_SEND_TIMEOUT_MS,
            recv_timeout_ms: DEFAULT_RECV_TIMEOUT_MS,
            encryption: Arc::new(encryption),
        }
    }

    /// Create a new coordinator client with full configuration.
    pub fn with_config(
        node_id: NodeId,
        coordinator_addr: String,
        auth_token: Option<String>,
        send_timeout_ms: u64,
        recv_timeout_ms: u64,
    ) -> Self {
        // Create encryption using auth_token as shared secret
        let encryption = OptionalEncryption::new(auth_token.as_deref())
            .expect("Encryption initialization should not fail");

        info!(
            encrypted = encryption.is_enabled(),
            "Creating coordinator client"
        );

        Self {
            node_id,
            coordinator_addr,
            state: Arc::new(Mutex::new(ConnectionState {
                socket: None,
                connected: false,
                session_token: None,
                verifying_key: None,
            })),
            auth_token,
            send_timeout_ms,
            recv_timeout_ms,
            encryption: Arc::new(encryption),
        }
    }

    /// Create a new coordinator client with authentication (uses default timeouts).
    #[allow(dead_code)]
    pub fn with_auth(
        node_id: NodeId,
        coordinator_addr: String,
        auth_token: Option<String>,
    ) -> Self {
        Self::with_config(
            node_id,
            coordinator_addr,
            auth_token,
            DEFAULT_SEND_TIMEOUT_MS,
            DEFAULT_RECV_TIMEOUT_MS,
        )
    }

    /// Connect to the coordinator.
    fn connect(&self) -> Result<(), String> {
        let mut state = self
            .state
            .lock()
            .map_err(|e| format!("Lock poisoned: {}", e))?;

        if state.socket.is_some() {
            return Ok(());
        }

        info!(addr = %self.coordinator_addr, "Connecting to coordinator");

        let socket =
            Socket::new(Protocol::Req0).map_err(|e| format!("Failed to create socket: {}", e))?;

        // Set socket options with configurable timeouts
        socket
            .set_opt::<nng::options::RecvTimeout>(Some(Duration::from_millis(self.recv_timeout_ms)))
            .map_err(|e| format!("Failed to set recv timeout: {}", e))?;
        socket
            .set_opt::<nng::options::SendTimeout>(Some(Duration::from_millis(self.send_timeout_ms)))
            .map_err(|e| format!("Failed to set send timeout: {}", e))?;

        socket
            .dial(&self.coordinator_addr)
            .map_err(|e| format!("Failed to dial coordinator: {}", e))?;

        state.socket = Some(socket);
        Ok(())
    }

    /// Send request and receive response.
    fn send_request(&self, request: &AgentRequest) -> Result<CoordinatorResponse, String> {
        let state = self
            .state
            .lock()
            .map_err(|e| format!("Lock poisoned: {}", e))?;
        let socket = state.socket.as_ref().ok_or("not connected")?;

        // Serialize request
        let plaintext = serde_json::to_vec(request)
            .map_err(|e| format!("Failed to serialize request: {}", e))?;

        // Encrypt if encryption is enabled
        let data = self
            .encryption
            .encrypt(&plaintext)
            .map_err(|e| format!("Failed to encrypt request: {}", e))?;

        socket
            .send(&data)
            .map_err(|(_, e)| format!("Failed to send request: {}", e))?;

        let msg = socket
            .recv()
            .map_err(|e| format!("Failed to receive response: {}", e))?;

        // Decrypt if encryption is enabled
        let decrypted = self
            .encryption
            .decrypt(&msg)
            .map_err(|e| format!("Failed to decrypt response: {}", e))?;

        let response: CoordinatorResponse = serde_json::from_slice(&decrypted)
            .map_err(|e| format!("Failed to parse response: {}", e))?;

        Ok(response)
    }

    /// Send request with retry logic.
    async fn send_request_with_retry(
        &self,
        request: &AgentRequest,
        max_retries: u32,
    ) -> Result<CoordinatorResponse, String> {
        let mut attempts = 0;
        let mut last_error = String::new();

        while attempts <= max_retries {
            match self.send_request(request) {
                Ok(response) => return Ok(response),
                Err(e) => {
                    last_error = e.clone();
                    attempts += 1;

                    if attempts <= max_retries {
                        let backoff_ms = DEFAULT_INITIAL_BACKOFF_MS * 2u64.pow(attempts - 1);
                        warn!(
                            attempt = attempts,
                            max_retries = max_retries,
                            backoff_ms = backoff_ms,
                            error = %e,
                            "Request failed, retrying"
                        );
                        tokio::time::sleep(Duration::from_millis(backoff_ms)).await;

                        // Try to reconnect if needed
                        if e.contains("not connected")
                            || e.contains("Failed to send")
                            || e.contains("Failed to receive")
                        {
                            if let Err(reconnect_err) = self.connect() {
                                warn!(error = %reconnect_err, "Reconnect failed");
                            }
                        }
                    }
                }
            }
        }

        Err(format!(
            "Request failed after {} attempts: {}",
            max_retries + 1,
            last_error
        ))
    }

    /// Register with the coordinator.
    pub async fn register(&mut self, topology: Option<TopologySnapshot>) -> Result<(), String> {
        info!(
            node_id = %self.node_id,
            coordinator = %self.coordinator_addr,
            "Registering with coordinator"
        );

        self.connect()?;

        let hostname = std::env::var("HOSTNAME").unwrap_or_else(|_| "unknown".to_string());

        let request = AgentRequest::Register(RegisterRequest {
            node_id: self.node_id.clone(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            hostname,
            topology,
            auth_token: self.auth_token.clone(),
        });

        let response = self
            .send_request_with_retry(&request, DEFAULT_MAX_RETRIES)
            .await?;

        match response {
            CoordinatorResponse::RegisterAck(ack) => {
                if ack.success {
                    let mut state = self
                        .state
                        .lock()
                        .map_err(|e| format!("Lock poisoned: {}", e))?;
                    state.connected = true;
                    state.session_token = Some(ack.session_token);

                    // Parse and store verifying key if provided
                    if let Some(ref key_hex) = ack.verifying_key {
                        match hex::decode(key_hex) {
                            Ok(key_bytes) => {
                                if key_bytes.len() == 32 {
                                    let mut key = [0u8; 32];
                                    key.copy_from_slice(&key_bytes);
                                    state.verifying_key = Some(key);
                                    info!("Received coordinator verifying key for signature verification");
                                } else {
                                    warn!(len = key_bytes.len(), "Invalid verifying key length, signature verification disabled");
                                }
                            }
                            Err(e) => {
                                warn!(error = %e, "Failed to decode verifying key, signature verification disabled");
                            }
                        }
                    } else {
                        debug!("Coordinator did not provide verifying key, signature verification disabled");
                    }

                    info!(
                        leader = ?ack.cluster_info.leader_id,
                        cluster_version = %ack.cluster_info.cluster_version,
                        signature_verification = state.verifying_key.is_some(),
                        "Registration successful"
                    );
                    Ok(())
                } else {
                    Err("registration rejected".to_string())
                }
            }
            CoordinatorResponse::Error(err) => Err(format!(
                "registration failed: {:?} - {}",
                err.code, err.message
            )),
            _ => Err("unexpected response type".to_string()),
        }
    }

    /// Check if connected (helper method).
    fn is_connected_internal(&self) -> Result<bool, String> {
        let state = self
            .state
            .lock()
            .map_err(|e| format!("Lock poisoned: {}", e))?;
        Ok(state.connected)
    }

    /// Mark as disconnected (helper method).
    fn mark_disconnected(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.connected = false;
        }
    }

    /// Get the coordinator's verifying key for signature verification.
    fn get_verifying_key(&self) -> Option<[u8; 32]> {
        self.state.lock().ok().and_then(|s| s.verifying_key)
    }

    /// Validate a plan bundle - verifies signature if key available, otherwise just hash.
    fn validate_plan(&self, plan: &gpu_aware_protocol::messages::PlanBundle) -> Result<(), String> {
        if let Some(verifying_key) = self.get_verifying_key() {
            // Full signature verification
            plan.validate_signature(&verifying_key)
        } else {
            // Fall back to hash-only validation if no verifying key
            plan.validate_hash()
        }
    }

    /// Send heartbeat to coordinator.
    pub async fn heartbeat(&self) -> Result<(), String> {
        if !self.is_connected_internal()? {
            return Err("not connected".to_string());
        }

        debug!(node_id = %self.node_id, "Sending heartbeat");

        let request = AgentRequest::Heartbeat(HeartbeatRequest {
            node_id: self.node_id.clone(),
            state: NodeState::Healthy,
            topology_hash: [0u8; 32],
            active_runs: vec![],
        });

        match self.send_request(&request) {
            Ok(CoordinatorResponse::HeartbeatAck(ack)) => {
                if !ack.healthy {
                    warn!("Coordinator reports unhealthy status");
                }
                if ack.plans_updated {
                    debug!(plan_types = ?ack.updated_plan_types, "Plans updated");
                }
                Ok(())
            }
            Ok(CoordinatorResponse::Error(err)) => Err(format!(
                "heartbeat failed: {:?} - {}",
                err.code, err.message
            )),
            Ok(_) => Err("unexpected response type".to_string()),
            Err(e) => {
                self.mark_disconnected();
                Err(e)
            }
        }
    }

    /// Submit topology update.
    #[allow(dead_code)]
    pub async fn submit_topology(&self, topology: TopologySnapshot) -> Result<u64, String> {
        if !self.is_connected_internal()? {
            return Err("not connected".to_string());
        }

        info!(
            node_id = %self.node_id,
            gpus = topology.gpus.len(),
            "Submitting topology update"
        );

        let request = AgentRequest::SubmitTopology(SubmitTopologyRequest {
            node_id: self.node_id.clone(),
            topology,
        });

        match self
            .send_request_with_retry(&request, DEFAULT_MAX_RETRIES)
            .await?
        {
            CoordinatorResponse::TopologyAck(ack) => Ok(ack.version),
            CoordinatorResponse::Error(err) => Err(format!(
                "topology submission failed: {:?} - {}",
                err.code, err.message
            )),
            _ => Err("unexpected response type".to_string()),
        }
    }

    /// Request plans from coordinator.
    pub async fn request_plans(&self) -> Result<LocalPlanBundle, String> {
        self.request_plans_for(vec![PlanType::Tac, PlanType::Ago, PlanType::Fp8])
            .await
    }

    /// Fetch one feature, preserving an explicit disabled response from the coordinator.
    pub async fn request_plan(&self, plan_type: PlanType) -> Result<LocalPlanBundle, String> {
        self.request_plans_for(vec![plan_type]).await
    }

    async fn request_plans_for(
        &self,
        plan_types: Vec<PlanType>,
    ) -> Result<LocalPlanBundle, String> {
        if !self.is_connected_internal()? {
            return Err("not connected".to_string());
        }

        debug!(node_id = %self.node_id, "Requesting plans");

        let request = AgentRequest::RequestPlan(RequestPlanRequest {
            node_id: self.node_id.clone(),
            run_id: None,
            plan_types,
            current_versions: vec![],
        });

        match self
            .send_request_with_retry(&request, DEFAULT_MAX_RETRIES)
            .await?
        {
            CoordinatorResponse::Plan(resp) => {
                let mut bundle = LocalPlanBundle::default();
                let has_verifying_key = self.get_verifying_key().is_some();
                for plan in resp.plans {
                    // Validate plan (signature if key available, hash otherwise)
                    if let Err(e) = self.validate_plan(&plan) {
                        warn!(
                            plan_type = ?plan.plan_type,
                            error = %e,
                            signature_verification = has_verifying_key,
                            "Plan validation failed, rejecting plan"
                        );
                        continue;
                    }
                    debug!(
                        plan_type = ?plan.plan_type,
                        version = plan.version,
                        signature_verified = has_verifying_key,
                        "Plan validated successfully"
                    );
                    match plan.plan_type {
                        PlanType::Tac => {
                            bundle.tac_version = plan.version;
                            bundle.tac_data = Some(plan.data);
                        }
                        PlanType::Ago => {
                            bundle.ago_version = plan.version;
                            bundle.ago_data = Some(plan.data);
                        }
                        PlanType::Fp8 => {
                            bundle.fp8_version = plan.version;
                            bundle.fp8_data = Some(plan.data);
                        }
                    }
                }
                Ok(bundle)
            }
            CoordinatorResponse::Error(err) => Err(format!(
                "plan request failed: {:?} - {}",
                err.code, err.message
            )),
            _ => Err("unexpected response type".to_string()),
        }
    }

    /// Start a training session.
    pub async fn start_session(&self, run_id: &str, model_id: &str) -> Result<SessionInfo, String> {
        if !self.is_connected_internal()? {
            return Err("not connected".to_string());
        }

        info!(
            node_id = %self.node_id,
            run_id = %run_id,
            model_id = %model_id,
            "Starting training session"
        );

        let request = AgentRequest::StartSession(StartSessionRequest {
            node_id: self.node_id.clone(),
            run_id: run_id.to_string(),
            model_id: model_id.to_string(),
            features: vec![PlanType::Tac, PlanType::Ago],
        });

        match self
            .send_request_with_retry(&request, DEFAULT_MAX_RETRIES)
            .await?
        {
            CoordinatorResponse::SessionStarted(resp) => {
                if resp.success {
                    let mut bundle = LocalPlanBundle::default();
                    let has_verifying_key = self.get_verifying_key().is_some();
                    for plan in resp.plans {
                        // Validate plan (signature if key available, hash otherwise)
                        if let Err(e) = self.validate_plan(&plan) {
                            warn!(
                                plan_type = ?plan.plan_type,
                                error = %e,
                                signature_verification = has_verifying_key,
                                "Session plan validation failed, rejecting plan"
                            );
                            continue;
                        }
                        debug!(
                            plan_type = ?plan.plan_type,
                            version = plan.version,
                            signature_verified = has_verifying_key,
                            "Session plan validated successfully"
                        );
                        match plan.plan_type {
                            PlanType::Tac => {
                                bundle.tac_version = plan.version;
                                bundle.tac_data = Some(plan.data);
                            }
                            PlanType::Ago => {
                                bundle.ago_version = plan.version;
                                bundle.ago_data = Some(plan.data);
                            }
                            PlanType::Fp8 => {
                                bundle.fp8_version = plan.version;
                                bundle.fp8_data = Some(plan.data);
                            }
                        }
                    }
                    Ok(SessionInfo {
                        session_id: format!("{}-{}", self.node_id, run_id),
                        plans: bundle,
                    })
                } else {
                    Err("session start rejected".to_string())
                }
            }
            CoordinatorResponse::Error(err) => Err(format!(
                "session start failed: {:?} - {}",
                err.code, err.message
            )),
            _ => Err("unexpected response type".to_string()),
        }
    }

    /// End a training session.
    pub async fn end_session(&self, run_id: &str) -> Result<(), String> {
        if !self.is_connected_internal()? {
            return Err("not connected".to_string());
        }

        info!(
            node_id = %self.node_id,
            run_id = %run_id,
            "Ending training session"
        );

        let request = AgentRequest::EndSession(EndSessionRequest {
            node_id: self.node_id.clone(),
            run_id: run_id.to_string(),
            final_metrics: None,
        });

        match self
            .send_request_with_retry(&request, DEFAULT_MAX_RETRIES)
            .await?
        {
            CoordinatorResponse::SessionEnded(resp) => {
                if resp.success {
                    Ok(())
                } else {
                    Err("session end failed".to_string())
                }
            }
            CoordinatorResponse::Error(err) => Err(format!(
                "session end failed: {:?} - {}",
                err.code, err.message
            )),
            _ => Err("unexpected response type".to_string()),
        }
    }

    /// Check if connected to coordinator.
    #[allow(dead_code)]
    pub fn is_connected(&self) -> bool {
        self.is_connected_internal().unwrap_or(false)
    }

    /// Get current node state.
    #[allow(dead_code)]
    pub fn state(&self) -> NodeState {
        if self.is_connected() {
            NodeState::Healthy
        } else {
            NodeState::Starting
        }
    }
}

/// Bundle of plans from coordinator (local representation for convenience).
#[derive(Debug, Clone, Default)]
pub struct LocalPlanBundle {
    pub tac_version: u64,
    pub ago_version: u64,
    pub fp8_version: u64,
    pub tac_data: Option<Vec<u8>>,
    pub ago_data: Option<Vec<u8>>,
    pub fp8_data: Option<Vec<u8>>,
}

/// Training session information.
#[derive(Debug, Clone)]
pub struct SessionInfo {
    pub session_id: String,
    #[allow(dead_code)]
    pub plans: LocalPlanBundle,
}
