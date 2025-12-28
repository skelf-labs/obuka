//! Message types for coordinator-agent communication.

use gpu_aware_common::types::{
    NodeId, NodeState, PlanId, PlanType, RunId, SemanticHash, TopologySnapshot, Version,
};
use rkyv::{Archive, Deserialize, Serialize};
use serde::{Deserialize as SerdeDeserialize, Serialize as SerdeSerialize};

/// Request message from agent to coordinator.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentRequest {
    /// Register agent with coordinator.
    Register(RegisterRequest),
    /// Submit topology snapshot.
    SubmitTopology(SubmitTopologyRequest),
    /// Request a plan.
    RequestPlan(RequestPlanRequest),
    /// Submit telemetry metrics.
    SubmitMetrics(SubmitMetricsRequest),
    /// Heartbeat to maintain connection.
    Heartbeat(HeartbeatRequest),
    /// Start a training session.
    StartSession(StartSessionRequest),
    /// End a training session.
    EndSession(EndSessionRequest),
}

/// Response message from coordinator to agent.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CoordinatorResponse {
    /// Registration acknowledged.
    RegisterAck(RegisterAckResponse),
    /// Topology submission acknowledged.
    TopologyAck(TopologyAckResponse),
    /// Plan response.
    Plan(PlanResponse),
    /// Metrics submission acknowledged.
    MetricsAck(MetricsAckResponse),
    /// Heartbeat response.
    HeartbeatAck(HeartbeatAckResponse),
    /// Session started.
    SessionStarted(SessionStartedResponse),
    /// Session ended.
    SessionEnded(SessionEndedResponse),
    /// Error response.
    Error(ErrorResponse),
}

/// Broadcast message from coordinator to agents (PUB/SUB).
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CoordinatorBroadcast {
    /// New plan available.
    PlanUpdate(PlanUpdateBroadcast),
    /// Policy change.
    PolicyChange(PolicyChangeBroadcast),
    /// Fallback command.
    Fallback(FallbackBroadcast),
    /// Cluster health update.
    ClusterHealth(ClusterHealthBroadcast),
}

// === Request Types ===

/// Agent registration request.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct RegisterRequest {
    /// Agent node ID.
    pub node_id: NodeId,
    /// Agent version.
    pub version: String,
    /// Hostname.
    pub hostname: String,
    /// Initial topology snapshot.
    pub topology: Option<TopologySnapshot>,
    /// Authentication token (must match coordinator's api_key if configured).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_token: Option<String>,
}

/// Topology submission request.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct SubmitTopologyRequest {
    /// Agent node ID.
    pub node_id: NodeId,
    /// Topology snapshot.
    pub topology: TopologySnapshot,
}

/// Plan request.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct RequestPlanRequest {
    /// Agent node ID.
    pub node_id: NodeId,
    /// Run ID (if within a training session).
    pub run_id: Option<RunId>,
    /// Requested plan types.
    pub plan_types: Vec<PlanType>,
    /// Current plan versions (for change detection).
    pub current_versions: Vec<(PlanType, Version)>,
}

/// Metrics submission request.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct SubmitMetricsRequest {
    /// Agent node ID.
    pub node_id: NodeId,
    /// Run ID.
    pub run_id: RunId,
    /// Metrics batch.
    pub metrics: MetricsBatch,
}

/// Heartbeat request.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct HeartbeatRequest {
    /// Agent node ID.
    pub node_id: NodeId,
    /// Agent state.
    pub state: NodeState,
    /// Current topology hash.
    pub topology_hash: SemanticHash,
    /// Active run IDs.
    pub active_runs: Vec<RunId>,
}

/// Start session request.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct StartSessionRequest {
    /// Agent node ID.
    pub node_id: NodeId,
    /// Run ID.
    pub run_id: RunId,
    /// Model identifier.
    pub model_id: String,
    /// Requested features.
    pub features: Vec<PlanType>,
}

/// End session request.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct EndSessionRequest {
    /// Agent node ID.
    pub node_id: NodeId,
    /// Run ID.
    pub run_id: RunId,
    /// Final metrics.
    pub final_metrics: Option<MetricsBatch>,
}

// === Response Types ===

/// Registration acknowledgment.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct RegisterAckResponse {
    /// Whether registration was successful.
    pub success: bool,
    /// Assigned session token.
    pub session_token: String,
    /// Coordinator cluster info.
    pub cluster_info: ClusterInfo,
    /// Coordinator's Ed25519 public key for plan signature verification.
    /// 32 bytes, encoded as hex string for JSON compatibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifying_key: Option<String>,
}

/// Topology acknowledgment.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct TopologyAckResponse {
    /// Whether topology was accepted.
    pub accepted: bool,
    /// Stored topology version.
    pub version: Version,
    /// Whether a replan was triggered.
    pub replan_triggered: bool,
}

/// Plan response.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct PlanResponse {
    /// Plan bundles.
    pub plans: Vec<PlanBundle>,
    /// Whether any plans changed since requested versions.
    pub changed: bool,
}

/// Plan bundle containing plan data and metadata.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct PlanBundle {
    /// Plan ID.
    pub plan_id: PlanId,
    /// Plan type.
    pub plan_type: PlanType,
    /// Plan version.
    pub version: Version,
    /// Serialized plan data (rkyv bytes).
    pub data: Vec<u8>,
    /// Content hash.
    pub hash: SemanticHash,
    /// Ed25519 signature.
    pub signature: Vec<u8>,
}

impl PlanBundle {
    /// Validate that the hash matches the data.
    /// Returns Ok(()) if valid, Err with message otherwise.
    pub fn validate_hash(&self) -> Result<(), String> {
        use sha2::{Sha256, Digest};

        let mut hasher = Sha256::new();
        hasher.update(&self.data);
        let result = hasher.finalize();

        let mut computed_hash = [0u8; 32];
        computed_hash.copy_from_slice(&result);

        if computed_hash == self.hash {
            Ok(())
        } else {
            Err(format!(
                "Plan {} hash mismatch: expected {:x?}, computed {:x?}",
                self.plan_id, self.hash, computed_hash
            ))
        }
    }

    /// Validate the Ed25519 signature against the plan data.
    /// Returns Ok(()) if valid, Err with message otherwise.
    pub fn validate_signature(&self, verifying_key_bytes: &[u8; 32]) -> Result<(), String> {
        use ed25519_dalek::{Signature, Verifier, VerifyingKey};

        // First validate hash
        self.validate_hash()?;

        // Parse the verifying key
        let verifying_key = VerifyingKey::from_bytes(verifying_key_bytes)
            .map_err(|e| format!("Invalid verifying key: {}", e))?;

        // Parse the signature (must be 64 bytes)
        if self.signature.len() != 64 {
            return Err(format!(
                "Invalid signature length: expected 64, got {}",
                self.signature.len()
            ));
        }

        let mut sig_bytes = [0u8; 64];
        sig_bytes.copy_from_slice(&self.signature);
        let signature = Signature::from_bytes(&sig_bytes);

        // Verify signature over the hash
        verifying_key
            .verify(&self.hash, &signature)
            .map_err(|_| format!("Plan {} signature verification failed", self.plan_id))
    }
}

/// Metrics acknowledgment.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct MetricsAckResponse {
    /// Whether metrics were accepted.
    pub accepted: bool,
    /// Any threshold alerts triggered.
    pub alerts: Vec<Alert>,
}

/// Heartbeat acknowledgment.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct HeartbeatAckResponse {
    /// Coordinator is healthy.
    pub healthy: bool,
    /// Whether agent should refresh topology.
    pub refresh_topology: bool,
    /// Whether agent should fetch new plans.
    pub plans_updated: bool,
    /// Plan types that have updates.
    pub updated_plan_types: Vec<PlanType>,
}

/// Session started response.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct SessionStartedResponse {
    /// Whether session was started.
    pub success: bool,
    /// Initial plan bundles.
    pub plans: Vec<PlanBundle>,
    /// Calibration configuration.
    pub calibration_config: Option<CalibrationConfig>,
}

/// Session ended response.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct SessionEndedResponse {
    /// Whether session was cleanly ended.
    pub success: bool,
    /// Run summary.
    pub summary: Option<RunSummary>,
}

/// Error response.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct ErrorResponse {
    /// Error code.
    pub code: ErrorCode,
    /// Error message.
    pub message: String,
    /// Whether the request can be retried.
    pub retryable: bool,
}

// === Broadcast Types ===

/// Plan update broadcast.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct PlanUpdateBroadcast {
    /// Plan type.
    pub plan_type: PlanType,
    /// New plan version.
    pub version: Version,
    /// Plan content hash.
    pub hash: SemanticHash,
    /// Affected node IDs (empty = all nodes).
    pub affected_nodes: Vec<NodeId>,
}

/// Policy change broadcast.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct PolicyChangeBroadcast {
    /// Policy type.
    pub policy_type: String,
    /// New policy version.
    pub version: Version,
    /// Policy data.
    pub data: Vec<u8>,
}

/// Fallback command broadcast.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct FallbackBroadcast {
    /// Plan type to fallback.
    pub plan_type: PlanType,
    /// Fallback reason.
    pub reason: String,
    /// Target plan version (0 = baseline).
    pub target_version: Version,
    /// Affected run IDs.
    pub affected_runs: Vec<RunId>,
}

/// Cluster health broadcast.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct ClusterHealthBroadcast {
    /// Current leader node ID.
    pub leader_id: Option<NodeId>,
    /// Healthy coordinator count.
    pub healthy_coordinators: u32,
    /// Total coordinator count.
    pub total_coordinators: u32,
    /// Connected agent count.
    pub connected_agents: u32,
}

// === Supporting Types ===

/// Cluster information.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct ClusterInfo {
    /// Coordinator node IDs.
    pub coordinators: Vec<NodeId>,
    /// Current leader node ID.
    pub leader_id: Option<NodeId>,
    /// Cluster version.
    pub cluster_version: String,
}

/// Metrics batch.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct MetricsBatch {
    /// Timestamp of the batch.
    pub timestamp_ms: u64,
    /// Step number.
    pub step: u64,
    /// Throughput metrics.
    pub throughput: Option<ThroughputMetrics>,
    /// TAC metrics.
    pub tac: Option<TacMetrics>,
    /// AGO metrics.
    pub ago: Option<AgoMetrics>,
    /// FP8 metrics.
    pub fp8: Option<Fp8Metrics>,
}

/// Throughput metrics.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct ThroughputMetrics {
    /// Tokens per second.
    pub tokens_per_sec: f64,
    /// Step time in milliseconds.
    pub step_time_ms: f64,
    /// GPU utilization (0-1).
    pub gpu_utilization: f64,
}

/// TAC metrics.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct TacMetrics {
    /// Collective latency p50 in ms.
    pub collective_latency_p50_ms: f64,
    /// Collective latency p99 in ms.
    pub collective_latency_p99_ms: f64,
    /// Link utilization by port.
    pub link_utilization: Vec<f64>,
}

/// AGO metrics.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct AgoMetrics {
    /// Overlap ratio (0-1).
    pub overlap_ratio: f64,
    /// Reduce-scatter latency in ms.
    pub rs_latency_ms: f64,
    /// All-gather latency in ms.
    pub ag_latency_ms: f64,
    /// Watchdog triggers count.
    pub watchdog_triggers: u32,
}

/// FP8 metrics.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct Fp8Metrics {
    /// Overflow events count.
    pub overflow_events: u32,
    /// Loss delta vs baseline.
    pub loss_delta: f64,
    /// Layers in fallback mode.
    pub fallback_layers: u32,
}

/// Alert from coordinator.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct Alert {
    /// Alert severity.
    pub severity: AlertSeverity,
    /// Alert message.
    pub message: String,
    /// Related metric name.
    pub metric: String,
    /// Threshold that was breached.
    pub threshold: f64,
    /// Actual value.
    pub value: f64,
}

/// Alert severity levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
#[serde(rename_all = "lowercase")]
pub enum AlertSeverity {
    /// Informational alert.
    Info,
    /// Warning alert.
    Warning,
    /// Critical alert.
    Critical,
}

/// Calibration configuration.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct CalibrationConfig {
    /// Number of calibration steps.
    pub steps: u64,
    /// Layers to calibrate.
    pub layers: Vec<String>,
    /// Observer type.
    pub observer_type: String,
}

/// Run summary.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct RunSummary {
    /// Total steps completed.
    pub total_steps: u64,
    /// Total tokens processed.
    pub total_tokens: u64,
    /// Average throughput.
    pub avg_tokens_per_sec: f64,
    /// Total training time in seconds.
    pub total_time_sec: f64,
    /// Feature effectiveness.
    pub feature_gains: FeatureGains,
}

/// Feature effectiveness gains.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct FeatureGains {
    /// TAC throughput improvement ratio.
    pub tac_gain: Option<f64>,
    /// AGO throughput improvement ratio.
    pub ago_gain: Option<f64>,
    /// FP8 throughput improvement ratio.
    pub fp8_gain: Option<f64>,
}

/// Error codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    /// Unknown error.
    Unknown,
    /// Invalid request.
    InvalidRequest,
    /// Authentication failed.
    Unauthorized,
    /// Node not registered.
    NotRegistered,
    /// Plan not found.
    PlanNotFound,
    /// Run not found.
    RunNotFound,
    /// Signature verification failed.
    SignatureInvalid,
    /// Coordinator not leader.
    NotLeader,
    /// Coordinator unavailable.
    Unavailable,
    /// Rate limited.
    RateLimited,
    /// Internal error.
    Internal,
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu_aware_common::types::NodeState;

    #[test]
    fn test_register_request_json_roundtrip() {
        let request = AgentRequest::Register(RegisterRequest {
            node_id: "node-0".to_string(),
            version: "0.1.0".to_string(),
            hostname: "test-host".to_string(),
            topology: None,
            auth_token: None,
        });

        let json = serde_json::to_string(&request).unwrap();
        let parsed: AgentRequest = serde_json::from_str(&json).unwrap();

        match parsed {
            AgentRequest::Register(req) => {
                assert_eq!(req.node_id, "node-0");
                assert_eq!(req.version, "0.1.0");
                assert_eq!(req.hostname, "test-host");
            }
            _ => panic!("Expected Register variant"),
        }
    }

    #[test]
    fn test_heartbeat_request_json_roundtrip() {
        let request = AgentRequest::Heartbeat(HeartbeatRequest {
            node_id: "node-0".to_string(),
            state: NodeState::Healthy,
            topology_hash: [0u8; 32],
            active_runs: vec!["run-1".to_string()],
        });

        let json = serde_json::to_string(&request).unwrap();
        let parsed: AgentRequest = serde_json::from_str(&json).unwrap();

        match parsed {
            AgentRequest::Heartbeat(req) => {
                assert_eq!(req.node_id, "node-0");
                assert_eq!(req.active_runs.len(), 1);
            }
            _ => panic!("Expected Heartbeat variant"),
        }
    }

    #[test]
    fn test_register_ack_response_json_roundtrip() {
        let response = CoordinatorResponse::RegisterAck(RegisterAckResponse {
            success: true,
            session_token: "session-abc123".to_string(),
            cluster_info: ClusterInfo {
                coordinators: vec!["coord-0".to_string()],
                leader_id: Some("coord-0".to_string()),
                cluster_version: "1.0".to_string(),
            },
            verifying_key: Some("abcd1234".repeat(8)),  // 64 hex chars = 32 bytes
        });

        let json = serde_json::to_string(&response).unwrap();
        let parsed: CoordinatorResponse = serde_json::from_str(&json).unwrap();

        match parsed {
            CoordinatorResponse::RegisterAck(resp) => {
                assert!(resp.success);
                assert_eq!(resp.session_token, "session-abc123");
            }
            _ => panic!("Expected RegisterAck variant"),
        }
    }

    #[test]
    fn test_error_response_json_roundtrip() {
        let response = CoordinatorResponse::Error(ErrorResponse {
            code: ErrorCode::NotRegistered,
            message: "Agent not registered".to_string(),
            retryable: true,
        });

        let json = serde_json::to_string(&response).unwrap();
        let parsed: CoordinatorResponse = serde_json::from_str(&json).unwrap();

        match parsed {
            CoordinatorResponse::Error(err) => {
                assert_eq!(err.code, ErrorCode::NotRegistered);
                assert!(err.retryable);
            }
            _ => panic!("Expected Error variant"),
        }
    }

    #[test]
    fn test_plan_bundle_json_roundtrip() {
        use gpu_aware_common::types::PlanType;

        let bundle = PlanBundle {
            plan_id: "plan-123".to_string(),
            plan_type: PlanType::Tac,
            version: 1,
            data: vec![1, 2, 3, 4],
            hash: [0u8; 32],
            signature: vec![0u8; 64],
        };

        let json = serde_json::to_string(&bundle).unwrap();
        let parsed: PlanBundle = serde_json::from_str(&json).unwrap();

        assert_eq!(parsed.plan_id, "plan-123");
        assert_eq!(parsed.plan_type, PlanType::Tac);
        assert_eq!(parsed.version, 1);
        assert_eq!(parsed.data, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_plan_bundle_signature_verification() {
        use gpu_aware_common::types::PlanType;
        use ed25519_dalek::{Signer, SigningKey};
        use sha2::{Sha256, Digest};

        // Create test plan data
        let plan_data = b"test plan content for signature verification";

        // Compute hash
        let mut hasher = Sha256::new();
        hasher.update(plan_data);
        let result = hasher.finalize();
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&result);

        // Generate keypair and sign
        let signing_key = SigningKey::generate(&mut rand::thread_rng());
        let verifying_key = signing_key.verifying_key();
        let signature = signing_key.sign(&hash);

        let bundle = PlanBundle {
            plan_id: "test-plan".to_string(),
            plan_type: PlanType::Tac,
            version: 1,
            data: plan_data.to_vec(),
            hash,
            signature: signature.to_bytes().to_vec(),
        };

        // Verification should succeed with correct key
        let verifying_bytes = verifying_key.as_bytes();
        assert!(bundle.validate_signature(verifying_bytes).is_ok());

        // Verification should fail with wrong key
        let wrong_key = SigningKey::generate(&mut rand::thread_rng());
        let wrong_verifying_key = wrong_key.verifying_key();
        let wrong_verifying_bytes = wrong_verifying_key.as_bytes();
        assert!(bundle.validate_signature(wrong_verifying_bytes).is_err());

        // Hash validation should fail with tampered data
        let mut tampered_bundle = bundle.clone();
        tampered_bundle.data = b"tampered data".to_vec();
        assert!(tampered_bundle.validate_signature(verifying_bytes).is_err());
    }

    #[test]
    fn test_metrics_batch_json_roundtrip() {
        let metrics = MetricsBatch {
            timestamp_ms: 1234567890,
            step: 100,
            throughput: Some(ThroughputMetrics {
                tokens_per_sec: 1000.0,
                step_time_ms: 10.0,
                gpu_utilization: 0.95,
            }),
            tac: None,
            ago: None,
            fp8: None,
        };

        let json = serde_json::to_string(&metrics).unwrap();
        let parsed: MetricsBatch = serde_json::from_str(&json).unwrap();

        assert_eq!(parsed.step, 100);
        assert!(parsed.throughput.is_some());
        assert!((parsed.throughput.unwrap().tokens_per_sec - 1000.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_broadcast_json_roundtrip() {
        use gpu_aware_common::types::PlanType;

        let broadcast = CoordinatorBroadcast::PlanUpdate(PlanUpdateBroadcast {
            plan_type: PlanType::Ago,
            version: 5,
            hash: [1u8; 32],
            affected_nodes: vec!["node-0".to_string(), "node-1".to_string()],
        });

        let json = serde_json::to_string(&broadcast).unwrap();
        let parsed: CoordinatorBroadcast = serde_json::from_str(&json).unwrap();

        match parsed {
            CoordinatorBroadcast::PlanUpdate(update) => {
                assert_eq!(update.plan_type, PlanType::Ago);
                assert_eq!(update.version, 5);
                assert_eq!(update.affected_nodes.len(), 2);
            }
            _ => panic!("Expected PlanUpdate variant"),
        }
    }
}
