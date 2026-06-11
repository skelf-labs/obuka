//! Common type definitions for the GPU-aware training stack.

use rkyv::{Archive, Deserialize, Serialize};
use serde::{Deserialize as SerdeDeserialize, Serialize as SerdeSerialize};
use std::time::SystemTime;

/// Unique identifier for a node (coordinator or agent).
pub type NodeId = String;

/// Unique identifier for a training run.
pub type RunId = String;

/// Unique identifier for a plan.
pub type PlanId = String;

/// Version number for plans and state.
pub type Version = u64;

/// Semantic hash for change detection.
pub type SemanticHash = [u8; 32];

/// Node role in the cluster.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Archive,
    Serialize,
    Deserialize,
    SerdeSerialize,
    SerdeDeserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum NodeRole {
    /// Coordinator node (part of the Raft cluster).
    Coordinator,
    /// Agent node (training node).
    Agent,
}

/// Node state.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Archive,
    Serialize,
    Deserialize,
    SerdeSerialize,
    SerdeDeserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum NodeState {
    /// Node is starting up.
    Starting,
    /// Node is healthy and operational.
    Healthy,
    /// Node is degraded but operational.
    Degraded,
    /// Node is unhealthy.
    Unhealthy,
    /// Node is shutting down.
    Stopping,
}

/// GPU vendor.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Archive,
    Serialize,
    Deserialize,
    SerdeSerialize,
    SerdeDeserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum GpuVendor {
    /// NVIDIA GPUs.
    Nvidia,
    /// AMD GPUs.
    Amd,
    /// Intel GPUs/XPUs.
    Intel,
    /// Unknown vendor.
    Unknown,
}

/// GPU information.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct GpuInfo {
    /// GPU index on the node.
    pub index: u32,
    /// GPU vendor.
    pub vendor: GpuVendor,
    /// GPU model name.
    pub model: String,
    /// GPU memory in bytes.
    pub memory_bytes: u64,
    /// PCIe bus ID.
    pub pcie_bus_id: String,
    /// NVLink/xGMI peer connections.
    pub peer_connections: Vec<u32>,
}

/// Network interface information.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct NicInfo {
    /// Interface name.
    pub name: String,
    /// Interface type (e.g., InfiniBand, RoCE, Ethernet).
    pub nic_type: String,
    /// Link speed in Gbps.
    pub speed_gbps: u32,
    /// PCIe bus ID.
    pub pcie_bus_id: String,
    /// NUMA node affinity.
    pub numa_node: i32,
}

/// Node topology snapshot.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct TopologySnapshot {
    /// Node identifier.
    pub node_id: NodeId,
    /// Timestamp of the snapshot.
    #[serde(default)]
    pub timestamp_ms: u64,
    /// GPU information.
    pub gpus: Vec<GpuInfo>,
    /// Network interface information.
    #[serde(default)]
    pub nics: Vec<NicInfo>,
    /// NUMA topology (GPU to NUMA node mapping).
    #[serde(default)]
    pub numa_mapping: Vec<i32>,
    /// NVSwitch presence.
    #[serde(default)]
    pub has_nvswitch: bool,
    /// Semantic hash for change detection.
    #[serde(default = "default_hash")]
    pub hash: SemanticHash,
}

/// Default hash value (all zeros).
fn default_hash() -> SemanticHash {
    [0u8; 32]
}

impl TopologySnapshot {
    /// Create a new topology snapshot with the current timestamp.
    pub fn new(node_id: NodeId) -> Self {
        let timestamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        Self {
            node_id,
            timestamp_ms: timestamp,
            gpus: Vec::new(),
            nics: Vec::new(),
            numa_mapping: Vec::new(),
            has_nvswitch: false,
            hash: [0u8; 32],
        }
    }

    /// Compute the semantic hash for this snapshot.
    pub fn compute_hash(&mut self) {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut hasher = DefaultHasher::new();

        // Hash GPU topology
        for gpu in &self.gpus {
            gpu.index.hash(&mut hasher);
            gpu.pcie_bus_id.hash(&mut hasher);
            gpu.peer_connections.hash(&mut hasher);
        }

        // Hash NIC topology
        for nic in &self.nics {
            nic.name.hash(&mut hasher);
            nic.pcie_bus_id.hash(&mut hasher);
            nic.numa_node.hash(&mut hasher);
        }

        self.numa_mapping.hash(&mut hasher);
        self.has_nvswitch.hash(&mut hasher);

        let hash_value = hasher.finish();
        self.hash[..8].copy_from_slice(&hash_value.to_le_bytes());
    }
}

/// Plan type.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    Archive,
    Serialize,
    Deserialize,
    SerdeSerialize,
    SerdeDeserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum PlanType {
    /// Topology-Aware Collectives plan.
    Tac,
    /// Async Gradient Overlap plan.
    Ago,
    /// FP8 precision plan.
    Fp8,
}

impl std::fmt::Display for PlanType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanType::Tac => write!(f, "tac"),
            PlanType::Ago => write!(f, "ago"),
            PlanType::Fp8 => write!(f, "fp8"),
        }
    }
}

/// Plan status.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Archive,
    Serialize,
    Deserialize,
    SerdeSerialize,
    SerdeDeserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum PlanStatus {
    /// Plan is being generated.
    Pending,
    /// Plan is active and in use.
    Active,
    /// Plan has been superseded by a newer version.
    Superseded,
    /// Plan was rolled back due to issues.
    RolledBack,
    /// Plan failed validation.
    Failed,
}

/// Plan envelope containing metadata and signature.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct PlanEnvelope {
    /// Plan identifier.
    pub plan_id: PlanId,
    /// Plan type.
    pub plan_type: PlanType,
    /// Plan version (Raft log index).
    pub version: Version,
    /// Semantic hash of the plan content.
    pub content_hash: SemanticHash,
    /// Creation timestamp.
    pub created_at_ms: u64,
    /// Ed25519 signature of the plan content.
    pub signature: Vec<u8>,
    /// Signing key identifier.
    pub signer_id: String,
}

/// Run manifest tracking a training job.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct RunManifest {
    /// Run identifier.
    pub run_id: RunId,
    /// Model identifier.
    pub model_id: String,
    /// Participating node IDs.
    pub nodes: Vec<NodeId>,
    /// Total GPU count.
    pub gpu_count: u32,
    /// Start timestamp.
    pub started_at_ms: u64,
    /// End timestamp (0 if still running).
    pub ended_at_ms: u64,
    /// Active plan versions.
    pub active_plans: Vec<PlanEnvelope>,
    /// Run state.
    pub state: RunState,
}

/// Run state.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Archive,
    Serialize,
    Deserialize,
    SerdeSerialize,
    SerdeDeserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum RunState {
    /// Run is initializing.
    Initializing,
    /// Run is in warmup/calibration phase.
    Warmup,
    /// Run is actively training.
    Training,
    /// Run is checkpointing.
    Checkpointing,
    /// Run completed successfully.
    Completed,
    /// Run failed.
    Failed,
    /// Run was cancelled.
    Cancelled,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_topology_snapshot() {
        let mut snapshot = TopologySnapshot::new("node-1".to_string());
        snapshot.gpus.push(GpuInfo {
            index: 0,
            vendor: GpuVendor::Nvidia,
            model: "H100".to_string(),
            memory_bytes: 80 * 1024 * 1024 * 1024,
            pcie_bus_id: "0000:3b:00.0".to_string(),
            peer_connections: vec![1, 2, 3],
        });
        snapshot.compute_hash();

        assert_eq!(snapshot.node_id, "node-1");
        assert!(!snapshot.hash.iter().all(|&b| b == 0));
    }
}
