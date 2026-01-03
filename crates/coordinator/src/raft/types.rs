//! Type definitions for state management and Raft consensus.

use openraft::BasicNode;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Cursor;
use gpu_aware_common::types::TopologySnapshot;

// Re-export PlanType from common crate
pub use gpu_aware_common::types::PlanType;

/// Node ID type for Raft.
pub type RaftNodeId = u64;

// === Raft Type Configuration ===

// Declare the Raft type configuration for the coordinator
openraft::declare_raft_types!(
    pub TypeConfig:
        D = CoordinatorRequest,
        R = CoordinatorResponse,
        NodeId = RaftNodeId,
        Node = BasicNode,
        Entry = openraft::Entry<TypeConfig>,
        SnapshotData = Cursor<Vec<u8>>
);

/// Request types that can be submitted to Raft.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CoordinatorRequest {
    /// Submit a topology snapshot.
    SubmitTopology {
        node_id: String,
        topology: TopologySnapshot,
    },
    /// Trigger a replan.
    TriggerReplan,
    /// Register an agent.
    RegisterAgent {
        node_id: String,
        hostname: String,
        gpu_count: u32,
    },
    /// Deregister an agent.
    DeregisterAgent {
        node_id: String,
    },
    /// Start a training run.
    StartRun {
        run_id: String,
        model_id: String,
        nodes: Vec<String>,
    },
    /// End a training run.
    EndRun {
        run_id: String,
    },
    /// Store a configuration value.
    StoreConfig {
        key: String,
        value: Vec<u8>,
    },
}

/// Response types from Raft.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CoordinatorResponse {
    /// Operation succeeded.
    Success,
    /// Operation succeeded with a version.
    SuccessWithVersion { version: u64 },
    /// Operation failed.
    Error { message: String },
}

// === State Data Types ===

/// Snapshot data for state.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SnapshotData {
    /// Topology snapshots by node ID.
    pub topologies: HashMap<String, Vec<u8>>,

    /// Plans by type key.
    pub plans: HashMap<String, PlanEntry>,

    /// Registered agents.
    pub agents: HashMap<String, AgentEntry>,

    /// Active runs.
    pub runs: HashMap<String, RunEntry>,

    /// Configuration entries.
    pub config: HashMap<String, Vec<u8>>,
}

/// Plan entry in state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanEntry {
    pub plan_type: PlanType,
    pub plan_id: String,
    pub data: Vec<u8>,
    pub version: u64,
    pub created_at: u64,
}

/// Agent entry in state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentEntry {
    pub node_id: String,
    pub hostname: String,
    pub gpu_count: u32,
    pub registered_at: u64,
    pub last_heartbeat: u64,
}

/// Run entry in state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunEntry {
    pub run_id: String,
    pub model_id: String,
    pub nodes: Vec<String>,
    pub started_at: u64,
    pub ended_at: Option<u64>,
}
