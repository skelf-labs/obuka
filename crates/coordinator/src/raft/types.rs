//! Type definitions for state management.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// Re-export PlanType from common crate
pub use gpu_aware_common::types::PlanType;

/// Node ID type.
pub type RaftNodeId = u64;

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
