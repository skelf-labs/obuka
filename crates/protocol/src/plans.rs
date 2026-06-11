//! Plan definitions for TAC, AGO, and FP8 features.

use gpu_aware_common::types::{NodeId, PlanId, SemanticHash, Version};
use rkyv::{Archive, Deserialize, Serialize};
use serde::{Deserialize as SerdeDeserialize, Serialize as SerdeSerialize};

// === TAC Plans ===

/// Topology-Aware Collectives plan.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct TacPlan {
    /// Plan identifier.
    pub plan_id: PlanId,
    /// Plan version.
    pub version: Version,
    /// Content hash.
    pub hash: SemanticHash,
    /// Ring configurations for each collective.
    pub rings: Vec<RingConfig>,
    /// Hierarchical configurations.
    pub hierarchy: Option<HierarchyConfig>,
    /// Fallback configuration.
    pub fallback: TacFallbackConfig,
}

/// Ring configuration for a collective operation.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct RingConfig {
    /// Ring identifier.
    pub ring_id: String,
    /// Collective type (all_reduce, reduce_scatter, all_gather).
    pub collective_type: CollectiveType,
    /// Ordered list of GPU ranks in the ring.
    pub ranks: Vec<u32>,
    /// Node assignments for each rank.
    pub node_assignments: Vec<NodeId>,
    /// Whether this is an intra-node ring.
    pub intra_node: bool,
    /// NVLink/NVSwitch optimized.
    pub nvlink_optimized: bool,
}

/// Collective operation type.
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
#[serde(rename_all = "snake_case")]
pub enum CollectiveType {
    /// All-reduce operation.
    AllReduce,
    /// Reduce-scatter operation.
    ReduceScatter,
    /// All-gather operation.
    AllGather,
    /// Broadcast operation.
    Broadcast,
    /// Reduce operation.
    Reduce,
}

/// Hierarchical topology configuration.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct HierarchyConfig {
    /// Levels in the hierarchy (e.g., GPU -> Node -> Rack -> Cluster).
    pub levels: Vec<HierarchyLevel>,
    /// Algorithm per level.
    pub algorithms: Vec<String>,
}

/// Hierarchy level definition.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct HierarchyLevel {
    /// Level name.
    pub name: String,
    /// Groups at this level.
    pub groups: Vec<Vec<u32>>,
}

/// TAC fallback configuration.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct TacFallbackConfig {
    /// Fallback mode.
    pub mode: TacFallbackMode,
    /// Retry count before fallback.
    pub retry_count: u32,
    /// Timeout before fallback in ms.
    pub timeout_ms: u64,
}

/// TAC fallback mode.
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
pub enum TacFallbackMode {
    /// Automatically revert to NCCL defaults.
    Auto,
    /// Retry with current configuration.
    Retry,
    /// Abort the operation.
    Abort,
}

// === AGO Plans ===

/// Async Gradient Overlap plan.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct AgoPlan {
    /// Plan identifier.
    pub plan_id: PlanId,
    /// Plan version.
    pub version: Version,
    /// Content hash.
    pub hash: SemanticHash,
    /// Bucket configurations.
    pub buckets: Vec<BucketConfig>,
    /// Stream priorities.
    pub stream_config: StreamConfig,
    /// Optimizer coordination settings.
    pub optimizer_config: OptimizerConfig,
    /// Pipeline reservation settings.
    pub pipeline_config: Option<PipelineConfig>,
    /// Watchdog settings.
    pub watchdog: WatchdogConfig,
}

/// Gradient bucket configuration.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct BucketConfig {
    /// Bucket identifier.
    pub bucket_id: u32,
    /// Parameter names in this bucket.
    pub parameters: Vec<String>,
    /// Bucket size in bytes.
    pub size_bytes: u64,
    /// Priority (lower = higher priority).
    pub priority: i32,
    /// Whether to use reduce-scatter.
    pub use_reduce_scatter: bool,
}

/// CUDA stream configuration.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct StreamConfig {
    /// Reduce-scatter stream priority.
    pub rs_priority: i32,
    /// All-gather stream priority.
    pub ag_priority: i32,
    /// Number of communication streams.
    pub num_streams: u32,
}

/// Optimizer coordination configuration.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct OptimizerConfig {
    /// Optimizer mode.
    pub mode: OptimizerMode,
    /// Shard assignments for ZeRO-style partitioning.
    pub shard_assignments: Vec<ShardAssignment>,
}

/// Optimizer partitioning mode.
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
pub enum OptimizerMode {
    /// Sharded optimizer state (ZeRO-style).
    Sharded,
    /// Replicated optimizer state.
    Replicated,
}

/// Shard assignment for optimizer state.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct ShardAssignment {
    /// Parameter name.
    pub parameter: String,
    /// Owning rank.
    pub owner_rank: u32,
    /// Replica ranks (for redundancy).
    pub replica_ranks: Vec<u32>,
}

/// Pipeline bandwidth reservation configuration.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct PipelineConfig {
    /// Reserved bandwidth percentage.
    pub reserve_bw_pct: f64,
    /// Pipeline parallel group size.
    pub pp_group_size: u32,
    /// Micro-batch count.
    pub num_microbatches: u32,
}

/// Watchdog configuration.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct WatchdogConfig {
    /// Enabled flag.
    pub enabled: bool,
    /// Timeout in milliseconds.
    pub timeout_ms: u64,
    /// Action on timeout.
    pub action: WatchdogAction,
}

/// Watchdog timeout action.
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
pub enum WatchdogAction {
    /// Log warning and continue.
    Warn,
    /// Fallback to synchronous mode.
    Fallback,
    /// Abort the operation.
    Abort,
}

// === FP8 Plans ===

/// FP8 precision plan.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct Fp8Plan {
    /// Plan identifier.
    pub plan_id: PlanId,
    /// Plan version.
    pub version: Version,
    /// Content hash.
    pub hash: SemanticHash,
    /// Global FP8 format.
    pub format: Fp8Format,
    /// Per-layer policies.
    pub layer_policies: Vec<LayerPolicy>,
    /// Scale configurations.
    pub scales: Vec<ScaleConfig>,
    /// Fallback thresholds.
    pub fallback: Fp8FallbackConfig,
    /// Checkpoint handling.
    pub checkpoint: CheckpointConfig,
}

/// FP8 format type.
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
pub enum Fp8Format {
    /// E4M3 format (higher precision).
    E4M3,
    /// E5M2 format (higher dynamic range).
    E5M2,
}

/// Per-layer FP8 policy.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct LayerPolicy {
    /// Layer name pattern (glob).
    pub layer_pattern: String,
    /// Whether FP8 is enabled for this layer.
    pub enabled: bool,
    /// Override format for this layer.
    pub format_override: Option<Fp8Format>,
    /// Whether to use per-channel scaling.
    pub per_channel: bool,
}

/// Scale configuration for a tensor.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct ScaleConfig {
    /// Tensor name.
    pub tensor_name: String,
    /// Scale value.
    pub scale: f32,
    /// Amax history for dynamic scaling.
    pub amax_history: Vec<f32>,
    /// Scale update frequency.
    pub update_frequency: u32,
}

/// FP8 fallback configuration.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct Fp8FallbackConfig {
    /// Enable automatic fallback.
    pub enabled: bool,
    /// Maximum loss spike before fallback.
    pub max_loss_spike: f64,
    /// Maximum overflow rate before fallback.
    pub max_overflow_rate: f64,
    /// Consecutive violations before fallback.
    pub violation_threshold: u32,
    /// Cooldown steps before re-enabling.
    pub cooldown_steps: u64,
}

/// Checkpoint handling configuration.
#[derive(Debug, Clone, Archive, Serialize, Deserialize, SerdeSerialize, SerdeDeserialize)]
pub struct CheckpointConfig {
    /// Save scales with checkpoint.
    pub save_scales: bool,
    /// Save amax history with checkpoint.
    pub save_amax_history: bool,
    /// Precision for checkpoint weights.
    pub weight_precision: CheckpointPrecision,
}

/// Checkpoint weight precision.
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
pub enum CheckpointPrecision {
    /// Keep FP8 precision.
    Fp8,
    /// Convert to BF16.
    Bf16,
    /// Convert to FP32.
    Fp32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tac_plan_serialization() {
        let plan = TacPlan {
            plan_id: "tac-001".to_string(),
            version: 1,
            hash: [0u8; 32],
            rings: vec![RingConfig {
                ring_id: "ring-0".to_string(),
                collective_type: CollectiveType::AllReduce,
                ranks: vec![0, 1, 2, 3],
                node_assignments: vec![
                    "node-1".to_string(),
                    "node-1".to_string(),
                    "node-2".to_string(),
                    "node-2".to_string(),
                ],
                intra_node: false,
                nvlink_optimized: true,
            }],
            hierarchy: None,
            fallback: TacFallbackConfig {
                mode: TacFallbackMode::Auto,
                retry_count: 3,
                timeout_ms: 5000,
            },
        };

        let json = serde_json::to_string(&plan).unwrap();
        let deserialized: TacPlan = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.plan_id, "tac-001");
    }
}
