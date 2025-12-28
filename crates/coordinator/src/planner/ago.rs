//! Async Gradient Overlap (AGO) planner.
//!
//! Generates bucket sizing and scheduling plans for overlapping
//! gradient computation with communication.

#![allow(dead_code)]

use std::collections::HashMap;
use serde::{Deserialize, Serialize};
use tracing::{debug, info};

/// AGO plan generator.
pub struct AgoPlanner {
    /// Configuration for plan generation.
    config: AgoConfig,
}

/// AGO planner configuration.
#[derive(Debug, Clone)]
pub struct AgoConfig {
    /// Default bucket capacity in MB.
    pub default_bucket_mb: u64,
    /// Minimum bucket size in MB.
    pub min_bucket_mb: u64,
    /// Maximum bucket size in MB.
    pub max_bucket_mb: u64,
    /// Number of warmup steps for autotuning.
    pub autotune_warmup_steps: u64,
    /// Enable autotuning.
    pub autotune_enabled: bool,
    /// Optimizer mode (sharded, replicated).
    pub optimizer_mode: OptimizerMode,
    /// Watchdog timeout in milliseconds.
    pub watchdog_timeout_ms: u64,
}

impl Default for AgoConfig {
    fn default() -> Self {
        Self {
            default_bucket_mb: 25,
            min_bucket_mb: 1,
            max_bucket_mb: 100,
            autotune_warmup_steps: 512,
            autotune_enabled: true,
            optimizer_mode: OptimizerMode::Sharded,
            watchdog_timeout_ms: 30000,
        }
    }
}

/// Optimizer sharding mode.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum OptimizerMode {
    /// Optimizer state replicated across all ranks.
    Replicated,
    /// Optimizer state sharded across ranks (ZeRO-1).
    Sharded,
    /// Full sharding including gradients (ZeRO-2).
    FullSharded,
}

/// Generated AGO plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgoPlan {
    /// Unique plan identifier.
    pub plan_id: String,
    /// Plan version.
    pub version: u64,
    /// Bucket configuration.
    pub buckets: BucketConfig,
    /// Scheduling configuration.
    pub scheduling: SchedulingConfig,
    /// Optimizer configuration.
    pub optimizer: OptimizerConfig,
    /// Watchdog configuration.
    pub watchdog: WatchdogConfig,
    /// Autotuning configuration.
    pub autotune: AutotuneConfig,
}

/// Bucket configuration for gradient accumulation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BucketConfig {
    /// Bucket capacity in bytes.
    pub bucket_size_bytes: u64,
    /// Number of buckets to use.
    pub num_buckets: u32,
    /// Bucket assignment strategy.
    pub assignment_strategy: BucketAssignment,
    /// Layer to bucket mapping (layer_name -> bucket_id).
    pub layer_mapping: HashMap<String, u32>,
}

/// Bucket assignment strategy.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BucketAssignment {
    /// Assign layers to buckets in order.
    Sequential,
    /// Assign based on gradient size to balance buckets.
    SizeBalanced,
    /// Assign based on computation order for overlap.
    ComputeOrder,
    /// Custom assignment from model analysis.
    Custom,
}

/// Scheduling configuration for overlap.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulingConfig {
    /// Enable gradient computation/communication overlap.
    pub overlap_enabled: bool,
    /// Number of gradient streams.
    pub num_streams: u32,
    /// Priority of communication stream.
    pub comm_priority: StreamPriority,
    /// Delay before starting communication (microseconds).
    pub comm_delay_us: u64,
    /// Enable pipeline parallelism awareness.
    pub pipeline_aware: bool,
}

/// Stream priority levels.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum StreamPriority {
    /// High priority (default for comm).
    High,
    /// Normal priority.
    Normal,
    /// Low priority.
    Low,
}

/// Optimizer configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizerConfig {
    /// Optimizer mode.
    pub mode: OptimizerMode,
    /// Number of shards (for sharded mode).
    pub num_shards: u32,
    /// Enable gradient compression.
    pub gradient_compression: bool,
    /// Compression threshold in elements.
    pub compression_threshold: u64,
    /// Enable fused optimizer kernels.
    pub fused_optimizer: bool,
}

/// Watchdog configuration for hang detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchdogConfig {
    /// Enable watchdog.
    pub enabled: bool,
    /// Timeout in milliseconds.
    pub timeout_ms: u64,
    /// Action on timeout.
    pub timeout_action: TimeoutAction,
    /// Heartbeat interval in milliseconds.
    pub heartbeat_ms: u64,
}

/// Action to take on watchdog timeout.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TimeoutAction {
    /// Log warning and continue.
    Warn,
    /// Dump debug info and continue.
    Dump,
    /// Abort training.
    Abort,
    /// Restart from checkpoint.
    Restart,
}

/// Autotuning configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutotuneConfig {
    /// Enable autotuning.
    pub enabled: bool,
    /// Number of warmup steps.
    pub warmup_steps: u64,
    /// Metrics to optimize.
    pub target_metric: TuningMetric,
    /// Minimum samples for decision.
    pub min_samples: u32,
    /// Search space for bucket size.
    pub bucket_search_range: (u64, u64),
}

/// Metric to optimize during autotuning.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TuningMetric {
    /// Minimize step time.
    StepTime,
    /// Maximize throughput.
    Throughput,
    /// Maximize overlap efficiency.
    OverlapEfficiency,
}

/// Model information for planning.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    /// Total parameter count.
    pub param_count: u64,
    /// Parameter size in bytes.
    pub param_bytes: u64,
    /// Layer information.
    pub layers: Vec<LayerInfo>,
    /// Model type hint.
    pub model_type: ModelType,
}

/// Layer information.
#[derive(Debug, Clone)]
pub struct LayerInfo {
    /// Layer name.
    pub name: String,
    /// Parameter count.
    pub param_count: u64,
    /// Gradient size in bytes.
    pub grad_bytes: u64,
    /// Computation order (0 = first).
    pub compute_order: u32,
}

/// Model type for heuristics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    /// Transformer-based model.
    Transformer,
    /// Convolutional neural network.
    Cnn,
    /// Recurrent neural network.
    Rnn,
    /// Mixed or unknown.
    Unknown,
}

impl AgoPlanner {
    /// Create a new AGO planner with default configuration.
    pub fn new() -> Self {
        Self {
            config: AgoConfig::default(),
        }
    }

    /// Create a new AGO planner with custom configuration.
    pub fn with_config(config: AgoConfig) -> Self {
        Self { config }
    }

    /// Generate an AGO plan.
    pub fn generate_plan(
        &self,
        model_info: Option<&ModelInfo>,
        world_size: u32,
        version: u64,
    ) -> AgoPlan {
        info!(world_size = world_size, "Generating AGO plan");

        // Determine bucket configuration
        let buckets = self.generate_bucket_config(model_info, world_size);

        // Determine scheduling configuration
        let scheduling = self.generate_scheduling_config(model_info);

        // Determine optimizer configuration
        let optimizer = self.generate_optimizer_config(world_size);

        // Watchdog configuration
        let watchdog = WatchdogConfig {
            enabled: true,
            timeout_ms: self.config.watchdog_timeout_ms,
            timeout_action: TimeoutAction::Warn,
            heartbeat_ms: self.config.watchdog_timeout_ms / 10,
        };

        // Autotuning configuration
        let autotune = AutotuneConfig {
            enabled: self.config.autotune_enabled,
            warmup_steps: self.config.autotune_warmup_steps,
            target_metric: TuningMetric::Throughput,
            min_samples: 10,
            bucket_search_range: (
                self.config.min_bucket_mb * 1024 * 1024,
                self.config.max_bucket_mb * 1024 * 1024,
            ),
        };

        let plan_id = format!("ago-{}", version);

        debug!(
            plan_id = %plan_id,
            bucket_size = buckets.bucket_size_bytes,
            num_buckets = buckets.num_buckets,
            optimizer_mode = ?optimizer.mode,
            "AGO plan generated"
        );

        AgoPlan {
            plan_id,
            version,
            buckets,
            scheduling,
            optimizer,
            watchdog,
            autotune,
        }
    }

    /// Generate bucket configuration.
    fn generate_bucket_config(
        &self,
        model_info: Option<&ModelInfo>,
        _world_size: u32,
    ) -> BucketConfig {
        let bucket_size_bytes = if let Some(info) = model_info {
            // Adaptive bucket sizing based on model
            self.compute_optimal_bucket_size(info)
        } else {
            // Use default
            self.config.default_bucket_mb * 1024 * 1024
        };

        // Estimate number of buckets
        let num_buckets = if let Some(info) = model_info {
            let total_grad_bytes: u64 = info.layers.iter().map(|l| l.grad_bytes).sum();
            ((total_grad_bytes + bucket_size_bytes - 1) / bucket_size_bytes) as u32
        } else {
            16 // Default assumption
        };

        // Generate layer mapping if model info available
        let layer_mapping = if let Some(info) = model_info {
            self.generate_layer_mapping(info, bucket_size_bytes)
        } else {
            HashMap::new()
        };

        BucketConfig {
            bucket_size_bytes,
            num_buckets: num_buckets.max(1),
            assignment_strategy: if model_info.is_some() {
                BucketAssignment::SizeBalanced
            } else {
                BucketAssignment::Sequential
            },
            layer_mapping,
        }
    }

    /// Compute optimal bucket size based on model characteristics.
    fn compute_optimal_bucket_size(&self, model_info: &ModelInfo) -> u64 {
        // Heuristic: bucket size should allow for good overlap
        // Larger buckets reduce overhead but limit overlap potential
        // Smaller buckets increase overlap but add overhead

        let total_grad_bytes: u64 = model_info.layers.iter().map(|l| l.grad_bytes).sum();

        // Target ~16-32 buckets for good overlap
        let target_buckets = match model_info.model_type {
            ModelType::Transformer => 24,
            ModelType::Cnn => 16,
            _ => 20,
        };

        let computed_size = total_grad_bytes / target_buckets;

        // Clamp to configured range
        let min_bytes = self.config.min_bucket_mb * 1024 * 1024;
        let max_bytes = self.config.max_bucket_mb * 1024 * 1024;

        computed_size.clamp(min_bytes, max_bytes)
    }

    /// Generate layer to bucket mapping.
    fn generate_layer_mapping(
        &self,
        model_info: &ModelInfo,
        bucket_size_bytes: u64,
    ) -> HashMap<String, u32> {
        let mut mapping = HashMap::new();
        let mut current_bucket = 0u32;
        let mut current_bucket_size = 0u64;

        // Sort layers by compute order (reverse for gradient computation)
        let mut layers = model_info.layers.clone();
        layers.sort_by(|a, b| b.compute_order.cmp(&a.compute_order));

        for layer in &layers {
            if current_bucket_size + layer.grad_bytes > bucket_size_bytes && current_bucket_size > 0
            {
                current_bucket += 1;
                current_bucket_size = 0;
            }

            mapping.insert(layer.name.clone(), current_bucket);
            current_bucket_size += layer.grad_bytes;
        }

        mapping
    }

    /// Generate scheduling configuration.
    fn generate_scheduling_config(&self, model_info: Option<&ModelInfo>) -> SchedulingConfig {
        let num_streams = if model_info.is_some() { 2 } else { 1 };

        SchedulingConfig {
            overlap_enabled: true,
            num_streams,
            comm_priority: StreamPriority::High,
            comm_delay_us: 0,
            pipeline_aware: model_info
                .map(|m| m.model_type == ModelType::Transformer)
                .unwrap_or(false),
        }
    }

    /// Generate optimizer configuration.
    fn generate_optimizer_config(&self, world_size: u32) -> OptimizerConfig {
        let mode = self.config.optimizer_mode;

        let num_shards = match mode {
            OptimizerMode::Replicated => 1,
            OptimizerMode::Sharded | OptimizerMode::FullSharded => world_size,
        };

        OptimizerConfig {
            mode,
            num_shards,
            gradient_compression: world_size >= 8,
            compression_threshold: 1024 * 1024, // 1MB
            fused_optimizer: true,
        }
    }

    /// Serialize plan to bytes.
    pub fn serialize_plan(&self, plan: &AgoPlan) -> Result<Vec<u8>, String> {
        serde_json::to_vec(plan).map_err(|e| format!("Failed to serialize plan: {}", e))
    }

    /// Deserialize plan from bytes.
    pub fn deserialize_plan(&self, data: &[u8]) -> Result<AgoPlan, String> {
        serde_json::from_slice(data).map_err(|e| format!("Failed to deserialize plan: {}", e))
    }

    /// Update plan based on runtime metrics.
    pub fn update_from_metrics(
        &self,
        current_plan: &AgoPlan,
        metrics: &AgoMetrics,
    ) -> Option<AgoPlan> {
        if !current_plan.autotune.enabled {
            return None;
        }

        // Check if we have enough samples
        if metrics.sample_count < current_plan.autotune.min_samples {
            return None;
        }

        // Analyze metrics to determine if adjustment needed
        let overlap_ratio = metrics.comm_time_ms / metrics.compute_time_ms;

        // If communication is dominating, try larger buckets
        // If compute is dominating, try smaller buckets
        let target_ratio = 0.8; // 80% overlap target
        let tolerance = 0.1;

        if (overlap_ratio - target_ratio).abs() <= tolerance {
            // Within tolerance, no change needed
            return None;
        }

        let mut new_plan = current_plan.clone();
        new_plan.version += 1;

        if overlap_ratio > target_ratio + tolerance {
            // Communication taking too long, increase bucket size
            new_plan.buckets.bucket_size_bytes = (current_plan.buckets.bucket_size_bytes * 12 / 10)
                .min(current_plan.autotune.bucket_search_range.1);
        } else {
            // Compute taking too long, decrease bucket size
            new_plan.buckets.bucket_size_bytes = (current_plan.buckets.bucket_size_bytes * 8 / 10)
                .max(current_plan.autotune.bucket_search_range.0);
        }

        Some(new_plan)
    }
}

impl Default for AgoPlanner {
    fn default() -> Self {
        Self::new()
    }
}

/// Runtime metrics for autotuning.
#[derive(Debug, Clone, Default)]
pub struct AgoMetrics {
    /// Average step time in milliseconds.
    pub step_time_ms: f64,
    /// Average compute time in milliseconds.
    pub compute_time_ms: f64,
    /// Average communication time in milliseconds.
    pub comm_time_ms: f64,
    /// Overlap efficiency (0-1).
    pub overlap_efficiency: f64,
    /// Number of samples collected.
    pub sample_count: u32,
    /// Throughput in tokens/second.
    pub throughput: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_plan_generation() {
        let planner = AgoPlanner::new();
        let plan = planner.generate_plan(None, 8, 1);

        assert_eq!(plan.version, 1);
        assert!(plan.buckets.bucket_size_bytes > 0);
        assert!(plan.scheduling.overlap_enabled);
    }

    #[test]
    fn test_plan_with_model_info() {
        let planner = AgoPlanner::new();

        let model_info = ModelInfo {
            param_count: 1_000_000_000,
            param_bytes: 4_000_000_000,
            layers: vec![
                LayerInfo {
                    name: "layer_0".to_string(),
                    param_count: 100_000_000,
                    grad_bytes: 400_000_000,
                    compute_order: 0,
                },
                LayerInfo {
                    name: "layer_1".to_string(),
                    param_count: 100_000_000,
                    grad_bytes: 400_000_000,
                    compute_order: 1,
                },
            ],
            model_type: ModelType::Transformer,
        };

        let plan = planner.generate_plan(Some(&model_info), 8, 1);

        assert!(!plan.buckets.layer_mapping.is_empty());
        assert_eq!(
            plan.buckets.assignment_strategy,
            BucketAssignment::SizeBalanced
        );
    }
}
