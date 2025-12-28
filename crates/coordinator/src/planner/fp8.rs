//! FP8 precision planner.
//!
//! Generates calibration and policy configurations for FP8 training,
//! managing dynamic scaling and overflow detection.

#![allow(dead_code)]

use std::collections::HashMap;
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

/// FP8 plan generator.
pub struct Fp8Planner {
    /// Configuration for plan generation.
    config: Fp8Config,
}

/// FP8 planner configuration.
#[derive(Debug, Clone)]
pub struct Fp8Config {
    /// FP8 format to use.
    pub format: Fp8Format,
    /// Number of calibration steps.
    pub calibration_steps: u64,
    /// Enable fallback on overflow.
    pub fallback_on_overflow: bool,
    /// Maximum loss spike before fallback.
    pub max_loss_spike: f64,
    /// History window for amax tracking.
    pub amax_history_window: u32,
    /// Enable per-layer scaling.
    pub per_layer_scaling: bool,
}

impl Default for Fp8Config {
    fn default() -> Self {
        Self {
            format: Fp8Format::E4M3,
            calibration_steps: 512,
            fallback_on_overflow: true,
            max_loss_spike: 0.08,
            amax_history_window: 1024,
            per_layer_scaling: true,
        }
    }
}

/// FP8 format variants.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum Fp8Format {
    /// E4M3: 4 exponent bits, 3 mantissa bits (better precision).
    E4M3,
    /// E5M2: 5 exponent bits, 2 mantissa bits (larger range).
    E5M2,
    /// Hybrid: E4M3 for forward, E5M2 for backward.
    Hybrid,
}

/// Generated FP8 plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fp8Plan {
    /// Unique plan identifier.
    pub plan_id: String,
    /// Plan version.
    pub version: u64,
    /// FP8 format configuration.
    pub format_config: FormatConfig,
    /// Calibration configuration.
    pub calibration: CalibrationConfig,
    /// Scaling configuration.
    pub scaling: ScalingConfig,
    /// Layer policies.
    pub layer_policies: HashMap<String, LayerPolicy>,
    /// Fallback configuration.
    pub fallback: FallbackConfig,
    /// Monitoring configuration.
    pub monitoring: MonitoringConfig,
}

/// FP8 format configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormatConfig {
    /// Format for forward pass activations.
    pub forward_format: Fp8Format,
    /// Format for backward pass gradients.
    pub backward_format: Fp8Format,
    /// Format for weights.
    pub weight_format: Fp8Format,
    /// Enable delayed scaling.
    pub delayed_scaling: bool,
}

/// Calibration configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationConfig {
    /// Number of calibration steps.
    pub steps: u64,
    /// Layers to calibrate ("*" for all).
    pub layers: Vec<String>,
    /// Observer type for amax collection.
    pub observer_type: ObserverType,
    /// Percentile for amax computation (0-100).
    pub amax_percentile: f64,
    /// Enable dynamic recalibration.
    pub dynamic_recalibration: bool,
    /// Recalibration interval in steps.
    pub recalibration_interval: u64,
}

/// Observer type for amax collection.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ObserverType {
    /// Track absolute maximum.
    AbsMax,
    /// Track history of amax values.
    AmaxHistory,
    /// Use moving average.
    MovingAverage,
    /// Per-channel observers.
    PerChannel,
}

/// Scaling configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScalingConfig {
    /// Initial scale factor.
    pub initial_scale: f64,
    /// Scale update factor on overflow.
    pub scale_backoff: f64,
    /// Scale update factor on no overflow.
    pub scale_growth: f64,
    /// History window for scale computation.
    pub history_window: u32,
    /// Enable per-tensor scaling.
    pub per_tensor: bool,
    /// Enable power-of-2 scales only.
    pub power_of_2_scales: bool,
}

/// Per-layer FP8 policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerPolicy {
    /// Layer name pattern.
    pub pattern: String,
    /// Enable FP8 for this layer.
    pub enabled: bool,
    /// Override format for this layer.
    pub format_override: Option<Fp8Format>,
    /// Override calibration for this layer.
    pub calibration_override: Option<LayerCalibration>,
    /// Sensitivity rating (0-1, higher = more sensitive).
    pub sensitivity: f64,
}

/// Layer-specific calibration override.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerCalibration {
    /// Fixed scale factor (if not dynamic).
    pub fixed_scale: Option<f64>,
    /// Amax percentile override.
    pub amax_percentile: Option<f64>,
}

/// Fallback configuration for FP8 issues.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FallbackConfig {
    /// Enable automatic fallback.
    pub enabled: bool,
    /// Maximum loss spike ratio before fallback.
    pub max_loss_spike: f64,
    /// Maximum overflow ratio before fallback.
    pub max_overflow_ratio: f64,
    /// Fallback precision.
    pub fallback_precision: FallbackPrecision,
    /// Cooldown steps before retrying FP8.
    pub cooldown_steps: u64,
    /// Maximum retries before permanent fallback.
    pub max_retries: u32,
}

/// Fallback precision options.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum FallbackPrecision {
    /// Fall back to BF16.
    Bf16,
    /// Fall back to FP16.
    Fp16,
    /// Fall back to FP32.
    Fp32,
}

/// Monitoring configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MonitoringConfig {
    /// Enable overflow monitoring.
    pub track_overflows: bool,
    /// Enable underflow monitoring.
    pub track_underflows: bool,
    /// Enable loss monitoring.
    pub track_loss: bool,
    /// Logging interval in steps.
    pub log_interval: u64,
    /// Alert thresholds.
    pub alert_thresholds: AlertThresholds,
}

/// Alert thresholds for FP8 issues.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlertThresholds {
    /// Overflow ratio threshold.
    pub overflow_ratio: f64,
    /// Loss spike threshold.
    pub loss_spike: f64,
    /// Gradient norm spike threshold.
    pub grad_norm_spike: f64,
}

impl Fp8Planner {
    /// Create a new FP8 planner with default configuration.
    pub fn new() -> Self {
        Self {
            config: Fp8Config::default(),
        }
    }

    /// Create a new FP8 planner with custom configuration.
    pub fn with_config(config: Fp8Config) -> Self {
        Self { config }
    }

    /// Generate an FP8 plan.
    pub fn generate_plan(
        &self,
        model_layers: Option<&[String]>,
        version: u64,
    ) -> Fp8Plan {
        info!(version = version, "Generating FP8 plan");

        // Determine format configuration
        let format_config = self.generate_format_config();

        // Generate calibration configuration
        let calibration = self.generate_calibration_config(model_layers);

        // Generate scaling configuration
        let scaling = self.generate_scaling_config();

        // Generate layer policies
        let layer_policies = self.generate_layer_policies(model_layers);

        // Generate fallback configuration
        let fallback = self.generate_fallback_config();

        // Generate monitoring configuration
        let monitoring = self.generate_monitoring_config();

        let plan_id = format!("fp8-{}", version);

        debug!(
            plan_id = %plan_id,
            format = ?format_config.forward_format,
            calibration_steps = calibration.steps,
            layers = layer_policies.len(),
            "FP8 plan generated"
        );

        Fp8Plan {
            plan_id,
            version,
            format_config,
            calibration,
            scaling,
            layer_policies,
            fallback,
            monitoring,
        }
    }

    /// Generate format configuration.
    fn generate_format_config(&self) -> FormatConfig {
        match self.config.format {
            Fp8Format::E4M3 => FormatConfig {
                forward_format: Fp8Format::E4M3,
                backward_format: Fp8Format::E4M3,
                weight_format: Fp8Format::E4M3,
                delayed_scaling: true,
            },
            Fp8Format::E5M2 => FormatConfig {
                forward_format: Fp8Format::E5M2,
                backward_format: Fp8Format::E5M2,
                weight_format: Fp8Format::E5M2,
                delayed_scaling: true,
            },
            Fp8Format::Hybrid => FormatConfig {
                forward_format: Fp8Format::E4M3,
                backward_format: Fp8Format::E5M2,
                weight_format: Fp8Format::E4M3,
                delayed_scaling: true,
            },
        }
    }

    /// Generate calibration configuration.
    fn generate_calibration_config(&self, model_layers: Option<&[String]>) -> CalibrationConfig {
        let layers = model_layers
            .map(|l| l.to_vec())
            .unwrap_or_else(|| vec!["*".to_string()]);

        CalibrationConfig {
            steps: self.config.calibration_steps,
            layers,
            observer_type: ObserverType::AmaxHistory,
            amax_percentile: 99.9,
            dynamic_recalibration: true,
            recalibration_interval: 10000,
        }
    }

    /// Generate scaling configuration.
    fn generate_scaling_config(&self) -> ScalingConfig {
        ScalingConfig {
            initial_scale: 1.0,
            scale_backoff: 0.5,
            scale_growth: 1.1,
            history_window: self.config.amax_history_window,
            per_tensor: self.config.per_layer_scaling,
            power_of_2_scales: true,
        }
    }

    /// Generate layer policies.
    fn generate_layer_policies(&self, model_layers: Option<&[String]>) -> HashMap<String, LayerPolicy> {
        let mut policies = HashMap::new();

        // Default policy for all layers
        policies.insert(
            "*".to_string(),
            LayerPolicy {
                pattern: "*".to_string(),
                enabled: true,
                format_override: None,
                calibration_override: None,
                sensitivity: 0.5,
            },
        );

        // Add specific policies for known sensitive layers
        let sensitive_patterns = [
            ("*attention*", 0.8),
            ("*output*", 0.7),
            ("*embedding*", 0.6),
            ("*norm*", 0.9),
            ("*lm_head*", 0.85),
        ];

        for (pattern, sensitivity) in sensitive_patterns {
            policies.insert(
                pattern.to_string(),
                LayerPolicy {
                    pattern: pattern.to_string(),
                    enabled: true,
                    format_override: if sensitivity > 0.8 {
                        Some(Fp8Format::E4M3) // Higher precision for sensitive layers
                    } else {
                        None
                    },
                    calibration_override: if sensitivity > 0.7 {
                        Some(LayerCalibration {
                            fixed_scale: None,
                            amax_percentile: Some(99.99), // More conservative
                        })
                    } else {
                        None
                    },
                    sensitivity,
                },
            );
        }

        // Add model-specific layers if provided
        if let Some(layers) = model_layers {
            for layer in layers {
                if !policies.contains_key(layer) {
                    // Detect sensitivity based on layer name
                    let sensitivity = self.detect_layer_sensitivity(layer);
                    policies.insert(
                        layer.clone(),
                        LayerPolicy {
                            pattern: layer.clone(),
                            enabled: true,
                            format_override: None,
                            calibration_override: None,
                            sensitivity,
                        },
                    );
                }
            }
        }

        policies
    }

    /// Detect layer sensitivity based on name heuristics.
    fn detect_layer_sensitivity(&self, layer_name: &str) -> f64 {
        let name_lower = layer_name.to_lowercase();

        if name_lower.contains("norm") || name_lower.contains("layernorm") {
            0.9
        } else if name_lower.contains("attention") || name_lower.contains("attn") {
            0.8
        } else if name_lower.contains("output") || name_lower.contains("head") {
            0.7
        } else if name_lower.contains("embedding") || name_lower.contains("embed") {
            0.6
        } else if name_lower.contains("mlp") || name_lower.contains("ffn") {
            0.4
        } else {
            0.5 // Default sensitivity
        }
    }

    /// Generate fallback configuration.
    fn generate_fallback_config(&self) -> FallbackConfig {
        FallbackConfig {
            enabled: self.config.fallback_on_overflow,
            max_loss_spike: self.config.max_loss_spike,
            max_overflow_ratio: 0.01, // 1% overflow triggers concern
            fallback_precision: FallbackPrecision::Bf16,
            cooldown_steps: 1000,
            max_retries: 3,
        }
    }

    /// Generate monitoring configuration.
    fn generate_monitoring_config(&self) -> MonitoringConfig {
        MonitoringConfig {
            track_overflows: true,
            track_underflows: true,
            track_loss: true,
            log_interval: 100,
            alert_thresholds: AlertThresholds {
                overflow_ratio: 0.001, // 0.1%
                loss_spike: self.config.max_loss_spike,
                grad_norm_spike: 2.0, // 2x normal gradient norm
            },
        }
    }

    /// Serialize plan to bytes.
    pub fn serialize_plan(&self, plan: &Fp8Plan) -> Result<Vec<u8>, String> {
        serde_json::to_vec(plan).map_err(|e| format!("Failed to serialize plan: {}", e))
    }

    /// Deserialize plan from bytes.
    pub fn deserialize_plan(&self, data: &[u8]) -> Result<Fp8Plan, String> {
        serde_json::from_slice(data).map_err(|e| format!("Failed to deserialize plan: {}", e))
    }

    /// Update plan based on runtime metrics.
    pub fn update_from_metrics(
        &self,
        current_plan: &Fp8Plan,
        metrics: &Fp8Metrics,
    ) -> Option<Fp8Plan> {
        // Check if fallback is needed
        if metrics.overflow_ratio > current_plan.fallback.max_overflow_ratio {
            warn!(
                overflow_ratio = metrics.overflow_ratio,
                threshold = current_plan.fallback.max_overflow_ratio,
                "High overflow ratio detected"
            );

            // Adjust scaling
            let mut new_plan = current_plan.clone();
            new_plan.version += 1;
            new_plan.scaling.initial_scale *= new_plan.scaling.scale_backoff;
            return Some(new_plan);
        }

        if let Some(loss_spike) = metrics.loss_spike {
            if loss_spike > current_plan.fallback.max_loss_spike {
                warn!(
                    loss_spike = loss_spike,
                    threshold = current_plan.fallback.max_loss_spike,
                    "Loss spike detected"
                );

                // More aggressive scale reduction
                let mut new_plan = current_plan.clone();
                new_plan.version += 1;
                new_plan.scaling.initial_scale *= 0.25;
                return Some(new_plan);
            }
        }

        // Check if we can grow the scale
        if metrics.overflow_ratio < 0.0001 && metrics.steps_since_overflow > 1000 {
            let mut new_plan = current_plan.clone();
            new_plan.version += 1;
            new_plan.scaling.initial_scale = (new_plan.scaling.initial_scale
                * new_plan.scaling.scale_growth)
                .min(1024.0); // Cap scale
            return Some(new_plan);
        }

        None
    }

    /// Generate calibration data structure.
    pub fn generate_calibration_data(&self, plan: &Fp8Plan) -> CalibrationData {
        CalibrationData {
            plan_id: plan.plan_id.clone(),
            version: plan.version,
            steps_completed: 0,
            steps_total: plan.calibration.steps,
            layer_amax: HashMap::new(),
            layer_scales: HashMap::new(),
            status: CalibrationStatus::Pending,
        }
    }
}

impl Default for Fp8Planner {
    fn default() -> Self {
        Self::new()
    }
}

/// Runtime metrics for FP8 monitoring.
#[derive(Debug, Clone, Default)]
pub struct Fp8Metrics {
    /// Overflow ratio (0-1).
    pub overflow_ratio: f64,
    /// Underflow ratio (0-1).
    pub underflow_ratio: f64,
    /// Loss spike ratio (if detected).
    pub loss_spike: Option<f64>,
    /// Current gradient norm.
    pub grad_norm: f64,
    /// Steps since last overflow.
    pub steps_since_overflow: u64,
    /// Per-layer overflow counts.
    pub layer_overflows: HashMap<String, u64>,
}

/// Calibration data being collected.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationData {
    /// Plan ID this calibration is for.
    pub plan_id: String,
    /// Plan version.
    pub version: u64,
    /// Steps completed.
    pub steps_completed: u64,
    /// Total steps needed.
    pub steps_total: u64,
    /// Collected amax values per layer.
    pub layer_amax: HashMap<String, Vec<f64>>,
    /// Computed scales per layer.
    pub layer_scales: HashMap<String, f64>,
    /// Calibration status.
    pub status: CalibrationStatus,
}

/// Calibration status.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CalibrationStatus {
    /// Not started.
    Pending,
    /// In progress.
    Running,
    /// Completed successfully.
    Complete,
    /// Failed.
    Failed,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_plan_generation() {
        let planner = Fp8Planner::new();
        let plan = planner.generate_plan(None, 1);

        assert_eq!(plan.version, 1);
        assert_eq!(plan.format_config.forward_format, Fp8Format::E4M3);
        assert!(plan.calibration.steps > 0);
    }

    #[test]
    fn test_plan_with_layers() {
        let planner = Fp8Planner::new();
        let layers = vec![
            "encoder.layer.0.attention".to_string(),
            "encoder.layer.0.mlp".to_string(),
            "decoder.layer.0.norm".to_string(),
        ];

        let plan = planner.generate_plan(Some(&layers), 1);

        // Should have policies for each layer plus defaults
        assert!(plan.layer_policies.len() > 3);
    }

    #[test]
    fn test_hybrid_format() {
        let config = Fp8Config {
            format: Fp8Format::Hybrid,
            ..Default::default()
        };
        let planner = Fp8Planner::with_config(config);
        let plan = planner.generate_plan(None, 1);

        assert_eq!(plan.format_config.forward_format, Fp8Format::E4M3);
        assert_eq!(plan.format_config.backward_format, Fp8Format::E5M2);
    }
}
