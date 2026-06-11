//! Plan generation for GPU-aware training.
//!
//! This module provides plan generators for:
//! - TAC (Topology-Aware Collectives): Optimal communication patterns
//! - AGO (Async Gradient Overlap): Bucket sizing and scheduling
//! - FP8: Precision calibration and policies

pub mod ago;
pub mod fp8;
pub mod joint;
pub mod tac;

pub use ago::AgoPlanner;
pub use fp8::Fp8Planner;
pub use joint::{JointDecision, JointPlanner};
pub use tac::TacPlanner;
