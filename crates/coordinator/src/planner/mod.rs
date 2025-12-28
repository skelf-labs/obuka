//! Plan generation for GPU-aware training.
//!
//! This module provides plan generators for:
//! - TAC (Topology-Aware Collectives): Optimal communication patterns
//! - AGO (Async Gradient Overlap): Bucket sizing and scheduling
//! - FP8: Precision calibration and policies

pub mod tac;
pub mod ago;
pub mod fp8;

pub use tac::TacPlanner;
pub use ago::AgoPlanner;
pub use fp8::Fp8Planner;
