//! Common types and utilities for the GPU-aware training stack.
//!
//! This crate provides shared functionality used by both the coordinator
//! and agent components, including configuration, error types, and common
//! data structures.

pub mod config;
pub mod error;
pub mod types;

pub use config::Config;
pub use error::{Error, Result};
