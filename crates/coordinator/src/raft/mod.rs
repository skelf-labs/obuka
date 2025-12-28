//! State management for coordinator.
//!
//! This module provides state management that will be backed by Raft consensus
//! in production. For now, it provides a simpler in-memory implementation
//! that can be swapped out.

pub mod store;
pub mod types;

pub use store::StateStore;
