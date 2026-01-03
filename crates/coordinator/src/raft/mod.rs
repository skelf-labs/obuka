//! State management and Raft consensus for coordinator.
//!
//! This module provides state management backed by Raft consensus for
//! high availability in production deployments.

pub mod handlers;
pub mod init;
pub mod network;
pub mod raft_storage;
pub mod store;
pub mod types;

// Re-exports for public API (some may not be used internally yet)
#[allow(unused_imports)]
pub use handlers::{get_raft_status, raft_routes, RaftRpcState, RaftStatus};
pub use init::create_raft;
#[allow(unused_imports)]
pub use network::RaftNetworkImpl;
#[allow(unused_imports)]
pub use raft_storage::SledRaftStorage;
pub use store::StateStore;
#[allow(unused_imports)]
pub use types::{CoordinatorRequest, CoordinatorResponse, RaftNodeId, TypeConfig};
