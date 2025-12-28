//! Error types for the GPU-aware training stack.

use thiserror::Error;

/// Result type alias using our Error type.
pub type Result<T> = std::result::Result<T, Error>;

/// Top-level error type for the GPU-aware training stack.
#[derive(Error, Debug)]
pub enum Error {
    /// Configuration error.
    #[error("configuration error: {0}")]
    Config(String),

    /// IO error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// Serialization error.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// Storage error.
    #[error("storage error: {0}")]
    Storage(String),

    /// Messaging error.
    #[error("messaging error: {0}")]
    Messaging(String),

    /// Raft consensus error.
    #[error("raft error: {0}")]
    Raft(String),

    /// Plan validation error.
    #[error("plan validation error: {0}")]
    PlanValidation(String),

    /// Signature verification error.
    #[error("signature verification failed: {0}")]
    SignatureVerification(String),

    /// Topology error.
    #[error("topology error: {0}")]
    Topology(String),

    /// Agent communication error.
    #[error("agent communication error: {0}")]
    AgentCommunication(String),

    /// Coordinator communication error.
    #[error("coordinator communication error: {0}")]
    CoordinatorCommunication(String),

    /// Timeout error.
    #[error("operation timed out: {0}")]
    Timeout(String),

    /// Not found error.
    #[error("not found: {0}")]
    NotFound(String),

    /// Already exists error.
    #[error("already exists: {0}")]
    AlreadyExists(String),

    /// Invalid state error.
    #[error("invalid state: {0}")]
    InvalidState(String),

    /// Internal error.
    #[error("internal error: {0}")]
    Internal(String),
}

impl Error {
    /// Create a configuration error.
    pub fn config(msg: impl Into<String>) -> Self {
        Self::Config(msg.into())
    }

    /// Create a serialization error.
    pub fn serialization(msg: impl Into<String>) -> Self {
        Self::Serialization(msg.into())
    }

    /// Create a storage error.
    pub fn storage(msg: impl Into<String>) -> Self {
        Self::Storage(msg.into())
    }

    /// Create a messaging error.
    pub fn messaging(msg: impl Into<String>) -> Self {
        Self::Messaging(msg.into())
    }

    /// Create a raft error.
    pub fn raft(msg: impl Into<String>) -> Self {
        Self::Raft(msg.into())
    }

    /// Create an internal error.
    pub fn internal(msg: impl Into<String>) -> Self {
        Self::Internal(msg.into())
    }
}
