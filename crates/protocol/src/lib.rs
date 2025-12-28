//! Protocol definitions and message types for the GPU-aware training stack.
//!
//! This crate defines the message formats used for communication between
//! coordinators, agents, and Python training jobs.

pub mod encryption;
pub mod messages;
pub mod plans;
pub mod signing;

pub use encryption::{EncryptionError, MessageCrypto, OptionalEncryption};
pub use messages::*;
pub use plans::*;
pub use signing::SignedEnvelope;
