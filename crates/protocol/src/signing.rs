//! Cryptographic signing for plan verification.

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use gpu_aware_common::types::SemanticHash;
use rkyv::{Archive, Deserialize, Serialize};
use serde::{Deserialize as SerdeDeserialize, Serialize as SerdeSerialize};
use thiserror::Error;

/// Signing error types.
#[derive(Error, Debug)]
pub enum SigningError {
    /// Invalid key format.
    #[error("invalid key format: {0}")]
    InvalidKey(String),

    /// Signature verification failed.
    #[error("signature verification failed")]
    VerificationFailed,

    /// Signing failed.
    #[error("signing failed: {0}")]
    SigningFailed(String),
}

/// Signed envelope wrapping plan data.
#[derive(Debug, Clone, Archive, Serialize, Deserialize)]
#[derive(SerdeSerialize, SerdeDeserialize)]
pub struct SignedEnvelope {
    /// Content hash.
    pub content_hash: SemanticHash,
    /// Ed25519 signature bytes.
    pub signature: Vec<u8>,
    /// Signer key identifier.
    pub signer_id: String,
    /// Signing timestamp.
    pub signed_at_ms: u64,
}

impl SignedEnvelope {
    /// Create a new signed envelope for the given content.
    pub fn sign(
        content: &[u8],
        signing_key: &SigningKey,
        signer_id: String,
    ) -> Result<Self, SigningError> {
        use std::time::SystemTime;

        // Compute content hash
        let content_hash = compute_hash(content);

        // Sign the hash
        let signature = signing_key.sign(&content_hash);

        let signed_at = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        Ok(Self {
            content_hash,
            signature: signature.to_bytes().to_vec(),
            signer_id,
            signed_at_ms: signed_at,
        })
    }

    /// Verify the signature against the content.
    pub fn verify(&self, content: &[u8], verifying_key: &VerifyingKey) -> Result<(), SigningError> {
        // Verify content hash matches
        let computed_hash = compute_hash(content);
        if computed_hash != self.content_hash {
            return Err(SigningError::VerificationFailed);
        }

        // Verify signature
        let signature = Signature::from_slice(&self.signature)
            .map_err(|_| SigningError::InvalidKey("invalid signature format".into()))?;

        verifying_key
            .verify(&self.content_hash, &signature)
            .map_err(|_| SigningError::VerificationFailed)
    }
}

/// Compute SHA-256 hash of content.
fn compute_hash(content: &[u8]) -> SemanticHash {
    use sha2::{Sha256, Digest};

    let mut hasher = Sha256::new();
    hasher.update(content);
    let result = hasher.finalize();

    let mut hash = [0u8; 32];
    hash.copy_from_slice(&result);
    hash
}

/// Key pair for signing and verification.
pub struct KeyPair {
    signing_key: SigningKey,
    verifying_key: VerifyingKey,
}

impl KeyPair {
    /// Generate a new random key pair.
    pub fn generate() -> Self {
        let signing_key = SigningKey::generate(&mut rand::thread_rng());
        let verifying_key = signing_key.verifying_key();
        Self {
            signing_key,
            verifying_key,
        }
    }

    /// Create from existing signing key bytes.
    pub fn from_bytes(bytes: &[u8; 32]) -> Result<Self, SigningError> {
        let signing_key = SigningKey::from_bytes(bytes);
        let verifying_key = signing_key.verifying_key();
        Ok(Self {
            signing_key,
            verifying_key,
        })
    }

    /// Get the signing key.
    pub fn signing_key(&self) -> &SigningKey {
        &self.signing_key
    }

    /// Get the verifying key.
    pub fn verifying_key(&self) -> &VerifyingKey {
        &self.verifying_key
    }

    /// Export signing key bytes.
    pub fn to_bytes(&self) -> [u8; 32] {
        self.signing_key.to_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sign_and_verify() {
        let keypair = KeyPair::generate();
        let content = b"test plan content";

        let envelope =
            SignedEnvelope::sign(content, keypair.signing_key(), "test-signer".to_string())
                .unwrap();

        assert!(envelope.verify(content, keypair.verifying_key()).is_ok());
    }

    #[test]
    fn test_verify_fails_with_wrong_content() {
        let keypair = KeyPair::generate();
        let content = b"test plan content";
        let wrong_content = b"wrong content";

        let envelope =
            SignedEnvelope::sign(content, keypair.signing_key(), "test-signer".to_string())
                .unwrap();

        assert!(envelope
            .verify(wrong_content, keypair.verifying_key())
            .is_err());
    }

    #[test]
    fn test_keypair_roundtrip() {
        let keypair = KeyPair::generate();
        let bytes = keypair.to_bytes();
        let restored = KeyPair::from_bytes(&bytes).unwrap();

        let content = b"test";
        let envelope =
            SignedEnvelope::sign(content, keypair.signing_key(), "test".to_string()).unwrap();

        assert!(envelope.verify(content, restored.verifying_key()).is_ok());
    }
}
