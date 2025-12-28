//! Message encryption for secure NNG communication.
//!
//! Uses AES-256-GCM for authenticated encryption with keys derived
//! from a shared secret using HKDF.

use aes_gcm::{
    aead::{Aead, KeyInit},
    Aes256Gcm, Nonce,
};
use hkdf::Hkdf;
use sha2::Sha256;
use thiserror::Error;

/// Encryption error types.
#[derive(Error, Debug)]
pub enum EncryptionError {
    /// Key derivation failed.
    #[error("key derivation failed")]
    KeyDerivation,

    /// Encryption failed.
    #[error("encryption failed")]
    EncryptionFailed,

    /// Decryption failed (invalid ciphertext or wrong key).
    #[error("decryption failed")]
    DecryptionFailed,

    /// Invalid message format.
    #[error("invalid encrypted message format")]
    InvalidFormat,
}

/// Nonce size for AES-GCM (96 bits / 12 bytes).
const NONCE_SIZE: usize = 12;

/// Key size for AES-256 (256 bits / 32 bytes).
const KEY_SIZE: usize = 32;

/// Message encryptor/decryptor using a shared secret.
pub struct MessageCrypto {
    cipher: Aes256Gcm,
}

impl MessageCrypto {
    /// Create a new MessageCrypto from a shared secret (e.g., API key).
    ///
    /// The shared secret is used to derive an AES-256 key using HKDF.
    pub fn new(shared_secret: &str) -> Result<Self, EncryptionError> {
        let key = Self::derive_key(shared_secret)?;
        let cipher = Aes256Gcm::new_from_slice(&key)
            .map_err(|_| EncryptionError::KeyDerivation)?;
        Ok(Self { cipher })
    }

    /// Derive an AES-256 key from a shared secret using HKDF-SHA256.
    fn derive_key(secret: &str) -> Result<[u8; KEY_SIZE], EncryptionError> {
        // Use HKDF with a fixed salt for deterministic key derivation
        let salt = b"gpu-aware-nng-encryption-v1";
        let info = b"aes-256-gcm-key";

        let hk = Hkdf::<Sha256>::new(Some(salt), secret.as_bytes());
        let mut key = [0u8; KEY_SIZE];
        hk.expand(info, &mut key)
            .map_err(|_| EncryptionError::KeyDerivation)?;

        Ok(key)
    }

    /// Encrypt a message.
    ///
    /// Returns the encrypted message with the nonce prepended:
    /// `[nonce (12 bytes)][ciphertext][auth tag (16 bytes)]`
    pub fn encrypt(&self, plaintext: &[u8]) -> Result<Vec<u8>, EncryptionError> {
        // Generate a random nonce
        let nonce_bytes: [u8; NONCE_SIZE] = rand::random();
        let nonce = Nonce::from_slice(&nonce_bytes);

        // Encrypt
        let ciphertext = self.cipher
            .encrypt(nonce, plaintext)
            .map_err(|_| EncryptionError::EncryptionFailed)?;

        // Prepend nonce to ciphertext
        let mut result = Vec::with_capacity(NONCE_SIZE + ciphertext.len());
        result.extend_from_slice(&nonce_bytes);
        result.extend_from_slice(&ciphertext);

        Ok(result)
    }

    /// Decrypt a message.
    ///
    /// Expects the format: `[nonce (12 bytes)][ciphertext][auth tag (16 bytes)]`
    pub fn decrypt(&self, encrypted: &[u8]) -> Result<Vec<u8>, EncryptionError> {
        // Check minimum size (nonce + at least 1 byte + auth tag)
        if encrypted.len() < NONCE_SIZE + 17 {
            return Err(EncryptionError::InvalidFormat);
        }

        // Extract nonce and ciphertext
        let (nonce_bytes, ciphertext) = encrypted.split_at(NONCE_SIZE);
        let nonce = Nonce::from_slice(nonce_bytes);

        // Decrypt
        self.cipher
            .decrypt(nonce, ciphertext)
            .map_err(|_| EncryptionError::DecryptionFailed)
    }
}

/// Optional encryption wrapper that can be enabled/disabled.
///
/// When no shared secret is configured, messages pass through unencrypted.
pub struct OptionalEncryption {
    crypto: Option<MessageCrypto>,
}

impl OptionalEncryption {
    /// Create encryption with a shared secret.
    pub fn new(shared_secret: Option<&str>) -> Result<Self, EncryptionError> {
        let crypto = match shared_secret {
            Some(secret) if !secret.is_empty() => Some(MessageCrypto::new(secret)?),
            _ => None,
        };
        Ok(Self { crypto })
    }

    /// Check if encryption is enabled.
    pub fn is_enabled(&self) -> bool {
        self.crypto.is_some()
    }

    /// Encrypt a message (or pass through if encryption disabled).
    pub fn encrypt(&self, plaintext: &[u8]) -> Result<Vec<u8>, EncryptionError> {
        match &self.crypto {
            Some(crypto) => crypto.encrypt(plaintext),
            None => Ok(plaintext.to_vec()),
        }
    }

    /// Decrypt a message (or pass through if encryption disabled).
    pub fn decrypt(&self, data: &[u8]) -> Result<Vec<u8>, EncryptionError> {
        match &self.crypto {
            Some(crypto) => crypto.decrypt(data),
            None => Ok(data.to_vec()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encrypt_decrypt_roundtrip() {
        let crypto = MessageCrypto::new("test-secret-key").unwrap();
        let plaintext = b"Hello, encrypted world!";

        let encrypted = crypto.encrypt(plaintext).unwrap();
        let decrypted = crypto.decrypt(&encrypted).unwrap();

        assert_eq!(plaintext.as_slice(), decrypted.as_slice());
    }

    #[test]
    fn test_different_keys_fail() {
        let crypto1 = MessageCrypto::new("key1").unwrap();
        let crypto2 = MessageCrypto::new("key2").unwrap();

        let encrypted = crypto1.encrypt(b"secret message").unwrap();
        let result = crypto2.decrypt(&encrypted);

        assert!(result.is_err());
    }

    #[test]
    fn test_tampered_ciphertext_fails() {
        let crypto = MessageCrypto::new("test-key").unwrap();
        let encrypted = crypto.encrypt(b"original message").unwrap();

        // Tamper with ciphertext
        let mut tampered = encrypted.clone();
        if let Some(byte) = tampered.get_mut(15) {
            *byte ^= 0xFF;
        }

        let result = crypto.decrypt(&tampered);
        assert!(result.is_err());
    }

    #[test]
    fn test_optional_encryption_enabled() {
        let enc = OptionalEncryption::new(Some("secret")).unwrap();
        assert!(enc.is_enabled());

        let plaintext = b"test message";
        let encrypted = enc.encrypt(plaintext).unwrap();

        // Should be different from plaintext
        assert_ne!(plaintext.as_slice(), encrypted.as_slice());

        let decrypted = enc.decrypt(&encrypted).unwrap();
        assert_eq!(plaintext.as_slice(), decrypted.as_slice());
    }

    #[test]
    fn test_optional_encryption_disabled() {
        let enc = OptionalEncryption::new(None).unwrap();
        assert!(!enc.is_enabled());

        let plaintext = b"test message";
        let result = enc.encrypt(plaintext).unwrap();

        // Should be same as plaintext (passthrough)
        assert_eq!(plaintext.as_slice(), result.as_slice());
    }

    #[test]
    fn test_empty_secret_disables_encryption() {
        let enc = OptionalEncryption::new(Some("")).unwrap();
        assert!(!enc.is_enabled());
    }

    #[test]
    fn test_large_message() {
        let crypto = MessageCrypto::new("test-key").unwrap();
        let plaintext: Vec<u8> = (0..10000).map(|i| (i % 256) as u8).collect();

        let encrypted = crypto.encrypt(&plaintext).unwrap();
        let decrypted = crypto.decrypt(&encrypted).unwrap();

        assert_eq!(plaintext, decrypted);
    }
}
