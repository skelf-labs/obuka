//! REQ/REP server for handling agent requests.

use std::sync::Arc;

use gpu_aware_protocol::OptionalEncryption;
use nng::options::Options;
use nng::{Protocol, Socket};
use tracing::{debug, error, info, warn};

use super::handler::MessageHandler;

/// REQ/REP server for agent communication.
#[derive(Clone)]
pub struct ReqRepServer {
    socket: Socket,
    handler: Arc<MessageHandler>,
    encryption: Arc<OptionalEncryption>,
}

impl ReqRepServer {
    /// Create a new REQ/REP server with optional encryption.
    pub fn new(
        addr: &str,
        handler: Arc<MessageHandler>,
        api_key: Option<&str>,
    ) -> Result<Self, nng::Error> {
        let socket = Socket::new(Protocol::Rep0)?;

        // Set socket options
        socket.set_opt::<nng::options::RecvTimeout>(Some(std::time::Duration::from_secs(30)))?;
        socket.set_opt::<nng::options::SendTimeout>(Some(std::time::Duration::from_secs(5)))?;

        // Listen on the address
        socket.listen(addr)?;

        // Create encryption (uses api_key as shared secret)
        let encryption = OptionalEncryption::new(api_key).map_err(|_| nng::Error::Internal)?;

        info!(
            addr = %addr,
            encrypted = encryption.is_enabled(),
            "REQ/REP server listening"
        );

        Ok(Self {
            socket,
            handler,
            encryption: Arc::new(encryption),
        })
    }

    /// Handle one request.
    pub async fn handle_one(&self) -> Result<(), nng::Error> {
        // Receive request
        let msg = match self.socket.recv() {
            Ok(msg) => msg,
            Err(nng::Error::TimedOut) => return Ok(()),
            Err(e) => return Err(e),
        };

        debug!(
            len = msg.len(),
            encrypted = self.encryption.is_enabled(),
            "Received request"
        );

        // Decrypt if encryption is enabled
        let plaintext = match self.encryption.decrypt(&msg) {
            Ok(data) => data,
            Err(e) => {
                warn!(error = %e, "Failed to decrypt request");
                // Send error response (unencrypted since we can't decrypt)
                let error_response = br#"{"type":"error","code":"decryption_failed","message":"Failed to decrypt request","retryable":false}"#;
                let response_msg = nng::Message::from(&error_response[..]);
                self.socket.send(response_msg)?;
                return Ok(());
            }
        };

        // Process request
        let response = self.handler.handle_request(&plaintext).await;

        // Encrypt response if encryption is enabled
        let encrypted_response = match self.encryption.encrypt(&response) {
            Ok(data) => data,
            Err(e) => {
                error!(error = %e, "Failed to encrypt response");
                // Fallback to error response
                br#"{"type":"error","code":"encryption_failed","message":"Failed to encrypt response","retryable":true}"#.to_vec()
            }
        };

        // Send response
        let response_msg = nng::Message::from(encrypted_response.as_slice());
        self.socket.send(response_msg)?;

        Ok(())
    }

    /// Run the server loop.
    #[allow(dead_code)]
    pub async fn run(&self) {
        loop {
            if let Err(e) = self.handle_one().await {
                error!(error = %e, "Error handling request");
            }
        }
    }
}
