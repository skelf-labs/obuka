//! NNG-based messaging for coordinator-agent communication.
//!
//! Implements the messaging patterns described in the architecture:
//! - REQ/REP: Agent requests to coordinator
//! - PUB/SUB: Coordinator broadcasts to agents
//! - SURVEY: Health checks and quorum liveness

pub mod handler;
pub mod pubsub;
pub mod reqrep;

use std::sync::Arc;
use tokio::sync::{broadcast, RwLock};
use tracing::info;

use crate::raft::StateStore;
use crate::state::CoordinatorState;
pub use handler::MessageHandler;
pub use pubsub::PubSubServer;
pub use reqrep::ReqRepServer;

/// Coordinator messaging server.
pub struct MessagingServer {
    /// REQ/REP server for agent requests.
    pub reqrep: ReqRepServer,

    /// PUB/SUB server for broadcasts.
    #[allow(dead_code)]
    pub pubsub: PubSubServer,

    /// Shutdown signal sender.
    shutdown_tx: broadcast::Sender<()>,
}

impl MessagingServer {
    /// Create a new messaging server.
    pub async fn new(
        reqrep_addr: &str,
        pubsub_addr: &str,
        store: Arc<StateStore>,
        coordinator: Arc<RwLock<CoordinatorState>>,
        node_id: String,
        api_key: Option<String>,
    ) -> Result<Self, nng::Error> {
        let (shutdown_tx, _) = broadcast::channel(1);

        let handler =
            Arc::new(MessageHandler::new(store, coordinator, node_id, api_key.clone()).await);
        let reqrep = ReqRepServer::new(reqrep_addr, handler, api_key.as_deref())?;
        let pubsub = PubSubServer::new(pubsub_addr, api_key.as_deref())?;

        Ok(Self {
            reqrep,
            pubsub,
            shutdown_tx,
        })
    }

    /// Start the messaging server.
    pub async fn start(&self) -> Result<(), nng::Error> {
        info!("Starting messaging server");

        // Start REQ/REP server in background
        let reqrep = self.reqrep.clone();
        let mut shutdown_rx = self.shutdown_tx.subscribe();

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    result = reqrep.handle_one() => {
                        if let Err(e) = result {
                            tracing::warn!(error = %e, "REQ/REP error");
                        }
                    }
                    _ = shutdown_rx.recv() => {
                        info!("REQ/REP server shutting down");
                        break;
                    }
                }
            }
        });

        Ok(())
    }

    /// Broadcast a message to all agents.
    #[allow(dead_code)]
    pub fn broadcast(&self, topic: &str, data: &[u8]) -> Result<(), nng::Error> {
        self.pubsub.publish(topic, data)
    }

    /// Shutdown the messaging server.
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(());
    }
}
