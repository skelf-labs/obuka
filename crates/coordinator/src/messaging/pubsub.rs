//! PUB/SUB server for broadcasting to agents.

use std::sync::Arc;

use gpu_aware_protocol::OptionalEncryption;
use nng::options::Options;
use nng::{Protocol, Socket};
use tracing::{debug, error, info};

/// PUB/SUB server for coordinator broadcasts.
#[derive(Clone)]
#[allow(dead_code)]
pub struct PubSubServer {
    socket: Socket,
    encryption: Arc<OptionalEncryption>,
}

#[allow(dead_code)]
impl PubSubServer {
    /// Create a new PUB/SUB server with optional encryption.
    pub fn new(addr: &str, api_key: Option<&str>) -> Result<Self, nng::Error> {
        let socket = Socket::new(Protocol::Pub0)?;

        // Set socket options
        socket.set_opt::<nng::options::SendTimeout>(Some(std::time::Duration::from_secs(1)))?;

        // Listen on the address
        socket.listen(addr)?;

        // Create encryption (uses api_key as shared secret)
        let encryption = OptionalEncryption::new(api_key)
            .map_err(|_| nng::Error::Internal)?;

        info!(
            addr = %addr,
            encrypted = encryption.is_enabled(),
            "PUB/SUB server listening"
        );

        Ok(Self {
            socket,
            encryption: Arc::new(encryption),
        })
    }

    /// Publish a message to a topic (encrypts payload if encryption enabled).
    pub fn publish(&self, topic: &str, data: &[u8]) -> Result<(), nng::Error> {
        // Encrypt the data payload if encryption is enabled
        let encrypted_data = match self.encryption.encrypt(data) {
            Ok(enc) => enc,
            Err(e) => {
                error!(error = %e, topic = %topic, "Failed to encrypt PUB/SUB message");
                return Err(nng::Error::Internal);
            }
        };

        // NNG PUB/SUB uses topic prefix matching
        // Format: <topic>\0<encrypted_data>
        let mut msg = Vec::with_capacity(topic.len() + 1 + encrypted_data.len());
        msg.extend_from_slice(topic.as_bytes());
        msg.push(0);
        msg.extend_from_slice(&encrypted_data);

        let nng_msg = nng::Message::from(msg.as_slice());
        self.socket.send(nng_msg)?;

        debug!(
            topic = %topic,
            len = data.len(),
            encrypted = self.encryption.is_enabled(),
            "Published message"
        );
        Ok(())
    }

    /// Broadcast a plan update notification.
    pub fn broadcast_plan_update(
        &self,
        plan_type: &str,
        version: u64,
    ) -> Result<(), nng::Error> {
        let payload = serde_json::json!({
            "type": "plan_update",
            "plan_type": plan_type,
            "version": version,
        });

        let data = serde_json::to_vec(&payload).unwrap_or_default();
        self.publish("plans", &data)
    }

    /// Broadcast a policy change notification.
    pub fn broadcast_policy_change(
        &self,
        policy_type: &str,
        version: u64,
    ) -> Result<(), nng::Error> {
        let payload = serde_json::json!({
            "type": "policy_change",
            "policy_type": policy_type,
            "version": version,
        });

        let data = serde_json::to_vec(&payload).unwrap_or_default();
        self.publish("policy", &data)
    }

    /// Broadcast a fallback command.
    pub fn broadcast_fallback(
        &self,
        plan_type: &str,
        reason: &str,
    ) -> Result<(), nng::Error> {
        let payload = serde_json::json!({
            "type": "fallback",
            "plan_type": plan_type,
            "reason": reason,
        });

        let data = serde_json::to_vec(&payload).unwrap_or_default();
        self.publish("control", &data)
    }

    /// Broadcast cluster health status.
    pub fn broadcast_health(
        &self,
        leader_id: Option<u64>,
        healthy_count: u32,
        total_count: u32,
        agent_count: u32,
    ) -> Result<(), nng::Error> {
        let payload = serde_json::json!({
            "type": "cluster_health",
            "leader_id": leader_id,
            "healthy_coordinators": healthy_count,
            "total_coordinators": total_count,
            "connected_agents": agent_count,
        });

        let data = serde_json::to_vec(&payload).unwrap_or_default();
        self.publish("health", &data)
    }
}
