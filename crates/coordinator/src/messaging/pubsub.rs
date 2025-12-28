//! PUB/SUB server for broadcasting to agents.

use nng::options::Options;
use nng::{Protocol, Socket};
use tracing::{debug, info};

/// PUB/SUB server for coordinator broadcasts.
#[derive(Clone)]
#[allow(dead_code)]
pub struct PubSubServer {
    socket: Socket,
}

#[allow(dead_code)]
impl PubSubServer {
    /// Create a new PUB/SUB server.
    pub fn new(addr: &str) -> Result<Self, nng::Error> {
        let socket = Socket::new(Protocol::Pub0)?;

        // Set socket options
        socket.set_opt::<nng::options::SendTimeout>(Some(std::time::Duration::from_secs(1)))?;

        // Listen on the address
        socket.listen(addr)?;
        info!(addr = %addr, "PUB/SUB server listening");

        Ok(Self { socket })
    }

    /// Publish a message to a topic.
    pub fn publish(&self, topic: &str, data: &[u8]) -> Result<(), nng::Error> {
        // NNG PUB/SUB uses topic prefix matching
        // Format: <topic>\0<data>
        let mut msg = Vec::with_capacity(topic.len() + 1 + data.len());
        msg.extend_from_slice(topic.as_bytes());
        msg.push(0);
        msg.extend_from_slice(data);

        let nng_msg = nng::Message::from(msg.as_slice());
        self.socket.send(nng_msg)?;

        debug!(topic = %topic, len = data.len(), "Published message");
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
