//! Raft network implementation.
//!
//! Implements the openraft RaftNetwork trait for inter-node communication.

use std::sync::Arc;

use openraft::error::{InstallSnapshotError, RPCError, RaftError};
use openraft::raft::{
    AppendEntriesRequest, AppendEntriesResponse, InstallSnapshotRequest, InstallSnapshotResponse,
    VoteRequest, VoteResponse,
};
use openraft::{BasicNode, RaftNetwork, RaftNetworkFactory};
use tracing::{debug, warn};

use super::types::{RaftNodeId, TypeConfig};

/// Network factory for creating Raft network connections.
#[derive(Clone)]
pub struct RaftNetworkImpl {
    /// HTTP client for RPC.
    client: reqwest::Client,
}

impl RaftNetworkImpl {
    /// Create a new network factory.
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(5))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
        }
    }
}

impl Default for RaftNetworkImpl {
    fn default() -> Self {
        Self::new()
    }
}

/// Network connection to a specific Raft node.
pub struct RaftConnection {
    /// Target node address.
    addr: String,
    /// HTTP client.
    client: reqwest::Client,
}

impl RaftConnection {
    fn new(addr: String, client: reqwest::Client) -> Self {
        Self { addr, client }
    }

    /// Make an RPC request.
    async fn rpc<Req, Resp, E>(
        &self,
        endpoint: &str,
        req: &Req,
    ) -> Result<Resp, RPCError<RaftNodeId, BasicNode, RaftError<RaftNodeId, E>>>
    where
        Req: serde::Serialize,
        Resp: serde::de::DeserializeOwned,
        E: std::error::Error,
    {
        let url = format!("{}/raft/{}", self.addr, endpoint);
        debug!(url = %url, "Sending Raft RPC");

        let resp = self
            .client
            .post(&url)
            .json(req)
            .send()
            .await
            .map_err(|e| {
                warn!(error = %e, "Raft RPC failed");
                RPCError::Network(openraft::error::NetworkError::new(&e))
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            warn!(status = %status, body = %body, "Raft RPC error response");
            return Err(RPCError::Network(openraft::error::NetworkError::new(
                &std::io::Error::other(
                    format!("HTTP {}: {}", status, body),
                ),
            )));
        }

        resp.json().await.map_err(|e| {
            warn!(error = %e, "Failed to parse Raft RPC response");
            RPCError::Network(openraft::error::NetworkError::new(&e))
        })
    }
}

// Implement RaftNetworkFactory
impl RaftNetworkFactory<TypeConfig> for Arc<RaftNetworkImpl> {
    type Network = RaftConnection;

    async fn new_client(&mut self, _target: RaftNodeId, node: &BasicNode) -> Self::Network {
        RaftConnection::new(node.addr.clone(), self.client.clone())
    }
}

// Implement RaftNetwork
impl RaftNetwork<TypeConfig> for RaftConnection {
    async fn append_entries(
        &mut self,
        req: AppendEntriesRequest<TypeConfig>,
        _option: openraft::network::RPCOption,
    ) -> Result<
        AppendEntriesResponse<RaftNodeId>,
        RPCError<RaftNodeId, BasicNode, RaftError<RaftNodeId>>,
    > {
        self.rpc("append", &req).await
    }

    async fn install_snapshot(
        &mut self,
        req: InstallSnapshotRequest<TypeConfig>,
        _option: openraft::network::RPCOption,
    ) -> Result<
        InstallSnapshotResponse<RaftNodeId>,
        RPCError<RaftNodeId, BasicNode, RaftError<RaftNodeId, InstallSnapshotError>>,
    > {
        self.rpc("snapshot", &req).await
    }

    async fn vote(
        &mut self,
        req: VoteRequest<RaftNodeId>,
        _option: openraft::network::RPCOption,
    ) -> Result<VoteResponse<RaftNodeId>, RPCError<RaftNodeId, BasicNode, RaftError<RaftNodeId>>>
    {
        self.rpc("vote", &req).await
    }
}
