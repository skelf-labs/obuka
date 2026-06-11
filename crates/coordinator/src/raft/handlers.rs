//! Raft RPC HTTP handlers.
//!
//! Provides HTTP endpoints for Raft consensus operations.

use axum::{extract::State, http::StatusCode, response::IntoResponse, routing::post, Json, Router};
use openraft::raft::{AppendEntriesRequest, InstallSnapshotRequest, VoteRequest};
use openraft::Raft;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tracing::{debug, info, warn};

use super::types::{RaftNodeId, TypeConfig};

/// Raft RPC state.
pub struct RaftRpcState {
    /// The Raft instance.
    pub raft: Raft<TypeConfig>,
}

/// Create Raft RPC router.
pub fn raft_routes(raft_state: Arc<RaftRpcState>) -> Router {
    Router::new()
        .route("/raft/vote", post(handle_vote))
        .route("/raft/append", post(handle_append))
        .route("/raft/snapshot", post(handle_snapshot))
        .route("/raft/join", post(handle_join))
        .with_state(raft_state)
}

/// Handle vote request.
async fn handle_vote(
    State(state): State<Arc<RaftRpcState>>,
    Json(req): Json<VoteRequest<RaftNodeId>>,
) -> impl IntoResponse {
    debug!(
        candidate = req.vote.leader_id().node_id,
        "Received vote request"
    );

    match state.raft.vote(req).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(e) => {
            warn!(error = %e, "Vote request failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
                .into_response()
        }
    }
}

/// Handle append entries request.
async fn handle_append(
    State(state): State<Arc<RaftRpcState>>,
    Json(req): Json<AppendEntriesRequest<TypeConfig>>,
) -> impl IntoResponse {
    debug!(
        leader = req.vote.leader_id().node_id,
        entries = req.entries.len(),
        "Received append entries request"
    );

    match state.raft.append_entries(req).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(e) => {
            warn!(error = %e, "Append entries request failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
                .into_response()
        }
    }
}

/// Handle install snapshot request.
async fn handle_snapshot(
    State(state): State<Arc<RaftRpcState>>,
    Json(req): Json<InstallSnapshotRequest<TypeConfig>>,
) -> impl IntoResponse {
    debug!(
        leader = req.vote.leader_id().node_id,
        snapshot_id = %req.meta.snapshot_id,
        "Received install snapshot request"
    );

    match state.raft.install_snapshot(req).await {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(e) => {
            warn!(error = %e, "Install snapshot request failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
                .into_response()
        }
    }
}

/// Request to join the cluster.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JoinRequest {
    /// Node ID of the joining node.
    pub node_id: RaftNodeId,
    /// Address of the joining node.
    pub addr: String,
}

/// Response to join request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JoinResponse {
    /// Whether the join was successful.
    pub success: bool,
    /// Error message if join failed.
    pub error: Option<String>,
    /// Current cluster members.
    pub members: Vec<RaftNodeId>,
}

/// Handle join request.
async fn handle_join(
    State(state): State<Arc<RaftRpcState>>,
    Json(req): Json<JoinRequest>,
) -> impl IntoResponse {
    info!(node_id = req.node_id, addr = %req.addr, "Received join request");

    // Check if we're the leader
    let metrics = state.raft.metrics().borrow().clone();
    if metrics.current_leader != Some(metrics.id) {
        let leader_addr = metrics.current_leader.map(|id| format!("node-{}", id));
        return (
            StatusCode::TEMPORARY_REDIRECT,
            Json(JoinResponse {
                success: false,
                error: Some(format!("Not leader. Redirect to {:?}", leader_addr)),
                members: vec![],
            }),
        )
            .into_response();
    }

    // Add the learner node
    match state
        .raft
        .add_learner(req.node_id, openraft::BasicNode::new(req.addr), true)
        .await
    {
        Ok(_) => {
            info!(node_id = req.node_id, "Added learner node");

            // Promote learner to voter
            let membership = state.raft.metrics().borrow().membership_config.clone();
            let mut new_voters: std::collections::BTreeSet<RaftNodeId> =
                membership.membership().voter_ids().collect();
            new_voters.insert(req.node_id);

            match state
                .raft
                .change_membership(new_voters.clone(), false)
                .await
            {
                Ok(_) => {
                    info!(node_id = req.node_id, "Promoted learner to voter");
                    (
                        StatusCode::OK,
                        Json(JoinResponse {
                            success: true,
                            error: None,
                            members: new_voters.into_iter().collect(),
                        }),
                    )
                        .into_response()
                }
                Err(e) => {
                    warn!(error = %e, "Failed to promote learner");
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(JoinResponse {
                            success: false,
                            error: Some(e.to_string()),
                            members: vec![],
                        }),
                    )
                        .into_response()
                }
            }
        }
        Err(e) => {
            warn!(error = %e, "Failed to add learner");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(JoinResponse {
                    success: false,
                    error: Some(e.to_string()),
                    members: vec![],
                }),
            )
                .into_response()
        }
    }
}

/// Get Raft cluster status.
#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaftStatus {
    /// Current node ID.
    pub node_id: RaftNodeId,
    /// Current term.
    pub term: u64,
    /// Whether this node is the leader.
    pub is_leader: bool,
    /// Current leader ID.
    pub leader_id: Option<RaftNodeId>,
    /// Number of voters in the cluster.
    pub voter_count: usize,
    /// Last applied log index.
    pub last_applied: u64,
    /// Last log index.
    pub last_log_index: u64,
}

/// Get Raft status.
#[allow(dead_code)]
pub async fn get_raft_status(raft: &Raft<TypeConfig>) -> RaftStatus {
    let metrics = raft.metrics().borrow().clone();
    RaftStatus {
        node_id: metrics.id,
        term: metrics.current_term,
        is_leader: metrics.current_leader == Some(metrics.id),
        leader_id: metrics.current_leader,
        voter_count: metrics.membership_config.membership().voter_ids().count(),
        last_applied: metrics.last_applied.map(|l| l.index).unwrap_or(0),
        last_log_index: metrics.last_log_index.unwrap_or(0),
    }
}
