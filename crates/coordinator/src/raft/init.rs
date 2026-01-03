//! Raft initialization and bootstrap utilities.

use std::collections::BTreeMap;
use std::sync::Arc;

use openraft::storage::Adaptor;
use openraft::{BasicNode, Config as RaftConfig, Raft};
use tracing::{info, warn};

use super::network::RaftNetworkImpl;
use super::raft_storage::SledRaftStorage;
use super::types::{RaftNodeId, TypeConfig};

/// Create and initialize a Raft instance.
///
/// # Arguments
/// * `node_id` - The Raft node ID for this node
/// * `db` - The sled database for storage
/// * `bootstrap` - Whether to bootstrap this node as the initial cluster leader
/// * `self_addr` - HTTP address of this node (for Raft peer communication)
///
/// # Returns
/// The initialized Raft instance
pub async fn create_raft(
    node_id: RaftNodeId,
    db: sled::Db,
    bootstrap: bool,
    self_addr: String,
) -> Result<Raft<TypeConfig>, anyhow::Error> {
    // Create storage
    let storage = Arc::new(SledRaftStorage::new(db));

    // Load persisted state
    storage
        .load()
        .await
        .map_err(|e| anyhow::anyhow!("Failed to load Raft storage: {:?}", e))?;

    // Create Raft config
    let raft_config = RaftConfig {
        cluster_name: "gpu-aware-coordinator".to_string(),
        heartbeat_interval: 200,
        election_timeout_min: 1000,
        election_timeout_max: 2000,
        max_in_snapshot_log_to_keep: 1000,
        purge_batch_size: 100,
        ..Default::default()
    };
    let raft_config = Arc::new(raft_config.validate()?);

    // Create network factory
    let network = Arc::new(RaftNetworkImpl::new());

    // Create storage adaptor (converts RaftStorage to RaftLogStorage + RaftStateMachine)
    let (log_store, state_machine) = Adaptor::new(storage.clone());

    // Create Raft instance
    let raft = Raft::new(node_id, raft_config, network, log_store, state_machine).await?;

    // Bootstrap if requested and cluster is not already initialized
    if bootstrap {
        let metrics = raft.metrics().borrow().clone();
        if metrics.membership_config.membership().voter_ids().count() == 0 {
            info!(node_id = node_id, addr = %self_addr, "Bootstrapping new Raft cluster");

            let mut members = BTreeMap::new();
            members.insert(node_id, BasicNode::new(self_addr.clone()));

            match raft.initialize(members).await {
                Ok(_) => {
                    info!(node_id = node_id, "Raft cluster initialized successfully");
                }
                Err(e) => {
                    // If already initialized, that's fine
                    warn!(error = %e, "Raft initialization result (may be already initialized)");
                }
            }
        } else {
            info!(
                node_id = node_id,
                voters = metrics.membership_config.membership().voter_ids().count(),
                "Raft cluster already initialized"
            );
        }
    }

    Ok(raft)
}

/// Get the Raft storage for direct state access.
#[allow(dead_code)]
pub fn get_storage(db: sled::Db) -> Arc<SledRaftStorage> {
    Arc::new(SledRaftStorage::new(db))
}
