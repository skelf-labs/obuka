//! Raft storage implementation using sled.
//!
//! Implements the openraft RaftStorage trait for persistent consensus.
//! Uses the Adaptor pattern to convert RaftStorage to RaftLogStorage + RaftStateMachine.

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::io::Cursor;
use std::ops::RangeBounds;
use std::sync::Arc;

use openraft::storage::{LogState, RaftLogReader, RaftSnapshotBuilder, RaftStorage, Snapshot};
use openraft::{
    BasicNode, Entry, EntryPayload, LogId, OptionalSend, SnapshotMeta, StorageError,
    StorageIOError, StoredMembership, Vote,
};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use tracing::{debug, info};

use std::collections::BTreeSet;

use super::types::{
    AgentEntry, CoordinatorRequest, CoordinatorResponse, RaftNodeId, RunEntry, SnapshotData,
    TypeConfig,
};

/// Tree names for Raft storage.
const TREE_RAFT_LOG: &str = "raft_log";
const TREE_RAFT_VOTE: &str = "raft_vote";
const TREE_RAFT_STATE: &str = "raft_state";
const TREE_RAFT_SNAPSHOT: &str = "raft_snapshot";

/// Key for storing the current vote.
const KEY_VOTE: &str = "current_vote";
/// Key for storing last applied log.
const KEY_LAST_APPLIED: &str = "last_applied";
/// Key for storing membership.
const KEY_MEMBERSHIP: &str = "membership";
/// Key for storing snapshot meta.
const KEY_SNAPSHOT_META: &str = "snapshot_meta";
/// Key for storing snapshot data.
const KEY_SNAPSHOT_DATA: &str = "snapshot_data";
/// Key for storing last purged log ID.
const KEY_LAST_PURGED: &str = "last_purged";

/// Stored log entry with metadata (for JSON serialization).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredEntry {
    log_id: StoredLogId,
    payload: StoredPayload,
}

/// Stored log ID (for JSON serialization).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredLogId {
    leader_id: u64,
    index: u64,
}

impl From<LogId<RaftNodeId>> for StoredLogId {
    fn from(log_id: LogId<RaftNodeId>) -> Self {
        Self {
            leader_id: log_id.leader_id.node_id,
            index: log_id.index,
        }
    }
}

impl From<StoredLogId> for LogId<RaftNodeId> {
    fn from(stored: StoredLogId) -> Self {
        LogId::new(
            openraft::CommittedLeaderId::new(stored.leader_id, stored.leader_id),
            stored.index,
        )
    }
}

/// Stored payload type.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum StoredPayload {
    Blank,
    Normal(CoordinatorRequest),
    Membership(StoredMembershipData),
}

/// Stored membership data.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredMembershipData {
    log_id: Option<StoredLogId>,
    /// Each config is a set of node IDs.
    configs: Vec<BTreeSet<RaftNodeId>>,
    /// Node address mapping.
    nodes: BTreeMap<RaftNodeId, String>,
}

/// Sled-based Raft storage implementation.
///
/// This struct implements `RaftStorage` which combines log storage, state machine,
/// and snapshot functionality. Use `Adaptor::new(store)` to get separate
/// `RaftLogStorage` and `RaftStateMachine` instances for `Raft::new()`.
pub struct SledRaftStorage {
    /// Sled database.
    db: sled::Db,
    /// In-memory log cache for fast reads.
    log_cache: RwLock<BTreeMap<u64, Entry<TypeConfig>>>,
    /// Current vote.
    vote: RwLock<Option<Vote<RaftNodeId>>>,
    /// Last purged log ID.
    last_purged: RwLock<Option<LogId<RaftNodeId>>>,
    /// Current state machine data.
    state: RwLock<SnapshotData>,
    /// Last applied log ID.
    last_applied: RwLock<Option<LogId<RaftNodeId>>>,
    /// Last membership.
    last_membership: RwLock<StoredMembership<RaftNodeId, BasicNode>>,
}

impl SledRaftStorage {
    /// Create a new Raft storage with the given sled database.
    pub fn new(db: sled::Db) -> Self {
        Self {
            db,
            log_cache: RwLock::new(BTreeMap::new()),
            vote: RwLock::new(None),
            last_purged: RwLock::new(None),
            state: RwLock::new(SnapshotData::default()),
            last_applied: RwLock::new(None),
            last_membership: RwLock::new(StoredMembership::default()),
        }
    }

    /// Open or create storage at the given path.
    pub fn open(path: &str) -> Result<Self, sled::Error> {
        let db = sled::open(path)?;
        Ok(Self::new(db))
    }

    /// Load persisted state from disk.
    // `StorageError` is openraft's storage error type, used by every storage method.
    #[allow(clippy::result_large_err)]
    pub async fn load(&self) -> Result<(), StorageError<RaftNodeId>> {
        // Load vote
        let vote_tree = self
            .db
            .open_tree(TREE_RAFT_VOTE)
            .map_err(|e| StorageIOError::read(&e))?;

        if let Some(vote_bytes) = vote_tree
            .get(KEY_VOTE)
            .map_err(|e| StorageIOError::read(&e))?
        {
            if let Ok(vote) = serde_json::from_slice::<Vote<RaftNodeId>>(&vote_bytes) {
                *self.vote.write().await = Some(vote);
                debug!("Loaded vote from disk");
            }
        }

        // Load last purged
        if let Some(purged_bytes) = vote_tree
            .get(KEY_LAST_PURGED)
            .map_err(|e| StorageIOError::read(&e))?
        {
            if let Ok(stored) = serde_json::from_slice::<StoredLogId>(&purged_bytes) {
                *self.last_purged.write().await = Some(stored.into());
                debug!("Loaded last purged log ID");
            }
        }

        // Load log entries
        let log_tree = self
            .db
            .open_tree(TREE_RAFT_LOG)
            .map_err(|e| StorageIOError::read(&e))?;

        let mut cache = self.log_cache.write().await;
        for (key, value) in log_tree.iter().flatten() {
            if let (Ok(index), Ok(stored)) = (
                String::from_utf8_lossy(&key).parse::<u64>(),
                serde_json::from_slice::<StoredEntry>(&value),
            ) {
                let entry = self.stored_to_entry(stored);
                cache.insert(index, entry);
            }
        }
        info!(count = cache.len(), "Loaded Raft log entries");

        // Load state machine state
        let state_tree = self
            .db
            .open_tree(TREE_RAFT_STATE)
            .map_err(|e| StorageIOError::read(&e))?;

        if let Some(state_bytes) = state_tree
            .get("state")
            .map_err(|e| StorageIOError::read(&e))?
        {
            if let Ok(state) = serde_json::from_slice::<SnapshotData>(&state_bytes) {
                *self.state.write().await = state;
                debug!("Loaded state machine state");
            }
        }

        if let Some(applied_bytes) = state_tree
            .get(KEY_LAST_APPLIED)
            .map_err(|e| StorageIOError::read(&e))?
        {
            if let Ok(stored) = serde_json::from_slice::<StoredLogId>(&applied_bytes) {
                *self.last_applied.write().await = Some(stored.into());
                debug!("Loaded last applied log ID");
            }
        }

        if let Some(membership_bytes) = state_tree
            .get(KEY_MEMBERSHIP)
            .map_err(|e| StorageIOError::read(&e))?
        {
            if let Ok(stored) = serde_json::from_slice::<StoredMembershipData>(&membership_bytes) {
                let membership = self.stored_to_membership(stored);
                *self.last_membership.write().await = membership;
                debug!("Loaded membership");
            }
        }

        Ok(())
    }

    /// Convert stored entry to openraft entry.
    fn stored_to_entry(&self, stored: StoredEntry) -> Entry<TypeConfig> {
        let log_id: LogId<RaftNodeId> = stored.log_id.into();
        let payload = match stored.payload {
            StoredPayload::Blank => EntryPayload::Blank,
            StoredPayload::Normal(req) => EntryPayload::Normal(req),
            StoredPayload::Membership(m) => {
                // Build node map from stored nodes
                let nodes: BTreeMap<RaftNodeId, BasicNode> = m
                    .nodes
                    .into_iter()
                    .map(|(id, addr)| (id, BasicNode::new(addr)))
                    .collect();
                let membership = openraft::Membership::new(m.configs, nodes);
                EntryPayload::Membership(membership)
            }
        };
        Entry { log_id, payload }
    }

    /// Convert openraft entry to stored entry.
    fn entry_to_stored(&self, entry: &Entry<TypeConfig>) -> StoredEntry {
        let payload = match &entry.payload {
            EntryPayload::Blank => StoredPayload::Blank,
            EntryPayload::Normal(req) => StoredPayload::Normal(req.clone()),
            EntryPayload::Membership(m) => {
                // Get joint config as Vec<BTreeSet<NodeId>>
                let configs: Vec<BTreeSet<RaftNodeId>> = m.get_joint_config().to_vec();
                // Get node addresses
                let nodes: BTreeMap<RaftNodeId, String> = m
                    .nodes()
                    .map(|(id, node)| (*id, node.addr.clone()))
                    .collect();
                StoredPayload::Membership(StoredMembershipData {
                    log_id: None,
                    configs,
                    nodes,
                })
            }
        };
        StoredEntry {
            log_id: entry.log_id.into(),
            payload,
        }
    }

    /// Convert stored membership to openraft membership.
    fn stored_to_membership(
        &self,
        stored: StoredMembershipData,
    ) -> StoredMembership<RaftNodeId, BasicNode> {
        let log_id = stored.log_id.map(|l| l.into());
        let nodes: BTreeMap<RaftNodeId, BasicNode> = stored
            .nodes
            .into_iter()
            .map(|(id, addr)| (id, BasicNode::new(addr)))
            .collect();
        let membership = openraft::Membership::new(stored.configs, nodes);
        StoredMembership::new(log_id, membership)
    }

    /// Persist a log entry.
    #[allow(clippy::result_large_err)]
    fn persist_entry(&self, entry: &Entry<TypeConfig>) -> Result<(), StorageError<RaftNodeId>> {
        let log_tree = self
            .db
            .open_tree(TREE_RAFT_LOG)
            .map_err(|e| StorageIOError::write(&e))?;

        let stored = self.entry_to_stored(entry);
        let key = format!("{:020}", entry.log_id.index);
        let value = serde_json::to_vec(&stored).map_err(|e| StorageIOError::write(&e))?;

        log_tree
            .insert(key.as_bytes(), value)
            .map_err(|e| StorageIOError::write(&e))?;

        Ok(())
    }

    /// Apply a request to the state machine.
    async fn apply_request(&self, request: CoordinatorRequest) -> CoordinatorResponse {
        let mut state = self.state.write().await;

        match request {
            CoordinatorRequest::SubmitTopology { node_id, topology } => {
                let data = serde_json::to_vec(&topology).unwrap_or_default();
                state.topologies.insert(node_id, data);
                CoordinatorResponse::Success
            }
            CoordinatorRequest::TriggerReplan => CoordinatorResponse::Success,
            CoordinatorRequest::RegisterAgent {
                node_id,
                hostname,
                gpu_count,
            } => {
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis() as u64;

                state.agents.insert(
                    node_id.clone(),
                    AgentEntry {
                        node_id,
                        hostname,
                        gpu_count,
                        registered_at: now,
                        last_heartbeat: now,
                    },
                );
                CoordinatorResponse::Success
            }
            CoordinatorRequest::DeregisterAgent { node_id } => {
                state.agents.remove(&node_id);
                state.topologies.remove(&node_id);
                CoordinatorResponse::Success
            }
            CoordinatorRequest::StartRun {
                run_id,
                model_id,
                nodes,
            } => {
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis() as u64;

                state.runs.insert(
                    run_id.clone(),
                    RunEntry {
                        run_id,
                        model_id,
                        nodes,
                        started_at: now,
                        ended_at: None,
                    },
                );
                CoordinatorResponse::Success
            }
            CoordinatorRequest::EndRun { run_id } => {
                if let Some(run) = state.runs.get_mut(&run_id) {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_millis() as u64;
                    run.ended_at = Some(now);
                }
                CoordinatorResponse::Success
            }
            CoordinatorRequest::StoreConfig { key, value } => {
                state.config.insert(key, value);
                CoordinatorResponse::Success
            }
        }
    }

    /// Get current state machine data.
    pub async fn get_state(&self) -> SnapshotData {
        self.state.read().await.clone()
    }
}

// Implement RaftLogReader for Arc<SledRaftStorage>
impl RaftLogReader<TypeConfig> for Arc<SledRaftStorage> {
    async fn try_get_log_entries<RB: RangeBounds<u64> + Clone + Debug + OptionalSend>(
        &mut self,
        range: RB,
    ) -> Result<Vec<Entry<TypeConfig>>, StorageError<RaftNodeId>> {
        let cache = self.log_cache.read().await;
        let entries: Vec<_> = cache.range(range).map(|(_, e)| e.clone()).collect();
        Ok(entries)
    }
}

// Implement RaftSnapshotBuilder for Arc<SledRaftStorage>
impl RaftSnapshotBuilder<TypeConfig> for Arc<SledRaftStorage> {
    async fn build_snapshot(&mut self) -> Result<Snapshot<TypeConfig>, StorageError<RaftNodeId>> {
        let state = self.state.read().await;
        let last_applied = self.last_applied.read().await;
        let last_membership = self.last_membership.read().await;

        let snapshot_data = serde_json::to_vec(&*state).map_err(|e| StorageIOError::write(&e))?;

        let snapshot_id = format!(
            "snapshot-{}",
            last_applied.as_ref().map(|l| l.index).unwrap_or(0)
        );

        let meta = SnapshotMeta {
            last_log_id: *last_applied,
            last_membership: last_membership.clone(),
            snapshot_id,
        };

        Ok(Snapshot {
            meta,
            snapshot: Box::new(Cursor::new(snapshot_data)),
        })
    }
}

// Implement RaftStorage for Arc<SledRaftStorage>
impl RaftStorage<TypeConfig> for Arc<SledRaftStorage> {
    type LogReader = Self;
    type SnapshotBuilder = Self;

    async fn save_vote(&mut self, vote: &Vote<RaftNodeId>) -> Result<(), StorageError<RaftNodeId>> {
        // Persist to disk
        let vote_tree = self
            .db
            .open_tree(TREE_RAFT_VOTE)
            .map_err(|e| StorageIOError::write(&e))?;

        let value = serde_json::to_vec(vote).map_err(|e| StorageIOError::write(&e))?;

        vote_tree
            .insert(KEY_VOTE, value)
            .map_err(|e| StorageIOError::write(&e))?;

        vote_tree.flush().map_err(|e| StorageIOError::write(&e))?;

        // Update in-memory
        *self.vote.write().await = Some(*vote);

        debug!(vote = ?vote, "Saved vote");
        Ok(())
    }

    async fn read_vote(&mut self) -> Result<Option<Vote<RaftNodeId>>, StorageError<RaftNodeId>> {
        Ok(*self.vote.read().await)
    }

    async fn get_log_state(&mut self) -> Result<LogState<TypeConfig>, StorageError<RaftNodeId>> {
        let cache = self.log_cache.read().await;
        let last_purged = *self.last_purged.read().await;
        let last_log_id = cache.iter().next_back().map(|(_, e)| e.log_id);

        Ok(LogState {
            last_purged_log_id: last_purged,
            last_log_id,
        })
    }

    async fn get_log_reader(&mut self) -> Self::LogReader {
        self.clone()
    }

    async fn append_to_log<I>(&mut self, entries: I) -> Result<(), StorageError<RaftNodeId>>
    where
        I: IntoIterator<Item = Entry<TypeConfig>> + OptionalSend,
    {
        let mut cache = self.log_cache.write().await;

        for entry in entries {
            self.persist_entry(&entry)?;
            cache.insert(entry.log_id.index, entry);
        }

        // Flush to disk
        let log_tree = self
            .db
            .open_tree(TREE_RAFT_LOG)
            .map_err(|e| StorageIOError::write(&e))?;
        log_tree.flush().map_err(|e| StorageIOError::write(&e))?;

        Ok(())
    }

    async fn delete_conflict_logs_since(
        &mut self,
        log_id: LogId<RaftNodeId>,
    ) -> Result<(), StorageError<RaftNodeId>> {
        let mut cache = self.log_cache.write().await;

        // Remove from cache
        let to_remove: Vec<_> = cache.range(log_id.index..).map(|(k, _)| *k).collect();
        for k in to_remove {
            cache.remove(&k);
        }

        // Remove from disk
        let log_tree = self
            .db
            .open_tree(TREE_RAFT_LOG)
            .map_err(|e| StorageIOError::write(&e))?;

        for k in log_id.index.. {
            let key = format!("{:020}", k);
            if log_tree
                .remove(key.as_bytes())
                .map_err(|e| StorageIOError::write(&e))?
                .is_none()
            {
                break;
            }
        }

        debug!(from = log_id.index, "Deleted conflict logs");
        Ok(())
    }

    async fn purge_logs_upto(
        &mut self,
        log_id: LogId<RaftNodeId>,
    ) -> Result<(), StorageError<RaftNodeId>> {
        let mut cache = self.log_cache.write().await;

        // Remove from cache
        let to_remove: Vec<_> = cache.range(..=log_id.index).map(|(k, _)| *k).collect();
        for k in to_remove {
            cache.remove(&k);
        }

        // Remove from disk
        let log_tree = self
            .db
            .open_tree(TREE_RAFT_LOG)
            .map_err(|e| StorageIOError::write(&e))?;

        for k in 0..=log_id.index {
            let key = format!("{:020}", k);
            let _ = log_tree.remove(key.as_bytes());
        }

        // Save last purged
        let vote_tree = self
            .db
            .open_tree(TREE_RAFT_VOTE)
            .map_err(|e| StorageIOError::write(&e))?;
        let stored: StoredLogId = log_id.into();
        let bytes = serde_json::to_vec(&stored).map_err(|e| StorageIOError::write(&e))?;
        vote_tree
            .insert(KEY_LAST_PURGED, bytes)
            .map_err(|e| StorageIOError::write(&e))?;

        *self.last_purged.write().await = Some(log_id);

        debug!(through = log_id.index, "Purged logs");
        Ok(())
    }

    async fn last_applied_state(
        &mut self,
    ) -> Result<
        (
            Option<LogId<RaftNodeId>>,
            StoredMembership<RaftNodeId, BasicNode>,
        ),
        StorageError<RaftNodeId>,
    > {
        let last_applied = *self.last_applied.read().await;
        let membership = self.last_membership.read().await.clone();
        Ok((last_applied, membership))
    }

    async fn apply_to_state_machine(
        &mut self,
        entries: &[Entry<TypeConfig>],
    ) -> Result<Vec<CoordinatorResponse>, StorageError<RaftNodeId>> {
        let mut responses = Vec::new();

        for entry in entries {
            *self.last_applied.write().await = Some(entry.log_id);

            let response = match &entry.payload {
                EntryPayload::Blank => CoordinatorResponse::Success,
                EntryPayload::Normal(request) => self.apply_request(request.clone()).await,
                EntryPayload::Membership(membership) => {
                    *self.last_membership.write().await =
                        StoredMembership::new(Some(entry.log_id), membership.clone());
                    CoordinatorResponse::Success
                }
            };

            responses.push(response);
        }

        // Persist state
        let state_tree = self
            .db
            .open_tree(TREE_RAFT_STATE)
            .map_err(|e| StorageIOError::write(&e))?;

        let state = self.state.read().await;
        let state_bytes = serde_json::to_vec(&*state).map_err(|e| StorageIOError::write(&e))?;
        state_tree
            .insert("state", state_bytes)
            .map_err(|e| StorageIOError::write(&e))?;

        if let Some(last) = *self.last_applied.read().await {
            let stored: StoredLogId = last.into();
            let last_bytes = serde_json::to_vec(&stored).map_err(|e| StorageIOError::write(&e))?;
            state_tree
                .insert(KEY_LAST_APPLIED, last_bytes)
                .map_err(|e| StorageIOError::write(&e))?;
        }

        Ok(responses)
    }

    async fn get_snapshot_builder(&mut self) -> Self::SnapshotBuilder {
        self.clone()
    }

    async fn begin_receiving_snapshot(
        &mut self,
    ) -> Result<Box<Cursor<Vec<u8>>>, StorageError<RaftNodeId>> {
        Ok(Box::new(Cursor::new(Vec::new())))
    }

    async fn install_snapshot(
        &mut self,
        meta: &SnapshotMeta<RaftNodeId, BasicNode>,
        snapshot: Box<Cursor<Vec<u8>>>,
    ) -> Result<(), StorageError<RaftNodeId>> {
        let data = snapshot.into_inner();

        // Parse snapshot data
        let new_state: SnapshotData =
            serde_json::from_slice(&data).map_err(|e| StorageIOError::read(&e))?;

        // Update state
        *self.state.write().await = new_state;
        *self.last_applied.write().await = meta.last_log_id;
        *self.last_membership.write().await = meta.last_membership.clone();

        // Persist snapshot
        let snapshot_tree = self
            .db
            .open_tree(TREE_RAFT_SNAPSHOT)
            .map_err(|e| StorageIOError::write(&e))?;

        let meta_bytes = serde_json::to_vec(meta).map_err(|e| StorageIOError::write(&e))?;
        snapshot_tree
            .insert(KEY_SNAPSHOT_META, meta_bytes)
            .map_err(|e| StorageIOError::write(&e))?;
        snapshot_tree
            .insert(KEY_SNAPSHOT_DATA, data)
            .map_err(|e| StorageIOError::write(&e))?;

        info!(snapshot_id = %meta.snapshot_id, "Installed snapshot");
        Ok(())
    }

    async fn get_current_snapshot(
        &mut self,
    ) -> Result<Option<Snapshot<TypeConfig>>, StorageError<RaftNodeId>> {
        let snapshot_tree = self
            .db
            .open_tree(TREE_RAFT_SNAPSHOT)
            .map_err(|e| StorageIOError::read(&e))?;

        let meta_bytes = match snapshot_tree
            .get(KEY_SNAPSHOT_META)
            .map_err(|e| StorageIOError::read(&e))?
        {
            Some(b) => b,
            None => return Ok(None),
        };

        let data_bytes = match snapshot_tree
            .get(KEY_SNAPSHOT_DATA)
            .map_err(|e| StorageIOError::read(&e))?
        {
            Some(b) => b,
            None => return Ok(None),
        };

        let meta: SnapshotMeta<RaftNodeId, BasicNode> =
            serde_json::from_slice(&meta_bytes).map_err(|e| StorageIOError::read(&e))?;

        Ok(Some(Snapshot {
            meta,
            snapshot: Box::new(Cursor::new(data_bytes.to_vec())),
        }))
    }
}
