//! State storage implementation.
//!
//! Provides state management backed by sled for persistence.
//! Data is persisted immediately on write and cached in memory for fast reads.

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::sync::RwLock;
use tracing::{debug, error, info, warn};

use super::types::{AgentEntry, PlanEntry, PlanType, RaftNodeId, RunEntry, SnapshotData};

/// Tree names for different data types.
const TREE_AGENTS: &str = "agents";
const TREE_TOPOLOGIES: &str = "topologies";
const TREE_PLANS: &str = "plans";
const TREE_RUNS: &str = "runs";
const TREE_CONFIG: &str = "config";
const TREE_VERSIONS: &str = "versions";

/// State store for coordinator data.
pub struct StateStore {
    /// Sled database for persistence.
    db: sled::Db,

    /// In-memory cache for fast reads.
    state: RwLock<SnapshotData>,

    /// Plan version counters (also persisted).
    versions: RwLock<HashMap<PlanType, u64>>,
}

impl StateStore {
    /// Create a new state store and load existing data from disk.
    pub fn new(_node_id: RaftNodeId, db: sled::Db) -> Arc<Self> {
        let store = Arc::new(Self {
            db,
            state: RwLock::new(SnapshotData::default()),
            versions: RwLock::new(HashMap::new()),
        });

        // Load existing state from disk in background
        let store_clone = store.clone();
        tokio::spawn(async move {
            if let Err(e) = store_clone.load_from_disk().await {
                error!(error = %e, "Failed to load state from disk");
            }
        });

        store
    }

    /// Open or create a sled database.
    pub fn open_db(path: &str) -> Result<sled::Db, sled::Error> {
        info!(path = %path, "Opening sled database");
        sled::Config::new()
            .path(path)
            .cache_capacity(64 * 1024 * 1024) // 64 MB cache
            .flush_every_ms(Some(1000))
            .open()
    }

    /// Load all state from disk into memory cache.
    async fn load_from_disk(&self) -> Result<(), String> {
        info!("Loading state from disk");

        // Load agents
        let agents_tree = self
            .db
            .open_tree(TREE_AGENTS)
            .map_err(|e| format!("Failed to open agents tree: {}", e))?;
        let mut state = self.state.write().await;
        for item in agents_tree.iter() {
            match item {
                Ok((key, value)) => {
                    if let Ok(entry) = serde_json::from_slice::<AgentEntry>(&value) {
                        let node_id = String::from_utf8_lossy(&key).to_string();
                        state.agents.insert(node_id, entry);
                    }
                }
                Err(e) => warn!(error = %e, "Error reading agent entry"),
            }
        }
        info!(count = state.agents.len(), "Loaded agents");

        // Load topologies
        let topo_tree = self
            .db
            .open_tree(TREE_TOPOLOGIES)
            .map_err(|e| format!("Failed to open topologies tree: {}", e))?;
        for item in topo_tree.iter() {
            match item {
                Ok((key, value)) => {
                    let node_id = String::from_utf8_lossy(&key).to_string();
                    state.topologies.insert(node_id, value.to_vec());
                }
                Err(e) => warn!(error = %e, "Error reading topology entry"),
            }
        }
        info!(count = state.topologies.len(), "Loaded topologies");

        // Load plans
        let plans_tree = self
            .db
            .open_tree(TREE_PLANS)
            .map_err(|e| format!("Failed to open plans tree: {}", e))?;
        for item in plans_tree.iter() {
            match item {
                Ok((key, value)) => {
                    if let Ok(entry) = serde_json::from_slice::<PlanEntry>(&value) {
                        let plan_key = String::from_utf8_lossy(&key).to_string();
                        state.plans.insert(plan_key, entry);
                    }
                }
                Err(e) => warn!(error = %e, "Error reading plan entry"),
            }
        }
        info!(count = state.plans.len(), "Loaded plans");

        // Load runs
        let runs_tree = self
            .db
            .open_tree(TREE_RUNS)
            .map_err(|e| format!("Failed to open runs tree: {}", e))?;
        for item in runs_tree.iter() {
            match item {
                Ok((key, value)) => {
                    if let Ok(entry) = serde_json::from_slice::<RunEntry>(&value) {
                        let run_id = String::from_utf8_lossy(&key).to_string();
                        state.runs.insert(run_id, entry);
                    }
                }
                Err(e) => warn!(error = %e, "Error reading run entry"),
            }
        }
        info!(count = state.runs.len(), "Loaded runs");

        // Load config
        let config_tree = self
            .db
            .open_tree(TREE_CONFIG)
            .map_err(|e| format!("Failed to open config tree: {}", e))?;
        for item in config_tree.iter() {
            match item {
                Ok((key, value)) => {
                    let config_key = String::from_utf8_lossy(&key).to_string();
                    state.config.insert(config_key, value.to_vec());
                }
                Err(e) => warn!(error = %e, "Error reading config entry"),
            }
        }
        info!(count = state.config.len(), "Loaded config");
        drop(state);

        // Load versions
        let versions_tree = self
            .db
            .open_tree(TREE_VERSIONS)
            .map_err(|e| format!("Failed to open versions tree: {}", e))?;
        let mut versions = self.versions.write().await;
        for item in versions_tree.iter() {
            match item {
                Ok((key, value)) => {
                    let key_str = String::from_utf8_lossy(&key);
                    if let (Some(plan_type), Ok(version)) = (
                        parse_plan_type(&key_str),
                        std::str::from_utf8(&value).map(|s| s.parse::<u64>().unwrap_or(0)),
                    ) {
                        versions.insert(plan_type, version);
                    }
                }
                Err(e) => warn!(error = %e, "Error reading version entry"),
            }
        }
        info!(count = versions.len(), "Loaded versions");

        info!("State loaded from disk successfully");
        Ok(())
    }

    /// Persist data to a sled tree.
    fn persist(&self, tree_name: &str, key: &str, value: &[u8]) {
        match self.db.open_tree(tree_name) {
            Ok(tree) => {
                if let Err(e) = tree.insert(key.as_bytes(), value) {
                    error!(tree = %tree_name, key = %key, error = %e, "Failed to persist data");
                }
            }
            Err(e) => {
                error!(tree = %tree_name, error = %e, "Failed to open tree");
            }
        }
    }

    /// Delete data from a sled tree.
    fn delete(&self, tree_name: &str, key: &str) {
        match self.db.open_tree(tree_name) {
            Ok(tree) => {
                if let Err(e) = tree.remove(key.as_bytes()) {
                    error!(tree = %tree_name, key = %key, error = %e, "Failed to delete data");
                }
            }
            Err(e) => {
                error!(tree = %tree_name, error = %e, "Failed to open tree");
            }
        }
    }

    /// Get current timestamp.
    fn now() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64
    }

    // === Topology Operations ===

    /// Store a topology snapshot.
    pub async fn store_topology(&self, node_id: &str, data: Vec<u8>) {
        // Persist to disk first
        self.persist(TREE_TOPOLOGIES, node_id, &data);

        // Then update in-memory cache
        let mut state = self.state.write().await;
        state.topologies.insert(node_id.to_string(), data);
        debug!(node_id = %node_id, "Topology stored and persisted");
    }

    /// Get a topology snapshot.
    #[allow(dead_code)]
    pub async fn get_topology(&self, node_id: &str) -> Option<Vec<u8>> {
        let state = self.state.read().await;
        state.topologies.get(node_id).cloned()
    }

    /// Get all topology snapshots.
    pub async fn get_all_topologies(&self) -> HashMap<String, Vec<u8>> {
        let state = self.state.read().await;
        state.topologies.clone()
    }

    // === Plan Operations ===

    /// Store a plan.
    pub async fn store_plan(&self, plan_type: PlanType, plan_id: String, data: Vec<u8>) -> u64 {
        let mut versions = self.versions.write().await;
        let version = versions.entry(plan_type).or_insert(0);
        *version += 1;
        let new_version = *version;

        // Persist version
        self.persist(
            TREE_VERSIONS,
            &plan_type.to_string(),
            new_version.to_string().as_bytes(),
        );
        drop(versions);

        let entry = PlanEntry {
            plan_type,
            plan_id,
            data,
            version: new_version,
            created_at: Self::now(),
        };

        // Persist plan entry
        let key = format!("{}:current", plan_type);
        if let Ok(serialized) = serde_json::to_vec(&entry) {
            self.persist(TREE_PLANS, &key, &serialized);
        }

        let mut state = self.state.write().await;
        state.plans.insert(key, entry);

        debug!(plan_type = %plan_type, version = new_version, "Plan stored and persisted");
        new_version
    }

    /// Get a plan by type.
    pub async fn get_plan(&self, plan_type: PlanType) -> Option<PlanEntry> {
        let state = self.state.read().await;
        let key = format!("{}:current", plan_type);
        state.plans.get(&key).cloned()
    }

    /// Get plan version.
    pub async fn get_plan_version(&self, plan_type: PlanType) -> u64 {
        let versions = self.versions.read().await;
        versions.get(&plan_type).copied().unwrap_or(0)
    }

    /// Get all plan versions.
    pub async fn get_all_plan_versions(&self) -> HashMap<PlanType, u64> {
        let versions = self.versions.read().await;
        versions.clone()
    }

    // === Agent Operations ===

    /// Register an agent.
    pub async fn register_agent(&self, node_id: String, hostname: String, gpu_count: u32) {
        let now = Self::now();
        let entry = AgentEntry {
            node_id: node_id.clone(),
            hostname: hostname.clone(),
            gpu_count,
            registered_at: now,
            last_heartbeat: now,
        };

        // Persist agent entry
        if let Ok(serialized) = serde_json::to_vec(&entry) {
            self.persist(TREE_AGENTS, &node_id, &serialized);
        }

        let mut state = self.state.write().await;
        state.agents.insert(node_id.clone(), entry);
        info!(node_id = %node_id, hostname = %hostname, gpu_count = gpu_count, "Agent registered and persisted");
    }

    /// Update agent heartbeat.
    pub async fn update_heartbeat(&self, node_id: &str) {
        let mut state = self.state.write().await;
        if let Some(agent) = state.agents.get_mut(node_id) {
            agent.last_heartbeat = Self::now();
            // Persist updated agent
            if let Ok(serialized) = serde_json::to_vec(agent) {
                drop(state); // Release lock before I/O
                self.persist(TREE_AGENTS, node_id, &serialized);
            }
        }
    }

    /// Deregister an agent.
    pub async fn deregister_agent(&self, node_id: &str) {
        // Delete from disk
        self.delete(TREE_AGENTS, node_id);
        self.delete(TREE_TOPOLOGIES, node_id);

        // Remove from in-memory cache
        let mut state = self.state.write().await;
        state.agents.remove(node_id);
        state.topologies.remove(node_id);
        info!(node_id = %node_id, "Agent deregistered and removed from disk");
    }

    /// Get an agent by node ID.
    pub async fn get_agent(&self, node_id: &str) -> Option<AgentEntry> {
        let state = self.state.read().await;
        state.agents.get(node_id).cloned()
    }

    /// Get all agents.
    pub async fn get_all_agents(&self) -> Vec<AgentEntry> {
        let state = self.state.read().await;
        state.agents.values().cloned().collect()
    }

    /// Get agent count.
    pub async fn agent_count(&self) -> usize {
        let state = self.state.read().await;
        state.agents.len()
    }

    // === Run Operations ===

    /// Start a training run.
    pub async fn start_run(&self, run_id: String, model_id: String, nodes: Vec<String>) {
        let entry = RunEntry {
            run_id: run_id.clone(),
            model_id: model_id.clone(),
            nodes,
            started_at: Self::now(),
            ended_at: None,
        };

        // Persist run entry
        if let Ok(serialized) = serde_json::to_vec(&entry) {
            self.persist(TREE_RUNS, &run_id, &serialized);
        }

        let mut state = self.state.write().await;
        state.runs.insert(run_id.clone(), entry);
        info!(run_id = %run_id, model_id = %model_id, "Run started and persisted");
    }

    /// End a training run.
    pub async fn end_run(&self, run_id: &str) {
        let mut state = self.state.write().await;
        if let Some(run) = state.runs.get_mut(run_id) {
            run.ended_at = Some(Self::now());
            // Persist updated run
            if let Ok(serialized) = serde_json::to_vec(run) {
                drop(state); // Release lock before I/O
                self.persist(TREE_RUNS, run_id, &serialized);
                info!(run_id = %run_id, "Run ended and persisted");
                return;
            }
        }
        info!(run_id = %run_id, "Run ended");
    }

    /// Get a run by ID.
    pub async fn get_run(&self, run_id: &str) -> Option<RunEntry> {
        let state = self.state.read().await;
        state.runs.get(run_id).cloned()
    }

    /// Get all active runs.
    pub async fn get_active_runs(&self) -> Vec<RunEntry> {
        let state = self.state.read().await;
        state
            .runs
            .values()
            .filter(|r| r.ended_at.is_none())
            .cloned()
            .collect()
    }

    // === Config Operations ===

    /// Store a config value.
    pub async fn store_config(&self, key: String, value: Vec<u8>) {
        // Persist to disk
        self.persist(TREE_CONFIG, &key, &value);

        let mut state = self.state.write().await;
        state.config.insert(key, value);
    }

    /// Get a config value.
    pub async fn get_config(&self, key: &str) -> Option<Vec<u8>> {
        let state = self.state.read().await;
        state.config.get(key).cloned()
    }

    // === Snapshot Operations ===

    /// Get full state snapshot.
    pub async fn get_snapshot(&self) -> SnapshotData {
        self.state.read().await.clone()
    }
}

/// Parse plan type from string.
fn parse_plan_type(s: &str) -> Option<PlanType> {
    match s.to_lowercase().as_str() {
        "tac" => Some(PlanType::Tac),
        "ago" => Some(PlanType::Ago),
        "fp8" => Some(PlanType::Fp8),
        _ => None,
    }
}
