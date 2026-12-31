//! Coordinator state management.

use std::collections::HashMap;
use std::sync::Arc;
use tracing::{debug, info};

use gpu_aware_common::types::{NodeId, PlanType, TopologySnapshot, Version};
use gpu_aware_protocol::plans::{AgoPlan, Fp8Plan, TacPlan};

use crate::planner::{AgoPlanner, Fp8Planner, JointDecision, JointPlanner, TacPlanner};
use crate::raft::StateStore;
use crate::server::PlanVersions;

/// Coordinator state machine.
pub struct CoordinatorState {
    /// Persistent state store.
    store: Option<Arc<StateStore>>,

    /// Current state.
    state: State,

    /// Whether this node is the leader.
    is_leader: bool,

    /// Current leader ID.
    leader_id: Option<NodeId>,

    /// Connected agents.
    agents: HashMap<NodeId, AgentInfo>,

    /// Topology snapshots by node.
    topologies: HashMap<NodeId, TopologySnapshot>,

    /// Current TAC plan.
    tac_plan: Option<TacPlan>,
    tac_version: Version,

    /// Current AGO plan.
    ago_plan: Option<AgoPlan>,
    ago_version: Version,

    /// Current FP8 plan.
    fp8_plan: Option<Fp8Plan>,
    fp8_version: Version,

    /// Generated TAC plan (from planner).
    generated_tac: Option<crate::planner::tac::TacPlan>,

    /// Generated AGO plan (from planner).
    generated_ago: Option<crate::planner::ago::AgoPlan>,

    /// Generated FP8 plan (from planner).
    generated_fp8: Option<crate::planner::fp8::Fp8Plan>,

    /// Feature flags from the coordinator configuration.
    tac_enabled: bool,
    ago_enabled: bool,
    fp8_enabled: bool,

    /// TAC planner.
    tac_planner: TacPlanner,

    /// AGO planner.
    ago_planner: AgoPlanner,

    /// FP8 planner.
    fp8_planner: Fp8Planner,

    /// Cross-aware joint planner (co-designs TAC/AGO/FP8).
    joint_planner: JointPlanner,

    /// Whether joint planning is active (off = independent planners, for ablation).
    joint_enabled: bool,

    /// Most recent joint decision (for telemetry/inspection).
    last_joint_decision: Option<JointDecision>,
}

/// Agent connection info.
#[derive(Debug, Clone)]
pub struct AgentInfo {
    pub node_id: NodeId,
    pub hostname: String,
    pub connected_at: u64,
    pub last_heartbeat: u64,
    pub gpu_count: u32,
}

/// Coordinator state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    /// Standalone mode (single-node operation).
    Standalone,
}

impl CoordinatorState {
    /// Create new coordinator state with persistent store.
    pub fn with_store(node_id: NodeId, store: Arc<StateStore>) -> Self {
        Self {
            store: Some(store),
            state: State::Standalone,
            is_leader: true,
            leader_id: Some(node_id),
            agents: HashMap::new(),
            topologies: HashMap::new(),
            tac_plan: None,
            tac_version: 0,
            ago_plan: None,
            ago_version: 0,
            fp8_plan: None,
            fp8_version: 0,
            generated_tac: None,
            generated_ago: None,
            generated_fp8: None,
            tac_enabled: true,
            ago_enabled: true,
            fp8_enabled: true,
            tac_planner: TacPlanner::new(),
            ago_planner: AgoPlanner::new(),
            fp8_planner: Fp8Planner::new(),
            joint_planner: JointPlanner::default_model(),
            joint_enabled: true,
            last_joint_decision: None,
        }
    }

    /// Apply feature flags, clearing disabled plans without advancing their versions.
    pub fn set_feature_flags(&mut self, tac: bool, ago: bool, fp8: bool) {
        self.tac_enabled = tac;
        self.ago_enabled = ago;
        self.fp8_enabled = fp8;
        self.joint_planner.set_fp8(fp8);
        self.last_joint_decision = None;
        if !tac {
            self.tac_plan = None;
            self.generated_tac = None;
        }
        if !ago {
            self.ago_plan = None;
            self.generated_ago = None;
        }
        if !fp8 {
            self.fp8_plan = None;
            self.generated_fp8 = None;
        }
    }

    /// Whether a feature is enabled by coordinator configuration.
    pub fn feature_enabled(&self, plan_type: PlanType) -> bool {
        match plan_type {
            PlanType::Tac => self.tac_enabled,
            PlanType::Ago => self.ago_enabled,
            PlanType::Fp8 => self.fp8_enabled,
        }
    }

    /// Enable/disable cross-aware joint planning (used for ablation experiments).
    /// Wired into the messaging handler once the per-feature toggle lands.
    #[allow(dead_code)]
    pub fn set_joint_enabled(&mut self, enabled: bool) {
        self.joint_enabled = enabled;
    }

    /// Most recent joint-planner decision, if any.
    /// Exposed for telemetry/inspection (the dashboard reads this).
    #[allow(dead_code)]
    pub fn last_joint_decision(&self) -> Option<&JointDecision> {
        self.last_joint_decision.as_ref()
    }

    /// Load state from persistent store.
    pub async fn load_from_store(&mut self) -> Result<(), String> {
        let store = match &self.store {
            Some(s) => s.clone(),
            None => return Ok(()),
        };

        // Load agents from store
        let agents = store.get_all_agents().await;
        for agent in agents {
            self.agents.insert(
                agent.node_id.clone(),
                AgentInfo {
                    node_id: agent.node_id,
                    hostname: agent.hostname,
                    connected_at: agent.registered_at,
                    last_heartbeat: agent.last_heartbeat,
                    gpu_count: agent.gpu_count,
                },
            );
        }

        // Load topologies from store
        let topologies = store.get_all_topologies().await;
        for (node_id, data) in topologies {
            if let Ok(topo) = serde_json::from_slice(&data) {
                self.topologies.insert(node_id, topo);
            }
        }

        // Load plan versions
        let versions = store.get_all_plan_versions().await;
        if let Some(&v) = versions.get(&PlanType::Tac) {
            self.tac_version = v;
        }
        if let Some(&v) = versions.get(&PlanType::Ago) {
            self.ago_version = v;
        }
        if let Some(&v) = versions.get(&PlanType::Fp8) {
            self.fp8_version = v;
        }

        info!(
            agents = self.agents.len(),
            topologies = self.topologies.len(),
            "Loaded state from store"
        );

        Ok(())
    }

    /// Check if coordinator is ready to serve requests.
    pub fn is_ready(&self) -> bool {
        matches!(self.state, State::Standalone)
    }

    /// Check if this node is the leader.
    pub fn is_leader(&self) -> bool {
        self.is_leader
    }

    /// Get leader ID.
    #[allow(dead_code)]
    pub fn leader_id(&self) -> Option<&str> {
        self.leader_id.as_deref()
    }

    /// Get state name.
    #[allow(dead_code)]
    pub fn state_name(&self) -> &'static str {
        match self.state {
            State::Standalone => "standalone",
        }
    }

    /// Get connected agent count.
    pub fn agent_count(&self) -> usize {
        self.agents.len()
    }

    /// Get plan versions.
    pub fn plan_versions(&self) -> PlanVersions {
        PlanVersions {
            tac: self.tac_version,
            ago: self.ago_version,
            fp8: self.fp8_version,
        }
    }

    /// Submit topology snapshot.
    pub fn submit_topology(
        &mut self,
        node_id: NodeId,
        topology: TopologySnapshot,
    ) -> Result<Version, String> {
        info!(node_id = %node_id, gpus = topology.gpus.len(), "Received topology snapshot");

        // Persist to store if available
        if let Some(store) = &self.store {
            let store = store.clone();
            let node_id_clone = node_id.clone();
            if let Ok(data) = serde_json::to_vec(&topology) {
                tokio::spawn(async move {
                    store.store_topology(&node_id_clone, data).await;
                });
            }
        }

        self.topologies.insert(node_id.clone(), topology);

        // Disabled features must not advance their plan versions.
        if self.tac_enabled {
            self.tac_version += 1;
        }

        Ok(self.tac_version)
    }

    /// Get plan summaries.
    pub fn get_plan_summaries(&self) -> Vec<PlanSummary> {
        let mut summaries = Vec::new();

        if self.tac_plan.is_some() {
            summaries.push(PlanSummary {
                plan_type: "tac".to_string(),
                version: self.tac_version,
                active: true,
            });
        }

        if self.ago_plan.is_some() {
            summaries.push(PlanSummary {
                plan_type: "ago".to_string(),
                version: self.ago_version,
                active: true,
            });
        }

        if self.fp8_plan.is_some() {
            summaries.push(PlanSummary {
                plan_type: "fp8".to_string(),
                version: self.fp8_version,
                active: true,
            });
        }

        summaries
    }

    /// Get TAC plan.
    pub fn get_tac_plan(&self) -> Option<&TacPlan> {
        self.tac_plan.as_ref()
    }

    /// Get AGO plan.
    pub fn get_ago_plan(&self) -> Option<&AgoPlan> {
        self.ago_plan.as_ref()
    }

    /// Get FP8 plan.
    pub fn get_fp8_plan(&self) -> Option<&Fp8Plan> {
        self.fp8_plan.as_ref()
    }

    /// Trigger replan.
    pub fn trigger_replan(&mut self) -> Result<(), String> {
        if !self.is_leader {
            return Err("not leader".to_string());
        }

        info!(
            "Triggering replan with {} topologies",
            self.topologies.len()
        );

        // Generate TAC plan if we have topologies
        if self.tac_enabled && !self.topologies.is_empty() {
            self.tac_version += 1;
            match self
                .tac_planner
                .generate_plan(&self.topologies, self.tac_version)
            {
                Ok(plan) => {
                    info!(
                        plan_id = %plan.plan_id,
                        rings = plan.rings.len(),
                        ranks = plan.rank_assignment.len(),
                        "Generated TAC plan"
                    );
                    self.generated_tac = Some(plan);
                }
                Err(e) => {
                    debug!(error = %e, "Failed to generate TAC plan");
                }
            }
        }

        if self.ago_enabled {
            self.ago_version += 1;
            let world_size = self.topologies.values().map(|t| t.gpus.len() as u32).sum();
            let mut ago_plan = self
                .ago_planner
                .generate_plan(None, world_size, self.ago_version);

            // Only the AGO bucket is co-tuned against topology + FP8. The
            // modeled collective is not applied: TAC has no algorithm selector
            // and retains its independent rings/trees/hierarchical configuration.
            // Predicted speedup describes the model's full decision, not the
            // applied plans. With joint planning off, the independent bucket stands.
            if self.joint_enabled {
                if let Some(decision) = self.joint_planner.decide(&self.topologies) {
                    ago_plan.buckets.bucket_size_bytes = decision.bucket_bytes();
                    info!(
                        bucket_bytes = decision.bucket_bytes(),
                        collective = ?decision.collective,
                        predicted_speedup = decision.predicted_speedup,
                        "Joint planner co-tuned AGO bucket"
                    );
                    self.last_joint_decision = Some(decision);
                }
            }

            info!(
                plan_id = %ago_plan.plan_id,
                bucket_size = ago_plan.buckets.bucket_size_bytes,
                joint = self.joint_enabled,
                "Generated AGO plan"
            );
            self.generated_ago = Some(ago_plan);
        }

        if self.fp8_enabled {
            self.fp8_version += 1;
            let fp8_plan = self.fp8_planner.generate_plan(None, self.fp8_version);
            info!(
                plan_id = %fp8_plan.plan_id,
                format = ?fp8_plan.format_config.forward_format,
                "Generated FP8 plan"
            );
            self.generated_fp8 = Some(fp8_plan);
        }

        Ok(())
    }

    /// Get generated TAC plan.
    pub fn get_generated_tac(&self) -> Option<&crate::planner::tac::TacPlan> {
        self.generated_tac.as_ref()
    }

    /// Get generated AGO plan.
    pub fn get_generated_ago(&self) -> Option<&crate::planner::ago::AgoPlan> {
        self.generated_ago.as_ref()
    }

    /// Get generated FP8 plan.
    pub fn get_generated_fp8(&self) -> Option<&crate::planner::fp8::Fp8Plan> {
        self.generated_fp8.as_ref()
    }

    /// Get serialized TAC plan data.
    pub fn get_tac_plan_data(&self) -> Option<Vec<u8>> {
        self.generated_tac
            .as_ref()
            .and_then(|p| self.tac_planner.serialize_plan(p).ok())
    }

    /// Get serialized AGO plan data.
    pub fn get_ago_plan_data(&self) -> Option<Vec<u8>> {
        self.generated_ago
            .as_ref()
            .and_then(|p| self.ago_planner.serialize_plan(p).ok())
    }

    /// Get serialized FP8 plan data.
    pub fn get_fp8_plan_data(&self) -> Option<Vec<u8>> {
        self.generated_fp8
            .as_ref()
            .and_then(|p| self.fp8_planner.serialize_plan(p).ok())
    }

    /// Register an agent.
    pub fn register_agent(&mut self, info: AgentInfo) {
        info!(node_id = %info.node_id, hostname = %info.hostname, "Agent registered");

        // Persist to store if available
        if let Some(store) = &self.store {
            let store = store.clone();
            let node_id = info.node_id.clone();
            let hostname = info.hostname.clone();
            let gpu_count = info.gpu_count;
            tokio::spawn(async move {
                store.register_agent(node_id, hostname, gpu_count).await;
            });
        }

        self.agents.insert(info.node_id.clone(), info);
    }

    /// Remove an agent.
    #[allow(dead_code)]
    pub fn remove_agent(&mut self, node_id: &str) {
        info!(node_id = %node_id, "Agent removed");

        // Persist to store if available
        if let Some(store) = &self.store {
            let store = store.clone();
            let node_id = node_id.to_string();
            tokio::spawn(async move {
                store.deregister_agent(&node_id).await;
            });
        }

        self.agents.remove(node_id);
        self.topologies.remove(node_id);
    }

    /// List connected agents.
    pub fn list_agents(&self) -> Vec<AgentSummary> {
        self.agents
            .values()
            .map(|agent| AgentSummary {
                node_id: agent.node_id.clone(),
                hostname: agent.hostname.clone(),
                gpu_count: agent.gpu_count,
                connected_at: agent.connected_at,
                last_heartbeat: agent.last_heartbeat,
                has_topology: self.topologies.contains_key(&agent.node_id),
            })
            .collect()
    }
}

/// Plan summary for API responses.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PlanSummary {
    pub plan_type: String,
    pub version: Version,
    pub active: bool,
}

/// Agent summary for API responses.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AgentSummary {
    pub node_id: String,
    pub hostname: String,
    pub gpu_count: u32,
    pub connected_at: u64,
    pub last_heartbeat: u64,
    pub has_topology: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu_aware_common::types::{GpuInfo, GpuVendor};

    fn create_test_state() -> CoordinatorState {
        CoordinatorState {
            store: None,
            state: State::Standalone,
            is_leader: true,
            leader_id: Some("test-coord".to_string()),
            agents: HashMap::new(),
            topologies: HashMap::new(),
            tac_plan: None,
            tac_version: 0,
            ago_plan: None,
            ago_version: 0,
            fp8_plan: None,
            fp8_version: 0,
            generated_tac: None,
            generated_ago: None,
            generated_fp8: None,
            tac_enabled: true,
            ago_enabled: true,
            fp8_enabled: true,
            tac_planner: TacPlanner::new(),
            ago_planner: AgoPlanner::new(),
            fp8_planner: Fp8Planner::new(),
            joint_planner: JointPlanner::default_model(),
            joint_enabled: true,
            last_joint_decision: None,
        }
    }

    fn create_test_topology(node_id: &str) -> TopologySnapshot {
        TopologySnapshot {
            node_id: node_id.to_string(),
            gpus: vec![
                GpuInfo {
                    index: 0,
                    vendor: GpuVendor::Nvidia,
                    model: "A100".to_string(),
                    memory_bytes: 80_000_000_000,
                    pcie_bus_id: "0000:00:00.0".to_string(),
                    peer_connections: vec![1],
                },
                GpuInfo {
                    index: 1,
                    vendor: GpuVendor::Nvidia,
                    model: "A100".to_string(),
                    memory_bytes: 80_000_000_000,
                    pcie_bus_id: "0000:00:01.0".to_string(),
                    peer_connections: vec![0],
                },
            ],
            nics: vec![],
            numa_mapping: vec![0, 0],
            has_nvswitch: false,
            timestamp_ms: 1234567890,
            hash: [0u8; 32],
        }
    }

    fn node_with_gpus(node_id: &str, n: usize) -> TopologySnapshot {
        let gpus = (0..n)
            .map(|i| GpuInfo {
                index: i as u32,
                vendor: GpuVendor::Nvidia,
                model: "H100".to_string(),
                memory_bytes: 80_000_000_000,
                pcie_bus_id: format!("0000:{:02x}:00.0", i),
                peer_connections: (0..n as u32).filter(|&j| j != i as u32).collect(),
            })
            .collect();
        TopologySnapshot {
            node_id: node_id.to_string(),
            gpus,
            nics: vec![],
            numa_mapping: vec![0; n],
            has_nvswitch: true,
            timestamp_ms: 0,
            hash: [0u8; 32],
        }
    }

    /// End-to-end check of the cross-aware co-design path: submitting a
    /// multi-node topology and replanning must produce an AGO plan whose bucket
    /// size came from the joint planner, and disabling joint planning must
    /// change it back to the independent planner's output (the ablation knob).
    #[test]
    fn joint_planner_cotunes_ago_bucket() {
        let mut state = create_test_state(); // joint_enabled = true by default
        for i in 0..8 {
            let id = format!("node-{i}");
            state
                .submit_topology(id.clone(), node_with_gpus(&id, 8))
                .unwrap();
        }

        state.trigger_replan().unwrap();
        let joint_bucket = state.get_generated_ago().unwrap().buckets.bucket_size_bytes;
        let decision = state
            .last_joint_decision()
            .copied()
            .expect("joint decision recorded");
        assert_eq!(
            joint_bucket,
            decision.bucket_bytes(),
            "AGO bucket must come from the joint planner"
        );
        assert!(
            decision.predicted_speedup > 1.0,
            "joint plan should beat baseline"
        );

        // Ablation: turning joint planning off reverts to the independent bucket.
        state.set_joint_enabled(false);
        state.trigger_replan().unwrap();
        let indep_bucket = state.get_generated_ago().unwrap().buckets.bucket_size_bytes;
        assert_ne!(
            indep_bucket, joint_bucket,
            "disabling joint planning must change the AGO bucket"
        );
        assert!(state.last_joint_decision().is_some()); // last decision retained, not recomputed
    }

    #[test]
    fn joint_planner_fp8_assumption_follows_config() {
        let mut state = create_test_state();
        // This topology selects different bucket candidates with and without FP8.
        for i in 0..2 {
            let id = format!("node-{i}");
            state
                .submit_topology(id.clone(), node_with_gpus(&id, 2))
                .unwrap();
        }
        state.trigger_replan().unwrap();
        let fp8_decision = *state.last_joint_decision().unwrap();
        assert!(fp8_decision.fp8);
        let fp8_version = state.plan_versions().fp8;

        let config = gpu_aware_common::config::Config::parse_toml(
            "node_id = 'test'\n[fp8]\nenabled = false",
        )
        .unwrap();
        state.set_feature_flags(config.tac.enabled, config.ago.enabled, config.fp8.enabled);
        state.trigger_replan().unwrap();

        let decision = state.last_joint_decision().unwrap();
        assert!(!decision.fp8);
        assert_ne!(decision.bucket_bytes(), fp8_decision.bucket_bytes());
        assert_eq!(
            state.get_generated_ago().unwrap().buckets.bucket_size_bytes,
            decision.bucket_bytes()
        );
        assert!(state.get_generated_fp8().is_none());
        assert_eq!(state.plan_versions().fp8, fp8_version);
    }

    #[test]
    fn disabled_tac_produces_no_plan_or_version_bump() {
        let config = gpu_aware_common::config::Config::parse_toml(
            "node_id = 'test'\n[tac]\nenabled = false",
        )
        .unwrap();
        let mut state = create_test_state();
        state.set_feature_flags(config.tac.enabled, config.ago.enabled, config.fp8.enabled);
        state
            .submit_topology("node-0".into(), create_test_topology("node-0"))
            .unwrap();
        state.trigger_replan().unwrap();

        assert!(state.get_generated_tac().is_none());
        assert!(state.get_tac_plan_data().is_none());
        assert_eq!(state.plan_versions().tac, 0);
        assert!(state.get_generated_ago().is_some());
        assert!(state.get_generated_fp8().is_some());
    }

    #[test]
    fn feature_flags_clear_existing_plans_and_preserve_disabled_versions() {
        for tac in [false, true] {
            for ago in [false, true] {
                for fp8 in [false, true] {
                    let mut state = create_test_state();
                    let topology = create_test_topology("node-0");
                    state
                        .submit_topology("node-0".into(), topology.clone())
                        .unwrap();
                    state.trigger_replan().unwrap();
                    let before = state.plan_versions();

                    state.set_feature_flags(tac, ago, fp8);
                    // Clearing takes effect immediately, before another replan.
                    assert_eq!(state.get_tac_plan_data().is_some(), tac);
                    assert_eq!(state.get_ago_plan_data().is_some(), ago);
                    assert_eq!(state.get_fp8_plan_data().is_some(), fp8);
                    assert!(state.last_joint_decision().is_none());

                    state.submit_topology("node-0".into(), topology).unwrap();
                    state.trigger_replan().unwrap();
                    let after = state.plan_versions();
                    assert_eq!(state.get_generated_tac().is_some(), tac);
                    assert_eq!(state.get_generated_ago().is_some(), ago);
                    assert_eq!(state.get_generated_fp8().is_some(), fp8);
                    assert_eq!(after.tac, before.tac + if tac { 2 } else { 0 });
                    assert_eq!(after.ago, before.ago + u64::from(ago));
                    assert_eq!(after.fp8, before.fp8 + u64::from(fp8));
                    assert_eq!(state.last_joint_decision().is_some(), ago);

                    state.set_feature_flags(true, true, true);
                    state.trigger_replan().unwrap();
                    assert!(state.get_generated_tac().is_some());
                    assert!(state.get_generated_ago().is_some());
                    assert!(state.get_generated_fp8().is_some());
                    assert!(state.last_joint_decision().unwrap().fp8);
                }
            }
        }
    }

    #[test]
    fn test_initial_state() {
        let state = create_test_state();

        assert!(state.is_ready());
        assert!(state.is_leader());
        assert_eq!(state.leader_id(), Some("test-coord"));
        assert_eq!(state.state_name(), "standalone");
        assert_eq!(state.agent_count(), 0);
    }

    #[test]
    fn test_register_agent() {
        let mut state = create_test_state();

        let agent = AgentInfo {
            node_id: "node-0".to_string(),
            hostname: "host-0".to_string(),
            connected_at: 1234567890,
            last_heartbeat: 1234567890,
            gpu_count: 8,
        };

        state.register_agent(agent);

        assert_eq!(state.agent_count(), 1);
        let agents = state.list_agents();
        assert_eq!(agents.len(), 1);
        assert_eq!(agents[0].node_id, "node-0");
        assert_eq!(agents[0].gpu_count, 8);
        assert!(!agents[0].has_topology);
    }

    #[test]
    fn test_remove_agent() {
        let mut state = create_test_state();

        // Add agent
        let agent = AgentInfo {
            node_id: "node-0".to_string(),
            hostname: "host-0".to_string(),
            connected_at: 1234567890,
            last_heartbeat: 1234567890,
            gpu_count: 8,
        };
        state.register_agent(agent);
        assert_eq!(state.agent_count(), 1);

        // Remove agent
        state.remove_agent("node-0");
        assert_eq!(state.agent_count(), 0);
    }

    #[test]
    fn test_submit_topology() {
        let mut state = create_test_state();
        let topology = create_test_topology("node-0");

        let version = state
            .submit_topology("node-0".to_string(), topology)
            .unwrap();
        assert!(version > 0);
    }

    #[test]
    fn test_trigger_replan_no_topologies() {
        let mut state = create_test_state();

        // Replan with no topologies should still work
        let result = state.trigger_replan();
        assert!(result.is_ok());

        // AGO and FP8 plans should be generated
        assert!(state.get_generated_ago().is_some());
        assert!(state.get_generated_fp8().is_some());
    }

    #[test]
    fn test_trigger_replan_with_topology() {
        let mut state = create_test_state();
        let topology = create_test_topology("node-0");

        state
            .submit_topology("node-0".to_string(), topology)
            .unwrap();

        // Trigger replan
        let result = state.trigger_replan();
        assert!(result.is_ok());

        // All plans should be generated
        assert!(state.get_generated_tac().is_some());
        assert!(state.get_generated_ago().is_some());
        assert!(state.get_generated_fp8().is_some());
    }

    #[test]
    fn test_plan_versions() {
        let mut state = create_test_state();

        // Initial versions should be 0
        let versions = state.plan_versions();
        assert_eq!(versions.tac, 0);
        assert_eq!(versions.ago, 0);
        assert_eq!(versions.fp8, 0);

        // After replan, versions should increase
        state.trigger_replan().unwrap();
        let versions = state.plan_versions();
        assert!(versions.ago > 0);
        assert!(versions.fp8 > 0);
    }

    #[test]
    fn test_agent_with_topology() {
        let mut state = create_test_state();

        // Register agent
        let agent = AgentInfo {
            node_id: "node-0".to_string(),
            hostname: "host-0".to_string(),
            connected_at: 1234567890,
            last_heartbeat: 1234567890,
            gpu_count: 2,
        };
        state.register_agent(agent);

        // Submit topology for the agent
        let topology = TopologySnapshot {
            node_id: "node-0".to_string(),
            gpus: vec![GpuInfo {
                index: 0,
                vendor: GpuVendor::Nvidia,
                model: "A100".to_string(),
                memory_bytes: 80_000_000_000,
                pcie_bus_id: "0000:00:00.0".to_string(),
                peer_connections: vec![],
            }],
            nics: vec![],
            numa_mapping: vec![0],
            has_nvswitch: false,
            timestamp_ms: 1234567890,
            hash: [0u8; 32],
        };
        state
            .submit_topology("node-0".to_string(), topology)
            .unwrap();

        // Agent summary should show has_topology = true
        let agents = state.list_agents();
        assert_eq!(agents.len(), 1);
        assert!(agents[0].has_topology);
    }
}
