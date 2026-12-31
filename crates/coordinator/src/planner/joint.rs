//! Cross-aware joint planner.
//!
//! The TAC, AGO, and FP8 planners each optimize a single axis in isolation.
//! This planner co-optimizes them against the shared
//! [`gpu_aware_costmodel`]: it picks the gradient-bucket size, collective
//! algorithm, and FP8 setting *together*, exploiting their couplings (FP8
//! shrinks compute and bytes → changes the optimal bucket → changes the
//! optimal collective). It returns a [`JointDecision`] that `trigger_replan`
//! applies only to the AGO bucket size. The collective is a model prediction;
//! TAC retains its independently generated rings, trees, and hierarchy because
//! its plan has no algorithm selector. The FP8 assumption follows `fp8.enabled`.
//!
//! The `sim` binary uses the same cost model. Predicted speedup describes the
//! full modeled decision, not the partially applied coordinator plans.

#![allow(dead_code)]

use std::collections::HashMap;

use gpu_aware_common::types::{NodeId, TopologySnapshot};
use gpu_aware_costmodel::{step_time, Collective, Knobs, ModelProfile, Topology as CmTopology};

/// Joint planner. Holds the workload profile used to evaluate the cost model.
pub struct JointPlanner {
    model: ModelProfile,
    /// Whether to assume FP8 is in effect when co-tuning (set by the active policy).
    fp8: bool,
}

/// The cost-model decision; only its bucket size is currently applied.
#[derive(Debug, Clone, Copy)]
pub struct JointDecision {
    pub collective: Collective,
    pub bucket_mb: f64,
    pub fp8: bool,
    pub predicted_step_ms: f64,
    /// Predicted speedup of the joint plan over the un-optimized baseline.
    pub predicted_speedup: f64,
}

impl JointDecision {
    pub fn bucket_bytes(&self) -> u64 {
        (self.bucket_mb * 1.0e6).round() as u64
    }
}

impl JointPlanner {
    /// Create a planner for a GPT-style model of `params` parameters.
    pub fn new(params: u64, fp8: bool) -> Self {
        // Tokens/step/GPU is a coarse hint; it cancels in the speedup ratio and
        // only weakly affects the chosen bucket. 8k is a typical LLM setting.
        Self {
            model: ModelProfile::gpt(params, 8192.0),
            fp8,
        }
    }

    pub fn default_model() -> Self {
        Self::new(1_300_000_000, true)
    }

    pub fn set_fp8(&mut self, fp8: bool) {
        self.fp8 = fp8;
    }

    /// Build a cost-model topology from the coordinator's per-node snapshots.
    fn build_topology(topologies: &HashMap<NodeId, TopologySnapshot>) -> Option<CmTopology> {
        let nodes = topologies.values().filter(|t| !t.gpus.is_empty()).count() as u32;
        if nodes == 0 {
            return None;
        }
        // Assume homogeneous nodes (the planner's deployment model).
        let gpus_per_node = topologies.values().map(|t| t.gpus.len()).max().unwrap_or(0) as u32;
        if gpus_per_node == 0 {
            return None;
        }
        // Fabric oversubscription is not observable from snapshots; assume a
        // full fat-tree (1.0). Operators can refine this later via config.
        Some(CmTopology {
            nodes,
            gpus_per_node,
            oversubscription: 1.0,
            hw: Default::default(),
        })
    }

    /// Produce the joint decision for the current topology, or `None` if there
    /// is no usable topology yet.
    pub fn decide(&self, topologies: &HashMap<NodeId, TopologySnapshot>) -> Option<JointDecision> {
        let topo = Self::build_topology(topologies)?;
        let joint = gpu_aware_costmodel::tune_joint(&topo, &self.model, self.fp8, self.fp8);
        let baseline = Knobs::default();
        let joint_t = step_time(&topo, &self.model, &joint).total_s;
        let base_t = step_time(&topo, &self.model, &baseline).total_s;
        Some(JointDecision {
            collective: joint.collective,
            bucket_mb: joint.bucket_mb,
            fp8: self.fp8,
            predicted_step_ms: joint_t * 1.0e3,
            predicted_speedup: if joint_t > 0.0 { base_t / joint_t } else { 1.0 },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu_aware_common::types::{GpuInfo, GpuVendor};

    fn topo(node_id: &str, gpus: usize) -> TopologySnapshot {
        let gpus = (0..gpus)
            .map(|i| GpuInfo {
                index: i as u32,
                vendor: GpuVendor::Nvidia,
                model: "H100".into(),
                memory_bytes: 80 << 30,
                pcie_bus_id: format!("0000:{:02x}:00.0", i),
                peer_connections: vec![],
            })
            .collect();
        TopologySnapshot {
            node_id: node_id.into(),
            timestamp_ms: 0,
            gpus,
            nics: vec![],
            numa_mapping: vec![],
            has_nvswitch: true,
            hash: [0u8; 32],
        }
    }

    #[test]
    fn decides_and_predicts_speedup_multinode() {
        let mut t = HashMap::new();
        for i in 0..8 {
            t.insert(format!("node-{i}"), topo(&format!("node-{i}"), 8));
        }
        let planner = JointPlanner::default_model();
        let d = planner.decide(&t).expect("decision");
        assert!(d.bucket_bytes() > 0);
        assert!(
            d.predicted_speedup > 1.0,
            "joint plan should beat baseline: {}",
            d.predicted_speedup
        );
        // On a multi-node cluster the joint planner should pick the hierarchical
        // collective over the flat ring.
        assert_eq!(d.collective, Collective::Hierarchical);
    }

    #[test]
    fn no_topology_no_decision() {
        let planner = JointPlanner::default_model();
        assert!(planner.decide(&HashMap::new()).is_none());
    }
}
