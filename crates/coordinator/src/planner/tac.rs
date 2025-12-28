//! Topology-Aware Collectives (TAC) planner.
//!
//! Analyzes GPU topology across nodes and generates optimal communication
//! patterns for collective operations (AllReduce, AllGather, etc.).

#![allow(dead_code)]

use std::collections::HashMap;
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use gpu_aware_common::types::{GpuInfo, GpuVendor, NicInfo, TopologySnapshot};

/// TAC plan generator.
pub struct TacPlanner {
    /// Configuration for plan generation.
    config: TacConfig,
}

/// TAC planner configuration.
#[derive(Debug, Clone)]
pub struct TacConfig {
    /// Maximum bandwidth skew percentage allowed before splitting rings.
    pub bandwidth_skew_pct: f64,
    /// Prefer NVLink over PCIe when available.
    pub prefer_nvlink: bool,
    /// Enable hierarchical collectives (intra-node + inter-node).
    pub hierarchical: bool,
    /// Minimum GPUs per ring.
    pub min_ring_size: usize,
}

impl Default for TacConfig {
    fn default() -> Self {
        Self {
            bandwidth_skew_pct: 15.0,
            prefer_nvlink: true,
            hierarchical: true,
            min_ring_size: 2,
        }
    }
}

/// Generated TAC plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TacPlan {
    /// Unique plan identifier.
    pub plan_id: String,
    /// Plan version.
    pub version: u64,
    /// Topology hash this plan was generated from.
    pub topology_hash: Vec<u8>,
    /// Communication rings for AllReduce.
    pub rings: Vec<Ring>,
    /// Communication trees for broadcast/reduce.
    pub trees: Vec<Tree>,
    /// GPU assignment to ranks.
    pub rank_assignment: Vec<RankAssignment>,
    /// Hierarchical collective configuration.
    pub hierarchical_config: Option<HierarchicalConfig>,
    /// Fallback configuration if primary fails.
    pub fallback: Option<FallbackConfig>,
}

/// A communication ring for ring-based collectives.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Ring {
    /// Ring identifier.
    pub ring_id: u32,
    /// Ordered list of GPU ranks in this ring.
    pub ranks: Vec<u32>,
    /// Estimated bandwidth in GB/s.
    pub bandwidth_gbps: f64,
    /// Link type used (nvlink, pcie, network).
    pub link_type: LinkType,
}

/// A communication tree for tree-based collectives.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tree {
    /// Tree identifier.
    pub tree_id: u32,
    /// Root rank of the tree.
    pub root: u32,
    /// Parent mapping: rank -> parent rank (root has no parent).
    pub parents: HashMap<u32, u32>,
    /// Children mapping: rank -> list of child ranks.
    pub children: HashMap<u32, Vec<u32>>,
    /// Tree type (binomial, binary, chain).
    pub tree_type: TreeType,
}

/// Rank to GPU assignment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RankAssignment {
    /// Global rank.
    pub rank: u32,
    /// Node ID where this rank runs.
    pub node_id: String,
    /// Local GPU index on the node.
    pub gpu_index: u32,
    /// PCIe bus ID.
    pub pcie_bus_id: String,
}

/// Configuration for hierarchical collectives.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HierarchicalConfig {
    /// Intra-node ring (uses NVLink/NVSwitch).
    pub intra_node_rings: Vec<Ring>,
    /// Inter-node ring (uses network).
    pub inter_node_ring: Ring,
    /// Leader rank per node for inter-node communication.
    pub node_leaders: HashMap<String, u32>,
}

/// Fallback configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FallbackConfig {
    /// Fallback to flat ring if hierarchical fails.
    pub flat_ring: Ring,
    /// Timeout before fallback in milliseconds.
    pub timeout_ms: u64,
}

/// Link type for communication.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LinkType {
    /// NVLink high-speed interconnect.
    NvLink,
    /// NVSwitch fabric.
    NvSwitch,
    /// PCIe bus.
    Pcie,
    /// Network (InfiniBand, RoCE, TCP).
    Network,
}

/// Tree structure type.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum TreeType {
    /// Binomial tree (log N depth).
    Binomial,
    /// Binary tree.
    Binary,
    /// Chain (linear).
    Chain,
}

/// Analyzed topology for planning.
#[derive(Debug)]
struct AnalyzedTopology {
    /// All nodes with their GPUs.
    nodes: Vec<NodeInfo>,
    /// Total GPU count.
    total_gpus: usize,
    /// Whether NVSwitch is available on any node.
    has_nvswitch: bool,
    /// Detected GPU vendor (assumes homogeneous).
    gpu_vendor: GpuVendor,
    /// Network topology type.
    network_type: NetworkType,
}

#[derive(Debug)]
struct NodeInfo {
    node_id: String,
    gpus: Vec<GpuInfo>,
    nics: Vec<NicInfo>,
    has_nvswitch: bool,
    intra_node_bw_gbps: f64,
}

#[derive(Debug, Clone, Copy)]
enum NetworkType {
    /// InfiniBand with RDMA.
    InfiniBand,
    /// RoCE (RDMA over Converged Ethernet).
    RoCE,
    /// Standard Ethernet.
    Ethernet,
    /// Single node (no network needed).
    None,
}

impl TacPlanner {
    /// Create a new TAC planner with default configuration.
    pub fn new() -> Self {
        Self {
            config: TacConfig::default(),
        }
    }

    /// Create a new TAC planner with custom configuration.
    pub fn with_config(config: TacConfig) -> Self {
        Self { config }
    }

    /// Generate a TAC plan from topology snapshots.
    pub fn generate_plan(
        &self,
        topologies: &HashMap<String, TopologySnapshot>,
        version: u64,
    ) -> Result<TacPlan, String> {
        if topologies.is_empty() {
            return Err("No topology data available".to_string());
        }

        info!(nodes = topologies.len(), "Generating TAC plan");

        // Analyze topology
        let analyzed = self.analyze_topology(topologies)?;

        // Compute topology hash
        let topology_hash = self.compute_topology_hash(topologies);

        // Generate rank assignments
        let rank_assignment = self.generate_rank_assignment(&analyzed);

        // Generate rings
        let rings = self.generate_rings(&analyzed, &rank_assignment)?;

        // Generate trees
        let trees = self.generate_trees(&analyzed, &rank_assignment)?;

        // Generate hierarchical config if enabled and beneficial
        let hierarchical_config = if self.config.hierarchical && analyzed.nodes.len() > 1 {
            self.generate_hierarchical_config(&analyzed, &rank_assignment)
        } else {
            None
        };

        // Generate fallback config
        let fallback = self.generate_fallback(&rank_assignment);

        let plan_id = format!("tac-{}-{}", version, &hex::encode(&topology_hash)[..8]);

        info!(
            plan_id = %plan_id,
            rings = rings.len(),
            trees = trees.len(),
            hierarchical = hierarchical_config.is_some(),
            "TAC plan generated"
        );

        Ok(TacPlan {
            plan_id,
            version,
            topology_hash,
            rings,
            trees,
            rank_assignment,
            hierarchical_config,
            fallback,
        })
    }

    /// Analyze topology snapshots into a unified view.
    fn analyze_topology(
        &self,
        topologies: &HashMap<String, TopologySnapshot>,
    ) -> Result<AnalyzedTopology, String> {
        let mut nodes = Vec::new();
        let mut total_gpus = 0;
        let mut has_nvswitch = false;
        let mut gpu_vendor = GpuVendor::Unknown;

        for (node_id, topo) in topologies {
            if topo.gpus.is_empty() {
                warn!(node_id = %node_id, "Node has no GPUs, skipping");
                continue;
            }

            // Detect GPU vendor from first GPU
            if gpu_vendor == GpuVendor::Unknown {
                gpu_vendor = topo.gpus[0].vendor;
            }

            // Check for NVSwitch
            if topo.has_nvswitch {
                has_nvswitch = true;
            }

            // Estimate intra-node bandwidth
            let intra_node_bw = self.estimate_intra_node_bandwidth(topo);

            nodes.push(NodeInfo {
                node_id: node_id.clone(),
                gpus: topo.gpus.clone(),
                nics: topo.nics.clone(),
                has_nvswitch: topo.has_nvswitch,
                intra_node_bw_gbps: intra_node_bw,
            });

            total_gpus += topo.gpus.len();
        }

        if nodes.is_empty() {
            return Err("No nodes with GPUs found".to_string());
        }

        // Sort nodes by node_id for deterministic ordering
        nodes.sort_by(|a, b| a.node_id.cmp(&b.node_id));

        // Detect network type from NICs
        let network_type = self.detect_network_type(&nodes);

        debug!(
            total_gpus = total_gpus,
            nodes = nodes.len(),
            has_nvswitch = has_nvswitch,
            vendor = ?gpu_vendor,
            network = ?network_type,
            "Topology analyzed"
        );

        Ok(AnalyzedTopology {
            nodes,
            total_gpus,
            has_nvswitch,
            gpu_vendor,
            network_type,
        })
    }

    /// Estimate intra-node GPU bandwidth.
    fn estimate_intra_node_bandwidth(&self, topo: &TopologySnapshot) -> f64 {
        if topo.has_nvswitch {
            // NVSwitch provides ~600 GB/s bisection bandwidth
            600.0
        } else if topo.gpus.len() > 1 {
            // Assume NVLink between GPUs (varies by generation)
            // NVLink 3.0: ~600 GB/s per link
            // NVLink 2.0: ~300 GB/s per link
            // Estimate based on GPU count
            match topo.gpus[0].vendor {
                GpuVendor::Nvidia => 300.0, // Conservative NVLink estimate
                GpuVendor::Amd => 100.0,    // AMD Infinity Fabric
                _ => 16.0,                   // PCIe fallback
            }
        } else {
            0.0 // Single GPU, no intra-node comm needed
        }
    }

    /// Detect network type from NIC information.
    fn detect_network_type(&self, nodes: &[NodeInfo]) -> NetworkType {
        if nodes.len() <= 1 {
            return NetworkType::None;
        }

        // Check first node's NICs
        if let Some(node) = nodes.first() {
            for nic in &node.nics {
                if nic.nic_type.to_lowercase().contains("infiniband") {
                    return NetworkType::InfiniBand;
                }
                if nic.nic_type.to_lowercase().contains("roce") {
                    return NetworkType::RoCE;
                }
            }
        }

        NetworkType::Ethernet
    }

    /// Compute a hash of the topology for change detection.
    fn compute_topology_hash(&self, topologies: &HashMap<String, TopologySnapshot>) -> Vec<u8> {
        use std::collections::BTreeMap;
        use std::hash::{Hash, Hasher};
        use std::collections::hash_map::DefaultHasher;

        let mut hasher = DefaultHasher::new();

        // Sort by node_id for deterministic hashing
        let sorted: BTreeMap<_, _> = topologies.iter().collect();

        for (node_id, topo) in sorted {
            node_id.hash(&mut hasher);
            topo.gpus.len().hash(&mut hasher);
            topo.has_nvswitch.hash(&mut hasher);
            for gpu in &topo.gpus {
                gpu.pcie_bus_id.hash(&mut hasher);
            }
        }

        let hash = hasher.finish();
        hash.to_le_bytes().to_vec()
    }

    /// Generate rank assignments from analyzed topology.
    fn generate_rank_assignment(&self, analyzed: &AnalyzedTopology) -> Vec<RankAssignment> {
        let mut assignments = Vec::new();
        let mut rank = 0u32;

        for node in &analyzed.nodes {
            for gpu in &node.gpus {
                assignments.push(RankAssignment {
                    rank,
                    node_id: node.node_id.clone(),
                    gpu_index: gpu.index,
                    pcie_bus_id: gpu.pcie_bus_id.clone(),
                });
                rank += 1;
            }
        }

        assignments
    }

    /// Generate communication rings.
    fn generate_rings(
        &self,
        analyzed: &AnalyzedTopology,
        rank_assignment: &[RankAssignment],
    ) -> Result<Vec<Ring>, String> {
        let mut rings = Vec::new();

        if analyzed.total_gpus < self.config.min_ring_size {
            return Err(format!(
                "Not enough GPUs for ring: {} < {}",
                analyzed.total_gpus, self.config.min_ring_size
            ));
        }

        // Create primary ring with all GPUs
        let primary_ring = self.create_optimal_ring(analyzed, rank_assignment, 0)?;
        rings.push(primary_ring);

        // Create additional rings for bandwidth if we have many GPUs
        if analyzed.total_gpus >= 8 {
            // Create a second ring with reversed order for better bandwidth utilization
            let mut reversed_ranks: Vec<u32> = rank_assignment.iter().map(|r| r.rank).collect();
            reversed_ranks.reverse();

            rings.push(Ring {
                ring_id: 1,
                ranks: reversed_ranks,
                bandwidth_gbps: self.estimate_ring_bandwidth(analyzed),
                link_type: self.determine_link_type(analyzed),
            });
        }

        Ok(rings)
    }

    /// Create an optimal ring ordering considering topology.
    fn create_optimal_ring(
        &self,
        analyzed: &AnalyzedTopology,
        rank_assignment: &[RankAssignment],
        ring_id: u32,
    ) -> Result<Ring, String> {
        // For hierarchical topology, order GPUs to minimize cross-node hops
        let mut ranks: Vec<u32> = Vec::new();

        if self.config.hierarchical && analyzed.nodes.len() > 1 {
            // Interleave GPUs from different nodes for better bandwidth
            let gpus_per_node = analyzed.nodes[0].gpus.len();

            for gpu_idx in 0..gpus_per_node {
                for (node_idx, _node) in analyzed.nodes.iter().enumerate() {
                    let rank = (node_idx * gpus_per_node + gpu_idx) as u32;
                    if rank < rank_assignment.len() as u32 {
                        ranks.push(rank);
                    }
                }
            }
        } else {
            // Simple sequential ordering
            ranks = rank_assignment.iter().map(|r| r.rank).collect();
        }

        Ok(Ring {
            ring_id,
            ranks,
            bandwidth_gbps: self.estimate_ring_bandwidth(analyzed),
            link_type: self.determine_link_type(analyzed),
        })
    }

    /// Estimate ring bandwidth based on topology.
    fn estimate_ring_bandwidth(&self, analyzed: &AnalyzedTopology) -> f64 {
        if analyzed.nodes.len() == 1 {
            // Single node: use intra-node bandwidth
            analyzed.nodes[0].intra_node_bw_gbps
        } else {
            // Multi-node: bottlenecked by network
            match analyzed.network_type {
                NetworkType::InfiniBand => 200.0, // HDR InfiniBand
                NetworkType::RoCE => 100.0,       // 100GbE RoCE
                NetworkType::Ethernet => 25.0,    // 25GbE
                NetworkType::None => 0.0,
            }
        }
    }

    /// Determine the link type for communication.
    fn determine_link_type(&self, analyzed: &AnalyzedTopology) -> LinkType {
        if analyzed.nodes.len() == 1 {
            if analyzed.has_nvswitch {
                LinkType::NvSwitch
            } else if self.config.prefer_nvlink && analyzed.gpu_vendor == GpuVendor::Nvidia {
                LinkType::NvLink
            } else {
                LinkType::Pcie
            }
        } else {
            LinkType::Network
        }
    }

    /// Generate communication trees.
    fn generate_trees(
        &self,
        _analyzed: &AnalyzedTopology,
        rank_assignment: &[RankAssignment],
    ) -> Result<Vec<Tree>, String> {
        let mut trees = Vec::new();
        let num_ranks = rank_assignment.len() as u32;

        if num_ranks == 0 {
            return Err("No ranks for tree generation".to_string());
        }

        // Generate binomial tree with root at rank 0
        let binomial_tree = self.generate_binomial_tree(num_ranks, 0);
        trees.push(binomial_tree);

        // Generate a second tree with different root for redundancy
        if num_ranks > 2 {
            let alt_root = num_ranks / 2;
            let alt_tree = self.generate_binomial_tree(num_ranks, alt_root);
            trees.push(Tree {
                tree_id: 1,
                ..alt_tree
            });
        }

        Ok(trees)
    }

    /// Generate a binomial tree structure.
    fn generate_binomial_tree(&self, num_ranks: u32, root: u32) -> Tree {
        let mut parents: HashMap<u32, u32> = HashMap::new();
        let mut children: HashMap<u32, Vec<u32>> = HashMap::new();

        // Initialize children map
        for rank in 0..num_ranks {
            children.insert(rank, Vec::new());
        }

        // Build binomial tree
        // In a binomial tree, each node i has children at positions i + 2^k
        // where k ranges from 0 to log2(n)
        let mut mask = 1u32;
        while mask < num_ranks {
            for i in 0..num_ranks {
                let parent = (i + num_ranks - root) % num_ranks; // Rotate so root is at 0
                let child_offset = (i + mask + num_ranks - root) % num_ranks;

                if child_offset < num_ranks && (parent & mask) == 0 && (child_offset & mask) != 0 {
                    let actual_parent = (parent + root) % num_ranks;
                    let actual_child = (child_offset + root) % num_ranks;

                    if actual_child != root {
                        parents.insert(actual_child, actual_parent);
                        children.get_mut(&actual_parent).unwrap().push(actual_child);
                    }
                }
            }
            mask <<= 1;
        }

        Tree {
            tree_id: 0,
            root,
            parents,
            children,
            tree_type: TreeType::Binomial,
        }
    }

    /// Generate hierarchical configuration for multi-node setups.
    fn generate_hierarchical_config(
        &self,
        analyzed: &AnalyzedTopology,
        rank_assignment: &[RankAssignment],
    ) -> Option<HierarchicalConfig> {
        if analyzed.nodes.len() <= 1 {
            return None;
        }

        let mut intra_node_rings = Vec::new();
        let mut node_leaders: HashMap<String, u32> = HashMap::new();
        let mut inter_node_ranks = Vec::new();

        for (ring_id, node) in analyzed.nodes.iter().enumerate() {
            // Get ranks for this node
            let node_ranks: Vec<u32> = rank_assignment
                .iter()
                .filter(|r| r.node_id == node.node_id)
                .map(|r| r.rank)
                .collect();

            if node_ranks.is_empty() {
                continue;
            }

            // First rank on each node is the leader
            let leader = node_ranks[0];
            node_leaders.insert(node.node_id.clone(), leader);
            inter_node_ranks.push(leader);

            // Create intra-node ring
            intra_node_rings.push(Ring {
                ring_id: ring_id as u32,
                ranks: node_ranks,
                bandwidth_gbps: node.intra_node_bw_gbps,
                link_type: if node.has_nvswitch {
                    LinkType::NvSwitch
                } else {
                    LinkType::NvLink
                },
            });
        }

        // Create inter-node ring with leaders
        let inter_node_ring = Ring {
            ring_id: 0,
            ranks: inter_node_ranks,
            bandwidth_gbps: self.estimate_ring_bandwidth(analyzed),
            link_type: LinkType::Network,
        };

        Some(HierarchicalConfig {
            intra_node_rings,
            inter_node_ring,
            node_leaders,
        })
    }

    /// Generate fallback configuration.
    fn generate_fallback(&self, rank_assignment: &[RankAssignment]) -> Option<FallbackConfig> {
        if rank_assignment.is_empty() {
            return None;
        }

        // Simple sequential ring as fallback
        let ranks: Vec<u32> = rank_assignment.iter().map(|r| r.rank).collect();

        Some(FallbackConfig {
            flat_ring: Ring {
                ring_id: 0,
                ranks,
                bandwidth_gbps: 10.0, // Conservative fallback estimate
                link_type: LinkType::Network,
            },
            timeout_ms: 5000,
        })
    }

    /// Serialize plan to bytes for distribution.
    pub fn serialize_plan(&self, plan: &TacPlan) -> Result<Vec<u8>, String> {
        serde_json::to_vec(plan).map_err(|e| format!("Failed to serialize plan: {}", e))
    }

    /// Deserialize plan from bytes.
    pub fn deserialize_plan(&self, data: &[u8]) -> Result<TacPlan, String> {
        serde_json::from_slice(data).map_err(|e| format!("Failed to deserialize plan: {}", e))
    }
}

impl Default for TacPlanner {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_topology(node_id: &str, gpu_count: usize) -> TopologySnapshot {
        let gpus: Vec<GpuInfo> = (0..gpu_count)
            .map(|i| GpuInfo {
                index: i as u32,
                vendor: GpuVendor::Nvidia,
                model: "A100".to_string(),
                memory_bytes: 80 * 1024 * 1024 * 1024,
                pcie_bus_id: format!("0000:{:02x}:00.0", i),
                peer_connections: (0..gpu_count as u32).filter(|&j| j != i as u32).collect(),
            })
            .collect();

        TopologySnapshot {
            node_id: node_id.to_string(),
            timestamp_ms: 0,
            gpus,
            nics: vec![],
            numa_mapping: vec![0; gpu_count],
            has_nvswitch: gpu_count >= 8,
            hash: [0u8; 32],
        }
    }

    #[test]
    fn test_single_node_plan() {
        let planner = TacPlanner::new();
        let mut topologies = HashMap::new();
        topologies.insert("node-0".to_string(), create_test_topology("node-0", 4));

        let plan = planner.generate_plan(&topologies, 1).unwrap();

        assert_eq!(plan.rank_assignment.len(), 4);
        assert_eq!(plan.rings.len(), 1);
        assert!(plan.hierarchical_config.is_none());
    }

    #[test]
    fn test_multi_node_plan() {
        let planner = TacPlanner::new();
        let mut topologies = HashMap::new();
        topologies.insert("node-0".to_string(), create_test_topology("node-0", 8));
        topologies.insert("node-1".to_string(), create_test_topology("node-1", 8));

        let plan = planner.generate_plan(&topologies, 1).unwrap();

        assert_eq!(plan.rank_assignment.len(), 16);
        assert!(plan.hierarchical_config.is_some());

        let hier = plan.hierarchical_config.unwrap();
        assert_eq!(hier.intra_node_rings.len(), 2);
        assert_eq!(hier.inter_node_ring.ranks.len(), 2);
    }
}
