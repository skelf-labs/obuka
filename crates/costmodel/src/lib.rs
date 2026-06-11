//! Analytical step-time cost model for data-parallel training.
//!
//! This is the *single source of truth* shared by the cross-aware
//! [`JointPlanner`](../gpu_aware_coordinator) and the discrete sweep
//! [`sim`](../sim) binary. It models one optimizer step as
//!
//! ```text
//!   t_step = t_compute + exposed_comm + bucket_overhead
//! ```
//!
//! and captures the three optimizations and — crucially — their *couplings*:
//!
//! * **FP8** speeds up the GEMM-heavy fraction of compute (Hopper FP8 ≈ 2×
//!   BF16) and optionally shrinks gradient-communication bytes. Either way it
//!   changes the compute/comm ratio, which moves the optimal bucket size and
//!   the optimal collective algorithm.
//! * **AGO** (async gradient overlap) hides communication under the backward
//!   pass; how much it hides depends on the *bucket size* (smaller buckets =
//!   more overlap, but more per-bucket launch latency).
//! * **TAC** (topology-aware collectives) selects a collective algorithm that
//!   matches the cluster topology; on multi-node clusters a hierarchical
//!   collective keeps most traffic on fast intra-node links.
//!
//! Because the objective is *non-separable* in (fp8, bucket, collective), a
//! joint optimum is ≥ the best per-axis ("independent") tuning. That is the
//! mechanism the paper's super-additivity claim rests on; this model makes it
//! explicit and quantifiable, and is later validated against real ≤8-GPU runs.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Bytes in a gibibyte / gigabyte helpers (we use decimal GB for bandwidth).
const GB: f64 = 1.0e9;
const MB: f64 = 1.0e6;
const US: f64 = 1.0e-6; // microseconds -> seconds

/// Per-GPU hardware capabilities (defaults model an H100-SXM-class GPU).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Hardware {
    /// Achievable BF16 matmul throughput (TFLOP/s).
    pub bf16_tflops: f64,
    /// Achievable FP8 matmul throughput (TFLOP/s); ~2× BF16 on Hopper.
    pub fp8_tflops: f64,
    /// Per-GPU unidirectional intra-node link bandwidth (GB/s), e.g. NVLink/NVSwitch.
    pub intra_bw_gbps: f64,
    /// Intra-node per-message latency (microseconds).
    pub intra_lat_us: f64,
    /// Per-GPU unidirectional inter-node bandwidth (GB/s), e.g. one IB NIC.
    pub inter_bw_gbps: f64,
    /// Inter-node per-message latency (microseconds).
    pub inter_lat_us: f64,
    /// Fixed per-bucket kernel/launch overhead (microseconds).
    pub bucket_launch_us: f64,
}

impl Default for Hardware {
    fn default() -> Self {
        // H100 SXM5 + NVLink4 (NVSwitch) + InfiniBand NDR (400 Gb/s = 50 GB/s).
        Self {
            bf16_tflops: 990.0,
            fp8_tflops: 1979.0,
            intra_bw_gbps: 450.0,
            intra_lat_us: 1.5,
            inter_bw_gbps: 50.0,
            inter_lat_us: 5.0,
            bucket_launch_us: 8.0,
        }
    }
}

/// Cluster topology: a set of identical nodes each with `gpus_per_node` GPUs.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Topology {
    pub nodes: u32,
    pub gpus_per_node: u32,
    /// Network oversubscription factor for the inter-node fabric (1.0 = full
    /// fat-tree; >1.0 = oversubscribed, divides effective inter-node bandwidth).
    pub oversubscription: f64,
    pub hw: Hardware,
}

impl Topology {
    pub fn world_size(&self) -> u32 {
        self.nodes * self.gpus_per_node
    }

    /// Effective inter-node bandwidth after oversubscription.
    fn inter_bw(&self) -> f64 {
        (self.hw.inter_bw_gbps / self.oversubscription).max(0.1) * GB
    }

    fn intra_bw(&self) -> f64 {
        self.hw.intra_bw_gbps * GB
    }

    /// A single 8-GPU node (the vast.ai validation target).
    pub fn single_node(gpus: u32) -> Self {
        Self {
            nodes: 1,
            gpus_per_node: gpus,
            oversubscription: 1.0,
            hw: Hardware::default(),
        }
    }

    /// A multi-node cluster of 8-GPU nodes.
    pub fn multi_node(nodes: u32, oversubscription: f64) -> Self {
        Self {
            nodes,
            gpus_per_node: 8,
            oversubscription,
            hw: Hardware::default(),
        }
    }
}

/// Model workload profile for one optimizer step.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ModelProfile {
    /// Total trainable parameters.
    pub params: u64,
    /// Forward+backward matmul FLOPs per step *per GPU* (the GEMM-heavy part).
    pub gemm_flops_per_step: f64,
    /// Non-GEMM FLOPs per step per GPU (norms, activations; precision-agnostic).
    pub other_flops_per_step: f64,
    /// Fraction of compute that FP8 can accelerate (the GEMM fraction).
    pub fp8_eligible_frac: f64,
    /// Bytes per gradient element when reduced (2 for BF16, 4 for FP32).
    pub grad_dtype_bytes: f64,
}

impl ModelProfile {
    /// Total gradient bytes that the all-reduce must move (BF16 grads).
    pub fn grad_bytes(&self) -> f64 {
        self.params as f64 * self.grad_dtype_bytes
    }

    /// A GPT-style model sized by parameter count, with FLOPs ≈ 6·P·tokens.
    pub fn gpt(params: u64, tokens_per_step_per_gpu: f64) -> Self {
        let gemm = 6.0 * params as f64 * tokens_per_step_per_gpu;
        Self {
            params,
            gemm_flops_per_step: gemm * 0.9,
            other_flops_per_step: gemm * 0.1,
            fp8_eligible_frac: 0.85,
            grad_dtype_bytes: 2.0,
        }
    }
}

/// Collective algorithm selected for the gradient all-reduce.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Collective {
    /// Flat ring across all GPUs over the slowest shared link.
    FlatRing,
    /// Bandwidth-optimal hierarchical: intra-node reduce-scatter/all-gather +
    /// inter-node all-reduce among node leaders (the TAC win on multi-node).
    Hierarchical,
    /// Latency-optimal double binary tree.
    Tree,
}

impl Collective {
    pub const ALL: [Collective; 3] = [
        Collective::FlatRing,
        Collective::Hierarchical,
        Collective::Tree,
    ];
}

/// The tunable knobs an ablation arm / planner sets.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Knobs {
    pub fp8: bool,
    /// Whether gradients are communicated in FP8 (halves grad bytes) when fp8 is on.
    pub fp8_grad_comm: bool,
    pub ago: bool,
    /// Bucket size in MB (only meaningful when `ago` is on).
    pub bucket_mb: f64,
    /// `true` lets TAC pick the collective; `false` forces FlatRing.
    pub tac: bool,
    pub collective: Collective,
}

impl Default for Knobs {
    fn default() -> Self {
        Self {
            fp8: false,
            fp8_grad_comm: false,
            ago: false,
            bucket_mb: 25.0,
            tac: false,
            collective: Collective::FlatRing,
        }
    }
}

/// Decomposed step time (seconds).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StepTime {
    pub compute_s: f64,
    pub comm_s: f64,
    pub exposed_comm_s: f64,
    pub bucket_overhead_s: f64,
    pub total_s: f64,
}

/// Compute time for one step on one GPU under the given knobs.
fn compute_time(model: &ModelProfile, hw: &Hardware, knobs: &Knobs) -> f64 {
    let tflops = hw.bf16_tflops * 1e12;
    let fp8_tflops = hw.fp8_tflops * 1e12;
    let gemm = model.gemm_flops_per_step;
    let other = model.other_flops_per_step;
    if knobs.fp8 {
        let accel = gemm * model.fp8_eligible_frac / fp8_tflops;
        let unaccel = gemm * (1.0 - model.fp8_eligible_frac) / tflops;
        accel + unaccel + other / tflops
    } else {
        gemm / tflops + other / tflops
    }
}

/// Gradient bytes actually placed on the wire under the given knobs.
fn comm_volume(model: &ModelProfile, knobs: &Knobs) -> f64 {
    let mut bytes = model.grad_bytes();
    if knobs.fp8 && knobs.fp8_grad_comm {
        bytes *= 0.5; // FP8 (1B) vs BF16 (2B) gradients
    }
    bytes
}

/// Effective bandwidth for a single message of `msg` bytes over a link with
/// peak `bw` (bytes/s) and `lat` (s): the classic bandwidth-delay roll-off.
/// Small messages can't fill the pipe, so they see a fraction of peak. This is
/// what makes bucket size a real bandwidth-vs-overlap tradeoff.
fn bw_eff(bw: f64, lat: f64, msg: f64) -> f64 {
    let m_half = (bw * lat).max(1.0); // half-bandwidth message size
    bw * msg / (msg + m_half)
}

/// All-reduce time for a single message of `bytes` over `topo` using `algo`.
/// `bytes` is the per-call message size (== bucket size when AGO buckets).
fn collective_time(topo: &Topology, bytes: f64, algo: Collective) -> f64 {
    let n = topo.world_size() as f64;
    if n <= 1.0 || bytes <= 0.0 {
        return 0.0;
    }
    let gpn = topo.gpus_per_node as f64;
    let nodes = topo.nodes as f64;
    let intra_bw_peak = topo.intra_bw();
    let inter_bw_peak = topo.inter_bw();
    let intra_lat = topo.hw.intra_lat_us * US;
    let inter_lat = topo.hw.inter_lat_us * US;

    match algo {
        Collective::FlatRing => {
            // Ring all-reduce over the slowest shared link. On multi-node the
            // ring crosses the network for ~all of its hops -> inter_bw dominates.
            let (bw, lat) = if nodes > 1.0 {
                (inter_bw_peak, inter_lat)
            } else {
                (intra_bw_peak, intra_lat)
            };
            let chunk = bytes / n; // ring moves bytes in N chunks
            2.0 * (n - 1.0) / n * bytes / bw_eff(bw, lat, chunk) + 2.0 * (n - 1.0) * lat
        }
        Collective::Hierarchical => {
            if nodes <= 1.0 {
                let chunk = bytes / gpn;
                2.0 * (gpn - 1.0) / gpn * bytes / bw_eff(intra_bw_peak, intra_lat, chunk)
                    + 2.0 * (gpn - 1.0) * intra_lat
            } else {
                // intra reduce-scatter + inter all-reduce on S/gpn + intra all-gather.
                let rs = (gpn - 1.0) / gpn * bytes / bw_eff(intra_bw_peak, intra_lat, bytes / gpn)
                    + (gpn - 1.0) * intra_lat;
                let leader_bytes = bytes / gpn;
                let inter = 2.0 * (nodes - 1.0) / nodes * leader_bytes
                    / bw_eff(inter_bw_peak, inter_lat, leader_bytes / nodes)
                    + 2.0 * (nodes - 1.0) * inter_lat;
                let ag = (gpn - 1.0) / gpn * bytes / bw_eff(intra_bw_peak, intra_lat, bytes / gpn)
                    + (gpn - 1.0) * intra_lat;
                rs + inter + ag
            }
        }
        Collective::Tree => {
            // Double binary tree: ~2 passes of depth log2(N); latency-optimal,
            // bandwidth term ~2·bytes over the (slowest) link.
            let (bw, lat) = if nodes > 1.0 {
                (inter_bw_peak, inter_lat)
            } else {
                (intra_bw_peak, intra_lat)
            };
            let depth = (n.log2()).ceil().max(1.0);
            2.0 * bytes / bw_eff(bw, lat, bytes) + 2.0 * depth * lat
        }
    }
}

/// Per-step communication broken down by the bucket schedule.
///
/// Without AGO the gradient all-reduce is one un-pipelined call after the
/// backward pass. With AGO it is split into `num_buckets` all-reduces that
/// pipeline against the backward pass. Smaller buckets shrink the
/// non-overlappable *tail* (one bucket) but inflate total comm via per-bucket
/// latency — a genuine interior tradeoff whose optimum depends on `compute_s`,
/// which FP8 changes. That dependency is the coupling the joint planner exploits.
struct CommBreakdown {
    total_comm_s: f64,
    exposed_comm_s: f64,
    bucket_overhead_s: f64,
}

fn comm_breakdown(
    topo: &Topology,
    model: &ModelProfile,
    hw: &Hardware,
    knobs: &Knobs,
    compute_s: f64,
) -> CommBreakdown {
    let algo = if knobs.tac {
        knobs.collective
    } else {
        Collective::FlatRing
    };
    let total_bytes = comm_volume(model, knobs).max(1.0);

    if !knobs.ago {
        let total = collective_time(topo, total_bytes, algo);
        return CommBreakdown {
            total_comm_s: total,
            exposed_comm_s: total,
            bucket_overhead_s: 0.0,
        };
    }

    let bucket_bytes = (knobs.bucket_mb * MB).clamp(1.0, total_bytes);
    let num_buckets = (total_bytes / bucket_bytes).ceil().max(1.0);
    let per_bucket = collective_time(topo, bucket_bytes, algo) + hw.bucket_launch_us * US;
    let total_comm = num_buckets * per_bucket;
    let bucket_overhead = num_buckets * hw.bucket_launch_us * US;

    // Pipeline result: if comm fits under compute it costs only the final
    // bucket's tail; otherwise the excess over compute is exposed.
    let exposed = per_bucket.max(total_comm - compute_s).min(total_comm);
    CommBreakdown {
        total_comm_s: total_comm,
        exposed_comm_s: exposed,
        bucket_overhead_s: bucket_overhead,
    }
}

/// Compute the full step time for one configuration.
pub fn step_time(topo: &Topology, model: &ModelProfile, knobs: &Knobs) -> StepTime {
    let hw = &topo.hw;
    let compute_s = compute_time(model, hw, knobs);
    let cb = comm_breakdown(topo, model, hw, knobs, compute_s);
    let total_s = compute_s + cb.exposed_comm_s;
    StepTime {
        compute_s,
        comm_s: cb.total_comm_s,
        exposed_comm_s: cb.exposed_comm_s,
        bucket_overhead_s: cb.bucket_overhead_s,
        total_s,
    }
}

/// Candidate bucket sizes (MB) the planners search over.
pub const BUCKET_CHOICES_MB: [f64; 7] = [2.0, 8.0, 16.0, 25.0, 50.0, 100.0, 250.0];

/// Best collective for a topology ignoring overlap/FP8 (what TAC picks alone).
pub fn best_collective(topo: &Topology, model: &ModelProfile) -> Collective {
    let bytes = model.grad_bytes();
    Collective::ALL
        .into_iter()
        .min_by(|a, b| {
            collective_time(topo, bytes, *a)
                .partial_cmp(&collective_time(topo, bytes, *b))
                .unwrap()
        })
        .unwrap()
}

/// Independent ("siloed") tuning: each optimization tunes its own axis without
/// awareness of the others. TAC picks the topology-best collective; AGO picks
/// the bucket that minimizes step time *assuming BF16 compute* (FP8-unaware);
/// FP8 is then switched on top. This is the realistic non-co-designed baseline.
pub fn tune_independent(
    topo: &Topology,
    model: &ModelProfile,
    fp8: bool,
    fp8_grad_comm: bool,
) -> Knobs {
    // TAC selects its collective from the full BF16 gradient volume, unaware
    // that FP8 will shrink it.
    let collective = best_collective(topo, model);
    // AGO, tuned in isolation, assumes the DEFAULT collective (flat ring) and
    // no FP8 — it doesn't know TAC changed the collective or that FP8 changed
    // the compute/comm ratio. This is the realistic "bolt-together" baseline.
    let mut probe = Knobs {
        ago: true,
        tac: false,
        collective: Collective::FlatRing,
        fp8: false,
        fp8_grad_comm: false,
        ..Default::default()
    };
    let mut best_bucket = BUCKET_CHOICES_MB[0];
    let mut best = f64::INFINITY;
    for &b in &BUCKET_CHOICES_MB {
        probe.bucket_mb = b;
        let t = step_time(topo, model, &probe).total_s;
        if t < best {
            best = t;
            best_bucket = b;
        }
    }
    // Deploy: TAC's collective + actual FP8 + AGO's isolated bucket choice.
    Knobs {
        fp8,
        fp8_grad_comm,
        ago: true,
        bucket_mb: best_bucket,
        tac: true,
        collective,
    }
}

/// Cross-aware joint tuning: search (collective, bucket) *with* FP8's actual
/// compute/comm ratio in effect. Returns the globally best knobs.
pub fn tune_joint(topo: &Topology, model: &ModelProfile, fp8: bool, fp8_grad_comm: bool) -> Knobs {
    let mut best = Knobs {
        fp8,
        fp8_grad_comm,
        ago: true,
        tac: true,
        ..Default::default()
    };
    let mut best_t = f64::INFINITY;
    for collective in Collective::ALL {
        for &b in &BUCKET_CHOICES_MB {
            let k = Knobs {
                fp8,
                fp8_grad_comm,
                ago: true,
                bucket_mb: b,
                tac: true,
                collective,
            };
            let t = step_time(topo, model, &k).total_s;
            if t < best_t {
                best_t = t;
                best = k;
            }
        }
    }
    best
}

/// Tokens/sec throughput for a configuration, given tokens processed per step
/// across the whole world.
pub fn tokens_per_sec(
    topo: &Topology,
    model: &ModelProfile,
    knobs: &Knobs,
    tokens_per_step: f64,
) -> f64 {
    let t = step_time(topo, model, knobs).total_s;
    if t <= 0.0 {
        0.0
    } else {
        tokens_per_step / t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ModelProfile {
        // ~1.3B params, 8k tokens/step/gpu.
        ModelProfile::gpt(1_300_000_000, 8192.0)
    }

    #[test]
    fn fp8_reduces_compute_time() {
        let topo = Topology::single_node(8);
        let m = model();
        let off = compute_time(
            &m,
            &topo.hw,
            &Knobs {
                fp8: false,
                ..Default::default()
            },
        );
        let on = compute_time(
            &m,
            &topo.hw,
            &Knobs {
                fp8: true,
                ..Default::default()
            },
        );
        assert!(on < off, "FP8 must lower compute time: {on} !< {off}");
    }

    #[test]
    fn ago_reduces_exposed_comm() {
        let topo = Topology::multi_node(8, 1.0);
        let m = model();
        let no_ago = step_time(
            &topo,
            &m,
            &Knobs {
                ago: false,
                tac: true,
                collective: Collective::Hierarchical,
                ..Default::default()
            },
        );
        let with_ago = step_time(
            &topo,
            &m,
            &Knobs {
                ago: true,
                bucket_mb: 25.0,
                tac: true,
                collective: Collective::Hierarchical,
                ..Default::default()
            },
        );
        assert!(with_ago.exposed_comm_s <= no_ago.exposed_comm_s);
    }

    #[test]
    fn tac_hierarchical_beats_flat_ring_multinode() {
        let topo = Topology::multi_node(16, 1.0);
        let bytes = model().grad_bytes();
        let flat = collective_time(&topo, bytes, Collective::FlatRing);
        let hier = collective_time(&topo, bytes, Collective::Hierarchical);
        assert!(
            hier < flat,
            "hierarchical must beat flat ring on multi-node: {hier} !< {flat}"
        );
    }

    #[test]
    fn joint_is_never_worse_than_independent() {
        // The core mechanism: joint optimum <= independent step time, across a
        // range of topologies. (Lower step time = better.)
        for &(nodes, over) in &[(1u32, 1.0), (8, 1.0), (32, 2.0), (64, 4.0)] {
            let topo = if nodes == 1 {
                Topology::single_node(8)
            } else {
                Topology::multi_node(nodes, over)
            };
            let m = model();
            let indep = tune_independent(&topo, &m, true, true);
            let joint = tune_joint(&topo, &m, true, true);
            let ti = step_time(&topo, &m, &indep).total_s;
            let tj = step_time(&topo, &m, &joint).total_s;
            assert!(
                tj <= ti + 1e-12,
                "joint must be <= independent (nodes={nodes}): {tj} > {ti}"
            );
        }
    }

    #[test]
    fn joint_strictly_beats_independent_under_coupling() {
        // On an oversubscribed multi-node cluster the couplings are strong, so
        // co-design must give a real (not just non-negative) win.
        let topo = Topology::multi_node(8, 2.0);
        let m = model();
        let indep = step_time(&topo, &m, &tune_independent(&topo, &m, true, true)).total_s;
        let joint = step_time(&topo, &m, &tune_joint(&topo, &m, true, true)).total_s;
        assert!(
            joint < indep,
            "joint must strictly beat independent under coupling: {joint} !< {indep}"
        );
    }

    #[test]
    fn larger_clusters_have_more_exposed_comm_at_baseline() {
        let m = model();
        let small = step_time(&Topology::single_node(8), &m, &Knobs::default());
        let big = step_time(&Topology::multi_node(64, 4.0), &m, &Knobs::default());
        assert!(big.total_s > small.total_s);
    }
}
