//! obuka simulator: sweep the ablation matrix and scaling curves through the
//! shared [`gpu_aware_costmodel`], emitting CSV/JSON for analysis.
//!
//! Examples:
//! ```text
//! gpu-aware-sim ablation --nodes 1 --gpus-per-node 8 --params 1.3e9
//! gpu-aware-sim ablation --nodes 8 --oversub 2 --format json
//! gpu-aware-sim scaling  --max-nodes 64 --oversub 4
//! ```
//! The `ablation` output mirrors what `bench/runner.py` produces on real GPUs,
//! so the same analysis scripts can consume either source.

use clap::{Parser, Subcommand, ValueEnum};
use gpu_aware_costmodel::{
    best_collective, step_time, tokens_per_sec, tune_joint, Collective, Knobs, ModelProfile,
    Topology, BUCKET_CHOICES_MB,
};
use serde::Serialize;
use std::fmt::Write;

#[derive(Clone, Copy, ValueEnum)]
enum OutputFormat {
    Csv,
    Json,
}

#[derive(Parser)]
#[command(name = "gpu-aware-sim", about = "obuka cost-model sweep simulator")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Sweep the ablation arms on one topology.
    Ablation(TopoArgs),
    /// Sweep baseline vs all-joint across cluster sizes.
    Scaling(ScalingArgs),
}

#[derive(Parser)]
struct TopoArgs {
    #[arg(long, default_value_t = 1)]
    nodes: u32,
    #[arg(long, default_value_t = 8)]
    gpus_per_node: u32,
    #[arg(long, default_value_t = 1.0)]
    oversub: f64,
    /// Parameter count (e.g. 1.3e9).
    #[arg(long, default_value_t = 1.3e9)]
    params: f64,
    /// Tokens per step per GPU.
    #[arg(long, default_value_t = 8192.0)]
    tokens: f64,
    /// Output format: csv | json
    #[arg(long, value_enum, default_value = "csv")]
    format: OutputFormat,
}

#[derive(Parser)]
struct ScalingArgs {
    #[arg(long, default_value_t = 64)]
    max_nodes: u32,
    #[arg(long, default_value_t = 4.0)]
    oversub: f64,
    #[arg(long, default_value_t = 1.3e9)]
    params: f64,
    #[arg(long, default_value_t = 8192.0)]
    tokens: f64,
    #[arg(long, value_enum, default_value = "csv")]
    format: OutputFormat,
}

#[derive(Serialize)]
struct ArmResult {
    arm: String,
    fp8: bool,
    ago: bool,
    tac: bool,
    collective: String,
    bucket_mb: f64,
    compute_ms: f64,
    comm_ms: f64,
    exposed_comm_ms: f64,
    step_ms: f64,
    tokens_per_sec: f64,
    speedup_vs_baseline: f64,
}

/// Canonical ablation arms (mirrors bench/experiments/ablation_8xh100.yaml).
const ARMS: &[(&str, &[&str], &str)] = &[
    ("baseline", &[], "independent"),
    ("tac", &["tac"], "independent"),
    ("ago", &["ago"], "independent"),
    ("fp8", &["fp8"], "independent"),
    ("tac+ago", &["tac", "ago"], "independent"),
    ("tac+fp8", &["tac", "fp8"], "independent"),
    ("ago+fp8", &["ago", "fp8"], "independent"),
    ("all-independent", &["tac", "ago", "fp8"], "independent"),
    ("all-joint", &["tac", "ago", "fp8"], "joint"),
];

/// Search the bucket size that minimizes step time for a *fixed* fp8/tac/collective.
fn best_bucket(
    topo: &Topology,
    model: &ModelProfile,
    fp8: bool,
    tac: bool,
    collective: Collective,
) -> f64 {
    let mut best_b = BUCKET_CHOICES_MB[0];
    let mut best_t = f64::INFINITY;
    for &b in &BUCKET_CHOICES_MB {
        let k = Knobs {
            fp8,
            fp8_grad_comm: fp8,
            ago: true,
            bucket_mb: b,
            tac,
            collective,
        };
        let t = step_time(topo, model, &k).total_s;
        if t < best_t {
            best_t = t;
            best_b = b;
        }
    }
    best_b
}

fn knobs_for(features: &[&str], planner: &str, topo: &Topology, model: &ModelProfile) -> Knobs {
    let fp8 = features.contains(&"fp8");
    let ago = features.contains(&"ago");
    let tac = features.contains(&"tac");

    // Cross-aware joint planning only matters when AGO + TAC are both present.
    if planner == "joint" && ago && tac {
        return tune_joint(topo, model, fp8, fp8);
    }

    let collective = if tac {
        best_collective(topo, model)
    } else {
        Collective::FlatRing
    };
    // Independent AGO is tuned in isolation: it assumes the default collective
    // (flat ring) and no FP8, so when deployed on TAC's collective with FP8 on
    // the bucket is mismatched -> the joint planner beats it.
    let bucket_mb = if ago {
        best_bucket(topo, model, false, false, Collective::FlatRing)
    } else {
        Knobs::default().bucket_mb
    };
    Knobs {
        fp8,
        fp8_grad_comm: fp8,
        ago,
        bucket_mb,
        tac,
        collective,
    }
}

fn collective_name(c: Collective) -> &'static str {
    match c {
        Collective::FlatRing => "flat_ring",
        Collective::Hierarchical => "hierarchical",
        Collective::Tree => "tree",
    }
}

fn run_ablation(topo: &Topology, model: &ModelProfile, tokens_per_step: f64) -> Vec<ArmResult> {
    let baseline_k = knobs_for(&[], "independent", topo, model);
    let baseline_tps = tokens_per_sec(topo, model, &baseline_k, tokens_per_step);

    ARMS.iter()
        .map(|(name, feats, planner)| {
            let k = knobs_for(feats, planner, topo, model);
            let st = step_time(topo, model, &k);
            let tps = tokens_per_sec(topo, model, &k, tokens_per_step);
            ArmResult {
                arm: name.to_string(),
                fp8: k.fp8,
                ago: k.ago,
                tac: k.tac,
                collective: collective_name(if k.tac {
                    k.collective
                } else {
                    Collective::FlatRing
                })
                .to_string(),
                bucket_mb: k.bucket_mb,
                compute_ms: st.compute_s * 1e3,
                comm_ms: st.comm_s * 1e3,
                exposed_comm_ms: st.exposed_comm_s * 1e3,
                step_ms: st.total_s * 1e3,
                tokens_per_sec: tps,
                speedup_vs_baseline: if baseline_tps > 0.0 {
                    tps / baseline_tps
                } else {
                    0.0
                },
            }
        })
        .collect()
}

fn ablation_csv(rows: &[ArmResult]) -> String {
    let mut out = String::new();
    writeln!(out, "arm,fp8,ago,tac,collective,bucket_mb,compute_ms,comm_ms,exposed_comm_ms,step_ms,tokens_per_sec,speedup_vs_baseline").expect("writing to a String cannot fail");
    for r in rows {
        writeln!(
            out,
            "{},{},{},{},{},{:.1},{:.3},{:.3},{:.3},{:.3},{:.1},{:.4}",
            r.arm,
            r.fp8,
            r.ago,
            r.tac,
            r.collective,
            r.bucket_mb,
            r.compute_ms,
            r.comm_ms,
            r.exposed_comm_ms,
            r.step_ms,
            r.tokens_per_sec,
            r.speedup_vs_baseline
        )
        .expect("writing to a String cannot fail");
    }
    out
}

fn main() {
    print!("{}", render(Cli::parse()));
}

fn render(cli: Cli) -> String {
    match cli.cmd {
        Cmd::Ablation(a) => {
            let topo = Topology {
                nodes: a.nodes,
                gpus_per_node: a.gpus_per_node,
                oversubscription: a.oversub,
                hw: Default::default(),
            };
            let model = ModelProfile::gpt(a.params as u64, a.tokens);
            let tokens_per_step = a.tokens * topo.world_size() as f64;
            let rows = run_ablation(&topo, &model, tokens_per_step);
            match a.format {
                OutputFormat::Json => {
                    serde_json::to_string_pretty(&rows).expect("serializable ablation rows") + "\n"
                }
                OutputFormat::Csv => ablation_csv(&rows),
            }
        }
        Cmd::Scaling(s) => {
            #[derive(Serialize)]
            struct ScaleRow {
                nodes: u32,
                gpus: u32,
                baseline_tps: f64,
                joint_tps: f64,
                joint_speedup: f64,
                joint_collective: String,
                joint_bucket_mb: f64,
            }
            let model = ModelProfile::gpt(s.params as u64, s.tokens);
            let mut rows = Vec::new();
            let mut n = 1u32;
            while n <= s.max_nodes {
                let topo = if n == 1 {
                    Topology::single_node(8)
                } else {
                    Topology::multi_node(n, s.oversub)
                };
                let tokens_per_step = s.tokens * topo.world_size() as f64;
                let base = knobs_for(&[], "independent", &topo, &model);
                let joint = tune_joint(&topo, &model, true, true);
                let b_tps = tokens_per_sec(&topo, &model, &base, tokens_per_step);
                let j_tps = tokens_per_sec(&topo, &model, &joint, tokens_per_step);
                rows.push(ScaleRow {
                    nodes: n,
                    gpus: topo.world_size(),
                    baseline_tps: b_tps,
                    joint_tps: j_tps,
                    joint_speedup: if b_tps > 0.0 { j_tps / b_tps } else { 0.0 },
                    joint_collective: collective_name(joint.collective).to_string(),
                    joint_bucket_mb: joint.bucket_mb,
                });
                n = if n == 1 { 2 } else { n * 2 };
            }
            match s.format {
                OutputFormat::Json => {
                    serde_json::to_string_pretty(&rows).expect("serializable scaling rows") + "\n"
                }
                OutputFormat::Csv => {
                    let mut out = String::new();
                    writeln!(out, "nodes,gpus,baseline_tps,joint_tps,joint_speedup,joint_collective,joint_bucket_mb").expect("writing to a String cannot fail");
                    for r in &rows {
                        writeln!(
                            out,
                            "{},{},{:.1},{:.1},{:.4},{},{:.1}",
                            r.nodes,
                            r.gpus,
                            r.baseline_tps,
                            r.joint_tps,
                            r.joint_speedup,
                            r.joint_collective,
                            r.joint_bucket_mb
                        )
                        .expect("writing to a String cannot fail");
                    }
                    out
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unknown_formats() {
        for cmd in ["ablation", "scaling"] {
            let Err(error) = Cli::try_parse_from(["gpu-aware-sim", cmd, "--format", "jsno"]) else {
                panic!("unexpectedly accepted jsno for {cmd}");
            };
            assert_eq!(error.kind(), clap::error::ErrorKind::InvalidValue);
            assert_eq!(error.exit_code(), 2);
        }
    }

    #[test]
    fn renders_json_and_defaults_to_csv() {
        for (cmd, field) in [("ablation", "arm"), ("scaling", "nodes")] {
            let json =
                render(Cli::try_parse_from(["gpu-aware-sim", cmd, "--format", "json"]).unwrap());
            let rows: Vec<serde_json::Value> = serde_json::from_str(&json).unwrap();
            assert!(rows[0].get(field).is_some());
            let default = render(Cli::try_parse_from(["gpu-aware-sim", cmd]).unwrap());
            let csv =
                render(Cli::try_parse_from(["gpu-aware-sim", cmd, "--format", "csv"]).unwrap());
            assert_eq!(default, csv);
            assert_eq!(csv.split(',').next(), Some(field));
        }
    }
}
