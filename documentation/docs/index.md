# obuka

**Makes multi-GPU PyTorch training faster and lighter on memory without changing model code.**

obuka is a communication and precision layer for large-scale training. A
fault-tolerant Rust control plane (a coordinator per cluster, an agent per node)
plans three things that PyTorch DDP/FSDP users normally tune separately: which
collective algorithm and topology to use (TAC), how gradient communication
overlaps with backprop (AGO), and which layers run in FP8. A Python SDK applies
the plan inside your training loop. There is also a rented-GPU benchmark
harness, a CPU-only simulator and a web dashboard.

!!! warning "Read this first"
    Every GPU measurement is **one run per arm** on a rented, shared host, where
    we have seen ±10–30% step-time noise between runs. None has a repeat, a
    spread or a no-op control, and the baseline arms run in FP32/TF32, not BF16.
    At the current commit the coordinator's TAC and AGO plans do not reach the
    SDK. Read [Claims](project/claims.md) and
    [What doesn't work yet](project/limitations.md) before relying on any number.

<div class="grid cards" markdown>

-   :material-clock-fast:{ .lg .middle } __Get started in minutes__

    ---

    Run the cost-model simulator on a CPU with no GPU, then build the
    coordinator and agent from source and wire the SDK into your training
    loop.

    [:octicons-arrow-right-24: Quickstart](getting-started/quickstart.md)

-   :material-chart-line:{ .lg .middle } __Single runs, with receipts__

    ---

    **2.51× training throughput and −20% peak memory** on 8× RTX 4090 (PCIe),
    gpt-350m, with all three features requested against plain PyTorch DDP in
    FP32. One run per arm, not attributed to any one feature; the same
    features under the joint planner measured 0.70× on a different host.

    [:octicons-arrow-right-24: Measured results](reference/measured-results.md)

-   :material-target:{ .lg .middle } __Does it fit your stack?__

    ---

    You're running PyTorch DDP/FSDP on ≥ 8 GPUs and want to keep your
    framework. See the adoption checklist before committing engineering
    time.

    [:octicons-arrow-right-24: Adoption](adoption/index.md)

-   :material-shield-check:{ .lg .middle } __Control plane__

    ---

    Raft-backed coordinator with sled persistence, Ed25519-signed plans,
    NNG IPC, Prometheus metrics, label-filtered teardown in the bench
    harness. The HTTP write API is unauthenticated unless
    `coordinator.api_key` is set.

    [:octicons-arrow-right-24: Operations](operations/deployment.md)

</div>

## Why obuka?

PyTorch DDP, FSDP, and Transformer Engine all expose knobs that affect each
other: bucket size depends on the collective algorithm, the optimal
collective depends on per-message size, FP8 changes the compute-vs-comm
ratio. Production stacks tune each in isolation because the *abstractions* are
separated, not because the axes are. obuka's joint planner co-optimises
`(bucket_size, collective, fp8_placement)` against a shared cost model and
distributes signed plans to per-node agents. The Python SDK applies the plan
via standard hooks (`register_comm_hook`, `DDP(bucket_cap_mb=…)`,
`te.fp8_autocast`).

A single cost model serves both the planner and an offline simulator
(`gpu-aware-sim`), so the planner's choice for your cluster is the same
choice the simulator predicts. You can re-run the simulator on the same
cluster spec to audit any number we report.

## What obuka co-tunes

| Knob | Lives where today | obuka co-tunes against |
|---|---|---|
| Collective algorithm (`NCCL_ALGO`, ring/hierarchical/tree) | Cluster operator picks per deployment | gradient volume + topology + bucket size + FP8 |
| `bucket_cap_mb` (DDP) / `forward_prefetch` (FSDP) | Tuning notebook, set once per model | collective choice + FP8 byte-volume |
| FP8 precision (`te.fp8_autocast`) | Per-model toggle | bucket + collective re-tuning to match new compute/comm ratio |

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Coordinator   │────▶│     Agent       │────▶│  Python SDK     │
│  (Raft, sled,   │     │  (1 per node,   │     │  (DDP hooks,    │
│   HTTP + NNG)   │     │   discovery)    │     │   te.Linear)    │
└─────────────────┘     └─────────────────┘     └─────────────────┘
        :8080                   :9000               IPC socket
```

- **Coordinator** discovers topology from agent heartbeats, runs the joint
  planner, signs each plan, and exposes a versioned HTTP API.
- **Agent** runs one per node, discovers local GPUs and NICs from
  `/proc` + `/sys`, forwards plans to the SDK via NNG IPC.
- **Python SDK** sets NCCL env from the TAC plan *before*
  `init_process_group`, passes `bucket_cap_mb` to DDP from the AGO plan,
  and swaps `nn.Linear` → `te.Linear` from the FP8 plan.

## Try it on a CPU (no GPU needed)

```bash
git clone https://github.com/skelf-labs/obuka.git && cd obuka
./scripts/doctor.sh                       # checks Rust, cargo, and the build libraries
cargo run --release -p gpu-aware-sim -- ablation --nodes 8 --oversub 2 --params 1.3e9
```

The last command prints the cost model's projected speedup for each feature combination
on a 64-GPU, 2× oversubscribed cluster (all-joint: 6.72×). These are projections, not
measurements.

## Quick install

=== "Build from source"

    ```bash
    git clone https://github.com/skelf-labs/obuka.git && cd obuka
    ./scripts/doctor.sh   # checks Rust, cargo and the build libraries
    cargo build --release --workspace
    ```

=== "Python SDK only"

    ```bash
    pip install -e python/        # the SDK
    pip install transformer-engine # optional, for FP8 on Ada/Hopper
    ```

=== "Pre-built containers"

    The images are **not public yet**, so these pulls fail for now; build
    from source instead.

    ```bash
    docker pull ghcr.io/skelf-labs/obuka-coordinator:latest
    docker pull ghcr.io/skelf-labs/obuka-agent:latest
    docker pull ghcr.io/skelf-labs/obuka-sim:latest   # offline simulator, no GPU
    ```

## Next steps

<div class="grid cards" markdown>

-   [:material-rocket-launch: **Quickstart**](getting-started/quickstart.md)

    Your first end-to-end run

-   [:material-clipboard-check: **Adoption checklist**](adoption/integration-checklist.md)

    One-sprint integration plan

-   [:material-scale-balance: **vs DeepSpeed / Megatron / raw NCCL**](adoption/comparison.md)

    Where obuka adds something they don't

-   [:material-database: **Measured results**](reference/measured-results.md)

    Every number on this site traces here

</div>

## More from Skelf Labs

- [numaperf](https://github.com/skelf-labs/numaperf) ([docs](https://skelf-labs.github.io/numaperf/)): a NUMA-first runtime for latency-critical Rust applications.
- [gpuemu](https://github.com/skelf-labs/gpuemu) ([docs](https://skelf-labs.github.io/gpuemu/)): a GPU-less correctness oracle that catches silently-wrong deep-learning kernels before production.
- [smid](https://github.com/skelf-labs/smid) ([docs](https://skelf-labs.github.io/smid/)): compiles one fixed LLM deployment into an immutable .smid bundle and measures it against tuned vLLM.
- [gpuabi](https://github.com/skelf-labs/gpuabi) ([docs](https://skelf-labs.github.io/gpuabi/)): a small, versioned C++ interface between LLM serving front-ends and a GPU-resident inference loop (pre-alpha).
- Questions, ideas and show-and-tell: [Skelf Labs discussions](https://github.com/orgs/skelf-labs/discussions)
