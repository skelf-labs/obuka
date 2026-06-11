# obuka

A control plane that co-tunes three knobs PyTorch DDP/FSDP users normally
tune in isolation — collective topology, gradient overlap, and FP8
precision — and pushes the resulting plan to a Python SDK that wraps the
training loop. Drop-in: no model code changes, no framework migration.

<div class="grid cards" markdown>

-   :material-clock-fast:{ .lg .middle } __Get started in minutes__

    ---

    Install the coordinator + agent, wire the SDK into your training loop,
    and run a smoke test on one GPU. ~5 minutes if you use the pre-built
    container.

    [:octicons-arrow-right-24: Quickstart](getting-started/quickstart.md)

-   :material-chart-line:{ .lg .middle } __Real numbers__

    ---

    **1.16×** measured FP8 speedup on 1×H100 SXM. **2.51×** total speedup on
    8×RTX 4090 with TAC + AGO + FP8 enabled. **−14 to −20%** peak memory.
    Run IDs and JSON archives in
    [Measured results](reference/measured-results.md).

    [:octicons-arrow-right-24: Features](features/index.md)

-   :material-target:{ .lg .middle } __Does it fit your stack?__

    ---

    You're running PyTorch DDP/FSDP on ≥ 8 GPUs and want to keep your
    framework. See the adoption checklist before committing engineering
    time.

    [:octicons-arrow-right-24: Adoption](adoption/index.md)

-   :material-shield-check:{ .lg .middle } __Production posture__

    ---

    Raft-backed coordinator with sled persistence, Ed25519-signed plans,
    NNG IPC, Prometheus metrics, label-filtered teardown in the bench
    harness. Container images on GHCR.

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

## Quick install

=== "Pre-built containers"

    ```bash
    docker pull ghcr.io/skelf-research/obuka-coordinator:latest
    docker pull ghcr.io/skelf-research/obuka-agent:latest
    docker pull ghcr.io/skelf-research/obuka-sim:latest   # offline simulator, no GPU
    ```

=== "Build from source"

    ```bash
    git clone https://github.com/Skelf-Research/obuka.git && cd obuka
    sudo apt-get install -y libclang-dev libssl-dev pkg-config cmake
    mkdir -p dashboard/dist && echo '<!doctype html>' > dashboard/dist/index.html
    cargo build --release --workspace
    ```

=== "Python SDK only"

    ```bash
    pip install -e python/        # the SDK
    pip install transformer-engine # optional, for FP8 on Ada/Hopper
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
