# Rust crates

The Rust workspace is not published to crates.io, so there is no docs.rs page.
Build the API documentation for every crate locally from a clone:

```bash
git clone https://github.com/skelf-labs/obuka.git && cd obuka
./scripts/doctor.sh                # checks Rust and the build libraries
cargo doc --workspace --no-deps --open
```

| Crate | Path | What it is |
|---|---|---|
| `gpu-aware-coordinator` | [`crates/coordinator/`](https://github.com/skelf-labs/obuka/tree/main/crates/coordinator) | Coordinator binary: Raft consensus, planners (TAC, AGO, FP8, joint), HTTP API, embedded dashboard |
| `gpu-aware-agent` | [`crates/agent/`](https://github.com/skelf-labs/obuka/tree/main/crates/agent) | Per-node agent binary: GPU discovery, NNG link to the coordinator, IPC server for the SDK |
| `gpu-aware-common` | [`crates/common/`](https://github.com/skelf-labs/obuka/tree/main/crates/common) | Shared types and config |
| `gpu-aware-protocol` | [`crates/protocol/`](https://github.com/skelf-labs/obuka/tree/main/crates/protocol) | NNG protocol messages and plans |
| `gpu-aware-costmodel` | [`crates/costmodel/`](https://github.com/skelf-labs/obuka/tree/main/crates/costmodel) | Analytical step-time model shared by the joint planner and the simulator |
| `gpu-aware-sim` | [`crates/sim/`](https://github.com/skelf-labs/obuka/tree/main/crates/sim) | `gpu-aware-sim`: CPU-only sweep simulator that produces the projections |

The HTTP and NNG interfaces are described in [API Reference](../development/api-reference.md).
