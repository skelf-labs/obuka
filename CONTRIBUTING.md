# Contributing to obuka

Thanks for your interest. This document is the short version of how the project
is built, tested, and how to land a change cleanly.

## Where to start

- Browse the [good first issues](https://github.com/skelf-labs/obuka/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22).
  Each one names the files and lines at a commit, what "done" looks like, and a
  size (S/M/L). None of them needs a GPU.
- Comment on an issue to claim it; it's yours. If you get stuck, say so in the
  issue and we will help.
- The research reruns (repeat seeds, no-op controls, single-feature arms) are
  labelled `help wanted` and `benchmark`. They need rented GPUs; read
  [CLAIMS.md](CLAIMS.md) and `bench/README.md` first, and open the issue
  before spending money so the run plan can be agreed.
- Every change that a user could notice gets a line in
  [CHANGELOG.md](CHANGELOG.md) under `## [Unreleased]`.

## Repository layout

```
crates/
  common/        shared types + config schemas
  protocol/      wire-format messages + plan structs
  coordinator/   the fault-tolerant control plane (Raft, sled, NNG, HTTP API)
  agent/         per-node daemon: topology discovery, NNG client, Python FFI
  costmodel/     shared analytical step-time model (the planner ↔ simulator SOT)
  sim/           discrete sweep simulator (binary)
python/          Python SDK that wraps coordinator/agent plans for PyTorch DDP/FSDP
bench/           vast.ai + S3 experiment harness (rented GPUs)
receipts/        measured run JSON, simulator projections, CI logs, SHA256s
dashboard/       Vue dashboard (optional; coordinator embeds the built dist/)
tests/           integration + e2e + load tests
docs/            design docs, deployment, security, troubleshooting
examples/        runnable examples (basic_training, distributed_training, fp8_training)
documentation/   the docs site (mkdocs-material)
```

## Local development

You need:
- Rust **1.100.1**, pinned in `rust-toolchain.toml` (rustup installs it on first `cargo` run)
- Python ≥ 3.10
- Linux build deps: `libclang-dev libssl-dev pkg-config cmake`

```bash
# One-time
sudo apt-get install -y libclang-dev libssl-dev pkg-config cmake
./scripts/doctor.sh           # checks the toolchain and build libraries
# Optional: build the Vue dashboard so the coordinator embeds it. Without
# dashboard/dist the coordinator serves a built-in fallback page.
# (cd dashboard && npm ci && npm run build)

# Build + test the whole workspace
cargo fmt --all --check       # style
cargo clippy --workspace --all-targets -- -D warnings   # lints (treated as errors in CI)
cargo test --workspace        # unit + integration + e2e

# Python SDK
pip install -e python/[dev]
cd python && pytest tests/ -v
ruff check gpu_aware/

# Bench harness (offline dry-run; cannot spend money without --live)
pip install -e bench/
obuka-bench run bench/experiments/smoke_1gpu.yaml --budget 5 --max-lifetime 30
```

The `bench/runner.py` only runs on a GPU instance; the controller in
`bench/obuka_bench/` runs on your laptop. To validate end-to-end without GPU
access, run dry-run (the default; `--live` is required to actually provision).

## CI

`.github/workflows/ci.yml` runs on every PR:

- `cargo fmt --all --check`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo check --workspace --all-targets`
- `cargo test --workspace`
- `cargo build --release --workspace` (artifact-uploads coordinator/agent/sim)
- Python: `ruff check`, `pytest python/tests/`
- Bench: `obuka-bench package` + dry-run sweep

A PR cannot merge while any of these are red.

## Style

- **Rust**: `rustfmt` defaults; `clippy` warnings-as-errors. Prefer named
  fields over positional struct construction. No `unwrap()` in non-test
  code without a comment explaining why it can't fail.
- **Python**: `ruff` with the project config; type hints throughout; the SDK
  must remain importable on CPU (lazy-import `torch`).

## Commits

Small, focused, with a one-line subject + a paragraph that explains *why*.
Reference issues with `Fixes #N` or `Refs #N`.

## Where the design lives

- High-level: [`README.md`](README.md) and [`docs/overview.md`](docs/overview.md)
- System: [`docs/system-architecture.md`](docs/system-architecture.md)
- The three optimizations: [`docs/topology-aware-comms.md`](docs/topology-aware-comms.md),
  [`docs/async-gradient-overlap.md`](docs/async-gradient-overlap.md),
  [`docs/fp8-unification.md`](docs/fp8-unification.md)
- The joint planner + cost model: `crates/costmodel/src/lib.rs` and
  `crates/coordinator/src/planner/joint.rs`

## Reporting security issues

See [SECURITY.md](SECURITY.md). Don't open public issues for vulnerabilities.

## Code of conduct

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

By contributing you agree your contributions are licensed under the MIT
license (see [LICENSE](LICENSE)).
