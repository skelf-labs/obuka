# Changelog

All notable changes to obuka are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once it
reaches 1.0.

## [Unreleased]

## [0.1.0] — 2026-06-11

First public release. Establishes the obuka coordinator + agent + Python
SDK as a working, end-to-end-validated control plane for co-tuning DDP
training jobs across TAC, AGO, and FP8 — anchored to measured numbers
(1.16× FP8 on 1× H100, 2.51× all-features-stacked on 8× RTX 4090) rather
than aspirational ones.

### Added
- `docs/compatibility.md`: tested GPU + image + distributed-config matrix,
  plus an explicit list of known limitations (shared vast.ai hosts,
  `nn.MultiheadAttention` Q/K/V being a `Parameter` not a `Linear`, default
  joint-planner model profile, ROCm FP8 being simulation-only, FSDP overlap
  not yet wired, etc.).
- `Fp8Manager.wrap_model` now refuses FP8 on hardware below SM 8.9 (Ada /
  Hopper) up-front with a single warning, rather than letting Transformer
  Engine raise "Device compute capability 8.9 or higher required for FP8
  execution" mid-step. The skip reason lands on `model._obuka_fp8_skip_reason`
  so a downstream training script can tell whether FP8 actually engaged.
- `obuka-bench run --image <image>` now correctly surfaces in dry-run preview
  even when `VAST_API_KEY` is unset — previously the no-creds path silently
  discarded all `--image` / `--gpu-name` / `--num-gpus` overrides, so the
  preview lied about what `vastai create` would actually run.
- `crates/costmodel`: shared analytical step-time model encoding the FP8 ↔
  bucket-size ↔ topology couplings. 6 unit tests, including a strict assertion
  that joint planning beats independent under coupling.
- `crates/sim`: discrete sweep simulator binary. Produces the predicted
  ablation + scaling numbers (e.g. 64-GPU/2× oversub: all-independent 6.26× vs
  all-joint 6.72×). Shares the cost model with the JointPlanner.
- `crates/coordinator/src/planner/joint.rs`: `JointPlanner` co-tunes the AGO
  bucket via the cost model. Wired into `state.rs:trigger_replan`. End-to-end
  test asserts the AGO plan's bucket comes from the joint decision and that
  the ablation knob (`set_joint_enabled(false)`) changes the result.
- Per-feature `enabled` flag in `TacConfig`/`AgoConfig`/`Fp8Config` for clean
  ablation toggling.
- `bench/`: vast.ai + S3 experiment harness. Dry-run-by-default, budget cap,
  per-instance max-lifetime, guaranteed-teardown reaper (label-filtered to
  never touch unrelated workloads on the same account). Live-fire validated
  against vast.ai + Backblaze B2.
- Python SDK fixes that make `register_comm_hook` actually work on PyTorch 2.4:
  - `bucket` parameter annotation set to `dist.GradBucket` (the class, not a
    string) before registering.
  - Return annotation set to `torch.futures.Future[torch.Tensor]`.
  - `__name__` (class attr) and `__qualname__` (instance attr — class doesn't
    fall through) on the hook.
  - `AgoConfig.enabled` field that the hook reads at call time.
  - Hook return future correctly unwrapped with `.then(f => f.value()[0])`.
- Python SDK `bucket_cap_mb_from_config()` helper so DDP's bucket cap matches
  the joint-planned size; `nccl_env_from_plan()` so TAC translates into NCCL
  algorithm/topology env that the runner sets before `init_process_group`.
- CI overhaul: `cargo fmt`, `cargo clippy -D warnings`, `cargo check`,
  `cargo test`, release build artefacts, Python `ruff` + `pytest`, and a
  bench dry-run smoke. All required to merge.
- OSS hygiene: `LICENSE`, `CONTRIBUTING.md`, `SECURITY.md`, this file.

### Changed
- Coordinator state now defaults to joint planning on (`joint_enabled: true`);
  it can be flipped per-run for ablation.
- Bundle (`bench/obuka_bench/package.py`) includes `tests/` and
  `dashboard/dist/` — `cargo build --workspace` fails on the instance without
  them.
- `onstart.sh` installs `pkg-config` + `libssl-dev` + `cmake` before
  `cargo build` (the pytorch base image is missing them and `openssl-sys`
  won't build without them).

### Fixed
- Pre-existing build break: `dashboard/dist/` placeholder so the coordinator's
  rust-embed derive has a folder to embed.
- vast.ai harness: `vastai destroy instance` is interactive — without `-y`
  the controller silently aborts while logging "destroyed" and the instance
  keeps running. Now always passes `-y`.
- vast.ai harness: `vastai create instance` does not auto-start. Now calls
  `vastai start instance` explicitly.

### Security
- All vast.ai instances are labelled `obuka-<arm>-<run>`; the reaper only
  destroys instances carrying that label, so the harness cannot accidentally
  affect unrelated workloads on the same account.
- Object-storage keys are sandboxed under a configurable `HETZNER_S3_PREFIX`
  (default empty; recommended: `obuka`).
