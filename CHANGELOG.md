# Changelog

All notable changes to obuka are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once it
reaches 1.0.

## [Unreleased]

### Fixed
- Coordinator: the `[tac]`, `[ago]` and `[fp8]` `enabled` flags are honoured, and the joint planner only assumes FP8 when FP8 is enabled (#27)

## [0.2.0] - 2026-12-24

**Breaking:** Python 3.10 is no longer supported. The SDK (`python/`) and the bench
harness (`bench/`) now require Python 3.11 or newer (see Removed). This release also
fixes the AGO comm hook, which summed gradients across ranks instead of averaging
them (see Fixed); runs that used it with more than one rank saw gradients scaled by
the world size.

### Added
- Documentation site at https://skelf-labs.github.io/obuka/, built from
  `documentation/` by `.github/workflows/docs.yml` (`mkdocs build --strict` on
  every pull request, deployed from `main`; MkDocs, Material and mkdocstrings
  hash-pinned in `documentation/requirements-lock.txt`). It adds a generated
  Python API page (mkdocstrings over `python/gpu_aware`), a Rust crates page,
  and Claims, What doesn't work yet, Changelog and Contributing pages rendered
  from `CLAIMS.md`, the README, `CHANGELOG.md` and `CONTRIBUTING.md` by
  `documentation/hooks/repo_pages.py`. A banner on every page says that each
  GPU measurement is a single run against an FP32/TF32 baseline. The home page,
  "Where it fits" and "Economics & ROI" now use the README's wording and drop
  numbers that are not in `CLAIMS.md` (unmeasured multiplier bands, the
  worked cost example, coordinator running costs), and the container sections
  say the images are not public yet. `site_url` points at the new site instead
  of the never-published Read the Docs address.
- `CITATION.cff` has the documentation site as `url`; the README has a docs
  badge, links to the site, and a "More from Skelf Labs" section.
- SDK: a PyTorch Lightning callback (`gpu_aware.integrations.lightning.ObukaCallback`)
  and a Hugging Face `Trainer` callback (`gpu_aware.integrations.hf.ObukaTrainerCallback`)
  that apply obuka plans (TAC environment before the process group, FP8 swap before
  the optimizer, DDP bucket cap and AGO comm hook at the DDP wrap) and record in
  `feature_status` what engaged and why the rest was skipped. Optional extras
  `lightning` and `hf`; CPU examples `examples/lightning_cpu.py` and
  `examples/hf_trainer_cpu.py` (one process or two gloo ranks under `torchrun`);
  guide `documentation/docs/adoption/framework-callbacks.md`. CI tests both on CPU
  with the mock agent; the GPU path has not been run yet (#39)

### Fixed
- SDK: the AGO comm hook summed gradients across ranks instead of averaging them,
  so with N ranks every gradient was N times larger than under DDP's default hook
  (a comm hook replaces DDP's built-in averaging). It now divides by the world size
  first; a 2-rank gloo test checks it against plain DDP. Throughput numbers are
  unaffected; AGO arms trained with AdamW were only marginally affected (Adam is
  close to invariant to a constant gradient scale)

### Changed
- The README links the integrations and the contributor track near the top.
- `bench/`: the vast.ai CLI (`vastai`) moved from the harness's dependencies to
  an optional `vastai` extra. Install it with `pip install -e 'bench[vastai]'`
  or, in `bench/`, `uv sync --extra vastai`; that installs vastai 1.15.0, as
  before (see Security for its pillow and cryptography versions). A plain
  `pip install -e bench` (enough for dry-runs, and what CI uses) no longer
  installs pillow or cryptography at all: every vastai release pins
  `pillow==12.2.0` and `cryptography==49.0.0` (or older), below their security
  fixes. Nothing was removed; live runs, `status` and `reap` need the extra,
  and the error when the CLI is missing now says how to install it.

### Removed
- Python 3.10 is no longer supported (end of life). The SDK (`python/`) and the
  bench harness (`bench/`) now require Python 3.11 or newer; CI already ran on
  3.11.

### Security
- `bench/`: the `vastai` extra now locks pillow 13.0.0 and cryptography 51.0.1
  instead of vastai's exact `pillow==12.2.0` / `cryptography==49.0.0` pins,
  through `[tool.uv] override-dependencies` in `bench/pyproject.toml` (the
  comment there says why). Read from the vastai 1.15.0 wheel: it never imports
  `cryptography` (its serverless code uses pycryptodome), and imports PIL only
  in `vastai/pdf/vast_pdf.py`, the invoice PDF renderer, which no other module
  or CLI command imports. No other locked package caps either library. The
  extra's floor is now `vastai>=1.15.0` so the resolver cannot fall back to an
  old release; it still locks vastai 1.15.0. `uv sync --extra vastai` gives the
  same `vastai --help` as before. The override is uv-only: `pip install -e
  'bench[vastai]'` still installs vastai's pinned versions.
- `python/uv.lock` and `bench/uv.lock` re-resolved for Python 3.11+. The lock
  no longer carries a Python-3.10-only fork, so `filelock` resolves to 4.6.1
  everywhere instead of 4.1.0 on 3.10 (which had the published `filelock`
  advisories fixed in 4.2.1 and 4.3.0).

## [0.1.2] — 2026-12-24

A dependency security update. No code or behaviour change.

### Security
- `dashboard/`: Vite updated from 5.4.21 to 8.4.4, which carries the fixes for
  the Vite advisories Dependabot reported against 5.4.x
  ([#11](https://github.com/skelf-labs/obuka/pull/11)). Vite is the dashboard's
  build and dev-server tool; the coordinator embeds the built `dashboard/dist`.

## [0.1.1] — 2026-12-23

The public-release cleanup. No feature was removed; the measured numbers are
unchanged, but every one now links to a file in this repository and carries
its caveats.

### Added
- `receipts/`: the run JSON behind every measured number (2.51×, 1.16×,
  1.10×, the 0.70× joint-planner arm and the 0.996× AGO null result), the
  simulator projections, local CI replay logs, `SHA256SUMS` and provenance
  (`receipts/SOURCES.md`). A fresh `gpu-aware-sim` run reproduces the 6.72×
  projection exactly.
- `CLAIMS.md`: every number in the README and docs with its evidence file,
  command, commit and hardware, including design targets marked as never
  measured.
- README "What doesn't work yet": single runs (n = 1 per arm) on hosts with
  ±10–30% step-time noise, the unattributed 2.51×, the 0.70× joint-planner
  run, the 0.996× AGO null result, simulated AMD FP8, FSDP overlap being a
  no-op, no multi-node run, and security defaults. A code read for this
  release added four more: the baselines run in FP32/TF32 rather than BF16,
  the benchmark model is synthetic, the agent cannot parse the
  coordinator's plans (so TAC rings and AGO buckets do not reach the SDK),
  and the bench "independent"/"joint" planner label never reaches the
  coordinator.
- A three-command CPU quickstart (`scripts/doctor.sh`, then `gpu-aware-sim`),
  tested from a fresh public clone (`receipts/ci/2026-12-23-quickstart-cpu-d63f974.log`),
  and a full local CI replay at 0.1.1 (`receipts/ci/2026-12-23-d63f974.log`).
- `CITATION.cff`, `rust-toolchain.toml` (Rust 1.100.1), `uv.lock` for
  `python/` and `bench/`, a Scorecard workflow, issue forms (bug, feature,
  benchmark result) and a "Where to start" section in `CONTRIBUTING.md`.
- Logo (`docs/assets/logo.svg`) and Skelf Labs branding in the README.

### Changed
- A fresh clone builds without the `dashboard/dist` placeholder: the
  coordinator embeds the dashboard with `rust-embed`'s `allow_missing` and
  serves its built-in fallback page when the Vue bundle is not built. CI,
  the Dockerfile and the docs no longer create a placeholder.
- The release workflow builds binaries on a tag push and publishes container
  images only when run by hand, so a GitHub release never pushes images by
  itself. All workflow actions are pinned to full commit SHAs.
- FP8 docs no longer claim cross-vendor support: real FP8 runs only on NVIDIA
  Ada/Hopper; the AMD path is simulated with no speedup and there is no
  Intel path.
- Security reports and code-of-conduct reports go through GitHub private
  vulnerability reporting instead of email.
- Copyright is "the Skelf Labs contributors"; version 0.1.1 across the Rust
  workspace, the Python SDK, the Helm chart and `CITATION.cff`.

### Fixed
- Flaky integration tests: the tests wait for a Raft leader and retry
  coordinator startup when the port is taken.
- With a placeholder `dashboard/dist/index.html` the coordinator used to
  serve an empty page instead of its fallback dashboard.
- Clippy lints new in Rust 1.100, ruff errors in the Python SDK, and a CI
  workflow that did not parse.

### Security
- `cargo update` clears 11 of 13 RustSec advisories in the locked
  dependencies. Dependabot opens grouped monthly updates.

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

[Unreleased]: https://github.com/skelf-labs/obuka/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/skelf-labs/obuka/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/skelf-labs/obuka/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/skelf-labs/obuka/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/skelf-labs/obuka/releases/tag/v0.1.0
