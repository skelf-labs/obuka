<!-- One-line summary in the PR title, please. -->

## What this changes
<!-- The "why" matters more than the "what" — diffs already show the what. -->

## How it was tested
- [ ] `cargo fmt --all --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test --workspace`
- [ ] `pytest python/tests/`
- [ ] `obuka-bench run bench/experiments/smoke_1gpu.yaml` (dry-run preview)
- [ ] On real GPU(s) (describe hardware + commands)

## Risk
<!-- What could break if this is wrong? Is there a feature flag? -->

## Notes for reviewers
<!-- Anything tricky, deliberate tradeoffs, or "I know, but..." -->

## Checklist
- [ ] Updated `CHANGELOG.md` under `[Unreleased]`
- [ ] Updated relevant docs in `docs/` if behaviour changed
- [ ] No new `unwrap()` in non-test code (or each has a comment justifying it)
- [ ] No secrets / credentials in committed code

<!-- "Fixes #N" / "Refs #N" to auto-link. -->
