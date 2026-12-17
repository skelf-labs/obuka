#!/usr/bin/env bash
# Replays .github/workflows/ci.yml (obuka) job by job on this host.
# usage: bash receipts/ci/run-ci-local.sh <fresh clone>   (JOBS=<n> cargo jobs, TC=<toolchain>; needs rustup, uv, libclang/libssl/pkg-config/cmake)
set -uo pipefail
cd "$1"
export CARGO_TERM_COLOR=never RUSTFLAGS=-Dwarnings CARGO_BUILD_JOBS=${JOBS:-4}
TC=${TC:-1.100.1}
rc=0
step() { echo; echo "-- $*"; "$@"; local r=$?; echo "   [exit $r]"; [ $r -eq 0 ] || rc=1; return 0; }
echo "toolchain: $(rustc +$TC --version) / $(cargo +$TC --version)"
mkdir -p dashboard/dist
[ -f dashboard/dist/index.html ] || echo '<!doctype html><body>placeholder</body>' > dashboard/dist/index.html
echo "== job check ==";  step cargo +$TC check --workspace --all-targets
echo "== job clippy =="; step cargo +$TC clippy --workspace --all-targets -- -D warnings
echo "== job fmt ==";    step cargo +$TC fmt --all --check
echo "== job test ==";   step cargo +$TC build --workspace --bins
                         step cargo +$TC test --workspace --no-fail-fast -- --test-threads=1
echo "== job build ==";  step cargo +$TC build --release --workspace
ls -la target/release/gpu-aware-coordinator target/release/gpu-aware-agent target/release/gpu-aware-sim || rc=1
echo "== job python (Python 3.11) =="
uv venv -q -p 3.11 .venv-py && . .venv-py/bin/activate && python --version
step uv pip install -q pytest "ruff==0.17.*"
step uv pip install -q -e python/
step uv pip install -q --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"
echo "resolved: $(uv pip freeze | grep -iE '^(ruff|pytest|torch)==' | tr '\n' ' ')"
step ruff check python/gpu_aware/
step pytest python/tests/ -v
deactivate
echo "== job bench-dry-run (Python 3.11) =="
uv venv -q -p 3.11 .venv-bench && . .venv-bench/bin/activate
step uv pip install -q -e bench/
step obuka-bench package
step obuka-bench run bench/experiments/smoke_1gpu.yaml --budget 5 --max-lifetime 30
deactivate
echo; echo "OVERALL: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc
