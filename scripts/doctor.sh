#!/usr/bin/env bash
# Check the toolchain needed to build and test obuka from source.
# Prints versions; exits non-zero if something required is missing.
set -uo pipefail
cd "$(dirname "$0")/.."
missing=0
ok()   { printf '  %-12s %s\n' "$1" "$2"; }
miss() { printf '  %-12s MISSING: %s\n' "$1" "$2"; missing=1; }

echo "Rust (pinned in rust-toolchain.toml: $(sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)):"
if command -v cargo >/dev/null 2>&1; then
  ok cargo "$(cargo --version 2>&1)"
  ok rustc "$(rustc --version 2>&1)"
else
  miss cargo "install rustup from https://rustup.rs (it reads rust-toolchain.toml)"
fi

echo "Build libraries (coordinator/agent; not needed for gpu-aware-sim):"
command -v pkg-config >/dev/null 2>&1 && ok pkg-config "$(pkg-config --version)" || miss pkg-config "apt install pkg-config"
command -v cmake >/dev/null 2>&1 && ok cmake "$(cmake --version | head -1)" || miss cmake "apt install cmake"
if pkg-config --exists openssl 2>/dev/null; then ok openssl "$(pkg-config --modversion openssl)"; else miss openssl "apt install libssl-dev"; fi
clang_lib=$(ls /usr/lib/llvm-*/lib/libclang*.so* /usr/lib/x86_64-linux-gnu/libclang*.so* /usr/lib64/libclang*.so* 2>/dev/null | head -1)
if [ -n "$clang_lib" ]; then
  ok libclang "$clang_lib"
else
  miss libclang "apt install libclang-dev"
fi

echo "Python (SDK and bench harness; optional):"
command -v python3 >/dev/null 2>&1 && ok python3 "$(python3 --version 2>&1)" || ok python3 "not found (optional)"
command -v uv >/dev/null 2>&1 && ok uv "$(uv --version 2>&1)" || ok uv "not found (optional; python/uv.lock and bench/uv.lock need it)"

if [ "$missing" -ne 0 ]; then
  echo "Some required tools are missing (see above)."
  exit 1
fi
echo "Toolchain OK."
