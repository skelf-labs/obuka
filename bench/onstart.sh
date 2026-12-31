#!/usr/bin/env bash
# vast.ai onstart bootstrap. Runs on the rented GPU box at boot.
#
# Flow: pull the bundle from Hetzner -> build obuka (Rust) + install the Python
# SDK -> launch coordinator + agent -> run the arm via runner.py -> upload
# results + done sentinel -> self-destruct as a final safety net.
#
# Expected env (injected by the controller via --env and the onstart cmd):
#   OBUKA_RUN_ID OBUKA_ARM OBUKA_MODEL OBUKA_WORLD_SIZE OBUKA_STEPS
#   OBUKA_{TAC,AGO,FP8}_ENABLED OBUKA_PLANNER
#   HETZNER_S3_ENDPOINT HETZNER_S3_BUCKET HETZNER_S3_ACCESS_KEY HETZNER_S3_SECRET_KEY
#   OBUKA_BUNDLE_KEY (object key of the tarball), optional VAST_API_KEY (self-destruct)
set -euo pipefail

log() { echo "[onstart $(date -u +%H:%M:%S)] $*"; }
WORK=/opt/obuka
mkdir -p "$WORK" && cd "$WORK"

cleanup() {
  log "uploading any logs, then self-destruct check"
  if [[ -n "${VAST_API_KEY:-}" && -n "${VAST_INSTANCE_ID:-}" ]]; then
    pip install -q vastai || true
    vastai destroy instance "$VAST_INSTANCE_ID" --api-key "$VAST_API_KEY" || true
  fi
}
trap cleanup EXIT

log "installing base deps"
apt-get update -qq && apt-get install -y -qq \
  curl awscli build-essential pkg-config libssl-dev cmake \
  >/dev/null 2>&1 || true
# pkg-config + libssl-dev are required by the openssl-sys crate that the
# coordinator pulls in transitively; without them cargo build fails and the
# control plane never starts (then every feature arm silently degrades).
# Rust toolchain for building the coordinator/agent.
if ! command -v cargo >/dev/null; then
  curl -fsSL https://sh.rustup.rs | sh -s -- -y >/dev/null 2>&1
  source "$HOME/.cargo/env"
fi
pip install -q boto3 pynng pyyaml || true

# Conditionally install Transformer Engine for the FP8 arms — it's a 1+ GB
# install we don't want on baseline runs. The Python SDK's _build_recipe
# returns None when TE is missing (the FP8 path then becomes a no-op).
if [[ "${OBUKA_FP8_ENABLED:-0}" == "1" ]]; then
  # On the NGC image, Transformer Engine is pre-installed. Verify the import
  # so a downstream change of base image surfaces immediately in the log
  # rather than silently falling back to baseline on the FP8 arm.
  python3 -c "import transformer_engine.pytorch as te; print('TE import OK; version', getattr(te, '__version__', 'unknown'))" \
    || log "transformer-engine import FAILED — FP8 arm will silently degrade"
fi

# Bundle is already extracted by the inline onstart-cmd (presigned curl + tar)
# before this script is exec'd; we start from /opt/obuka with the repo in place.

log "building obuka control plane (release)"
cargo build --release --workspace >/tmp/build.log 2>&1 || { log "build failed"; tail -40 /tmp/build.log; }
pip install -q -e python || true

log "starting coordinator + agent"
# The bench package is not installed on the instance (only the Python SDK is),
# so put bench/ on PYTHONPATH. planner=independent -> joint_planning = false.
PYTHONPATH="$WORK/bench${PYTHONPATH:+:$PYTHONPATH}" \
  python3 -m obuka_bench.coordinator_toml "${OBUKA_PLANNER:-independent}" \
  > /tmp/coordinator.toml
cat > /tmp/agent.toml <<EOF
node_id = "gpu-node-1"
[agent]
coordinator_addr = "tcp://127.0.0.1:9000"
ipc_path = "/tmp/gpu-aware-agent.ipc"
[storage]
data_dir = "/var/lib/gpu-aware/agent"
EOF
./target/release/gpu-aware-coordinator --config /tmp/coordinator.toml serve >/tmp/coord.log 2>&1 &
COORD_PID=$!
# Wait for the coordinator HTTP health endpoint instead of a fixed sleep.
for _ in $(seq 1 30); do
  curl -fsS http://127.0.0.1:8080/healthz >/dev/null 2>&1 && break
  sleep 1
done
./target/release/gpu-aware-agent --config /tmp/agent.toml run >/tmp/agent.log 2>&1 &
AGENT_PID=$!
# Wait for the IPC socket to exist; otherwise the runner's SDK connect races
# the agent boot and silently times out (real bug we saw in the smoke test).
for _ in $(seq 1 30); do
  [ -S /tmp/gpu-aware-agent.ipc ] && break
  sleep 1
done
log "control plane up: coord=$COORD_PID agent=$AGENT_PID  ipc_socket=$([ -S /tmp/gpu-aware-agent.ipc ] && echo yes || echo NO)"

log "running arm $OBUKA_ARM via torchrun (world_size=$OBUKA_WORLD_SIZE)"
export OBUKA_RESULTS_DIR=/opt/obuka/results
# NCCL_DEBUG=WARN surfaces hard-to-diagnose distributed errors in the build log
# without flooding stdout with INFO chatter.
export NCCL_DEBUG=WARN
if [[ "${OBUKA_WORLD_SIZE:-1}" -gt 1 ]]; then
  torchrun --standalone --nproc_per_node="$OBUKA_WORLD_SIZE" bench/runner.py || python3 bench/runner.py
else
  python3 bench/runner.py
fi
log "arm complete"

# Ship the control-plane logs alongside the result so we can diagnose remote
# failures without SSH'ing into a destroyed instance.
log "uploading control-plane logs"
python3 - <<'PY' 2>&1 | tail -5 || true
import os, boto3
ep=os.environ.get("HETZNER_S3_ENDPOINT"); bucket=os.environ.get("HETZNER_S3_BUCKET")
if ep and bucket:
    s3=boto3.client("s3", endpoint_url=ep,
        aws_access_key_id=os.environ["HETZNER_S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["HETZNER_S3_SECRET_KEY"],
        region_name=os.environ.get("HETZNER_S3_REGION","fsn1"))
    pfx=os.environ.get("HETZNER_S3_PREFIX","").strip("/")
    base=(pfx+"/" if pfx else "")+f"runs/{os.environ['OBUKA_RUN_ID']}/results/{os.environ['OBUKA_ARM']}"
    for name,path in [("coord.log","/tmp/coord.log"),("agent.log","/tmp/agent.log"),("build.log","/tmp/build.log")]:
        try:
            if os.path.exists(path) and os.path.getsize(path) > 0:
                s3.upload_file(path, bucket, f"{base}/{name}")
                print(f"uploaded {name}")
        except Exception as e:
            print(f"skip {name}: {e}")
PY
