#!/bin/bash
# Test multi-node Raft cluster locally
# Usage: ./test-raft-cluster.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BINARY="${PROJECT_DIR}/target/release/gpu-aware-coordinator"

# Build release binary if needed
if [[ ! -f "$BINARY" ]]; then
    echo "Building release binary..."
    cd "$PROJECT_DIR"
    cargo build --release
fi

# Create temp directories
TEMP_DIR=$(mktemp -d)
trap "echo 'Cleaning up...'; kill \$NODE1_PID \$NODE2_PID \$NODE3_PID 2>/dev/null || true; rm -rf $TEMP_DIR" EXIT

echo "Using temp directory: $TEMP_DIR"

# Node 1 (bootstrap)
# Note: NNG uses port+1 for pubsub, so space ports by at least 10
NODE1_DIR="$TEMP_DIR/node1"
mkdir -p "$NODE1_DIR"
cat > "$NODE1_DIR/config.toml" << EOF
node_id = "node-1"

[coordinator]
admin_addr = "127.0.0.1:48080"
nng_addr = "tcp://127.0.0.1:49000"

[storage]
data_dir = "$NODE1_DIR/data"

[tac]
enabled = true

[ago]
enabled = true

[fp8]
enabled = true
EOF

# Node 2
NODE2_DIR="$TEMP_DIR/node2"
mkdir -p "$NODE2_DIR"
cat > "$NODE2_DIR/config.toml" << EOF
node_id = "node-2"

[coordinator]
admin_addr = "127.0.0.1:48081"
nng_addr = "tcp://127.0.0.1:49010"

[storage]
data_dir = "$NODE2_DIR/data"

[tac]
enabled = true

[ago]
enabled = true

[fp8]
enabled = true
EOF

# Node 3
NODE3_DIR="$TEMP_DIR/node3"
mkdir -p "$NODE3_DIR"
cat > "$NODE3_DIR/config.toml" << EOF
node_id = "node-3"

[coordinator]
admin_addr = "127.0.0.1:48082"
nng_addr = "tcp://127.0.0.1:49020"

[storage]
data_dir = "$NODE3_DIR/data"

[tac]
enabled = true

[ago]
enabled = true

[fp8]
enabled = true
EOF

echo ""
echo "=== Starting 3-node Raft cluster ==="
echo ""

# Start node 1 (bootstrap)
echo "Starting node-1 (bootstrap)..."
RUST_LOG=info "$BINARY" --config "$NODE1_DIR/config.toml" serve \
    --admin-addr 127.0.0.1:48080 \
    --nng-addr tcp://127.0.0.1:49000 \
    --bootstrap \
    > "$NODE1_DIR/stdout.log" 2>&1 &
NODE1_PID=$!
echo "  PID: $NODE1_PID"

# Wait for node 1 to be ready
echo "Waiting for node-1 to be ready..."
for i in {1..30}; do
    if curl -s http://127.0.0.1:48080/healthz > /dev/null 2>&1; then
        echo "  node-1 is ready!"
        break
    fi
    if [[ $i -eq 30 ]]; then
        echo "  ERROR: node-1 failed to start"
        cat "$NODE1_DIR/stdout.log"
        exit 1
    fi
    sleep 1
done

# Start node 2 (join)
echo "Starting node-2 (join)..."
RUST_LOG=info "$BINARY" --config "$NODE2_DIR/config.toml" serve \
    --admin-addr 127.0.0.1:48081 \
    --nng-addr tcp://127.0.0.1:49010 \
    --join-peer http://127.0.0.1:48080 \
    > "$NODE2_DIR/stdout.log" 2>&1 &
NODE2_PID=$!
echo "  PID: $NODE2_PID"

# Wait for node 2
sleep 2
echo "Waiting for node-2 to be ready..."
for i in {1..20}; do
    if curl -s http://127.0.0.1:48081/healthz > /dev/null 2>&1; then
        echo "  node-2 is ready!"
        break
    fi
    sleep 1
done

# Start node 3 (join)
echo "Starting node-3 (join)..."
RUST_LOG=info "$BINARY" --config "$NODE3_DIR/config.toml" serve \
    --admin-addr 127.0.0.1:48082 \
    --nng-addr tcp://127.0.0.1:49020 \
    --join-peer http://127.0.0.1:48080 \
    > "$NODE3_DIR/stdout.log" 2>&1 &
NODE3_PID=$!
echo "  PID: $NODE3_PID"

# Wait for node 3
sleep 2
echo "Waiting for node-3 to be ready..."
for i in {1..20}; do
    if curl -s http://127.0.0.1:48082/healthz > /dev/null 2>&1; then
        echo "  node-3 is ready!"
        break
    fi
    sleep 1
done

echo ""
echo "=== Cluster Status ==="
echo ""

# Check status of each node
for port in 48080 48081 48082; do
    echo "Node at port $port:"
    status=$(curl -s "http://127.0.0.1:$port/status" 2>/dev/null || echo '{"error": "unreachable"}')
    echo "$status" | python3 -m json.tool 2>/dev/null || echo "$status"
    echo ""
done

echo "=== Testing Leader Election ==="
echo ""

# Find the leader
LEADER_PORT=""
for port in 48080 48081 48082; do
    is_leader=$(curl -s "http://127.0.0.1:$port/status" 2>/dev/null | python3 -c "import sys,json; print(json.load(sys.stdin).get('is_leader', False))" 2>/dev/null || echo "false")
    if [[ "$is_leader" == "True" ]] || [[ "$is_leader" == "true" ]]; then
        LEADER_PORT=$port
        echo "Leader found at port: $LEADER_PORT"
        break
    fi
done

if [[ -z "$LEADER_PORT" ]]; then
    echo "WARNING: No leader elected yet. This may be expected for a new cluster."
    echo "Checking Raft metrics..."
    curl -s "http://127.0.0.1:48080/metrics" | grep -E "gpu_aware_coordinator"
fi

echo ""
echo "=== Testing Failover ==="
echo ""

# Kill the leader (or first node if no leader)
KILL_PORT=${LEADER_PORT:-48080}
echo "Killing node at port $KILL_PORT..."
if [[ "$KILL_PORT" == "48080" ]]; then
    kill $NODE1_PID 2>/dev/null || true
elif [[ "$KILL_PORT" == "48081" ]]; then
    kill $NODE2_PID 2>/dev/null || true
else
    kill $NODE3_PID 2>/dev/null || true
fi

echo "Waiting for new leader election (5 seconds)..."
sleep 5

# Check remaining nodes
echo ""
echo "Remaining nodes status:"
for port in 48080 48081 48082; do
    if [[ "$port" != "$KILL_PORT" ]]; then
        echo "Node at port $port:"
        status=$(curl -s "http://127.0.0.1:$port/status" 2>/dev/null || echo '{"error": "unreachable"}')
        echo "$status" | python3 -m json.tool 2>/dev/null || echo "$status"
        echo ""
    fi
done

echo "=== Test Complete ==="
echo ""
echo "Logs available at:"
echo "  Node 1: $NODE1_DIR/stdout.log"
echo "  Node 2: $NODE2_DIR/stdout.log"
echo "  Node 3: $NODE3_DIR/stdout.log"
