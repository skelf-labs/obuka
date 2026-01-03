# Multi-stage build for GPU-aware training coordinator and agent
# Stage 1: Build
FROM rust:1.82-bookworm AS builder

# Install build dependencies
RUN apt-get update && apt-get install -y \
    cmake \
    libclang-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy Cargo files first for better layer caching
COPY Cargo.toml Cargo.lock ./
COPY crates/common/Cargo.toml crates/common/
COPY crates/protocol/Cargo.toml crates/protocol/
COPY crates/coordinator/Cargo.toml crates/coordinator/
COPY crates/agent/Cargo.toml crates/agent/

# Create dummy source files for dependency caching
RUN mkdir -p crates/common/src crates/protocol/src crates/coordinator/src crates/agent/src && \
    echo "fn main() {}" > crates/coordinator/src/main.rs && \
    echo "fn main() {}" > crates/agent/src/main.rs && \
    echo "pub fn dummy() {}" > crates/common/src/lib.rs && \
    echo "pub fn dummy() {}" > crates/protocol/src/lib.rs

# Build dependencies only
RUN cargo build --release 2>/dev/null || true

# Copy actual source code
COPY crates/ crates/

# Touch source files to invalidate cache
RUN touch crates/coordinator/src/main.rs crates/agent/src/main.rs \
    crates/common/src/lib.rs crates/protocol/src/lib.rs

# Build actual binaries
RUN cargo build --release --bin gpu-aware-coordinator --bin gpu-aware-agent

# Stage 2: Runtime image for coordinator
FROM debian:bookworm-slim AS coordinator

RUN apt-get update && apt-get install -y \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/gpu-aware-coordinator /usr/local/bin/

# Create non-root user
RUN useradd -r -s /bin/false -u 1000 coordinator
USER coordinator

# Default configuration directory
WORKDIR /etc/gpu-aware

# Expose ports
# HTTP API
EXPOSE 8080
# NNG messaging
EXPOSE 9090
# Raft RPC
EXPOSE 9091

ENTRYPOINT ["gpu-aware-coordinator"]
CMD ["serve"]

# Stage 3: Runtime image for agent
FROM debian:bookworm-slim AS agent

RUN apt-get update && apt-get install -y \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/gpu-aware-agent /usr/local/bin/

# Create non-root user
RUN useradd -r -s /bin/false -u 1000 agent
USER agent

# Default configuration directory
WORKDIR /etc/gpu-aware

# IPC socket directory
VOLUME /var/run/gpu-aware

ENTRYPOINT ["gpu-aware-agent"]
CMD ["run"]
