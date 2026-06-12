# Multi-stage build for the obuka coordinator, agent, and simulator binaries.
# Stage 1: builder
#
# Float on rust:1-bookworm rather than pinning a minor — some Cargo.lock
# entries require edition2024 (stabilized in 1.85) and we want behavior
# parity with the GitHub runner which uses dtolnay/rust-toolchain@stable.
FROM rust:1-bookworm AS builder

RUN apt-get update && apt-get install -y \
        cmake \
        libclang-dev \
        libssl-dev \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Source first (caching via the dummy-source trick was fragile every time a
# new crate was added; a single COPY is robust and Docker layer caching still
# kicks in on unchanged sources).
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
COPY tests/ tests/

# The coordinator embeds dashboard/dist/ via rust-embed at build time; ship a
# placeholder so the build succeeds without the Vue bundle. Operators who want
# the real dashboard rebuild this image with the bundle in place.
RUN mkdir -p dashboard/dist && \
    printf '<!doctype html><body>placeholder</body>' > dashboard/dist/index.html

# The root Cargo.toml is a virtual-workspace-with-root-package; the three
# release binaries live in workspace members, so `--bin <name>` alone fails
# (cargo only searches the root package). Use `-p <pkg>` to point cargo at
# the right member; each of these crates has exactly one bin target so no
# `--bin` is needed.
RUN cargo build --release \
        -p gpu-aware-coordinator \
        -p gpu-aware-agent \
        -p gpu-aware-sim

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

# Stage 4: simulator (the offline analytical sweep; runs anywhere — no GPU)
FROM debian:bookworm-slim AS sim

RUN apt-get update && apt-get install -y ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/gpu-aware-sim /usr/local/bin/

ENTRYPOINT ["gpu-aware-sim"]
CMD ["ablation", "--nodes", "1", "--gpus-per-node", "8", "--params", "1.3e9"]
