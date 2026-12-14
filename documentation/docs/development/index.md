# Development

This section covers development topics for contributors and integrators.

<div class="grid cards" markdown>

-   :material-sitemap:{ .lg .middle } __Architecture__

    ---

    Understand the system design and component interactions.

    [:octicons-arrow-right-24: Learn Architecture](architecture.md)

-   :material-test-tube:{ .lg .middle } __Testing__

    ---

    Run tests and write new test cases.

    [:octicons-arrow-right-24: Testing Guide](testing.md)

-   :material-api:{ .lg .middle } __API Reference__

    ---

    HTTP API and NNG protocol documentation.

    [:octicons-arrow-right-24: API Docs](api-reference.md)

-   :material-source-pull:{ .lg .middle } __Contributing__

    ---

    How to contribute to the project.

    [:octicons-arrow-right-24: Contribute](contributing.md)

</div>

## Development Setup

### Prerequisites

- Rust 1.70+
- Python 3.9+
- Docker (optional)

### Clone and Build

```bash
git clone https://github.com/skelf-labs/obuka.git
cd obuka
cargo build
```

### Run Tests

```bash
# All tests
cargo test

# Integration tests
cargo test --test agent_coordinator_test

# With output
cargo test -- --nocapture
```

### Project Structure

```
obuka/
├── crates/
│   ├── coordinator/     # Coordinator binary and libraries
│   │   ├── src/
│   │   │   ├── main.rs          # Entry point
│   │   │   ├── server.rs        # HTTP server
│   │   │   ├── state.rs         # Coordinator state
│   │   │   ├── planner/         # Plan generators
│   │   │   │   ├── tac.rs
│   │   │   │   ├── ago.rs
│   │   │   │   └── fp8.rs
│   │   │   ├── raft/            # Consensus
│   │   │   └── messaging/       # NNG handlers
│   │   └── Cargo.toml
│   ├── agent/           # Agent binary
│   │   ├── src/
│   │   │   ├── main.rs
│   │   │   ├── client.rs        # Coordinator client
│   │   │   └── ffi.rs           # Python IPC server
│   │   └── Cargo.toml
│   ├── common/          # Shared types
│   └── protocol/        # Message definitions
├── python/              # Python SDK
│   ├── gpu_aware/
│   │   ├── __init__.py
│   │   ├── tac.py
│   │   ├── ago.py
│   │   └── fp8.py
│   └── tests/
├── tests/               # Integration tests
├── docs/                # Legacy documentation
└── documentation/       # MkDocs site (you are here)
```

## Key Concepts

### Message Flow

```mermaid
sequenceDiagram
    participant P as Python SDK
    participant A as Agent
    participant C as Coordinator

    A->>C: Register (NNG REQ/REP)
    C-->>A: Ack + Verifying Key
    A->>C: Submit Topology
    C->>C: Generate Plans
    C->>A: Broadcast Plans (PUB/SUB)
    P->>A: Request Plan (IPC)
    A-->>P: Plan Bundle
```

### State Management

- **Coordinator**: Owns cluster state (Raft replicated)
- **Agent**: Caches plans, manages local GPU state
- **Python SDK**: Stateless, requests from agent

### Serialization

| Protocol | Format | Use Case |
|----------|--------|----------|
| HTTP API | JSON | Admin interface |
| NNG | rkyv | Agent ↔ Coordinator |
| IPC | MessagePack | Python ↔ Agent |
