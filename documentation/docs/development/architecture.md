# System Architecture

High-level architecture of the GPU-Aware Training Stack.

## Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Control Plane                                │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │                    Coordinator Cluster                       │    │
│  │  ┌─────────┐    ┌─────────┐    ┌─────────┐                  │    │
│  │  │  Node 1 │◀──▶│  Node 2 │◀──▶│  Node 3 │  (Raft)         │    │
│  │  │ (Leader)│    │(Follower│    │(Follower│                  │    │
│  │  └────┬────┘    └────┬────┘    └────┬────┘                  │    │
│  │       └──────────────┴──────────────┘                        │    │
│  └─────────────────────────┬───────────────────────────────────┘    │
│                            │                                         │
│  ┌─────────────────────────┼───────────────────────────────────┐    │
│  │                   NNG Messaging Layer                        │    │
│  │            REQ/REP (registration, topology)                  │    │
│  │            PUB/SUB (plan broadcast)                          │    │
│  └─────────────────────────┬───────────────────────────────────┘    │
└────────────────────────────┼────────────────────────────────────────┘
                             │
         ┌───────────────────┼───────────────────┐
         │                   │                   │
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│     Agent 1     │ │     Agent 2     │ │     Agent N     │
│  ┌───────────┐  │ │  ┌───────────┐  │ │  ┌───────────┐  │
│  │ GPU Disco │  │ │  │ GPU Disco │  │ │  │ GPU Disco │  │
│  │ Plan Cache│  │ │  │ Plan Cache│  │ │  │ Plan Cache│  │
│  │ IPC Server│  │ │  │ IPC Server│  │ │  │ IPC Server│  │
│  └─────┬─────┘  │ │  └─────┬─────┘  │ │  └─────┬─────┘  │
└────────┼────────┘ └────────┼────────┘ └────────┼────────┘
         │                   │                   │
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│  Training Job   │ │  Training Job   │ │  Training Job   │
│  (Python SDK)   │ │  (Python SDK)   │ │  (Python SDK)   │
└─────────────────┘ └─────────────────┘ └─────────────────┘
```

## Components

### Coordinator

The coordinator is the central control plane responsible for:

- **Cluster state management**: Agents, topologies, plans
- **Plan generation**: TAC, AGO, FP8 optimization plans
- **Consensus**: Raft-based replication for HA
- **API**: HTTP REST API for administration

```
┌─────────────────────────────────────────────────┐
│                  Coordinator                     │
├─────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐               │
│  │  HTTP API   │  │ NNG Handler │               │
│  │  (Axum)     │  │ (REQ/REP)   │               │
│  └──────┬──────┘  └──────┬──────┘               │
│         │                │                       │
│         └────────┬───────┘                       │
│                  ▼                               │
│         ┌─────────────────┐                      │
│         │ Coordinator     │                      │
│         │    State        │                      │
│         └────────┬────────┘                      │
│                  │                               │
│    ┌─────────────┼─────────────┐                │
│    ▼             ▼             ▼                │
│ ┌──────┐    ┌──────┐    ┌──────┐               │
│ │ TAC  │    │ AGO  │    │ FP8  │               │
│ │Planner│    │Planner│    │Planner│               │
│ └──────┘    └──────┘    └──────┘               │
│                  │                               │
│                  ▼                               │
│         ┌─────────────────┐                      │
│         │   Raft + Sled   │                      │
│         │   (Consensus)   │                      │
│         └─────────────────┘                      │
└─────────────────────────────────────────────────┘
```

### Agent

Each GPU node runs an agent that:

- **Discovers GPUs**: NVML, NCCL topology
- **Reports topology**: To coordinator
- **Caches plans**: For training jobs
- **Exposes IPC**: For Python SDK

```
┌─────────────────────────────────────────────────┐
│                     Agent                        │
├─────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐               │
│  │Coordinator  │  │ IPC Server  │               │
│  │  Client     │  │ (Unix sock) │               │
│  └──────┬──────┘  └──────┬──────┘               │
│         │                │                       │
│         └────────┬───────┘                       │
│                  ▼                               │
│         ┌─────────────────┐                      │
│         │   Agent State   │                      │
│         │  - Plan Cache   │                      │
│         │  - Verifying Key│                      │
│         └────────┬────────┘                      │
│                  │                               │
│                  ▼                               │
│         ┌─────────────────┐                      │
│         │ GPU Discovery   │                      │
│         │  (NVML/NCCL)    │                      │
│         └─────────────────┘                      │
└─────────────────────────────────────────────────┘
```

### Python SDK

The SDK integrates with training frameworks:

```python
from gpu_aware import GpuAwareClient
from gpu_aware.tac import TacOptimizer
from gpu_aware.ago import AgoHook
from gpu_aware.fp8 import Fp8Wrapper

# Connect to local agent
client = GpuAwareClient()

# Get and apply optimizations
tac = TacOptimizer.from_agent()
tac.apply_to_distributed()

ago_hook = AgoHook.from_agent()
model.register_comm_hook(state=None, hook=ago_hook)

fp8 = Fp8Wrapper.from_agent()
model = fp8.wrap(model)
```

## Data Flow

### Registration Flow

```mermaid
sequenceDiagram
    participant A as Agent
    participant C as Coordinator

    A->>C: RegisterAgent (NNG REQ)
    Note over C: Store agent info
    Note over C: Generate verifying key
    C-->>A: RegisterAck + VerifyingKey
    Note over A: Store verifying key
    Note over A: Ready for plans
```

### Topology Flow

```mermaid
sequenceDiagram
    participant A as Agent
    participant C as Coordinator

    A->>A: Discover GPUs (NVML)
    A->>C: SubmitTopology (NNG REQ)
    Note over C: Store topology
    Note over C: Trigger replan
    C->>C: Generate TAC plan
    C->>C: Generate AGO plan
    C->>C: Generate FP8 plan
    C->>A: Broadcast plans (PUB/SUB)
    Note over A: Verify signatures
    Note over A: Cache plans
```

### Plan Request Flow

```mermaid
sequenceDiagram
    participant P as Python SDK
    participant A as Agent
    participant C as Coordinator

    P->>A: GetPlan("tac") (IPC)
    alt Plan in cache
        A-->>P: Cached plan
    else Plan not cached
        A->>C: RequestPlan (NNG REQ)
        C-->>A: Plan bundle
        Note over A: Verify & cache
        A-->>P: Plan bundle
    end
```

## Raft Consensus

The coordinator uses OpenRaft for high availability:

```
┌─────────────────────────────────────────────────┐
│                 Raft Cluster                     │
│                                                  │
│   Leader              Followers                  │
│   ┌────┐             ┌────┐ ┌────┐              │
│   │ C1 │────────────▶│ C2 │ │ C3 │              │
│   └────┘             └────┘ └────┘              │
│     │                  ▲      ▲                  │
│     │    AppendEntries │      │                  │
│     └──────────────────┴──────┘                  │
│                                                  │
│   Log Entries:                                   │
│   [RegisterAgent] [SubmitTopology] [StorePlan]   │
└─────────────────────────────────────────────────┘
```

### Replicated State

| Data | Replicated | Description |
|------|------------|-------------|
| Agents | Yes | Registered agent info |
| Topologies | Yes | GPU topology snapshots |
| Plans | Yes | TAC, AGO, FP8 plans |
| Config | Yes | Cluster configuration |

### Non-Replicated State

| Data | Description |
|------|-------------|
| Metrics | Prometheus counters |
| Connections | Active NNG sockets |
| Caches | In-memory plan cache |

## Messaging Protocol

### NNG REQ/REP

Request-response pattern for:

- Agent registration
- Topology submission
- Plan requests

### NNG PUB/SUB

Publish-subscribe for:

- Plan broadcasts
- Topology updates
- Cluster events

### Message Format

Messages use rkyv for zero-copy serialization:

```rust
#[derive(Archive, Serialize, Deserialize)]
pub enum AgentMessage {
    Register { node_id: String, version: String },
    SubmitTopology { topology: TopologySnapshot },
    RequestPlan { plan_type: PlanType },
}

#[derive(Archive, Serialize, Deserialize)]
pub enum CoordinatorMessage {
    RegisterAck { success: bool, verifying_key: [u8; 32] },
    Plan { plan_type: PlanType, data: Vec<u8>, signature: [u8; 64] },
}
```

## Security Model

```
┌──────────────────────────────────────────────────────┐
│                  Security Layers                      │
├──────────────────────────────────────────────────────┤
│  Transport: AES-256-GCM (NNG)                        │
│  Authentication: API Key / Token                      │
│  Authorization: Role-based (admin/agent)             │
│  Integrity: Ed25519 signatures on plans              │
│  IPC: Unix socket permissions (0600)                 │
└──────────────────────────────────────────────────────┘
```

## Storage

### Coordinator Storage (sled)

```
/var/lib/gpu-aware/coordinator/
└── coordinator.db/
    ├── agents/          # Agent registry
    ├── topologies/      # Topology snapshots
    ├── plans/           # Generated plans
    ├── config/          # Cluster config
    └── raft/            # Raft log + state
```

### Agent Storage

```
/var/lib/gpu-aware/agent/
└── cache/
    └── plans/           # Cached plans
```
