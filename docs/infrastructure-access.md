# Infrastructure Access Requirements

Checklist of hardware, software, credentials, and supporting services needed to develop, test, and operate the GPU-aware training stack.

## Hardware & Environments
- **Bare metal cluster** with at least two H100-class nodes (8× GPUs each) on NVLink/NVSwitch and InfiniBand ≥400 Gb/s for TAC validation.
- **Kubernetes cluster** (GPU-enabled) with MI300X and/or Intel XPU nodes to exercise FP8 cross-vendor paths.
- **Management nodes** for running the coordinator Raft quorum (3–5 nodes, SSD-backed, redundant NICs).
- **Test harness access** to smaller GPU pools (4–8 GPUs) for CI smoke runs.

## Software & Tooling
- **Scheduler APIs:** Slurm REST/gRPC endpoints, Kubernetes API server with RBAC permitting topology queries.
- **GPU telemetry:** NVML bindings, NCCL system topology dump access, ROCm SMI for AMD nodes.
- **Profiler tooling:** Nsight Systems, Perfetto, ROCm Profiler, Intel VTune (read-only) for telemetry ingest.
- **Build toolchain:** Rust stable + `cargo` (nightly optional), Python 3.10+ with PyTorch 2.1+, ROCm/NVIDIA SDKs, Intel oneAPI.
- **Async messaging dependencies:** Ability to install `nng` library (system package or vendored) across nodes.

## Networking & Security
- **Cluster networking:** Low-latency pathways between coordinator nodes and agents (management network + intra-rack links).
- **Service accounts:** Credentials for agents to authenticate with scheduler APIs and secret stores.
- **mTLS infrastructure:** Certificate authority or SPIFFE/SPIRE deployment for issuing agent/coordinator certificates.
- **Firewall rules:** Allow coordinator control ports (NNG TCP, HTTP/gRPC admin) and intra-node IPC sockets; enforce isolation between clusters.

## Storage & Observability
- **Persistent volumes** for coordinator sled data and Raft logs (NVMe recommended).
- **Object storage** bucket for exporting calibration artifacts and telemetry snapshots.
- **Monitoring stack:** Prometheus/Grafana access, log aggregation (ELK, Loki), alerting integrations (PagerDuty, Opsgenie).
- **Power/energy data feeds** (facility meters or telemetry APIs) for ROI measurement.

## Access & Permissions
- **Systems/Infra team** with rights to install agents, configure systemd units/DaemonSets, and manage coordinator lifecycle.
- **ML Platform engineers** with capability to deploy test workloads, install Python integrations, and access profiler tooling.
- **Security/Ops** owning certificate issuance, key rotation, and audit log ingestion.
- **Finance/Analytics** read access to ROI dashboards and telemetry exports (optional).

## Optional / Future
- **Hardware labs** for mixed vendor experiments (Hopper + H800, MI300X + H100).
- **Multi-tenant sandbox** environment for validating isolation policies.
- **CI/CD integration** running in dedicated infra or cloud GPU instances with remote coordinator agents.
