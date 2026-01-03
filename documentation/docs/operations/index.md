# Operations

This section covers everything you need to deploy and operate the GPU-Aware Training Stack in production.

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } __Deployment__

    ---

    Deploy coordinator and agents in production environments.

    [:octicons-arrow-right-24: Deploy Now](deployment.md)

-   :material-cog:{ .lg .middle } __Configuration__

    ---

    Complete reference for all configuration options.

    [:octicons-arrow-right-24: Configure](configuration.md)

-   :material-shield:{ .lg .middle } __Security__

    ---

    Authentication, encryption, and security best practices.

    [:octicons-arrow-right-24: Secure](security.md)

-   :material-wrench:{ .lg .middle } __Troubleshooting__

    ---

    Common issues and how to resolve them.

    [:octicons-arrow-right-24: Debug](troubleshooting.md)

</div>

## Deployment Options

| Environment | Recommended For | Complexity |
|-------------|-----------------|------------|
| [Single Node](deployment.md#single-node) | Development, testing | Low |
| [Docker Compose](deployment.md#docker-compose) | Small clusters | Low |
| [Kubernetes](deployment.md#kubernetes) | Production | Medium |
| [HA Cluster](deployment.md#high-availability) | Mission-critical | High |

## Operations Checklist

### Pre-Deployment

- [ ] Review [system requirements](../getting-started/installation.md#system-requirements)
- [ ] Generate [API keys](security.md#api-key-authentication)
- [ ] Plan [network topology](security.md#network-security)
- [ ] Configure [storage](configuration.md#storage-section)

### Deployment

- [ ] Deploy coordinator (bootstrap first node)
- [ ] Deploy additional coordinators (join cluster)
- [ ] Deploy agents on GPU nodes
- [ ] Verify cluster health

### Post-Deployment

- [ ] Enable [monitoring](deployment.md#monitoring)
- [ ] Configure [alerts](deployment.md#alerting)
- [ ] Test [failover](deployment.md#failover-testing)
- [ ] Document runbooks

## Quick Reference

### Common Commands

```bash
# Start coordinator (bootstrap)
gpu-aware-coordinator --config /etc/gpu-aware/coordinator.toml serve --bootstrap

# Start coordinator (join existing)
gpu-aware-coordinator --config /etc/gpu-aware/coordinator.toml serve \
    --join-peer http://coordinator-1:8080

# Start agent
gpu-aware-agent --config /etc/gpu-aware/agent.toml run

# Health check
curl http://localhost:8080/healthz

# Cluster status
curl http://localhost:8080/status | jq
```

### Important Ports

| Port | Protocol | Purpose |
|------|----------|---------|
| 8080 | HTTP | Admin API |
| 9000 | NNG | Agent messaging (REQ/REP) |
| 9001 | NNG | Plan broadcast (PUB/SUB) |

### Key Paths

| Path | Purpose |
|------|---------|
| `/etc/gpu-aware/` | Configuration files |
| `/var/lib/gpu-aware/` | Persistent data |
| `/var/log/gpu-aware/` | Log files |
| `/tmp/gpu-aware.ipc` | Python SDK socket |
