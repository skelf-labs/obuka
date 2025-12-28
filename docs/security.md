# Security Guide

This document covers security features and best practices for the GPU-aware training stack.

## Security Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Security Layers                          │
├─────────────────────────────────────────────────────────────┤
│  1. Transport Encryption (AES-256-GCM)                      │
│  2. API Authentication (API Key)                            │
│  3. Plan Signing (Ed25519)                                  │
│  4. IPC Socket Permissions (Unix 0600)                      │
└─────────────────────────────────────────────────────────────┘
```

## Authentication

### API Key Authentication

All endpoints (HTTP API and NNG messaging) require authentication when an API key is configured.

**Coordinator Configuration:**
```toml
[coordinator]
api_key = "your-secure-api-key-here"
```

**Agent Configuration:**
```toml
[agent]
auth_token = "your-secure-api-key-here"  # Must match coordinator
```

**HTTP API Authentication:**
```bash
# Requests require X-API-Key header
curl -H "X-API-Key: your-api-key" http://coordinator:8080/api/v1/plans

# Unauthenticated requests are rejected with 401
curl http://coordinator:8080/api/v1/plans
# Returns: 401 Unauthorized
```

### Generating Secure API Keys

```bash
# Generate a 32-byte random key
openssl rand -hex 32

# Or use Python
python3 -c "import secrets; print(secrets.token_hex(32))"
```

**Requirements:**
- Minimum 32 characters
- Cryptographically random
- Same key on coordinator and all agents

## Transport Encryption

### NNG Message Encryption

All NNG traffic between agents and coordinator is encrypted using AES-256-GCM when an API key is configured.

**How it works:**
1. API key is used as shared secret
2. HKDF-SHA256 derives encryption key from shared secret
3. Each message encrypted with unique nonce
4. Authentication tag prevents tampering

**Encryption is automatic** when `api_key`/`auth_token` is set. No additional configuration required.

**Verification:**
```bash
# Check logs for encryption status
journalctl -u gpu-aware-coordinator | grep "encrypted"
# Should show: "REQ/REP server listening ... encrypted = true"
```

### What's Encrypted

| Channel | Encrypted | Notes |
|---------|-----------|-------|
| Agent ↔ Coordinator (NNG) | Yes | When API key configured |
| HTTP API | No | Use reverse proxy with TLS |
| Python ↔ Agent (IPC) | No | Local socket only |

### Enabling TLS for HTTP API

Use a reverse proxy (nginx, Caddy) for TLS termination:

```nginx
# /etc/nginx/sites-available/gpu-aware
server {
    listen 443 ssl;
    server_name coordinator.example.com;

    ssl_certificate /etc/ssl/certs/coordinator.crt;
    ssl_certificate_key /etc/ssl/private/coordinator.key;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header X-API-Key $http_x_api_key;
    }
}
```

## Plan Signing

### Ed25519 Digital Signatures

All plans (TAC, AGO, FP8) are cryptographically signed by the coordinator.

**Signing Process:**
1. Coordinator generates Ed25519 keypair on startup
2. Each plan is hashed with SHA-256
3. Hash is signed with coordinator's private key
4. Signature included in plan bundle

**Verification Process:**
1. Agent receives coordinator's public key during registration
2. Each received plan is verified:
   - Hash matches plan data
   - Signature valid for hash
3. Invalid plans are rejected

### Verification Logs

```bash
# Successful verification
journalctl -u gpu-aware-agent | grep "signature"
# "Plan validated successfully ... signature_verified = true"

# Failed verification
# "Plan validation failed ... signature verification failed"
```

### Key Distribution

The coordinator's public key is distributed during agent registration:

```json
{
  "type": "register_ack",
  "success": true,
  "verifying_key": "a1b2c3d4..."  // 64 hex chars (32 bytes)
}
```

## IPC Security

### Unix Socket Permissions

The Python FFI socket is secured with restrictive permissions:

```bash
# Socket created with 0600 permissions (owner only)
ls -la /tmp/gpu-aware.ipc
# srw------- 1 root root 0 ... /tmp/gpu-aware.ipc
```

**Security implications:**
- Only the agent process owner can connect
- Python jobs must run as same user as agent
- No network exposure

### Custom IPC Path

For multi-tenant environments, use per-user sockets:

```toml
[agent]
ipc_path = "/run/user/1000/gpu-aware.ipc"
```

## Network Security

### Firewall Rules

**Coordinator:**
```bash
# Allow admin API (consider restricting to management network)
ufw allow from 10.0.0.0/8 to any port 8080

# Allow agent connections
ufw allow from 10.0.0.0/8 to any port 9000
ufw allow from 10.0.0.0/8 to any port 9001
```

**Agents:**
```bash
# No inbound ports required
# Agents connect outbound to coordinator
```

### Network Segmentation

Recommended network architecture:

```
┌─────────────────┐     ┌─────────────────┐
│ Management Net  │────▶│  Coordinator    │
│ (Admin API)     │     │  Port 8080      │
└─────────────────┘     └────────┬────────┘
                                 │
┌─────────────────┐              │
│ Control Plane   │◀─────────────┘
│ (NNG Traffic)   │     Port 9000, 9001
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ GPU Nodes       │
│ (Agents)        │
└─────────────────┘
```

## Security Checklist

### Production Deployment

- [ ] API key configured on coordinator
- [ ] Auth token configured on all agents
- [ ] API key is cryptographically random (32+ chars)
- [ ] Config files have restricted permissions (0600)
- [ ] Firewall rules limit access to management network
- [ ] TLS proxy configured for HTTP API
- [ ] Logs monitored for authentication failures

### Verification Commands

```bash
# Check coordinator auth is enabled
grep "auth_enabled = true" /var/log/gpu-aware/coordinator.log

# Check encryption is enabled
grep "encrypted = true" /var/log/gpu-aware/coordinator.log

# Check for auth failures
grep "authentication failed" /var/log/gpu-aware/coordinator.log
```

## Threat Model

### Mitigated Threats

| Threat | Mitigation |
|--------|------------|
| Eavesdropping on control plane | AES-256-GCM encryption |
| Unauthorized agent registration | API key authentication |
| Plan tampering | Ed25519 signatures |
| Replay attacks | Nonce-based encryption |
| Local socket access | Unix permissions (0600) |

### Residual Risks

| Risk | Status | Mitigation |
|------|--------|------------|
| Compromised API key | Accept | Rotate keys, monitor logs |
| Coordinator compromise | Accept | Network segmentation, monitoring |
| Insider threat | Accept | Audit logs, least privilege |

## Key Rotation

### Rotating API Keys

1. Generate new key
2. Update coordinator config
3. Restart coordinator
4. Update all agent configs
5. Restart agents (they reconnect automatically)

```bash
# Generate new key
NEW_KEY=$(openssl rand -hex 32)

# Update configs
sed -i "s/api_key = .*/api_key = \"$NEW_KEY\"/" /etc/gpu-aware/coordinator.toml
for node in node1 node2 node3; do
    ssh $node "sed -i 's/auth_token = .*/auth_token = \"$NEW_KEY\"/' /etc/gpu-aware/agent.toml"
done

# Restart services
systemctl restart gpu-aware-coordinator
for node in node1 node2 node3; do
    ssh $node "systemctl restart gpu-aware-agent"
done
```

## Audit Logging

Security-relevant events are logged:

```bash
# Authentication attempts
grep -E "(authentication|unauthorized)" /var/log/gpu-aware/*.log

# Agent registrations
grep "Agent registered" /var/log/gpu-aware/coordinator.log

# Signature verification
grep "signature" /var/log/gpu-aware/agent.log
```

## Incident Response

### Suspected Compromise

1. **Isolate:** Stop coordinator to prevent further access
2. **Rotate:** Generate new API key
3. **Audit:** Review logs for unauthorized activity
4. **Restore:** Restart with new credentials
5. **Monitor:** Watch for repeated attempts

```bash
# Emergency shutdown
systemctl stop gpu-aware-coordinator

# Check for unauthorized registrations
grep "Agent registered" /var/log/gpu-aware/coordinator.log | \
    awk '{print $NF}' | sort | uniq -c

# Check for auth failures
grep "authentication failed" /var/log/gpu-aware/coordinator.log
```
