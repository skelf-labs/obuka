# Security Guide

Security features and best practices for the GPU-Aware Training Stack.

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

All endpoints require authentication when an API key is configured.

=== "Coordinator"

    ```toml
    [coordinator]
    api_key = "your-secure-api-key-here"
    ```

=== "Agent"

    ```toml
    [agent]
    auth_token = "your-secure-api-key-here"  # Must match coordinator
    ```

### HTTP API Usage

```bash
# Authenticated request
curl -H "X-API-Key: your-api-key" http://coordinator:8080/api/v1/plans

# Unauthenticated request (rejected)
curl http://coordinator:8080/api/v1/plans
# Returns: 401 Unauthorized
```

### Generating Secure Keys

```bash
# Using OpenSSL
openssl rand -hex 32

# Using Python
python3 -c "import secrets; print(secrets.token_hex(32))"

# Using /dev/urandom
head -c 32 /dev/urandom | xxd -p -c 64
```

!!! important "Key Requirements"
    - Minimum 32 characters
    - Cryptographically random
    - Same key on coordinator and all agents

## Transport Encryption

### NNG Message Encryption

All NNG traffic is encrypted with AES-256-GCM when an API key is configured.

**How it works:**

1. API key used as shared secret
2. HKDF-SHA256 derives encryption key
3. Each message encrypted with unique nonce
4. Authentication tag prevents tampering

**Encryption is automatic** - no additional configuration needed.

### Verify Encryption

```bash
# Check coordinator logs
journalctl -u gpu-aware-coordinator | grep "encrypted"
# Should show: "REQ/REP server listening ... encrypted = true"
```

### What's Encrypted

| Channel | Encrypted | Notes |
|---------|-----------|-------|
| Agent ↔ Coordinator (NNG) | Yes | When API key configured |
| HTTP API | No | Use reverse proxy with TLS |
| Python ↔ Agent (IPC) | No | Local socket only |

### TLS for HTTP API

Use a reverse proxy for TLS termination:

```nginx
# /etc/nginx/sites-available/gpu-aware
server {
    listen 443 ssl;
    server_name coordinator.example.com;

    ssl_certificate /etc/ssl/certs/coordinator.crt;
    ssl_certificate_key /etc/ssl/private/coordinator.key;
    ssl_protocols TLSv1.2 TLSv1.3;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header X-API-Key $http_x_api_key;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

## Plan Signing

### Ed25519 Digital Signatures

All plans (TAC, AGO, FP8) are cryptographically signed.

```
┌─────────────────┐     ┌─────────────────┐
│   Coordinator   │     │      Agent      │
├─────────────────┤     ├─────────────────┤
│ Generate keypair│     │ Receive pub key │
│ Sign plans      │────▶│ Verify signature│
│ Include sig     │     │ Reject invalid  │
└─────────────────┘     └─────────────────┘
```

### Verification Logs

```bash
# Successful verification
journalctl -u gpu-aware-agent | grep "signature"
# "Plan validated successfully ... signature_verified = true"

# Failed verification
# "Plan validation failed ... signature verification failed"
```

## IPC Security

### Unix Socket Permissions

The Python FFI socket uses restrictive permissions:

```bash
ls -la /tmp/gpu-aware.ipc
# srw------- 1 root root 0 ... /tmp/gpu-aware.ipc
```

- Only the agent process owner can connect
- Python jobs must run as same user as agent
- No network exposure

### Custom IPC Path

For multi-tenant environments:

```toml
[agent]
ipc_path = "/run/user/1000/gpu-aware.ipc"
```

## Network Security

### Firewall Rules

=== "Coordinator"

    ```bash
    # Allow admin API (restrict to management network)
    ufw allow from 10.0.0.0/8 to any port 8080

    # Allow agent connections
    ufw allow from 10.0.0.0/8 to any port 9000
    ufw allow from 10.0.0.0/8 to any port 9001
    ```

=== "Agent"

    ```bash
    # No inbound ports required
    # Agents connect outbound to coordinator
    ```

### Network Segmentation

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
- [ ] Firewall rules limit access
- [ ] TLS proxy configured for HTTP API
- [ ] Logs monitored for auth failures

### Verification Commands

```bash
# Check auth enabled
grep "auth_enabled = true" /var/log/gpu-aware/coordinator.log

# Check encryption enabled
grep "encrypted = true" /var/log/gpu-aware/coordinator.log

# Check for auth failures
grep "authentication failed" /var/log/gpu-aware/coordinator.log
```

## Threat Model

### Mitigated Threats

| Threat | Mitigation |
|--------|------------|
| Eavesdropping | AES-256-GCM encryption |
| Unauthorized registration | API key authentication |
| Plan tampering | Ed25519 signatures |
| Replay attacks | Nonce-based encryption |
| Local socket access | Unix permissions (0600) |

### Residual Risks

| Risk | Status | Mitigation |
|------|--------|------------|
| Compromised API key | Accept | Rotate keys, monitor logs |
| Coordinator compromise | Accept | Network segmentation |
| Insider threat | Accept | Audit logs, least privilege |

## Key Rotation

### Rotating API Keys

```bash
# 1. Generate new key
NEW_KEY=$(openssl rand -hex 32)

# 2. Update coordinator
sed -i "s/api_key = .*/api_key = \"$NEW_KEY\"/" /etc/gpu-aware/coordinator.toml

# 3. Update agents
for node in node1 node2 node3; do
    ssh $node "sed -i 's/auth_token = .*/auth_token = \"$NEW_KEY\"/' /etc/gpu-aware/agent.toml"
done

# 4. Restart services
systemctl restart gpu-aware-coordinator
for node in node1 node2 node3; do
    ssh $node "systemctl restart gpu-aware-agent"
done
```

## Audit Logging

Security events are logged:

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

1. **Isolate**: Stop coordinator
2. **Rotate**: Generate new API key
3. **Audit**: Review logs
4. **Restore**: Restart with new credentials
5. **Monitor**: Watch for repeated attempts

```bash
# Emergency shutdown
systemctl stop gpu-aware-coordinator

# Check unauthorized registrations
grep "Agent registered" /var/log/gpu-aware/coordinator.log | \
    awk '{print $NF}' | sort | uniq -c

# Check auth failures
grep "authentication failed" /var/log/gpu-aware/coordinator.log
```
