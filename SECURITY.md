# Security Policy

## Supported versions

obuka is pre-1.0. Only the latest tagged release receives security fixes.

| Version | Supported |
| ------- | --------- |
| latest (`main`) | ✅ |
| any earlier tag | ❌ |

## Reporting a vulnerability

**Do not open a public GitHub issue for security problems.**

Report it privately through GitHub's private vulnerability reporting: go to the
[Security tab](https://github.com/skelf-labs/obuka/security) and choose
**Report a vulnerability**, or open
<https://github.com/skelf-labs/obuka/security/advisories/new> directly. Include:

- A description of the vulnerability and its impact
- Steps to reproduce (smallest viable PoC; please don't run live exploits
  against unrelated infrastructure to demonstrate)
- The affected component (`coordinator`, `agent`, `protocol`, the Python SDK,
  the bench harness, etc.) and version/commit SHA
- Your name/handle for credit (or "anonymous" if preferred)

You'll get an acknowledgement within **72 hours** and a status update within
**7 days**. We aim to ship a fix within **30 days** of acknowledgement for
high-severity issues; lower severity tracks normal release cadence.

## Scope

In-scope:

- The coordinator and agent binaries, their HTTP and NNG APIs, the Raft and
  IPC paths.
- The Python SDK in `python/gpu_aware/`.
- The bench harness in `bench/`.
- Any of our published Docker images.

Out of scope:

- Findings in unmaintained branches, third-party dependencies (please report
  those upstream), or in users' own deployments of obuka.
- Denial-of-service on a single coordinator instance not configured with
  authentication enabled (auth is opt-in for now; the docs spell this out).
- Issues affecting **only** dev/test artefacts under `tests/`, `bench/experiments/`,
  or `examples/`.

## Hardening notes for operators

- Always set `coordinator.api_key` in production; the HTTP write routes are
  unauthenticated by default for ease of local development.
- Always enable mTLS for the Raft and NNG transports in any deployment that
  crosses an untrusted network. See `docs/security.md`.
- Plan-signing keys (Ed25519) are persisted unencrypted in the sled store; the
  data directory must be on disk encryption or mode 0700 at minimum.
- The bench harness embeds object-storage credentials in vast.ai `--env` for
  the instance to fetch the bundle. Use dedicated, write-scoped credentials
  for that bucket and rotate them between sweeps.

## Disclosure

We follow coordinated disclosure: fixes ship first, then an advisory + CVE if
the vulnerability is exploitable. Credit goes to the reporter unless they ask
to remain anonymous.
