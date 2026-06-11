# Reference

Reference documentation for CLI, SDK, and economic analysis.

<div class="grid cards" markdown>

-   :material-console:{ .lg .middle } __CLI Reference__

    ---

    Command-line interface for coordinator and agent.

    [:octicons-arrow-right-24: CLI Docs](cli.md)

-   :material-language-python:{ .lg .middle } __Python SDK__

    ---

    Python SDK for training framework integration.

    [:octicons-arrow-right-24: SDK Docs](python-sdk.md)

-   :material-chart-line:{ .lg .middle } __Economics & ROI__

    ---

    Cost analysis and ROI projections, starting from the measured floor.

    [:octicons-arrow-right-24: ROI Guide](economics-roi.md)

-   :material-table-check:{ .lg .middle } __Measured results__

    ---

    Primary-source dump of every measurement in the docs, with run IDs
    and links to the underlying JSON artefacts.

    [:octicons-arrow-right-24: Measured results](measured-results.md)

</div>

## Quick Reference

### Coordinator Commands

```bash
# Start coordinator (bootstrap new cluster)
gpu-aware-coordinator serve --bootstrap

# Join existing cluster
gpu-aware-coordinator serve --join-peer http://10.0.0.1:8080

# Validate configuration
gpu-aware-coordinator validate --config coordinator.toml
```

### Agent Commands

```bash
# Start agent
gpu-aware-agent run

# Run with custom IPC path
gpu-aware-agent run --ipc-path /run/gpu-aware.ipc
```

### Python SDK

```python
from gpu_aware import GpuAwareClient
from gpu_aware.tac import TacOptimizer
from gpu_aware.ago import AgoHook
from gpu_aware.fp8 import Fp8Wrapper

# Initialize client
client = GpuAwareClient()

# Apply optimizations
TacOptimizer.from_agent().apply_to_distributed()
model.register_comm_hook(state=None, hook=AgoHook.from_agent())
model = Fp8Wrapper.from_agent().wrap(model)
```

### Key Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/healthz` | GET | Liveness probe |
| `/status` | GET | Cluster status |
| `/api/v1/agents` | GET | List agents |
| `/api/v1/plans` | GET | List plans |
| `/metrics` | GET | Prometheus metrics |
