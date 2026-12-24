# GPU-Aware Python Integration

Python package for integrating with the GPU-aware training stack.

## Installation

```bash
pip install -e .
```

## Quick Start

```python
import gpu_aware
from gpu_aware import tac, ago, fp8

# Connect to local agent
agent = gpu_aware.connect()

# Start training session
with agent.start_session(run_id="my-run", model_id="gpt-7b") as session:
    # Get configurations
    tac_config = session.get_tac_config()
    ago_config = session.get_ago_config()
    fp8_policy = session.get_fp8_policy()

    # Apply configurations to your training loop
    # ...

    # Submit metrics
    session.submit_metrics(step=100, metrics={
        "loss": 2.5,
        "tokens_per_sec": 50000,
    })
```

## Features

### Topology-Aware Collectives (TAC)

```python
from gpu_aware.tac import apply_process_group

# Apply optimized process groups
pg = apply_process_group(tac_config)
```

### Async Gradient Overlap (AGO)

```python
from gpu_aware.ago import register_comm_hook

# Register communication hook for DDP
hook = register_comm_hook(model, ago_config)
```

### FP8 Precision

```python
from gpu_aware import fp8

manager = fp8.connect()
policy = manager.request_policy(model_id="gpt-7b")
model = manager.wrap_model(model, policy)
```

## Lightning and Hugging Face Trainer

```bash
pip install -e '.[lightning]'   # or '.[hf]'
```

```python
from gpu_aware.integrations.lightning import ObukaCallback        # Lightning
from gpu_aware.integrations.hf import ObukaTrainerCallback        # HF Trainer
```

Each callback applies TAC, FP8 and AGO at the right point in the framework's
lifecycle and records what engaged in `callback.feature_status`. Guide:
[`documentation/docs/adoption/framework-callbacks.md`](../documentation/docs/adoption/framework-callbacks.md);
examples: `examples/lightning_cpu.py`, `examples/hf_trainer_cpu.py`.

## Requirements

- Python 3.11+
- PyTorch 2.1+
- pynng (for agent communication)

## Development

```bash
pip install -e ".[dev]"
pytest tests/
```
