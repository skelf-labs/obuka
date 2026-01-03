# Python SDK Reference

Python SDK for integrating with the GPU-Aware Training Stack.

## Installation

```bash
# From PyPI (when published)
pip install gpu-aware

# From source
cd obuka/python
pip install -e .
```

## Quick Start

```python
from gpu_aware import GpuAwareClient
from gpu_aware.tac import TacOptimizer
from gpu_aware.ago import AgoHook
from gpu_aware.fp8 import Fp8Wrapper

# Connect to local agent
client = GpuAwareClient()

# Apply all optimizations
TacOptimizer.from_agent().apply_to_distributed()
model.register_comm_hook(state=None, hook=AgoHook.from_agent())
model = Fp8Wrapper.from_agent().wrap(model)
```

---

## GpuAwareClient

Main client for agent communication.

### Constructor

```python
GpuAwareClient(
    ipc_path: str = "/tmp/gpu-aware.ipc",
    timeout: float = 10.0
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `ipc_path` | str | `/tmp/gpu-aware.ipc` | Unix socket path |
| `timeout` | float | 10.0 | Request timeout in seconds |

### Methods

#### is_connected()

Check if connected to agent.

```python
def is_connected(self) -> bool
```

**Example:**

```python
client = GpuAwareClient()
if client.is_connected():
    print("Connected to agent")
```

#### get_plan()

Get optimization plan.

```python
def get_plan(self, plan_type: str) -> Optional[Dict]
```

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `plan_type` | str | Plan type: "tac", "ago", "fp8" |

**Returns:** Plan dictionary or None if not available.

**Example:**

```python
tac_plan = client.get_plan("tac")
if tac_plan:
    print(f"TAC version: {tac_plan['version']}")
```

#### get_status()

Get agent status.

```python
def get_status(self) -> Dict
```

**Returns:** Status dictionary.

**Example:**

```python
status = client.get_status()
print(f"Connected: {status['connected']}")
print(f"Leader: {status['leader']}")
```

---

## TacOptimizer

Topology-Aware Collectives optimizer.

### Constructor

```python
TacOptimizer(plan: Dict)
```

### Class Methods

#### from_agent()

Create from agent connection.

```python
@classmethod
def from_agent(
    cls,
    ipc_path: str = "/tmp/gpu-aware.ipc"
) -> TacOptimizer
```

**Example:**

```python
tac = TacOptimizer.from_agent()
```

### Methods

#### apply_to_distributed()

Apply TAC to PyTorch distributed.

```python
def apply_to_distributed(self) -> None
```

Configures NCCL process groups based on TAC plan.

**Example:**

```python
import torch.distributed as dist

dist.init_process_group(backend="nccl")
tac = TacOptimizer.from_agent()
tac.apply_to_distributed()
```

#### create_process_group()

Create optimized process group.

```python
def create_process_group(
    self,
    ranks: Optional[List[int]] = None
) -> ProcessGroup
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `ranks` | List[int] | None | Specific ranks (default: all) |

**Example:**

```python
# Intra-node group
intra_group = tac.create_process_group(ranks=[0, 1, 2, 3])
```

---

## AgoHook

Async Gradient Overlap communication hook.

### Constructor

```python
AgoHook(plan: Dict)
```

### Class Methods

#### from_agent()

Create from agent connection.

```python
@classmethod
def from_agent(
    cls,
    ipc_path: str = "/tmp/gpu-aware.ipc"
) -> AgoHook
```

### Usage

Register with DDP model:

```python
from torch.nn.parallel import DistributedDataParallel as DDP
from gpu_aware.ago import AgoHook

model = DDP(model)
hook = AgoHook.from_agent()
model.register_comm_hook(state=None, hook=hook)
```

### Methods

#### __call__()

Hook implementation (called by PyTorch).

```python
def __call__(
    self,
    state: Any,
    bucket: Any
) -> torch.futures.Future
```

---

## Fp8Wrapper

FP8 precision wrapper.

### Constructor

```python
Fp8Wrapper(plan: Dict)
```

### Class Methods

#### from_agent()

Create from agent connection.

```python
@classmethod
def from_agent(
    cls,
    model_id: Optional[str] = None,
    ipc_path: str = "/tmp/gpu-aware.ipc"
) -> Fp8Wrapper
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_id` | str | None | Model identifier for policy lookup |
| `ipc_path` | str | `/tmp/gpu-aware.ipc` | Unix socket path |

### Methods

#### wrap()

Wrap model with FP8.

```python
def wrap(self, model: nn.Module) -> nn.Module
```

**Example:**

```python
fp8 = Fp8Wrapper.from_agent()
model = fp8.wrap(model)
```

#### start_calibration()

Start calibration phase.

```python
def start_calibration(self) -> None
```

**Example:**

```python
fp8.start_calibration()
# Run warmup steps
for i in range(512):
    output = model(batch)
    loss.backward()
fp8.end_calibration()
```

#### end_calibration()

End calibration phase.

```python
def end_calibration(self) -> None
```

---

## Fp8Config

FP8 configuration.

### Constructor

```python
Fp8Config(
    format: str = "E4M3",
    scale_granularity: str = "tensor",
    fallback_layers: Optional[List[str]] = None
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `format` | str | "E4M3" | FP8 format: "E4M3" or "E5M2" |
| `scale_granularity` | str | "tensor" | Granularity: "tensor" or "channel" |
| `fallback_layers` | List[str] | None | Layers to keep in BF16 |

**Example:**

```python
config = Fp8Config(
    format="E4M3",
    fallback_layers=["lm_head", "embed_tokens"]
)
wrapper = Fp8Wrapper(config)
```

---

## Complete Example

```python
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from gpu_aware import GpuAwareClient
from gpu_aware.tac import TacOptimizer
from gpu_aware.ago import AgoHook
from gpu_aware.fp8 import Fp8Wrapper

def setup_distributed():
    dist.init_process_group(backend="nccl")

def create_model():
    return torch.nn.Transformer(d_model=512, nhead=8)

def main():
    # Initialize distributed
    setup_distributed()

    # Create model
    model = create_model().cuda()

    # Apply TAC
    tac = TacOptimizer.from_agent()
    tac.apply_to_distributed()

    # Wrap with DDP
    model = DDP(model)

    # Apply AGO
    hook = AgoHook.from_agent()
    model.register_comm_hook(state=None, hook=hook)

    # Apply FP8
    fp8 = Fp8Wrapper.from_agent()
    model = fp8.wrap(model)

    # Calibration phase
    fp8.start_calibration()
    for i in range(512):
        # Warmup steps
        pass
    fp8.end_calibration()

    # Training loop
    optimizer = torch.optim.Adam(model.parameters())
    for epoch in range(100):
        for batch in dataloader:
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output)
            loss.backward()
            optimizer.step()

if __name__ == "__main__":
    main()
```

---

## Exceptions

### ConnectionError

Raised when agent connection fails.

```python
try:
    client = GpuAwareClient()
except ConnectionError as e:
    print(f"Failed to connect: {e}")
```

### TimeoutError

Raised when request times out.

```python
try:
    plan = client.get_plan("tac")
except TimeoutError:
    print("Request timed out")
```

### PlanNotFoundError

Raised when plan is not available.

```python
from gpu_aware.exceptions import PlanNotFoundError

try:
    tac = TacOptimizer.from_agent()
except PlanNotFoundError:
    print("TAC plan not generated yet")
```
