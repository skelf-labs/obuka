"""Framework integrations for the obuka SDK.

Each integration lives in its own module and imports its framework lazily, so
``import gpu_aware`` never pulls in Lightning or Transformers:

- :mod:`gpu_aware.integrations.lightning`: ``ObukaCallback`` for PyTorch
  Lightning (``pip install 'gpu-aware[lightning]'``).
- :mod:`gpu_aware.integrations.hf`: ``ObukaTrainerCallback`` for the Hugging
  Face ``Trainer`` (``pip install 'gpu-aware[hf]'``).

Both share :class:`gpu_aware.integrations.common.ObukaRun`, which applies a plan
in the order the bench runner uses: TAC environment before the process group
exists, FP8 layer swap before the optimizer is built, DDP bucket cap and AGO
comm hook at the DDP wrap. Anything that cannot be applied is recorded in
``feature_status`` and logged as skipped, never silently dropped.
"""

from gpu_aware.integrations.common import ObukaRun

__all__ = ["ObukaRun"]
