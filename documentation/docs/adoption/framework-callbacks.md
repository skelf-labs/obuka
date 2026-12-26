# PyTorch Lightning and Hugging Face Trainer callbacks

If you train with Lightning or the Hugging Face `Trainer`, you do not need to
rewrite your loop around `TrainingHooks`. One callback connects to the node's
obuka agent, applies the plan, and reports which features engaged.

```bash
pip install -e 'python[lightning]'   # PyTorch Lightning 2.2+
pip install -e 'python[hf]'          # transformers 4.40+ and accelerate
```

Both callbacks live in `gpu_aware.integrations` and share one core
(`gpu_aware.integrations.common.ObukaRun`), so they apply features in the same
order as the bench runner:

| Feature | When it has to happen | Lightning (`ObukaCallback`) | HF `Trainer` (`ObukaTrainerCallback`) |
|---|---|---|---|
| TAC (NCCL environment) | before the process group exists | callback constructor | callback constructor (build it before `TrainingArguments`) |
| FP8 (`te.Linear` swap) | before the optimizer is built | `setup("fit")` | `prepare_model(model)`, called before `Trainer(...)` |
| FP8 autocast | around each forward/backward | between `on_train_batch_start` and `on_train_batch_end` | between `on_step_begin` and `on_step_end` |
| DDP bucket cap from the AGO plan | when DDP is constructed | `DDPStrategy(**cb.ddp_kwargs())` | `TrainingArguments(**cb.training_args_kwargs())` |
| AGO comm hook | after the DDP wrap, before the first backward | `on_fit_start` | `attach(trainer)` then first `on_step_begin` |
| Step metrics to the agent | every `metrics_interval` steps | `on_train_batch_end` (step time, loss) | `on_step_end` (step time, last logged loss) |

Anything that cannot be applied is written to `callback.feature_status` and
logged as a warning, never dropped silently.

## Lightning

```python
from lightning.pytorch import Trainer
from lightning.pytorch.strategies import DDPStrategy
from gpu_aware.integrations.lightning import ObukaCallback

obuka = ObukaCallback(run_id="run-1", model_id="gpt-7b")   # before Trainer(...)
trainer = Trainer(accelerator="gpu", devices=8,
                  strategy=DDPStrategy(**obuka.ddp_kwargs()),
                  callbacks=[obuka])
trainer.fit(model, datamodule)
print(obuka.feature_status)
```

## Hugging Face Trainer

```python
from transformers import Trainer, TrainingArguments
from gpu_aware.integrations.hf import ObukaTrainerCallback

obuka = ObukaTrainerCallback(run_id="run-1", model_id="gpt-7b")      # 1. TAC env
args = TrainingArguments(output_dir="out", **obuka.training_args_kwargs())  # 2. process group
model = obuka.prepare_model(model)                                   # 3. FP8 swap
trainer = Trainer(model=model, args=args, train_dataset=ds, callbacks=[obuka])  # 4. optimizer
obuka.attach(trainer)                                                # 5. AGO hook
trainer.train()
```

Pass the callback to `Trainer` as usual and call `attach(trainer)` before
training. The callback registers the AGO hook on `trainer.model_wrapped` at
the first training step, after Accelerate constructs DDP and before backward.
Without attachment, or if the model is not DDP, the hook is skipped with a
reason in `feature_status`. Single-process training does not need a comm hook.

## Try it on a CPU

[`examples/lightning_cpu.py`](https://github.com/skelf-labs/obuka/blob/main/examples/lightning_cpu.py)
and [`examples/hf_trainer_cpu.py`](https://github.com/skelf-labs/obuka/blob/main/examples/hf_trainer_cpu.py)
train a tiny regressor on CPU, in one process or as two gloo ranks:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e 'python[lightning,hf]'
export OBUKA_EXAMPLE_MOCK=1          # no agent running: use the SDK's canned plans
python examples/lightning_cpu.py
torchrun --standalone --nproc_per_node=2 examples/lightning_cpu.py
torchrun --standalone --nproc_per_node=2 examples/hf_trainer_cpu.py
```

Each prints `feature_status`, for example (Lightning, 2 ranks, mock agent):

```json
{
  "session": "connected (mock agent: canned plans)",
  "tac": {"nccl_env": {}},
  "fp8": "skipped: no CUDA device (FP8 needs SM 8.9+ and Transformer Engine)",
  "ago_bucket_cap_mb": 25,
  "ago_hook": "registered: plain averaged all_reduce (no CUDA device, so no overlap)"
}
```

## What the CPU run shows, and what it does not

CI runs both callbacks on CPU with the mock agent, including a 2-rank gloo run
under `torchrun` whose final weights must equal a plain-DDP run's. That checks
the plumbing: each feature is applied at the right point in the framework's
lifecycle, the DDP bucket cap reaches DDP, the AGO hook trains exactly like
DDP's own averaged all-reduce, and metrics reach the agent.

It does not show any speed-up. On CPU:

- the mock agent (used when `pynng` is missing, or forced with
  `OBUKA_EXAMPLE_MOCK=1`; see [#31](https://github.com/skelf-labs/obuka/issues/31))
  returns canned plans with no rings and no buckets, so TAC sets no variables
  and the bucket cap is DDP's default 25 MB;
- the AGO hook has no CUDA stream to overlap on, so it is a plain averaged
  all-reduce;
- FP8 is skipped.

With a real agent the picture is the same today: at the current commit the
agent cannot parse the coordinator's plans, so the SDK receives no TAC rings,
no AGO buckets and a disabled FP8 policy
([#26](https://github.com/skelf-labs/obuka/issues/26)). The callbacks record
that faithfully in `feature_status`.

The GPU path (TE layer swap and AGO overlap inside the frameworks' DDP) has
not been run yet. For measured results on GPUs see
[Measured results](../reference/measured-results.md).
