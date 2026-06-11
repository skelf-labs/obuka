---
name: Bug report
about: Something is broken; help us reproduce and fix it
labels: bug
---

## What happened
<!-- A clear description of the bug. -->

## Expected
<!-- What did you expect to happen? -->

## Reproduce
<!-- Minimal steps. If it's a runtime issue, include the config (with secrets
     redacted) and the exact commands you ran. -->

```bash
# example
cargo build --release
./target/release/gpu-aware-coordinator --config coordinator.toml serve
curl http://127.0.0.1:8080/healthz
```

## Logs / output
<!-- Coordinator log, agent log, and the runner output if applicable. -->

```text
```

## Environment
- obuka commit/tag: `<git rev-parse HEAD>`
- Rust: `<rustc --version>`
- OS: `<uname -a>`
- GPUs / driver / NCCL / CUDA: `<nvidia-smi | head -3>`
- PyTorch (if SDK): `<python -c "import torch; print(torch.__version__)">`

## Anything else
<!-- Workarounds, related issues, suspicions. -->
