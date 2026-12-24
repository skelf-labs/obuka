# Integration checklist — one sprint

A day-by-day adoption plan an ML platform team can execute without
calling for help. The deliverable at the end of the sprint is a real
measured speedup on your own hardware *and* the obuka coordinator + agent
running alongside your existing training jobs as a non-critical service.

If you're at this page, you've already worked through
[Should you use obuka?](index.md). If not, read that first — it's a
ten-minute filter.

## Day 1 — Capacity & compatibility check

**Goal**: rule it out before you spend any more time.

- [ ] Confirm hardware: at least one host with SM ≥ 8.9 (Ada / Hopper) GPUs
      if FP8 is desired. Check with `nvidia-smi --query-gpu=compute_cap --format=csv`.
- [ ] Confirm software: PyTorch ≥ 2.4, NCCL ≥ 2.18, CUDA ≥ 12.0. Cross-check
      against [`docs/compatibility.md`](https://github.com/skelf-labs/obuka/blob/main/docs/compatibility.md).
- [ ] Confirm topology: are GPUs PCIe-only between cards, NVLink, or
      multi-node? This determines which features will actually show benefit
      (see [Where it fits](where-it-fits.md)).
- [ ] Identify a long-lived host for the coordinator process. Single
      coordinator is fine for a pilot; HA (Raft 3-node) is a Week-2 concern.
- [ ] Pick one training workload to use as the measurement target. Smaller
      is better for a first pilot (1B–7B params, < 1-hour training).

**Decision gate**: if any of these are no, stop and re-read
[Should you use obuka?](index.md). The pilot won't succeed otherwise.

## Day 2 — Install + dry-run smoke

**Goal**: control plane and harness running locally on your dev box, no
GPUs needed.

```bash
git clone https://github.com/skelf-labs/obuka.git && cd obuka
sudo apt-get install -y libclang-dev libssl-dev pkg-config cmake

# Build everything (~5 min on 8 cores)
cargo build --release --workspace

# Verify the tests pass
cargo test --workspace -- --test-threads=1
(cd python && python3 -m pytest tests/ -v)

# Install the bench harness for measurement (for live runs add the vast.ai
# CLI: `uv sync --extra vastai` in bench/, or pip install -e 'bench[vastai]')
pip install -e bench

# Dry-run a smoke test against the experiment matrix (no GPU spend)
obuka-bench run bench/experiments/smoke_1gpu.yaml --budget 50 --max-lifetime 30
```

**Verification**: dry-run prints a previewed `vastai create instance …`
command with the right `--image`, `--label obuka-baseline-…`, and the
B2/Hetzner credentials it would forward. If the preview matches what you
expected, the harness is wired correctly.

## Day 3 — First single-arm measurement on production cluster

**Goal**: prove the integration on *your* hardware, not on rented vast.ai.

This is where the sprint diverges depending on whether you're running on
prem or in cloud — the steps below assume on-prem. For rented
short-term boxes, point the bench harness at vast.ai using the same
flow as our measurements (see
[`bench/experiments/`](https://github.com/skelf-labs/obuka/tree/main/bench/experiments)).

!!! warning "The container images are not public yet"
    The release workflow builds images only on a manual run, and the images
    built so far are private, so the `ghcr.io/skelf-labs/obuka-*` pulls below
    fail for now. Build from source
    ([Installation](../getting-started/installation.md#build-from-source)) until they are published.

1. Pick one node from your cluster. Install the obuka coordinator and
   agent:
   ```bash
   docker pull ghcr.io/skelf-labs/obuka-coordinator:latest
   docker pull ghcr.io/skelf-labs/obuka-agent:latest
   ```
2. Start the coordinator (config in `bench/experiments/smoke_1gpu.yaml`
   for reference):
   ```bash
   docker run -d --network host \
     -v /var/lib/obuka:/var/lib/gpu-aware \
     ghcr.io/skelf-labs/obuka-coordinator:latest \
     serve --admin-addr 0.0.0.0:8080 --nng-addr tcp://0.0.0.0:9000
   ```
3. Start the agent on the training node, pointing at the coordinator.
4. Wire your existing training script via the SDK:
   ```python
   from gpu_aware import connect
   from gpu_aware.tac import nccl_env_from_plan
   import os

   agent = connect()
   session = agent.start_session(run_id="pilot-1", model_id="my-model")

   # TAC env MUST be set before init_process_group
   os.environ.update(nccl_env_from_plan(session.get_tac_config()))

   # ... your existing torch.distributed.init_process_group, DDP wrap, etc.
   ```
5. Run a 50-step baseline measurement. Record step time, tokens/s, peak
   memory.

**Decision gate**: did the session connect? Look for
`feature_status: {'session': 'connected'}` in the runner's stdout. If
the session timed out, jump to
[Troubleshooting](../operations/troubleshooting.md).

## Day 4 — Enable AGO + FP8 individually

**Goal**: confirm each optimization engages and measure its solo
contribution.

1. Re-run with `features=[ago]` only. Compare step time and tokens/s vs
   Day 3 baseline.
2. Re-run with `features=[fp8]` only. Verify `fp8_layers_swapped > 0` in
   the result — if zero, the SDK auto-skipped (check
   `fp8_skipped` field for the reason: pre-Ada hardware,
   `nn.MultiheadAttention`-shaped model, etc.).
3. Record both numbers.

**Decision gate**: At this point you have measured the
solo speedups on your hardware. If they're way below what we measured
(< 1.05× FP8 on Hopper / < 1.10× FP8 on Ada), something is wrong with
the layer swap — open an issue.

## Day 5 — All features, ramp to full sweep

**Goal**: get the measured peak that we'd cite in a sales conversation.

1. Run `features=[tac,ago,fp8] planner=independent` — the bolt-together
   baseline.
2. Run `features=[tac,ago,fp8] planner=joint` — the co-designed plan.
3. Compare to your Day 3 baseline. **This is the number that should go
   to your director.**

For reference, this is the same shape as our 8×RTX 4090 measurement that
hit 2.51× ([`superadd_8x4090`](../reference/measured-results.md)).

## Day 6 — Observability + alerting

**Goal**: production posture, not a science project.

- [ ] Coordinator metrics scrape: `curl http://coord:8080/metrics` exposes
      `gpu_aware_*` gauges (leader, ready, agents, plan version per
      feature). Plug into Prometheus.
- [ ] Alert on `gpu_aware_coordinator_is_leader == 0` for > 60s (the
      cluster lost its planner).
- [ ] Alert on agent count dropping unexpectedly (the SDK loses its IPC
      socket → silent degrade to baseline).
- [ ] Alert on TLS / API-key auth failures (`/healthz` always public,
      `/api/v1/*` should fail without your key).
- [ ] Plug `feature_status` from each training job's result into your
      experiment tracker. If FP8 silently skipped, you want to know
      before the next sprint planning meeting, not after.

## Day 7 — Hand-off

**Goal**: it's not yours anymore.

- [ ] Runbook: how to restart the coordinator without losing plans.
- [ ] Runbook: how to roll back if obuka degrades a training run.
- [ ] Capacity plan: when to add HA (3-node Raft), when to shard by
      cluster.
- [ ] Document the measured baseline + features-stacked numbers from
      Day 5 in your team wiki.
- [ ] Set a 4-week review.

## After the sprint

- If everything worked: congratulations, you're on obuka.
- If FP8 silently skipped on hardware you expected it to work on: open
  an issue with the `feature_status` JSON.
- If the joint planner picked something unexpected: also an issue. The
  cost model has a default 1.3B GPT profile assumption; for very
  different workloads it may need tuning. See
  [Getting help](getting-help.md).
- If you want a second pair of eyes on any of this:
  [Getting help](getting-help.md).
