"""CPU-only tests for the Phase-1 'make it real' helpers.

These cover the pure-Python logic that can be validated without a GPU,
torch, or Transformer Engine:
  - TAC -> NCCL env translation
  - AGO bucket-cap derivation from the plan
  - FP8 recipe builder degrading gracefully when TE is absent
The actual GPU effects (te.Linear swap, fp8_autocast, NCCL honoring the env)
are validated on the first vast.ai run.
"""

import logging

from gpu_aware import ago, fp8, tac
from gpu_aware.session import AgoBucketConfig, AgoConfig, Fp8Policy, TacConfig, TacRingConfig


# --- TAC: NCCL env from plan ------------------------------------------------

def test_nccl_env_empty_plan_is_empty():
    assert tac.nccl_env_from_plan(TacConfig()) == {}


def test_nccl_env_single_node_prefers_ring():
    cfg = TacConfig(rings=[TacRingConfig("r0", [0, 1, 2, 3], intra_node=True)])
    env = tac.nccl_env_from_plan(cfg)
    assert env["NCCL_ALGO"] == "Ring"
    assert env["NCCL_P2P_LEVEL"] == "NVL"


def test_nccl_env_multinode_hierarchical_uses_tree_and_cross_nic():
    cfg = TacConfig(rings=[
        TacRingConfig("intra0", [0, 1, 2, 3], intra_node=True),
        TacRingConfig("intra1", [4, 5, 6, 7], intra_node=True),
        TacRingConfig("inter", [0, 4], intra_node=False),
    ])
    env = tac.nccl_env_from_plan(cfg)
    assert env["NCCL_ALGO"] == "Tree"
    assert env["NCCL_CROSS_NIC"] == "1"


# --- AGO: bucket cap from plan ----------------------------------------------

def test_bucket_cap_defaults_when_empty():
    assert ago.bucket_cap_mb_from_config(AgoConfig(), default_mb=25) == 25


def test_bucket_cap_uses_max_plan_size():
    cfg = AgoConfig(buckets=[
        AgoBucketConfig(0, ["a"], size_mb=8),
        AgoBucketConfig(1, ["b"], size_mb=16),
    ])
    assert ago.bucket_cap_mb_from_config(cfg) == 16


# --- FP8: recipe builder degrades gracefully --------------------------------

def test_build_recipe_none_without_transformer_engine():
    # TE is not installed on the CPU box, so the builder must return None
    # (meaning "FP8 inactive") rather than raising.
    recipe = fp8.Fp8Manager._build_recipe(Fp8Policy(format="e4m3"), logging.getLogger("t"))
    assert recipe is None
