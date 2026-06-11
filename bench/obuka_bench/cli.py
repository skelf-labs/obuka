"""``obuka-bench`` command-line interface.

Dry-run is the default for every command that could spend money. A real run
requires the explicit ``--live`` flag. Examples:

    obuka-bench package                      # build the bundle locally
    obuka-bench run experiments/ablation_8xh100.yaml   # dry-run plan
    obuka-bench run experiments/ablation_8xh100.yaml --live --budget 40
    obuka-bench reap --kill-all --live       # emergency teardown of everything
    obuka-bench status                       # list live instances + records
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import BenchConfig
from .experiments import Experiment
from .package import build_bundle
from .reaper import reap
from .sweep import Sweep
from .vast import VastClient


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--live", action="store_true", help="actually provision/spend (default: dry-run)")
    p.add_argument("--config", type=Path, default=None, help="optional YAML config file")
    p.add_argument("--budget", type=float, default=None, help="USD cap for the sweep")
    p.add_argument("--max-lifetime", type=int, default=None, help="per-instance max minutes")
    # Offer-search overrides (smoke tests want 1 cheap GPU, not the 8xH100 default).
    p.add_argument("--gpu-name", default=None, help="vast.ai gpu_name token (e.g. RTX_4090, H100_SXM)")
    p.add_argument("--num-gpus", type=int, default=None, help="GPUs per instance")
    p.add_argument("--max-price-per-hour", type=float, default=None, help="$/hr ceiling per instance")
    p.add_argument("--image", default=None, help="vast.ai docker image override (e.g. pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel for faster pulls on multi-GPU hosts)")
    p.add_argument("-v", "--verbose", action="store_true")


def _cfg(args: argparse.Namespace) -> BenchConfig:
    overrides: dict = {}
    for k in ("gpu_name", "num_gpus", "max_price_per_hour", "image"):
        v = getattr(args, k, None)
        if v is not None:
            overrides[k] = v
    return BenchConfig.load(
        config_path=args.config,
        dry_run=not args.live,
        budget_usd=args.budget,
        max_lifetime_min=args.max_lifetime,
        vast_overrides=overrides or None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="obuka-bench", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pkg = sub.add_parser("package", help="build the experiment bundle locally")
    _add_common(p_pkg)

    p_run = sub.add_parser("run", help="run an experiment sweep")
    p_run.add_argument("experiment", type=Path, help="experiment YAML")
    _add_common(p_run)

    p_reap = sub.add_parser("reap", help="destroy expired/forced instances (safety backstop)")
    p_reap.add_argument("--run-id", default=None)
    p_reap.add_argument("--kill-run", action="store_true", help="destroy all instances for --run-id")
    p_reap.add_argument("--kill-all", action="store_true", help="destroy EVERYTHING, incl. orphans")
    _add_common(p_reap)

    p_status = sub.add_parser("status", help="list live vast.ai instances")
    _add_common(p_status)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.cmd == "package":
        bundle, sha = build_bundle()
        print(f"bundle: {bundle}\nsha256: {sha}")
        return 0

    if args.cmd == "run":
        cfg = _cfg(args)
        exp = Experiment.from_file(args.experiment)
        run_id = Sweep(cfg).run(exp)
        print(f"run_id: {run_id} (dry_run={cfg.dry_run})")
        return 0

    if args.cmd == "reap":
        cfg = _cfg(args)
        destroyed = reap(cfg, run_id=args.run_id, kill_run=args.kill_run, kill_all=args.kill_all)
        print(f"destroyed {len(destroyed)} instance(s): {destroyed}")
        return 0

    if args.cmd == "status":
        cfg = _cfg(args)
        for inst in VastClient(cfg).show_instances():
            print(inst.get("id"), inst.get("actual_status"), inst.get("gpu_name"), inst.get("dph_total"))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
