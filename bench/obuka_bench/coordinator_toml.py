"""Generate the instance-side coordinator TOML from an arm's planner mode.

``onstart.sh`` calls this as ``python3 -m obuka_bench.coordinator_toml`` so the
generated ``coordinator.toml`` actually selects independent vs joint planning.
"""

from __future__ import annotations

import os
import sys


def coordinator_toml(planner: str) -> str:
    """Return coordinator TOML for ``planner`` (``independent`` or ``joint``)."""
    if planner == "independent":
        joint_planning = "false"
    elif planner == "joint":
        joint_planning = "true"
    else:
        raise ValueError(
            f"unknown planner {planner!r}; expected 'independent' or 'joint'"
        )

    return (
        'node_id = "coordinator-1"\n'
        "[coordinator]\n"
        'admin_addr = "0.0.0.0:8080"\n'
        'nng_addr = "tcp://0.0.0.0:9000"\n'
        f"joint_planning = {joint_planning}\n"
        "[storage]\n"
        'data_dir = "/var/lib/gpu-aware/coordinator"\n'
    )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    planner = args[0] if args else os.environ.get("OBUKA_PLANNER", "independent")
    try:
        sys.stdout.write(coordinator_toml(planner))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
