"""Build the reproducible experiment bundle uploaded to object storage.

The bundle is a single tarball that an instance downloads on boot. It pins the
exact obuka source at a git SHA plus the bench runner, so a run is fully
described by (bundle sha, experiment spec, seeds). Build artefacts and the
bench controller's own venv are excluded.
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .config import REPO_ROOT

logger = logging.getLogger("obuka_bench.package")

# Paths under REPO_ROOT included in the bundle. Keep this tight: source + SDK +
# runner + experiment specs only.
INCLUDE = [
    "crates",
    "Cargo.toml",
    "python",
    "bench/obuka_bench",
    "bench/runner.py",
    "bench/onstart.sh",
    "bench/experiments",
    # dashboard/dist is gitignored (build output) but the coordinator embeds it
    # via rust-embed at compile time, so the placeholder must ship in the bundle
    # or `cargo build --workspace` fails on the instance.
    "dashboard/dist",
    # The workspace-root Cargo.toml is *also* a [package] (gpu-aware-tests)
    # whose only targets live under tests/. Without this, cargo builds on the
    # instance with "no targets specified in the manifest".
    "tests",
]
EXCLUDE_SUFFIXES = (".pyc",)
EXCLUDE_DIRS = {"target", "__pycache__", ".git", "node_modules", ".venv", ".pytest_cache"}


def git_sha(repo: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = set(Path(info.name).parts)
    if parts & EXCLUDE_DIRS:
        return None
    if info.name.endswith(EXCLUDE_SUFFIXES):
        return None
    return info


def build_bundle(out_dir: Path | None = None, repo: Path = REPO_ROOT) -> tuple[Path, str]:
    """Create the bundle tarball; return (path, sha256)."""
    out_dir = out_dir or Path(tempfile.gettempdir())
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = out_dir / "obuka-bundle.tar.gz"

    with tarfile.open(bundle, "w:gz") as tar:
        for rel in INCLUDE:
            src = repo / rel
            if not src.exists():
                logger.warning("bundle include missing, skipping: %s", rel)
                continue
            tar.add(src, arcname=rel, filter=_filter)

    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    logger.info("built bundle %s (%d bytes, sha256=%s)", bundle, bundle.stat().st_size, sha[:12])
    return bundle, sha
