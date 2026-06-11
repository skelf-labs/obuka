"""Hetzner object storage (S3-compatible) client.

Wraps boto3 against Hetzner's S3 endpoint. Used to (a) stage the experiment
bundle that instances download on boot, (b) persist instance manifests the
reaper relies on for guaranteed teardown, and (c) collect results/logs.

In dry-run mode no network calls are made; operations are logged and reads
return empty results so the orchestration logic can be exercised offline.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

from .config import BenchConfig, HetznerConfig

logger = logging.getLogger("obuka_bench.storage")


class HetznerStorage:
    def __init__(self, cfg: BenchConfig) -> None:
        self._dry_run = cfg.dry_run
        self._hetzner: HetznerConfig | None = cfg.hetzner
        self._client = None  # lazily created boto3 client
        # Sandbox every key under this prefix so we share buckets cleanly.
        self._prefix = (cfg.hetzner.prefix if cfg.hetzner else "").strip("/")

    @property
    def bucket(self) -> str:
        if self._hetzner is None:
            return "<dry-run-bucket>"
        return self._hetzner.bucket

    @property
    def prefix(self) -> str:
        return self._prefix

    def _k(self, key: str) -> str:
        """Prepend the namespace prefix to every object key."""
        if not self._prefix:
            return key
        return f"{self._prefix}/{key.lstrip('/')}"

    def _s3(self):
        if self._client is not None:
            return self._client
        if self._hetzner is None:
            raise RuntimeError("Hetzner credentials required for a live storage op")
        import boto3  # imported lazily so dry-run needs no boto3 installed

        self._client = boto3.client(
            "s3",
            endpoint_url=self._hetzner.endpoint,
            aws_access_key_id=self._hetzner.access_key,
            aws_secret_access_key=self._hetzner.secret_key,
            region_name=self._hetzner.region,
        )
        return self._client

    # --- writes -----------------------------------------------------------

    def upload_file(self, local: Path, key: str) -> str:
        full = self._k(key)
        uri = f"s3://{self.bucket}/{full}"
        if self._dry_run:
            logger.info("[dry-run] upload %s -> %s", local, uri)
            return uri
        self._s3().upload_file(str(local), self.bucket, full)
        logger.info("uploaded %s -> %s", local, uri)
        return uri

    def put_json(self, key: str, obj: Any) -> str:
        full = self._k(key)
        uri = f"s3://{self.bucket}/{full}"
        data = json.dumps(obj, indent=2, default=str).encode()
        if self._dry_run:
            logger.info("[dry-run] put_json %s (%d bytes)", uri, len(data))
            return uri
        self._s3().put_object(Bucket=self.bucket, Key=full, Body=data)
        logger.info("put_json %s", uri)
        return uri

    # --- reads ------------------------------------------------------------

    def get_json(self, key: str) -> Any | None:
        full = self._k(key)
        if self._dry_run:
            logger.info("[dry-run] get_json s3://%s/%s -> None", self.bucket, full)
            return None
        try:
            resp = self._s3().get_object(Bucket=self.bucket, Key=full)
        except Exception:  # noqa: BLE001 - missing key is a normal "None"
            return None
        return json.loads(resp["Body"].read())

    def presigned_url(self, key: str, expires_in_sec: int = 3600) -> str:
        """Time-limited GET URL the instance uses to fetch the bundle.

        Avoids embedding credentials in the bundle path and works for private
        B2 / Hetzner buckets.
        """
        full = self._k(key)
        if self._dry_run or self._hetzner is None:
            return f"https://dryrun.local/{full}?expires={expires_in_sec}"
        return self._s3().generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": full},
            ExpiresIn=expires_in_sec,
        )

    def list_keys(self, prefix: str) -> list[str]:
        full_prefix = self._k(prefix)
        if self._dry_run:
            logger.info("[dry-run] list_keys %s -> []", full_prefix)
            return []
        # Strip the harness prefix from returned keys so callers can use them
        # unmodified in subsequent get_json/put_json calls.
        strip = (self._prefix + "/") if self._prefix else ""
        keys: list[str] = []
        paginator = self._s3().get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=full_prefix):
            for item in page.get("Contents", []):
                k = item["Key"]
                keys.append(k[len(strip):] if strip and k.startswith(strip) else k)
        return keys

    def download_dir(self, prefix: str, dest: Path) -> list[Path]:
        """Download every object under ``prefix`` into ``dest`` (used by analysis)."""
        out: list[Path] = []
        if self._dry_run:
            logger.info("[dry-run] download_dir %s -> %s", prefix, dest)
            return out
        full_prefix = self._k(prefix)
        strip = (self._prefix + "/") if self._prefix else ""
        for key in self.list_keys(prefix):
            rel = key[len(prefix):].lstrip("/")
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            full_key = (strip + key) if strip else key
            self._s3().download_file(self.bucket, full_key, str(target))
            out.append(target)
        return out
