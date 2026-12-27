"""S3-compatible storage bucket sync using the workspace .env configuration."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any


def parse_env_file(env_path: str | Path) -> dict[str, str]:
    """Minimal zero-dependency .env file parser."""
    path = Path(env_path)
    if not path.exists():
        raise FileNotFoundError(f".env file not found: {path}")
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def find_env_file(start_dir: str | Path | None = None) -> Path:
    """Locate .env in start_dir or parent workspace directories."""
    base = Path(start_dir).resolve() if start_dir else Path(__file__).resolve().parent
    for candidate_dir in (base, *base.parents):
        candidate = candidate_dir / ".env"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate .env in the project or workspace root. "
        "Pass --env-file explicitly."
    )


def load_s3_config(env_path: str | Path | None = None) -> dict[str, str]:
    """Load S3 connection parameters from .env + process environment."""
    resolved = Path(env_path) if env_path else find_env_file()
    file_vars = parse_env_file(resolved)
    merged = {**file_vars, **os.environ}
    required = (
        "AWS_ENDPOINT_URL",
        "S3_BUCKET",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
    )
    missing = [key for key in required if not merged.get(key)]
    if missing:
        raise ValueError(
            f"Missing required S3 environment keys in {resolved}: {', '.join(missing)}"
        )
    return {
        "endpoint_url": merged["AWS_ENDPOINT_URL"],
        "region": merged.get("AWS_DEFAULT_REGION", "us-east-1"),
        "addressing_style": merged.get("AWS_S3_ADDRESSING_STYLE", "path"),
        "bucket": merged["S3_BUCKET"],
        "access_key_id": merged["AWS_ACCESS_KEY_ID"],
        "secret_access_key": merged["AWS_SECRET_ACCESS_KEY"],
        "env_path": str(resolved),
    }


def get_s3_client(env_path: str | Path | None = None):
    """Create a boto3 S3 client using the shared workspace .env file."""
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:
        raise RuntimeError(
            "boto3 is required to sync with the S3 bucket. "
            "Install it in this environment with: pip install boto3"
        ) from exc

    cfg = load_s3_config(env_path)
    client = boto3.client(
        "s3",
        endpoint_url=cfg["endpoint_url"],
        region_name=cfg["region"],
        aws_access_key_id=cfg["access_key_id"],
        aws_secret_access_key=cfg["secret_access_key"],
        config=Config(s3={"addressing_style": cfg["addressing_style"]}),
    )
    return client, cfg["bucket"]


def _md5_hex(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _list_remote_objects(client, bucket: str, prefix: str) -> dict[str, dict[str, Any]]:
    remote: dict[str, dict[str, Any]] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            remote[obj["Key"]] = {
                "size": int(obj["Size"]),
                "etag": str(obj.get("ETag", "")).strip('"'),
            }
    return remote


def sync_session_to_bucket(
    session_dir: str | Path,
    remote_prefix: str | None = None,
    env_path: str | Path | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Idempotently upload a local session directory to S3 under Technoform/raw/<session>/.

    Immutable binary files (.npz, images, point clouds) are skipped if the remote
    object already exists with the same size. Mutable metadata files (.json, .csv)
    are compared by MD5 against single-part ETags so updates always propagate.
    """
    local_root = Path(session_dir).resolve()
    if not local_root.is_dir():
        raise NotADirectoryError(f"Session directory not found: {local_root}")

    prefix = (remote_prefix or f"Technoform/raw/{local_root.name}").strip("/") + "/"
    client, bucket = get_s3_client(env_path)
    remote_index = _list_remote_objects(client, bucket, prefix)

    uploaded: list[str] = []
    skipped: list[str] = []
    total_uploaded_bytes = 0

    for local_file in sorted(p for p in local_root.rglob("*") if p.is_file()):
        if local_file.name.endswith(".tmp"):
            continue
        rel = local_file.relative_to(local_root).as_posix()
        key = prefix + rel
        local_size = local_file.stat().st_size

        existing = remote_index.get(key)
        should_upload = force or existing is None or existing["size"] != local_size
        if not should_upload and existing is not None:
            is_mutable = local_file.suffix.lower() in {".json", ".csv", ".txt", ".md"}
            if is_mutable:
                etag = existing["etag"]
                if "-" in etag or _md5_hex(local_file) != etag:
                    should_upload = True

        if not should_upload:
            skipped.append(key)
            continue

        if not dry_run:
            client.upload_file(str(local_file), bucket, key)
        uploaded.append(key)
        total_uploaded_bytes += local_size

    return {
        "bucket": bucket,
        "prefix": prefix,
        "dry_run": dry_run,
        "uploaded_count": len(uploaded),
        "skipped_count": len(skipped),
        "uploaded_bytes": total_uploaded_bytes,
        "uploaded_keys": uploaded,
    }


def download_session_from_bucket(
    remote_prefix: str,
    dest_dir: str | Path,
    env_path: str | Path | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Download a session folder from the S3 bucket to dest_dir, skipping matching files."""
    prefix = remote_prefix.strip("/") + "/"
    dest_root = Path(dest_dir).resolve()
    client, bucket = get_s3_client(env_path)
    remote_index = _list_remote_objects(client, bucket, prefix)

    downloaded: list[str] = []
    skipped: list[str] = []
    total_bytes = 0

    for key, info in sorted(remote_index.items()):
        rel = key[len(prefix) :]
        if not rel or rel.endswith("/"):
            continue
        local_path = dest_root / Path(rel)
        if not force and local_path.exists() and local_path.stat().st_size == info["size"]:
            skipped.append(key)
            continue
        if not dry_run:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = local_path.with_name(local_path.name + ".tmp")
            try:
                client.download_file(bucket, key, str(tmp_path))
                os.replace(tmp_path, local_path)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
        downloaded.append(key)
        total_bytes += info["size"]

    return {
        "bucket": bucket,
        "prefix": prefix,
        "dest_dir": str(dest_root),
        "dry_run": dry_run,
        "downloaded_count": len(downloaded),
        "skipped_count": len(skipped),
        "downloaded_bytes": total_bytes,
    }
