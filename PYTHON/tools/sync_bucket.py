"""Sync local LJ-S320 session folders with the shared Technoform S3 storage bucket."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[1]
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from ljs_core.storage import (
    download_session_from_bucket,
    get_s3_client,
    sync_session_to_bucket,
)


def _list_prefixes(prefix: str, env_path: Path | None) -> int:
    client, bucket = get_s3_client(env_path)
    norm = prefix.strip("/")
    norm_prefix = (norm + "/") if norm else ""
    resp = client.list_objects_v2(Bucket=bucket, Prefix=norm_prefix, Delimiter="/")
    prefixes = [p["Prefix"] for p in resp.get("CommonPrefixes", [])]
    files = [o["Key"] for o in resp.get("Contents", [])]
    print(f"Bucket: {bucket} | Prefix: {norm_prefix or '<root>'}")
    print(f"Subfolders ({len(prefixes)}):")
    for item in prefixes:
        print(f"  {item}")
    if files:
        print(f"Direct files ({len(files)}):")
        for item in files[:20]:
            print(f"  {item}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Push, pull, or list LJ-S320 scan sessions in the shared S3 bucket."
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to .env file (auto-discovered in workspace root by default).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List folders under a bucket prefix.")
    p_list.add_argument("--prefix", default="Technoform/", help="Prefix to inspect.")

    p_push = sub.add_parser("push", help="Idempotently upload a local session folder to S3.")
    p_push.add_argument("session_dir", type=Path, help="Local session directory.")
    p_push.add_argument(
        "--prefix",
        default=None,
        help="Remote S3 prefix (default: Technoform/raw/<session_dir_name>).",
    )
    p_push.add_argument("--dry-run", action="store_true")
    p_push.add_argument("--force", action="store_true")

    p_pull = sub.add_parser("pull", help="Download a session folder from S3.")
    p_pull.add_argument("remote_prefix", help="Remote S3 prefix (e.g. Technoform/raw/20261215_LJS320_phase0).")
    p_pull.add_argument("dest_dir", type=Path, help="Destination local directory.")
    p_pull.add_argument("--dry-run", action="store_true")
    p_pull.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "list":
        return _list_prefixes(args.prefix, args.env_file)
    if args.command == "push":
        res = sync_session_to_bucket(
            args.session_dir,
            remote_prefix=args.prefix,
            env_path=args.env_file,
            dry_run=args.dry_run,
            force=args.force,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.command == "pull":
        res = download_session_from_bucket(
            args.remote_prefix,
            args.dest_dir,
            env_path=args.env_file,
            dry_run=args.dry_run,
            force=args.force,
        )
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
