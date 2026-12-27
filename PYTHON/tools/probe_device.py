"""Phase 0 read-only KEYENCE LJ-S320 probe and optional lossless smoke scan."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[1]
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from ljs_core.device import (
    DEFAULT_COMMAND_PORT,
    DEFAULT_HIGH_SPEED_PORT,
    DEFAULT_IP_ADDRESS,
    LJSScanAcquirerCore,
    probe_device,
)
from ljs_core.qc import compute_scan_qc
from ljs_core.session import SessionStore
from ljs_core.storage import sync_session_to_bucket


def _parse_ip(ip_str: str) -> tuple[int, int, int, int]:
    parts = [int(p.strip()) for p in ip_str.split(".")]
    if len(parts) != 4 or any(p < 0 or p > 255 for p in parts):
        raise argparse.ArgumentTypeError(f"Invalid IPv4 address: {ip_str}")
    return (parts[0], parts[1], parts[2], parts[3])


def _default_session_dir() -> Path:
    workspace_root = PYTHON_DIR.parents[1]
    date_str = datetime.now().strftime("%Y%m%d")
    return workspace_root / "data" / "raw" / f"{date_str}_LJS320_phase0"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only KEYENCE LJ-S320 probe and optional lossless smoke scan."
    )
    parser.add_argument(
        "--ip",
        type=_parse_ip,
        default=DEFAULT_IP_ADDRESS,
        help="Controller IPv4 address (default: 192.168.0.1)",
    )
    parser.add_argument("--command-port", type=int, default=DEFAULT_COMMAND_PORT)
    parser.add_argument("--high-speed-port", type=int, default=DEFAULT_HIGH_SPEED_PORT)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument(
        "--smoke-scan",
        action="store_true",
        help="Trigger one lossless smoke scan, save .npz + JSON + quicklook PNG, and print QC.",
    )
    parser.add_argument(
        "--session-dir",
        type=Path,
        default=None,
        help="Local session directory for smoke scan output (default: <workspace>/data/raw/<date>_LJS320_phase0).",
    )
    parser.add_argument("--sample-id", default="phase0_target")
    parser.add_argument("--notes", default="Phase 0 smoke scan")
    parser.add_argument(
        "--upload",
        action="store_true",
        help="After saving smoke scan, sync session directory to the configured S3 bucket.",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Optional S3 key prefix (default: Technoform/raw/<session_dir_name>).",
    )
    args = parser.parse_args(argv)

    print(
        f"Probing KEYENCE LJ-S controller at "
        f"{'.'.join(map(str, args.ip))}:{args.command_port} (read-only)..."
    )
    info = probe_device(
        device_id=args.device_id,
        ip_address=args.ip,
        command_port=args.command_port,
        high_speed_port=args.high_speed_port,
    )
    print(json.dumps(info.to_dict(), indent=2))

    if not args.smoke_scan:
        return 0

    session_dir = args.session_dir or _default_session_dir()
    store = SessionStore(session_dir)
    acquirer = LJSScanAcquirerCore(
        device_id=args.device_id,
        ip_address=args.ip,
        command_port=args.command_port,
        high_speed_port=args.high_speed_port,
    )

    print("\nAcquiring lossless Phase 0 smoke scan...")
    raw_scan = acquirer.acquire_raw(
        tags={
            "scenario": "phase0_smoke",
            "sample_id": args.sample_id,
            "geometry": "ref",
            "pose": "0deg",
            "face": "top",
            "repeat_idx": 1,
            "notes": args.notes,
        }
    )
    qc = compute_scan_qc(raw_scan)
    saved = store.save_scan(raw_scan, qc=qc, write_quicklook=True, compute_checksum=True)

    print(f"\nSaved lossless scan {saved.scan_id}:")
    print(f"  NPZ:       {saved.npz_path} ({saved.npz_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  JSON:      {saved.json_path}")
    print(f"  Quicklook: {saved.quicklook_path}")
    print(f"  Manifest:  {store.manifest_path}")
    print("\nQC summary:")
    print(json.dumps(qc, indent=2))

    if args.upload:
        print("\nSyncing session to S3 bucket...")
        sync_res = sync_session_to_bucket(session_dir, remote_prefix=args.prefix)
        print(json.dumps(sync_res, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
