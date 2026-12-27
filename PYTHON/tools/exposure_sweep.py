"""Automated volatile-RAM exposure/sensitivity sweep for the KEYENCE LJ-S320.

Writes only to DEPTH_RUNNING (never touches saved non-volatile Program memory)
and restores RUNNING from SAVE on exit unless --no-restore is specified.
"""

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
)
from ljs_core.qc import compute_scan_qc
from ljs_core.session import SessionStore
from ljs_core.settings import (
    EXPOSURE_US_TO_CODE,
    PEAK_SELECTION_MODE_TO_CODE,
    apply_running_imaging_settings,
    read_program_settings,
    restore_running_from_save,
)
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
        description="Sweep LJ-S320 exposure times in volatile RUNNING memory and log QC."
    )
    parser.add_argument(
        "--exposures",
        default="480,960,1700,4800,9600",
        help="Comma-separated exposure times in us (default: 480,960,1700,4800,9600).",
    )
    parser.add_argument("--dynamic-range", type=int, default=None, help="Optional dynamic range (1..9).")
    parser.add_argument("--sensitivity", type=int, default=None, help="Optional detection sensitivity (1..5).")
    parser.add_argument(
        "--light-mode",
        default=None,
        choices=["MANUAL", "AUTO", "SLOPE"],
        help="Optional light intensity control mode.",
    )
    parser.add_argument("--light-upper", type=int, default=None, help="Optional light control upper limit (1..99).")
    parser.add_argument("--light-lower", type=int, default=None, help="Optional light control lower limit (1..99).")
    parser.add_argument(
        "--peak-selection",
        default=None,
        choices=list(PEAK_SELECTION_MODE_TO_CODE),
        help="Optional peak selection / scattered-light suppression mode.",
    )
    parser.add_argument(
        "--dead-zone",
        type=int,
        default=None,
        choices=[0, 1, 2],
        help="Optional dead-zone interpolation (0:NONE, 1:HORIZ_VERT, 2:LINEAR).",
    )
    parser.add_argument("--sample-id", default="exposure_sweep_scene")
    parser.add_argument("--geometry", default="mixed")
    parser.add_argument("--notes", default="")
    parser.add_argument("--session-dir", type=Path, default=None)
    parser.add_argument(
        "--no-restore",
        action="store_true",
        help="Keep the last applied RUNNING settings instead of restoring from SAVE.",
    )
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--prefix", default=None)
    parser.add_argument("--ip", type=_parse_ip, default=DEFAULT_IP_ADDRESS)
    parser.add_argument("--command-port", type=int, default=DEFAULT_COMMAND_PORT)
    parser.add_argument("--high-speed-port", type=int, default=DEFAULT_HIGH_SPEED_PORT)
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args(argv)

    exposures = [int(x.strip()) for x in args.exposures.split(",") if x.strip()]
    for exp in exposures:
        if exp not in EXPOSURE_US_TO_CODE:
            parser.error(
                f"Invalid exposure {exp} us. Allowed: {sorted(EXPOSURE_US_TO_CODE)}"
            )
    if args.dynamic_range is not None and not (1 <= args.dynamic_range <= 9):
        parser.error("--dynamic-range must be between 1 and 9.")
    if args.sensitivity is not None and not (1 <= args.sensitivity <= 5):
        parser.error("--sensitivity must be between 1 and 5.")
    if args.light_upper is not None and not (1 <= args.light_upper <= 99):
        parser.error("--light-upper must be between 1 and 99.")
    if args.light_lower is not None and not (1 <= args.light_lower <= 99):
        parser.error("--light-lower must be between 1 and 99.")
    if (
        args.light_lower is not None
        and args.light_upper is not None
        and args.light_lower > args.light_upper
    ):
        parser.error("--light-lower cannot exceed --light-upper.")

    session_dir = args.session_dir or _default_session_dir()
    store = SessionStore(session_dir)
    acquirer = LJSScanAcquirerCore(
        device_id=args.device_id,
        ip_address=args.ip,
        command_port=args.command_port,
        high_speed_port=args.high_speed_port,
    )

    baseline = read_program_settings(
        device_id=args.device_id,
        ip_address=args.ip,
        command_port=args.command_port,
    )
    print(
        f"Baseline RUNNING settings: prog={baseline['program_no']} "
        f"exp={baseline['exposure_time_us']}us DR={baseline['dynamic_range']} "
        f"light={baseline['light_control_mode']}({baseline['light_control_lower']}-{baseline['light_control_upper']}) "
        f"sens={baseline['detection_sensitivity']} peak={baseline['peak_selection']} "
        f"dz={baseline['dead_zone_interpolation']}"
    )

    rows = []
    try:
        for idx, exp_us in enumerate(exposures, 1):
            applied = apply_running_imaging_settings(
                exposure_us=exp_us,
                dynamic_range=args.dynamic_range,
                light_control_mode=args.light_mode,
                light_control_upper=args.light_upper,
                light_control_lower=args.light_lower,
                detection_sensitivity=args.sensitivity,
                peak_selection=args.peak_selection,
                dead_zone_interpolation=args.dead_zone,
                device_id=args.device_id,
                ip_address=args.ip,
                command_port=args.command_port,
            )
            tag_notes = (
                f"exp={applied['exposure_time_us']}us DR={applied['dynamic_range']} "
                f"light={applied['light_control_mode']}({applied['light_control_lower']}-{applied['light_control_upper']}) "
                f"sens={applied['detection_sensitivity']} peak={applied['peak_selection']} "
                f"dz={applied['dead_zone_interpolation']}"
            )
            if args.notes:
                tag_notes = f"{args.notes} | {tag_notes}"

            raw_scan = acquirer.acquire_raw(
                tags={
                    "scenario": "exposure_sweep",
                    "sample_id": args.sample_id,
                    "geometry": args.geometry,
                    "pose": "0deg",
                    "face": "top",
                    "repeat_idx": idx,
                    "notes": tag_notes,
                }
            )
            qc = compute_scan_qc(raw_scan)
            saved = store.save_scan(raw_scan, qc=qc, write_quicklook=True)

            lumi_s = qc["luminance_stats"]
            row = {
                "scan_id": saved.scan_id,
                "exposure_us": applied["exposure_time_us"],
                "dynamic_range": applied["dynamic_range"],
                "sensitivity": applied["detection_sensitivity"],
                "light_mode": applied["light_control_mode"],
                "peak_selection": applied["peak_selection"],
                "valid_pct": round(qc["valid_fraction"] * 100.0, 2),
                "valid_pts": qc["valid_pixels"],
                "z_p01_mm": qc["z_stats"]["p01_mm"],
                "z_p99_mm": qc["z_stats"]["p99_mm"],
                "lumi_med": lumi_s.get("median_on_valid"),
                "lumi_p99": lumi_s.get("p99_on_valid"),
                "lumi_sat_pct": round(
                    100.0 * (lumi_s.get("saturated_fraction_on_valid") or 0.0), 3
                ),
                "quicklook": str(saved.quicklook_path),
            }
            rows.append(row)
            print(
                f"  [{idx}/{len(exposures)}] scan={row['scan_id']} exp={row['exposure_us']:>4}us | "
                f"valid={row['valid_pct']:5.2f}% ({row['valid_pts']:>9,}) | "
                f"lumi med={row['lumi_med']} p99={row['lumi_p99']} sat={row['lumi_sat_pct']:.2f}% | "
                f"Z={row['z_p01_mm']}..{row['z_p99_mm']} mm"
            )
    finally:
        if not args.no_restore:
            try:
                restored = restore_running_from_save(
                    device_id=args.device_id,
                    ip_address=args.ip,
                    command_port=args.command_port,
                )
                print(
                    f"Restored RUNNING settings from SAVE: "
                    f"exp={restored['exposure_time_us']}us DR={restored['dynamic_range']} "
                    f"sens={restored['detection_sensitivity']} peak={restored['peak_selection']}"
                )
            except Exception as restore_exc:
                print(
                    f"WARNING: Failed to restore RUNNING settings from SAVE "
                    f"(controller may still hold temporary overrides): {restore_exc}",
                    file=sys.stderr,
                )

    print("\nSweep summary JSON:")
    print(json.dumps(rows, indent=2))

    if args.upload:
        print("\nSyncing session to S3 bucket...")
        sync_res = sync_session_to_bucket(session_dir, remote_prefix=args.prefix)
        print(json.dumps(sync_res, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
