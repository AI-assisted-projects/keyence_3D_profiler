"""Headless batch / labeled acquisition tool for KEYENCE LJ-S320 feasibility trials."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

PYTHON_DIR = Path(__file__).resolve().parents[1]
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from ljs_core.device import (
    DEFAULT_COMMAND_PORT,
    DEFAULT_HIGH_SPEED_PORT,
    DEFAULT_IP_ADDRESS,
    LJSScanAcquirerCore,
)
from ljs_core.geometry import height_mm
from ljs_core.qc import compute_repeat_noise, compute_scan_qc
from ljs_core.session import SessionStore
from ljs_core.settings import (
    EXPOSURE_US_TO_CODE,
    LIGHT_CONTROL_MODE_TO_CODE,
    PEAK_SELECTION_MODE_TO_CODE,
    apply_running_imaging_settings,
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
    return workspace_root / "data" / "raw" / f"{date_str}_LJS320"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Acquire one or more lossless LJ-S320 scans with structured metadata and QC."
    )
    parser.add_argument("--n", type=int, default=1, help="Number of scans to acquire (default: 1).")
    parser.add_argument(
        "--session-dir",
        type=Path,
        default=None,
        help="Local session directory (default: <workspace>/data/raw/<YYYYMMDD>_LJS320).",
    )
    parser.add_argument(
        "--scenario",
        required=True,
        help="Scenario label (e.g. exposure, repeat, heap, cavity, burn_explore, end_on, peel).",
    )
    parser.add_argument("--sample-id", required=True, help="Physical sample or heap ID.")
    parser.add_argument(
        "--geometry",
        default="unknown",
        help="Profile geometry class (e.g. small, big, mixed, ref).",
    )
    parser.add_argument("--pose", default="0deg", help="Pose / rotation (e.g. 0deg, 90deg, 180deg, 270deg).")
    parser.add_argument("--face", default="top", help="Observed face (e.g. top, flipped, end_on, slice).")
    parser.add_argument("--notes", default="", help="Free-text notes (e.g. exposure program, as-cut vs deburred).")
    parser.add_argument(
        "--pause",
        action="store_true",
        help="Wait for Enter before each capture (for repositioning or rotating samples).",
    )
    parser.add_argument(
        "--no-quicklook",
        action="store_true",
        help="Skip 3-panel quick-look PNG rendering during fast repeat bursts.",
    )
    parser.add_argument(
        "--repeat-stats",
        action="store_true",
        help="Compute pixel-wise static repeat noise across the captured burst (requires --n >= 2).",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Sync session directory to the configured S3 bucket after capture.",
    )
    parser.add_argument("--prefix", default=None, help="Optional S3 prefix override.")
    parser.add_argument(
        "--exposure",
        type=int,
        default=None,
        help="Optional volatile RUNNING exposure time in us.",
    )
    parser.add_argument("--dynamic-range", type=int, default=None, help="Optional dynamic range (1..9).")
    parser.add_argument("--sensitivity", type=int, default=None, help="Optional detection sensitivity (1..5).")
    parser.add_argument(
        "--light-mode",
        default=None,
        choices=list(LIGHT_CONTROL_MODE_TO_CODE),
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
    parser.add_argument(
        "--no-restore",
        action="store_true",
        help="Keep volatile RUNNING overrides instead of restoring SAVE on exit.",
    )
    parser.add_argument("--ip", type=_parse_ip, default=DEFAULT_IP_ADDRESS)
    parser.add_argument("--command-port", type=int, default=DEFAULT_COMMAND_PORT)
    parser.add_argument("--high-speed-port", type=int, default=DEFAULT_HIGH_SPEED_PORT)
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args(argv)

    if args.n < 1:
        parser.error("--n must be >= 1.")
    if args.exposure is not None and args.exposure not in EXPOSURE_US_TO_CODE:
        parser.error(
            f"Invalid --exposure {args.exposure} us. Allowed: {sorted(EXPOSURE_US_TO_CODE)}"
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

    has_overrides = any(
        val is not None
        for val in (
            args.exposure,
            args.dynamic_range,
            args.light_mode,
            args.light_upper,
            args.light_lower,
            args.sensitivity,
            args.peak_selection,
            args.dead_zone,
        )
    )
    applied_note = args.notes
    z_stack = []
    lumi_stack = []
    all_lumi_valid = True

    try:
        if has_overrides:
            applied = apply_running_imaging_settings(
                exposure_us=args.exposure,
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
            cfg_str = (
                f"exp={applied['exposure_time_us']}us DR={applied['dynamic_range']} "
                f"light={applied['light_control_mode']}({applied['light_control_lower']}-{applied['light_control_upper']}) "
                f"sens={applied['detection_sensitivity']} peak={applied['peak_selection']} "
                f"dz={applied['dead_zone_interpolation']}"
            )
            print(f"Applied volatile RUNNING settings: {cfg_str}")
            applied_note = f"{args.notes} | {cfg_str}" if args.notes else cfg_str

        for idx in range(1, args.n + 1):
            if args.pause:
                input(
                    f"[{idx}/{args.n}] Prepare sample '{args.sample_id}' ({args.scenario}, {args.pose}) "
                    "and press Enter to trigger..."
                )
            print(f"[{idx}/{args.n}] Triggering LJ-S320...")
            raw_scan = acquirer.acquire_raw(
                tags={
                    "scenario": args.scenario,
                    "sample_id": args.sample_id,
                    "geometry": args.geometry,
                    "pose": args.pose,
                    "face": args.face,
                    "repeat_idx": idx,
                    "notes": applied_note,
                }
            )
            qc = compute_scan_qc(raw_scan)
            saved = store.save_scan(
                raw_scan,
                qc=qc,
                write_quicklook=not args.no_quicklook,
            )
            lumi_med = qc["luminance_stats"].get("median_on_valid")
            lumi_str = (
                f"lumi_med={lumi_med}"
                if qc["luminance_stats"].get("valid")
                else "lumi=DISABLED"
            )
            warn_str = f" WARNINGS={qc['warnings']}" if qc["warnings"] else ""
            print(
                f"  Saved {saved.scan_id} | valid={qc['valid_fraction'] * 100:.1f}% | "
                f"Z_med={qc['z_stats']['median_mm']} mm | {lumi_str}{warn_str}"
            )

            if args.repeat_stats:
                z_stack.append(height_mm(raw_scan.height_raw, raw_scan.info, dtype=np.float32))
                if raw_scan.acq.luminance_valid and raw_scan.luminance_raw is not None:
                    lumi_stack.append(raw_scan.luminance_raw)
                else:
                    all_lumi_valid = False
    finally:
        if has_overrides and not args.no_restore:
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

    if args.repeat_stats and len(z_stack) >= 2:
        noise = compute_repeat_noise(z_stack, lumi_stack if all_lumi_valid else None)
        print("\nStatic repeat noise summary:")
        print(json.dumps(noise, indent=2))

    if args.upload:
        print("\nSyncing session to S3 bucket...")
        sync_res = sync_session_to_bucket(session_dir, remote_prefix=args.prefix)
        print(json.dumps(sync_res, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
