"""Offline unit tests for ljs_core (no KEYENCE hardware, DLL, or Open3D required)."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

PYTHON_DIR = Path(__file__).resolve().parents[1]
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from ljs_core.geometry import (
    axes_mm,
    grid_to_points_and_luminance,
    height_mm,
    valid_mask,
)
from ljs_core.models import (
    AcquisitionMeta,
    DeviceInfo,
    HeightImageInfo,
    RawScan,
)
from ljs_core.qc import compute_repeat_noise, compute_scan_qc, save_quicklook_png
from ljs_core.session import SessionStore, load_raw_scan
from ljs_core.settings import PEAK_SELECTION_MODE_TO_CODE, decode_program_settings
from ljs_core.storage import find_env_file, load_s3_config, parse_env_file


def make_synthetic_scan(
    ysize: int = 32,
    xsize: int = 40,
    with_luminance: bool = True,
    truncated: bool = False,
) -> RawScan:
    info = HeightImageInfo(
        xsize=xsize,
        ysize=ysize,
        luminance_output=1 if with_luminance else 0,
        n_x_start=-200000,  # -2.0 mm
        n_y_start=-160000,  # -1.6 mm
        pitch_x=10000,  # 100 um = 0.1 mm
        pitch_y=10000,  # 100 um = 0.1 mm
        pitch_z=500,  # 5 um = 0.005 mm
    )
    # Tilted plane z_raw = 32768 + 20*y + 10*x, with a dropout band at y=0..2
    yy, xx = np.meshgrid(np.arange(ysize), np.arange(xsize), indexing="ij")
    height_raw = (32768 + 20 * yy + 10 * xx).astype(np.uint16)
    height_raw[:3, :] = 0  # invalid dropout pixels

    luminance_raw = None
    if with_luminance:
        luminance_raw = np.clip(40 + 4 * xx, 0, 255).astype(np.uint8)
        luminance_raw[5, 5] = 255  # one saturated pixel

    acq = AcquisitionMeta(
        timestamp_utc="2026-12-15T12:00:00+00:00",
        git_commit="deadbee",
        interpolate_yline=1,
        use_image_filter=False,
        use_external_trigger=False,
        luminance_valid=with_luminance,
        height_image_no=7,
        profile_no=0,
        processing_timeout=False,
        ysize_expected=ysize + (10 if truncated else 0),
        ysize_acquired=ysize,
        truncated=truncated,
        callback_count=1,
        notify_codes=[0],
    )
    device = DeviceInfo(
        head_model="LJ-S320",
        serial_number="SN12345",
        active_program=0,
        temperatures_before_raw={"sensor": 2850, "case": 2700},
        temperatures_after_raw={"sensor": 2860, "case": 2710},
        attention_status=0x0020,
        error_codes=[],
    )
    tags = {
        "scenario": "smoke",
        "sample_id": "flat_target",
        "geometry": "small",
        "pose": "0deg",
        "face": "top",
        "repeat_idx": 1,
        "notes": "synthetic test",
    }
    return RawScan(
        height_raw=height_raw,
        luminance_raw=luminance_raw,
        info=info,
        acq=acq,
        device=device,
        tags=tags,
    )


class TestLJSCore(unittest.TestCase):
    def test_ljswrap_not_imported_on_core_import(self) -> None:
        self.assertNotIn("LJSwrap", sys.modules)

    def test_geometry_conversion_and_no_silent_decimation(self) -> None:
        scan = make_synthetic_scan(ysize=10, xsize=12, with_luminance=True)
        x_mm, y_mm = axes_mm(scan.info)
        self.assertAlmostEqual(x_mm[0], -2.0, places=6)
        self.assertAlmostEqual(x_mm[1] - x_mm[0], 0.1, places=6)
        self.assertAlmostEqual(y_mm[0], -1.6, places=6)

        z_mm = height_mm(scan.height_raw, scan.info, dtype=np.float64)
        self.assertTrue(np.all(np.isnan(z_mm[:3, :])))
        # At y=3, x=4: raw = 32768 + 60 + 40 = 32868 -> delta=100 * 0.005 = 0.500 mm
        self.assertAlmostEqual(z_mm[3, 4], 0.5, places=6)

        # Lossless when max_points is None
        pts, lumi, src_n, ren_n, stride = grid_to_points_and_luminance(
            scan.height_raw, scan.luminance_raw, scan.info, max_points=None
        )
        self.assertEqual(stride, 1)
        self.assertEqual(src_n, 7 * 12)
        self.assertEqual(ren_n, src_n)
        self.assertEqual(pts.shape, (src_n, 3))
        self.assertIsNotNone(lumi)
        self.assertEqual(lumi.shape, (src_n,))

        # Explicit max_points below source_points reports stride > 1
        pts2, _, src_n2, ren_n2, stride2 = grid_to_points_and_luminance(
            scan.height_raw, scan.luminance_raw, scan.info, max_points=25
        )
        self.assertGreater(stride2, 1)
        self.assertEqual(src_n2, src_n)
        self.assertLess(ren_n2, src_n)
        self.assertEqual(pts2.shape[0], ren_n2)

    def test_qc_plane_fit_and_warnings(self) -> None:
        scan = make_synthetic_scan(with_luminance=False, truncated=True)
        qc = compute_scan_qc(scan)
        self.assertAlmostEqual(qc["valid_fraction"], (32 - 3) / 32.0, places=4)
        self.assertFalse(qc["luminance_stats"]["valid"])
        self.assertLess(qc["plane_fit"]["inlier_rmse_mm"], 1e-4)
        warn_joined = " ".join(qc["warnings"])
        self.assertIn("LUMINANCE_DISABLED", warn_joined)
        self.assertIn("TRUNCATED_FRAME", warn_joined)

    def test_repeat_noise_estimation(self) -> None:
        rng = np.random.default_rng(42)
        base_z = np.zeros((40, 40), dtype=np.float64)
        base_z[:4, :] = np.nan
        # Noise sigma = 0.005 mm (5 um)
        z_stack = [base_z + rng.normal(0.0, 0.005, size=base_z.shape) for _ in range(8)]
        l_stack = [np.clip(100 + rng.normal(0.0, 2.0, size=base_z.shape), 0, 255) for _ in range(8)]
        res = compute_repeat_noise(z_stack, l_stack)
        self.assertEqual(res["n_scans"], 8)
        self.assertAlmostEqual(res["always_valid_fraction"], 0.9, places=4)
        self.assertGreater(res["z_sigma_median_um"], 3.0)
        self.assertLess(res["z_sigma_median_um"], 7.0)
        self.assertGreater(res["lumi_sigma_median"], 1.0)

    def test_session_lossless_roundtrip_manifest_and_quicklook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp) / "20261215_LJS320_test")
            scan1 = make_synthetic_scan(with_luminance=True)
            ref1 = store.save_scan(scan1, write_quicklook=True, compute_checksum=True)
            self.assertEqual(ref1.scan_id, "000001")
            self.assertTrue(ref1.npz_path.is_file())
            self.assertTrue(ref1.json_path.is_file())
            self.assertIsNotNone(ref1.quicklook_path)
            self.assertTrue(ref1.quicklook_path.is_file())

            # Immutability: saving with an existing scan_id fails
            with self.assertRaises(FileExistsError):
                store.save_scan(scan1, scan_id="000001", write_quicklook=False)

            reloaded = load_raw_scan(ref1.json_path)
            np.testing.assert_array_equal(reloaded.height_raw, scan1.height_raw)
            np.testing.assert_array_equal(reloaded.luminance_raw, scan1.luminance_raw)
            self.assertEqual(reloaded.info, scan1.info)
            self.assertEqual(reloaded.device.head_model, "LJ-S320")
            self.assertEqual(reloaded.tags["scan_id"], "000001")

            # Scan without luminance saves no luminance_raw array
            scan2 = make_synthetic_scan(with_luminance=False)
            ref2 = store.save_scan(scan2, write_quicklook=False)
            self.assertEqual(ref2.scan_id, "000002")
            reloaded2 = store.load_scan("000002")
            self.assertIsNone(reloaded2.luminance_raw)
            self.assertFalse(reloaded2.acq.luminance_valid)

            # Manifest has both rows
            with open(store.manifest_path, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["scan_id"] for r in rows], ["000001", "000002"])
            self.assertEqual(rows[0]["head_model"], "LJ-S320")

    def test_env_parser_and_s3_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "# comment\n"
                'AWS_ENDPOINT_URL="https://s3.example.test"\n'
                "S3_BUCKET=my-bucket\n"
                "AWS_ACCESS_KEY_ID='key123'\n"
                "AWS_SECRET_ACCESS_KEY=sec456\n",
                encoding="utf-8",
            )
            parsed = parse_env_file(env_file)
            self.assertEqual(parsed["AWS_ENDPOINT_URL"], "https://s3.example.test")
            self.assertEqual(parsed["S3_BUCKET"], "my-bucket")
            self.assertEqual(parsed["AWS_ACCESS_KEY_ID"], "key123")

            sub = Path(tmp) / "nested" / "child"
            sub.mkdir(parents=True)
            self.assertEqual(find_env_file(sub), env_file.resolve())

            cfg = load_s3_config(env_file)
            self.assertEqual(cfg["bucket"], "my-bucket")
            self.assertEqual(cfg["region"], "us-east-1")

    def test_quicklook_png_safe_in_worker_thread(self) -> None:
        scan = make_synthetic_scan(with_luminance=True)
        qc = compute_scan_qc(scan)
        errors: list[Exception] = []
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "thread_qc.png"

            def _worker() -> None:
                try:
                    save_quicklook_png(scan, qc, out)
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            thread = threading.Thread(target=_worker)
            thread.start()
            thread.join(timeout=15.0)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 1000)

    def test_decode_program_settings(self) -> None:
        raw = {
            "y_range": (2914).to_bytes(2, "little") + (961).to_bytes(2, "little"),
            "z_range": bytes([1, 0]) + (180).to_bytes(2, "little"),
            "subsample_x": bytes([1, 0, 0, 0]),
            "subsample_y": bytes([1, 0, 0, 0]),
            "exposure_time": bytes([12, 0, 0, 0]),
            "dynamic_range": bytes([6, 0, 0, 0]),
            "light_control_mode": bytes([2, 0, 0, 0]),
            "light_control_upper": bytes([99, 0, 0, 0]),
            "light_control_lower": bytes([60, 0, 0, 0]),
            "detection_sensitivity": bytes([5, 0, 0, 0]),
            "peak_selection": bytes([3, 0]) + (200).to_bytes(2, "little") + bytes(12),
            "peak_width_filter": bytes([1, 2, 0, 0]),
            "dead_zone_interpolation": bytes([0, 0, 0, 0]),
        }
        dec = decode_program_settings(raw)
        self.assertEqual(dec["y_usage_range"], 2914)
        self.assertEqual(dec["y_start_position"], 961)
        self.assertTrue(dec["z_expansion_area"])
        self.assertEqual(dec["z_start_position_pct"], 18.0)
        self.assertEqual(dec["exposure_time_us"], 960)
        self.assertEqual(dec["dynamic_range"], 6)
        self.assertEqual(dec["light_control_mode"], "SLOPE")
        self.assertEqual(dec["detection_sensitivity"], 5)
        self.assertEqual(dec["peak_selection"], "SCATTERED_X")
        self.assertEqual(dec["peak_timeout_sec"], 20.0)
        self.assertEqual(dec["dead_zone_interpolation"], "NONE")
        self.assertEqual(PEAK_SELECTION_MODE_TO_CODE["SCATTERED_XY"], 5)
        raw_xy = dict(raw)
        raw_xy["peak_selection"] = bytes([5, 0]) + (200).to_bytes(2, "little") + bytes(12)
        self.assertEqual(decode_program_settings(raw_xy)["peak_selection"], "SCATTERED_XY")


if __name__ == "__main__":
    unittest.main()
