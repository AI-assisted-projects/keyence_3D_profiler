"""Lossless session storage (.npz + atomic JSON sidecar + derived manifest.csv)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ljs_core.models import (
    SCHEMA_VERSION,
    AcquisitionMeta,
    DeviceInfo,
    HeightImageInfo,
    RawScan,
)
from ljs_core.qc import compute_scan_qc, save_quicklook_png

SCAN_ID_RE = re.compile(r"^(\d{6})$")

MANIFEST_COLUMNS = [
    "scan_id",
    "timestamp_utc",
    "scenario",
    "sample_id",
    "geometry",
    "pose",
    "face",
    "repeat_idx",
    "head_model",
    "active_program",
    "xsize",
    "ysize",
    "pitch_x_um",
    "pitch_y_um",
    "pitch_z_um",
    "valid_fraction",
    "luminance_valid",
    "lumi_median",
    "lumi_sat_frac",
    "z_median_mm",
    "plane_rmse_mm",
    "truncated",
    "processing_timeout",
    "warnings",
    "notes",
]


@dataclass
class SavedScanRef:
    scan_id: str
    npz_path: Path
    json_path: Path
    quicklook_path: Path | None
    qc: dict[str, Any]


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SessionStore:
    """Manages an immutable raw-scan session directory outside git."""

    def __init__(self, session_dir: str | Path) -> None:
        self.root = Path(session_dir)
        self.scans_dir = self.root / "scans"
        self.quicklook_dir = self.root / "quicklook"
        self.labels_dir = self.root / "labels"
        self.photos_dir = self.root / "photos"
        self.settings_dir = self.root / "settings_export"
        self.manifest_path = self.root / "manifest.csv"

    def ensure_dirs(self) -> None:
        for folder in (
            self.root,
            self.scans_dir,
            self.quicklook_dir,
            self.labels_dir,
            self.photos_dir,
            self.settings_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)

    def next_scan_id(self) -> str:
        """Return next zero-padded 6-digit scan ID based on existing files."""
        max_id = 0
        if self.scans_dir.exists():
            for entry in self.scans_dir.iterdir():
                match = SCAN_ID_RE.match(entry.stem)
                if match:
                    max_id = max(max_id, int(match.group(1)))
        return f"{max_id + 1:06d}"

    def save_scan(
        self,
        raw_scan: RawScan,
        qc: dict[str, Any] | None = None,
        scan_id: str | None = None,
        write_quicklook: bool = True,
        compressed: bool = False,
        compute_checksum: bool = False,
    ) -> SavedScanRef:
        """Atomically save lossless .npz + JSON sidecar (+ optional QC PNG) and update manifest."""
        self.ensure_dirs()
        sid = scan_id or self.next_scan_id()
        npz_path = self.scans_dir / f"{sid}.npz"
        json_path = self.scans_dir / f"{sid}.json"
        if npz_path.exists() or json_path.exists():
            raise FileExistsError(
                f"Scan {sid} already exists in {self.scans_dir}. Raw scans are immutable."
            )

        tags = dict(raw_scan.tags)
        tags["scan_id"] = sid
        raw_for_save = RawScan(
            height_raw=raw_scan.height_raw,
            luminance_raw=raw_scan.luminance_raw,
            info=raw_scan.info,
            acq=raw_scan.acq,
            device=raw_scan.device,
            tags=tags,
        )

        qc_data = qc if qc is not None else compute_scan_qc(raw_for_save)

        # Write raw .npz atomically via open binary stream so numpy does not alter suffix
        tmp_npz = npz_path.with_name(npz_path.name + ".tmp")
        arrays: dict[str, np.ndarray] = {"height_raw": raw_for_save.height_raw}
        if raw_for_save.luminance_raw is not None:
            arrays["luminance_raw"] = raw_for_save.luminance_raw
        save_fn = np.savez_compressed if compressed else np.savez
        try:
            with open(tmp_npz, "wb") as handle:
                save_fn(handle, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_npz, npz_path)
        finally:
            if tmp_npz.exists():
                tmp_npz.unlink(missing_ok=True)

        quicklook_path: Path | None = None
        if write_quicklook:
            quicklook_path = save_quicklook_png(
                raw_for_save,
                qc_data,
                self.quicklook_dir / f"{sid}_qc.png",
            )

        sidecar: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "scan_id": sid,
            "npz_file": npz_path.name,
            "npz_bytes": npz_path.stat().st_size,
            "npz_compressed": bool(compressed),
            "quicklook_file": quicklook_path.name if quicklook_path else None,
            "height_image_info": raw_for_save.info.to_dict(),
            "acquisition": raw_for_save.acq.to_dict(),
            "device": raw_for_save.device.to_dict(),
            "tags": tags,
            "qc": qc_data,
        }
        if compute_checksum:
            sidecar["npz_sha256"] = _sha256_file(npz_path)

        _atomic_write_text(json_path, json.dumps(sidecar, indent=2) + "\n")
        self.rebuild_manifest()

        return SavedScanRef(
            scan_id=sid,
            npz_path=npz_path,
            json_path=json_path,
            quicklook_path=quicklook_path,
            qc=qc_data,
        )

    def load_scan(self, scan_id: str) -> RawScan:
        """Losslessly reload a RawScan from scans/<scan_id>.json + .npz."""
        json_path = self.scans_dir / f"{scan_id}.json"
        if not json_path.exists():
            raise FileNotFoundError(f"Scan sidecar not found: {json_path}")
        return load_raw_scan(json_path)

    def list_scan_ids(self) -> list[str]:
        if not self.scans_dir.exists():
            return []
        return sorted(p.stem for p in self.scans_dir.glob("*.json"))

    def rebuild_manifest(self) -> Path:
        """Deterministically rebuild manifest.csv from all scans/*.json sidecars."""
        self.ensure_dirs()
        rows: list[dict[str, Any]] = []
        for json_path in sorted(self.scans_dir.glob("*.json")):
            meta = json.loads(json_path.read_text(encoding="utf-8"))
            info = meta.get("height_image_info", {})
            acq = meta.get("acquisition", {})
            dev = meta.get("device", {})
            tags = meta.get("tags", {})
            qc = meta.get("qc", {})
            lumi_s = qc.get("luminance_stats", {})
            z_s = qc.get("z_stats", {})
            plane = qc.get("plane_fit", {})
            rows.append(
                {
                    "scan_id": meta.get("scan_id", json_path.stem),
                    "timestamp_utc": acq.get("timestamp_utc", ""),
                    "scenario": tags.get("scenario", ""),
                    "sample_id": tags.get("sample_id", ""),
                    "geometry": tags.get("geometry", ""),
                    "pose": tags.get("pose", ""),
                    "face": tags.get("face", ""),
                    "repeat_idx": tags.get("repeat_idx", ""),
                    "head_model": dev.get("head_model", ""),
                    "active_program": dev.get("active_program", ""),
                    "xsize": info.get("xsize", ""),
                    "ysize": info.get("ysize", ""),
                    "pitch_x_um": qc.get("pitch_x_um", ""),
                    "pitch_y_um": qc.get("pitch_y_um", ""),
                    "pitch_z_um": qc.get("pitch_z_um", ""),
                    "valid_fraction": qc.get("valid_fraction", ""),
                    "luminance_valid": acq.get("luminance_valid", ""),
                    "lumi_median": lumi_s.get("median_on_valid", ""),
                    "lumi_sat_frac": lumi_s.get("saturated_fraction_on_valid", ""),
                    "z_median_mm": z_s.get("median_mm", ""),
                    "plane_rmse_mm": plane.get("inlier_rmse_mm", ""),
                    "truncated": acq.get("truncated", ""),
                    "processing_timeout": acq.get("processing_timeout", ""),
                    "warnings": " | ".join(qc.get("warnings", [])),
                    "notes": tags.get("notes", ""),
                }
            )

        import io

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        _atomic_write_text(self.manifest_path, buf.getvalue())
        return self.manifest_path


def load_raw_scan(sidecar_or_npz_path: str | Path) -> RawScan:
    """Load a RawScan given either its .json sidecar path or its .npz path."""
    path = Path(sidecar_or_npz_path)
    json_path = path.with_suffix(".json")
    if not json_path.exists():
        raise FileNotFoundError(f"Sidecar JSON not found: {json_path}")

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    version = int(meta.get("schema_version", 0))
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported RawScan schema_version={version} (expected {SCHEMA_VERSION})."
        )

    npz_path = json_path.parent / meta["npz_file"]
    if not npz_path.exists():
        raise FileNotFoundError(f"Raw data file not found: {npz_path}")

    with np.load(npz_path) as data:
        height_raw = np.array(data["height_raw"], dtype=np.uint16, copy=True)
        luminance_raw = (
            np.array(data["luminance_raw"], dtype=np.uint8, copy=True)
            if "luminance_raw" in data.files
            else None
        )

    info = HeightImageInfo.from_dict(meta["height_image_info"])
    acq = AcquisitionMeta.from_dict(meta["acquisition"])
    device = DeviceInfo.from_dict(meta.get("device", {}))
    tags = dict(meta.get("tags", {}))

    return RawScan(
        height_raw=height_raw,
        luminance_raw=luminance_raw,
        info=info,
        acq=acq,
        device=device,
        tags=tags,
    )
