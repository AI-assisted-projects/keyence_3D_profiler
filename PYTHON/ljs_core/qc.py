"""Quality-control metrics and 3-panel quick-look rendering for KEYENCE LJ-S scans."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from ljs_core.geometry import axes_mm, height_mm, valid_mask
from ljs_core.models import LJS320_SPEC, RawScan


def fit_robust_plane(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    z_mm: np.ndarray,
    max_samples: int = 50000,
    iterations: int = 3,
) -> dict[str, Any]:
    """Fit a plane z = a*x + b*y + c using iterative MAD trimming on valid pixels."""
    valid = np.isfinite(z_mm)
    n_valid = int(np.count_nonzero(valid))
    if n_valid < 10:
        return {
            "coeffs": None,
            "normal": None,
            "inlier_rmse_mm": None,
            "inlier_fraction": 0.0,
        }

    stride = max(1, int(np.ceil(np.sqrt(n_valid / float(max_samples)))))
    z_sub = z_mm[::stride, ::stride]
    x_sub = x_mm[::stride]
    y_sub = y_mm[::stride]

    yy, xx = np.nonzero(np.isfinite(z_sub))
    if len(yy) < 10:
        return {
            "coeffs": None,
            "normal": None,
            "inlier_rmse_mm": None,
            "inlier_fraction": 0.0,
        }

    xs = x_sub[xx].astype(np.float64)
    ys = y_sub[yy].astype(np.float64)
    zs = z_sub[yy, xx].astype(np.float64)

    design = np.column_stack([xs, ys, np.ones_like(xs)])
    inliers = np.ones(len(zs), dtype=bool)
    coeffs = np.zeros(3, dtype=np.float64)

    for _ in range(max(1, iterations)):
        if int(np.count_nonzero(inliers)) < 10:
            break
        coeffs, _, _, _ = np.linalg.lstsq(design[inliers], zs[inliers], rcond=None)
        residuals = zs - (design @ coeffs)
        med = float(np.median(residuals[inliers]))
        mad = float(np.median(np.abs(residuals[inliers] - med)))
        sigma = max(1.4826 * mad, 0.02)  # at least 20 um tolerance
        next_inliers = np.abs(residuals - med) <= 3.0 * sigma
        if int(np.count_nonzero(next_inliers)) < 10:
            break
        inliers = next_inliers

    residuals = zs - (design @ coeffs)
    inlier_rmse = float(np.sqrt(np.mean(residuals[inliers] ** 2)))
    inlier_frac = float(np.mean(inliers))

    a, b, c = (float(coeffs[0]), float(coeffs[1]), float(coeffs[2]))
    normal_vec = np.array([-a, -b, 1.0], dtype=np.float64)
    normal_vec /= np.linalg.norm(normal_vec)

    return {
        "coeffs": [a, b, c],
        "normal": [float(normal_vec[0]), float(normal_vec[1]), float(normal_vec[2])],
        "inlier_rmse_mm": round(inlier_rmse, 6),
        "inlier_fraction": round(inlier_frac, 4),
    }


def compute_scan_qc(raw_scan: RawScan) -> dict[str, Any]:
    """Compute per-scan signal quality, dropout, luminance, and diagnostic warnings."""
    info = raw_scan.info
    acq = raw_scan.acq
    dev = raw_scan.device

    valid = valid_mask(raw_scan.height_raw)
    total_px = int(raw_scan.height_raw.size)
    valid_px = int(np.count_nonzero(valid))
    valid_frac = valid_px / float(total_px) if total_px > 0 else 0.0

    z_mm = height_mm(raw_scan.height_raw, info, dtype=np.float32)
    x_mm, y_mm = axes_mm(info)

    z_stats: dict[str, float | None]
    if valid_px > 0:
        z_valid = z_mm[valid].astype(np.float64)
        p01, p50, p99 = np.percentile(z_valid, [1.0, 50.0, 99.0])
        z_stats = {
            "min_mm": round(float(np.min(z_valid)), 5),
            "p01_mm": round(float(p01), 5),
            "median_mm": round(float(p50), 5),
            "p99_mm": round(float(p99), 5),
            "max_mm": round(float(np.max(z_valid)), 5),
            "span_p01_p99_mm": round(float(p99 - p01), 5),
        }
        plane = fit_robust_plane(x_mm, y_mm, z_mm)
    else:
        z_stats = {
            "min_mm": None,
            "p01_mm": None,
            "median_mm": None,
            "p99_mm": None,
            "max_mm": None,
            "span_p01_p99_mm": None,
        }
        plane = {
            "coeffs": None,
            "normal": None,
            "inlier_rmse_mm": None,
            "inlier_fraction": 0.0,
        }

    lumi_stats: dict[str, Any] = {"valid": bool(acq.luminance_valid)}
    if acq.luminance_valid and raw_scan.luminance_raw is not None:
        lumi_all = raw_scan.luminance_raw
        lumi_on_valid = lumi_all[valid] if valid_px > 0 else np.empty(0, dtype=np.uint8)
        if len(lumi_on_valid) > 0:
            lp01, lp50, lp99 = np.percentile(lumi_on_valid, [1.0, 50.0, 99.0])
            lumi_stats.update(
                {
                    "p01_on_valid": round(float(lp01), 2),
                    "median_on_valid": round(float(lp50), 2),
                    "p99_on_valid": round(float(lp99), 2),
                    "zero_fraction_on_valid": round(float(np.mean(lumi_on_valid == 0)), 5),
                    "saturated_fraction_on_valid": round(float(np.mean(lumi_on_valid == 255)), 5),
                    "unique_levels_on_valid": int(len(np.unique(lumi_on_valid))),
                }
            )
        else:
            lumi_stats.update(
                {
                    "p01_on_valid": None,
                    "median_on_valid": None,
                    "p99_on_valid": None,
                    "zero_fraction_on_valid": None,
                    "saturated_fraction_on_valid": None,
                    "unique_levels_on_valid": 0,
                }
            )

    warnings: list[str] = []
    if acq.truncated:
        warnings.append(
            f"TRUNCATED_FRAME (acquired {acq.ysize_acquired} vs expected {acq.ysize_expected})"
        )
    if acq.processing_timeout:
        warnings.append("PROCESSING_TIMEOUT")
    if not acq.luminance_valid:
        warnings.append("LUMINANCE_DISABLED")
    if acq.interpolate_yline > 1:
        warnings.append(f"YLINE_INTERPOLATED_{acq.interpolate_yline}X")
    if valid_frac < 0.25:
        warnings.append(f"LOW_VALID_FRACTION ({valid_frac * 100:.1f}%)")
    if dev.head_model and LJS320_SPEC["head_model"] not in dev.head_model.upper():
        warnings.append(f"UNEXPECTED_HEAD_MODEL ({dev.head_model})")
    if dev.error_codes:
        warnings.append(f"DEVICE_ERRORS ({dev.error_codes})")
    if abs(info.pitch_x_um - LJS320_SPEC["nominal_xy_pitch_um"]) > 25.0:
        warnings.append(f"NON_NOMINAL_PITCH_X ({info.pitch_x_um:.1f} um)")
    if (
        lumi_stats.get("saturated_fraction_on_valid") is not None
        and lumi_stats["saturated_fraction_on_valid"] > 0.05
    ):
        warnings.append(
            f"LUMINANCE_SATURATED ({lumi_stats['saturated_fraction_on_valid'] * 100:.1f}%)"
        )

    return {
        "shape": [info.ysize, info.xsize],
        "total_pixels": total_px,
        "valid_pixels": valid_px,
        "valid_fraction": round(valid_frac, 5),
        "dropout_fraction": round(1.0 - valid_frac, 5),
        "pitch_x_um": round(info.pitch_x_um, 3),
        "pitch_y_um": round(info.pitch_y_um, 3),
        "pitch_z_um": round(info.pitch_z_um, 3),
        "fov_x_mm": round(info.xsize * info.pitch_x_mm, 3),
        "fov_y_mm": round(info.ysize * info.pitch_y_mm, 3),
        "z_stats": z_stats,
        "plane_fit": plane,
        "luminance_stats": lumi_stats,
        "warnings": warnings,
    }


def compute_repeat_noise(
    height_stack_mm: list[np.ndarray],
    lumi_stack: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute per-pixel temporal repeatability across static repeat captures."""
    if len(height_stack_mm) < 2:
        raise ValueError("Need at least 2 scans to compute repeat noise.")

    z_stack = np.stack([np.asarray(z, dtype=np.float64) for z in height_stack_mm], axis=0)
    always_valid = np.all(np.isfinite(z_stack), axis=0)
    always_valid_frac = float(np.mean(always_valid))

    if not np.any(always_valid):
        return {
            "n_scans": len(height_stack_mm),
            "always_valid_fraction": 0.0,
            "z_sigma_median_um": None,
            "z_sigma_p95_um": None,
            "lumi_sigma_median": None,
            "lumi_sigma_p95": None,
        }

    z_std_um = np.std(z_stack[:, always_valid], axis=0, ddof=1) * 1000.0
    result: dict[str, Any] = {
        "n_scans": len(height_stack_mm),
        "always_valid_fraction": round(always_valid_frac, 5),
        "z_sigma_median_um": round(float(np.median(z_std_um)), 3),
        "z_sigma_p95_um": round(float(np.percentile(z_std_um, 95.0)), 3),
        "lumi_sigma_median": None,
        "lumi_sigma_p95": None,
    }

    if lumi_stack is not None and len(lumi_stack) == len(height_stack_mm):
        l_arr = np.stack([np.asarray(l, dtype=np.float64) for l in lumi_stack], axis=0)
        l_std = np.std(l_arr[:, always_valid], axis=0, ddof=1)
        result["lumi_sigma_median"] = round(float(np.median(l_std)), 3)
        result["lumi_sigma_p95"] = round(float(np.percentile(l_std, 95.0)), 3)

    return result


def save_quicklook_png(
    raw_scan: RawScan,
    qc: dict[str, Any],
    out_path: str | Path,
    max_preview_dim: int = 1000,
) -> Path:
    """Render a 3-panel QC PNG (Height, Luminance, Dropouts + Summary) atomically.

    Uses Matplotlib's OO Figure + FigureCanvasAgg directly so it is safe to call
    from Tkinter background worker threads without touching pyplot or GUI backends.
    """
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    info = raw_scan.info
    stride = max(1, int(np.ceil(max(info.ysize, info.xsize) / float(max_preview_dim))))

    z_mm = height_mm(raw_scan.height_raw[::stride, ::stride], info, dtype=np.float32)
    valid = np.isfinite(z_mm)

    fig = Figure(figsize=(15.5, 5.2), dpi=140)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)

    # Panel 1: Height map with explicit dropout highlight (cyan)
    ax0 = axes[0]
    cmap_h = colormaps["plasma"].with_extremes(bad="#00D4FF")  # Dropouts stand out cleanly against plasma
    z_p01 = qc["z_stats"]["p01_mm"]
    z_p99 = qc["z_stats"]["p99_mm"]
    vmin = z_p01 if z_p01 is not None else -10.0
    vmax = z_p99 if (z_p99 is not None and z_p99 > vmin + 1e-6) else vmin + 1.0
    im0 = ax0.imshow(z_mm, cmap=cmap_h, vmin=vmin, vmax=vmax, origin="upper")
    ax0.set_title("Height Z (mm) — Cyan = z==0 Dropout", fontsize=10, fontweight="bold")
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)

    # Panel 2: 405 nm Laser Luminance with saturated pixels in red
    ax1 = axes[1]
    if raw_scan.acq.luminance_valid and raw_scan.luminance_raw is not None:
        lumi_sub = raw_scan.luminance_raw[::stride, ::stride]
        rgb = np.stack([lumi_sub, lumi_sub, lumi_sub], axis=-1).astype(np.float32) / 255.0
        sat_mask = lumi_sub == 255
        rgb[sat_mask] = [1.0, 0.15, 0.15]
        ax1.imshow(rgb, origin="upper")
        ax1.set_title("405 nm Luminance — Red = Saturated (255)", fontsize=10, fontweight="bold")
    else:
        ax1.set_facecolor("#1E293B")
        ax1.text(
            0.5,
            0.5,
            "LUMINANCE DISABLED\n(Enable luminance output on LJ-S)",
            color="#FCA5A5",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            transform=ax1.transAxes,
        )
        ax1.set_title("405 nm Luminance (Unavailable)", fontsize=10, fontweight="bold")

    # Panel 3: Valid/Dropout map + compact QC text box
    ax2 = axes[2]
    ax2.imshow(valid.astype(np.uint8), cmap="RdYlGn", vmin=0, vmax=1, origin="upper")
    ax2.set_title("Valid Mask (Green = Valid, Red = Dropout)", fontsize=10, fontweight="bold")

    lumi_s = qc["luminance_stats"]
    lumi_line = (
        f"Lumi med={lumi_s.get('median_on_valid')} | sat={100.0 * (lumi_s.get('saturated_fraction_on_valid') or 0):.2f}%"
        if lumi_s.get("valid")
        else "Lumi: DISABLED"
    )
    warn_text = "Warnings: " + ("; ".join(qc["warnings"]) if qc["warnings"] else "None")
    summary_lines = [
        f"Head: {raw_scan.device.head_model or 'unknown'} | Prog: {raw_scan.device.active_program}",
        f"Grid: {info.xsize}x{info.ysize} | Pitch: {info.pitch_x_um:.1f}x{info.pitch_y_um:.1f}x{info.pitch_z_um:.2f} um",
        f"Valid: {qc['valid_fraction'] * 100:.1f}% ({qc['valid_pixels']:,} pts)",
        f"Z p01..p99: {z_p01} .. {z_p99} mm (plane RMSE={qc['plane_fit']['inlier_rmse_mm']} mm)",
        lumi_line,
        warn_text,
    ]
    fig.suptitle(
        " | ".join(
            part
            for part in [
                str(raw_scan.tags.get("scan_id", "")),
                str(raw_scan.tags.get("scenario", "")),
                str(raw_scan.tags.get("sample_id", "")),
                str(raw_scan.tags.get("pose", "")),
            ]
            if part
        )
        or "KEYENCE LJ-S320 Quick-Look QC",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "\n".join(summary_lines),
        ha="center",
        va="bottom",
        fontsize=8.3,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout(rect=[0.0, 0.14, 1.0, 0.94])
    tmp_path = out.with_name(out.name + ".tmp.png")
    try:
        fig.savefig(tmp_path, dpi=140)
        os.replace(tmp_path, out)
    finally:
        fig.clear()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out
