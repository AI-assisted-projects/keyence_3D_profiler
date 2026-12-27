"""Pure-NumPy metric coordinate conversions for KEYENCE LJ-S 2.5D grids."""

from __future__ import annotations

import numpy as np

from ljs_core.models import HeightImageInfo

SDK_UNIT_TO_MM = 100000.0
HEIGHT_ZERO_OFFSET = 32768.0


def valid_mask(height_raw: np.ndarray) -> np.ndarray:
    """Return boolean mask of valid height pixels (raw uint16 value != 0)."""
    arr = np.asarray(height_raw, dtype=np.uint16)
    return arr != 0


def axes_mm(info: HeightImageInfo) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D X and Y coordinate vectors in millimetres for the full grid."""
    x_idx = np.arange(info.xsize, dtype=np.float64)
    y_idx = np.arange(info.ysize, dtype=np.float64)
    x_mm = (info.n_x_start + info.pitch_x * x_idx) / SDK_UNIT_TO_MM
    y_mm = (info.n_y_start + info.pitch_y * y_idx) / SDK_UNIT_TO_MM
    return x_mm, y_mm


def height_mm(
    height_raw: np.ndarray,
    info: HeightImageInfo,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Convert raw uint16 height image to millimetres with NaN at invalid pixels."""
    arr = np.asarray(height_raw, dtype=np.uint16)
    valid = arr != 0
    out = np.full(arr.shape, np.nan, dtype=dtype)
    if np.any(valid):
        z_vals = (arr[valid].astype(np.float64) - HEIGHT_ZERO_OFFSET) * (
            info.pitch_z / SDK_UNIT_TO_MM
        )
        out[valid] = z_vals.astype(dtype)
    return out


def grid_to_points_and_luminance(
    height_raw: np.ndarray,
    luminance_raw: np.ndarray | None,
    info: HeightImageInfo,
    max_points: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, int, int, int]:
    """Convert a 2.5D height grid (and optional luminance) to Nx3 XYZ points in mm.

    Returns:
        points: (N, 3) float64 array of valid XYZ coordinates in mm.
        luminance_norm: (N,) float64 array in [0, 1] when luminance_raw is provided,
            otherwise None.
        source_points: total number of valid pixels in the full grid.
        rendered_points: number of output points after optional striding.
        sample_stride: integer stride applied to both X and Y (1 means lossless).
    """
    z_grid = np.asarray(height_raw, dtype=np.uint16).reshape(info.ysize, info.xsize)
    lumi_grid = (
        None
        if luminance_raw is None
        else np.asarray(luminance_raw, dtype=np.uint8).reshape(info.ysize, info.xsize)
    )

    valid = z_grid != 0
    source_points = int(np.count_nonzero(valid))
    if source_points == 0:
        raise RuntimeError("The scan contains no valid height points.")

    if max_points is not None and max_points > 0 and source_points > max_points:
        sample_stride = max(1, int(np.ceil(np.sqrt(source_points / float(max_points)))))
    else:
        sample_stride = 1

    if sample_stride > 1:
        z_sub = z_grid[::sample_stride, ::sample_stride]
        lumi_sub = None if lumi_grid is None else lumi_grid[::sample_stride, ::sample_stride]
        valid_sub = z_sub != 0
    else:
        z_sub = z_grid
        lumi_sub = lumi_grid
        valid_sub = valid

    x_mm_full, y_mm_full = axes_mm(info)
    x_mm = x_mm_full[::sample_stride]
    y_mm = y_mm_full[::sample_stride]

    y_pos, x_pos = np.nonzero(valid_sub)
    z_points = (z_sub[valid_sub].astype(np.float64) - HEIGHT_ZERO_OFFSET) * (
        info.pitch_z / SDK_UNIT_TO_MM
    )

    points = np.empty((len(z_points), 3), dtype=np.float64)
    points[:, 0] = x_mm[x_pos]
    points[:, 1] = y_mm[y_pos]
    points[:, 2] = z_points

    if lumi_sub is not None:
        luminance_norm: np.ndarray | None = lumi_sub[valid_sub].astype(np.float64) / 255.0
    else:
        luminance_norm = None

    return points, luminance_norm, source_points, len(z_points), sample_stride
