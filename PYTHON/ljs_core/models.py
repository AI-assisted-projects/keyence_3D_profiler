"""Pure-NumPy data models and sensor specifications for KEYENCE LJ-S."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

SCHEMA_VERSION = 1

# Fixed lab sensor specification (used for QC sanity warnings only;
# coordinate conversions always use each scan's HeightImageInfo).
LJS320_SPEC: dict[str, Any] = {
    "head_model": "LJ-S320",
    "wavelength_nm": 405,
    "reference_distance_mm": 470.5,
    "z_range_mm": (-120.0, 100.0),
    "x_fov_near_mm": 243.0,
    "x_fov_ref_mm": 295.0,
    "x_fov_far_mm": 320.0,
    "nominal_xsize": 3200,
    "nominal_ysize": 3200,
    "nominal_xy_pitch_um": 100.0,
    "z_repeatability_um": 5.0,
    "xy_repeatability_um": 10.0,
}


@dataclass
class HeightImageInfo:
    """Grid dimensions and metric pitches returned by LJS8IF_HEIGHT_IMAGE_INFO.

    Pitches and start offsets are stored in the raw SDK integer unit (0.01 um,
    i.e. divide by 100_000.0 to get mm, or divide by 100.0 to get um).
    """

    xsize: int
    ysize: int
    luminance_output: int
    n_x_start: int
    n_y_start: int
    pitch_x: int
    pitch_y: int
    pitch_z: int

    @property
    def pitch_x_mm(self) -> float:
        return self.pitch_x / 100000.0

    @property
    def pitch_y_mm(self) -> float:
        return self.pitch_y / 100000.0

    @property
    def pitch_z_mm(self) -> float:
        return self.pitch_z / 100000.0

    @property
    def pitch_x_um(self) -> float:
        return self.pitch_x / 100.0

    @property
    def pitch_y_um(self) -> float:
        return self.pitch_y / 100.0

    @property
    def pitch_z_um(self) -> float:
        return self.pitch_z / 100.0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HeightImageInfo:
        return cls(
            xsize=int(data["xsize"]),
            ysize=int(data["ysize"]),
            luminance_output=int(data["luminance_output"]),
            n_x_start=int(data["n_x_start"]),
            n_y_start=int(data["n_y_start"]),
            pitch_x=int(data["pitch_x"]),
            pitch_y=int(data["pitch_y"]),
            pitch_z=int(data["pitch_z"]),
        )


@dataclass
class DeviceInfo:
    """Read-only hardware identification and status queried from the LJ-S controller."""

    ip_address: tuple[int, int, int, int] = (192, 168, 0, 1)
    command_port: int = 24691
    high_speed_port: int = 24692
    head_model: str | None = None
    serial_number: str | None = None
    active_program: int | None = None
    temperatures_before_raw: dict[str, int] | None = None
    temperatures_after_raw: dict[str, int] | None = None
    attention_status: int | None = None
    error_codes: list[int] = field(default_factory=list)
    query_warnings: list[str] = field(default_factory=list)
    imaging_settings: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ip_address"] = list(self.ip_address)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeviceInfo:
        ip_raw = data.get("ip_address", [192, 168, 0, 1])
        ip_tuple = (int(ip_raw[0]), int(ip_raw[1]), int(ip_raw[2]), int(ip_raw[3]))
        return cls(
            ip_address=ip_tuple,
            command_port=int(data.get("command_port", 24691)),
            high_speed_port=int(data.get("high_speed_port", 24692)),
            head_model=data.get("head_model"),
            serial_number=data.get("serial_number"),
            active_program=data.get("active_program"),
            temperatures_before_raw=data.get("temperatures_before_raw"),
            temperatures_after_raw=data.get("temperatures_after_raw"),
            attention_status=data.get("attention_status"),
            error_codes=[int(x) for x in data.get("error_codes", [])],
            query_warnings=[str(x) for x in data.get("query_warnings", [])],
            imaging_settings=data.get("imaging_settings"),
        )


@dataclass
class AcquisitionMeta:
    """Per-trigger acquisition diagnostics and capture parameters."""

    timestamp_utc: str
    git_commit: str | None = None
    interpolate_yline: int = 1
    use_image_filter: bool = False
    use_external_trigger: bool = False
    luminance_valid: bool = False
    height_image_no: int | None = None
    profile_no: int | None = None
    processing_timeout: bool = False
    ysize_expected: int = 0
    ysize_acquired: int = 0
    truncated: bool = False
    callback_count: int = 0
    notify_codes: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AcquisitionMeta:
        return cls(
            timestamp_utc=str(data["timestamp_utc"]),
            git_commit=data.get("git_commit"),
            interpolate_yline=int(data.get("interpolate_yline", 1)),
            use_image_filter=bool(data.get("use_image_filter", False)),
            use_external_trigger=bool(data.get("use_external_trigger", False)),
            luminance_valid=bool(data.get("luminance_valid", False)),
            height_image_no=data.get("height_image_no"),
            profile_no=data.get("profile_no"),
            processing_timeout=bool(data.get("processing_timeout", False)),
            ysize_expected=int(data.get("ysize_expected", 0)),
            ysize_acquired=int(data.get("ysize_acquired", 0)),
            truncated=bool(data.get("truncated", False)),
            callback_count=int(data.get("callback_count", 0)),
            notify_codes=[int(x) for x in data.get("notify_codes", [])],
        )


@dataclass
class RawScan:
    """Lossless 2.5D scan container (un-decimated native height + optional luminance)."""

    height_raw: np.ndarray
    luminance_raw: np.ndarray | None
    info: HeightImageInfo
    acq: AcquisitionMeta
    device: DeviceInfo = field(default_factory=DeviceInfo)
    tags: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.height_raw = np.asarray(self.height_raw, dtype=np.uint16)
        expected_shape = (self.info.ysize, self.info.xsize)
        if self.height_raw.shape != expected_shape:
            raise ValueError(
                f"height_raw shape {self.height_raw.shape} does not match "
                f"HeightImageInfo shape {expected_shape}."
            )
        if self.luminance_raw is not None:
            self.luminance_raw = np.asarray(self.luminance_raw, dtype=np.uint8)
            if self.luminance_raw.shape != expected_shape:
                raise ValueError(
                    f"luminance_raw shape {self.luminance_raw.shape} does not match "
                    f"HeightImageInfo shape {expected_shape}."
                )
        elif self.acq.luminance_valid:
            raise ValueError("acq.luminance_valid is True but luminance_raw is None.")
