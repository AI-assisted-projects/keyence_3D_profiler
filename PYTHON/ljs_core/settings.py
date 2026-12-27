"""Official KEYENCE LJ-S8000 setting codes and safe read/write helpers.

Verified against AS_149410_LJ-S8000_RM_L15GB_WW_GB_2016_2.pdf (pp. 20-21, 31, 39-45).
All programmatic modifications default to DEPTH_RUNNING (volatile RAM) and never
write to DEPTH_SAVE (non-volatile flash) unless explicitly requested.
"""

from __future__ import annotations

import ctypes
import struct
from typing import Any

from ljs_core.device import (
    DEFAULT_COMMAND_PORT,
    DEFAULT_DEVICE_ID,
    DEFAULT_IP_ADDRESS,
    _load_ljswrap,
    _raise_if_error,
)

# Storage depth levels (LJS8IF_SETTING_DEPTH)
DEPTH_WRITE = 0x00
DEPTH_RUNNING = 0x01
DEPTH_SAVE = 0x02

# Exposure time code -> microseconds (Category 0x04, Item 0x00)
EXPOSURE_TIME_US: dict[int, int] = {
    0: 15,
    1: 30,
    2: 60,
    3: 80,
    4: 120,
    5: 160,
    6: 210,
    7: 240,
    8: 320,
    9: 380,
    10: 480,
    11: 640,
    12: 960,
    13: 1700,
    14: 4800,
    15: 9600,
}
EXPOSURE_US_TO_CODE: dict[int, int] = {v: k for k, v in EXPOSURE_TIME_US.items()}

LIGHT_CONTROL_MODES: dict[int, str] = {
    0: "MANUAL",
    1: "AUTO",
    2: "SLOPE",
}
LIGHT_CONTROL_MODE_TO_CODE: dict[str, int] = {v: k for k, v in LIGHT_CONTROL_MODES.items()}

PEAK_SELECTION_MODES: dict[int, str] = {
    0: "MAX",
    1: "NEAR",
    2: "FAR",
    3: "SCATTERED_X",
    4: "SCATTERED_Y",
    5: "SCATTERED_XY",
}
PEAK_SELECTION_MODE_TO_CODE: dict[str, int] = {v: k for k, v in PEAK_SELECTION_MODES.items()}

DEAD_ZONE_INTERP_MODES: dict[int, str] = {
    0: "NONE",
    1: "HORIZ_VERT",
    2: "LINEAR",
}


def _program_type(program_no: int) -> int:
    if not (0 <= program_no <= 15):
        raise ValueError(f"program_no must be 0..15, got {program_no}")
    return 0x10 + program_no


def _make_target(ljswrap, program_no: int, category: int, item: int):
    target = ljswrap.LJS8IF_TARGET_SETTING()
    target.byType = _program_type(program_no)
    target.byCategory = category
    target.byItem = item
    target.reserve = 0
    target.byTarget1 = 0
    target.byTarget2 = 0
    target.byTarget3 = 0
    target.byTarget4 = 0
    return target


def _get_item_bytes(
    ljswrap,
    device_id: int,
    depth: int,
    program_no: int,
    category: int,
    item: int,
    size: int,
) -> bytes:
    target = _make_target(ljswrap, program_no, category, item)
    buf = (ctypes.c_ubyte * size)()
    rc = ljswrap.LJS8IF_GetSetting(device_id, depth, target, buf, size)
    _raise_if_error(rc, f"LJS8IF_GetSetting(cat=0x{category:02X}, item=0x{item:02X})")
    return bytes(buf)


def _set_item_bytes(
    ljswrap,
    device_id: int,
    depth: int,
    program_no: int,
    category: int,
    item: int,
    payload: bytes,
) -> None:
    target = _make_target(ljswrap, program_no, category, item)
    arr = (ctypes.c_ubyte * len(payload))(*payload)
    detail_err = ctypes.c_uint()
    rc = ljswrap.LJS8IF_SetSetting(
        device_id, depth, target, arr, len(payload), ctypes.byref(detail_err)
    )
    if rc != 0:
        raise RuntimeError(
            f"LJS8IF_SetSetting(cat=0x{category:02X}, item=0x{item:02X}) failed: "
            f"rc={hex(rc)}, detail_error={hex(detail_err.value)}"
        )


def decode_program_settings(raw_items: dict[str, bytes]) -> dict[str, Any]:
    """Decode raw 4/16-byte LJ-S8000 setting buffers into structured values."""
    y_range_u, y_start = struct.unpack("<HH", raw_items["y_range"])
    z_exp, z_usage, z_start_0p1 = struct.unpack("<BBH", raw_items["z_range"])
    sub_x = raw_items["subsample_x"][0]
    sub_y = raw_items["subsample_y"][0]
    exp_code = raw_items["exposure_time"][0]
    dyn_range = raw_items["dynamic_range"][0]
    lc_mode = raw_items["light_control_mode"][0]
    lc_upper = raw_items["light_control_upper"][0]
    lc_lower = raw_items["light_control_lower"][0]
    sensitivity = raw_items["detection_sensitivity"][0]
    peak_sel = raw_items["peak_selection"][0]
    peak_timeout_0p1s = struct.unpack("<H", raw_items["peak_selection"][2:4])[0]
    pw_on, pw_str = raw_items["peak_width_filter"][0], raw_items["peak_width_filter"][1]
    dz_interp = raw_items["dead_zone_interpolation"][0]

    return {
        "y_usage_range": int(y_range_u),
        "y_start_position": int(y_start),
        "z_expansion_area": bool(z_exp),
        "z_usage_range_code": int(z_usage),
        "z_start_position_pct": round(z_start_0p1 / 10.0, 1),
        "subsample_x": int(sub_x),
        "subsample_y": int(sub_y),
        "exposure_time_code": int(exp_code),
        "exposure_time_us": EXPOSURE_TIME_US.get(int(exp_code)),
        "dynamic_range": int(dyn_range),
        "light_control_mode_code": int(lc_mode),
        "light_control_mode": LIGHT_CONTROL_MODES.get(int(lc_mode), f"UNKNOWN({lc_mode})"),
        "light_control_upper": int(lc_upper),
        "light_control_lower": int(lc_lower),
        "detection_sensitivity": int(sensitivity),
        "peak_selection_code": int(peak_sel),
        "peak_selection": PEAK_SELECTION_MODES.get(int(peak_sel), f"UNKNOWN({peak_sel})"),
        "peak_timeout_sec": round(peak_timeout_0p1s / 10.0, 1),
        "peak_width_filter_on": bool(pw_on),
        "peak_width_filter_strength": int(pw_str),
        "dead_zone_interpolation_code": int(dz_interp),
        "dead_zone_interpolation": DEAD_ZONE_INTERP_MODES.get(
            int(dz_interp), f"UNKNOWN({dz_interp})"
        ),
    }


def _read_program_settings_open(
    ljswrap, device_id: int, program_no: int, depth: int = DEPTH_RUNNING
) -> dict[str, Any]:
    raw_items = {
        "y_range": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x02, 0x00, 4),
        "z_range": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x02, 0x01, 4),
        "subsample_x": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x03, 0x00, 4),
        "subsample_y": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x03, 0x01, 4),
        "exposure_time": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x04, 0x00, 4),
        "dynamic_range": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x04, 0x01, 4),
        "light_control_mode": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x04, 0x02, 4),
        "light_control_upper": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x04, 0x03, 4),
        "light_control_lower": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x04, 0x04, 4),
        "detection_sensitivity": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x05, 0x00, 4),
        "peak_selection": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x05, 0x01, 16),
        "peak_width_filter": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x05, 0x03, 4),
        "dead_zone_interpolation": _get_item_bytes(ljswrap, device_id, depth, program_no, 0x06, 0x00, 4),
    }
    decoded = decode_program_settings(raw_items)
    decoded["program_no"] = int(program_no)
    decoded["depth"] = int(depth)
    return decoded


def read_program_settings(
    program_no: int | None = None,
    depth: int = DEPTH_RUNNING,
    device_id: int = DEFAULT_DEVICE_ID,
    ip_address: tuple[int, int, int, int] = DEFAULT_IP_ADDRESS,
    command_port: int = DEFAULT_COMMAND_PORT,
) -> dict[str, Any]:
    """Read-only inspection of all imaging/range/peak settings for a program."""
    ljswrap = _load_ljswrap()
    ethernet_config = ljswrap.LJS8IF_ETHERNET_CONFIG()
    for idx, value in enumerate(ip_address):
        ethernet_config.abyIpAddress[idx] = value
    ethernet_config.wPortNo = command_port

    lib_init = False
    comm_open = False
    try:
        if hasattr(ljswrap, "LJS8IF_Initialize"):
            _raise_if_error(ljswrap.LJS8IF_Initialize(), "LJS8IF_Initialize")
            lib_init = True
        _raise_if_error(
            ljswrap.LJS8IF_EthernetOpen(device_id, ethernet_config),
            "LJS8IF_EthernetOpen",
        )
        comm_open = True
        if program_no is None:
            prog = ctypes.c_ubyte()
            _raise_if_error(
                ljswrap.LJS8IF_GetActiveProgram(device_id, ctypes.byref(prog)),
                "LJS8IF_GetActiveProgram",
            )
            program_no = int(prog.value)
        return _read_program_settings_open(ljswrap, device_id, program_no, depth=depth)
    finally:
        if comm_open:
            ljswrap.LJS8IF_CommunicationClose(device_id)
        if lib_init and hasattr(ljswrap, "LJS8IF_Finalize"):
            ljswrap.LJS8IF_Finalize()


def apply_running_imaging_settings(
    *,
    program_no: int | None = None,
    exposure_us: int | None = None,
    dynamic_range: int | None = None,
    light_control_mode: str | None = None,
    light_control_upper: int | None = None,
    light_control_lower: int | None = None,
    detection_sensitivity: int | None = None,
    peak_selection: str | None = None,
    z_expansion_area: bool | None = None,
    dead_zone_interpolation: int | None = None,
    device_id: int = DEFAULT_DEVICE_ID,
    ip_address: tuple[int, int, int, int] = DEFAULT_IP_ADDRESS,
    command_port: int = DEFAULT_COMMAND_PORT,
) -> dict[str, Any]:
    """Safely update imaging settings in volatile RUNNING memory only (never SAVE).

    Copies RUNNING -> WRITE first, writes all requested fields to WRITE so
    cross-field consistency checks (e.g. upper >= lower light limit) pass
    atomically, then reflects WRITE -> RUNNING.
    """
    ljswrap = _load_ljswrap()
    ethernet_config = ljswrap.LJS8IF_ETHERNET_CONFIG()
    for idx, value in enumerate(ip_address):
        ethernet_config.abyIpAddress[idx] = value
    ethernet_config.wPortNo = command_port

    lib_init = False
    comm_open = False
    try:
        if hasattr(ljswrap, "LJS8IF_Initialize"):
            _raise_if_error(ljswrap.LJS8IF_Initialize(), "LJS8IF_Initialize")
            lib_init = True
        _raise_if_error(
            ljswrap.LJS8IF_EthernetOpen(device_id, ethernet_config),
            "LJS8IF_EthernetOpen",
        )
        comm_open = True

        if program_no is None:
            prog = ctypes.c_ubyte()
            _raise_if_error(
                ljswrap.LJS8IF_GetActiveProgram(device_id, ctypes.byref(prog)),
                "LJS8IF_GetActiveProgram",
            )
            program_no = int(prog.value)

        # Sync WRITE area from current RUNNING area before staging changes
        _raise_if_error(
            ljswrap.LJS8IF_RewriteTemporarySetting(device_id, DEPTH_RUNNING),
            "LJS8IF_RewriteTemporarySetting(RUNNING)",
        )

        if exposure_us is not None:
            if exposure_us not in EXPOSURE_US_TO_CODE:
                raise ValueError(
                    f"Unsupported exposure_us={exposure_us}. "
                    f"Allowed: {sorted(EXPOSURE_US_TO_CODE)}"
                )
            code = EXPOSURE_US_TO_CODE[exposure_us]
            _set_item_bytes(
                ljswrap, device_id, DEPTH_WRITE, program_no, 0x04, 0x00, bytes([code, 0, 0, 0])
            )

        if dynamic_range is not None:
            if not (1 <= dynamic_range <= 9):
                raise ValueError(f"dynamic_range must be 1..9, got {dynamic_range}")
            _set_item_bytes(
                ljswrap,
                device_id,
                DEPTH_WRITE,
                program_no,
                0x04,
                0x01,
                bytes([dynamic_range, 0, 0, 0]),
            )

        if light_control_mode is not None:
            key = light_control_mode.upper()
            if key not in LIGHT_CONTROL_MODE_TO_CODE:
                raise ValueError(
                    f"light_control_mode must be one of {list(LIGHT_CONTROL_MODE_TO_CODE)}, got {light_control_mode}"
                )
            _set_item_bytes(
                ljswrap,
                device_id,
                DEPTH_WRITE,
                program_no,
                0x04,
                0x02,
                bytes([LIGHT_CONTROL_MODE_TO_CODE[key], 0, 0, 0]),
            )

        if light_control_upper is not None:
            if not (1 <= light_control_upper <= 99):
                raise ValueError(f"light_control_upper must be 1..99, got {light_control_upper}")
            _set_item_bytes(
                ljswrap,
                device_id,
                DEPTH_WRITE,
                program_no,
                0x04,
                0x03,
                bytes([light_control_upper, 0, 0, 0]),
            )

        if light_control_lower is not None:
            if not (1 <= light_control_lower <= 99):
                raise ValueError(f"light_control_lower must be 1..99, got {light_control_lower}")
            _set_item_bytes(
                ljswrap,
                device_id,
                DEPTH_WRITE,
                program_no,
                0x04,
                0x04,
                bytes([light_control_lower, 0, 0, 0]),
            )

        if detection_sensitivity is not None:
            if not (1 <= detection_sensitivity <= 5):
                raise ValueError(f"detection_sensitivity must be 1..5, got {detection_sensitivity}")
            _set_item_bytes(
                ljswrap,
                device_id,
                DEPTH_WRITE,
                program_no,
                0x05,
                0x00,
                bytes([detection_sensitivity, 0, 0, 0]),
            )

        if peak_selection is not None:
            key = peak_selection.upper()
            if key not in PEAK_SELECTION_MODE_TO_CODE:
                raise ValueError(
                    f"peak_selection must be one of {list(PEAK_SELECTION_MODE_TO_CODE)}, "
                    f"got {peak_selection}"
                )
            cur_peak = bytearray(
                _get_item_bytes(ljswrap, device_id, DEPTH_WRITE, program_no, 0x05, 0x01, 16)
            )
            cur_peak[0] = PEAK_SELECTION_MODE_TO_CODE[key]
            _set_item_bytes(
                ljswrap, device_id, DEPTH_WRITE, program_no, 0x05, 0x01, bytes(cur_peak)
            )

        if z_expansion_area is not None:
            cur_z = bytearray(
                _get_item_bytes(ljswrap, device_id, DEPTH_WRITE, program_no, 0x02, 0x01, 4)
            )
            cur_z[0] = 1 if z_expansion_area else 0
            _set_item_bytes(
                ljswrap, device_id, DEPTH_WRITE, program_no, 0x02, 0x01, bytes(cur_z)
            )

        if dead_zone_interpolation is not None:
            if dead_zone_interpolation not in DEAD_ZONE_INTERP_MODES:
                raise ValueError(
                    f"dead_zone_interpolation must be 0, 1, or 2, got {dead_zone_interpolation}"
                )
            _set_item_bytes(
                ljswrap,
                device_id,
                DEPTH_WRITE,
                program_no,
                0x06,
                0x00,
                bytes([dead_zone_interpolation, 0, 0, 0]),
            )

        detail_err = ctypes.c_uint()
        rc = ljswrap.LJS8IF_ReflectSetting(
            device_id, DEPTH_RUNNING, ctypes.byref(detail_err)
        )
        if rc != 0:
            raise RuntimeError(
                f"LJS8IF_ReflectSetting(RUNNING) failed: rc={hex(rc)}, "
                f"detail_error={hex(detail_err.value)}"
            )

        return _read_program_settings_open(ljswrap, device_id, program_no, depth=DEPTH_RUNNING)
    finally:
        if comm_open:
            ljswrap.LJS8IF_CommunicationClose(device_id)
        if lib_init and hasattr(ljswrap, "LJS8IF_Finalize"):
            ljswrap.LJS8IF_Finalize()


def restore_running_from_save(
    device_id: int = DEFAULT_DEVICE_ID,
    ip_address: tuple[int, int, int, int] = DEFAULT_IP_ADDRESS,
    command_port: int = DEFAULT_COMMAND_PORT,
) -> dict[str, Any]:
    """Restore volatile RUNNING settings back to the non-volatile SAVE area."""
    ljswrap = _load_ljswrap()
    ethernet_config = ljswrap.LJS8IF_ETHERNET_CONFIG()
    for idx, value in enumerate(ip_address):
        ethernet_config.abyIpAddress[idx] = value
    ethernet_config.wPortNo = command_port

    lib_init = False
    comm_open = False
    try:
        if hasattr(ljswrap, "LJS8IF_Initialize"):
            _raise_if_error(ljswrap.LJS8IF_Initialize(), "LJS8IF_Initialize")
            lib_init = True
        _raise_if_error(
            ljswrap.LJS8IF_EthernetOpen(device_id, ethernet_config),
            "LJS8IF_EthernetOpen",
        )
        comm_open = True
        _raise_if_error(
            ljswrap.LJS8IF_RewriteTemporarySetting(device_id, DEPTH_SAVE),
            "LJS8IF_RewriteTemporarySetting(SAVE)",
        )
        detail_err = ctypes.c_uint()
        rc = ljswrap.LJS8IF_ReflectSetting(
            device_id, DEPTH_RUNNING, ctypes.byref(detail_err)
        )
        if rc != 0:
            raise RuntimeError(
                f"LJS8IF_ReflectSetting(RUNNING) failed: rc={hex(rc)}, "
                f"detail_error={hex(detail_err.value)}"
            )
        prog = ctypes.c_ubyte()
        _raise_if_error(
            ljswrap.LJS8IF_GetActiveProgram(device_id, ctypes.byref(prog)),
            "LJS8IF_GetActiveProgram",
        )
        return _read_program_settings_open(
            ljswrap, device_id, int(prog.value), depth=DEPTH_RUNNING
        )
    finally:
        if comm_open:
            ljswrap.LJS8IF_CommunicationClose(device_id)
        if lib_init and hasattr(ljswrap, "LJS8IF_Finalize"):
            ljswrap.LJS8IF_Finalize()
