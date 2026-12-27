"""Read-only KEYENCE LJ-S hardware interface (the ONLY module importing LJSwrap)."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ljs_core.models import (
    AcquisitionMeta,
    DeviceInfo,
    HeightImageInfo,
    RawScan,
)

TRG_READY = 0x0020
DEFAULT_DEVICE_ID = 0
DEFAULT_IP_ADDRESS = (192, 168, 0, 1)
DEFAULT_COMMAND_PORT = 24691
DEFAULT_HIGH_SPEED_PORT = 24692
DEFAULT_TIMEOUT_SEC = 50

_CACHED_GIT_COMMIT: str | None = None
_GIT_COMMIT_CHECKED = False


def _load_ljswrap():
    """Lazily import LJSwrap so pure-Python modules/tests work without LJS8_IF.dll."""
    python_dir = str(Path(__file__).resolve().parents[1])
    if python_dir not in sys.path:
        sys.path.insert(0, python_dir)
    import LJSwrap  # type: ignore

    return LJSwrap


def get_git_commit() -> str | None:
    """Best-effort short git commit hash of keyence_3D_profiler (cached)."""
    global _CACHED_GIT_COMMIT, _GIT_COMMIT_CHECKED
    if _GIT_COMMIT_CHECKED:
        return _CACHED_GIT_COMMIT
    _GIT_COMMIT_CHECKED = True
    repo_root = Path(__file__).resolve().parents[2]
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0:
            _CACHED_GIT_COMMIT = res.stdout.strip() or None
    except Exception:
        _CACHED_GIT_COMMIT = None
    return _CACHED_GIT_COMMIT


def _decode_c_buffer(buf: ctypes.Array) -> str | None:
    raw = bytes(buf).split(b"\x00", 1)[0]
    text = raw.decode("ascii", errors="replace").strip()
    return text or None


def _raise_if_error(result: int, function_name: str) -> None:
    if result != 0:
        raise RuntimeError(f"{function_name} failed: {hex(result)}")


def _query_read_only_metadata(
    ljswrap,
    device_id: int,
    device_info: DeviceInfo,
    phase: str,
) -> None:
    """Safely query read-only device info on an already-open Ethernet handle.

    Whitelisted read-only SDK calls only: GetHeadModel, GetSerialNumber,
    GetActiveProgram, GetHeadTemperature, GetAttentionStatus, GetError.
    Never writes controller settings or triggers actions.
    """
    if phase == "before":
        if hasattr(ljswrap, "LJS8IF_GetHeadModel"):
            buf = ctypes.create_string_buffer(64)
            rc = ljswrap.LJS8IF_GetHeadModel(device_id, buf)
            if rc == 0:
                device_info.head_model = _decode_c_buffer(buf)
            else:
                device_info.query_warnings.append(f"GetHeadModel failed: {hex(rc)}")

        if hasattr(ljswrap, "LJS8IF_GetSerialNumber"):
            buf = ctypes.create_string_buffer(64)
            rc = ljswrap.LJS8IF_GetSerialNumber(device_id, buf)
            if rc == 0:
                device_info.serial_number = _decode_c_buffer(buf)
            else:
                device_info.query_warnings.append(f"GetSerialNumber failed: {hex(rc)}")

        if hasattr(ljswrap, "LJS8IF_GetActiveProgram"):
            prog = ctypes.c_ubyte()
            rc = ljswrap.LJS8IF_GetActiveProgram(device_id, ctypes.byref(prog))
            if rc == 0:
                device_info.active_program = int(prog.value)
                try:
                    from ljs_core.settings import (
                        DEPTH_RUNNING,
                        _read_program_settings_open,
                    )

                    device_info.imaging_settings = _read_program_settings_open(
                        ljswrap, device_id, device_info.active_program, depth=DEPTH_RUNNING
                    )
                except Exception as exc:
                    device_info.query_warnings.append(
                        f"read_program_settings failed: {exc}"
                    )
            else:
                device_info.query_warnings.append(f"GetActiveProgram failed: {hex(rc)}")

    if hasattr(ljswrap, "LJS8IF_GetHeadTemperature"):
        t_sensor = ctypes.c_short()
        t_proc1 = ctypes.c_short()
        t_proc2 = ctypes.c_short()
        t_case = ctypes.c_short()
        t_drive = ctypes.c_short()
        rc = ljswrap.LJS8IF_GetHeadTemperature(
            device_id,
            ctypes.byref(t_sensor),
            ctypes.byref(t_proc1),
            ctypes.byref(t_proc2),
            ctypes.byref(t_case),
            ctypes.byref(t_drive),
        )
        if rc == 0:
            temps = {
                "sensor": int(t_sensor.value),
                "processor1": int(t_proc1.value),
                "processor2": int(t_proc2.value),
                "case": int(t_case.value),
                "drive_unit": int(t_drive.value),
            }
            if phase == "before":
                device_info.temperatures_before_raw = temps
            else:
                device_info.temperatures_after_raw = temps
        else:
            device_info.query_warnings.append(
                f"GetHeadTemperature({phase}) failed: {hex(rc)}"
            )

    if phase == "after":
        if hasattr(ljswrap, "LJS8IF_GetAttentionStatus"):
            status = ctypes.c_ushort()
            rc = ljswrap.LJS8IF_GetAttentionStatus(device_id, ctypes.byref(status))
            if rc == 0:
                device_info.attention_status = int(status.value)
            else:
                device_info.query_warnings.append(f"GetAttentionStatus failed: {hex(rc)}")

        if hasattr(ljswrap, "LJS8IF_GetError"):
            max_err = 16
            err_count = ctypes.c_ubyte()
            err_codes = (ctypes.c_ushort * max_err)()
            rc = ljswrap.LJS8IF_GetError(
                device_id,
                max_err,
                ctypes.byref(err_count),
                err_codes,
            )
            if rc == 0:
                n = min(int(err_count.value), max_err)
                device_info.error_codes = [int(err_codes[i]) for i in range(n)]
            else:
                device_info.query_warnings.append(f"GetError failed: {hex(rc)}")


def probe_device(
    device_id: int = DEFAULT_DEVICE_ID,
    ip_address: tuple[int, int, int, int] = DEFAULT_IP_ADDRESS,
    command_port: int = DEFAULT_COMMAND_PORT,
    high_speed_port: int = DEFAULT_HIGH_SPEED_PORT,
) -> DeviceInfo:
    """Strictly read-only probe: connects, reads model/serial/program/temps/errors, closes."""
    ljswrap = _load_ljswrap()
    ethernet_config = ljswrap.LJS8IF_ETHERNET_CONFIG()
    for idx, value in enumerate(ip_address):
        ethernet_config.abyIpAddress[idx] = value
    ethernet_config.wPortNo = command_port

    device_info = DeviceInfo(
        ip_address=tuple(ip_address),  # type: ignore[arg-type]
        command_port=command_port,
        high_speed_port=high_speed_port,
    )

    library_initialized = False
    communication_open = False
    try:
        if hasattr(ljswrap, "LJS8IF_Initialize"):
            _raise_if_error(ljswrap.LJS8IF_Initialize(), "LJS8IF_Initialize")
            library_initialized = True
        _raise_if_error(
            ljswrap.LJS8IF_EthernetOpen(device_id, ethernet_config),
            "LJS8IF_EthernetOpen",
        )
        communication_open = True
        _query_read_only_metadata(ljswrap, device_id, device_info, phase="before")
        _query_read_only_metadata(ljswrap, device_id, device_info, phase="after")
        return device_info
    finally:
        if communication_open:
            ljswrap.LJS8IF_CommunicationClose(device_id)
        if library_initialized and hasattr(ljswrap, "LJS8IF_Finalize"):
            ljswrap.LJS8IF_Finalize()


class LJSScanAcquirerCore:
    """Acquires one lossless 2.5D RawScan from a KEYENCE LJ-S controller."""

    def __init__(
        self,
        device_id: int = DEFAULT_DEVICE_ID,
        ip_address: tuple[int, int, int, int] = DEFAULT_IP_ADDRESS,
        command_port: int = DEFAULT_COMMAND_PORT,
        high_speed_port: int = DEFAULT_HIGH_SPEED_PORT,
        interpolate_yline: int = 1,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        use_external_trigger: bool = False,
        use_image_filter: bool = False,
    ) -> None:
        if interpolate_yline < 1 or interpolate_yline > 8:
            raise ValueError("interpolate_yline must be between 1 and 8.")
        self.device_id = device_id
        self.ip_address = tuple(ip_address)
        self.command_port = command_port
        self.high_speed_port = high_speed_port
        self.interpolate_yline = interpolate_yline
        self.timeout_sec = timeout_sec
        self.use_external_trigger = use_external_trigger
        self.use_image_filter = use_image_filter

        self._image_available = False
        self._acquisition_timeout = False
        self._close_complete = False
        self._height: np.ndarray | None = None
        self._luminance: np.ndarray | None = None
        self._luminance_valid = False
        self._ysize_acquired = 0
        self._xsize_acquired = 0
        self._height_image_no: int | None = None
        self._profile_no: int | None = None
        self._processing_timeout = False
        self._callback_count = 0
        self._notify_codes: list[int] = []
        self._callback_ref: Any = None

    def acquire_raw(self, tags: dict[str, Any] | None = None) -> RawScan:
        """Trigger and acquire a single un-decimated, un-interpolated RawScan."""
        ljswrap = _load_ljswrap()
        self._callback_ref = ljswrap.LJS8IF_CALLBACK_SIMPLE_ARRAY(
            self._callback_simple_array
        )

        ethernet_config = ljswrap.LJS8IF_ETHERNET_CONFIG()
        for idx, value in enumerate(self.ip_address):
            ethernet_config.abyIpAddress[idx] = value
        ethernet_config.wPortNo = self.command_port

        device_info = DeviceInfo(
            ip_address=self.ip_address,  # type: ignore[arg-type]
            command_port=self.command_port,
            high_speed_port=self.high_speed_port,
        )

        library_initialized = False
        high_speed_initialized = False
        high_speed_started = False
        communication_open = False
        profinfo = ljswrap.LJS8IF_HEIGHT_IMAGE_INFO()

        try:
            if hasattr(ljswrap, "LJS8IF_Initialize"):
                _raise_if_error(ljswrap.LJS8IF_Initialize(), "LJS8IF_Initialize")
                library_initialized = True

            _raise_if_error(
                ljswrap.LJS8IF_EthernetOpen(self.device_id, ethernet_config),
                "LJS8IF_EthernetOpen",
            )
            communication_open = True

            _query_read_only_metadata(ljswrap, self.device_id, device_info, phase="before")

            _raise_if_error(
                ljswrap.LJS8IF_InitializeHighSpeedDataCommunicationSimpleArray(
                    self.device_id,
                    ethernet_config,
                    self.high_speed_port,
                    self._callback_ref,
                    0,
                ),
                "LJS8IF_InitializeHighSpeedDataCommunicationSimpleArray",
            )
            high_speed_initialized = True

            req = ljswrap.LJS8IF_HIGH_SPEED_PRE_START_REQ()
            req.bySendPosition = 2
            _raise_if_error(
                ljswrap.LJS8IF_PreStartHighSpeedDataCommunication(
                    self.device_id,
                    req,
                    1 if self.use_image_filter else 0,
                    profinfo,
                ),
                "LJS8IF_PreStartHighSpeedDataCommunication",
            )

            self._reset_capture_state()

            _raise_if_error(
                ljswrap.LJS8IF_StartHighSpeedDataCommunication(self.device_id),
                "LJS8IF_StartHighSpeedDataCommunication",
            )
            high_speed_started = True

            wait_trigger_sec = 0.0
            if not self.use_external_trigger:
                wait_trigger_sec = self._wait_until_trigger_ready(ljswrap)
                _raise_if_error(
                    ljswrap.LJS8IF_Trigger(self.device_id),
                    "LJS8IF_Trigger",
                )

            self._wait_until_image_available(wait_trigger_sec)
            if not self._image_available:
                raise TimeoutError("Image acquisition timed out.")

            ts_utc = datetime.now(timezone.utc).isoformat()
            raw_scan = self._build_raw_scan(profinfo, device_info, ts_utc, tags or {})

            # Stop high-speed before post-capture read-only status queries
            ljswrap.LJS8IF_StopHighSpeedDataCommunication(self.device_id)
            high_speed_started = False
            self._wait_until_high_speed_close()
            _query_read_only_metadata(ljswrap, self.device_id, raw_scan.device, phase="after")
            return raw_scan

        finally:
            if high_speed_started:
                ljswrap.LJS8IF_StopHighSpeedDataCommunication(self.device_id)
                self._wait_until_high_speed_close()
            if high_speed_initialized:
                ljswrap.LJS8IF_FinalizeHighSpeedDataCommunication(self.device_id)
            if communication_open:
                ljswrap.LJS8IF_CommunicationClose(self.device_id)
            if library_initialized and hasattr(ljswrap, "LJS8IF_Finalize"):
                ljswrap.LJS8IF_Finalize()

    def _reset_capture_state(self) -> None:
        self._image_available = False
        self._acquisition_timeout = False
        self._close_complete = False
        self._height = None
        self._luminance = None
        self._luminance_valid = False
        self._ysize_acquired = 0
        self._xsize_acquired = 0
        self._height_image_no = None
        self._profile_no = None
        self._processing_timeout = False
        self._callback_count = 0
        self._notify_codes = []

    def _wait_until_trigger_ready(self, ljswrap) -> float:
        status = ctypes.c_ushort()
        start_time = time.time()
        while True:
            ljswrap.LJS8IF_GetAttentionStatus(self.device_id, ctypes.byref(status))
            if status.value & TRG_READY:
                return time.time() - start_time
            if time.time() - start_time > self.timeout_sec:
                raise TimeoutError("Timed out waiting for trigger-ready status.")
            time.sleep(0.01)

    def _wait_until_image_available(self, wait_trigger_sec: float) -> None:
        start_time = time.time()
        remaining = max(0.1, self.timeout_sec - wait_trigger_sec)
        while True:
            if self._image_available:
                return
            if time.time() - start_time > remaining:
                self._acquisition_timeout = True
                return
            time.sleep(0.01)

    def _wait_until_high_speed_close(self) -> None:
        start_time = time.time()
        while True:
            if self._close_complete:
                return
            if time.time() - start_time > self.timeout_sec:
                return
            time.sleep(0.01)

    def _callback_simple_array(
        self,
        p_header,
        p_height,
        p_lumi,
        luminance_enable,
        xpointnum,
        profnum,
        notify,
        user,
    ) -> None:
        self._callback_count += 1
        self._notify_codes.append(int(notify))

        if notify in (0, 0x10000) and profnum != 0:
            if not self._image_available and not self._acquisition_timeout:
                count = int(xpointnum * profnum)
                if bool(p_header):
                    hdr = p_header.contents
                    self._height_image_no = int(hdr.dwHeightImageNo)
                    self._profile_no = int(hdr.dwProfileNo)
                    self._processing_timeout = int(hdr.byProcTimeout) > 0

                self._height = np.ctypeslib.as_array(
                    p_height, shape=(count,)
                ).copy()
                if luminance_enable == 1 and bool(p_lumi):
                    self._luminance = np.ctypeslib.as_array(
                        p_lumi, shape=(count,)
                    ).copy()
                    self._luminance_valid = True
                else:
                    self._luminance = None
                    self._luminance_valid = False

                self._xsize_acquired = int(xpointnum)
                self._ysize_acquired = int(profnum)
                self._image_available = True

        if notify == 1:
            self._close_complete = True

    def _build_raw_scan(
        self,
        profinfo,
        device_info: DeviceInfo,
        timestamp_utc: str,
        tags: dict[str, Any],
    ) -> RawScan:
        if self._height is None:
            raise RuntimeError("No height data was acquired.")

        xsize = int(self._xsize_acquired or profinfo.wXPointNum)
        ysize_expected = int(profinfo.wYLineNum)
        ysize = int(self._ysize_acquired or ysize_expected)
        count = xsize * ysize

        height_grid = np.asarray(self._height[:count], dtype=np.uint16).reshape(ysize, xsize)
        if self._luminance_valid and self._luminance is not None and len(self._luminance) >= count:
            lumi_grid: np.ndarray | None = np.asarray(
                self._luminance[:count], dtype=np.uint8
            ).reshape(ysize, xsize)
            lumi_valid = True
        else:
            lumi_grid = None
            lumi_valid = False

        info = HeightImageInfo(
            xsize=xsize,
            ysize=ysize,
            luminance_output=int(profinfo.byLuminanceOutput),
            n_x_start=int(profinfo.nXStart),
            n_y_start=int(profinfo.nYStart),
            pitch_x=int(profinfo.dwPitchX),
            pitch_y=int(profinfo.dwPitchY),
            pitch_z=int(profinfo.dwPitchZ),
        )
        acq = AcquisitionMeta(
            timestamp_utc=timestamp_utc,
            git_commit=get_git_commit(),
            interpolate_yline=self.interpolate_yline,
            use_image_filter=self.use_image_filter,
            use_external_trigger=self.use_external_trigger,
            luminance_valid=lumi_valid,
            height_image_no=self._height_image_no,
            profile_no=self._profile_no,
            processing_timeout=self._processing_timeout,
            ysize_expected=ysize_expected,
            ysize_acquired=ysize,
            truncated=(ysize_expected > 0 and ysize != ysize_expected),
            callback_count=self._callback_count,
            notify_codes=list(self._notify_codes),
        )
        return RawScan(
            height_raw=height_grid,
            luminance_raw=lumi_grid,
            info=info,
            acq=acq,
            device=device_info,
            tags=dict(tags),
        )
