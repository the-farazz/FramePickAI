"""External source/output drive monitoring, identity verification, disk checks & safe pause/resume.

Protects overnight batches against:
  - USB drive disconnects during sleep/hibernation or cable bumps
  - Volume remount delays on Windows (e.g. G: returning 20s after wake)
  - Wrong drive mounted under the same drive letter (verified via volume serial number)
  - Output drive unavailability or insufficient disk space

100% local, zero extra dependencies, fully injectable backend for safe automated testing.
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_IS_WINDOWS = sys.platform == "win32"


class OutputDriveUnavailableError(OSError):
    """Raised when the output drive/folder becomes unavailable during export."""


class InsufficientDiskSpaceError(OSError):
    """Raised when available output disk space drops below safe reserve."""


@dataclass(frozen=True)
class DriveIdentity:
    """Stable identifier for a Windows volume/drive root."""

    drive_root: str
    volume_serial: Optional[int]
    volume_label: str
    is_available: bool


@dataclass(frozen=True)
class DiskSpaceReport:
    """Pre-flight or runtime output disk space assessment."""

    output_dir: Path
    drive_root: str
    accessible: bool
    writable: bool
    total_bytes: int
    free_bytes: int
    estimated_required_bytes: int
    sufficient: bool
    message: str


@dataclass(frozen=True)
class DriveWaitState:
    """Snapshot passed to the GUI when paused waiting for a drive."""

    kind: str                  # "source" or "output"
    drive_root: str
    target_path: Path
    message: str
    elapsed_wait_sec: float


def get_drive_root(path: str | Path) -> str:
    """Return normalized drive root (e.g. 'G:\\' on Windows, '/' on POSIX)."""
    p = str(path)
    drive, _ = os.path.splitdrive(p)
    if drive:
        return drive.upper() + ("\\" if not drive.endswith("\\") else "")
    try:
        rp = Path(path).resolve()
        if rp.anchor:
            return str(rp.anchor)
    except Exception:
        pass
    return "/"


def _default_probe_volume(drive_root: str) -> DriveIdentity:
    """Query Windows volume serial & label without modifying the drive."""
    if not drive_root:
        return DriveIdentity("", None, "", False)
    if not os.path.exists(drive_root):
        return DriveIdentity(drive_root, None, "", False)
    if not _IS_WINDOWS:
        return DriveIdentity(drive_root, None, "", True)
    try:
        vol_name = ctypes.create_unicode_buffer(261)
        fs_name = ctypes.create_unicode_buffer(261)
        serial = ctypes.c_uint32(0)
        max_comp = ctypes.c_uint32(0)
        flags = ctypes.c_uint32(0)
        ok = ctypes.windll.kernel32.GetVolumeInformationW(
            ctypes.c_wchar_p(drive_root),
            vol_name,
            len(vol_name),
            ctypes.byref(serial),
            ctypes.byref(max_comp),
            ctypes.byref(flags),
            fs_name,
            len(fs_name),
        )
        if not ok:
            return DriveIdentity(drive_root, None, "", False)
        return DriveIdentity(drive_root, int(serial.value), str(vol_name.value), True)
    except Exception as exc:
        logger.debug("GetVolumeInformationW(%s) failed: %s", drive_root, exc)
        return DriveIdentity(drive_root, None, "", os.path.exists(drive_root))


def _default_file_exists(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _default_dir_accessible(path: Path) -> bool:
    try:
        root = get_drive_root(path)
        return os.path.exists(root) and (path.is_dir() or not path.exists())
    except OSError:
        return False


def _default_disk_usage(path: Path) -> tuple[int, int]:
    """Return (total_bytes, free_bytes) for the drive containing `path`."""
    probe = path if path.exists() else Path(get_drive_root(path))
    du = shutil.disk_usage(str(probe))
    return (int(du.total), int(du.free))


class DriveMonitor:
    """Monitors source & output drive availability and volume identity."""

    def __init__(
        self,
        volume_probe_fn: Optional[Callable[[str], DriveIdentity]] = None,
        file_exists_fn: Optional[Callable[[Path], bool]] = None,
        dir_accessible_fn: Optional[Callable[[Path], bool]] = None,
        disk_usage_fn: Optional[Callable[[Path], tuple[int, int]]] = None,
    ) -> None:
        self._probe_volume = volume_probe_fn or _default_probe_volume
        self._file_exists = file_exists_fn or _default_file_exists
        self._dir_accessible = dir_accessible_fn or _default_dir_accessible
        self._disk_usage = disk_usage_fn or _default_disk_usage
        self._expected_drives: dict[str, DriveIdentity] = {}
        self._lock = threading.RLock()

    def register_path(self, path: str | Path) -> DriveIdentity:
        root = get_drive_root(path)
        ident = self._probe_volume(root)
        with self._lock:
            if ident.is_available and root not in self._expected_drives:
                self._expected_drives[root] = ident
        return ident

    def get_expected_identity(self, path: str | Path) -> Optional[DriveIdentity]:
        root = get_drive_root(path)
        with self._lock:
            return self._expected_drives.get(root)

    def check_drive(self, path: str | Path) -> tuple[bool, str]:
        """Return (is_ready, status_code) where status_code in:
        'ok', 'drive_disconnected', 'wrong_drive_mounted'.
        """
        root = get_drive_root(path)
        ident = self._probe_volume(root)
        if not ident.is_available:
            return (False, "drive_disconnected")
        with self._lock:
            expected = self._expected_drives.get(root)
        if expected is not None and expected.volume_serial is not None and ident.volume_serial is not None:
            if expected.volume_serial != ident.volume_serial:
                return (False, "wrong_drive_mounted")
        return (True, "ok")

    def check_source_file(self, video_path: Path) -> tuple[bool, str]:
        """Differentiate temporary drive disconnection from genuinely missing file."""
        ready, code = self.check_drive(video_path)
        if not ready:
            return (False, code)
        if not self._file_exists(video_path):
            return (False, "file_not_found")
        return (True, "ok")

    def check_output_dir(self, output_dir: Path) -> tuple[bool, str]:
        ready, code = self.check_drive(output_dir)
        if not ready:
            return (False, code)
        if not self._dir_accessible(output_dir):
            return (False, "output_unavailable")
        return (True, "ok")

    def is_drive_available(self, path: str | Path) -> bool:
        ready, _ = self.check_drive(path)
        return ready

    def check_runtime_disk_space(self, output_dir: Path, min_free_bytes: int = 250 * 1024 * 1024) -> tuple[bool, int]:
        """Return (has_space, free_bytes). Returns (False, 0) if drive vanished."""
        ready, _ = self.check_drive(output_dir)
        if not ready:
            return (False, 0)
        try:
            _tot, free = self._disk_usage(output_dir)
            return (free >= min_free_bytes, free)
        except OSError:
            return (False, 0)

    def check_preflight_disk_space(
        self,
        output_dir: Path,
        num_videos: int,
        best_per_video: int = 5,
        alt_per_video: int = 3,
        export_both_orientations: bool = True,
        export_format: str = "jpeg",
        output_resolution_mode: str = "2x Upscale (Full HD to 4K UHD)",
    ) -> DiskSpaceReport:
        """Verify output directory accessibility, write permission, and estimated free space."""
        root = get_drive_root(output_dir)
        orient_mult = 2 if export_both_orientations else 1
        photos_est = max(1, int(num_videos)) * (max(1, int(best_per_video)) + max(0, int(alt_per_video))) * orient_mult
        if export_format.lower() in ("jpg", "jpeg"):
            mb_per_photo = 6.5 if "2x" in output_resolution_mode.lower() or "4k" in output_resolution_mode.lower() else 2.5
        else:
            mb_per_photo = 16.0 if "2x" in output_resolution_mode.lower() or "4k" in output_resolution_mode.lower() else 5.0
        # Add 250 MB safety reserve
        est_bytes = int(photos_est * mb_per_photo * 1024 * 1024 + 250 * 1024 * 1024)

        ready, code = self.check_drive(output_dir)
        if not ready:
            return DiskSpaceReport(
                output_dir=output_dir,
                drive_root=root,
                accessible=False,
                writable=False,
                total_bytes=0,
                free_bytes=0,
                estimated_required_bytes=est_bytes,
                sufficient=False,
                message=f"Output drive {root} is unavailable ({code}).",
            )

        writable = False
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            probe = output_dir / f".framepick_write_check_{os.getpid()}.tmp"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            writable = True
        except PermissionError:
            return DiskSpaceReport(
                output_dir=output_dir,
                drive_root=root,
                accessible=True,
                writable=False,
                total_bytes=0,
                free_bytes=0,
                estimated_required_bytes=est_bytes,
                sufficient=False,
                message=f"No write permission for output folder: {output_dir}",
            )
        except OSError as exc:
            return DiskSpaceReport(
                output_dir=output_dir,
                drive_root=root,
                accessible=False,
                writable=False,
                total_bytes=0,
                free_bytes=0,
                estimated_required_bytes=est_bytes,
                sufficient=False,
                message=f"Output folder inaccessible ({output_dir}): {exc}",
            )

        try:
            total_b, free_b = self._disk_usage(output_dir)
        except OSError as exc:
            return DiskSpaceReport(
                output_dir=output_dir,
                drive_root=root,
                accessible=False,
                writable=writable,
                total_bytes=0,
                free_bytes=0,
                estimated_required_bytes=est_bytes,
                sufficient=False,
                message=f"Could not check free disk space on {root}: {exc}",
            )

        sufficient = free_b >= est_bytes
        if sufficient:
            msg = (
                f"Output drive {root} OK: {free_b / (1024**3):.2f} GB free "
                f"(est. needed ~{est_bytes / (1024**3):.2f} GB)."
            )
        else:
            msg = (
                f"Low disk space on {root}: {free_b / (1024**3):.2f} GB free, "
                f"estimated ~{est_bytes / (1024**3):.2f} GB required."
            )
        return DiskSpaceReport(
            output_dir=output_dir,
            drive_root=root,
            accessible=True,
            writable=writable,
            total_bytes=total_b,
            free_bytes=free_b,
            estimated_required_bytes=est_bytes,
            sufficient=sufficient,
            message=msg,
        )


class DriveWaitController:
    """Thread-safe controller for automatic 5s polling & manual actions during drive loss."""

    def __init__(self, poll_interval_sec: float = 5.0) -> None:
        self.poll_interval_sec = max(0.05, float(poll_interval_sec))
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._action: Optional[str] = None          # "retry", "change_source", "skip", "cancel"
        self._new_source_path: Optional[Path] = None
        self.active_state: Optional[DriveWaitState] = None

    def request_retry(self) -> None:
        with self._lock:
            self._action = "retry"
            self._wakeup.set()

    def request_change_source(self, new_path: str | Path) -> None:
        with self._lock:
            self._action = "change_source"
            self._new_source_path = Path(new_path)
            self._wakeup.set()

    def request_skip(self) -> None:
        with self._lock:
            self._action = "skip"
            self._wakeup.set()

    def request_cancel(self) -> None:
        with self._lock:
            self._action = "cancel"
            self._wakeup.set()

    def wait_for_reconnection(
        self,
        *,
        kind: str,
        target_path: Path,
        check_fn: Callable[[Path], tuple[bool, str]],
        cancel_event: Optional[threading.Event] = None,
        on_wait_update: Optional[Callable[[DriveWaitState], None]] = None,
        max_wait_sec: Optional[float] = None,
    ) -> tuple[str, Optional[Path]]:
        """Block worker thread cleanly (polling every `poll_interval_sec`) until drive returns or user acts.

        Returns (outcome, path_override_or_None) where outcome in:
          'reconnected', 'change_source', 'skip', 'cancel', 'timeout'.
        """
        t0 = time.monotonic()
        current_path = target_path
        root = get_drive_root(current_path)
        with self._lock:
            self._action = None
            self._new_source_path = None
            self._wakeup.clear()

        while True:
            if cancel_event is not None and cancel_event.is_set():
                self.active_state = None
                return ("cancel", None)

            ready, code = check_fn(current_path)
            if ready:
                self.active_state = None
                return ("reconnected", current_path if current_path != target_path else None)

            elapsed = max(0.0, time.monotonic() - t0)
            if max_wait_sec is not None and elapsed >= max_wait_sec:
                self.active_state = None
                return ("timeout", None)

            label = "Source" if kind == "source" else "Output"
            if code == "wrong_drive_mounted":
                msg = (
                    f"{label} drive {root} does not match the original volume.\n"
                    f"Processing paused. Waiting for the correct drive to reconnect."
                )
            elif code == "insufficient_disk_space":
                msg = (
                    f"{label} drive {root} is low on disk space.\n"
                    f"Processing paused. Free space on {root} or choose another output drive."
                )
            else:
                msg = (
                    f"{label} drive {root} disconnected.\n"
                    f"Processing paused. Waiting for reconnection."
                )

            st = DriveWaitState(
                kind=kind,
                drive_root=root,
                target_path=current_path,
                message=msg,
                elapsed_wait_sec=elapsed,
            )
            self.active_state = st
            if on_wait_update is not None:
                try:
                    on_wait_update(st)
                except Exception:
                    pass

            self._wakeup.wait(timeout=self.poll_interval_sec)
            with self._lock:
                self._wakeup.clear()
                action = self._action
                new_path = self._new_source_path
                self._action = None
                self._new_source_path = None

            if action == "cancel":
                self.active_state = None
                return ("cancel", None)
            if action == "skip":
                self.active_state = None
                return ("skip", None)
            if action == "change_source" and new_path is not None:
                self.active_state = None
                return ("change_source", new_path)
            # action == "retry" or timer expired: loop and re-probe immediately
