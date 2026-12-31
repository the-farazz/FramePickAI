"""Windows sleep prevention and unbiased (sleep-excluding) monotonic clock utilities.

Uses Windows kernel32 APIs via Python's built-in ctypes:
  - SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) to prevent automatic
    idle sleep during active processing while ALLOWING the display to turn off and
    without modifying any Windows power plan settings.
  - Respects explicit user sleep/shutdown, critical battery, and thermal protection.
  - QueryUnbiasedInterruptTime to measure elapsed time EXCLUDING system sleep & hibernate.

100% local, zero external dependencies, graceful fallback on non-Windows systems.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import sys
import threading
from contextlib import contextmanager
from typing import Callable, Iterator, Optional

logger = logging.getLogger(__name__)

# Windows EXECUTION_STATE flags
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
# ES_DISPLAY_REQUIRED (0x00000002) is deliberately NOT set so the monitor can turn off.

_IS_WINDOWS = sys.platform == "win32"


def _default_set_execution_state(flags: int) -> int:
    if not _IS_WINDOWS:
        return flags
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
        kernel32.SetThreadExecutionState.restype = ctypes.c_uint32
        return int(kernel32.SetThreadExecutionState(ctypes.c_uint32(flags)))
    except Exception as exc:
        logger.debug("SetThreadExecutionState(%#x) failed: %s", flags, exc)
        return 0


def query_unbiased_interrupt_time_sec() -> Optional[float]:
    """Return Windows unbiased interrupt time in seconds (excludes sleep & hibernate).

    Returns None if unavailable on this platform.
    """
    if not _IS_WINDOWS:
        return None
    try:
        unbiased = ctypes.c_uint64(0)
        kernel32 = ctypes.windll.kernel32
        ok = kernel32.QueryUnbiasedInterruptTime(ctypes.byref(unbiased))
        if not ok:
            return None
        # Returned in 100-nanosecond units
        return float(unbiased.value) / 10_000_000.0
    except Exception:
        return None


class SleepPreventionManager:
    """Reference-counted Windows idle-sleep prevention controller.

    Thread-safe. Never permanently alters Windows power settings. Restores normal power
    management when all active holders release, on process exit, or on release_all().
    Supports injectable `set_state_fn` for safe automated unit testing.
    """

    def __init__(self, set_state_fn: Optional[Callable[[int], int]] = None) -> None:
        self._set_state_fn = set_state_fn or _default_set_execution_state
        self._lock = threading.RLock()
        self._holders: dict[str, int] = {}
        self._active = False
        self._last_flags = ES_CONTINUOUS
        self._acquire_count = 0
        self._release_count = 0
        atexit.register(self.release_all)

    @property
    def is_preventing_sleep(self) -> bool:
        with self._lock:
            return self._active

    @property
    def active_holders(self) -> list[str]:
        with self._lock:
            return sorted(k for k, v in self._holders.items() if v > 0)

    @property
    def last_flags(self) -> int:
        with self._lock:
            return self._last_flags

    @property
    def acquire_count(self) -> int:
        with self._lock:
            return self._acquire_count

    @property
    def release_count(self) -> int:
        with self._lock:
            return self._release_count

    def acquire(self, reason: str = "processing") -> bool:
        """Acquire sleep prevention for `reason` (allows display to turn off)."""
        with self._lock:
            self._holders[reason] = self._holders.get(reason, 0) + 1
            if not self._active:
                flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED
                res = self._set_state_fn(flags)
                self._last_flags = flags
                self._active = True
                self._acquire_count += 1
                logger.debug("Sleep prevention ACQUIRED (%s) -> res=%#x", reason, res)
                return bool(res)
            return True

    def release(self, reason: str = "processing") -> bool:
        """Release one hold for `reason`. Restores normal sleep when count hits 0."""
        with self._lock:
            cnt = self._holders.get(reason, 0)
            if cnt <= 1:
                self._holders.pop(reason, None)
            else:
                self._holders[reason] = cnt - 1
            if self._active and not self._holders:
                res = self._set_state_fn(ES_CONTINUOUS)
                self._last_flags = ES_CONTINUOUS
                self._active = False
                self._release_count += 1
                logger.debug("Sleep prevention RELEASED (%s) -> res=%#x", reason, res)
                return bool(res)
            return True

    def release_all(self) -> None:
        """Force-release all holds and restore normal OS power management."""
        with self._lock:
            if not self._active and not self._holders:
                return
            self._holders.clear()
            try:
                self._set_state_fn(ES_CONTINUOUS)
            except Exception:
                pass
            self._last_flags = ES_CONTINUOUS
            if self._active:
                self._release_count += 1
            self._active = False

    @contextmanager
    def prevent_sleep(self, reason: str = "processing") -> Iterator[None]:
        self.acquire(reason)
        try:
            yield
        finally:
            self.release(reason)


# Shared process-wide instance (extraction + AI enhancer share safe ref-counting)
_GLOBAL_SLEEP_MANAGER: Optional[SleepPreventionManager] = None
_GLOBAL_LOCK = threading.Lock()


def get_sleep_manager() -> SleepPreventionManager:
    global _GLOBAL_SLEEP_MANAGER
    if _GLOBAL_SLEEP_MANAGER is None:
        with _GLOBAL_LOCK:
            if _GLOBAL_SLEEP_MANAGER is None:
                _GLOBAL_SLEEP_MANAGER = SleepPreventionManager()
    return _GLOBAL_SLEEP_MANAGER
