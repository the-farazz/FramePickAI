"""Accurate non-overlapping processing timer and frame-weighted batch ETA estimator.

Separates:
  - Wall-clock duration
  - Actual active processing duration (excludes pause, sleep/hibernate, and drive wait)
  - User paused duration
  - System sleep / hibernate duration (via monotonic - QueryUnbiasedInterruptTime delta)
  - Drive disconnection waiting duration

Guarantees zero double counting across overlapping inactive intervals.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from framepick.power_manager import query_unbiased_interrupt_time_sec

STATE_IDLE = "idle"
STATE_ACTIVE = "active"
STATE_PAUSED = "paused"
STATE_WAITING_DRIVE = "waiting_drive"
STATE_FINISHED = "finished"


@dataclass(frozen=True)
class TimerSnapshot:
    """Point-in-time non-overlapping timing breakdown (all durations in seconds)."""

    started_at_wall: Optional[datetime]
    finished_at_wall: Optional[datetime]
    wall_duration_sec: float
    active_duration_sec: float
    paused_duration_sec: float
    sleep_duration_sec: float
    drive_wait_duration_sec: float
    state: str


class ProcessingTimer:
    """Thread-safe non-overlapping state machine for accurate batch & video timing.

    Automatically detects OS sleep/hibernate intervals by comparing wall/monotonic elapsed
    time against Windows QueryUnbiasedInterruptTime (which pauses while sleeping/hibernating).
    When a sleep jump occurs while in PAUSED or WAITING_DRIVE state, the sleep interval is
    carved OUT of the pause/wait bucket and placed strictly in `sleep_duration_sec` so no
    inactive interval is ever double counted.
    """

    def __init__(
        self,
        mono_fn: Callable[[], float] = time.monotonic,
        unbiased_fn: Callable[[], Optional[float]] = query_unbiased_interrupt_time_sec,
        wall_fn: Callable[[], datetime] = datetime.now,
        sleep_threshold_sec: float = 2.0,
    ) -> None:
        self._mono_fn = mono_fn
        self._unbiased_fn = unbiased_fn
        self._wall_fn = wall_fn
        self._sleep_threshold_sec = max(0.5, float(sleep_threshold_sec))
        self._lock = threading.RLock()

        self._state = STATE_IDLE
        self._started_wall: Optional[datetime] = None
        self._finished_wall: Optional[datetime] = None
        self._started_mono: float = 0.0
        self._last_mono: float = 0.0
        self._last_unbiased: Optional[float] = None

        self._active_sec = 0.0
        self._paused_sec = 0.0
        self._sleep_sec = 0.0
        self._drive_wait_sec = 0.0

    def start(self) -> None:
        with self._lock:
            now_m = self._mono_fn()
            now_u = self._unbiased_fn()
            self._started_wall = self._wall_fn()
            self._finished_wall = None
            self._started_mono = now_m
            self._last_mono = now_m
            self._last_unbiased = now_u
            self._active_sec = 0.0
            self._paused_sec = 0.0
            self._sleep_sec = 0.0
            self._drive_wait_sec = 0.0
            self._state = STATE_ACTIVE

    def _accumulate_locked(self) -> None:
        if self._state in (STATE_IDLE, STATE_FINISHED):
            return
        now_m = self._mono_fn()
        now_u = self._unbiased_fn()

        wall_dt = max(0.0, now_m - self._last_mono)
        sleep_dt = 0.0
        if now_u is not None and self._last_unbiased is not None:
            unbiased_dt = max(0.0, now_u - self._last_unbiased)
            diff = wall_dt - unbiased_dt
            if diff >= self._sleep_threshold_sec:
                sleep_dt = min(wall_dt, diff)
        awake_dt = max(0.0, wall_dt - sleep_dt)

        self._sleep_sec += sleep_dt
        if self._state == STATE_ACTIVE:
            self._active_sec += awake_dt
        elif self._state == STATE_PAUSED:
            self._paused_sec += awake_dt
        elif self._state == STATE_WAITING_DRIVE:
            self._drive_wait_sec += awake_dt

        self._last_mono = now_m
        self._last_unbiased = now_u

    def set_state(self, new_state: str) -> None:
        with self._lock:
            if self._state in (STATE_IDLE, STATE_FINISHED):
                return
            self._accumulate_locked()
            self._state = new_state

    def pause(self) -> None:
        self.set_state(STATE_PAUSED)

    def begin_drive_wait(self) -> None:
        self.set_state(STATE_WAITING_DRIVE)

    def resume(self) -> None:
        self.set_state(STATE_ACTIVE)

    def finish(self) -> TimerSnapshot:
        with self._lock:
            if self._state not in (STATE_IDLE, STATE_FINISHED):
                self._accumulate_locked()
                self._finished_wall = self._wall_fn()
                self._state = STATE_FINISHED
            return self._build_snapshot_locked()

    def snapshot(self) -> TimerSnapshot:
        with self._lock:
            if self._state not in (STATE_IDLE, STATE_FINISHED):
                self._accumulate_locked()
            return self._build_snapshot_locked()

    def _build_snapshot_locked(self) -> TimerSnapshot:
        wall = self._active_sec + self._paused_sec + self._sleep_sec + self._drive_wait_sec
        return TimerSnapshot(
            started_at_wall=self._started_wall,
            finished_at_wall=self._finished_wall,
            wall_duration_sec=max(0.0, wall),
            active_duration_sec=max(0.0, self._active_sec),
            paused_duration_sec=max(0.0, self._paused_sec),
            sleep_duration_sec=max(0.0, self._sleep_sec),
            drive_wait_duration_sec=max(0.0, self._drive_wait_sec),
            state=self._state,
        )


class BatchETAEstimator:
    """Frame-weighted batch progress & ETA estimator.

    Uses header-probed frame counts across all queued videos so a single long clip
    never inflates batch ETA by assuming all clips share the same duration.
    Returns None when insufficient throughput data is available.
    """

    def __init__(
        self,
        video_frame_counts: Optional[dict[str, int]] = None,
        min_frames_for_eta: int = 15,
        min_active_sec_for_eta: float = 2.0,
    ) -> None:
        self._frame_counts: dict[str, int] = dict(video_frame_counts or {})
        self._min_frames = max(1, int(min_frames_for_eta))
        self._min_active_sec = max(0.2, float(min_active_sec_for_eta))

    @classmethod
    def from_videos(cls, video_paths: list[Path], probe_fn=None) -> "BatchETAEstimator":
        """Header-probe all queued videos quickly without decoding frames."""
        counts: dict[str, int] = {}
        if probe_fn is None:
            from framepick.video_io import probe_video

            probe_fn = probe_video
        for vp in video_paths:
            key = str(vp).lower()
            try:
                meta = probe_fn(vp)
                counts[key] = max(0, int(meta.frame_count))
            except Exception:
                counts[key] = 0
        return cls(counts)

    @property
    def total_known_frames(self) -> int:
        return sum(v for v in self._frame_counts.values() if v > 0)

    def frame_count_for(self, video_path: Path | str) -> int:
        return self._frame_counts.get(str(video_path).lower(), 0)

    def set_frame_count(self, video_path: Path | str, frames: int) -> None:
        if frames > 0:
            self._frame_counts[str(video_path).lower()] = int(frames)

    def compute_progress_and_eta(
        self,
        *,
        completed_and_failed_frames: int,
        current_video_frames_done: int,
        current_video_total_frames: int,
        active_frames_analyzed: int,
        active_elapsed_sec: float,
        completed_and_failed_videos: int,
        total_videos: int,
        current_video_frac: float = 0.0,
    ) -> tuple[float, Optional[float], float]:
        """Return (overall_queue_fraction, eta_sec_or_None, active_fps)."""
        active_fps = (
            active_frames_analyzed / active_elapsed_sec
            if (active_frames_analyzed > 0 and active_elapsed_sec > 0.05)
            else 0.0
        )

        tot_known = self.total_known_frames
        known_count = sum(1 for v in self._frame_counts.values() if v > 0)
        all_known = (total_videos > 0) and (known_count == total_videos) and (tot_known > 0)

        if all_known:
            done_frames = min(tot_known, completed_and_failed_frames + min(current_video_frames_done, current_video_total_frames or current_video_frames_done))
            overall_frac = max(0.0, min(1.0, done_frames / float(tot_known)))
            remaining_frames = max(0, tot_known - done_frames)
            if (
                active_frames_analyzed >= self._min_frames
                and active_elapsed_sec >= self._min_active_sec
                and active_fps > 0.01
            ):
                return (overall_frac, remaining_frames / active_fps, active_fps)
            return (overall_frac, None, active_fps)

        # Fallback when some video frame counts could not be probed yet
        if tot_known > 0 and known_count > 0:
            avg_frames = tot_known / float(known_count)
            est_total_frames = int(round(avg_frames * total_videos))
            done_frames = min(est_total_frames, completed_and_failed_frames + current_video_frames_done)
            overall_frac = max(0.0, min(1.0, done_frames / max(1.0, float(est_total_frames))))
            remaining_frames = max(0, est_total_frames - done_frames)
            if (
                active_frames_analyzed >= self._min_frames
                and active_elapsed_sec >= self._min_active_sec
                and active_fps > 0.01
            ):
                return (overall_frac, remaining_frames / active_fps, active_fps)
            return (overall_frac, None, active_fps)

        # Last-resort video-count fraction with NO misleading ETA when insufficient data exists
        overall_frac = max(
            0.0,
            min(1.0, (completed_and_failed_videos + max(0.0, min(1.0, current_video_frac))) / max(1, total_videos)),
        )
        return (overall_frac, None, active_fps)
