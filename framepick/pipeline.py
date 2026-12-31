"""Automated sequential streaming video extraction pipeline with full reliability & recovery.

Features:
  - Automatic Windows sleep prevention during active processing (allows display off; releases on pause/stop)
  - External source & output drive disconnect detection, safe auto-pause, 5s polling & auto-resume
  - Non-overlapping accurate timing (active / paused / sleep / drive wait / wall clock)
  - Frame-weighted batch progress & ETA (header-probed frame counts across all queued videos)
  - Output disk space checks & atomic non-overwriting exports
  - Partial export reconciliation on retry
  - Canonical error categorization & non-overwriting failed_videos_<batch_id>.csv reports
  - Honest final batch statuses (Completed Successfully vs Completed With Errors vs Cancelled)

Workflow: Select Folder -> Start Processing -> Automatic Export Best Photos.
100% local & offline. Source videos are strictly read-only.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from framepick.auto_classifier import LiveAutoDetector, segment_video_scenes
from framepick.config import MODE_AUTO, SUPPORTED_VIDEO_EXTS, ExtractionConfig
from framepick.deduplicator import select_distinct_frames, select_distinct_frames_by_scenes
from framepick.drive_monitor import (
    DriveMonitor,
    DriveWaitController,
    DriveWaitState,
    InsufficientDiskSpaceError,
    OutputDriveUnavailableError,
)
from framepick.error_diagnostics import (
    ERR_DRIVE_DISCONNECTED,
    FailureRecord,
    make_failure_record,
    write_failed_videos_csv,
)
from framepick.exporter import (
    export_video_results,
    reconcile_partial_exports,
    write_batch_reports,
)
from framepick.face_analyzer import FaceAnalyzer
from framepick.history import (
    BATCH_STATUS_CANCELLED,
    BATCH_STATUS_COMPLETED_ERRORS,
    BATCH_STATUS_COMPLETED_OK,
    BATCH_STATUS_PAUSED,
    BATCH_STATUS_PROCESSING,
    BATCH_STATUS_WAITING_OUTPUT,
    BATCH_STATUS_WAITING_SOURCE,
)
from framepick.models_data import (
    FrameMetrics,
    ProgressUpdate,
    SceneSegment,
    SelectedCandidate,
    VideoExtractionResult,
)
from framepick.power_manager import SleepPreventionManager, get_sleep_manager
from framepick.quality_metrics import (
    compute_background_sharpness,
    compute_dhash,
    compute_exposure_score,
    compute_global_and_central_metrics,
    compute_motion_stability,
    compute_phash,
)
from framepick.scorer import score_frames, score_frames_by_scenes
from framepick.timing import BatchETAEstimator, ProcessingTimer
from framepick.video_io import VideoReadError, iter_video_frames, probe_video

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[ProgressUpdate], None]
VideoEventCallback = Callable[[str, Path, Optional[VideoExtractionResult]], None]
# Optional downsampled live-preview callback: (rgb_uint8_small, video_name, frame_index) -> None
PreviewCallback = Callable[[np.ndarray, str, int], None]


def discover_videos(paths: list[str | Path]) -> list[Path]:
    """Expand files and folders into a sorted unique list of supported video paths."""
    found: list[Path] = []
    seen: set[str] = set()
    for p in paths:
        path = Path(p)
        if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_EXTS:
            key = str(path.resolve()).lower()
            if key not in seen:
                seen.add(key)
                found.append(path)
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_VIDEO_EXTS:
                    key = str(child.resolve()).lower()
                    if key not in seen:
                        seen.add(key)
                        found.append(child)
    return found


def _count_exported_orientations(candidates: list[SelectedCandidate]) -> tuple[int, int]:
    landscape = sum(
        1
        for c in candidates
        if c.exported_path is not None and c.exported_path != c.portrait_exported_path
    )
    portrait = sum(1 for c in candidates if c.portrait_exported_path is not None)
    return landscape, portrait


def _count_best_and_alt_orientations(
    best_candidates: list[SelectedCandidate],
    alt_candidates: list[SelectedCandidate],
) -> tuple[int, int, int, int]:
    bl, bp = _count_exported_orientations(best_candidates)
    al, ap = _count_exported_orientations(alt_candidates)
    return bl, bp, al, ap


class FramePickPipeline:
    """CPU-friendly, bounded-RAM, crash-resilient video frame analysis and export pipeline."""

    def __init__(
        self,
        config: ExtractionConfig,
        pause_event: Optional[threading.Event] = None,
        cancel_event: Optional[threading.Event] = None,
        progress_callback: Optional[ProgressCallback] = None,
        video_event_callback: Optional[VideoEventCallback] = None,
        preview_callback: Optional[PreviewCallback] = None,
        sleep_manager: Optional[SleepPreventionManager] = None,
        drive_monitor: Optional[DriveMonitor] = None,
        drive_wait_controller: Optional[DriveWaitController] = None,
        timer: Optional[ProcessingTimer] = None,
        batch_id: str = "",
        history_store=None,
        min_free_output_bytes: int = 250 * 1024 * 1024,
        retry_counts: Optional[dict[str, int]] = None,
    ) -> None:
        self.config = config
        self.pause_event = pause_event
        self.cancel_event = cancel_event
        self.progress_callback = progress_callback
        self.video_event_callback = video_event_callback
        self.preview_callback = preview_callback
        self._last_preview_mono = 0.0
        self.sleep_manager = sleep_manager or get_sleep_manager()
        self.drive_monitor = drive_monitor or DriveMonitor()
        self.drive_wait = drive_wait_controller or DriveWaitController(poll_interval_sec=5.0)
        self.timer = timer or ProcessingTimer()
        self.batch_id = batch_id
        self.history_store = history_store
        self.min_free_output_bytes = max(1, int(min_free_output_bytes))
        self.retry_counts: dict[str, int] = dict(retry_counts or {})
        self._analyzer: Optional[FaceAnalyzer] = None
        self._sleep_held_local = False

    def _acquire_sleep(self) -> None:
        if not self._sleep_held_local:
            self.sleep_manager.acquire("video_extraction")
            self._sleep_held_local = True

    def _release_sleep(self) -> None:
        if self._sleep_held_local:
            self.sleep_manager.release("video_extraction")
            self._sleep_held_local = False

    def _wait_if_paused(self, *, on_pause_state: Optional[Callable[[bool], None]] = None) -> bool:
        """Wait while user-paused (releasing sleep prevention & pausing timer); return True if cancelled."""
        if self.pause_event is not None and self.pause_event.is_set():
            self.timer.pause()
            self._release_sleep()
            if on_pause_state:
                on_pause_state(True)
            while self.pause_event.is_set():
                if self.cancel_event is not None and self.cancel_event.is_set():
                    self.timer.resume()
                    return True
                time.sleep(0.05)
            self.timer.resume()
            self._acquire_sleep()
            if on_pause_state:
                on_pause_state(False)
        return self.cancel_event is not None and self.cancel_event.is_set()

    def _emit(self, update: ProgressUpdate) -> None:
        if self.progress_callback is not None:
            try:
                self.progress_callback(update)
            except Exception:
                pass

    def _emit_video_event(
        self,
        event: str,
        video_path: Path,
        result: Optional[VideoExtractionResult] = None,
    ) -> None:
        if self.video_event_callback is not None:
            try:
                self.video_event_callback(event, video_path, result)
            except Exception:
                pass

    def _ensure_analyzer(self) -> FaceAnalyzer:
        if self._analyzer is None:
            self._analyzer = FaceAnalyzer(max_faces=self.config.max_faces)
        return self._analyzer

    def close(self) -> None:
        self._release_sleep()
        if self._analyzer is not None:
            self._analyzer.close()
            self._analyzer = None

    def _analyze_single_frame(
        self,
        frame_index: int,
        pts: Optional[int],
        timestamp_sec: float,
        bgr: np.ndarray,
        prev_thumb_gray: Optional[np.ndarray],
        prev_fg_boxes: list[tuple[int, int, int, int]],
        preview_max_width: int,
        refine_small_faces: bool,
    ) -> FrameMetrics:
        fh, fw = bgr.shape[:2]
        thumb_gray = cv2.resize(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
            (128, 72),
            interpolation=cv2.INTER_AREA,
        )
        dhash = compute_dhash(thumb_gray)
        phash = compute_phash(thumb_gray)
        glob_sharp, cent_sharp, detail_density = compute_global_and_central_metrics(bgr)
        glob_exp, _ = compute_exposure_score(bgr, None)

        faces = []
        bg_sharp = 0.0
        if self.config.mode != "Details":
            analyzer = self._ensure_analyzer()
            if analyzer.is_ready():
                faces = analyzer.analyze_frame(
                    full_bgr=bgr,
                    mode=self.config.mode,
                    preview_max_width=preview_max_width,
                    manual_roi=self.config.manual_roi,
                    refine_small_faces=refine_small_faces,
                )
            fg_boxes = [f.bbox for f in faces if f.is_foreground]
            if fg_boxes:
                bg_sharp = compute_background_sharpness(bgr, fg_boxes)
        else:
            fg_boxes = []

        motion_stab, frame_diff = compute_motion_stability(
            prev_thumb_gray=prev_thumb_gray,
            curr_thumb_gray=thumb_gray,
            prev_fg_boxes=prev_fg_boxes,
            curr_fg_boxes=fg_boxes,
            frame_width=fw,
        )

        return FrameMetrics(
            frame_index=frame_index,
            pts=pts,
            timestamp_sec=timestamp_sec,
            global_sharpness=glob_sharp,
            central_sharpness=cent_sharp,
            background_sharpness=bg_sharp,
            detail_density=detail_density,
            motion_stability_score=motion_stab,
            exposure_score=glob_exp,
            frame_diff_mean=frame_diff,
            faces=faces,
            total_faces=len(faces),
            foreground_faces=len(fg_boxes),
            dhash=dhash,
            phash=phash,
            thumb_gray=thumb_gray,
            frame_width=fw,
            frame_height=fh,
        )

    def _prune_thumbnails_bounded(self, frames: list[FrameMetrics], max_keep: int) -> None:
        if len(frames) <= max_keep:
            return
        if self.config.mode == "Details":
            order = sorted(range(len(frames)), key=lambda i: frames[i].central_sharpness, reverse=True)
        else:
            order = sorted(
                range(len(frames)),
                key=lambda i: (1 if frames[i].foreground_faces > 0 else 0, frames[i].raw_face_sharpness, frames[i].central_sharpness),
                reverse=True,
            )
        keep_set = set(order[:max_keep])
        for i, fr in enumerate(frames):
            if i not in keep_set:
                fr.thumb_gray = None

    def _wait_for_drive_helper(
        self,
        *,
        kind: str,
        target_path: Path,
        check_fn: Callable[[Path], tuple[bool, str]],
        emit_base: Callable[[str, str, str, str, str], None],
    ) -> tuple[str, Optional[Path]]:
        """Pause timer, release sleep hold while waiting for external drive, poll until ready."""
        self.timer.begin_drive_wait()
        self._release_sleep()
        status_label = BATCH_STATUS_WAITING_SOURCE if kind == "source" else BATCH_STATUS_WAITING_OUTPUT

        def on_wait(ws: DriveWaitState) -> None:
            emit_base(
                "waiting_drive",
                ws.message,
                status_label,
                ws.kind,
                ws.drive_root,
            )

        try:
            outcome, new_path = self.drive_wait.wait_for_reconnection(
                kind=kind,
                target_path=target_path,
                check_fn=check_fn,
                cancel_event=self.cancel_event,
                on_wait_update=on_wait,
            )
            return outcome, new_path
        finally:
            self.timer.resume()
            if not (self.cancel_event and self.cancel_event.is_set()):
                self._acquire_sleep()

    def process_video(
        self,
        video_path: str | Path,
        video_index: int = 1,
        total_videos: int = 1,
        prior_frames_analyzed: int = 0,
        prior_photos_selected: int = 0,
        prior_videos_completed: int = 0,
        prior_landscape_exported: int = 0,
        prior_portrait_exported: int = 0,
        prior_best_landscape: int = 0,
        prior_best_portrait: int = 0,
        prior_alt_landscape: int = 0,
        prior_alt_portrait: int = 0,
        prior_failed_videos: int = 0,
        prior_skipped_videos: int = 0,
        prior_completed_and_failed_frames: int = 0,
        eta_estimator: Optional[BatchETAEstimator] = None,
    ) -> VideoExtractionResult:
        vpath = Path(video_path)
        self.drive_monitor.register_path(vpath)
        self.drive_monitor.register_path(self.config.output_dir)

        standalone_timer = False
        if self.timer.snapshot().state == "idle":
            self.timer.start()
            standalone_timer = True
        self._acquire_sleep()

        snap_start = self.timer.snapshot()
        warnings: list[str] = []
        is_auto = self.config.mode == MODE_AUTO
        live_auto = LiveAutoDetector() if is_auto else None
        last_analyzed_frame = -1
        attempted_videos = prior_videos_completed + prior_failed_videos

        def _timing_kwargs() -> dict[str, float]:
            sn = self.timer.snapshot()
            return {
                "active_duration_sec": sn.active_duration_sec,
                "paused_duration_sec": sn.paused_duration_sec,
                "sleep_duration_sec": sn.sleep_duration_sec,
                "drive_wait_duration_sec": sn.drive_wait_duration_sec,
                "wall_duration_sec": sn.wall_duration_sec,
            }

        def _video_active_sec() -> float:
            return max(1e-3, self.timer.snapshot().active_duration_sec - snap_start.active_duration_sec)

        def _video_sleep_sec() -> float:
            return max(0.0, self.timer.snapshot().sleep_duration_sec - snap_start.sleep_duration_sec)

        def _video_wait_sec() -> float:
            return max(0.0, self.timer.snapshot().drive_wait_duration_sec - snap_start.drive_wait_duration_sec)

        def _video_paused_sec() -> float:
            return max(0.0, self.timer.snapshot().paused_duration_sec - snap_start.paused_duration_sec)

        def _auto_fields() -> dict[str, object]:
            if live_auto is None:
                return {
                    "selected_mode": self.config.mode,
                    "detected_mode": self.config.mode,
                    "primary_subjects": 0,
                    "classification_confidence": "Manual",
                    "classification_uncertain": False,
                    "current_scene_number": 1,
                }
            return {
                "selected_mode": MODE_AUTO,
                "detected_mode": live_auto.display_mode,
                "primary_subjects": live_auto.current_subjects,
                "classification_confidence": live_auto.current_confidence,
                "classification_uncertain": live_auto.current_uncertain,
                "current_scene_number": live_auto.current_scene_number,
            }

        def _emit_wait(stage: str, msg: str, bstatus: str, kind: str, root: str) -> None:
            self._emit(
                ProgressUpdate(
                    stage=stage,
                    video_index=video_index,
                    total_videos=total_videos,
                    current_video_name=vpath.name,
                    frame_in_video=max(0, last_analyzed_frame + 1),
                    total_frames_in_video=0,
                    total_frames_analyzed=prior_frames_analyzed,
                    total_photos_selected=prior_photos_selected,
                    processing_fps=0.0,
                    eta_sec=None,
                    overall_fraction=(attempted_videos / max(1, total_videos)),
                    message=msg,
                    videos_completed=prior_videos_completed,
                    total_landscape_exported=prior_landscape_exported,
                    total_portrait_exported=prior_portrait_exported,
                    best_landscape_exported=prior_best_landscape,
                    best_portrait_exported=prior_best_portrait,
                    alt_landscape_exported=prior_alt_landscape,
                    alt_portrait_exported=prior_alt_portrait,
                    failed_videos=prior_failed_videos,
                    skipped_videos=prior_skipped_videos,
                    batch_status=bstatus,
                    attempted_videos=attempted_videos,
                    queue_progress_pct=(attempted_videos / max(1, total_videos)) * 100.0,
                    success_rate_pct=(prior_videos_completed / max(1, total_videos)) * 100.0,
                    drive_wait_message=msg,
                    drive_wait_kind=kind,
                    drive_wait_root=root,
                    **_timing_kwargs(),
                    **_auto_fields(),  # type: ignore[arg-type]
                )
            )

        def _make_err_result(exc_or_msg: BaseException | str, frames_done: int, meta=None, skipped: bool = False) -> VideoExtractionResult:
            if standalone_timer:
                self.timer.finish()
                self._release_sleep()
            frec = make_failure_record(
                video_path=vpath,
                batch_id=self.batch_id,
                exc_or_msg=exc_or_msg,
                last_analyzed_frame=last_analyzed_frame,
                retry_count=self.retry_counts.get(str(vpath).lower(), 0),
                output_dir=self.config.output_dir,
                drive_monitor=self.drive_monitor,
            )
            return VideoExtractionResult(
                video_path=vpath,
                metadata=meta,
                mode=self.config.mode,
                analysis_mode=self.config.analysis_mode,
                frames_analyzed=frames_done,
                error=str(exc_or_msg),
                elapsed_sec=_video_active_sec(),
                warnings=warnings,
                selected_mode=self.config.mode,
                error_category=frec.error_category,
                last_analyzed_frame=last_analyzed_frame,
                sleep_duration_sec=_video_sleep_sec(),
                drive_wait_duration_sec=_video_wait_sec(),
                paused_duration_sec=_video_paused_sec(),
                source_drive_available=frec.source_drive_availability,
                output_drive_available=frec.output_drive_availability,
                skipped_by_user=skipped,
            )

        try:
            # Clean any orphan .tmp export artifacts left by a prior crash/power loss (never deletes valid photos)
            reconcile_partial_exports(vpath, self.config.output_dir, history_store=self.history_store)

            # Retry loop allows safe automatic restart of the interrupted video after drive reconnect
            max_drive_retries = 5
            drive_retry_attempt = 0

            while True:
                # 1. Check source drive availability BEFORE probing
                s_ok, s_code = self.drive_monitor.check_source_file(vpath)
                if not s_ok and s_code in ("drive_disconnected", "wrong_drive_mounted"):
                    outcome, new_p = self._wait_for_drive_helper(
                        kind="source",
                        target_path=vpath,
                        check_fn=self.drive_monitor.check_source_file,
                        emit_base=_emit_wait,
                    )
                    if outcome == "cancel":
                        return _make_err_result("Cancelled by user", 0)
                    if outcome == "skip":
                        return _make_err_result("Skipped by user during source drive wait", 0, skipped=True)
                    if outcome == "change_source" and new_p is not None:
                        vpath = new_p
                        self.drive_monitor.register_path(vpath)
                    continue
                if not s_ok and s_code == "file_not_found":
                    return _make_err_result(f"Video file not found: {vpath}", 0)

                # 2. Check output drive availability & space BEFORE processing
                o_ok, o_code = self.drive_monitor.check_output_dir(self.config.output_dir)
                has_space, free_b = self.drive_monitor.check_runtime_disk_space(
                    self.config.output_dir, min_free_bytes=self.min_free_output_bytes
                )
                if not o_ok or not has_space:
                    def _check_out(_p: Path) -> tuple[bool, str]:
                        ok_d, cd = self.drive_monitor.check_output_dir(self.config.output_dir)
                        if not ok_d:
                            return (False, cd)
                        sp_ok, _fb = self.drive_monitor.check_runtime_disk_space(
                            self.config.output_dir, min_free_bytes=self.min_free_output_bytes
                        )
                        if not sp_ok:
                            return (False, "insufficient_disk_space")
                        return (True, "ok")

                    outcome, new_out = self._wait_for_drive_helper(
                        kind="output",
                        target_path=self.config.output_dir,
                        check_fn=_check_out,
                        emit_base=_emit_wait,
                    )
                    if outcome == "cancel":
                        return _make_err_result("Cancelled by user", 0)
                    if outcome == "skip":
                        return _make_err_result("Skipped by user during output drive wait", 0, skipped=True)
                    if outcome == "change_source" and new_out is not None:
                        self.config.output_dir = new_out
                        self.drive_monitor.register_path(new_out)
                    continue

                self._emit(
                    ProgressUpdate(
                        stage="probing",
                        video_index=video_index,
                        total_videos=total_videos,
                        current_video_name=vpath.name,
                        frame_in_video=0,
                        total_frames_in_video=0,
                        total_frames_analyzed=prior_frames_analyzed,
                        total_photos_selected=prior_photos_selected,
                        processing_fps=0.0,
                        eta_sec=None,
                        overall_fraction=(attempted_videos / max(1, total_videos)),
                        message=f"Probing {vpath.name}...",
                        videos_completed=prior_videos_completed,
                        total_landscape_exported=prior_landscape_exported,
                        total_portrait_exported=prior_portrait_exported,
                        best_landscape_exported=prior_best_landscape,
                        best_portrait_exported=prior_best_portrait,
                        alt_landscape_exported=prior_alt_landscape,
                        alt_portrait_exported=prior_alt_portrait,
                        failed_videos=prior_failed_videos,
                        skipped_videos=prior_skipped_videos,
                        video_fraction=0.0,
                        batch_status=BATCH_STATUS_PROCESSING,
                        attempted_videos=attempted_videos,
                        queue_progress_pct=(attempted_videos / max(1, total_videos)) * 100.0,
                        success_rate_pct=(prior_videos_completed / max(1, total_videos)) * 100.0,
                        **_timing_kwargs(),
                        **_auto_fields(),  # type: ignore[arg-type]
                    )
                )

                try:
                    meta = probe_video(vpath)
                except Exception as exc:
                    # If source drive dropped mid-probe, loop to pause & wait instead of failing!
                    s_ok2, s_code2 = self.drive_monitor.check_drive(vpath)
                    if not s_ok2 and drive_retry_attempt < max_drive_retries:
                        drive_retry_attempt += 1
                        continue
                    logger.error("Cannot read %s: %s", vpath.name, exc)
                    return _make_err_result(exc, 0)

                if eta_estimator is not None:
                    eta_estimator.set_frame_count(vpath, meta.frame_count)

                is_fast = self.config.analysis_mode.lower() == "fast"
                step = max(1, int(self.config.fast_scan_stride)) if is_fast else 1
                preview_w = self.config.fast_preview_max_width if is_fast else self.config.full_preview_max_width
                est_total_to_analyze = max(1, (meta.frame_count + step - 1) // step) if meta.frame_count > 0 else 0

                frames: list[FrameMetrics] = []
                analyzed_indices: set[int] = set()
                prev_thumb: Optional[np.ndarray] = None
                prev_fg_boxes: list[tuple[int, int, int, int]] = []
                analyzed_count = 0
                last_analyzed_frame = -1
                if is_auto:
                    live_auto = LiveAutoDetector(fps=meta.fps)

                restart_for_drive = False
                try:
                    for f_idx, pts, ts, bgr in iter_video_frames(vpath, step=step, warnings_out=warnings):
                        def _on_pause_chg(paused: bool) -> None:
                            self._emit(
                                ProgressUpdate(
                                    stage="paused" if paused else "analyzing",
                                    video_index=video_index,
                                    total_videos=total_videos,
                                    current_video_name=vpath.name,
                                    frame_in_video=f_idx + 1,
                                    total_frames_in_video=meta.frame_count,
                                    total_frames_analyzed=prior_frames_analyzed + analyzed_count,
                                    total_photos_selected=prior_photos_selected,
                                    processing_fps=0.0,
                                    eta_sec=None,
                                    overall_fraction=(attempted_videos / max(1, total_videos)),
                                    message="Paused by user." if paused else f"Resumed {vpath.name}...",
                                    videos_completed=prior_videos_completed,
                                    failed_videos=prior_failed_videos,
                                    skipped_videos=prior_skipped_videos,
                                    batch_status=BATCH_STATUS_PAUSED if paused else BATCH_STATUS_PROCESSING,
                                    **_timing_kwargs(),
                                    **_auto_fields(),  # type: ignore[arg-type]
                                )
                            )

                        if self._wait_if_paused(on_pause_state=_on_pause_chg):
                            return _make_err_result("Cancelled by user", analyzed_count, meta=meta)

                        fm = self._analyze_single_frame(
                            frame_index=f_idx,
                            pts=pts,
                            timestamp_sec=ts,
                            bgr=bgr,
                            prev_thumb_gray=prev_thumb,
                            prev_fg_boxes=prev_fg_boxes,
                            preview_max_width=preview_w,
                            refine_small_faces=(not is_fast),
                        )
                        if live_auto is not None:
                            live_auto.update(fm, meta.width, meta.height, manual_roi=self.config.manual_roi)
                        prev_thumb = fm.thumb_gray
                        prev_fg_boxes = [f.bbox for f in fm.faces if f.is_foreground]
                        frames.append(fm)
                        analyzed_indices.add(f_idx)
                        analyzed_count += 1
                        last_analyzed_frame = f_idx

                        if analyzed_count % 250 == 0:
                            self._prune_thumbnails_bounded(frames, max(self.config.max_candidate_pool, 300))

                        v_active = _video_active_sec()
                        total_active = self.timer.snapshot().active_duration_sec
                        fps = analyzed_count / v_active
                        if est_total_to_analyze > 0 and analyzed_count <= est_total_to_analyze:
                            vid_frac = min(0.88, 0.88 * (analyzed_count / est_total_to_analyze))
                        else:
                            vid_frac = 0.5

                        if analyzed_count == 1 or analyzed_count % 4 == 0:
                            if self.preview_callback is not None:
                                now_prev = time.monotonic()
                                if (now_prev - self._last_preview_mono) >= 0.5:
                                    self._last_preview_mono = now_prev
                                    try:
                                        ph, pw = bgr.shape[:2]
                                        if pw > 640:
                                            sc = 640.0 / float(pw)
                                            small_bgr = cv2.resize(
                                                bgr,
                                                (640, max(1, int(round(ph * sc)))),
                                                interpolation=cv2.INTER_AREA,
                                            )
                                        else:
                                            small_bgr = bgr
                                        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
                                        self.preview_callback(small_rgb, vpath.name, f_idx)
                                    except Exception:
                                        pass
                            if eta_estimator is not None:
                                overall_frac, eta, batch_fps = eta_estimator.compute_progress_and_eta(
                                    completed_and_failed_frames=prior_completed_and_failed_frames,
                                    current_video_frames_done=min(meta.frame_count or (f_idx + 1), f_idx + 1),
                                    current_video_total_frames=meta.frame_count,
                                    active_frames_analyzed=prior_frames_analyzed + analyzed_count,
                                    active_elapsed_sec=total_active,
                                    completed_and_failed_videos=attempted_videos,
                                    total_videos=total_videos,
                                    current_video_frac=vid_frac,
                                )
                                disp_fps = batch_fps if batch_fps > 0 else fps
                            else:
                                overall_frac = ((video_index - 1) + vid_frac) / max(1, total_videos)
                                rem = max(0, est_total_to_analyze - analyzed_count)
                                eta = (rem / max(0.01, fps)) if (analyzed_count >= 15 and v_active >= 2.0) else None
                                disp_fps = fps

                            af = _auto_fields()
                            if live_auto is None:
                                af["primary_subjects"] = fm.foreground_faces
                            self._emit(
                                ProgressUpdate(
                                    stage="analyzing",
                                    video_index=video_index,
                                    total_videos=total_videos,
                                    current_video_name=vpath.name,
                                    frame_in_video=f_idx + 1,
                                    total_frames_in_video=meta.frame_count,
                                    total_frames_analyzed=prior_frames_analyzed + analyzed_count,
                                    total_photos_selected=prior_photos_selected,
                                    processing_fps=disp_fps,
                                    eta_sec=eta,
                                    overall_fraction=overall_frac,
                                    message=(
                                        f"Analyzing {vpath.name}: frame {f_idx + 1}"
                                        + (f"/{meta.frame_count}" if meta.frame_count else "")
                                        + f" ({fm.foreground_faces} fg face(s))"
                                        + (f" — {live_auto.display_mode}" if live_auto is not None else "")
                                    ),
                                    videos_completed=prior_videos_completed,
                                    total_landscape_exported=prior_landscape_exported,
                                    total_portrait_exported=prior_portrait_exported,
                                    best_landscape_exported=prior_best_landscape,
                                    best_portrait_exported=prior_best_portrait,
                                    alt_landscape_exported=prior_alt_landscape,
                                    alt_portrait_exported=prior_alt_portrait,
                                    failed_videos=prior_failed_videos,
                                    skipped_videos=prior_skipped_videos,
                                    video_fraction=vid_frac,
                                    batch_status=BATCH_STATUS_PROCESSING,
                                    attempted_videos=attempted_videos,
                                    queue_progress_pct=overall_frac * 100.0,
                                    success_rate_pct=(prior_videos_completed / max(1, total_videos)) * 100.0,
                                    **_timing_kwargs(),
                                    **af,  # type: ignore[arg-type]
                                )
                            )
                except (VideoReadError, OSError) as exc:
                    s_ok2, _s_code2 = self.drive_monitor.check_drive(vpath)
                    if not s_ok2 and drive_retry_attempt < max_drive_retries:
                        drive_retry_attempt += 1
                        restart_for_drive = True
                    else:
                        return _make_err_result(exc, analyzed_count, meta=meta)

                if restart_for_drive:
                    # Wait cleanly until source drive reconnects, then restart this video safely!
                    outcome, new_p = self._wait_for_drive_helper(
                        kind="source",
                        target_path=vpath,
                        check_fn=self.drive_monitor.check_source_file,
                        emit_base=_emit_wait,
                    )
                    if outcome == "cancel":
                        return _make_err_result("Cancelled by user", analyzed_count, meta=meta)
                    if outcome == "skip":
                        return _make_err_result("Skipped by user during source drive wait", analyzed_count, meta=meta, skipped=True)
                    if outcome == "change_source" and new_p is not None:
                        vpath = new_p
                        self.drive_monitor.register_path(vpath)
                    continue

                if not frames:
                    s_ok2, _s_code2 = self.drive_monitor.check_drive(vpath)
                    if not s_ok2 and drive_retry_attempt < max_drive_retries:
                        drive_retry_attempt += 1
                        continue
                    return _make_err_result("No decodable frames found in video.", 0, meta=meta)

                # Fast Scan Pass 2: dense local refinement
                if is_fast and step > 1:
                    score_frames(frames, self.config)
                    top_coarse = sorted(frames, key=lambda f: f.total_score, reverse=True)[: max(6, self.config.num_best * 2)]
                    rad = max(2, int(self.config.fast_scan_refine_radius))
                    ranges: list[tuple[int, int]] = []
                    for cfr in top_coarse:
                        lo = max(0, cfr.frame_index - rad)
                        hi = cfr.frame_index + rad + 1
                        if meta.frame_count > 0:
                            hi = min(meta.frame_count, hi)
                        ranges.append((lo, hi))
                    ranges.sort()
                    merged: list[tuple[int, int]] = []
                    for lo, hi in ranges:
                        if merged and lo <= merged[-1][1]:
                            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
                        else:
                            merged.append((lo, hi))

                    for lo, hi in merged:
                        if self._wait_if_paused():
                            return _make_err_result("Cancelled by user", analyzed_count, meta=meta)
                        r_prev_thumb: Optional[np.ndarray] = None
                        r_prev_boxes: list[tuple[int, int, int, int]] = []
                        for f_idx, pts, ts, bgr in iter_video_frames(vpath, step=1, start_index=lo, end_index=hi):
                            if f_idx in analyzed_indices:
                                continue
                            fm = self._analyze_single_frame(
                                frame_index=f_idx,
                                pts=pts,
                                timestamp_sec=ts,
                                bgr=bgr,
                                prev_thumb_gray=r_prev_thumb,
                                prev_fg_boxes=r_prev_boxes,
                                preview_max_width=self.config.full_preview_max_width,
                                refine_small_faces=True,
                            )
                            r_prev_thumb = fm.thumb_gray
                            r_prev_boxes = [f.bbox for f in fm.faces if f.is_foreground]
                            frames.append(fm)
                            analyzed_indices.add(f_idx)
                            analyzed_count += 1
                            last_analyzed_frame = max(last_analyzed_frame, f_idx)

                frames.sort(key=lambda f: f.frame_index)

                # Scoring & scene segmentation
                scenes: list[SceneSegment] = []
                detected_modes: list[str] = []
                overall_conf = "Manual"
                overall_uncertain = False

                if is_auto:
                    scenes = segment_video_scenes(
                        frames,
                        frame_width=meta.width,
                        frame_height=meta.height,
                        manual_roi=self.config.manual_roi,
                    )
                    score_frames_by_scenes(frames, scenes, self.config)
                    best_frames, alt_frames = select_distinct_frames_by_scenes(
                        frames=frames,
                        scenes=scenes,
                        num_best=self.config.num_best,
                        num_alternatives=self.config.num_alternatives,
                        min_time_sep_sec=self.config.min_time_sep_sec,
                    )
                    seen_dm: set[str] = set()
                    for s in scenes:
                        if s.display_mode not in seen_dm:
                            seen_dm.add(s.display_mode)
                            detected_modes.append(s.display_mode)
                    overall_uncertain = any(s.uncertain for s in scenes)
                    if all(s.confidence == "High" for s in scenes) and scenes:
                        overall_conf = "High"
                    elif any(s.confidence == "Low" for s in scenes) or not scenes:
                        overall_conf = "Low"
                    else:
                        overall_conf = "Medium"
                    for s in scenes:
                        if s.uncertain and s.uncertainty_reason:
                            warnings.append(f"Scene {s.scene_number} ({s.start_sec:.1f}s-{s.end_sec:.1f}s) uncertain: {s.uncertainty_reason}")
                else:
                    score_frames(frames, self.config)
                    best_frames, alt_frames = select_distinct_frames(
                        frames=frames,
                        num_best=self.config.num_best,
                        num_alternatives=self.config.num_alternatives,
                        min_time_sep_sec=self.config.min_time_sep_sec,
                    )
                    detected_modes = [self.config.mode]

                for fr in frames:
                    fr.thumb_gray = None

                scene_by_num = {s.scene_number: s for s in scenes}

                def _build_candidate(fr: FrameMetrics, tier: str, rank: int, seq: int) -> SelectedCandidate:
                    seg = scene_by_num.get(fr.scene_number) if is_auto else None
                    eff_mode = (
                        seg.primary_mode
                        if (seg is not None and seg.primary_mode in ("Portrait", "Couple", "Family Group", "Details"))
                        else ("Portrait" if is_auto else self.config.mode)
                    )
                    return SelectedCandidate(
                        video_path=vpath,
                        video_stem=meta.stem,
                        resolution=meta.resolution_str,
                        tier=tier,
                        rank_in_video=rank,
                        metrics=fr,
                        mode=eff_mode,
                        source_width=meta.width,
                        source_height=meta.height,
                        photo_sequence=seq,
                        selected_mode=self.config.mode,
                        detected_mode=seg.display_mode if seg is not None else self.config.mode,
                        applied_profile=seg.applied_profile if seg is not None else self.config.mode,
                        scene_number=seg.scene_number if seg is not None else 1,
                        scene_start_sec=seg.start_sec if seg is not None else 0.0,
                        scene_end_sec=seg.end_sec if seg is not None else meta.duration_sec,
                        foreground_subject_count=fr.foreground_faces,
                        classification_confidence=seg.confidence if seg is not None else "Manual",
                        classification_uncertain=seg.uncertain if seg is not None else False,
                    )

                best_cands = [_build_candidate(fr, "best", i + 1, i + 1) for i, fr in enumerate(best_frames)]
                alt_cands = [_build_candidate(fr, "alternative", i + 1, len(best_frames) + i + 1) for i, fr in enumerate(alt_frames)]

                # Export loop with safe pause/wait on output drive disconnect or insufficient disk space
                while True:
                    o_ok, o_code = self.drive_monitor.check_output_dir(self.config.output_dir)
                    has_space, _free_b = self.drive_monitor.check_runtime_disk_space(
                        self.config.output_dir, min_free_bytes=self.min_free_output_bytes
                    )
                    if not o_ok or not has_space:
                        def _chk_out2(_p: Path) -> tuple[bool, str]:
                            od, cd = self.drive_monitor.check_output_dir(self.config.output_dir)
                            if not od:
                                return (False, cd)
                            sp, _fb = self.drive_monitor.check_runtime_disk_space(
                                self.config.output_dir, min_free_bytes=self.min_free_output_bytes
                            )
                            return (True, "ok") if sp else (False, "insufficient_disk_space")

                        outcome, new_out = self._wait_for_drive_helper(
                            kind="output",
                            target_path=self.config.output_dir,
                            check_fn=_chk_out2,
                            emit_base=_emit_wait,
                        )
                        if outcome == "cancel":
                            return _make_err_result("Cancelled by user", analyzed_count, meta=meta)
                        if outcome == "skip":
                            return _make_err_result("Skipped by user during output drive wait", analyzed_count, meta=meta, skipped=True)
                        if outcome == "change_source" and new_out is not None:
                            self.config.output_dir = new_out
                            self.drive_monitor.register_path(new_out)
                        continue

                    try:
                        csv_path, html_path = export_video_results(meta, best_cands, alt_cands, self.config)
                        break
                    except (OutputDriveUnavailableError, InsufficientDiskSpaceError) as exc:
                        reconcile_partial_exports(vpath, self.config.output_dir)
                        logger.warning("Export paused for %s: %s", vpath.name, exc)
                        if drive_retry_attempt >= max_drive_retries:
                            return _make_err_result(exc, analyzed_count, meta=meta)
                        drive_retry_attempt += 1
                        continue
                    except OSError as exc:
                        reconcile_partial_exports(vpath, self.config.output_dir)
                        o_ok2, _o_code2 = self.drive_monitor.check_drive(self.config.output_dir)
                        if not o_ok2 and drive_retry_attempt < max_drive_retries:
                            drive_retry_attempt += 1
                            continue
                        return _make_err_result(exc, analyzed_count, meta=meta)

                elapsed_total = _video_active_sec()
                if standalone_timer:
                    self.timer.finish()
                    self._release_sleep()

                return VideoExtractionResult(
                    video_path=vpath,
                    metadata=meta,
                    mode=", ".join(detected_modes) if (is_auto and detected_modes) else self.config.mode,
                    analysis_mode=self.config.analysis_mode,
                    frames_analyzed=analyzed_count,
                    best_candidates=best_cands,
                    alternative_candidates=alt_cands,
                    csv_report_path=csv_path,
                    html_report_path=html_path,
                    elapsed_sec=elapsed_total,
                    processing_fps=analyzed_count / max(1e-3, elapsed_total),
                    warnings=warnings,
                    selected_mode=self.config.mode,
                    detected_modes=detected_modes,
                    scene_segments=scenes,
                    classification_confidence=overall_conf,
                    classification_uncertain=overall_uncertain,
                    last_analyzed_frame=last_analyzed_frame,
                    sleep_duration_sec=_video_sleep_sec(),
                    drive_wait_duration_sec=_video_wait_sec(),
                    paused_duration_sec=_video_paused_sec(),
                    source_drive_available="Available",
                    output_drive_available="Available",
                )
        except MemoryError as exc:
            return _make_err_result(exc, 0)
        except Exception as exc:
            logger.exception("Unexpected error processing %s: %s", vpath.name, exc)
            return _make_err_result(exc, 0)
        finally:
            if standalone_timer:
                self._release_sleep()

    def process_batch(
        self,
        video_paths: list[str | Path],
        skipped_videos: int = 0,
    ) -> list[VideoExtractionResult]:
        videos = discover_videos(video_paths)
        results: list[VideoExtractionResult] = []
        failures: list[FailureRecord] = []

        # Register source & output drives for identity checking
        for vp in videos:
            self.drive_monitor.register_path(vp)
        self.drive_monitor.register_path(self.config.output_dir)

        # Header-only probe of all queued videos for accurate frame-weighted ETA
        eta_estimator = BatchETAEstimator.from_videos(videos)

        self.timer.start()
        self._acquire_sleep()

        total_analyzed = 0
        total_selected = 0
        videos_completed = 0
        failed_videos = 0
        completed_and_failed_frames = 0
        best_land_total = 0
        best_port_total = 0
        alt_land_total = 0
        alt_port_total = 0

        try:
            for idx, vpath in enumerate(videos, start=1):
                if self._wait_if_paused():
                    for rem_path in videos[idx - 1 :]:
                        self._emit_video_event("cancelled", rem_path, None)
                    break

                self._emit_video_event("started", vpath, None)
                res = self.process_video(
                    video_path=vpath,
                    video_index=idx,
                    total_videos=len(videos),
                    prior_frames_analyzed=total_analyzed,
                    prior_photos_selected=total_selected,
                    prior_videos_completed=videos_completed,
                    prior_landscape_exported=best_land_total + alt_land_total,
                    prior_portrait_exported=best_port_total + alt_port_total,
                    prior_best_landscape=best_land_total,
                    prior_best_portrait=best_port_total,
                    prior_alt_landscape=alt_land_total,
                    prior_alt_portrait=alt_port_total,
                    prior_failed_videos=failed_videos,
                    prior_skipped_videos=skipped_videos,
                    prior_completed_and_failed_frames=completed_and_failed_frames,
                    eta_estimator=eta_estimator,
                )
                self._emit_video_event("finished", vpath, res)
                results.append(res)
                total_analyzed += res.frames_analyzed
                total_selected += len(res.best_candidates)
                bl, bp, al, ap = _count_best_and_alt_orientations(res.best_candidates, res.alternative_candidates)
                best_land_total += bl
                best_port_total += bp
                alt_land_total += al
                alt_port_total += ap

                was_cancelled_mid_video = (
                    self.cancel_event is not None
                    and self.cancel_event.is_set()
                    and res.error == "Cancelled by user"
                )
                if was_cancelled_mid_video:
                    break

                v_fc = res.metadata.frame_count if res.metadata else eta_estimator.frame_count_for(vpath)
                completed_and_failed_frames += max(v_fc, res.frames_analyzed)

                if res.ok:
                    videos_completed += 1
                elif res.skipped_by_user:
                    skipped_videos += 1
                else:
                    failed_videos += 1
                    failures.append(
                        make_failure_record(
                            video_path=vpath,
                            batch_id=self.batch_id,
                            exc_or_msg=res.error or "Unknown failure",
                            last_analyzed_frame=res.last_analyzed_frame,
                            retry_count=self.retry_counts.get(str(vpath).lower(), 0),
                            output_dir=self.config.output_dir,
                            drive_monitor=self.drive_monitor,
                        )
                    )

                attempted = videos_completed + failed_videos
                sn = self.timer.snapshot()
                overall_frac, eta, active_fps = eta_estimator.compute_progress_and_eta(
                    completed_and_failed_frames=completed_and_failed_frames,
                    current_video_frames_done=0,
                    current_video_total_frames=0,
                    active_frames_analyzed=total_analyzed,
                    active_elapsed_sec=sn.active_duration_sec,
                    completed_and_failed_videos=attempted,
                    total_videos=len(videos),
                )
                self._emit(
                    ProgressUpdate(
                        stage="exporting",
                        video_index=idx,
                        total_videos=len(videos),
                        current_video_name=vpath.name,
                        frame_in_video=res.metadata.frame_count if res.metadata else res.frames_analyzed,
                        total_frames_in_video=res.metadata.frame_count if res.metadata else res.frames_analyzed,
                        total_frames_analyzed=total_analyzed,
                        total_photos_selected=total_selected,
                        processing_fps=active_fps,
                        eta_sec=eta,
                        overall_fraction=overall_frac,
                        message=(
                            f"Finished {vpath.name} ({videos_completed}/{len(videos)} ok, {failed_videos} failed): "
                            f"{best_land_total}L / {best_port_total}P best exported."
                        ),
                        videos_completed=videos_completed,
                        total_landscape_exported=best_land_total + alt_land_total,
                        total_portrait_exported=best_port_total + alt_port_total,
                        best_landscape_exported=best_land_total,
                        best_portrait_exported=best_port_total,
                        alt_landscape_exported=alt_land_total,
                        alt_portrait_exported=alt_port_total,
                        failed_videos=failed_videos,
                        skipped_videos=skipped_videos,
                        video_fraction=1.0,
                        selected_mode=self.config.mode,
                        detected_mode=", ".join(res.detected_modes) if res.detected_modes else self.config.mode,
                        classification_confidence=res.classification_confidence,
                        classification_uncertain=res.classification_uncertain,
                        current_scene_number=len(res.scene_segments) if res.scene_segments else 1,
                        batch_status=BATCH_STATUS_PROCESSING,
                        active_duration_sec=sn.active_duration_sec,
                        paused_duration_sec=sn.paused_duration_sec,
                        sleep_duration_sec=sn.sleep_duration_sec,
                        drive_wait_duration_sec=sn.drive_wait_duration_sec,
                        wall_duration_sec=sn.wall_duration_sec,
                        attempted_videos=attempted,
                        queue_progress_pct=(attempted / max(1, len(videos))) * 100.0,
                        success_rate_pct=(videos_completed / max(1, len(videos))) * 100.0,
                    )
                )

            if any(r.ok and r.all_candidates for r in results):
                try:
                    write_batch_reports(results, self.config)
                except OSError as exc:
                    logger.warning("Could not write batch summary report: %s", exc)

            if failures:
                try:
                    write_failed_videos_csv(
                        failures,
                        Path(self.config.output_dir) / "Reports",
                        self.batch_id or "batch",
                    )
                except OSError as exc:
                    logger.warning("Could not write failed_videos CSV: %s", exc)
        finally:
            final_snap = self.timer.finish()
            self._release_sleep()

        is_cancelled = bool(self.cancel_event and self.cancel_event.is_set())
        attempted = videos_completed + failed_videos
        queue_pct = (attempted / max(1, len(videos))) * 100.0 if len(videos) else 0.0
        success_pct = (videos_completed / max(1, len(videos))) * 100.0 if len(videos) else 0.0

        if is_cancelled:
            batch_status = BATCH_STATUS_CANCELLED
            final_stage = "cancelled"
            msg = (
                f"Cancelled — {videos_completed} of {len(videos)} videos completed"
                + (f", {failed_videos} failed." if failed_videos else ".")
            )
        elif failed_videos > 0:
            batch_status = BATCH_STATUS_COMPLETED_ERRORS
            final_stage = "done"
            msg = (
                f"Completed With Errors — {videos_completed} of {len(videos)} videos "
                f"processed successfully. {failed_videos} video(s) require retry."
            )
        else:
            batch_status = BATCH_STATUS_COMPLETED_OK
            final_stage = "done"
            msg = (
                f"Completed Successfully — {videos_completed}/{len(videos)} video(s), "
                f"{total_analyzed:,} frames analysed, "
                f"{best_land_total:,} best landscape & {best_port_total:,} best portrait exported."
            )

        self._emit(
            ProgressUpdate(
                stage=final_stage,
                video_index=len(videos),
                total_videos=len(videos),
                current_video_name="",
                frame_in_video=0,
                total_frames_in_video=0,
                total_frames_analyzed=total_analyzed,
                total_photos_selected=total_selected,
                processing_fps=(total_analyzed / final_snap.active_duration_sec) if final_snap.active_duration_sec > 0.05 else 0.0,
                eta_sec=None if is_cancelled else 0.0,
                overall_fraction=(attempted / max(1, len(videos))) if is_cancelled else 1.0,
                message=msg,
                videos_completed=videos_completed,
                total_landscape_exported=best_land_total + alt_land_total,
                total_portrait_exported=best_port_total + alt_port_total,
                best_landscape_exported=best_land_total,
                best_portrait_exported=best_port_total,
                alt_landscape_exported=alt_land_total,
                alt_portrait_exported=alt_port_total,
                failed_videos=failed_videos,
                skipped_videos=skipped_videos,
                video_fraction=1.0 if not is_cancelled else 0.0,
                selected_mode=self.config.mode,
                batch_status=batch_status,
                active_duration_sec=final_snap.active_duration_sec,
                paused_duration_sec=final_snap.paused_duration_sec,
                sleep_duration_sec=final_snap.sleep_duration_sec,
                drive_wait_duration_sec=final_snap.drive_wait_duration_sec,
                wall_duration_sec=final_snap.wall_duration_sec,
                attempted_videos=attempted,
                queue_progress_pct=queue_pct if is_cancelled else 100.0,
                success_rate_pct=success_pct,
            )
        )
        return results
