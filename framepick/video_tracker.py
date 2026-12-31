"""Comprehensive Video Processing Tracker & Folder Status Dashboard backend.

Reuses ProcessingHistoryStore fingerprint matching (never filenames alone), protects
previously successful intact exports from being invalidated by later failed/cancelled
attempts, deduplicates multiple historical runs into unique source videos, and computes
exact non-overlapping remaining counts and ETA estimates.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from framepick.history import (
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_PENDING,
    STATUS_PROCESSING,
    HistoryRecord,
    ProcessingHistoryStore,
)

logger = logging.getLogger(__name__)

# Canonical Tracker Statuses
TRK_COMPLETED = "Completed"
TRK_PROCESSING = "Currently Processing"
TRK_PENDING = "Pending"
TRK_FAILED = "Failed"
TRK_INTERRUPTED = "Interrupted"
TRK_CANCELLED = "Cancelled"
TRK_MISSING_SOURCE = "Missing Source"
TRK_MISSING_EXPORTS = "Missing Exported Photos"
TRK_PARTIAL_EXPORTS = "Partially Exported"

ALL_TRACKER_STATUSES = (
    TRK_COMPLETED,
    TRK_PROCESSING,
    TRK_PENDING,
    TRK_FAILED,
    TRK_INTERRUPTED,
    TRK_CANCELLED,
    TRK_MISSING_SOURCE,
    TRK_MISSING_EXPORTS,
    TRK_PARTIAL_EXPORTS,
)

# Statuses considered needing processing / retry ("Remaining")
REMAINING_STATUSES = {
    TRK_PENDING,
    TRK_FAILED,
    TRK_INTERRUPTED,
    TRK_CANCELLED,
    TRK_MISSING_EXPORTS,
    TRK_PARTIAL_EXPORTS,
}


def _norm_key(path: Path | str) -> str:
    try:
        return str(Path(path).resolve()).lower()
    except Exception:
        return str(path).lower()


@dataclass
class VideoTrackerEntry:
    """One unique source video's reconciled processing status."""

    video_path: Path
    filename: str
    source_folder: str
    file_size_bytes: int
    fingerprint: str
    duration_sec: float
    frame_count: int
    status: str                     # One of ALL_TRACKER_STATUSES
    photography_mode: str
    last_processed_at: str
    processing_duration_sec: float
    best_landscape: int
    best_portrait: int
    alt_photos: int
    total_exported: int
    failure_reason: str
    output_location: str
    source_exists: bool
    exported_files: list[str] = field(default_factory=list)
    missing_export_count: int = 0
    expected_export_count: int = 0
    matched_record: Optional[HistoryRecord] = None
    run_count: int = 0

    @property
    def needs_processing(self) -> bool:
        return self.status in REMAINING_STATUSES

    @property
    def file_size_mb(self) -> float:
        return self.file_size_bytes / (1024.0 * 1024.0) if self.file_size_bytes > 0 else 0.0


@dataclass
class FolderTrackerSummary:
    """Non-overlapping summary metrics across unique selected videos."""

    total_unique: int = 0
    completed: int = 0
    currently_processing: int = 0
    never_processed: int = 0
    failed: int = 0
    interrupted: int = 0
    cancelled: int = 0
    missing_source: int = 0
    missing_or_partial_exports: int = 0
    remaining_unique: int = 0
    estimated_remaining_sec: Optional[float] = None
    entries: list[VideoTrackerEntry] = field(default_factory=list)


def _check_exports_detail(rec: HistoryRecord) -> tuple[int, int, int]:
    """Return (present_count, missing_count, expected_count)."""
    if rec.exported_files:
        expected = len(rec.exported_files)
        present = sum(1 for fp in rec.exported_files if Path(fp).is_file())
        return (present, expected - present, expected)
    tot = rec.total_photos
    if tot <= 0:
        return (0, 0, 0)
    if rec.output_folder and Path(rec.output_folder).is_dir():
        return (tot, 0, tot)
    return (0, tot, tot)


class VideoTrackerEngine:
    """Reconciles selected folders/videos or history batches into unique tracker entries."""

    def __init__(self, history_store: ProcessingHistoryStore) -> None:
        self.history = history_store

    def _historical_fps(self) -> float:
        """Compute conservative median active processing FPS from completed history runs."""
        records = self.history.list_records(status_filter=STATUS_COMPLETED)
        total_f = 0
        total_s = 0.0
        for r in records[:40]:
            if r.processing_duration_sec > 1.0 and r.total_frames > 0:
                total_f += r.total_frames
                total_s += r.processing_duration_sec
        if total_s > 0 and total_f > 0:
            return max(1.0, min(15.0, total_f / total_s))
        return 4.8  # conservative baseline matching observed i9-9880H Auto Detect speed

    def _probe_meta_light(self, vpath: Path) -> tuple[float, int]:
        """Header-only probe returning (duration_sec, frame_count); zero frame decoding."""
        if not vpath.is_file():
            return (0.0, 0)
        try:
            from framepick.video_io import probe_video

            m = probe_video(vpath)
            return (float(m.duration_sec), int(m.frame_count))
        except Exception:
            return (0.0, 0)

    def _classify_matches(
        self,
        *,
        vpath: Path,
        source_exists: bool,
        fsize: int,
        fp: str,
        matches: list[HistoryRecord],
        active_key: Optional[str],
        probe_headers: bool,
    ) -> VideoTrackerEntry:
        pkey = _norm_key(vpath)
        is_active = (active_key is not None and pkey == active_key)

        dur = 0.0
        frames = 0
        # Reuse stored duration/frames if available before probing headers
        for m in matches:
            if m.video_duration_sec > 0 and dur <= 0:
                dur = m.video_duration_sec
            if m.total_frames > 0 and frames <= 0:
                frames = m.total_frames
        if probe_headers and source_exists and (dur <= 0 or frames <= 0):
            dur, frames = self._probe_meta_light(vpath)

        # Find best completed run with intact exports (never invalidated by later failed/cancelled run!)
        completed_runs = [m for m in matches if m.status == STATUS_COMPLETED]
        intact_completed: Optional[HistoryRecord] = None
        partial_completed: Optional[tuple[HistoryRecord, int, int, int]] = None
        missing_completed: Optional[tuple[HistoryRecord, int, int, int]] = None

        for cr in completed_runs:
            present, missing, expected = _check_exports_detail(cr)
            if expected == 0 or missing == 0:
                intact_completed = cr
                break
            elif present > 0 and partial_completed is None:
                partial_completed = (cr, present, missing, expected)
            elif present == 0 and missing_completed is None:
                missing_completed = (cr, present, missing, expected)

        latest = matches[0] if matches else None
        run_count = len(matches)

        # Determine final reconciled status (strict precedence)
        if is_active:
            status = TRK_PROCESSING
            chosen = latest
            miss_cnt = exp_cnt = 0
            fail_reason = ""
        elif intact_completed is not None:
            status = TRK_COMPLETED
            chosen = intact_completed
            miss_cnt = exp_cnt = 0
            fail_reason = ""
        elif not source_exists:
            status = TRK_MISSING_SOURCE
            chosen = latest
            miss_cnt = exp_cnt = 0
            fail_reason = (latest.error_message if latest and latest.error_message else "Source file not found on disk")
        elif partial_completed is not None:
            chosen, _pres, miss_cnt, exp_cnt = partial_completed
            status = TRK_PARTIAL_EXPORTS
            fail_reason = f"{miss_cnt} of {exp_cnt} exported photograph(s) missing"
        elif missing_completed is not None:
            chosen, _pres, miss_cnt, exp_cnt = missing_completed
            status = TRK_MISSING_EXPORTS
            fail_reason = f"All {exp_cnt} exported photograph(s) missing"
        elif latest is None:
            status = TRK_PENDING
            chosen = None
            miss_cnt = exp_cnt = 0
            fail_reason = ""
        elif latest.status == STATUS_PROCESSING:
            status = TRK_INTERRUPTED
            chosen = latest
            miss_cnt = exp_cnt = 0
            fail_reason = latest.error_message or "Interrupted before completion"
        elif latest.status == STATUS_FAILED:
            status = TRK_FAILED
            chosen = latest
            miss_cnt = exp_cnt = 0
            fail_reason = latest.error_message or latest.error_category or "Failed"
        elif latest.status == STATUS_INTERRUPTED:
            status = TRK_INTERRUPTED
            chosen = latest
            miss_cnt = exp_cnt = 0
            fail_reason = latest.error_message or "Interrupted"
        elif latest.status == STATUS_CANCELLED:
            status = TRK_CANCELLED
            chosen = latest
            miss_cnt = exp_cnt = 0
            fail_reason = latest.error_message or "Cancelled by user"
        else:
            status = TRK_PENDING
            chosen = latest
            miss_cnt = exp_cnt = 0
            fail_reason = ""

        if chosen is not None:
            bl, bp = chosen.effective_best_counts
            al, ap = chosen.effective_alt_counts
            alt_total = al + ap
            tot_exp = chosen.total_photos
            mode_used = chosen.display_modes
            last_at = chosen.display_date
            proc_dur = chosen.processing_duration_sec
            out_loc = chosen.output_folder
            exp_files = list(chosen.exported_files)
        else:
            bl = bp = alt_total = tot_exp = 0
            mode_used = ""
            last_at = ""
            proc_dur = 0.0
            out_loc = ""
            exp_files = []

        return VideoTrackerEntry(
            video_path=vpath,
            filename=vpath.name,
            source_folder=str(vpath.parent),
            file_size_bytes=fsize,
            fingerprint=fp,
            duration_sec=dur,
            frame_count=frames,
            status=status,
            photography_mode=mode_used,
            last_processed_at=last_at,
            processing_duration_sec=proc_dur,
            best_landscape=bl,
            best_portrait=bp,
            alt_photos=alt_total,
            total_exported=tot_exp,
            failure_reason=fail_reason,
            output_location=out_loc,
            source_exists=source_exists,
            exported_files=exp_files,
            missing_export_count=miss_cnt,
            expected_export_count=exp_cnt,
            matched_record=chosen,
            run_count=run_count,
        )

    def _build_summary(self, entries: list[VideoTrackerEntry]) -> FolderTrackerSummary:
        summary = FolderTrackerSummary(total_unique=len(entries), entries=entries)
        rem_frames = 0
        rem_without_frames = 0
        for e in entries:
            if e.status == TRK_COMPLETED:
                summary.completed += 1
            elif e.status == TRK_PROCESSING:
                summary.currently_processing += 1
            elif e.status == TRK_PENDING:
                summary.never_processed += 1
            elif e.status == TRK_FAILED:
                summary.failed += 1
            elif e.status == TRK_INTERRUPTED:
                summary.interrupted += 1
            elif e.status == TRK_CANCELLED:
                summary.cancelled += 1
            elif e.status == TRK_MISSING_SOURCE:
                summary.missing_source += 1
            elif e.status in (TRK_MISSING_EXPORTS, TRK_PARTIAL_EXPORTS):
                summary.missing_or_partial_exports += 1

            if e.needs_processing:
                summary.remaining_unique += 1
                if e.frame_count > 0:
                    rem_frames += e.frame_count
                else:
                    rem_without_frames += 1

        if summary.remaining_unique > 0:
            fps = self._historical_fps()
            # Use average of known frames or 750 fr conservative fallback for unprobed clips
            known_rem = [e.frame_count for e in entries if e.needs_processing and e.frame_count > 0]
            avg_fr = (sum(known_rem) / len(known_rem)) if known_rem else 750.0
            est_total_fr = rem_frames + int(round(rem_without_frames * avg_fr))
            summary.estimated_remaining_sec = est_total_fr / max(0.5, fps)
        else:
            summary.estimated_remaining_sec = 0.0
        return summary

    def analyze_paths(
        self,
        paths: Iterable[str | Path],
        *,
        active_video_path: Optional[Path | str] = None,
        probe_headers: bool = False,
    ) -> FolderTrackerSummary:
        """Analyze selected video files/paths into deduplicated unique tracker entries."""
        active_key = _norm_key(active_video_path) if active_video_path else None
        seen_fps: set[tuple[int, str]] = set()
        seen_paths: set[str] = set()
        entries: list[VideoTrackerEntry] = []

        for raw in paths:
            vp = Path(raw)
            pkey = _norm_key(vp)
            if pkey in seen_paths:
                continue
            source_exists = vp.is_file()
            fsize = 0
            fp = ""
            if source_exists:
                try:
                    fsize, fp = self.history.get_fingerprint(vp)
                except Exception:
                    fsize, fp = 0, ""
            if fp and (fsize, fp) in seen_fps:
                continue

            seen_paths.add(pkey)
            if fp:
                seen_fps.add((fsize, fp))

            matches = self.history.find_matching_records(vp, fsize, fp)
            entries.append(
                self._classify_matches(
                    vpath=vp,
                    source_exists=source_exists,
                    fsize=fsize,
                    fp=fp,
                    matches=matches,
                    active_key=active_key,
                    probe_headers=probe_headers,
                )
            )
        return self._build_summary(entries)

    def analyze_from_history(
        self,
        *,
        batch_id: Optional[str] = None,
        active_video_path: Optional[Path | str] = None,
        probe_headers: bool = False,
    ) -> FolderTrackerSummary:
        """Build deduplicated unique video view across SQLite history (or one specific batch)."""
        records = self.history.list_records(batch_id=batch_id)
        active_key = _norm_key(active_video_path) if active_video_path else None

        # Group all historical runs by unique content fingerprint (or source_path fallback)
        grouped: dict[str, list[HistoryRecord]] = {}
        order: list[str] = []
        for rec in records:
            if rec.file_fingerprint:
                gkey = f"fp:{rec.file_size}:{rec.file_fingerprint}"
            else:
                gkey = f"p:{rec.source_path.lower()}"
            if gkey not in grouped:
                grouped[gkey] = []
                order.append(gkey)
            grouped[gkey].append(rec)

        entries: list[VideoTrackerEntry] = []
        for gkey in order:
            runs = sorted(grouped[gkey], key=lambda r: r.id, reverse=True)
            # Prefer a run whose source file currently exists on disk for path display
            rep = next((r for r in runs if Path(r.source_path).is_file()), runs[0])
            vp = Path(rep.source_path)
            source_exists = vp.is_file()
            entries.append(
                self._classify_matches(
                    vpath=vp,
                    source_exists=source_exists,
                    fsize=rep.file_size,
                    fp=rep.file_fingerprint,
                    matches=runs,
                    active_key=active_key,
                    probe_headers=probe_headers,
                )
            )
        return self._build_summary(entries)


def export_status_csv(entries: list[VideoTrackerEntry], dest_path: Path | str) -> Path:
    """Export Video Tracker rows to a clean local CSV status report."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "video_filename",
        "source_folder",
        "video_duration_sec",
        "file_size_mb",
        "processing_status",
        "photography_mode_used",
        "last_processing_date",
        "processing_duration_sec",
        "best_landscape_photos",
        "best_portrait_photos",
        "alternative_photos",
        "total_exported_photos",
        "run_count",
        "failure_reason",
        "output_location",
    ]
    with open(dest, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for e in entries:
            writer.writerow(
                {
                    "video_filename": e.filename,
                    "source_folder": e.source_folder,
                    "video_duration_sec": f"{e.duration_sec:.2f}",
                    "file_size_mb": f"{e.file_size_mb:.2f}",
                    "processing_status": e.status,
                    "photography_mode_used": e.photography_mode,
                    "last_processing_date": e.last_processed_at,
                    "processing_duration_sec": f"{e.processing_duration_sec:.2f}",
                    "best_landscape_photos": e.best_landscape,
                    "best_portrait_photos": e.best_portrait,
                    "alternative_photos": e.alt_photos,
                    "total_exported_photos": e.total_exported,
                    "run_count": e.run_count,
                    "failure_reason": e.failure_reason,
                    "output_location": e.output_location,
                }
            )
    return dest
