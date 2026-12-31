"""Structured failure classification, logging, and non-overwriting failed_videos.csv reports."""

from __future__ import annotations

import csv
import errno
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from framepick.drive_monitor import DriveMonitor, InsufficientDiskSpaceError, OutputDriveUnavailableError

logger = logging.getLogger(__name__)

# Canonical error categories
ERR_DRIVE_DISCONNECTED = "Drive Disconnected"
ERR_FILE_NOT_FOUND = "File Not Found"
ERR_DECODING = "Video Decoding Error"
ERR_CORRUPT_VIDEO = "Corrupt Video"
ERR_DISK_SPACE = "Insufficient Disk Space"
ERR_PERMISSION = "Permission Error"
ERR_MEMORY = "Memory Error"
ERR_UNEXPECTED = "Unexpected Application Error"

FAILED_CSV_COLUMNS = [
    "video_filename",
    "full_source_path",
    "timestamp",
    "batch_id",
    "error_category",
    "technical_error_message",
    "last_successfully_analysed_frame",
    "retry_count",
    "source_drive_availability",
    "output_drive_availability",
]


@dataclass
class FailureRecord:
    """Detailed diagnostic record for one unsuccessful video."""

    video_filename: str
    full_source_path: str
    timestamp: str
    batch_id: str
    error_category: str
    technical_error_message: str
    last_successfully_analysed_frame: int = -1
    retry_count: int = 0
    source_drive_availability: str = "Unknown"
    output_drive_availability: str = "Unknown"

    def to_csv_row(self) -> dict[str, object]:
        return {
            "video_filename": self.video_filename,
            "full_source_path": self.full_source_path,
            "timestamp": self.timestamp,
            "batch_id": self.batch_id,
            "error_category": self.error_category,
            "technical_error_message": self.technical_error_message,
            "last_successfully_analysed_frame": (
                self.last_successfully_analysed_frame if self.last_successfully_analysed_frame >= 0 else 0
            ),
            "retry_count": self.retry_count,
            "source_drive_availability": self.source_drive_availability,
            "output_drive_availability": self.output_drive_availability,
        }


def classify_error(
    exc_or_msg: BaseException | str,
    source_path: Path | str,
    output_dir: Optional[Path | str] = None,
    drive_monitor: Optional[DriveMonitor] = None,
) -> tuple[str, str, str]:
    """Classify an error into a canonical category + drive availability labels.

    Returns (error_category, source_drive_status, output_drive_status).
    """
    src = Path(source_path)
    out = Path(output_dir) if output_dir else None

    src_avail = "Unknown"
    out_avail = "Unknown"
    if drive_monitor is not None:
        s_ok, s_code = drive_monitor.check_drive(src)
        src_avail = "Available" if s_ok else f"Unavailable ({s_code})"
        if out is not None:
            o_ok, o_code = drive_monitor.check_drive(out)
            out_avail = "Available" if o_ok else f"Unavailable ({o_code})"

    msg = str(exc_or_msg)
    low = msg.lower()

    if isinstance(exc_or_msg, MemoryError) or "out of memory" in low or "memoryerror" in low or "bad allocation" in low:
        return (ERR_MEMORY, src_avail, out_avail)

    if isinstance(exc_or_msg, InsufficientDiskSpaceError) or (
        isinstance(exc_or_msg, OSError) and getattr(exc_or_msg, "errno", None) == errno.ENOSPC
    ) or "no space left" in low or "disk full" in low or "insufficient disk space" in low:
        return (ERR_DISK_SPACE, src_avail, out_avail)

    if isinstance(exc_or_msg, PermissionError) or (
        isinstance(exc_or_msg, OSError) and getattr(exc_or_msg, "errno", None) in (errno.EACCES, errno.EPERM)
    ) or "permission denied" in low or "access is denied" in low:
        return (ERR_PERMISSION, src_avail, out_avail)

    if isinstance(exc_or_msg, OutputDriveUnavailableError) or src_avail.startswith("Unavailable") or (
        out_avail.startswith("Unavailable")
    ) or "drive disconnected" in low or "wrong drive" in low or "cannot find the drive" in low:
        return (ERR_DRIVE_DISCONNECTED, src_avail, out_avail)

    if isinstance(exc_or_msg, FileNotFoundError) or "video file not found" in low or "no such file" in low:
        # Distinguish genuine missing file on an online drive from disconnected drive
        if src_avail.startswith("Unavailable"):
            return (ERR_DRIVE_DISCONNECTED, src_avail, out_avail)
        return (ERR_FILE_NOT_FOUND, src_avail, out_avail)

    if (
        "invalid data found" in low
        or "moov atom not found" in low
        or "corrupt" in low
        or "no video stream" in low
        or "video file is empty" in low
        or "invalid video dimensions" in low
    ):
        return (ERR_CORRUPT_VIDEO, src_avail, out_avail)

    if (
        "unable to open video" in low
        or "decode" in low
        or "no decodable frames" in low
        or "pyav" in low
        or "codec" in low
    ):
        return (ERR_DECODING, src_avail, out_avail)

    return (ERR_UNEXPECTED, src_avail, out_avail)


def make_failure_record(
    *,
    video_path: Path | str,
    batch_id: str,
    exc_or_msg: BaseException | str,
    last_analyzed_frame: int = -1,
    retry_count: int = 0,
    output_dir: Optional[Path | str] = None,
    drive_monitor: Optional[DriveMonitor] = None,
) -> FailureRecord:
    vp = Path(video_path)
    cat, src_st, out_st = classify_error(exc_or_msg, vp, output_dir=output_dir, drive_monitor=drive_monitor)
    return FailureRecord(
        video_filename=vp.name,
        full_source_path=str(vp),
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        batch_id=batch_id,
        error_category=cat,
        technical_error_message=str(exc_or_msg),
        last_successfully_analysed_frame=int(last_analyzed_frame),
        retry_count=max(0, int(retry_count)),
        source_drive_availability=src_st,
        output_drive_availability=out_st,
    )


def write_failed_videos_csv(
    failures: list[FailureRecord],
    reports_dir: Path,
    batch_id: str,
) -> Optional[Path]:
    """Write a non-overwriting failed_videos CSV report for a batch."""
    if not failures:
        return None
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    safe_bid = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in (batch_id or "batch"))
    base_path = reports_dir / f"failed_videos_{safe_bid}.csv"
    dest = base_path
    counter = 1
    while dest.exists():
        counter += 1
        dest = reports_dir / f"failed_videos_{safe_bid}_{counter}.csv"

    with open(dest, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FAILED_CSV_COLUMNS)
        writer.writeheader()
        for f in failures:
            writer.writerow(f.to_csv_row())
    return dest
