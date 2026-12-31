"""Local SQLite processing history, fast content fingerprinting, and duplicate detection.

100% local and offline (Python built-in sqlite3 + hashlib). Never modifies or deletes
source video files. Preserves separate history records for intentional reprocessing.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import shutil
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, Optional

from framepick.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

DEFAULT_HISTORY_DB = PROJECT_ROOT / ".cache" / "processing_history.db"

STATUS_PENDING = "Pending"
STATUS_PROCESSING = "Processing"
STATUS_COMPLETED = "Completed"
STATUS_FAILED = "Failed"
STATUS_CANCELLED = "Cancelled"
STATUS_INTERRUPTED = "Interrupted"

# Batch-level reliability statuses (preserving legacy "Completed" compatibility)
BATCH_STATUS_COMPLETED_OK = "Completed Successfully"
BATCH_STATUS_COMPLETED_ERRORS = "Completed With Errors"
BATCH_STATUS_INTERRUPTED = "Interrupted"
BATCH_STATUS_CANCELLED = "Cancelled"
BATCH_STATUS_WAITING_SOURCE = "Waiting for Source Drive"
BATCH_STATUS_WAITING_OUTPUT = "Waiting for Output Drive"
BATCH_STATUS_PAUSED = "Paused"
BATCH_STATUS_PROCESSING = "Processing"

ALL_BATCH_STATUSES = (
    BATCH_STATUS_COMPLETED_OK,
    BATCH_STATUS_COMPLETED_ERRORS,
    BATCH_STATUS_INTERRUPTED,
    BATCH_STATUS_CANCELLED,
    BATCH_STATUS_WAITING_SOURCE,
    BATCH_STATUS_WAITING_OUTPUT,
    BATCH_STATUS_PAUSED,
    BATCH_STATUS_PROCESSING,
)

ALL_STATUSES = (
    STATUS_COMPLETED,
    STATUS_PENDING,
    STATUS_PROCESSING,
    STATUS_FAILED,
    STATUS_CANCELLED,
    STATUS_INTERRUPTED,
)

ELIGIBLE_RETRY_STATUSES = (STATUS_FAILED, STATUS_CANCELLED, STATUS_INTERRUPTED)

_FINGERPRINT_CHUNK_BYTES = 64 * 1024  # 64 KB x 3 slices (start, middle, end)


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _norm_path_key(path: str | Path) -> str:
    try:
        return str(Path(path).resolve()).lower()
    except Exception:
        return str(path).lower()


def compute_video_fingerprint(video_path: str | Path) -> tuple[int, str]:
    """Compute (file_size_bytes, fast_content_fingerprint) read-only in <1-2 ms.

    Hashes file size plus 64 KB slices from the beginning, middle, and end of the file.
    Detects identical content even after renaming or moving, without reading multi-GB files
    in full and without ever modifying source files.
    """
    p = Path(video_path)
    st = p.stat()
    size = int(st.st_size)
    h = hashlib.sha256()
    h.update(f"v1:{size}:".encode("ascii"))

    with open(p, "rb") as fh:
        if size <= _FINGERPRINT_CHUNK_BYTES * 3:
            h.update(fh.read())
        else:
            # Start slice
            fh.seek(0)
            h.update(fh.read(_FINGERPRINT_CHUNK_BYTES))
            # Middle slice
            mid_offset = max(0, (size // 2) - (_FINGERPRINT_CHUNK_BYTES // 2))
            fh.seek(mid_offset)
            h.update(fh.read(_FINGERPRINT_CHUNK_BYTES))
            # End slice
            end_offset = max(0, size - _FINGERPRINT_CHUNK_BYTES)
            fh.seek(end_offset)
            h.update(fh.read(_FINGERPRINT_CHUNK_BYTES))

    return size, f"v1:{size}:{h.hexdigest()[:32]}"


@dataclass
class HistoryRecord:
    """One persistent processing history row."""

    id: int
    run_number: int
    filename: str
    source_path: str
    file_size: int
    file_fingerprint: str
    added_at: str
    processed_at: Optional[str]
    photography_mode: str
    status: str
    landscape_count: int
    portrait_count: int
    output_folder: str
    processing_duration_sec: float
    exported_files: list[str] = field(default_factory=list)
    error_message: str = ""
    source_origin: str = "app"
    session_id: str = ""
    # Phase 10, 11 & 12 additive metadata (defaults preserve legacy rows safely)
    batch_id: str = ""
    best_landscape_count: int = 0
    best_portrait_count: int = 0
    alt_landscape_count: int = 0
    alt_portrait_count: int = 0
    detected_modes: list[str] = field(default_factory=list)
    classification_confidence: str = ""
    classification_uncertain: bool = False
    scenes: list[dict[str, object]] = field(default_factory=list)
    # Reliability & diagnostics additive fields
    error_category: str = ""
    last_analyzed_frame: int = -1
    retry_count: int = 0
    source_drive_available: str = ""
    output_drive_available: str = ""
    video_duration_sec: float = 0.0
    total_frames: int = 0
    parent_batch_id: str = ""

    @property
    def total_photos(self) -> int:
        return max(0, int(self.landscape_count)) + max(0, int(self.portrait_count))

    @property
    def effective_best_counts(self) -> tuple[int, int]:
        """Return (best_landscape, best_portrait), inferring accurately from exported_files for legacy rows."""
        if (self.best_landscape_count + self.best_portrait_count + self.alt_landscape_count + self.alt_portrait_count) > 0:
            return (max(0, int(self.best_landscape_count)), max(0, int(self.best_portrait_count)))
        if self.exported_files:
            bl = sum(1 for fp in self.exported_files if "best_photos" in fp.lower() and "landscape" in fp.lower())
            bp = sum(1 for fp in self.exported_files if "best_photos" in fp.lower() and "portrait" in fp.lower())
            if bl + bp > 0:
                return (bl, bp)
        return (max(0, int(self.landscape_count)), max(0, int(self.portrait_count)))

    @property
    def effective_alt_counts(self) -> tuple[int, int]:
        if (self.best_landscape_count + self.best_portrait_count + self.alt_landscape_count + self.alt_portrait_count) > 0:
            return (max(0, int(self.alt_landscape_count)), max(0, int(self.alt_portrait_count)))
        if self.exported_files:
            al = sum(1 for fp in self.exported_files if "alternative_frames" in fp.lower() and "landscape" in fp.lower())
            ap = sum(1 for fp in self.exported_files if "alternative_frames" in fp.lower() and "portrait" in fp.lower())
            return (al, ap)
        return (0, 0)

    @property
    def total_best_photos(self) -> int:
        bl, bp = self.effective_best_counts
        return bl + bp

    @property
    def total_alt_photos(self) -> int:
        al, ap = self.effective_alt_counts
        return al + ap

    @property
    def display_date(self) -> str:
        return self.processed_at or self.added_at or ""

    @property
    def display_batch_id(self) -> str:
        return self.batch_id if self.batch_id else "Unknown"

    @property
    def display_modes(self) -> str:
        if self.detected_modes:
            return ", ".join(self.detected_modes)
        return self.photography_mode or "Unknown"

    def check_missing_exports(self) -> tuple[bool, int, int]:
        """Verify whether previously exported photographs still exist on disk.

        Returns (has_missing, missing_count, expected_count).
        """
        if self.status != STATUS_COMPLETED:
            return (False, 0, 0)

        if self.exported_files:
            expected = len(self.exported_files)
            missing = sum(1 for fp in self.exported_files if not Path(fp).is_file())
            return (missing > 0, missing, expected)

        # Fallback when exported file paths weren't recorded: check output folder existence
        expected_total = self.total_photos
        if expected_total <= 0:
            return (False, 0, 0)
        if not self.output_folder or not Path(self.output_folder).is_dir():
            return (True, expected_total, expected_total)
        return (False, 0, expected_total)


@dataclass
class BatchRecord:
    """One persistent batch processing session record."""

    batch_id: str
    batch_date: str
    started_at: str
    finished_at: Optional[str]
    wall_duration_sec: float
    active_duration_sec: float
    paused_duration_sec: float
    total_videos_selected: int
    videos_completed: int
    failed_videos: int
    skipped_videos: int
    cancelled_videos: int
    total_frames_analyzed: int
    selected_mode: str
    detected_modes: list[str]
    best_landscape_count: int
    best_portrait_count: int
    alt_landscape_count: int
    alt_portrait_count: int
    total_photos_exported: int
    output_folder: str
    status: str
    session_id: str = ""
    # Reliability & accurate timing additive fields
    sleep_duration_sec: float = 0.0
    drive_wait_duration_sec: float = 0.0
    settings_json: str = "{}"
    interrupted_video: str = ""
    parent_batch_id: str = ""
    attempted_videos: int = 0

    @property
    def settings(self) -> dict[str, object]:
        try:
            data = json.loads(self.settings_json or "{}")
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @property
    def success_rate_pct(self) -> float:
        if self.total_videos_selected <= 0:
            return 0.0
        return (self.videos_completed / float(self.total_videos_selected)) * 100.0

    @property
    def total_best_photos(self) -> int:
        return max(0, int(self.best_landscape_count)) + max(0, int(self.best_portrait_count))

    @property
    def total_alt_photos(self) -> int:
        return max(0, int(self.alt_landscape_count)) + max(0, int(self.alt_portrait_count))

    @property
    def display_modes(self) -> str:
        if self.detected_modes:
            return ", ".join(self.detected_modes)
        return self.selected_mode or "Unknown"


@dataclass
class IncompleteBatchInfo:
    """Summary of an incomplete batch detected on launch for crash/power-loss recovery."""

    batch: BatchRecord
    completed_paths: list[str]
    failed_paths: list[str]
    remaining_paths: list[str]
    interrupted_video_path: str
    settings: dict[str, object]

    @property
    def remaining_count(self) -> int:
        return len(self.remaining_paths)


@dataclass
class DuplicateCheckItem:
    """Result of checking one selected video against queue & processing history."""

    video_path: Path
    file_size: int
    fingerprint: str
    category: str  # "new", "already_processed", "previously_failed", "in_queue"
    matched_record: Optional[HistoryRecord] = None
    match_reason: str = ""  # "content_fingerprint", "renamed_duplicate", "exact_path", "in_queue"
    is_renamed_match: bool = False
    missing_exports: bool = False
    missing_exports_count: int = 0
    expected_exports_count: int = 0


@dataclass
class BatchDuplicateAnalysis:
    """Summary of duplicate detection for a single or multi-video selection."""

    items: list[DuplicateCheckItem] = field(default_factory=list)

    @property
    def total_selected(self) -> int:
        return len(self.items)

    @property
    def already_processed(self) -> list[DuplicateCheckItem]:
        return [i for i in self.items if i.category == "already_processed"]

    @property
    def new_videos(self) -> list[DuplicateCheckItem]:
        return [i for i in self.items if i.category == "new"]

    @property
    def previously_failed(self) -> list[DuplicateCheckItem]:
        return [i for i in self.items if i.category == "previously_failed"]

    @property
    def in_queue_duplicates(self) -> list[DuplicateCheckItem]:
        return [i for i in self.items if i.category == "in_queue"]

    @property
    def missing_export_duplicates(self) -> list[DuplicateCheckItem]:
        return [i for i in self.already_processed if i.missing_exports]


class ProcessingHistoryStore:
    """Thread-safe local SQLite store for FramePick AI processing history."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_HISTORY_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = uuid.uuid4().hex
        self._lock = threading.RLock()
        # In-memory cache of (resolved_path_lower, size, mtime_ns) -> fingerprint
        self._fp_cache: dict[tuple[str, int, int], str] = {}
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    _MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
        ("batch_id", "TEXT NOT NULL DEFAULT ''"),
        ("best_landscape_count", "INTEGER NOT NULL DEFAULT 0"),
        ("best_portrait_count", "INTEGER NOT NULL DEFAULT 0"),
        ("alt_landscape_count", "INTEGER NOT NULL DEFAULT 0"),
        ("alt_portrait_count", "INTEGER NOT NULL DEFAULT 0"),
        ("detected_modes_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("classification_confidence", "TEXT NOT NULL DEFAULT ''"),
        ("classification_uncertain", "INTEGER NOT NULL DEFAULT 0"),
        ("scenes_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("error_category", "TEXT NOT NULL DEFAULT ''"),
        ("last_analyzed_frame", "INTEGER NOT NULL DEFAULT -1"),
        ("retry_count", "INTEGER NOT NULL DEFAULT 0"),
        ("source_drive_available", "TEXT NOT NULL DEFAULT ''"),
        ("output_drive_available", "TEXT NOT NULL DEFAULT ''"),
        ("video_duration_sec", "REAL NOT NULL DEFAULT 0.0"),
        ("total_frames", "INTEGER NOT NULL DEFAULT 0"),
        ("parent_batch_id", "TEXT NOT NULL DEFAULT ''"),
    )

    _BATCH_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
        ("sleep_duration_sec", "REAL NOT NULL DEFAULT 0.0"),
        ("drive_wait_duration_sec", "REAL NOT NULL DEFAULT 0.0"),
        ("settings_json", "TEXT NOT NULL DEFAULT '{}'"),
        ("interrupted_video", "TEXT NOT NULL DEFAULT ''"),
        ("parent_batch_id", "TEXT NOT NULL DEFAULT ''"),
        ("attempted_videos", "INTEGER NOT NULL DEFAULT 0"),
    )

    def _backup_before_migration(self) -> Optional[Path]:
        """Create a safe timestamped copy of an existing SQLite DB prior to schema migration."""
        if not self.db_path.is_file() or self.db_path.stat().st_size == 0:
            return None
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = self.db_path.with_name(f"{self.db_path.name}.bak_{stamp}")
        try:
            shutil.copy2(self.db_path, backup_path)
            logger.info("Created pre-migration SQLite backup: %s", backup_path)
            return backup_path
        except Exception as exc:
            logger.warning("Could not create pre-migration DB backup: %s", exc)
            return None

    def _init_db(self) -> None:
        existed = self.db_path.is_file() and self.db_path.stat().st_size > 0
        needs_migration = False
        existing_cols: set[str] = set()
        has_batch_table = False

        if existed:
            with self._lock, self._connect() as conn:
                tables = {
                    str(r["name"])
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "processing_history" in tables:
                    existing_cols = {
                        str(r["name"])
                        for r in conn.execute("PRAGMA table_info(processing_history)").fetchall()
                    }
                    missing_cols = [c for c, _ in self._MIGRATION_COLUMNS if c not in existing_cols]
                    has_batch_table = "batch_history" in tables
                    missing_b_cols: list[str] = []
                    if has_batch_table:
                        existing_b_cols = {
                            str(r["name"])
                            for r in conn.execute("PRAGMA table_info(batch_history)").fetchall()
                        }
                        missing_b_cols = [c for c, _ in self._BATCH_MIGRATION_COLUMNS if c not in existing_b_cols]
                    needs_migration = bool(missing_cols) or bool(missing_b_cols) or (not has_batch_table)

        if existed and needs_migration:
            self._backup_before_migration()

        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS processing_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_number INTEGER NOT NULL DEFAULT 1,
                    filename TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    file_size INTEGER NOT NULL DEFAULT 0,
                    file_fingerprint TEXT NOT NULL DEFAULT '',
                    added_at TEXT NOT NULL,
                    processed_at TEXT,
                    photography_mode TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'Pending',
                    landscape_count INTEGER NOT NULL DEFAULT 0,
                    portrait_count INTEGER NOT NULL DEFAULT 0,
                    output_folder TEXT NOT NULL DEFAULT '',
                    processing_duration_sec REAL NOT NULL DEFAULT 0.0,
                    exported_files_json TEXT NOT NULL DEFAULT '[]',
                    error_message TEXT NOT NULL DEFAULT '',
                    source_origin TEXT NOT NULL DEFAULT 'app',
                    session_id TEXT NOT NULL DEFAULT '',
                    batch_id TEXT NOT NULL DEFAULT '',
                    best_landscape_count INTEGER NOT NULL DEFAULT 0,
                    best_portrait_count INTEGER NOT NULL DEFAULT 0,
                    alt_landscape_count INTEGER NOT NULL DEFAULT 0,
                    alt_portrait_count INTEGER NOT NULL DEFAULT 0,
                    detected_modes_json TEXT NOT NULL DEFAULT '[]',
                    classification_confidence TEXT NOT NULL DEFAULT '',
                    classification_uncertain INTEGER NOT NULL DEFAULT 0,
                    scenes_json TEXT NOT NULL DEFAULT '[]'
                );

                CREATE TABLE IF NOT EXISTS batch_history (
                    batch_id TEXT PRIMARY KEY,
                    batch_date TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    wall_duration_sec REAL NOT NULL DEFAULT 0.0,
                    active_duration_sec REAL NOT NULL DEFAULT 0.0,
                    paused_duration_sec REAL NOT NULL DEFAULT 0.0,
                    total_videos_selected INTEGER NOT NULL DEFAULT 0,
                    videos_completed INTEGER NOT NULL DEFAULT 0,
                    failed_videos INTEGER NOT NULL DEFAULT 0,
                    skipped_videos INTEGER NOT NULL DEFAULT 0,
                    cancelled_videos INTEGER NOT NULL DEFAULT 0,
                    total_frames_analyzed INTEGER NOT NULL DEFAULT 0,
                    selected_mode TEXT NOT NULL DEFAULT '',
                    detected_modes_json TEXT NOT NULL DEFAULT '[]',
                    best_landscape_count INTEGER NOT NULL DEFAULT 0,
                    best_portrait_count INTEGER NOT NULL DEFAULT 0,
                    alt_landscape_count INTEGER NOT NULL DEFAULT 0,
                    alt_portrait_count INTEGER NOT NULL DEFAULT 0,
                    total_photos_exported INTEGER NOT NULL DEFAULT 0,
                    output_folder TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'Processing',
                    session_id TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_ph_fp_size
                    ON processing_history (file_fingerprint, file_size);
                CREATE INDEX IF NOT EXISTS idx_ph_name_size
                    ON processing_history (filename, file_size);
                CREATE INDEX IF NOT EXISTS idx_ph_source_path
                    ON processing_history (source_path);
                CREATE INDEX IF NOT EXISTS idx_ph_status
                    ON processing_history (status);
                CREATE INDEX IF NOT EXISTS idx_bh_started_at
                    ON batch_history (started_at);
                CREATE INDEX IF NOT EXISTS idx_bh_status
                    ON batch_history (status);

                CREATE TABLE IF NOT EXISTS imported_csv_reports (
                    report_key TEXT PRIMARY KEY,
                    imported_at TEXT NOT NULL
                );
                """
            )

            # Backward-compatible ALTER TABLE for pre-existing databases
            current_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(processing_history)").fetchall()
            }
            for col_name, col_def in self._MIGRATION_COLUMNS:
                if col_name not in current_cols:
                    conn.execute(f"ALTER TABLE processing_history ADD COLUMN {col_name} {col_def}")
            current_b_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(batch_history)").fetchall()
            }
            for col_name, col_def in self._BATCH_MIGRATION_COLUMNS:
                if col_name not in current_b_cols:
                    conn.execute(f"ALTER TABLE batch_history ADD COLUMN {col_name} {col_def}")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ph_batch_id ON processing_history (batch_id)")

    def get_fingerprint(self, video_path: str | Path) -> tuple[int, str]:
        """Return cached (file_size, fingerprint) for a video file."""
        p = Path(video_path)
        st = p.stat()
        key = (_norm_path_key(p), int(st.st_size), int(st.st_mtime_ns))
        with self._lock:
            cached = self._fp_cache.get(key)
        if cached is not None:
            return int(st.st_size), cached
        size, fp = compute_video_fingerprint(p)
        with self._lock:
            self._fp_cache[key] = fp
        return size, fp

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> HistoryRecord:
        keys = set(row.keys())
        raw_files = row["exported_files_json"] or "[]"
        try:
            parsed = json.loads(raw_files)
            exported_files = [str(x) for x in parsed if x] if isinstance(parsed, list) else []
        except Exception:
            exported_files = []

        raw_modes = row["detected_modes_json"] if "detected_modes_json" in keys else "[]"
        try:
            parsed_m = json.loads(raw_modes or "[]")
            detected_modes = [str(x) for x in parsed_m if x] if isinstance(parsed_m, list) else []
        except Exception:
            detected_modes = []

        raw_scenes = row["scenes_json"] if "scenes_json" in keys else "[]"
        try:
            parsed_s = json.loads(raw_scenes or "[]")
            scenes = [x for x in parsed_s if isinstance(x, dict)] if isinstance(parsed_s, list) else []
        except Exception:
            scenes = []

        return HistoryRecord(
            id=int(row["id"]),
            run_number=int(row["run_number"]),
            filename=str(row["filename"]),
            source_path=str(row["source_path"]),
            file_size=int(row["file_size"]),
            file_fingerprint=str(row["file_fingerprint"]),
            added_at=str(row["added_at"]),
            processed_at=str(row["processed_at"]) if row["processed_at"] is not None else None,
            photography_mode=str(row["photography_mode"]),
            status=str(row["status"]),
            landscape_count=int(row["landscape_count"]),
            portrait_count=int(row["portrait_count"]),
            output_folder=str(row["output_folder"]),
            processing_duration_sec=float(row["processing_duration_sec"] or 0.0),
            exported_files=exported_files,
            error_message=str(row["error_message"] or ""),
            source_origin=str(row["source_origin"] or "app"),
            session_id=str(row["session_id"] or ""),
            batch_id=str(row["batch_id"] or "") if "batch_id" in keys else "",
            best_landscape_count=int(row["best_landscape_count"] or 0) if "best_landscape_count" in keys else 0,
            best_portrait_count=int(row["best_portrait_count"] or 0) if "best_portrait_count" in keys else 0,
            alt_landscape_count=int(row["alt_landscape_count"] or 0) if "alt_landscape_count" in keys else 0,
            alt_portrait_count=int(row["alt_portrait_count"] or 0) if "alt_portrait_count" in keys else 0,
            detected_modes=detected_modes,
            classification_confidence=str(row["classification_confidence"] or "") if "classification_confidence" in keys else "",
            classification_uncertain=bool(row["classification_uncertain"]) if "classification_uncertain" in keys else False,
            scenes=scenes,
            error_category=str(row["error_category"] or "") if "error_category" in keys else "",
            last_analyzed_frame=int(row["last_analyzed_frame"]) if ("last_analyzed_frame" in keys and row["last_analyzed_frame"] is not None) else -1,
            retry_count=int(row["retry_count"] or 0) if "retry_count" in keys else 0,
            source_drive_available=str(row["source_drive_available"] or "") if "source_drive_available" in keys else "",
            output_drive_available=str(row["output_drive_available"] or "") if "output_drive_available" in keys else "",
            video_duration_sec=float(row["video_duration_sec"] or 0.0) if "video_duration_sec" in keys else 0.0,
            total_frames=int(row["total_frames"] or 0) if "total_frames" in keys else 0,
            parent_batch_id=str(row["parent_batch_id"] or "") if "parent_batch_id" in keys else "",
        )

    @staticmethod
    def _row_to_batch(row: sqlite3.Row) -> BatchRecord:
        keys = set(row.keys())
        try:
            parsed_m = json.loads(row["detected_modes_json"] or "[]")
            detected_modes = [str(x) for x in parsed_m if x] if isinstance(parsed_m, list) else []
        except Exception:
            detected_modes = []
        return BatchRecord(
            batch_id=str(row["batch_id"]),
            batch_date=str(row["batch_date"]),
            started_at=str(row["started_at"]),
            finished_at=str(row["finished_at"]) if row["finished_at"] is not None else None,
            wall_duration_sec=float(row["wall_duration_sec"] or 0.0),
            active_duration_sec=float(row["active_duration_sec"] or 0.0),
            paused_duration_sec=float(row["paused_duration_sec"] or 0.0),
            total_videos_selected=int(row["total_videos_selected"] or 0),
            videos_completed=int(row["videos_completed"] or 0),
            failed_videos=int(row["failed_videos"] or 0),
            skipped_videos=int(row["skipped_videos"] or 0),
            cancelled_videos=int(row["cancelled_videos"] or 0),
            total_frames_analyzed=int(row["total_frames_analyzed"] or 0),
            selected_mode=str(row["selected_mode"] or ""),
            detected_modes=detected_modes,
            best_landscape_count=int(row["best_landscape_count"] or 0),
            best_portrait_count=int(row["best_portrait_count"] or 0),
            alt_landscape_count=int(row["alt_landscape_count"] or 0),
            alt_portrait_count=int(row["alt_portrait_count"] or 0),
            total_photos_exported=int(row["total_photos_exported"] or 0),
            output_folder=str(row["output_folder"] or ""),
            status=str(row["status"] or ""),
            session_id=str(row["session_id"] or ""),
            sleep_duration_sec=float(row["sleep_duration_sec"] or 0.0) if "sleep_duration_sec" in keys else 0.0,
            drive_wait_duration_sec=float(row["drive_wait_duration_sec"] or 0.0) if "drive_wait_duration_sec" in keys else 0.0,
            settings_json=str(row["settings_json"] or "{}") if "settings_json" in keys else "{}",
            interrupted_video=str(row["interrupted_video"] or "") if "interrupted_video" in keys else "",
            parent_batch_id=str(row["parent_batch_id"] or "") if "parent_batch_id" in keys else "",
            attempted_videos=int(row["attempted_videos"] or 0) if "attempted_videos" in keys else 0,
        )

    def recover_interrupted_jobs(self) -> int:
        """Mark stale Processing/Pending jobs and stale Processing batches from prior sessions as Interrupted.

        Also records the interrupted video name on the batch for accurate crash-recovery display.
        Never touches Completed records.
        """
        now = _now_str()
        with self._lock, self._connect() as conn:
            stale_batches = conn.execute(
                "SELECT batch_id FROM batch_history WHERE status IN (?, ?, ?) AND session_id != ?",
                (BATCH_STATUS_PROCESSING, BATCH_STATUS_PAUSED, BATCH_STATUS_WAITING_SOURCE, self.session_id),
            ).fetchall()
            stale_batch_ids = [str(r["batch_id"]) for r in stale_batches]
            # Also handle Waiting for Output Drive
            stale_out = conn.execute(
                "SELECT batch_id FROM batch_history WHERE status = ? AND session_id != ?",
                (BATCH_STATUS_WAITING_OUTPUT, self.session_id),
            ).fetchall()
            stale_batch_ids.extend(str(r["batch_id"]) for r in stale_out)

            for bid in set(stale_batch_ids):
                iv = conn.execute(
                    "SELECT filename FROM processing_history WHERE batch_id = ? AND status = ? ORDER BY id ASC LIMIT 1",
                    (bid, STATUS_PROCESSING),
                ).fetchone()
                if iv is None:
                    iv = conn.execute(
                        "SELECT filename FROM processing_history WHERE batch_id = ? AND status = ? ORDER BY id ASC LIMIT 1",
                        (bid, STATUS_PENDING),
                    ).fetchone()
                iv_name = str(iv["filename"]) if iv else ""
                conn.execute(
                    """
                    UPDATE batch_history
                    SET status = ?,
                        finished_at = COALESCE(finished_at, ?),
                        interrupted_video = CASE WHEN interrupted_video = '' THEN ? ELSE interrupted_video END
                    WHERE batch_id = ?
                    """,
                    (BATCH_STATUS_INTERRUPTED, now, iv_name, bid),
                )

            cur = conn.execute(
                """
                UPDATE processing_history
                SET status = ?,
                    processed_at = COALESCE(processed_at, ?),
                    error_category = CASE
                        WHEN error_category = '' THEN 'Interrupted'
                        ELSE error_category
                    END,
                    error_message = CASE
                        WHEN error_message = '' THEN 'Interrupted before completion (previous session closed or power lost)'
                        ELSE error_message
                    END
                WHERE status IN (?, ?) AND session_id != ?
                """,
                (STATUS_INTERRUPTED, now, STATUS_PROCESSING, STATUS_PENDING, self.session_id),
            )
            return int(cur.rowcount)

    def list_incomplete_batches(self, limit: int = 5) -> list[IncompleteBatchInfo]:
        """Find Interrupted batches that still have uncompleted/remaining videos.

        Excludes videos that already succeeded in another intact Completed run so older
        interrupted attempts do not trigger false recovery prompts after retry batches finish.
        """
        results: list[IncompleteBatchInfo] = []
        with self._lock, self._connect() as conn:
            completed_fps: set[tuple[int, str]] = set()
            completed_paths: set[str] = set()
            for crow in conn.execute(
                "SELECT source_path, file_size, file_fingerprint, exported_files_json "
                "FROM processing_history WHERE status = ?",
                (STATUS_COMPLETED,),
            ).fetchall():
                try:
                    ef = json.loads(crow["exported_files_json"] or "[]")
                except Exception:
                    ef = []
                intact = all(Path(fp).is_file() for fp in ef) if ef else True
                if intact:
                    fp = str(crow["file_fingerprint"] or "")
                    fsize = int(crow["file_size"] or 0)
                    if fp:
                        completed_fps.add((fsize, fp))
                    completed_paths.add(str(crow["source_path"]).lower())

            batches = conn.execute(
                "SELECT * FROM batch_history WHERE status = ? ORDER BY started_at DESC LIMIT ?",
                (BATCH_STATUS_INTERRUPTED, max(1, int(limit))),
            ).fetchall()
            for brow in batches:
                batch = self._row_to_batch(brow)
                vrows = conn.execute(
                    "SELECT * FROM processing_history WHERE batch_id = ? ORDER BY id ASC",
                    (batch.batch_id,),
                ).fetchall()
                completed_paths_batch: list[str] = []
                failed_paths: list[str] = []
                remaining_paths: list[str] = []
                iv_path = ""
                for vr in vrows:
                    rec = self._row_to_record(vr)
                    fp_key = (rec.file_size, rec.file_fingerprint) if rec.file_fingerprint else None
                    resolved_elsewhere = (
                        (fp_key is not None and fp_key in completed_fps)
                        or (rec.source_path.lower() in completed_paths)
                    )
                    if rec.status == STATUS_COMPLETED or resolved_elsewhere:
                        completed_paths_batch.append(rec.source_path)
                    else:
                        remaining_paths.append(rec.source_path)
                        if rec.status == STATUS_FAILED:
                            failed_paths.append(rec.source_path)
                        if not iv_path and (rec.status == STATUS_INTERRUPTED or rec.filename == batch.interrupted_video):
                            iv_path = rec.source_path
                if remaining_paths:
                    results.append(
                        IncompleteBatchInfo(
                            batch=batch,
                            completed_paths=completed_paths_batch,
                            failed_paths=failed_paths,
                            remaining_paths=remaining_paths,
                            interrupted_video_path=iv_path,
                            settings=batch.settings,
                        )
                    )
        return results

    def get_unresolved_failed_videos(self, batch_id: Optional[str] = None) -> list[HistoryRecord]:
        """Return failed video records that do NOT have a completed intact run.

        If `batch_id` is supplied, limits lookup to that batch while still excluding videos
        that already succeeded in another intact Completed run.
        """
        with self._lock, self._connect() as conn:
            if batch_id:
                rows = conn.execute(
                    "SELECT * FROM processing_history WHERE batch_id = ? AND status = ? ORDER BY id ASC",
                    (batch_id, STATUS_FAILED),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM processing_history WHERE status = ? ORDER BY id DESC",
                    (STATUS_FAILED,),
                ).fetchall()

            completed_fps: set[tuple[int, str]] = set()
            completed_paths: set[str] = set()
            for crow in conn.execute(
                "SELECT source_path, file_size, file_fingerprint, exported_files_json, output_folder, landscape_count, portrait_count "
                "FROM processing_history WHERE status = ?",
                (STATUS_COMPLETED,),
            ).fetchall():
                try:
                    ef = json.loads(crow["exported_files_json"] or "[]")
                except Exception:
                    ef = []
                # Only treat as resolved if exports still exist (or none recorded)
                intact = True
                if ef:
                    intact = all(Path(fp).is_file() for fp in ef)
                if intact:
                    fp = str(crow["file_fingerprint"] or "")
                    fsize = int(crow["file_size"] or 0)
                    if fp:
                        completed_fps.add((fsize, fp))
                    completed_paths.add(str(crow["source_path"]).lower())

            seen_keys: set[str] = set()
            unresolved: list[HistoryRecord] = []
            for row in rows:
                rec = self._row_to_record(row)
                fp_key = (rec.file_size, rec.file_fingerprint) if rec.file_fingerprint else None
                if fp_key is not None and fp_key in completed_fps:
                    continue
                if rec.source_path.lower() in completed_paths:
                    continue
                ukey = f"fp:{rec.file_size}:{rec.file_fingerprint}" if rec.file_fingerprint else f"p:{rec.source_path.lower()}"
                if ukey in seen_keys:
                    continue
                seen_keys.add(ukey)
                unresolved.append(rec)
            return unresolved

    def create_batch_record(
        self,
        *,
        total_videos_selected: int,
        selected_mode: str,
        output_folder: str | Path,
        skipped_videos: int = 0,
        started_at: Optional[str] = None,
        batch_id: Optional[str] = None,
        settings: Optional[dict[str, object]] = None,
        parent_batch_id: str = "",
    ) -> BatchRecord:
        """Create a persistent Batch History record with a unique Batch ID."""
        now_dt = datetime.now()
        started_str = started_at or now_dt.strftime("%Y-%m-%d %H:%M:%S")
        bdate = started_str[:10]
        bid = batch_id or f"BATCH-{now_dt.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
        out_str = str(Path(output_folder)) if output_folder else ""
        settings_str = json.dumps(settings or {})

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO batch_history (
                    batch_id, batch_date, started_at, finished_at,
                    wall_duration_sec, active_duration_sec, paused_duration_sec,
                    sleep_duration_sec, drive_wait_duration_sec,
                    total_videos_selected, videos_completed, failed_videos,
                    skipped_videos, cancelled_videos, total_frames_analyzed,
                    selected_mode, detected_modes_json,
                    best_landscape_count, best_portrait_count,
                    alt_landscape_count, alt_portrait_count,
                    total_photos_exported, output_folder, status, session_id,
                    settings_json, interrupted_video, parent_batch_id, attempted_videos
                ) VALUES (?, ?, ?, NULL, 0.0, 0.0, 0.0, 0.0, 0.0, ?, 0, 0, ?, 0, 0, ?, '[]', 0, 0, 0, 0, 0, ?, ?, ?, ?, '', ?, 0)
                """,
                (
                    bid,
                    bdate,
                    started_str,
                    max(0, int(total_videos_selected)),
                    max(0, int(skipped_videos)),
                    selected_mode,
                    out_str,
                    STATUS_PROCESSING,
                    self.session_id,
                    settings_str,
                    parent_batch_id or "",
                ),
            )
            row = conn.execute("SELECT * FROM batch_history WHERE batch_id = ?", (bid,)).fetchone()
            return self._row_to_batch(row)

    def update_batch_record(
        self,
        batch_id: str,
        *,
        status: Optional[str] = None,
        finished_at: Optional[str] = None,
        wall_duration_sec: Optional[float] = None,
        active_duration_sec: Optional[float] = None,
        paused_duration_sec: Optional[float] = None,
        sleep_duration_sec: Optional[float] = None,
        drive_wait_duration_sec: Optional[float] = None,
        videos_completed: Optional[int] = None,
        failed_videos: Optional[int] = None,
        skipped_videos: Optional[int] = None,
        cancelled_videos: Optional[int] = None,
        attempted_videos: Optional[int] = None,
        interrupted_video: Optional[str] = None,
        total_frames_analyzed: Optional[int] = None,
        detected_modes: Optional[list[str]] = None,
        best_landscape_count: Optional[int] = None,
        best_portrait_count: Optional[int] = None,
        alt_landscape_count: Optional[int] = None,
        alt_portrait_count: Optional[int] = None,
        total_photos_exported: Optional[int] = None,
    ) -> Optional[BatchRecord]:
        updates: list[str] = []
        params: list[object] = []

        if status is not None:
            updates.append("status = ?")
            params.append(status)
            if finished_at is None and status in (
                STATUS_COMPLETED,
                BATCH_STATUS_COMPLETED_OK,
                BATCH_STATUS_COMPLETED_ERRORS,
                STATUS_FAILED,
                STATUS_CANCELLED,
                STATUS_INTERRUPTED,
            ):
                finished_at = _now_str()
        if finished_at is not None:
            updates.append("finished_at = ?")
            params.append(finished_at)
        if wall_duration_sec is not None:
            updates.append("wall_duration_sec = ?")
            params.append(max(0.0, float(wall_duration_sec)))
        if active_duration_sec is not None:
            updates.append("active_duration_sec = ?")
            params.append(max(0.0, float(active_duration_sec)))
        if paused_duration_sec is not None:
            updates.append("paused_duration_sec = ?")
            params.append(max(0.0, float(paused_duration_sec)))
        if sleep_duration_sec is not None:
            updates.append("sleep_duration_sec = ?")
            params.append(max(0.0, float(sleep_duration_sec)))
        if drive_wait_duration_sec is not None:
            updates.append("drive_wait_duration_sec = ?")
            params.append(max(0.0, float(drive_wait_duration_sec)))
        if attempted_videos is not None:
            updates.append("attempted_videos = ?")
            params.append(max(0, int(attempted_videos)))
        if interrupted_video is not None:
            updates.append("interrupted_video = ?")
            params.append(str(interrupted_video))
        if videos_completed is not None:
            updates.append("videos_completed = ?")
            params.append(max(0, int(videos_completed)))
        if failed_videos is not None:
            updates.append("failed_videos = ?")
            params.append(max(0, int(failed_videos)))
        if skipped_videos is not None:
            updates.append("skipped_videos = ?")
            params.append(max(0, int(skipped_videos)))
        if cancelled_videos is not None:
            updates.append("cancelled_videos = ?")
            params.append(max(0, int(cancelled_videos)))
        if total_frames_analyzed is not None:
            updates.append("total_frames_analyzed = ?")
            params.append(max(0, int(total_frames_analyzed)))
        if detected_modes is not None:
            updates.append("detected_modes_json = ?")
            params.append(json.dumps(detected_modes))
        if best_landscape_count is not None:
            updates.append("best_landscape_count = ?")
            params.append(max(0, int(best_landscape_count)))
        if best_portrait_count is not None:
            updates.append("best_portrait_count = ?")
            params.append(max(0, int(best_portrait_count)))
        if alt_landscape_count is not None:
            updates.append("alt_landscape_count = ?")
            params.append(max(0, int(alt_landscape_count)))
        if alt_portrait_count is not None:
            updates.append("alt_portrait_count = ?")
            params.append(max(0, int(alt_portrait_count)))
        if total_photos_exported is not None:
            updates.append("total_photos_exported = ?")
            params.append(max(0, int(total_photos_exported)))
        elif any(x is not None for x in (best_landscape_count, best_portrait_count, alt_landscape_count, alt_portrait_count)):
            updates.append(
                "total_photos_exported = best_landscape_count + best_portrait_count + alt_landscape_count + alt_portrait_count"
            )

        if not updates:
            return self.get_batch_record(batch_id)

        params.append(batch_id)
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE batch_history SET {', '.join(updates)} WHERE batch_id = ?", params)
            if total_photos_exported is None and any(
                x is not None for x in (best_landscape_count, best_portrait_count, alt_landscape_count, alt_portrait_count)
            ):
                conn.execute(
                    "UPDATE batch_history SET total_photos_exported = "
                    "best_landscape_count + best_portrait_count + alt_landscape_count + alt_portrait_count "
                    "WHERE batch_id = ?",
                    (batch_id,),
                )
            row = conn.execute("SELECT * FROM batch_history WHERE batch_id = ?", (batch_id,)).fetchone()
            return self._row_to_batch(row) if row else None

    def get_batch_record(self, batch_id: str) -> Optional[BatchRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM batch_history WHERE batch_id = ?", (batch_id,)).fetchone()
            return self._row_to_batch(row) if row else None

    def list_batch_records(
        self,
        status_filter: Optional[str] = None,
        search_query: str = "",
    ) -> list[BatchRecord]:
        clauses: list[str] = []
        params: list[object] = []

        if status_filter and status_filter != "All Batches":
            clauses.append("status = ?")
            params.append(status_filter)

        q = (search_query or "").strip().lower()
        if q:
            like = f"%{q}%"
            clauses.append(
                "(LOWER(batch_id) LIKE ? OR LOWER(batch_date) LIKE ? "
                "OR LOWER(selected_mode) LIKE ? OR LOWER(detected_modes_json) LIKE ? "
                "OR LOWER(status) LIKE ? OR LOWER(output_folder) LIKE ?)"
            )
            params.extend([like, like, like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM batch_history {where_sql} ORDER BY started_at DESC"

        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_batch(r) for r in rows]

    def export_batch_history_csv(
        self,
        dest_path: str | Path,
        records: Optional[list[BatchRecord]] = None,
    ) -> Path:
        rows = records if records is not None else self.list_batch_records()
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        headers = [
            "batch_id",
            "batch_date",
            "started_at",
            "finished_at",
            "wall_duration_sec",
            "active_duration_sec",
            "paused_duration_sec",
            "total_videos_selected",
            "videos_completed",
            "failed_videos",
            "skipped_videos",
            "cancelled_videos",
            "total_frames_analyzed",
            "selected_mode",
            "detected_modes",
            "best_landscape_count",
            "best_portrait_count",
            "total_best_photos",
            "alt_landscape_count",
            "alt_portrait_count",
            "total_alt_photos",
            "total_photos_exported",
            "output_folder",
            "status",
        ]
        with open(dest, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=headers)
            writer.writeheader()
            for r in rows:
                writer.writerow(
                    {
                        "batch_id": r.batch_id,
                        "batch_date": r.batch_date,
                        "started_at": r.started_at,
                        "finished_at": r.finished_at or "",
                        "wall_duration_sec": f"{r.wall_duration_sec:.2f}",
                        "active_duration_sec": f"{r.active_duration_sec:.2f}",
                        "paused_duration_sec": f"{r.paused_duration_sec:.2f}",
                        "total_videos_selected": r.total_videos_selected,
                        "videos_completed": r.videos_completed,
                        "failed_videos": r.failed_videos,
                        "skipped_videos": r.skipped_videos,
                        "cancelled_videos": r.cancelled_videos,
                        "total_frames_analyzed": r.total_frames_analyzed,
                        "selected_mode": r.selected_mode,
                        "detected_modes": ", ".join(r.detected_modes),
                        "best_landscape_count": r.best_landscape_count,
                        "best_portrait_count": r.best_portrait_count,
                        "total_best_photos": r.total_best_photos,
                        "alt_landscape_count": r.alt_landscape_count,
                        "alt_portrait_count": r.alt_portrait_count,
                        "total_alt_photos": r.total_alt_photos,
                        "total_photos_exported": r.total_photos_exported,
                        "output_folder": r.output_folder,
                        "status": r.status,
                    }
                )
        return dest

    def _next_run_number(self, conn: sqlite3.Connection, fingerprint: str, file_size: int, source_path: str) -> int:
        if fingerprint:
            row = conn.execute(
                "SELECT COALESCE(MAX(run_number), 0) AS mx FROM processing_history WHERE file_fingerprint = ? AND file_size = ?",
                (fingerprint, file_size),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT COALESCE(MAX(run_number), 0) AS mx FROM processing_history WHERE LOWER(source_path) = LOWER(?)",
                (source_path,),
            ).fetchone()
        return int(row["mx"]) + 1 if row else 1

    def create_run_record(
        self,
        video_path: str | Path,
        photography_mode: str,
        output_folder: str | Path,
        status: str = STATUS_PENDING,
        file_size: Optional[int] = None,
        file_fingerprint: Optional[str] = None,
        batch_id: str = "",
        parent_batch_id: str = "",
        retry_count: int = 0,
        video_duration_sec: float = 0.0,
        total_frames: int = 0,
    ) -> HistoryRecord:
        """Insert a brand-new history record (preserves separate records on reprocessing)."""
        p = Path(video_path)
        try:
            resolved_str = str(p.resolve())
        except Exception:
            resolved_str = str(p)

        if file_size is None or file_fingerprint is None:
            try:
                file_size, file_fingerprint = self.get_fingerprint(p)
            except Exception:
                file_size = file_size or 0
                file_fingerprint = file_fingerprint or ""

        added_at = _now_str()
        out_str = str(Path(output_folder)) if output_folder else ""

        with self._lock, self._connect() as conn:
            run_num = self._next_run_number(conn, file_fingerprint, int(file_size), resolved_str)
            cur = conn.execute(
                """
                INSERT INTO processing_history (
                    run_number, filename, source_path, file_size, file_fingerprint,
                    added_at, processed_at, photography_mode, status,
                    landscape_count, portrait_count, output_folder,
                    processing_duration_sec, exported_files_json, error_message,
                    source_origin, session_id, batch_id, parent_batch_id,
                    retry_count, video_duration_sec, total_frames
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, 0, 0, ?, 0.0, '[]', '', 'app', ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_num,
                    p.name,
                    resolved_str,
                    int(file_size),
                    file_fingerprint,
                    added_at,
                    photography_mode,
                    status,
                    out_str,
                    self.session_id,
                    batch_id,
                    parent_batch_id or "",
                    max(0, int(retry_count)),
                    max(0.0, float(video_duration_sec)),
                    max(0, int(total_frames)),
                ),
            )
            row = conn.execute(
                "SELECT * FROM processing_history WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return self._row_to_record(row)

    def update_run_record(
        self,
        record_id: int,
        *,
        status: Optional[str] = None,
        processed_at: Optional[str] = None,
        landscape_count: Optional[int] = None,
        portrait_count: Optional[int] = None,
        best_landscape_count: Optional[int] = None,
        best_portrait_count: Optional[int] = None,
        alt_landscape_count: Optional[int] = None,
        alt_portrait_count: Optional[int] = None,
        processing_duration_sec: Optional[float] = None,
        output_folder: Optional[str | Path] = None,
        exported_files: Optional[list[str]] = None,
        error_message: Optional[str] = None,
        detected_modes: Optional[list[str]] = None,
        classification_confidence: Optional[str] = None,
        classification_uncertain: Optional[bool] = None,
        scenes: Optional[list[dict[str, object]]] = None,
        error_category: Optional[str] = None,
        last_analyzed_frame: Optional[int] = None,
        retry_count: Optional[int] = None,
        source_drive_available: Optional[str] = None,
        output_drive_available: Optional[str] = None,
        video_duration_sec: Optional[float] = None,
        total_frames: Optional[int] = None,
    ) -> Optional[HistoryRecord]:
        """Update an existing processing run record in place."""
        updates: list[str] = []
        params: list[object] = []

        if status is not None:
            updates.append("status = ?")
            params.append(status)
            if processed_at is None and status in (
                STATUS_COMPLETED,
                STATUS_FAILED,
                STATUS_CANCELLED,
                STATUS_INTERRUPTED,
            ):
                processed_at = _now_str()
        if processed_at is not None:
            updates.append("processed_at = ?")
            params.append(processed_at)
        if landscape_count is not None:
            updates.append("landscape_count = ?")
            params.append(max(0, int(landscape_count)))
        if portrait_count is not None:
            updates.append("portrait_count = ?")
            params.append(max(0, int(portrait_count)))
        if best_landscape_count is not None:
            updates.append("best_landscape_count = ?")
            params.append(max(0, int(best_landscape_count)))
        if best_portrait_count is not None:
            updates.append("best_portrait_count = ?")
            params.append(max(0, int(best_portrait_count)))
        if alt_landscape_count is not None:
            updates.append("alt_landscape_count = ?")
            params.append(max(0, int(alt_landscape_count)))
        if alt_portrait_count is not None:
            updates.append("alt_portrait_count = ?")
            params.append(max(0, int(alt_portrait_count)))
        if processing_duration_sec is not None:
            updates.append("processing_duration_sec = ?")
            params.append(max(0.0, float(processing_duration_sec)))
        if output_folder is not None:
            updates.append("output_folder = ?")
            params.append(str(output_folder))
        if exported_files is not None:
            updates.append("exported_files_json = ?")
            params.append(json.dumps(exported_files))
        if error_message is not None:
            updates.append("error_message = ?")
            params.append(error_message)
        if detected_modes is not None:
            updates.append("detected_modes_json = ?")
            params.append(json.dumps(detected_modes))
        if classification_confidence is not None:
            updates.append("classification_confidence = ?")
            params.append(classification_confidence)
        if classification_uncertain is not None:
            updates.append("classification_uncertain = ?")
            params.append(1 if classification_uncertain else 0)
        if scenes is not None:
            updates.append("scenes_json = ?")
            params.append(json.dumps(scenes))
        if error_category is not None:
            updates.append("error_category = ?")
            params.append(str(error_category))
        if last_analyzed_frame is not None:
            updates.append("last_analyzed_frame = ?")
            params.append(int(last_analyzed_frame))
        if retry_count is not None:
            updates.append("retry_count = ?")
            params.append(max(0, int(retry_count)))
        if source_drive_available is not None:
            updates.append("source_drive_available = ?")
            params.append(str(source_drive_available))
        if output_drive_available is not None:
            updates.append("output_drive_available = ?")
            params.append(str(output_drive_available))
        if video_duration_sec is not None:
            updates.append("video_duration_sec = ?")
            params.append(max(0.0, float(video_duration_sec)))
        if total_frames is not None:
            updates.append("total_frames = ?")
            params.append(max(0, int(total_frames)))

        if not updates:
            return self.get_record(record_id)

        params.append(int(record_id))
        with self._lock, self._connect() as conn:
            conn.execute(
                f"UPDATE processing_history SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            row = conn.execute(
                "SELECT * FROM processing_history WHERE id = ?",
                (int(record_id),),
            ).fetchone()
            return self._row_to_record(row) if row else None

    def get_record(self, record_id: int) -> Optional[HistoryRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM processing_history WHERE id = ?",
                (int(record_id),),
            ).fetchone()
            return self._row_to_record(row) if row else None

    def list_records(
        self,
        status_filter: Optional[str] = None,
        search_query: str = "",
        batch_id: Optional[str] = None,
    ) -> list[HistoryRecord]:
        """Return history records newest-first, optionally filtered by status, batch, and search text."""
        clauses: list[str] = []
        params: list[object] = []

        if status_filter and status_filter != "All Videos":
            clauses.append("status = ?")
            params.append(status_filter)

        if batch_id:
            clauses.append("batch_id = ?")
            params.append(batch_id)

        q = (search_query or "").strip().lower()
        if q:
            like = f"%{q}%"
            clauses.append(
                "(LOWER(filename) LIKE ? OR LOWER(source_path) LIKE ? "
                "OR LOWER(photography_mode) LIKE ? OR LOWER(detected_modes_json) LIKE ? "
                "OR LOWER(status) LIKE ? OR LOWER(output_folder) LIKE ? "
                "OR LOWER(batch_id) LIKE ?)"
            )
            params.extend([like, like, like, like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM processing_history {where_sql} ORDER BY id DESC"

        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_record(r) for r in rows]

    def find_matching_records(
        self,
        video_path: str | Path,
        file_size: int,
        fingerprint: str,
    ) -> list[HistoryRecord]:
        """Find reliable history matches using content fingerprint + size (never filename alone)."""
        p = Path(video_path)
        try:
            resolved_str = str(p.resolve())
        except Exception:
            resolved_str = str(p)

        with self._lock, self._connect() as conn:
            # 1. Primary: exact fast content fingerprint + file size (detects renamed & moved duplicates)
            if fingerprint:
                rows = conn.execute(
                    """
                    SELECT * FROM processing_history
                    WHERE file_fingerprint = ? AND file_size = ?
                    ORDER BY id DESC
                    """,
                    (fingerprint, int(file_size)),
                ).fetchall()
                if rows:
                    return [self._row_to_record(r) for r in rows]

            # 2. Fallback for legacy CSV-imported rows whose source file was unavailable at import time:
            #    match ONLY by exact full source path (never filename alone!) + compatible size.
            rows = conn.execute(
                """
                SELECT * FROM processing_history
                WHERE file_fingerprint = ''
                  AND LOWER(source_path) = LOWER(?)
                  AND (file_size = 0 OR file_size = ?)
                ORDER BY id DESC
                """,
                (resolved_str, int(file_size)),
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def analyze_selection(
        self,
        selected_paths: Iterable[str | Path],
        current_queue_paths: Iterable[str | Path] = (),
    ) -> BatchDuplicateAnalysis:
        """Classify each selected video against the current queue and persistent history.

        - Detects duplicates already in the current queue (by path OR content fingerprint).
        - Detects renamed duplicates within the same batch selection.
        - Matches previously completed videos reliably by content fingerprint + size (never solely filename).
        - Marks previously failed/cancelled/interrupted videos as eligible for processing.
        - Checks whether previously exported photographs are missing on disk.
        """
        queue_path_keys: set[str] = set()
        queue_fp_keys: set[tuple[int, str]] = set()

        for qp in current_queue_paths:
            qpath = Path(qp)
            queue_path_keys.add(_norm_path_key(qpath))
            try:
                qsize, qfp = self.get_fingerprint(qpath)
                queue_fp_keys.add((qsize, qfp))
            except Exception:
                pass

        seen_batch_paths: set[str] = set()
        seen_batch_fps: set[tuple[int, str]] = set()
        analysis = BatchDuplicateAnalysis()

        for raw in selected_paths:
            vpath = Path(raw)
            if not vpath.is_file():
                continue

            pkey = _norm_path_key(vpath)
            try:
                fsize, fp = self.get_fingerprint(vpath)
            except Exception as exc:
                logger.warning("Could not fingerprint %s: %s", vpath, exc)
                fsize, fp = 0, ""

            fp_key = (fsize, fp) if fp else None

            # Check duplicate already in current queue or earlier in the same selection
            if pkey in queue_path_keys or (fp_key is not None and fp_key in queue_fp_keys):
                analysis.items.append(
                    DuplicateCheckItem(
                        video_path=vpath,
                        file_size=fsize,
                        fingerprint=fp,
                        category="in_queue",
                        match_reason="in_queue",
                    )
                )
                continue

            if pkey in seen_batch_paths or (fp_key is not None and fp_key in seen_batch_fps):
                analysis.items.append(
                    DuplicateCheckItem(
                        video_path=vpath,
                        file_size=fsize,
                        fingerprint=fp,
                        category="in_queue",
                        match_reason="duplicate_in_selection",
                    )
                )
                continue

            seen_batch_paths.add(pkey)
            if fp_key is not None:
                seen_batch_fps.add(fp_key)

            matches = self.find_matching_records(vpath, fsize, fp)
            completed = [m for m in matches if m.status == STATUS_COMPLETED]
            if completed:
                latest = completed[0]
                is_renamed = latest.filename.lower() != vpath.name.lower()
                reason = "renamed_duplicate" if is_renamed else (
                    "content_fingerprint" if latest.file_fingerprint else "exact_path"
                )
                has_missing, missing_cnt, expected_cnt = latest.check_missing_exports()
                analysis.items.append(
                    DuplicateCheckItem(
                        video_path=vpath,
                        file_size=fsize,
                        fingerprint=fp,
                        category="already_processed",
                        matched_record=latest,
                        match_reason=reason,
                        is_renamed_match=is_renamed,
                        missing_exports=has_missing,
                        missing_exports_count=missing_cnt,
                        expected_exports_count=expected_cnt,
                    )
                )
                continue

            failed_like = [m for m in matches if m.status in ELIGIBLE_RETRY_STATUSES]
            if failed_like:
                latest_fail = failed_like[0]
                analysis.items.append(
                    DuplicateCheckItem(
                        video_path=vpath,
                        file_size=fsize,
                        fingerprint=fp,
                        category="previously_failed",
                        matched_record=latest_fail,
                        match_reason="content_fingerprint" if latest_fail.file_fingerprint else "exact_path",
                    )
                )
                continue

            analysis.items.append(
                DuplicateCheckItem(
                    video_path=vpath,
                    file_size=fsize,
                    fingerprint=fp,
                    category="new",
                )
            )

        return analysis

    def import_existing_csv_reports(self, search_dirs: Iterable[str | Path]) -> int:
        """Import reliable historical records from existing FramePick CSV reports.

        Idempotent: each report file signature (path + size + mtime) is imported only once.
        """
        csv_files: list[Path] = []
        seen_csv: set[str] = set()

        for base in search_dirs:
            bpath = Path(base)
            if not bpath.exists():
                continue
            reports_dir = bpath / "Reports" if (bpath / "Reports").is_dir() else bpath
            for candidate in sorted(reports_dir.glob("*_report.csv")):
                if candidate.name.lower() == "selected_export_report.csv":
                    continue
                ckey = _norm_path_key(candidate)
                if ckey not in seen_csv:
                    seen_csv.add(ckey)
                    csv_files.append(candidate)

        imported_count = 0
        for csv_path in csv_files:
            try:
                st = csv_path.stat()
                report_key = f"{_norm_path_key(csv_path)}|{st.st_size}|{st.st_mtime_ns}"
            except Exception:
                continue

            with self._lock, self._connect() as conn:
                already = conn.execute(
                    "SELECT 1 FROM imported_csv_reports WHERE report_key = ?",
                    (report_key,),
                ).fetchone()
                if already:
                    continue

            grouped: dict[str, dict[str, object]] = {}
            try:
                with open(csv_path, encoding="utf-8", newline="") as fh:
                    reader = csv.DictReader(fh)
                    if not reader.fieldnames or "source_file" not in reader.fieldnames:
                        continue
                    for row in reader:
                        src_file = (row.get("source_file") or "").strip()
                        src_name = (row.get("source_video_name") or "").strip()
                        if not src_file and not src_name:
                            continue
                        gkey = src_file.lower() if src_file else src_name.lower()
                        entry = grouped.setdefault(
                            gkey,
                            {
                                "source_path": src_file or src_name,
                                "filename": src_name or Path(src_file).name,
                                "mode": (row.get("mode") or "Portrait").strip() or "Portrait",
                                "landscape_paths": set(),
                                "portrait_paths": set(),
                            },
                        )
                        exp_path = (row.get("exported_path") or "").strip()
                        orient = (row.get("orientation") or "").strip().lower()
                        if exp_path:
                            if orient.startswith("p"):
                                entry["portrait_paths"].add(exp_path)  # type: ignore[union-attr]
                            else:
                                entry["landscape_paths"].add(exp_path)  # type: ignore[union-attr]
            except Exception as exc:
                logger.warning("Skipping unreadable CSV report %s: %s", csv_path, exc)
                continue

            if not grouped:
                continue

            inferred_output = str(csv_path.parent.parent if csv_path.parent.name.lower() == "reports" else csv_path.parent)
            report_ts = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")

            with self._lock, self._connect() as conn:
                for entry in grouped.values():
                    src_path_str = str(entry["source_path"])
                    filename = str(entry["filename"])
                    mode = str(entry["mode"])
                    land_paths = sorted(entry["landscape_paths"])  # type: ignore[arg-type]
                    port_paths = sorted(entry["portrait_paths"])  # type: ignore[arg-type]
                    all_exp = land_paths + port_paths

                    if not all_exp:
                        continue

                    # Compute real file size & fingerprint if original video still exists on disk
                    fsize = 0
                    fp = ""
                    src_p = Path(src_path_str)
                    if src_p.is_file():
                        try:
                            fsize, fp = self.get_fingerprint(src_p)
                            src_path_str = str(src_p.resolve())
                        except Exception:
                            pass

                    # Avoid duplicating an already recorded completed run for the exact same video & output
                    if fp:
                        dup = conn.execute(
                            """
                            SELECT 1 FROM processing_history
                            WHERE file_fingerprint = ? AND file_size = ?
                              AND status = ? AND LOWER(output_folder) = LOWER(?)
                            LIMIT 1
                            """,
                            (fp, fsize, STATUS_COMPLETED, inferred_output),
                        ).fetchone()
                    else:
                        dup = conn.execute(
                            """
                            SELECT 1 FROM processing_history
                            WHERE LOWER(source_path) = LOWER(?)
                              AND status = ? AND LOWER(output_folder) = LOWER(?)
                            LIMIT 1
                            """,
                            (src_path_str, STATUS_COMPLETED, inferred_output),
                        ).fetchone()

                    if dup:
                        continue

                    run_num = self._next_run_number(conn, fp, fsize, src_path_str)
                    conn.execute(
                        """
                        INSERT INTO processing_history (
                            run_number, filename, source_path, file_size, file_fingerprint,
                            added_at, processed_at, photography_mode, status,
                            landscape_count, portrait_count, output_folder,
                            processing_duration_sec, exported_files_json, error_message,
                            source_origin, session_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, ?, '', 'csv_import', '')
                        """,
                        (
                            run_num,
                            filename,
                            src_path_str,
                            fsize,
                            fp,
                            report_ts,
                            report_ts,
                            mode,
                            STATUS_COMPLETED,
                            len(land_paths),
                            len(port_paths),
                            inferred_output,
                            json.dumps(all_exp),
                        ),
                    )
                    imported_count += 1

                conn.execute(
                    "INSERT OR REPLACE INTO imported_csv_reports (report_key, imported_at) VALUES (?, ?)",
                    (report_key, _now_str()),
                )

        return imported_count

    def export_history_csv(
        self,
        dest_path: str | Path,
        records: Optional[list[HistoryRecord]] = None,
    ) -> Path:
        """Export processing history records to a local CSV file."""
        rows = records if records is not None else self.list_records()
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        headers = [
            "id",
            "run_number",
            "filename",
            "source_path",
            "file_size_bytes",
            "file_fingerprint",
            "added_at",
            "processed_at",
            "photography_mode",
            "status",
            "landscape_photos_exported",
            "portrait_photos_exported",
            "total_photographs",
            "processing_duration_sec",
            "output_folder",
            "error_message",
            "source_origin",
        ]
        with open(dest, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=headers)
            writer.writeheader()
            for r in rows:
                writer.writerow(
                    {
                        "id": r.id,
                        "run_number": r.run_number,
                        "filename": r.filename,
                        "source_path": r.source_path,
                        "file_size_bytes": r.file_size,
                        "file_fingerprint": r.file_fingerprint,
                        "added_at": r.added_at,
                        "processed_at": r.processed_at or "",
                        "photography_mode": r.photography_mode,
                        "status": r.status,
                        "landscape_photos_exported": r.landscape_count,
                        "portrait_photos_exported": r.portrait_count,
                        "total_photographs": r.total_photos,
                        "processing_duration_sec": f"{r.processing_duration_sec:.2f}",
                        "output_folder": r.output_folder,
                        "error_message": r.error_message,
                        "source_origin": r.source_origin,
                    }
                )
        return dest
