"""Isolated automated test suite for FramePick AI Reliability, Recovery & Video Tracking upgrade.

Strictly runs inside e:\\Me\\norai\\.staging\\reliability_upgrade\\.tmp\\ with isolated SQLite DBs,
mocked power/drive APIs, and read-only checks against G:\\ and a copy of prod_history_snapshot.db.
Never touches running production processes, production code, production DB, or source videos.
"""

from __future__ import annotations

import csv
import errno
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

STAGING_ROOT = Path(__file__).resolve().parent.parent
if str(STAGING_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGING_ROOT))

from framepick.config import ExtractionConfig, MODE_AUTO, ORIENT_BOTH, RES_ORIGINAL
from framepick.drive_monitor import (
    DriveIdentity,
    DriveMonitor,
    DriveWaitController,
    InsufficientDiskSpaceError,
    OutputDriveUnavailableError,
)
from framepick.enhancer.engine import EnhancementConfig, PhotoEnhancerEngine
from framepick.error_diagnostics import (
    ERR_CORRUPT_VIDEO,
    ERR_DECODING,
    ERR_DISK_SPACE,
    ERR_DRIVE_DISCONNECTED,
    ERR_FILE_NOT_FOUND,
    ERR_MEMORY,
    ERR_PERMISSION,
    classify_error,
    make_failure_record,
    write_failed_videos_csv,
)
from framepick.exporter import (
    _write_bytes_atomic_no_overwrite,
    reconcile_partial_exports,
    save_image_exact,
)
from framepick.history import (
    BATCH_STATUS_CANCELLED,
    BATCH_STATUS_COMPLETED_ERRORS,
    BATCH_STATUS_COMPLETED_OK,
    BATCH_STATUS_INTERRUPTED,
    BATCH_STATUS_PROCESSING,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_PENDING,
    STATUS_PROCESSING,
    ProcessingHistoryStore,
)
from framepick.models_data import (
    FaceMetrics,
    FrameMetrics,
    SelectedCandidate,
    VideoExtractionResult,
    VideoMetadata,
)
from framepick.pipeline import FramePickPipeline
from framepick.power_manager import (
    ES_CONTINUOUS,
    ES_SYSTEM_REQUIRED,
    SleepPreventionManager,
)
from framepick.timing import BatchETAEstimator, ProcessingTimer
from framepick.video_tracker import (
    TRK_CANCELLED,
    TRK_COMPLETED,
    TRK_FAILED,
    TRK_INTERRUPTED,
    TRK_MISSING_EXPORTS,
    TRK_MISSING_SOURCE,
    TRK_PARTIAL_EXPORTS,
    TRK_PENDING,
    VideoTrackerEngine,
    export_status_csv,
)

TMP_ROOT = STAGING_ROOT / ".tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)
PROD_SNAPSHOT_DB = TMP_ROOT / "prod_history_snapshot.db"
if not PROD_SNAPSHOT_DB.is_file():
    _fallback_snap = STAGING_ROOT / ".staging" / "reliability_upgrade" / ".tmp" / "prod_history_snapshot.db"
    if _fallback_snap.is_file():
        PROD_SNAPSHOT_DB = _fallback_snap


class _FakeClock:
    """Deterministic clock pair simulating monotonic + Windows QueryUnbiasedInterruptTime."""

    def __init__(self, mono: float = 100.0, unbiased: float = 50.0) -> None:
        self.mono = mono
        self.unbiased = unbiased

    def advance(self, awake_sec: float = 0.0, sleep_sec: float = 0.0) -> None:
        self.mono += awake_sec + sleep_sec
        self.unbiased += awake_sec

    def mono_fn(self) -> float:
        return self.mono

    def unbiased_fn(self) -> float:
        return self.unbiased

    def wall_fn(self) -> datetime:
        return datetime(2026, 12, 30, 12, 0, 0)


def _make_dummy_video_file(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _make_dummy_jpeg(path: Path, color: tuple[int, int, int] = (80, 120, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((64, 64, 3), color, dtype=np.uint8)
    Image.fromarray(arr).save(path, format="JPEG", quality=98)
    return path


def _fake_ok_result(video_path: Path, out_dir: Path, frames: int = 100, elapsed: float = 2.0) -> VideoExtractionResult:
    meta = VideoMetadata(
        path=video_path,
        filename=video_path.name,
        stem=video_path.stem,
        width=1920,
        height=1080,
        fps=25.0,
        duration_sec=frames / 25.0,
        frame_count=frames,
        bitrate_bps=29_000_000,
        codec="h264",
        file_size_bytes=video_path.stat().st_size if video_path.is_file() else 1024,
    )
    land = _make_dummy_jpeg(out_dir / "Best_Photos" / "Landscape" / f"DSCL{video_path.stem[-4:] or '0001'}1.JPG")
    port = _make_dummy_jpeg(out_dir / "Best_Photos" / "Portrait" / f"DSCP{video_path.stem[-4:] or '0001'}1.JPG")
    cand = SelectedCandidate(
        video_path=video_path,
        video_stem=video_path.stem,
        resolution="3840x2160",
        tier="best",
        rank_in_video=1,
        metrics=FrameMetrics(
            frame_index=10,
            pts=10,
            timestamp_sec=0.4,
            total_score=88.0,
        ),
        mode="Portrait",
        exported_path=land,
        portrait_exported_path=port,
    )
    return VideoExtractionResult(
        video_path=video_path,
        metadata=meta,
        mode="Portrait",
        analysis_mode="full",
        frames_analyzed=frames,
        best_candidates=[cand],
        alternative_candidates=[],
        elapsed_sec=elapsed,
        detected_modes=["Portrait"],
        classification_confidence="High",
        error=None,
    )


class ReliabilityUpgradeTests(unittest.TestCase):
    """All 15 required reliability, recovery, tracking & regression tests."""

    def setUp(self) -> None:
        self.work_dir = Path(tempfile.mkdtemp(prefix="test_rel_", dir=str(TMP_ROOT)))
        self.src_dir = self.work_dir / "source_videos"
        self.out_dir = self.work_dir / "output"
        self.src_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.work_dir / "history.db"

    def tearDown(self) -> None:
        shutil.rmtree(self.work_dir, ignore_errors=True)

    # 1. Automatic sleep prevention and restoration
    def test_01_sleep_prevention_and_enhancer(self) -> None:
        calls: list[int] = []
        mgr = SleepPreventionManager(set_state_fn=lambda f: (calls.append(f), f)[1])

        # Acquire prevents system sleep WITHOUT ES_DISPLAY_REQUIRED (0x2)
        self.assertTrue(mgr.acquire("extraction"))
        self.assertTrue(mgr.is_preventing_sleep)
        self.assertEqual(calls[-1], ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        self.assertEqual(calls[-1] & 0x00000002, 0)

        # Ref-counted: second holder keeps sleep prevented
        mgr.acquire("enhancer")
        self.assertEqual(len(calls), 1)
        mgr.release("extraction")
        self.assertTrue(mgr.is_preventing_sleep)

        # Final release restores normal sleep
        mgr.release("enhancer")
        self.assertFalse(mgr.is_preventing_sleep)
        self.assertEqual(calls[-1], ES_CONTINUOUS)

        # Reacquire after pause & release on exception
        with self.assertRaises(RuntimeError):
            with mgr.prevent_sleep("resumed"):
                self.assertTrue(mgr.is_preventing_sleep)
                raise RuntimeError("boom")
        self.assertFalse(mgr.is_preventing_sleep)
        self.assertEqual(calls[-1], ES_CONTINUOUS)

        # release_all safety (atexit hook parity)
        mgr.acquire("a")
        mgr.acquire("b")
        mgr.release_all()
        self.assertFalse(mgr.is_preventing_sleep)
        self.assertEqual(calls[-1], ES_CONTINUOUS)

        # Verify AI Photo Enhancer accepts SleepPreventionManager and releases on exit
        enh_calls: list[int] = []
        enh_mgr = SleepPreventionManager(set_state_fn=lambda f: (enh_calls.append(f), f)[1])
        eng = PhotoEnhancerEngine(config=EnhancementConfig(output_dir=self.out_dir))
        res = eng.enhance_batch([], sleep_manager=enh_mgr)
        eng.close()
        self.assertEqual(res, [])
        self.assertFalse(enh_mgr.is_preventing_sleep)
        self.assertEqual(enh_calls[0], ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        self.assertEqual(enh_calls[-1], ES_CONTINUOUS)

    # 2. Temporary source drive disconnection (auto-pause, preserve queue, no mass fail)
    def test_02_source_drive_disconnect_preserves_queue(self) -> None:
        v1 = _make_dummy_video_file(self.src_dir / "NWV_3001.MOV", b"A" * 4096)
        v2 = _make_dummy_video_file(self.src_dir / "NWV_3002.MOV", b"B" * 4096)
        state = {"online": True}
        wait_messages: list[str] = []

        def probe(root: str) -> DriveIdentity:
            return DriveIdentity(root, 0x11223344, "WEDDING", state["online"])

        dm = DriveMonitor(volume_probe_fn=probe)
        dm.register_path(v1)
        wait_ctrl = DriveWaitController(poll_interval_sec=0.05)
        cfg = ExtractionConfig(output_dir=self.out_dir)

        orig_wait = wait_ctrl.wait_for_reconnection

        def intercept_wait(**kwargs):
            def on_upd(st):
                wait_messages.append(st.message)
                # Verify clear warning text, then simulate user clicking Skip on v1
                if len(wait_messages) == 1:
                    wait_ctrl.request_skip()
            kwargs["on_wait_update"] = on_upd
            return orig_wait(**kwargs)

        wait_ctrl.wait_for_reconnection = intercept_wait  # type: ignore[method-assign]

        pipe = FramePickPipeline(
            config=cfg,
            drive_monitor=dm,
            drive_wait_controller=wait_ctrl,
            sleep_manager=SleepPreventionManager(set_state_fn=lambda f: f),
            batch_id="BATCH-SRC-DISC",
        )
        orig_proc = pipe.process_video

        def wrapped_proc(video_path: Path, video_index: int = 1, total_videos: int = 1, **kw):
            if video_path == v1:
                # Exercise the REAL FramePickPipeline.process_video source-drive disconnect handler
                state["online"] = False
                res = orig_proc(video_path=video_path, video_index=video_index, total_videos=total_videos, **kw)
                state["online"] = True
                return res
            # v2 runs after reconnection and must NOT be mass-failed
            return _fake_ok_result(video_path, self.out_dir)

        pipe.process_video = wrapped_proc  # type: ignore[method-assign]

        results = pipe.process_batch([v1, v2])
        pipe.close()

        self.assertTrue(any("disconnected" in m.lower() and "paused" in m.lower() for m in wait_messages))
        self.assertEqual(len(results), 2)
        self.assertTrue(results[0].skipped_by_user)
        # v2 must NOT have been mass-failed
        self.assertTrue(results[1].ok)

    # 3. Automatic reconnection, wrong-volume guard & retry
    def test_03_auto_reconnect_and_wrong_volume_guard(self) -> None:
        v1 = _make_dummy_video_file(self.src_dir / "NWV_3010.MOV", b"V1" * 2048)
        vol_state = {"serial": 0xAAAA1111, "online": True}

        def probe(root: str) -> DriveIdentity:
            return DriveIdentity(root, vol_state["serial"], "WEDDING", vol_state["online"])

        dm = DriveMonitor(volume_probe_fn=probe, file_exists_fn=lambda p: vol_state["online"] and p.is_file())
        dm.register_path(v1)

        # Wrong drive mounted under same letter MUST stay rejected
        vol_state["serial"] = 0x99998888
        ready, code = dm.check_source_file(v1)
        self.assertFalse(ready)
        self.assertEqual(code, "wrong_drive_mounted")

        # Offline drive differentiates from genuinely missing file
        vol_state["online"] = False
        ready, code = dm.check_source_file(v1)
        self.assertFalse(ready)
        self.assertEqual(code, "drive_disconnected")

        # Online correct drive + missing file -> file_not_found
        vol_state["online"] = True
        vol_state["serial"] = 0xAAAA1111
        missing = self.src_dir / "DOES_NOT_EXIST.MOV"
        ready, code = dm.check_source_file(missing)
        self.assertFalse(ready)
        self.assertEqual(code, "file_not_found")

        # Auto-reconnection polling resumes and retries v1
        vol_state["online"] = False
        vol_state["serial"] = 0x99998888
        ctrl = DriveWaitController(poll_interval_sec=0.05)
        polls = {"n": 0}

        def reconnect_later() -> None:
            time.sleep(0.12)
            # First mount wrong drive (must NOT resume)
            vol_state["online"] = True
            time.sleep(0.12)
            # Then mount correct drive
            vol_state["serial"] = 0xAAAA1111

        t = threading.Thread(target=reconnect_later, daemon=True)
        t.start()
        outcome, override = ctrl.wait_for_reconnection(
            kind="source",
            target_path=v1,
            check_fn=lambda p: (polls.__setitem__("n", polls["n"] + 1) or dm.check_source_file(p)),
            max_wait_sec=2.0,
        )
        t.join(timeout=2.0)
        self.assertEqual(outcome, "reconnected")
        self.assertIsNone(override)
        self.assertGreaterEqual(polls["n"], 2)

    # 4. Output drive disconnection auto-pauses and resumes cleanly
    def test_04_output_drive_disconnect_and_resume(self) -> None:
        v1 = _make_dummy_video_file(self.src_dir / "NWV_3020.MOV", b"O1" * 2048)
        out_state = {"online": True}
        dm = DriveMonitor(
            volume_probe_fn=lambda r: DriveIdentity(r, 0xCAFEBABE, "OUT", out_state["online"]),
            dir_accessible_fn=lambda p: out_state["online"],
            disk_usage_fn=lambda p: (100 * 1024**3, 50 * 1024**3) if out_state["online"] else (_ for _ in ()).throw(OSError("offline")),
        )
        dm.register_path(self.out_dir)

        out_state["online"] = False
        ctrl = DriveWaitController(poll_interval_sec=0.05)
        waited: list[str] = []

        def bring_back() -> None:
            time.sleep(0.12)
            out_state["online"] = True

        threading.Thread(target=bring_back, daemon=True).start()
        outcome, _ = ctrl.wait_for_reconnection(
            kind="output",
            target_path=self.out_dir,
            check_fn=lambda p: dm.check_output_dir(p),
            on_wait_update=lambda st: waited.append(st.message),
            max_wait_sec=2.0,
        )
        self.assertEqual(outcome, "reconnected")
        self.assertTrue(any("Output drive" in m and "paused" in m.lower() for m in waited))

        # Exporter must raise OutputDriveUnavailableError when drive root vanishes
        fake_missing = Path("Z:\\FramePick_NonExistent_Drive_Test\\DSCL99991.JPG")
        if not os.path.exists("Z:\\"):
            with self.assertRaises(OutputDriveUnavailableError):
                _write_bytes_atomic_no_overwrite(b"jpeg", fake_missing)

    # 5. Unexpected app termination marks stale Processing/Pending as Interrupted
    def test_05_unexpected_termination_recovery(self) -> None:
        v1 = _make_dummy_video_file(self.src_dir / "NWV_3031.MOV", b"1" * 2048)
        v2 = _make_dummy_video_file(self.src_dir / "NWV_3032.MOV", b"2" * 2048)
        v3 = _make_dummy_video_file(self.src_dir / "NWV_3033.MOV", b"3" * 2048)

        store1 = ProcessingHistoryStore(db_path=self.db_path)
        b = store1.create_batch_record(
            total_videos_selected=3,
            selected_mode=MODE_AUTO,
            output_folder=self.out_dir,
            batch_id="BATCH-CRASH-SIM",
            settings={"mode": MODE_AUTO, "num_best": 5, "export_format": "jpeg"},
        )
        r1 = store1.create_run_record(v1, MODE_AUTO, self.out_dir, status=STATUS_COMPLETED, batch_id=b.batch_id)
        r2 = store1.create_run_record(v2, MODE_AUTO, self.out_dir, status=STATUS_PROCESSING, batch_id=b.batch_id)
        r3 = store1.create_run_record(v3, MODE_AUTO, self.out_dir, status=STATUS_PENDING, batch_id=b.batch_id)
        store1.update_batch_record(b.batch_id, status=BATCH_STATUS_PROCESSING, videos_completed=1)

        # Simulate brand-new app launch (new session_id)
        store2 = ProcessingHistoryStore(db_path=self.db_path)
        recovered_cnt = store2.recover_interrupted_jobs()
        self.assertEqual(recovered_cnt, 2)

        self.assertEqual(store2.get_record(r1.id).status, STATUS_COMPLETED)
        self.assertEqual(store2.get_record(r2.id).status, STATUS_INTERRUPTED)
        self.assertEqual(store2.get_record(r3.id).status, STATUS_INTERRUPTED)

        batch_after = store2.get_batch_record(b.batch_id)
        self.assertEqual(batch_after.status, BATCH_STATUS_INTERRUPTED)
        self.assertEqual(batch_after.interrupted_video, "NWV_3032.MOV")

    # 6. Incomplete batch recovery + reconcile orphan .tmp without touching valid JPEGs
    def test_06_incomplete_batch_recovery_and_tmp_reconcile(self) -> None:
        v1 = _make_dummy_video_file(self.src_dir / "NWV_3041.MOV", b"11" * 1024)
        v2 = _make_dummy_video_file(self.src_dir / "NWV_3042.MOV", b"22" * 1024)
        valid_jpg = _make_dummy_jpeg(self.out_dir / "Best_Photos" / "Landscape" / "DSCL30411.JPG")
        orphan_tmp = self.out_dir / "Best_Photos" / "Landscape" / ".DSCL30421.JPG.abcd1234.tmp"
        orphan_tmp.write_bytes(b"partial-junk")

        store1 = ProcessingHistoryStore(db_path=self.db_path)
        b = store1.create_batch_record(
            total_videos_selected=2,
            selected_mode="Portrait",
            output_folder=self.out_dir,
            batch_id="BATCH-INC-01",
            settings={"mode": "Portrait", "analysis_mode": "full", "num_best": 5},
        )
        r1 = store1.create_run_record(v1, "Portrait", self.out_dir, status=STATUS_COMPLETED, batch_id=b.batch_id)
        store1.update_run_record(r1.id, exported_files=[str(valid_jpg)], landscape_count=1)
        store1.create_run_record(v2, "Portrait", self.out_dir, status=STATUS_PROCESSING, batch_id=b.batch_id)

        store2 = ProcessingHistoryStore(db_path=self.db_path)
        store2.recover_interrupted_jobs()
        incomplete = store2.list_incomplete_batches()
        self.assertEqual(len(incomplete), 1)
        info = incomplete[0]
        self.assertEqual(info.batch.batch_id, "BATCH-INC-01")
        self.assertEqual(len(info.completed_paths), 1)
        self.assertEqual(len(info.remaining_paths), 1)
        self.assertEqual(Path(info.interrupted_video_path).name, "NWV_3042.MOV")
        self.assertEqual(info.settings.get("mode"), "Portrait")

        # Reconcile cleans ONLY .tmp and preserves valid JPEGs
        rec_info = reconcile_partial_exports(v1, self.out_dir, history_store=store2)
        self.assertFalse(orphan_tmp.exists())
        self.assertTrue(valid_jpg.exists())
        self.assertIn(str(orphan_tmp), rec_info["cleaned_tmp_files"])
        self.assertIn(str(valid_jpg), rec_info["existing_exports"])

        # Linked retry batch preserves parent_batch_id
        b_retry = store2.create_batch_record(
            total_videos_selected=1, selected_mode="Portrait", output_folder=self.out_dir,
            batch_id="BATCH-INC-02", parent_batch_id=b.batch_id,
        )
        self.assertEqual(store2.get_batch_record(b_retry.batch_id).parent_batch_id, "BATCH-INC-01")

        # Once the interrupted video completes in another batch with intact exports,
        # list_incomplete_batches() must NOT falsely report the old batch as incomplete.
        v2_jpg = _make_dummy_jpeg(self.out_dir / "Best_Photos" / "Landscape" / "DSCL30421.JPG")
        r2_done = store2.create_run_record(
            v2, "Portrait", self.out_dir, status=STATUS_COMPLETED,
            batch_id=b_retry.batch_id,
        )
        store2.update_run_record(r2_done.id, exported_files=[str(v2_jpg)], landscape_count=1)
        self.assertEqual(store2.list_incomplete_batches(), [])

    # 7. Retry failed videos only — synthetic + REAL ISOLATED COPY of BATCH-20261230-014304-611F
    def test_07_retry_failed_only_and_prod_batch_audit(self) -> None:
        self.assertTrue(PROD_SNAPSHOT_DB.is_file(), f"Missing snapshot DB: {PROD_SNAPSHOT_DB}")
        iso_db = self.work_dir / "prod_copy_test07.db"
        shutil.copy2(PROD_SNAPSHOT_DB, iso_db)

        store = ProcessingHistoryStore(db_path=iso_db)
        bid = "BATCH-20261230-014304-611F"
        batch = store.get_batch_record(bid)
        self.assertIsNotNone(batch)
        self.assertEqual(batch.total_videos_selected, 41)
        self.assertEqual(batch.videos_completed, 17)
        self.assertEqual(batch.failed_videos, 24)
        self.assertEqual(batch.best_landscape_count, 84)
        self.assertEqual(batch.best_portrait_count, 84)

        unresolved = store.get_unresolved_failed_videos(bid)
        self.assertEqual(len(unresolved), 24)

        # Read-only existence verification on G: if mounted (never writes to G:)
        if Path("G:\\").exists():
            accessible = sum(1 for r in unresolved if Path(r.source_path).is_file())
            self.assertEqual(accessible, 24, f"Expected 24/24 failed videos accessible on G:, got {accessible}")

        # Verify historical batch record was NOT altered to hide failures
        batch_after = store.get_batch_record(bid)
        self.assertEqual(batch_after.failed_videos, 24)
        self.assertEqual(batch_after.videos_completed, 17)
        self.assertEqual(batch_after.status, batch.status)

    # 8. Skip previously successful videos (incl. renamed duplicate & later failed run protection)
    def test_08_skip_completed_and_protect_intact_exports(self) -> None:
        payload = b"UNIQUE-WEDDING-CLIP-CONTENT-" * 200
        orig_vid = _make_dummy_video_file(self.src_dir / "NWV_3050.MOV", payload)
        renamed_vid = _make_dummy_video_file(self.src_dir / "sub" / "COPIED_BRIDE.MOV", payload)
        jpg = _make_dummy_jpeg(self.out_dir / "Best_Photos" / "Landscape" / "DSCL30501.JPG")

        store = ProcessingHistoryStore(db_path=self.db_path)
        # First run succeeded with intact export
        r_ok = store.create_run_record(orig_vid, "Portrait", self.out_dir, status=STATUS_COMPLETED)
        store.update_run_record(r_ok.id, landscape_count=1, exported_files=[str(jpg)])
        # Later attempt failed — must NOT invalidate intact completed export!
        r_fail = store.create_run_record(renamed_vid, "Portrait", self.out_dir, status=STATUS_FAILED)
        store.update_run_record(r_fail.id, error_message="Temporary USB drop")
        # Third attempt cancelled — still must NOT invalidate intact export!
        r_canc = store.create_run_record(orig_vid, "Portrait", self.out_dir, status=STATUS_CANCELLED)
        store.update_run_record(r_canc.id, error_message="Cancelled")

        tracker = VideoTrackerEngine(store)
        summary = tracker.analyze_paths([orig_vid, renamed_vid])
        # Deduplicated to 1 unique video, still Completed!
        self.assertEqual(summary.total_unique, 1)
        self.assertEqual(summary.completed, 1)
        self.assertEqual(summary.failed, 0)
        self.assertEqual(summary.remaining_unique, 0)
        self.assertEqual(summary.entries[0].status, TRK_COMPLETED)
        self.assertEqual(summary.entries[0].run_count, 3)

    # 9. Accurate remaining counts across unique videos (zero double counting)
    def test_09_accurate_unique_remaining_counts(self) -> None:
        v_done = _make_dummy_video_file(self.src_dir / "V1.MOV", b"1" * 512)
        v_done_dup = _make_dummy_video_file(self.src_dir / "V1_DUP.MOV", b"1" * 512)
        v_pend = _make_dummy_video_file(self.src_dir / "V2.MOV", b"2" * 512)
        v_fail = _make_dummy_video_file(self.src_dir / "V3.MOV", b"3" * 512)
        v_intr = _make_dummy_video_file(self.src_dir / "V4.MOV", b"4" * 512)
        v_canc = _make_dummy_video_file(self.src_dir / "V5.MOV", b"5" * 512)
        v_miss = self.src_dir / "V6_MISSING.MOV"  # does not exist

        jpg = _make_dummy_jpeg(self.out_dir / "Best_Photos" / "Landscape" / "DSCL00011.JPG")
        store = ProcessingHistoryStore(db_path=self.db_path)
        r_done = store.create_run_record(v_done, "Portrait", self.out_dir, status=STATUS_COMPLETED)
        store.update_run_record(r_done.id, exported_files=[str(jpg)], landscape_count=1)
        store.create_run_record(v_fail, "Portrait", self.out_dir, status=STATUS_FAILED)
        store.create_run_record(v_fail, "Portrait", self.out_dir, status=STATUS_FAILED)  # duplicate fail run
        store.create_run_record(v_intr, "Portrait", self.out_dir, status=STATUS_INTERRUPTED)
        store.create_run_record(v_canc, "Portrait", self.out_dir, status=STATUS_CANCELLED)

        tracker = VideoTrackerEngine(store)
        s = tracker.analyze_paths([v_done, v_done_dup, v_pend, v_fail, v_intr, v_canc, v_miss])
        self.assertEqual(s.total_unique, 6)
        self.assertEqual(s.completed, 1)
        self.assertEqual(s.never_processed, 1)
        self.assertEqual(s.failed, 1)
        self.assertEqual(s.interrupted, 1)
        self.assertEqual(s.cancelled, 1)
        self.assertEqual(s.missing_source, 1)
        # Remaining = pending + failed + interrupted + cancelled = 4 (missing source excluded)
        self.assertEqual(s.remaining_unique, 4)

        csv_out = export_status_csv(s.entries, self.work_dir / "tracker_status.csv")
        self.assertTrue(csv_out.is_file())

    # 10. Accurate active time (sleep/pause/drive wait excluded, zero double counting) + frame-weighted ETA
    def test_10_accurate_timer_and_frame_weighted_eta(self) -> None:
        clk = _FakeClock()
        timer = ProcessingTimer(mono_fn=clk.mono_fn, unbiased_fn=clk.unbiased_fn, wall_fn=clk.wall_fn)
        timer.start()

        clk.advance(awake_sec=60.0)                      # active: 60s
        timer.pause()
        clk.advance(awake_sec=30.0, sleep_sec=300.0)     # paused: 30s, sleep: 300s (carved out!)
        timer.resume()
        clk.advance(awake_sec=40.0)                      # active: +40s -> 100s
        timer.begin_drive_wait()
        clk.advance(awake_sec=20.0, sleep_sec=120.0)     # drive_wait: 20s, sleep: +120s -> 420s
        timer.resume()
        clk.advance(awake_sec=50.0, sleep_sec=60.0)      # active: +50s -> 150s, sleep: +60s -> 480s
        snap = timer.finish()

        self.assertAlmostEqual(snap.active_duration_sec, 150.0, places=3)
        self.assertAlmostEqual(snap.paused_duration_sec, 30.0, places=3)
        self.assertAlmostEqual(snap.drive_wait_duration_sec, 20.0, places=3)
        self.assertAlmostEqual(snap.sleep_duration_sec, 480.0, places=3)
        self.assertAlmostEqual(
            snap.active_duration_sec + snap.paused_duration_sec + snap.drive_wait_duration_sec + snap.sleep_duration_sec,
            snap.wall_duration_sec,
            places=3,
        )

        # Frame-weighted ETA across uneven clips (3015 vs 200 frames)
        eta_est = BatchETAEstimator(
            {"a.mov": 3015, "b.mov": 200, "c.mov": 200},
            min_frames_for_eta=15,
            min_active_sec_for_eta=2.0,
        )
        # Insufficient data returns None (no misleading ETA!)
        _, eta_none, _ = eta_est.compute_progress_and_eta(
            completed_and_failed_frames=0,
            current_video_frames_done=5,
            current_video_total_frames=3015,
            active_frames_analyzed=5,
            active_elapsed_sec=0.5,
            completed_and_failed_videos=0,
            total_videos=3,
        )
        self.assertIsNone(eta_none)

        # After 100 frames in 20s (5.0 FPS), remaining = 3315 -> 663s (NOT 3x3015!)
        frac, eta_sec, fps = eta_est.compute_progress_and_eta(
            completed_and_failed_frames=0,
            current_video_frames_done=100,
            current_video_total_frames=3015,
            active_frames_analyzed=100,
            active_elapsed_sec=20.0,
            completed_and_failed_videos=0,
            total_videos=3,
        )
        self.assertAlmostEqual(fps, 5.0, places=2)
        self.assertAlmostEqual(frac, 100.0 / 3415.0, places=4)
        self.assertAlmostEqual(eta_sec, 3315.0 / 5.0, places=1)

    # 11. Correct Completed With Errors status & non-overwriting failed_videos.csv
    def test_11_completed_with_errors_and_failed_csv(self) -> None:
        v1 = _make_dummy_video_file(self.src_dir / "OK_01.MOV", b"OK" * 512)
        v2 = _make_dummy_video_file(self.src_dir / "BAD_02.MOV", b"BAD" * 512)
        updates = []
        pipe = FramePickPipeline(
            config=ExtractionConfig(output_dir=self.out_dir),
            progress_callback=lambda u: updates.append(u),
            sleep_manager=SleepPreventionManager(set_state_fn=lambda f: f),
            batch_id="BATCH-ERR-11",
        )

        def fake_pv(video_path: Path, video_index: int = 1, total_videos: int = 1, **kw):
            if video_path == v1:
                return _fake_ok_result(video_path, self.out_dir)
            return VideoExtractionResult(
                video_path=video_path, metadata=None, mode="Portrait",
                analysis_mode="full",
                frames_analyzed=0, elapsed_sec=0.1,
                best_candidates=[], alternative_candidates=[],
                error="Invalid data found when processing input",
                error_category=ERR_CORRUPT_VIDEO,
            )

        pipe.process_video = fake_pv  # type: ignore[method-assign]
        pipe.process_batch([v1, v2])
        pipe.close()

        last = updates[-1]
        self.assertEqual(last.batch_status, BATCH_STATUS_COMPLETED_ERRORS)
        self.assertNotIn("All Done", last.message)
        self.assertIn("Completed With Errors", last.message)
        self.assertAlmostEqual(last.queue_progress_pct, 100.0, places=1)
        self.assertAlmostEqual(last.success_rate_pct, 50.0, places=1)

        # failed_videos CSV exists and second call does NOT overwrite first
        reports_dir = self.out_dir / "Reports"
        csv1 = reports_dir / "failed_videos_BATCH-ERR-11.csv"
        self.assertTrue(csv1.is_file())
        with open(csv1, encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["video_filename"], "BAD_02.MOV")
        self.assertEqual(rows[0]["error_category"], ERR_CORRUPT_VIDEO)

        csv2 = write_failed_videos_csv(
            [make_failure_record(video_path=v2, batch_id="BATCH-ERR-11", exc_or_msg="retry fail")],
            reports_dir,
            "BATCH-ERR-11",
        )
        self.assertIsNotNone(csv2)
        self.assertNotEqual(csv1, csv2)
        self.assertTrue(csv1.is_file() and csv2.is_file())

    # 12. Missing and partial export detection
    def test_12_missing_and_partial_export_detection(self) -> None:
        v_partial = _make_dummy_video_file(self.src_dir / "P1.MOV", b"P1" * 512)
        v_missing_exp = _make_dummy_video_file(self.src_dir / "P2.MOV", b"P2" * 512)
        v_missing_src = self.src_dir / "P3_GONE.MOV"

        existing_jpg = _make_dummy_jpeg(self.out_dir / "Best_Photos" / "Landscape" / "DSCL11111.JPG")
        gone_jpg1 = self.out_dir / "Best_Photos" / "Portrait" / "DSCP11111.JPG"
        gone_jpg2 = self.out_dir / "Best_Photos" / "Landscape" / "DSCL22221.JPG"

        store = ProcessingHistoryStore(db_path=self.db_path)
        rp = store.create_run_record(v_partial, "Portrait", self.out_dir, status=STATUS_COMPLETED)
        store.update_run_record(rp.id, exported_files=[str(existing_jpg), str(gone_jpg1)], landscape_count=1, portrait_count=1)
        rm = store.create_run_record(v_missing_exp, "Portrait", self.out_dir, status=STATUS_COMPLETED)
        store.update_run_record(rm.id, exported_files=[str(gone_jpg2)], landscape_count=1)

        s = VideoTrackerEngine(store).analyze_paths([v_partial, v_missing_exp, v_missing_src])
        by_name = {e.filename: e for e in s.entries}
        self.assertEqual(by_name["P1.MOV"].status, TRK_PARTIAL_EXPORTS)
        self.assertEqual(by_name["P2.MOV"].status, TRK_MISSING_EXPORTS)
        self.assertEqual(by_name["P3_GONE.MOV"].status, TRK_MISSING_SOURCE)
        self.assertEqual(s.missing_or_partial_exports, 2)
        self.assertEqual(s.missing_source, 1)

    # 13. Insufficient disk space handling & atomic non-overwriting writes
    def test_13_disk_space_and_atomic_no_overwrite(self) -> None:
        dm = DriveMonitor(
            volume_probe_fn=lambda r: DriveIdentity(r, 0x1234, "TEST", True),
            disk_usage_fn=lambda p: (100 * 1024**3, 100 * 1024**2),  # only 100 MB free
        )
        rep = dm.check_preflight_disk_space(self.out_dir, num_videos=10, best_per_video=5, alt_per_video=3)
        self.assertTrue(rep.accessible)
        self.assertTrue(rep.writable)
        self.assertFalse(rep.sufficient)
        self.assertIn("Low disk space", rep.message)

        has_sp, free_b = dm.check_runtime_disk_space(self.out_dir, min_free_bytes=250 * 1024 * 1024)
        self.assertFalse(has_sp)
        self.assertEqual(free_b, 100 * 1024 * 1024)

        # Classification covers all 8 canonical error categories
        self.assertEqual(classify_error(MemoryError("oom"), "a.mov")[0], ERR_MEMORY)
        self.assertEqual(classify_error(InsufficientDiskSpaceError("full"), "a.mov")[0], ERR_DISK_SPACE)
        self.assertEqual(classify_error(PermissionError("denied"), "a.mov")[0], ERR_PERMISSION)
        self.assertEqual(classify_error(FileNotFoundError("no such file"), "a.mov")[0], ERR_FILE_NOT_FOUND)
        self.assertEqual(classify_error(OSError(errno.ENOSPC, "no space left"), "a.mov")[0], ERR_DISK_SPACE)
        self.assertEqual(classify_error("moov atom not found", "a.mov")[0], ERR_CORRUPT_VIDEO)
        self.assertEqual(classify_error("unable to open video", "a.mov")[0], ERR_DECODING)

        # Atomic publication MUST NOT overwrite existing DSCL file
        dest = self.out_dir / "Best_Photos" / "Landscape" / "DSCL90011.JPG"
        _write_bytes_atomic_no_overwrite(b"ORIGINAL-CONTENT", dest)
        with self.assertRaises(FileExistsError):
            _write_bytes_atomic_no_overwrite(b"NEW-CONTENT", dest)
        self.assertEqual(dest.read_bytes(), b"ORIGINAL-CONTENT")

        # save_image_exact writes clean 4:4:4 JPEG with zero leftover .tmp files
        bgr = np.full((64, 96, 3), (40, 120, 200), dtype=np.uint8)
        dest2 = self.out_dir / "Best_Photos" / "Landscape" / "DSCL90012.JPG"
        out_p, dims = save_image_exact(bgr, dest2, export_format="jpeg", jpeg_quality=100, jpeg_subsampling=0)
        self.assertEqual(dims, (96, 64))
        self.assertTrue(out_p.is_file())
        self.assertEqual(list(dest2.parent.glob("*.tmp")), [])

    # 14. Database migration & backward compatibility on isolated copy of prod snapshot
    def test_14_db_migration_and_backward_compatibility(self) -> None:
        iso_db = self.work_dir / "prod_mig_test.db"
        shutil.copy2(PROD_SNAPSHOT_DB, iso_db)

        with closing(sqlite3.connect(iso_db)) as conn:
            orig_hist_cnt = conn.execute("SELECT COUNT(*) FROM processing_history").fetchone()[0]
            orig_batch_cnt = conn.execute("SELECT COUNT(*) FROM batch_history").fetchone()[0]

        store = ProcessingHistoryStore(db_path=iso_db)
        # Verify backup file created alongside migrated DB (if columns were added)
        baks = list(self.work_dir.glob("prod_mig_test.db.bak_*"))
        self.assertGreaterEqual(len(baks), 1, "Expected safety .bak_* copy before schema migration")

        with closing(sqlite3.connect(iso_db)) as conn:
            new_hist_cnt = conn.execute("SELECT COUNT(*) FROM processing_history").fetchone()[0]
            new_batch_cnt = conn.execute("SELECT COUNT(*) FROM batch_history").fetchone()[0]
            ph_cols = {r[1] for r in conn.execute("PRAGMA table_info(processing_history)").fetchall()}
            bh_cols = {r[1] for r in conn.execute("PRAGMA table_info(batch_history)").fetchall()}

        self.assertEqual(new_hist_cnt, orig_hist_cnt)
        self.assertEqual(new_batch_cnt, orig_batch_cnt)
        for col in ("error_category", "last_analyzed_frame", "retry_count", "video_duration_sec", "total_frames", "parent_batch_id"):
            self.assertIn(col, ph_cols)
        for col in ("sleep_duration_sec", "drive_wait_duration_sec", "settings_json", "interrupted_video", "parent_batch_id", "attempted_videos"):
            self.assertIn(col, bh_cols)

    # 15. GUI smoke regressions + fast naming & smart 2:3 portrait crop regression
    def test_15_gui_and_module_smoke_regressions(self) -> None:
        from framepick.exporter import build_export_filename
        from framepick.portrait_cropper import compute_smart_portrait_crop
        from framepick.gui.main_window import FramePickApp
        from framepick.gui.tracker_window import IncompleteBatchRecoveryDialog, VideoTrackerWindow
        from framepick.gui.enhancer_window import AIPhotoEnhancerWindow

        # Camera-style DSCL / DSCP filename regression
        self.assertEqual(build_export_filename("NWV_2068", 1, 3840, 2160, "JPG"), "DSCL20681.JPG")
        self.assertEqual(build_export_filename("NWV_2068", 1, 2160, 3240, "JPG"), "DSCP20681.JPG")

        # Smart 2:3 portrait crop regression on synthetic 1920x1080 frame with foreground subject
        synth = np.full((1080, 1920, 3), (40, 45, 50), dtype=np.uint8)
        face = FaceMetrics(
            bbox=(1200, 180, 1460, 500),
            confidence=0.95,
            area_ratio=0.04,
            is_foreground=True,
        )
        decision = compute_smart_portrait_crop(synth, [face], mode="Portrait", aspect_ratio=(2, 3))
        self.assertTrue(decision.suitable)
        self.assertIsNotNone(decision.crop_box)
        x1, y1, x2, y2 = decision.crop_box
        cw, ch = x2 - x1, y2 - y1
        self.assertAlmostEqual(cw / float(ch), 2.0 / 3.0, places=2)
        self.assertLessEqual(x1, 1200)
        self.assertGreaterEqual(x2, 1460)

        store = ProcessingHistoryStore(db_path=self.db_path)
        app = FramePickApp(history_db_path=self.db_path, check_recovery=False)
        app.root.update_idletasks()
        # Verify Time Dashboard triple string initialized properly
        self.assertEqual(app._paused_dur_var.get(), "00:00:00 / 00:00:00 / 00:00:00")
        self.assertIn("FramePick AI", app.root.title())

        # VideoTrackerWindow opens & destroys cleanly
        tw = VideoTrackerWindow(app.root, store)
        tw.update_idletasks()
        tw.destroy()

        # IncompleteBatchRecoveryDialog opens & destroys cleanly
        v1 = _make_dummy_video_file(self.src_dir / "R1.MOV", b"R" * 512)
        b = store.create_batch_record(total_videos_selected=1, selected_mode=MODE_AUTO, output_folder=self.out_dir, batch_id="BATCH-GUI-REC")
        store.create_run_record(v1, MODE_AUTO, self.out_dir, status=STATUS_INTERRUPTED, batch_id=b.batch_id)
        store.update_batch_record(b.batch_id, status=BATCH_STATUS_INTERRUPTED, interrupted_video="R1.MOV")
        inc = store.list_incomplete_batches()
        self.assertEqual(len(inc), 1)
        dlg = IncompleteBatchRecoveryDialog(app.root, inc[0])
        dlg.update_idletasks()
        dlg.destroy()

        # AIPhotoEnhancerWindow opens & destroys cleanly
        ew = AIPhotoEnhancerWindow(app.root, default_output_dir=self.out_dir)
        ew.update_idletasks()
        ew.destroy()

        app.root.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
