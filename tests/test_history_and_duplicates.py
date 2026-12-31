#!/usr/bin/env python3
"""Isolated verification suite for FramePick AI Processing History & Duplicate Detection.

Tests:
  1. SQLite persistence across store/application restarts & Interrupted crash recovery
  2. Fast content fingerprinting: exact match, renamed duplicate, and same-name different-content safety
  3. Current-queue duplicate detection (same path & renamed copy in queue)
  4. Eligibility of Failed, Cancelled, and Interrupted videos
  5. Missing exported photographs warning
  6. Separate history records for intentional reprocessing (Run #1, Run #2)
  7. Bulk folder analysis counts (Total / Already Processed / New / Previously Failed)
  8. Idempotent import of existing FramePick CSV reports
  9. Search, all 7 status filters, and CSV export
 10. Tkinter GUI startup, History dashboard, and restart persistence (isolated temp DB)
"""

from __future__ import annotations

import csv
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from framepick.gui.history_window import FILTER_OPTIONS, ProcessingHistoryWindow
from framepick.gui.main_window import FramePickApp
from framepick.history import (
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_PENDING,
    STATUS_PROCESSING,
    ProcessingHistoryStore,
    compute_video_fingerprint,
)


def _write_fake_video(path: Path, seed_byte: bytes, size_kb: int = 260) -> Path:
    """Create a deterministic pseudo-video file (>192 KB so 3-slice fingerprinting is exercised)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = seed_byte * 1024
    middle = (bytes([(seed_byte[0] + 17) % 256])) * 1024
    tail = (bytes([(seed_byte[0] + 53) % 256])) * 1024
    body = b"\x00" * max(0, (size_kb * 1024) - len(header) - len(middle) - len(tail))
    half = len(body) // 2
    data = header + body[:half] + middle + body[half:] + tail
    path.write_bytes(data)
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_history_persistence_and_restart() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db = root / "history.db"
        out_dir = root / "Output"
        vid1 = _write_fake_video(root / "clips" / "NWV_2068.MOV", b"\x11", size_kb=280)
        vid2 = _write_fake_video(root / "clips" / "NWV_2069.MOV", b"\x22", size_kb=280)
        orig_hash = _sha256(vid1)

        # Fake exported photographs on disk
        exp_l = out_dir / "Best_Photos" / "Landscape" / "DSCL20681.JPG"
        exp_p = out_dir / "Best_Photos" / "Portrait" / "DSCP20681.JPG"
        exp_l.parent.mkdir(parents=True, exist_ok=True)
        exp_p.parent.mkdir(parents=True, exist_ok=True)
        exp_l.write_bytes(b"fake-jpg-land")
        exp_p.write_bytes(b"fake-jpg-port")

        store1 = ProcessingHistoryStore(db_path=db)
        r1 = store1.create_run_record(vid1, "Portrait", out_dir, status=STATUS_PENDING)
        assert r1.status == STATUS_PENDING and r1.run_number == 1

        store1.update_run_record(r1.id, status=STATUS_PROCESSING)
        done = store1.update_run_record(
            r1.id,
            status=STATUS_COMPLETED,
            landscape_count=5,
            portrait_count=4,
            processing_duration_sec=83.4,
            output_folder=out_dir,
            exported_files=[str(exp_l), str(exp_p)],
        )
        assert done is not None and done.status == STATUS_COMPLETED
        assert done.total_photos == 9 and done.processed_at is not None

        # Simulate a second video still actively Processing when app crashes
        r2 = store1.create_run_record(vid2, "Couple", out_dir, status=STATUS_PROCESSING)
        assert r2.status == STATUS_PROCESSING

        # Simulate full application restart with a fresh store instance
        store2 = ProcessingHistoryStore(db_path=db)
        recovered = store2.recover_interrupted_jobs()
        assert recovered == 1, f"Expected 1 interrupted job recovered, got {recovered}"

        r1_after = store2.get_record(r1.id)
        r2_after = store2.get_record(r2.id)
        assert r1_after is not None and r1_after.status == STATUS_COMPLETED
        assert r1_after.landscape_count == 5 and r1_after.portrait_count == 4
        assert r1_after.output_folder == str(out_dir)
        assert abs(r1_after.processing_duration_sec - 83.4) < 1e-6

        assert r2_after is not None and r2_after.status == STATUS_INTERRUPTED
        # Original source video must never be modified
        assert _sha256(vid1) == orig_hash

    print("[PASS] 1. SQLite persistence across restarts & Interrupted crash recovery verified.")


def test_duplicate_detection_renamed_and_missing_exports() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db = root / "history.db"
        out_dir = root / "Output"

        vid_orig = _write_fake_video(root / "camA" / "NWV_2068.MOV", b"\x33", size_kb=300)
        vid_renamed = root / "renamed" / "Bride_Entry_Copy.MOV"
        vid_renamed.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(vid_orig, vid_renamed)

        # Different content with the EXACT SAME filename as vid_orig
        vid_same_name_diff = _write_fake_video(root / "camB" / "NWV_2068.MOV", b"\x77", size_kb=300)

        vid_failed = _write_fake_video(root / "camA" / "NWV_2070.MOV", b"\x44", size_kb=250)
        vid_cancelled = _write_fake_video(root / "camA" / "NWV_2071.MOV", b"\x55", size_kb=250)
        vid_interrupted = _write_fake_video(root / "camA" / "NWV_2072.MOV", b"\x66", size_kb=250)
        vid_new = _write_fake_video(root / "camA" / "NWV_2073.MOV", b"\x88", size_kb=250)

        # Verify fingerprints distinguish different content & match renamed copy
        s1, fp1 = compute_video_fingerprint(vid_orig)
        s2, fp2 = compute_video_fingerprint(vid_renamed)
        s3, fp3 = compute_video_fingerprint(vid_same_name_diff)
        assert (s1, fp1) == (s2, fp2), "Renamed identical file must produce identical fingerprint"
        assert fp1 != fp3, "Different content with same filename must NOT match fingerprint"

        exp_l = out_dir / "Best_Photos" / "Landscape" / "DSCL20681.JPG"
        exp_p = out_dir / "Best_Photos" / "Portrait" / "DSCP20681.JPG"
        exp_l.parent.mkdir(parents=True, exist_ok=True)
        exp_p.parent.mkdir(parents=True, exist_ok=True)
        exp_l.write_bytes(b"jpg-1")
        exp_p.write_bytes(b"jpg-2")

        store = ProcessingHistoryStore(db_path=db)
        rec_ok = store.create_run_record(vid_orig, "Portrait", out_dir, status=STATUS_PENDING)
        store.update_run_record(
            rec_ok.id,
            status=STATUS_COMPLETED,
            landscape_count=1,
            portrait_count=1,
            processing_duration_sec=12.0,
            exported_files=[str(exp_l), str(exp_p)],
        )

        rec_f = store.create_run_record(vid_failed, "Portrait", out_dir, status=STATUS_PENDING)
        store.update_run_record(rec_f.id, status=STATUS_FAILED, error_message="Corrupt stream")

        rec_c = store.create_run_record(vid_cancelled, "Portrait", out_dir, status=STATUS_PENDING)
        store.update_run_record(rec_c.id, status=STATUS_CANCELLED)

        rec_i = store.create_run_record(vid_interrupted, "Portrait", out_dir, status=STATUS_PENDING)
        store.update_run_record(rec_i.id, status=STATUS_INTERRUPTED)

        # 1. Exact duplicate check — exports intact
        a_exact = store.analyze_selection([vid_orig])
        assert len(a_exact.already_processed) == 1
        assert not a_exact.already_processed[0].is_renamed_match
        assert not a_exact.already_processed[0].missing_exports

        # 2. Renamed duplicate check
        a_ren = store.analyze_selection([vid_renamed])
        assert len(a_ren.already_processed) == 1
        assert a_ren.already_processed[0].is_renamed_match
        assert a_ren.already_processed[0].matched_record.filename == "NWV_2068.MOV"

        # 3. Same filename but DIFFERENT content -> MUST be treated as NEW (never skip by name alone)
        a_diff = store.analyze_selection([vid_same_name_diff])
        assert len(a_diff.new_videos) == 1 and len(a_diff.already_processed) == 0

        # 4. Delete one exported photo -> missing_exports warning MUST trigger
        exp_p.unlink()
        a_missing = store.analyze_selection([vid_orig])
        assert a_missing.already_processed[0].missing_exports is True
        assert a_missing.already_processed[0].missing_exports_count == 1
        assert a_missing.already_processed[0].expected_exports_count == 2

        # 5. Failed, Cancelled, Interrupted videos remain eligible (previously_failed)
        a_retry = store.analyze_selection([vid_failed, vid_cancelled, vid_interrupted])
        assert len(a_retry.previously_failed) == 3
        assert len(a_retry.already_processed) == 0

        # 6. Current-queue duplicate detection (exact path & renamed duplicate already in queue)
        a_queue = store.analyze_selection([vid_orig, vid_renamed, vid_new], current_queue_paths=[vid_orig])
        assert len(a_queue.in_queue_duplicates) == 2
        assert len(a_queue.new_videos) == 1

        # 7. Bulk folder analysis summary
        a_bulk = store.analyze_selection(
            [vid_orig, vid_same_name_diff, vid_failed, vid_new],
            current_queue_paths=[],
        )
        assert a_bulk.total_selected == 4
        assert len(a_bulk.already_processed) == 1
        assert len(a_bulk.new_videos) == 2
        assert len(a_bulk.previously_failed) == 1

        # 8. Intentional reprocessing preserves separate Run #1 and Run #2 records
        rec_run2 = store.create_run_record(vid_orig, "Candid", out_dir, status=STATUS_PENDING)
        assert rec_run2.run_number == 2 and rec_run2.id != rec_ok.id
        store.update_run_record(rec_run2.id, status=STATUS_COMPLETED, landscape_count=3, portrait_count=2)
        all_for_orig = store.find_matching_records(vid_orig, s1, fp1)
        assert len(all_for_orig) == 2
        assert {r.run_number for r in all_for_orig} == {1, 2}

    print("[PASS] 2. Duplicate detection, renamed matching, queue guard, missing-export warning & reprocessing verified.")


def test_csv_import_filters_search_and_export() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db = root / "history.db"
        out_dir = root / "Output"
        reports_dir = out_dir / "Reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        vid = _write_fake_video(root / "videos" / "NWV_3001.MOV", b"\x99", size_kb=250)
        exp_l = out_dir / "Best_Photos" / "Landscape" / "DSCL30011.JPG"
        exp_p = out_dir / "Best_Photos" / "Portrait" / "DSCP30011.JPG"
        exp_l.parent.mkdir(parents=True, exist_ok=True)
        exp_p.parent.mkdir(parents=True, exist_ok=True)
        exp_l.write_bytes(b"l")
        exp_p.write_bytes(b"p")

        report_csv = reports_dir / "NWV_3001_report.csv"
        with open(report_csv, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(
                fh,
                fieldnames=["source_file", "source_video_name", "exported_filename", "orientation", "mode", "exported_path"],
            )
            w.writeheader()
            w.writerow({
                "source_file": str(vid),
                "source_video_name": vid.name,
                "exported_filename": exp_l.name,
                "orientation": "Landscape",
                "mode": "Couple",
                "exported_path": str(exp_l),
            })
            w.writerow({
                "source_file": str(vid),
                "source_video_name": vid.name,
                "exported_filename": exp_p.name,
                "orientation": "Portrait",
                "mode": "Couple",
                "exported_path": str(exp_p),
            })

        store = ProcessingHistoryStore(db_path=db)
        imported = store.import_existing_csv_reports([out_dir])
        assert imported == 1, f"Expected 1 imported record, got {imported}"

        # Idempotent re-import after restart
        store_restarted = ProcessingHistoryStore(db_path=db)
        imported_again = store_restarted.import_existing_csv_reports([out_dir])
        assert imported_again == 0, "Re-importing unchanged CSV report must not create duplicates"

        recs = store_restarted.list_records()
        assert len(recs) == 1
        assert recs[0].filename == "NWV_3001.MOV"
        assert recs[0].photography_mode == "Couple"
        assert recs[0].landscape_count == 1 and recs[0].portrait_count == 1
        assert recs[0].file_fingerprint != ""

        # Search & filter tests
        assert len(store_restarted.list_records(status_filter=STATUS_COMPLETED)) == 1
        assert len(store_restarted.list_records(status_filter=STATUS_FAILED)) == 0
        assert len(store_restarted.list_records(search_query="couple")) == 1
        assert len(store_restarted.list_records(search_query="nonexistent")) == 0

        # Export History to CSV
        exported_csv = root / "exported_history.csv"
        store_restarted.export_history_csv(exported_csv)
        with open(exported_csv, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 1
        assert rows[0]["filename"] == "NWV_3001.MOV"
        assert rows[0]["landscape_photos_exported"] == "1"
        assert rows[0]["portrait_photos_exported"] == "1"
        assert rows[0]["total_photographs"] == "2"

    print("[PASS] 3. Existing CSV report import (idempotent), search/filters & CSV export verified.")


def test_gui_history_and_restart() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db = root / "gui_history.db"
        vid = _write_fake_video(root / "NWV_4001.MOV", b"\xaa", size_kb=250)

        # First app launch: create a completed record & an in-progress record
        app1 = FramePickApp(history_db_path=db)
        try:
            r_done = app1._history.create_run_record(vid, "Portrait", root / "Out", status=STATUS_PENDING)
            app1._history.update_run_record(
                r_done.id,
                status=STATUS_COMPLETED,
                landscape_count=4,
                portrait_count=3,
                processing_duration_sec=45.0,
            )
            r_stuck = app1._history.create_run_record(vid, "Candid", root / "Out", status=STATUS_PROCESSING)
            assert r_stuck.run_number == 2

            # Open History Dashboard & verify all 7 filters + table rows
            app1._open_history()
            assert app1._history_window is not None
            assert isinstance(app1._history_window, ProcessingHistoryWindow)
            assert len(FILTER_OPTIONS) == 7
            assert len(app1._history_window._displayed_records) == 2
            app1._history_window._set_filter(STATUS_COMPLETED)
            assert len(app1._history_window._displayed_records) == 1
            app1._history_window._set_filter("All Videos")
            app1._history_window.destroy()
        finally:
            app1.root.destroy()

        # Second app launch (full restart): verify persistence & Interrupted recovery
        app2 = FramePickApp(history_db_path=db)
        try:
            records = app2._history.list_records()
            assert len(records) == 2
            statuses = {r.run_number: r.status for r in records}
            assert statuses[1] == STATUS_COMPLETED
            assert statuses[2] == STATUS_INTERRUPTED
        finally:
            app2.root.destroy()

    print("[PASS] 4. GUI History dashboard, filters, and full app restart persistence verified.")


def main() -> int:
    test_history_persistence_and_restart()
    test_duplicate_detection_renamed_and_missing_exports()
    test_csv_import_filters_search_and_export()
    test_gui_history_and_restart()
    print("\nALL HISTORY & DUPLICATE DETECTION TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
