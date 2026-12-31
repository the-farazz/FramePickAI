"""Regression tests for the 4 production audit defects fixed in staging.

Strictly isolated: uses temporary directories, copied read-only DB fixtures,
and monkey-patches theme.save_theme_name so production state is never modified.
"""

from __future__ import annotations

import gc
import shutil
import sqlite3
import tempfile
import threading
import time
import tkinter as tk
import unittest
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from framepick.config import WEIGHT_KEYS
from framepick.gui import theme
from framepick.gui.enhancer_window import AIPhotoEnhancerWindow
from framepick.gui.history_window import ProcessingHistoryWindow, _BatchDetailsDialog
from framepick.gui.main_window import _ROISelectorDialog, _WeightsDialog
from framepick.gui.review_gallery import (
    ReviewGalleryWindow,
    _CompareDialog,
    _FaceZoomDialog,
    _ManualCropDialog,
)
from framepick.gui.tracker_window import IncompleteBatchRecoveryDialog
from framepick.history import (
    BATCH_STATUS_INTERRUPTED,
    STATUS_INTERRUPTED,
    IncompleteBatchInfo,
    ProcessingHistoryStore,
)
from framepick.models_data import FaceMetrics, FrameMetrics, SelectedCandidate

THEMES = list(theme.THEMES.keys())
PROD_DB = Path(r"E:\Me\norai\.cache\processing_history.db")


def _write_synthetic_video(path: Path, frames: int = 5, w: int = 320, h: int = 240, fps: float = 25.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for i in range(frames):
            img = np.full((h, w, 3), (30 + i * 20, 60, 120), dtype=np.uint8)
            cv2.circle(img, (w // 2, h // 2), 45, (200, 180, 150), -1)
            cv2.putText(img, f"F{i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            writer.write(img)
    finally:
        writer.release()


def _make_candidate(video_path: Path, img_path: Path, frame_idx: int, score: float) -> SelectedCandidate:
    face = FaceMetrics(
        bbox=(100, 60, 220, 180),
        confidence=0.95,
        area_ratio=0.18,
        is_foreground=True,
        has_landmarks=True,
        source="mediapipe",
        raw_sharpness=145.0,
        eye_open_score=0.92,
        eye_status="open",
        eye_confidence=0.9,
        head_yaw_deg=2.0,
        head_pitch_deg=-1.0,
        head_roll_deg=0.5,
        head_facing_score=0.95,
        gaze_camera_score=0.9,
        camera_facing_score=0.93,
        natural_expression_score=0.85,
    )
    metrics = FrameMetrics(
        frame_index=frame_idx,
        pts=frame_idx * 40,
        timestamp_sec=frame_idx / 25.0,
        faces=[face],
        total_faces=1,
        foreground_faces=1,
        expected_foreground_faces=1,
        raw_face_sharpness=145.0,
        sharpness_score=0.88,
        camera_facing_score=0.93,
        head_facing_score=0.95,
        gaze_score=0.9,
        eyes_open_score=0.92,
        eyes_open_count=1,
        natural_expression_score=0.85,
        total_score=score,
        sharpness_rank=1 if frame_idx == 1 else 2,
        frame_width=320,
        frame_height=240,
    )
    return SelectedCandidate(
        video_path=video_path,
        video_stem=video_path.stem,
        resolution="320x240",
        tier="best",
        rank_in_video=1 if frame_idx == 1 else 2,
        metrics=metrics,
        mode="Portrait",
        exported_path=img_path,
        source_width=320,
        source_height=240,
        photo_sequence=1 if frame_idx == 1 else 2,
    )


class AuditDefectFixesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_save = theme.save_theme_name
        theme.save_theme_name = lambda _name: None
        self._orig_theme = theme.get_active_theme_name()
        self.root = tk.Tk()
        self.root.withdraw()
        self._td = tempfile.TemporaryDirectory(prefix="framepick_audit_fix_")
        self.td_path = Path(self._td.name)

    def tearDown(self) -> None:
        try:
            theme.apply_dark_theme(self.root, theme_name=self._orig_theme)
        except Exception:
            pass
        theme.save_theme_name = self._orig_save
        try:
            self.root.destroy()
        except Exception:
            pass
        gc.collect()
        self._td.cleanup()

    def test_01_history_window_and_batch_details_with_populated_prod_db_copy(self) -> None:
        self.assertTrue(PROD_DB.is_file(), f"Production DB not found at {PROD_DB}")
        db_copy = self.td_path / "prod_copy.db"
        shutil.copy2(PROD_DB, db_copy)

        store = ProcessingHistoryStore(db_copy)
        batches = store.list_batch_records()
        self.assertGreaterEqual(len(batches), 5, "Expected populated production batch_history copy")

        # Verify misplaced properties now live on BatchRecord (and NOT IncompleteBatchInfo)
        self.assertFalse(hasattr(IncompleteBatchInfo, "total_best_photos"))
        self.assertFalse(hasattr(IncompleteBatchInfo, "total_alt_photos"))
        self.assertFalse(hasattr(IncompleteBatchInfo, "display_modes"))

        by_id = {b.batch_id: b for b in batches}
        self.assertIn("BATCH-20261230-014304-611F", by_id)
        target = by_id["BATCH-20261230-014304-611F"]
        self.assertEqual(target.total_best_photos, 168)
        self.assertEqual(
            target.total_alt_photos,
            max(0, int(target.alt_landscape_count)) + max(0, int(target.alt_portrait_count)),
        )
        self.assertTrue(len(target.display_modes) > 0)

        # Verify ProcessingHistoryWindow & _BatchDetailsDialog across all 3 themes
        for t in THEMES:
            theme.apply_dark_theme(self.root, theme_name=t)
            p = theme.get_theme_palette()

            win = ProcessingHistoryWindow(self.root, store, lambda _p: None, initial_tab="batches")
            win.withdraw()
            win.update_idletasks()
            try:
                self.assertEqual(str(win.cget("bg")).lower(), p["bg_root"].lower())
                children = win._batch_tree.get_children()
                self.assertEqual(len(children), len(batches))
                self.assertIn("BATCH-20261230-014304-611F", children)

                # Sort by modes and total best photos (exercise both properties)
                win._sort_batches_by("modes")
                win._sort_batches_by("best_tot")
                win.update_idletasks()
                self.assertEqual(len(win._batch_tree.get_children()), len(batches))
            finally:
                win.destroy()

            dlg = _BatchDetailsDialog(self.root, target)
            dlg.withdraw()
            dlg.update_idletasks()
            try:
                self.assertEqual(str(dlg.cget("bg")).lower(), p["bg_root"].lower())
            finally:
                dlg.destroy()

        # Verify crash recovery detection & IncompleteBatchRecoveryDialog still work
        rec_db = self.td_path / "recovery.db"
        rec_store = ProcessingHistoryStore(rec_db)
        fake_vid = self.td_path / "NWV_7777.MOV"
        fake_vid.write_bytes(b"X" * 1024)
        b_inc = rec_store.create_batch_record(
            total_videos_selected=1,
            selected_mode="Auto Detect",
            output_folder=self.td_path,
            batch_id="BATCH-SIM-INT-001",
            settings={"mode": "Auto Detect"},
        )
        with closing(sqlite3.connect(str(rec_db))) as conn:
            conn.execute(
                "UPDATE batch_history SET status = ?, interrupted_video = ? WHERE batch_id = ?",
                (BATCH_STATUS_INTERRUPTED, fake_vid.name, b_inc.batch_id),
            )
            conn.execute(
                """
                INSERT INTO processing_history (
                    source_path, filename, file_size, file_fingerprint, status,
                    batch_id, photography_mode, output_folder, added_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(fake_vid),
                    fake_vid.name,
                    1024,
                    "fp-sim-int-001",
                    STATUS_INTERRUPTED,
                    b_inc.batch_id,
                    "Auto Detect",
                    str(self.td_path),
                    "2026-12-31 15:00:00",
                ),
            )
            conn.commit()
        incomplete = rec_store.list_incomplete_batches()
        self.assertEqual(len(incomplete), 1)
        self.assertEqual(incomplete[0].remaining_count, 1)
        rdlg = IncompleteBatchRecoveryDialog(self.root, incomplete[0])
        rdlg.withdraw()
        rdlg.update_idletasks()
        rdlg.destroy()

    def test_02_review_gallery_and_all_subdialogs_realistic_data(self) -> None:
        vid = self.td_path / "NWV_8888.mp4"
        _write_synthetic_video(vid, frames=5, w=320, h=240, fps=25.0)
        img1 = self.td_path / "DSCL88881.JPG"
        img2 = self.td_path / "DSCL88882.JPG"
        bgr1 = np.full((240, 320, 3), (50, 80, 120), dtype=np.uint8)
        bgr2 = np.full((240, 320, 3), (120, 70, 50), dtype=np.uint8)
        cv2.circle(bgr1, (160, 120), 50, (210, 190, 160), -1)
        cv2.circle(bgr2, (160, 120), 50, (190, 210, 160), -1)
        Image.fromarray(cv2.cvtColor(bgr1, cv2.COLOR_BGR2RGB)).save(img1, "JPEG", quality=98)
        Image.fromarray(cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB)).save(img2, "JPEG", quality=98)

        cand1 = _make_candidate(vid, img1, frame_idx=1, score=88.5)
        cand2 = _make_candidate(vid, img2, frame_idx=3, score=84.2)

        for t in THEMES:
            theme.apply_dark_theme(self.root, theme_name=t)
            p = theme.get_theme_palette()

            gal = ReviewGalleryWindow(self.root, [cand1, cand2], self.td_path)
            gal.withdraw()
            gal.update_idletasks()
            try:
                self.assertEqual(str(gal.cget("bg")).lower(), p["bg_root"].lower())
                self.assertEqual(len(gal._tree.get_children()), 2)

                # Exercise toggle select and frame nudge on synthetic video
                before_sel = cand1.selected
                gal._toggle_selected()
                self.assertEqual(cand1.selected, not before_sel)
                gal._toggle_selected()
                self.assertEqual(cand1.selected, before_sel)

                prev_idx = cand1.metrics.frame_index
                gal._nudge(1)
                self.assertEqual(cand1.metrics.frame_index, prev_idx + 1)
                gal._nudge(-1)
                self.assertEqual(cand1.metrics.frame_index, prev_idx)
            finally:
                gal.destroy()

            fz = _FaceZoomDialog(self.root, "Test Zoom", bgr1, cand1)
            fz.withdraw()
            fz.update_idletasks()
            try:
                self.assertEqual(str(fz.cget("bg")).lower(), p["bg_root"].lower())
            finally:
                fz.destroy()

            cmp_dlg = _CompareDialog(self.root, cand1, cand2, bgr1, bgr2)
            cmp_dlg.withdraw()
            cmp_dlg.update_idletasks()
            try:
                self.assertEqual(str(cmp_dlg.cget("bg")).lower(), p["bg_root"].lower())
            finally:
                cmp_dlg.destroy()

            crop_dlg = _ManualCropDialog(self.root, bgr1)
            crop_dlg.withdraw()
            crop_dlg.update_idletasks()
            try:
                self.assertEqual(str(crop_dlg.cget("bg")).lower(), p["bg_root"].lower())
            finally:
                crop_dlg.destroy()

    def test_03_enhancer_window_immediate_close_thread_safety(self) -> None:
        thread_errors: list[threading.ExceptHookArgs] = []
        orig_hook = threading.excepthook

        def _capture(args: threading.ExceptHookArgs) -> None:
            thread_errors.append(args)

        threading.excepthook = _capture
        workers: list[threading.Thread] = []
        try:
            for i in range(5):
                t = THEMES[i % len(THEMES)]
                theme.apply_dark_theme(self.root, theme_name=t)
                win = AIPhotoEnhancerWindow(self.root, default_output_dir=self.td_path, probe_hardware=True)
                win.withdraw()
                if win._probe_worker is not None:
                    workers.append(win._probe_worker)
                # Close immediately before background probe finishes
                win.destroy()
                self.root.update_idletasks()

            for w in workers:
                w.join(timeout=15.0)
                self.assertFalse(w.is_alive(), "Enhancer probe worker thread did not exit cleanly")
        finally:
            threading.excepthook = orig_hook

        if thread_errors:
            details = "; ".join(f"{type(e.exc_value).__name__}: {e.exc_value}" for e in thread_errors)
            self.fail(f"Background thread exceptions detected during immediate close: {details}")

    def test_04_roi_and_weights_dialogs_all_three_themes(self) -> None:
        vid = self.td_path / "roi_sample.mp4"
        _write_synthetic_video(vid, frames=2, w=320, h=240, fps=25.0)
        weights = {k: 1.0 / len(WEIGHT_KEYS) for k in WEIGHT_KEYS}

        for t in THEMES:
            theme.apply_dark_theme(self.root, theme_name=t)
            p = theme.get_theme_palette()

            roi_dlg = _ROISelectorDialog(self.root, vid, existing_roi=(0.1, 0.1, 0.9, 0.9))
            roi_dlg.withdraw()
            roi_dlg.update_idletasks()
            try:
                self.assertEqual(str(roi_dlg.cget("bg")).lower(), p["bg_root"].lower())
                self.assertEqual(str(roi_dlg._canvas.cget("bg")).lower(), p["canvas_bg"].lower())
                self.assertEqual(str(roi_dlg._canvas.cget("highlightbackground")).lower(), p["border"].lower())
                self.assertEqual(roi_dlg._accent_hex.lower(), p["accent"].lower())
            finally:
                roi_dlg.destroy()

            wdlg = _WeightsDialog(self.root, weights)
            wdlg.withdraw()
            wdlg.update_idletasks()
            try:
                self.assertEqual(str(wdlg.cget("bg")).lower(), p["bg_root"].lower())
            finally:
                wdlg.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
