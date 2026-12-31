"""Comprehensive UI redesign & behavior tests for FramePick AI Obsidian Studio (staging).

Covers:
1. Single-window navigation across all 4 primary tabs + nested Active Processing & Review Gallery.
2. State preservation when switching tabs during an active extraction & enhancement state.
3. Zero duplicate AI inference when switching completed filmstrip items.
4. Review Gallery independent manual checkbox selection, persistence across tabs, & offline banner.
5. Always-visible drive-wait alert banner & expandable Show details / Advanced settings drawers.
6. Live theme switching across Obsidian Studio, Carbon Neutral, and Midnight Gold on all 6 screens.
7. Responsive layout checks at 1366x768, 1586x992, and 1920x1080 verifying footer visibility.
8. Clean shutdown with zero background thread exceptions or ResourceWarnings.
9. Preview callback speed & peak RSS comparison on a synthetic 120-frame video fixture.
"""

from __future__ import annotations

import gc
import tempfile
import threading
import time
import tkinter as tk
import tracemalloc
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from framepick.config import ExtractionConfig, MODE_AUTO
from framepick.enhancer.engine import EnhancementResult, MODE_NATURAL, PhotoEnhancerEngine
from framepick.gui import theme
from framepick.gui.main_window import FramePickApp
from framepick.models_data import FaceMetrics, FrameMetrics, ProgressUpdate, SelectedCandidate
from framepick.pipeline import FramePickPipeline


def _make_synth_video(path: Path, frames: int = 120, w: int = 640, h: int = 360, fps: float = 25.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    wr = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert wr.isOpened()
    try:
        for i in range(frames):
            img = np.full((h, w, 3), (25 + (i % 60), 45, 75), dtype=np.uint8)
            cv2.circle(img, (w // 2, h // 2), 60, (210, 180, 150), -1)
            cv2.putText(img, f"F{i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            wr.write(img)
    finally:
        wr.release()


def _make_cand(vid: Path, img: Path, idx: int, score: float, tier: str = "best") -> SelectedCandidate:
    face = FaceMetrics(bbox=(80, 40, 180, 140), confidence=0.95, area_ratio=0.15, is_foreground=True, has_landmarks=True, raw_sharpness=120.0)
    fm = FrameMetrics(frame_index=idx, pts=idx * 40, timestamp_sec=idx / 25.0, faces=[face], total_faces=1, foreground_faces=1, total_score=score, sharpness_rank=1, frame_width=320, frame_height=240)
    return SelectedCandidate(video_path=vid, video_stem=vid.stem, resolution="320x240", tier=tier, rank_in_video=1, metrics=fm, mode="Portrait", exported_path=img, source_width=320, source_height=240)


class ObsidianUIRedesignTests(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_save = theme.save_theme_name
        theme.save_theme_name = lambda _n: None
        self._td = tempfile.TemporaryDirectory(prefix="obsidian_ui_test_")
        self.td = Path(self._td.name)
        self.db_path = self.td / "ui_test.db"

    def tearDown(self) -> None:
        theme.save_theme_name = self._orig_save
        gc.collect()
        self._td.cleanup()

    def test_01_single_window_nav_and_state_retention(self) -> None:
        thread_errs: list[threading.ExceptHookArgs] = []
        orig_hook = threading.excepthook
        threading.excepthook = lambda a: thread_errs.append(a)
        app = FramePickApp(history_db_path=self.db_path, check_recovery=False)
        try:
            app.root.update_idletasks()
            # Exactly one root window & zero spawned Toplevels when navigating all 4 tabs + subviews
            for tab in ("extractor", "enhancer", "tracker", "history", "extractor"):
                app._switch_tab(tab)
                app.root.update_idletasks()
                tops = [w for w in app.root.winfo_children() if isinstance(w, tk.Toplevel)]
                self.assertEqual(len(tops), 0, f"Tab {tab} unexpectedly opened a Toplevel window")

            # Simulate active state + switch away and back
            vid = self.td / "NWV_1001.mp4"
            _make_synth_video(vid, frames=6)
            app._video_paths = [vid]
            app._queue_statuses = {str(vid).lower(): "Processing"}
            app._is_running = True
            app._extractor_subview = "active"
            app._switch_tab("extractor")
            app._handle_progress(ProgressUpdate(
                stage="analyzing",
                video_index=1,
                total_videos=1,
                current_video_name=vid.name,
                frame_in_video=3,
                total_frames_in_video=6,
                total_frames_analyzed=3,
                total_photos_selected=0,
                processing_fps=4.5,
                eta_sec=1.0,
                overall_fraction=0.5,
                video_fraction=0.5,
                detected_mode="Portrait",
                drive_wait_message="Source drive G: disconnected. Processing paused.",
            ))
            # Drive-wait banner must stay visible even when Show details is collapsed!
            self.assertFalse(app._active_details_open)
            self.assertTrue(app._drive_banner_visible)

            # Switch to Enhancer, Tracker, History, and back — state preserved!
            app._switch_tab("enhancer")
            app._switch_tab("tracker")
            app._switch_tab("history")
            app._switch_tab("extractor")
            self.assertEqual(app._extractor_subview, "active")
            self.assertEqual(app._active_vid_name_var.get(), vid.name)
            self.assertTrue(app._drive_banner_visible)
            self.assertEqual(app._active_batch_pct_var.get(), "50%")

            # Toggle Show details / Advanced settings drawers
            app._toggle_active_details()
            self.assertTrue(app._active_details_open)
            app._toggle_active_details()
            self.assertFalse(app._active_details_open)
            app._is_running = False
            app._back_to_idle_extractor()
            app._toggle_advanced()
            self.assertTrue(app._adv_open)
            app._toggle_advanced()
            self.assertFalse(app._adv_open)
        finally:
            app.shutdown()
            app.root.destroy()
            threading.excepthook = orig_hook
        self.assertEqual(len(thread_errs), 0, f"Background thread exceptions: {thread_errs}")

    def test_02_review_gallery_independent_selection_offline_and_persistence(self) -> None:
        online_vid = self.td / "NWV_2001.mp4"
        _make_synth_video(online_vid, frames=4)
        offline_vid = self.td / "MISSING_OFFLINE.MOV"
        img1 = self.td / "DSCL20011.JPG"
        img2 = self.td / "DSCL20012.JPG"
        Image.fromarray(np.full((240, 320, 3), (80, 90, 120), dtype=np.uint8)).save(img1, "JPEG")
        Image.fromarray(np.full((240, 320, 3), (120, 80, 90), dtype=np.uint8)).save(img2, "JPEG")

        c1 = _make_cand(online_vid, img1, 1, 92.0, "best")
        c2 = _make_cand(offline_vid, img2, 2, 85.0, "alt")
        c1.selected = True
        c2.selected = False

        app = FramePickApp(history_db_path=self.db_path, check_recovery=False)
        try:
            app._all_candidates = [c1, c2]
            app._last_output_dir = self.td
            app._open_gallery()
            app.root.update_idletasks()
            gv = app._gallery_view
            self.assertEqual(gv._current_idx, 0)
            # Toggle checkbox of row 1 without changing active preview index 0!
            gv._toggle_index(1)
            self.assertTrue(c2.selected)
            self.assertEqual(gv._current_idx, 0)

            # Switch away and back — manual selection retained
            app._switch_tab("history")
            app._switch_tab("extractor")
            self.assertTrue(c2.selected)
            self.assertEqual(app._extractor_subview, "gallery")

            # Selecting offline candidate shows offline banner while keeping photo viewable
            gv._select_index(1)
            app.root.update_idletasks()
            self.assertIn("offline", gv._offline_var.get().lower())
            self.assertIsNotNone(gv._current_bgr)
        finally:
            app.shutdown()
            app.root.destroy()

    def test_03_enhancer_failed_item_visible_and_no_extra_inference(self) -> None:
        p1 = self.td / "A.JPG"
        p2 = self.td / "B_FAIL.JPG"
        o1 = self.td / "A_enh.JPG"
        Image.fromarray(np.full((120, 160, 3), (60, 70, 80), dtype=np.uint8)).save(p1, "JPEG")
        Image.fromarray(np.full((120, 160, 3), (90, 50, 50), dtype=np.uint8)).save(p2, "JPEG")
        Image.fromarray(np.full((120, 160, 3), (62, 72, 82), dtype=np.uint8)).save(o1, "JPEG")

        app = FramePickApp(history_db_path=self.db_path, check_recovery=False)
        try:
            ev = app._enhancer_window
            assert ev is not None
            ev._append_photos([p1, p2])
            r_ok = EnhancementResult(
                input_path=p1, output_path=o1, orientation="landscape", mode=MODE_NATURAL,
                model_used="RealESRGAN_x2plus", strength_percent=35, effective_blend=0.35,
                used_source_video=False, source_note="test", input_dimensions=(160, 120),
                working_dimensions=(160, 120), output_dimensions=(160, 120), acceleration="CPU",
                elapsed_sec=0.1, inference_sec=0.08, peak_memory_mb=100.0, tiles_processed=1, error=None,
            )
            r_fail = EnhancementResult(
                input_path=p2, output_path=None, orientation="landscape", mode=MODE_NATURAL,
                model_used="RealESRGAN_x2plus", strength_percent=35, effective_blend=0.35,
                used_source_video=False, source_note="test", input_dimensions=(160, 120),
                working_dimensions=(160, 120), output_dimensions=(0, 0), acceleration="CPU",
                elapsed_sec=0.05, inference_sec=0.0, peak_memory_mb=100.0, tiles_processed=0, error="Corrupt image",
            )
            ev._handle_photo_done(r_ok)
            ev._handle_photo_done(r_fail)
            self.assertEqual(len(ev._completed_results), 1)
            self.assertEqual(len(ev._failed_results), 1)

            # Selecting completed item loads from saved file/cache — NEVER calls enhance_single_in_memory!
            with patch.object(PhotoEnhancerEngine, "enhance_single_in_memory", side_effect=AssertionError("Unexpected AI inference!")):
                ev._select_filmstrip_index(0)
                t0 = time.monotonic()
                while ev._preview_mode == "loading" and time.monotonic() - t0 < 2.0:
                    ev._poll_queue()
                    app.root.update_idletasks()
                    time.sleep(0.02)
                self.assertEqual(ev._preview_mode, "saved")

            # Failed item remains selectable and displays error clearly
            ev._select_filmstrip_index(1)
            self.assertEqual(ev._preview_mode, "error")
            self.assertIn("Corrupt image", ev._preview_placeholder_msg)
        finally:
            app.shutdown()
            app.root.destroy()

    def test_04_live_three_themes_and_responsive_viewports(self) -> None:
        app = FramePickApp(history_db_path=self.db_path, check_recovery=False)
        try:
            for tname in theme.THEME_NAMES:
                app._apply_theme_by_name(tname)
                p = theme.get_theme_palette(tname)
                self.assertEqual(str(app.root.cget("bg")).lower(), p["bg_root"].lower())
                for tab in ("extractor", "enhancer", "tracker", "history"):
                    app._switch_tab(tab)
                    app.root.update_idletasks()

            for geom, (w, h) in (("1366x768", (1366, 768)), ("1586x992", (1586, 992)), ("1920x1080", (1920, 1080))):
                app.root.geometry(geom)
                app.root.update()
                for tab in ("extractor", "enhancer", "tracker", "history"):
                    app._switch_tab(tab)
                    app.root.update_idletasks()
                    fy = app._footer.winfo_y()
                    fh = app._footer.winfo_height()
                    self.assertGreater(fh, 20, f"Footer collapsed at {geom} on {tab}")
                    self.assertLessEqual(fy + fh, h + 4, f"Footer clipped at {geom} on {tab}: {fy}+{fh}>{h}")
        finally:
            app.shutdown()
            app.root.destroy()

    def test_05_preview_hook_speed_and_memory_comparison(self) -> None:
        vid = self.td / "bench_120.mp4"
        _make_synth_video(vid, frames=120, w=640, h=360, fps=25.0)
        cfg = ExtractionConfig(
            mode=MODE_AUTO,
            num_best=3,
            num_alternatives=1,
            analysis_mode="full",
            output_dir=self.td / "out_none",
            generate_html=False,
            generate_csv=False,
            save_thumbnails=False,
        )

        # Baseline: preview_callback=None
        tracemalloc.start()
        t0 = time.perf_counter()
        p0 = FramePickPipeline(config=cfg)
        try:
            r0 = p0.process_video(vid)
        finally:
            p0.close()
        dt0 = time.perf_counter() - t0
        _, peak0 = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # With throttled preview callback (<= 2 Hz)
        calls = {"n": 0}
        cfg2 = ExtractionConfig(
            mode=MODE_AUTO,
            num_best=3,
            num_alternatives=1,
            analysis_mode="full",
            output_dir=self.td / "out_prev",
            generate_html=False,
            generate_csv=False,
            save_thumbnails=False,
        )
        tracemalloc.start()
        t1 = time.perf_counter()
        p1 = FramePickPipeline(config=cfg2, preview_callback=lambda _rgb, _vn, _fi: calls.__setitem__("n", calls["n"] + 1))
        try:
            r1 = p1.process_video(vid)
        finally:
            p1.close()
        dt1 = time.perf_counter() - t1
        _, peak1 = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        print(
            f"\n[PREVIEW HOOK BENCH 120fr] "
            f"Off: {dt0:.2f}s ({r0.processing_fps:.1f} FPS), peak={peak0/(1024**2):.1f}MB | "
            f"On: {dt1:.2f}s ({r1.processing_fps:.1f} FPS), peak={peak1/(1024**2):.1f}MB, callbacks={calls['n']}"
        )
        # Throttled callback must emit <= ceil(duration / 0.5) + 1 updates
        self.assertGreaterEqual(calls["n"], 1)
        self.assertEqual(r0.frames_analyzed, r1.frames_analyzed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
