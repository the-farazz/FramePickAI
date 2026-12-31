"""Phase 2 regression tests for Screen 02 (AI Photo Enhancer) + Screen 01 minor fixes."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

STAGING_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STAGING_ROOT))

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from framepick.ui_qt.main_window import FramePickMainWindow
from framepick.ui_qt.screens.enhancer_screen import (
    DEFAULT_BLEND_STRENGTH,
    MODE_COMPRESSION_REDUCTION,
    MODE_FULL_LENGTH_PORTRAIT,
    MODE_NATURAL,
    MODE_STRONG,
    PreviewPairCache,
    load_saved_preview_pair,
)
from framepick.ui_qt.tokens import THEME_ORDER
from framepick.ui_qt.widgets import VideoItemData


@dataclass
class _StubResult:
    input_path: Path
    output_path: Optional[Path]
    orientation: str
    mode: str
    model_used: str
    strength_percent: int
    effective_blend: float
    used_source_video: bool
    source_note: str
    input_dimensions: tuple[int, int]
    working_dimensions: tuple[int, int]
    output_dimensions: tuple[int, int]
    acceleration: str
    elapsed_sec: float
    inference_sec: float
    peak_memory_mb: float
    tiles_processed: int
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.output_path is not None and not self.error


def _app() -> QApplication:
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_photo(path: Path, w: int, h: int, color: tuple[int, int, int]) -> None:
    arr = np.full((h, w, 3), color, dtype=np.uint8)
    arr[::16, :, :] = np.clip(arr[::16, :, :].astype(np.int32) + 35, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, format="JPEG", quality=95)


class Phase2EnhancerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _app()

    def _wait_until(self, pred, timeout_sec: float = 4.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_sec:
            self.app.processEvents()
            if pred():
                return True
            time.sleep(0.02)
        return pred()

    def test_01_installed_defaults_and_modes_preserved(self) -> None:
        win = FramePickMainWindow()
        try:
            es = win.enhancer_screen
            self.assertEqual(es.current_mode(), MODE_NATURAL)
            self.assertEqual(es.strength_value(), DEFAULT_BLEND_STRENGTH)
            self.assertEqual(DEFAULT_BLEND_STRENGTH, 35)
            self.assertTrue(es.use_provenance())
            self.assertEqual(
                [es._mode_cb.itemText(i) for i in range(es._mode_cb.count())],
                [
                    MODE_NATURAL,
                    MODE_FULL_LENGTH_PORTRAIT,
                    MODE_COMPRESSION_REDUCTION,
                    MODE_STRONG,
                ],
            )
            self.assertEqual(es._model_val_lbl.text(), "Real-ESRGAN x2plus")

            # Explicit preferred bridal preset updates model & controls cleanly
            es.apply_preset(MODE_FULL_LENGTH_PORTRAIT, 80, False)
            self.assertEqual(es.current_mode(), MODE_FULL_LENGTH_PORTRAIT)
            self.assertEqual(es._model_val_lbl.text(), "Real-ESRGAN x4plus")
            self.assertEqual(es.strength_value(), 80)
            self.assertFalse(es.use_provenance())

            # Switching back to Natural updates model label back to x2plus
            es._mode_cb.setCurrentText(MODE_NATURAL)
            self.assertEqual(es._model_val_lbl.text(), "Real-ESRGAN x2plus")
        finally:
            win.close()

    def test_02_single_and_multi_saved_preview_zero_duplicate_inference(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp1 = root / "DSCP10011.JPG"
            out1 = root / "Enhanced" / "Portrait" / "DSCP10011.JPG"
            inp2 = root / "DSCL10012.JPG"
            out2 = root / "Enhanced" / "Landscape" / "DSCL10012.JPG"
            inp3 = root / "DSCP10013.JPG"
            out1.parent.mkdir(parents=True, exist_ok=True)
            out2.parent.mkdir(parents=True, exist_ok=True)

            _make_photo(inp1, 240, 360, (40, 50, 140))
            _make_photo(out1, 240, 360, (55, 70, 170))
            _make_photo(inp2, 320, 180, (40, 110, 60))
            _make_photo(out2, 320, 180, (60, 140, 80))
            _make_photo(inp3, 240, 360, (90, 60, 40))

            win = FramePickMainWindow(default_output=str(root))
            try:
                es = win.enhancer_screen
                win.switch_tab("enhancer")
                es.set_photos([inp1, inp2, inp3])
                self.assertEqual(es.photo_count(), 3)
                self.assertEqual(es.inference_call_count(), 0)

                r1 = _StubResult(
                    input_path=inp1,
                    output_path=out1,
                    orientation="Portrait",
                    mode=MODE_NATURAL,
                    model_used="RealESRGAN_x2plus",
                    strength_percent=35,
                    effective_blend=0.35,
                    used_source_video=False,
                    source_note="Direct",
                    input_dimensions=(240, 360),
                    working_dimensions=(120, 180),
                    output_dimensions=(2160, 3240),
                    acceleration="CPU",
                    elapsed_sec=1.2,
                    inference_sec=0.9,
                    peak_memory_mb=120.0,
                    tiles_processed=1,
                )
                r2 = _StubResult(
                    input_path=inp2,
                    output_path=out2,
                    orientation="Landscape",
                    mode=MODE_NATURAL,
                    model_used="RealESRGAN_x2plus",
                    strength_percent=35,
                    effective_blend=0.35,
                    used_source_video=False,
                    source_note="Direct",
                    input_dimensions=(320, 180),
                    working_dimensions=(160, 90),
                    output_dimensions=(3840, 2160),
                    acceleration="CPU",
                    elapsed_sec=1.1,
                    inference_sec=0.8,
                    peak_memory_mb=115.0,
                    tiles_processed=1,
                )
                r3_fail = _StubResult(
                    input_path=inp3,
                    output_path=None,
                    orientation="Portrait",
                    mode=MODE_NATURAL,
                    model_used="RealESRGAN_x2plus",
                    strength_percent=35,
                    effective_blend=0.0,
                    used_source_video=False,
                    source_note="",
                    input_dimensions=(0, 0),
                    working_dimensions=(0, 0),
                    output_dimensions=(0, 0),
                    acceleration="",
                    elapsed_sec=0.0,
                    inference_sec=0.0,
                    peak_memory_mb=0.0,
                    tiles_processed=0,
                    error="Simulated decode error",
                )

                # First completed photo auto-displays saved output with zero inference
                es.register_completed_result(r1, auto_display=True)
                self.assertTrue(self._wait_until(lambda: es.preview_mode() == "saved"))
                self.assertEqual(es.inference_call_count(), 0)
                self.assertIn("Saved output", es.badge_text())
                self.assertEqual(es._dim_val_lbl.text(), "2160 × 3240")

                # Register second completed & third failed
                es.register_completed_result(r2)
                es.register_completed_result(r3_fail)
                self.assertEqual(es.completed_count(), 2)

                # Step to photo 2 (completed)
                es.step_selection(1)
                self.assertTrue(self._wait_until(lambda: es.selected_index() == 1 and es.preview_mode() == "saved"))
                self.assertEqual(es._dim_val_lbl.text(), "3840 × 2160")

                # Step back to photo 1 -> cache HIT, zero extra inference
                prev_hits = es.cache_hits()
                es.step_selection(-1)
                self.assertGreater(es.cache_hits(), prev_hits)
                self.assertIn("Cached", es.badge_text())
                self.assertEqual(es.inference_call_count(), 0)

                # Step to photo 3 (failed) -> graceful error placeholder
                es.select_index(2)
                self.assertEqual(es.preview_mode(), "error")
                self.assertEqual(es.badge_text(), "Failed")
            finally:
                win.close()

    def test_03_cache_bound_and_missing_output_graceful(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = PreviewPairCache(max_entries=2)
            for i in range(4):
                a = root / f"a{i}.jpg"
                b = root / f"b{i}.jpg"
                _make_photo(a, 64, 64, (i * 40, 20, 20))
                _make_photo(b, 64, 64, (i * 40, 40, 40))
                br, ar = load_saved_preview_pair(a, b)
                cache.put(a, b, br, ar)
            self.assertEqual(len(cache), 2)

            with self.assertRaises(FileNotFoundError):
                load_saved_preview_pair(root / "a0.jpg", root / "does_not_exist.jpg")

    def test_04_navigation_state_retention_and_all_themes(self) -> None:
        win = FramePickMainWindow()
        try:
            win.extractor_screen.set_videos(
                [VideoItemData(path="E:/Demo/A.MOV", filename="A.MOV", resolution_text="1920 × 1080", duration_text="01:00")],
                "Demo",
            )
            win.extractor_screen._count_spin.set_value(9)
            win.enhancer_screen.apply_preset(MODE_STRONG, 65, False)

            win.switch_tab("enhancer")
            self.assertEqual(win.current_tab(), "enhancer")
            self.assertEqual(win._open_out_btn._label_text, "Open enhanced folder")
            self.assertEqual(win._start_btn._label_text, "Start Enhancement")

            for theme in THEME_ORDER:
                win.apply_theme(theme)
                self.app.processEvents()

            win.switch_tab("extractor")
            self.assertEqual(win.extractor_screen.video_count(), 1)
            self.assertEqual(win.extractor_screen._count_spin.int_value(), 9)
            self.assertEqual(win._start_btn._label_text, "Start Processing")

            win.switch_tab("enhancer")
            self.assertEqual(win.enhancer_screen.current_mode(), MODE_STRONG)
            self.assertEqual(win.enhancer_screen.strength_value(), 65)
            self.assertFalse(win.enhancer_screen.use_provenance())
        finally:
            win.close()

    def test_05_zoom_sync_pan_and_1366x768_layout(self) -> None:
        win = FramePickMainWindow()
        try:
            # Screen 01 1366x768 Output folder bottom visibility check
            win.resize(1366, 768)
            win.show()
            self.app.processEvents()
            win.switch_tab("extractor")
            self.app.processEvents()
            ex = win.extractor_screen
            vp_h = ex._settings_scroll.viewport().height()
            out_bot = ex._output_field.geometry().bottom()
            self.assertLessEqual(out_bot, vp_h + 2, f"Output folder bottom clipped at 1366x768: {out_bot} > {vp_h}")

            # Screen 02 1366x768 + sync pan check
            win.switch_tab("enhancer")
            self.app.processEvents()
            es = win.enhancer_screen
            es._zoom_seg.set_value("100", emit=True)
            self.assertTrue(es._before_pane._zoom_100)
            self.assertTrue(es._after_pane._zoom_100)
            es._before_pane.pan_changed.emit(0.28, 0.72)
            self.assertAlmostEqual(es._after_pane._pan_cx, 0.28, places=2)
            self.assertAlmostEqual(es._after_pane._pan_cy, 0.72, places=2)
            # Footer primary button stays completely inside window
            sb_geom = win._start_btn.mapTo(win, win._start_btn.rect().bottomRight())
            self.assertLessEqual(sb_geom.x(), win.width())
            self.assertLessEqual(sb_geom.y(), win.height())
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
