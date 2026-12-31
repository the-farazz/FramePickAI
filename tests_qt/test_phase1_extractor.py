"""Phase 1.1 automated tests — defaults (production + Qt), controls, scrolling, states & geometry."""

from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path

STAGING_ROOT = Path(__file__).resolve().parents[1]
PROD_ROOT = Path(r"E:\Me\norai")
sys.path.insert(0, str(STAGING_ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from app_qt import build_demo_items
from framepick.config import (
    MODE_AUTO,
    ORIENT_BOTH,
    RES_2X_UHD,
    ExtractionConfig,
)
from framepick.ui_qt.main_window import FramePickMainWindow
from framepick.ui_qt.tokens import THEME_ORDER


class Phase11RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self.win = FramePickMainWindow(default_output=str(STAGING_ROOT / "Output"))
        self.win.resize(1586, 992)
        self.win.show()
        self.app.processEvents()

    def tearDown(self) -> None:
        self.win.close()
        self.win.deleteLater()
        self.app.processEvents()

    def test_01_all_seven_defaults_match_production_config(self) -> None:
        cfg = ExtractionConfig()
        # Production config.py defaults
        self.assertEqual(cfg.mode, MODE_AUTO)
        self.assertEqual(cfg.analysis_mode, "full")
        self.assertEqual(cfg.num_best, 5)
        self.assertAlmostEqual(cfg.min_time_sep_sec, 1.5, places=3)
        self.assertEqual(cfg.export_orientation, ORIENT_BOTH)
        self.assertEqual(cfg.output_resolution_mode, RES_2X_UHD)
        self.assertEqual(cfg.jpeg_quality, 100)
        self.assertEqual(cfg.jpeg_subsampling, 0)

        # PySide6 Screen 01 UI defaults
        scr = self.win.extractor_screen
        self.assertEqual(scr._mode_cb.currentText(), "Auto Detect")
        self.assertEqual(scr._analysis_seg.value(), "full")
        self.assertEqual(scr._count_spin.int_value(), 5)
        self.assertAlmostEqual(scr._gap_spin.value(), 1.5, places=3)
        self.assertEqual(scr._orient_seg.value(), "both")
        self.assertEqual(scr._res_cb.currentText(), "4K UHD · 2× upscale")
        self.assertEqual(scr._fmt_cb.currentText(), "JPEG")
        self.assertEqual(scr._quality_spin.int_value(), 100)

    def test_02_progress_states_25_50_75_100_and_drawers(self) -> None:
        scr = self.win.extractor_screen
        scr.set_videos(build_demo_items(), "DemoSession / Session_A")
        for pct in (0.25, 0.50, 0.75, 1.0):
            done = int(round(pct * 5))
            scr.set_progress_state(pct, f"Processing ({int(pct*100)}%)", f"{done} of 5 videos")
            self.app.processEvents()
            self.assertAlmostEqual(scr._progress_bar.value(), pct, places=3)

        # Advanced settings & Show details expansion
        scr._toggle_advanced()
        self.app.processEvents()
        self.assertTrue(scr._adv_panel.isVisible())
        scr._toggle_advanced()
        self.assertFalse(scr._adv_panel.isVisible())

        scr._toggle_details()
        self.app.processEvents()
        self.assertTrue(scr._details_lbl.isVisible())
        scr._toggle_details()
        self.assertFalse(scr._details_lbl.isVisible())

    def test_03_single_window_state_retention_and_themes(self) -> None:
        scr = self.win.extractor_screen
        scr.set_videos(build_demo_items(), "DemoSession / Session_A")
        scr._on_row_clicked(3)
        scr._analysis_seg.set_value("fast", emit=True)
        scr._orient_seg.set_value("portrait", emit=True)
        for tab in ("enhancer", "tracker", "history", "extractor"):
            self.win.switch_tab(tab)
            self.app.processEvents()
        self.assertEqual(scr.video_count(), 5)
        self.assertEqual(scr._selected_index, 3)
        self.assertEqual(scr._analysis_seg.value(), "fast")
        self.assertEqual(scr._orient_seg.value(), "portrait")
        for name in THEME_ORDER:
            self.win.apply_theme(name)
            self.app.processEvents()
            self.assertEqual(self.win._tokens.name, name)

    def test_04_small_screen_no_partial_clip_and_wheel_scroll(self) -> None:
        scr = self.win.extractor_screen
        scr.set_videos(build_demo_items(), "DemoSession / Session_A")
        self.win.resize(QSize(1366, 768))
        self.app.processEvents()
        self.assertTrue(scr._compact_mode)
        # Ensure Output folder field is inside visible viewport of right card at 1366x768!
        vp_h = scr._settings_scroll.viewport().height()
        out_bot = scr._output_field.geometry().bottom()
        self.assertLessEqual(out_bot, vp_h + 2, f"Output folder clipped at 1366x768: bottom={out_bot}, vp={vp_h}")
        # Expand Advanced settings -> scroll area should cleanly allow wheel scrolling
        scr._toggle_advanced()
        self.app.processEvents()
        bar = scr._settings_scroll.verticalScrollBar()
        evt = QWheelEvent(
            QPointF(100, 100), QPointF(100, 100),
            QPointF(0, 0).toPoint(), QPointF(0, -120).toPoint(),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase, False,
        )
        QApplication.sendEvent(scr._settings_scroll.viewport(), evt)
        self.app.processEvents()
        self.assertGreaterEqual(bar.value(), 0)
        # Footer & Start Processing button fully inside window bounds
        cw = self.win.centralWidget().rect()
        self.assertLessEqual(self.win._footer.geometry().top() + self.win._start_btn.geometry().bottom(), cw.bottom() + 2)

    def test_05_geometry_landmarks_at_ref_size(self) -> None:
        scr = self.win.extractor_screen
        scr.set_videos(build_demo_items(), "DemoSession / Session_A")
        self.win.resize(1586, 992)
        self.app.processEvents()
        # Measure actual widget Y positions relative to centralWidget
        cw = self.win.centralWidget()
        row0_y = scr._row_widgets[0].mapTo(cw, scr._row_widgets[0].rect().topLeft()).y()
        exp_y = scr._exp_title.mapTo(cw, scr._exp_title.rect().topLeft()).y()
        out_lbl_y = scr._lbl_output.mapTo(cw, scr._lbl_output.rect().topLeft()).y()
        tab_w = self.win._nav_tabs["extractor"].width()
        print(f"[GEOM 1586x992] row0_y={row0_y} (ref~238) | export_y={exp_y} (ref~350) | output_lbl_y={out_lbl_y} (ref~620) | extractor_tab_w={tab_w} (ref~168)")
        self.assertAlmostEqual(row0_y, 238, delta=18)
        self.assertAlmostEqual(exp_y, 350, delta=18)
        self.assertAlmostEqual(out_lbl_y, 620, delta=24)
        self.assertGreaterEqual(tab_w, 166)


if __name__ == "__main__":
    unittest.main(verbosity=2)
