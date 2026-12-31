"""Production end-to-end verification: Enhancer UI (Real-ESRGAN x4plus 80%) + Drive recovery.

Runs directly inside production E:\\Me\\norai\\.venv with zero PYTHONPATH overrides or staging paths.
Strictly uses isolated temporary directories and synthetic test imagery.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from framepick.drive_monitor import DriveWaitController
from framepick.enhancer.engine import MODE_FULL_LENGTH_PORTRAIT
from framepick.ui_qt.backend_bridge import ExtractionWorker
from framepick.ui_qt.main_window import FramePickMainWindow


def _app() -> QApplication:
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class ProductionVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _app()

    def _wait_until(self, pred, timeout_sec: float = 90.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_sec:
            self.app.processEvents()
            if pred():
                return True
            time.sleep(0.05)
        return pred()

    def test_01_enhancer_ui_full_realesrgan_x4plus_80_auto_preview(self) -> None:
        """Full PhotoEnhancerEngine workflow through PySide6 EnhancerScreen."""
        with tempfile.TemporaryDirectory(prefix="fp_prod_enh_") as td:
            root = Path(td)
            inp = root / "DSCP99001.JPG"
            out_dir = root / "Out"
            # Clean synthetic portrait (240x360 -> exact 2160x3240 target via RealESRGAN_x4plus)
            arr = np.full((360, 240, 3), (84, 52, 60), dtype=np.uint8)
            cv2.circle(arr, (120, 118), 48, (188, 152, 128), -1)
            cv2.rectangle(arr, (38, 190), (202, 344), (146, 42, 48), -1)
            cv2.imwrite(str(inp), arr, [cv2.IMWRITE_JPEG_QUALITY, 95])

            win = FramePickMainWindow(default_output=str(out_dir), history_db_path=None, check_recovery=False)
            try:
                es = win.enhancer_screen
                win.switch_tab("enhancer")
                es.set_photos([inp])
                es.apply_preset(MODE_FULL_LENGTH_PORTRAIT, 80, False)
                self.assertEqual(es.current_mode(), MODE_FULL_LENGTH_PORTRAIT)
                self.assertEqual(es.strength_value(), 80)
                self.assertFalse(es.use_provenance())

                es.start_enhancement()
                self.assertTrue(es.is_running())
                finished = self._wait_until(lambda: not es.is_running(), timeout_sec=120.0)
                self.assertTrue(finished, "Enhancement did not finish in 120s")
                self.assertEqual(es.completed_count(), 1)
                # Automatic saved preview must load without extra clicks or duplicate inference
                saved_ok = self._wait_until(lambda: es.preview_mode() == "saved", timeout_sec=15.0)
                self.assertTrue(saved_ok, f"Expected saved preview, got mode={es.preview_mode()} badge={es.badge_text()}")
                self.assertIn("Saved output", es.badge_text())
                self.assertEqual(es.inference_call_count(), 1)

                expected_out = out_dir / "Enhanced" / "Portrait" / "DSCP99001.JPG"
                self.assertTrue(expected_out.is_file(), f"Missing output: {expected_out}")
                with Image.open(expected_out) as im:
                    self.assertEqual(im.size, (2160, 3240))
                print(f"PROD_UI_ENH_OK: {expected_out.name} | 2160x3240 | badge={es.badge_text()} | inf_calls={es.inference_call_count()}")
            finally:
                win.close()

    def test_02_drive_disconnect_and_recovery_controls_wired(self) -> None:
        """Verify DriveWaitController Retry/Skip/ChangeSource/Cancel signals through PySide6 UI."""
        win = FramePickMainWindow(history_db_path=None, check_recovery=False)
        try:
            ctrl = DriveWaitController(poll_interval_sec=5.0)
            worker = ExtractionWorker(config=None, video_paths=[])
            worker.attach_drive_controller(ctrl)
            win.bridge._worker = worker  # controlled isolated injection

            win.show_extractor_subview("processing")
            win.processing_screen.set_drive_alert("Source drive G: disconnected. Waiting for reconnection.")
            self.assertTrue(win.processing_screen._drive_bar.isVisibleTo(win.processing_screen))

            # Retry trigger
            win.processing_screen.drive_retry_requested.emit()
            self.assertEqual(ctrl._action, "retry")
            self.assertTrue(ctrl._wakeup.is_set())

            # Skip trigger
            win.processing_screen.drive_skip_requested.emit()
            self.assertEqual(ctrl._action, "skip")

            # Change source trigger
            fake_new = Path(r"E:\Relocated\NWV_9999.MOV")
            win.bridge.drive_change_source(fake_new)
            self.assertEqual(ctrl._action, "change_source")
            self.assertEqual(ctrl._new_source_path, fake_new)

            # Controlled simulated disconnect -> reconnect wait loop test
            attempts = {"n": 0}
            def _sim_check(_p: Path) -> tuple[bool, str]:
                attempts["n"] += 1
                return (attempts["n"] >= 2, "Reconnected" if attempts["n"] >= 2 else "Disconnected")
            ctrl2 = DriveWaitController(poll_interval_sec=0.05)
            status, _p = ctrl2.wait_for_reconnection(
                kind="source",
                target_path=Path(r"G:\Sim\NWV_0001.MOV"),
                check_fn=_sim_check,
            )
            self.assertEqual(status, "reconnected")
            self.assertGreaterEqual(attempts["n"], 2)

            # Cancel trigger
            win.processing_screen.drive_cancel_requested.emit()
            self.assertTrue(worker._cancel_event.is_set())

            # Clear banner
            win.processing_screen.set_drive_alert("")
            self.assertFalse(win.processing_screen._drive_bar.isVisibleTo(win.processing_screen))
            print("PROD_DRIVE_RECOVERY_UI_OK: retry/skip/change_source/reconnect/cancel verified")
        finally:
            win.bridge._worker = None
            win.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
