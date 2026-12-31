"""Full end-to-end integration & regression tests for all 6 PySide6 screens.

Runs strictly against isolated temp directories and a temp copy of processing_history.db.
Never modifies production code, database, models, photos, or videos.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

STAGING_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STAGING_ROOT))

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from framepick.config import ExtractionConfig, MODE_AUTO, ORIENT_BOTH, RES_2X_UHD
from framepick.enhancer.engine import (
    MODE_FULL_LENGTH_PORTRAIT,
    EnhancementConfig,
    PhotoEnhancerEngine,
)
from framepick.pipeline import FramePickPipeline
from framepick.ui_qt.dialogs import WeightsDialog
from framepick.ui_qt.main_window import FramePickMainWindow
from framepick.ui_qt.screens.gallery_screen import CompareDialog, FaceZoomDialog, GalleryFrameData
from framepick.ui_qt.screens.processing_screen import QueueItemState
from framepick.ui_qt.tokens import THEME_ORDER, get_tokens

PROD_DB = Path(r"E:\Me\norai\.cache\processing_history.db")


def _app() -> QApplication:
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_synthetic_video(path: Path, frames: int = 18, w: int = 640, h: int = 360) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, 12.0, (w, h))
    assert vw.isOpened()
    for i in range(frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        cx = int(w * (0.35 + 0.3 * (i / max(1, frames - 1))))
        cy = h // 2
        cv2.rectangle(img, (0, 0), (w, h), (40 + (i * 3) % 40, 34, 48), -1)
        cv2.circle(img, (cx, cy), 68, (180, 145, 118), -1)
        cv2.circle(img, (cx - 22, cy - 12), 8, (30, 26, 26), -1)
        cv2.circle(img, (cx + 22, cy - 12), 8, (30, 26, 26), -1)
        cv2.ellipse(img, (cx, cy + 20), (18, 8), 0, 0, 180, (120, 50, 55), 3)
        cv2.putText(img, f"TEST F{i}", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
        vw.write(img)
    vw.release()


class Phase3FullAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _app()

    def test_01_all_six_screens_populated_db_and_themes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_copy = Path(td) / "history_copy.db"
            if PROD_DB.is_file():
                shutil.copy2(PROD_DB, db_copy)
            win = FramePickMainWindow(
                default_output=td,
                history_db_path=db_copy if db_copy.is_file() else None,
                check_recovery=False,
            )
            try:
                # Zero placeholder stubs!
                self.assertIsNotNone(win.extractor_screen)
                self.assertIsNotNone(win.enhancer_screen)
                self.assertIsNotNone(win.tracker_screen)
                self.assertIsNotNone(win.history_screen)
                self.assertIsNotNone(win.gallery_screen)
                self.assertIsNotNone(win.processing_screen)

                if db_copy.is_file():
                    self.assertGreaterEqual(len(win.history_screen._batches), 5)
                    self.assertGreaterEqual(len(win.history_screen._videos), 500)
                    self.assertGreaterEqual(len(win.tracker_screen._entries), 40)

                # Switch through every screen & verify dynamic footer
                for tab, expected_cta in (
                    ("extractor", "Start Processing"),
                    ("enhancer", "Start Enhancement"),
                    ("tracker", "Process remaining"),
                    ("history", "View individual videos"),
                ):
                    win.switch_tab(tab)
                    self.app.processEvents()
                    self.assertIn(expected_cta, win._start_btn._label_text)

                # Nested Extractor subviews
                win.show_extractor_subview("processing")
                win.processing_screen.set_queue([QueueItemState("A.MOV", "Processing"), QueueItemState("B.MOV", "Pending")], "Demo")
                win.processing_screen.set_drive_alert("Source drive disconnected (test)")
                self.assertTrue(win.processing_screen._drive_bar.isVisibleTo(win.processing_screen))
                win.processing_screen.set_drive_alert("")
                self.assertFalse(win.processing_screen._drive_bar.isVisibleTo(win.processing_screen))

                win.show_extractor_subview("gallery")
                rgb = np.full((360, 640, 3), (110, 80, 90), dtype=np.uint8)
                win.gallery_screen.load_frames(
                    "DEMO.MOV",
                    [
                        GalleryFrameData(10, 0.4, 94, True, rgb=rgb, face_boxes=[(200, 100, 320, 220)]),
                        GalleryFrameData(25, 1.0, 85, False, rgb=rgb),
                    ],
                )
                self.assertEqual(win.gallery_screen.selected_count(), 1)
                self.assertIn("Export selected (1)", win._start_btn._label_text)

                # Apply all 3 themes across all 6 screens
                for th in THEME_ORDER:
                    win.apply_theme(th)
                    self.app.processEvents()
            finally:
                win.close()

    def test_02_dialogs_and_config_builder(self) -> None:
        win = FramePickMainWindow()
        try:
            cfg = win.extractor_screen.build_extraction_config()
            self.assertEqual(cfg.mode, MODE_AUTO)
            self.assertEqual(cfg.export_orientation, ORIENT_BOTH)
            self.assertEqual(cfg.output_resolution_mode, RES_2X_UHD)
            self.assertEqual(cfg.jpeg_quality, 100)

            wd = WeightsDialog(win, {"sharpness": 0.4, "camera_facing": 0.2, "eyes_open": 0.2, "motion_stability": 0.1, "expression": 0.05, "exposure": 0.05}, tokens=get_tokens())
            wd._apply()
            self.assertAlmostEqual(sum(wd.result_weights.values()), 1.0, places=5)

            rgb = np.full((240, 320, 3), (90, 90, 120), dtype=np.uint8)
            fz = FaceZoomDialog(win, "F1", rgb, [(80, 60, 160, 140)], tokens=get_tokens())
            cmpd = CompareDialog(win, "F1", rgb, "F2", rgb, tokens=get_tokens())
            fz.close()
            cmpd.close()
        finally:
            win.close()

    def test_03_real_video_extraction_pipeline_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vid = root / "NWV_9001.MP4"
            out = root / "Out"
            _make_synthetic_video(vid, frames=18, w=640, h=360)
            cfg = ExtractionConfig(
                output_dir=out,
                mode=MODE_AUTO,
                num_best=2,
                num_alternatives=1,
                min_time_sep_sec=0.3,
                analysis_mode="full",
                export_format="jpeg",
                jpeg_quality=100,
                output_resolution_mode=RES_2X_UHD,
                export_orientation=ORIENT_BOTH,
            )
            pipe = FramePickPipeline(config=cfg)
            try:
                results = pipe.process_batch([vid])
            finally:
                pipe.close()
            self.assertEqual(len(results), 1)
            res = results[0]
            self.assertFalse(res.error)
            self.assertGreaterEqual(len(res.best_candidates), 1)
            c0 = res.best_candidates[0]
            self.assertIsNotNone(c0.exported_path)
            self.assertTrue(c0.exported_path.is_file())
            with Image.open(c0.exported_path) as im:
                self.assertGreaterEqual(im.width, 1280)
                print(f"REAL_EXTRACT_LAND={im.width}x{im.height} ({c0.exported_path.name})")
            if c0.portrait_exported_path and c0.portrait_exported_path.is_file():
                with Image.open(c0.portrait_exported_path) as pim:
                    print(f"REAL_EXTRACT_PORT={pim.width}x{pim.height} ({c0.portrait_exported_path.name})")
                    self.assertEqual(pim.size, (2160, 3240))

    def test_04_real_realesrgan_inference_isolated(self) -> None:
        """Invoke actual Real-ESRGAN x4plus ONNX inference read-only against prod models."""
        import json
        import subprocess
        enh_py = Path(r"E:\Me\norai\.venv-enhancer\Scripts\python.exe")
        models_dir = Path(r"E:\Me\norai\models\realesrgan")
        if not enh_py.is_file() or not (models_dir / "RealESRGAN_x4plus_tile256.onnx").is_file():
            self.skipTest("Enhancer venv or ONNX model unavailable")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in.png"
            out = root / "out.png"
            arr = np.full((256, 256, 3), (88, 52, 62), dtype=np.uint8)
            cv2.circle(arr, (128, 100), 46, (190, 152, 128), -1)
            cv2.rectangle(arr, (50, 160), (206, 248), (150, 42, 48), -1)
            cv2.imwrite(str(inp), arr)

            code = (
                "import sys, json, cv2; from pathlib import Path; "
                f"sys.path.insert(0, r'{STAGING_ROOT}'); "
                "from framepick.enhancer.worker import TiledRealESRGANRunner; "
                f"bgr = cv2.imread(r'{inp}'); "
                f"r = TiledRealESRGANRunner(models_dir=Path(r'{models_dir}')); "
                "out_bgr, meta = r.enhance_bgr(bgr, 'RealESRGAN_x4plus'); "
                f"cv2.imwrite(r'{out}', out_bgr); "
                "print('META_JSON:' + json.dumps(meta))"
            )
            cp = subprocess.run([str(enh_py), "-c", code], capture_output=True, text=True, timeout=180)
            self.assertEqual(cp.returncode, 0, f"Worker stderr:\n{cp.stderr}\n{cp.stdout}")
            self.assertTrue(out.is_file())
            with Image.open(out) as im:
                self.assertEqual(im.size, (1024, 1024))
            line = [ln for ln in cp.stdout.splitlines() if ln.startswith("META_JSON:")][-1]
            meta = json.loads(line[len("META_JSON:"):])
            print(f"REAL_ESRGAN_OK: model=RealESRGAN_x4plus | accel={meta.get('acceleration')} | out=1024x1024 | sec={meta.get('inference_sec')}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
