r"""FramePick AI by 6A Solutions — PySide6 (Qt 6) Obsidian Studio Desktop Launcher.

Usage:
    .venv\Scripts\python.exe app_qt.py [--demo]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

STAGING_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGING_ROOT))
os.environ.setdefault("TEMP", str(STAGING_ROOT / ".tmp"))
os.environ.setdefault("TMP", str(STAGING_ROOT / ".tmp"))

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication

from framepick.ui_qt.main_window import FramePickMainWindow
from framepick.ui_qt.widgets import VideoItemData


def _make_demo_thumb(seed: int) -> QPixmap:
    """Warm, tasteful synthetic studio thumbnail (zero real client photos)."""
    import math
    w, h = 404, 164
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn, yn = xx / float(w), yy / float(h)
    palettes = [
        ((158, 52, 46), (225, 170, 96), (48, 22, 24)),   # Crimson/gold editorial
        ((198, 128, 118), (242, 206, 172), (58, 42, 44)), # Warm rose bokeh
        ((134, 48, 38), (228, 186, 102), (42, 20, 18)),   # Jewellery amber
        ((164, 124, 72), (248, 224, 162), (46, 36, 26)),  # Stage chandelier
        ((116, 78, 66), (234, 178, 126), (34, 26, 26)),   # Group warm lighting
    ]
    c1, c2, c0 = palettes[seed % len(palettes)]
    rng = np.random.default_rng(100 + seed * 17)
    arr = np.empty((h, w, 3), dtype=np.float32)
    for ch in range(3):
        arr[:, :, ch] = c0[ch] + (c1[ch] - c0[ch]) * (1.0 - yn * 0.72) + (c2[ch] - c1[ch]) * 0.35 * np.exp(-((xn - 0.50) ** 2 + (yn - 0.42) ** 2) / 0.14)
    # Soft circular bokeh spots
    for _ in range(16):
        bx = rng.uniform(0.05, 0.95)
        by = rng.uniform(0.10, 0.90)
        br = rng.uniform(0.03, 0.09)
        glow = np.exp(-((xn - bx) ** 2 + (yn - by) ** 2) / (2.0 * br * br))
        for ch in range(3):
            arr[:, :, ch] += glow * (c2[ch] - c0[ch]) * rng.uniform(0.25, 0.55)
    # Subtle depth-of-field vignette
    vig = 1.0 - 0.35 * (((xn - 0.5) * 1.6) ** 2 + ((yn - 0.5) * 1.4) ** 2)
    arr = np.clip(arr * np.clip(vig, 0.58, 1.0)[..., None], 0, 255).astype(np.uint8)
    # Gentle foreground silhouettes (no cartoon stick faces)
    cx = int(w * (0.48 + (seed % 3 - 1) * 0.06))
    for ox, oy, rx, ry, col in (
        (cx - 26, int(h * 0.58), 26, 26, (c1[0] * 0.45, c1[1] * 0.38, c1[2] * 0.36)),
        (cx + 26, int(h * 0.62), 24, 24, (c1[0] * 0.52, c1[1] * 0.42, c1[2] * 0.38)),
        (cx - 26, int(h * 1.02), 54, 48, (c0[0] * 0.85, c0[1] * 0.78, c0[2] * 0.80)),
        (cx + 26, int(h * 1.04), 52, 46, (c1[0] * 0.68, c1[1] * 0.25, c1[2] * 0.26)),
    ):
        mask = ((xx - ox) / rx) ** 2 + ((yy - oy) / ry) ** 2 <= 1.0
        for ch in range(3):
            arr[:, :, ch][mask] = arr[:, :, ch][mask] * 0.22 + col[ch] * 0.78
    # Fine subtle highlight rim
    _ = math.pi
    qimg = QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def build_demo_items() -> list[VideoItemData]:
    specs = [
        ("SAMPLE_0101.MOV", "1920 × 1080", "02:01"),
        ("SAMPLE_0102.MOV", "1920 × 1080", "02:03"),
        ("SAMPLE_0103.MOV", "1920 × 1080", "00:33"),
        ("SAMPLE_0104.MOV", "1920 × 1080", "00:24"),
        ("SAMPLE_0105.MOV", "1920 × 1080", "00:18"),
    ]
    return [
        VideoItemData(
            path=rf"E:\DemoSession\Session_A\{name}",
            filename=name,
            resolution_text=res,
            duration_text=dur,
            status="Ready",
            thumb_pixmap=_make_demo_thumb(i),
        )
        for i, (name, res, dur) in enumerate(specs)
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Populate synthetic demonstration clips")
    args = parser.parse_args()

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("FramePick AI")

    if args.demo:
        win = FramePickMainWindow(default_output=str(STAGING_ROOT / "Output"), check_recovery=False)
        win.extractor_screen.set_videos(build_demo_items(), "DemoSession  /  Session_A")
        demo_paths = [Path(rf"E:\DemoSession\Enhanced\DSCP2067{i}.JPG") for i in range(1, 6)]
        demo_thumbs = [_make_demo_thumb(i) for i in range(5)]
        before = np.zeros((1080, 720, 3), dtype=np.uint8)
        yy, xx = np.mgrid[0:1080, 0:720].astype(np.float32)
        xn, yn = xx / 720.0, yy / 1080.0
        before[..., 0] = np.clip(48 + 145 * (1.0 - yn * 0.65) + 45 * np.exp(-((xn - 0.5) ** 2 + (yn - 0.36) ** 2) / 0.14), 0, 255)
        before[..., 1] = np.clip(22 + 88 * (1.0 - yn * 0.72) + 52 * np.exp(-((xn - 0.5) ** 2 + (yn - 0.34) ** 2) / 0.12), 0, 255)
        before[..., 2] = np.clip(24 + 58 * (1.0 - yn * 0.8) + 28 * np.exp(-((xn - 0.5) ** 2 + (yn - 0.32) ** 2) / 0.10), 0, 255)
        after = np.clip(before.astype(np.float32) * 1.06 + 4, 0, 255).astype(np.uint8)
        win.enhancer_screen.set_demo_preview(
            photo_paths=demo_paths,
            thumbs=demo_thumbs,
            before_rgb=before,
            after_rgb=after,
            badge_kind="preview",
            badge_text="Preview only",
            status_text="Ready to enhance",
            progress_fraction=0.0,
            gpu_label="Demo mode (no GPU probe)",
            cover_fit=True,
        )
    else:
        from framepick.config import DEFAULT_OUTPUT_DIR
        from framepick.history import DEFAULT_HISTORY_DB
        win = FramePickMainWindow(
            default_output=str(DEFAULT_OUTPUT_DIR),
            history_db_path=DEFAULT_HISTORY_DB,
            check_recovery=True,
        )
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
