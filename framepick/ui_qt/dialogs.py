"""PySide6 Obsidian Studio parity dialogs replacing all Tkinter auxiliary windows.

Includes:
  - ROISelectorDialog (interactive foreground subject ROI on real decoded frame)
  - WeightsDialog (custom Manual-mode scoring weights)
  - SingleDuplicateDialog & BulkDuplicateSummaryDialog (fingerprint duplicate protection)
  - IncompleteBatchRecoveryDialog (automatic crash/power-loss recovery prompt)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QCursor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from framepick.ui_qt.tokens import ThemeTokens, get_tokens
from framepick.ui_qt.widgets import PrimaryGlowButton, SecondaryButton

_WEIGHT_LABELS = [
    ("sharpness", "Facial Sharpness"),
    ("camera_facing", "Camera Facing"),
    ("eyes_open", "Eyes Open"),
    ("motion_stability", "Motion Stability"),
    ("expression", "Natural Expression"),
    ("exposure", "Exposure Quality"),
]


class _ROICanvas(QWidget):
    def __init__(self, rgb: np.ndarray, existing_roi: Optional[tuple[float, float, float, float]] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        h, w, _ = rgb.shape
        c = np.ascontiguousarray(rgb, dtype=np.uint8)
        self._qimg = QImage(c.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._roi = existing_roi
        self._drag_start: Optional[QPointF] = None
        self._img_box = QRectF()
        self.setMinimumSize(640, 380)
        self.setCursor(QCursor(Qt.CursorShape.CrossCursor))

    def roi(self) -> Optional[tuple[float, float, float, float]]:
        return self._roi

    def clear_roi(self) -> None:
        self._roi = None
        self.update()

    def _to_norm(self, pt: QPointF) -> tuple[float, float]:
        if self._img_box.width() <= 1 or self._img_box.height() <= 1:
            return (0.0, 0.0)
        return (
            max(0.0, min(1.0, (pt.x() - self._img_box.left()) / self._img_box.width())),
            max(0.0, min(1.0, (pt.y() - self._img_box.top()) / self._img_box.height())),
        )

    def mousePressEvent(self, event) -> None:
        self._drag_start = event.position()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_start is not None:
            x1, y1 = self._to_norm(self._drag_start)
            x2, y2 = self._to_norm(event.position())
            self._roi = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_start = None
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#121418"))
        iw, ih = self._qimg.width(), self._qimg.height()
        scale = min(self.width() / max(1.0, iw), self.height() / max(1.0, ih))
        dw, dh = iw * scale, ih * scale
        dx, dy = (self.width() - dw) * 0.5, (self.height() - dh) * 0.5
        self._img_box = QRectF(dx, dy, dw, dh)
        p.drawImage(self._img_box, self._qimg)
        if self._roi:
            x1, y1, x2, y2 = self._roi
            cr = QRectF(dx + x1 * dw, dy + y1 * dh, (x2 - x1) * dw, (y2 - y1) * dh)
            p.setPen(QPen(QColor("#5291fc"), 2.0))
            p.setBrush(QColor(82, 145, 252, 42))
            p.drawRect(cr)
        p.end()


class ROISelectorDialog(QDialog):
    """Interactive normalized foreground region selector drawn on a sample video frame."""

    def __init__(self, parent: QWidget, video_path: Path, existing_roi: Optional[tuple[float, float, float, float]] = None, *, tokens: Optional[ThemeTokens] = None) -> None:
        super().__init__(parent)
        t = tokens or get_tokens()
        self.setWindowTitle(f"Manual Foreground Region — {video_path.name}")
        self.resize(860, 560)
        self.setStyleSheet(f"background-color: {t.bg_canvas}; color: {t.fg_primary};")
        self.roi: Optional[tuple[float, float, float, float]] = existing_roi
        self.applied = False

        rgb = None
        try:
            from framepick.video_io import iter_video_frames
            for _idx, _pts, _ts, bgr in iter_video_frames(video_path, step=1, start_index=0, end_index=1):
                rgb = bgr[:, :, ::-1].copy()
                break
        except Exception:
            pass
        if rgb is None:
            rgb = np.full((360, 640, 3), (36, 40, 48), dtype=np.uint8)

        lay = QVBoxLayout(self)
        hint = QLabel("Drag a box around the foreground subject(s) you want prioritized.", self)
        hint.setStyleSheet(f"color: {t.fg_secondary}; font-size: 13px;")
        lay.addWidget(hint)
        self._canvas = _ROICanvas(rgb, existing_roi, self)
        lay.addWidget(self._canvas, 1)

        btns = QHBoxLayout()
        clr = SecondaryButton("Clear (Full Frame)", height=36, pad_x=14, font_px=13, tokens=t, parent=self)
        clr.clicked.connect(self._canvas.clear_roi)
        btns.addWidget(clr)
        btns.addStretch(1)
        can = SecondaryButton("Cancel", height=36, pad_x=14, font_px=13, tokens=t, parent=self)
        can.clicked.connect(self.reject)
        btns.addWidget(can)
        ok = PrimaryGlowButton("Apply ROI", icon_name="", height=36, tokens=t, parent=self)
        ok.setMinimumWidth(140)
        ok.clicked.connect(self._apply)
        btns.addWidget(ok)
        lay.addLayout(btns)

    def _apply(self) -> None:
        r = self._canvas.roi()
        if r and (r[2] - r[0] < 0.02 or r[3] - r[1] < 0.02):
            self.roi = None
        else:
            self.roi = r
        self.applied = True
        self.accept()


class WeightsDialog(QDialog):
    """Adjust heuristic scoring weights for Manual mode."""

    def __init__(self, parent: QWidget, weights: dict[str, float], *, tokens: Optional[ThemeTokens] = None) -> None:
        super().__init__(parent)
        t = tokens or get_tokens()
        self.setWindowTitle("Custom Scoring Weights (Manual Mode)")
        self.resize(440, 360)
        self.setStyleSheet(f"background-color: {t.bg_canvas}; color: {t.fg_primary};")
        self.result_weights: Optional[dict[str, float]] = None
        self._spins: dict[str, QDoubleSpinBox] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(12)
        intro = QLabel("Adjust percentage weights (automatically normalized to 100%):", self)
        intro.setStyleSheet(f"color: {t.fg_secondary}; font-size: 13px;")
        lay.addWidget(intro)

        grid = QGridLayout()
        grid.setVerticalSpacing(10)
        for r, (key, label) in enumerate(_WEIGHT_LABELS):
            kl = QLabel(label, self)
            kl.setStyleSheet(f"color: {t.fg_primary}; font-size: 14px;")
            sp = QDoubleSpinBox(self)
            sp.setRange(0.0, 100.0)
            sp.setSingleStep(1.0)
            sp.setDecimals(1)
            sp.setSuffix(" %")
            sp.setValue(round(weights.get(key, 0.1) * 100.0, 1))
            sp.setStyleSheet(f"background-color: {t.bg_input}; border: 1px solid {t.border_input}; border-radius: 6px; padding: 4px 8px; color: {t.fg_primary};")
            grid.addWidget(kl, r, 0)
            grid.addWidget(sp, r, 1)
            self._spins[key] = sp
        lay.addLayout(grid)
        lay.addStretch(1)

        btns = QHBoxLayout()
        can = SecondaryButton("Cancel", height=36, pad_x=14, font_px=13, tokens=t, parent=self)
        can.clicked.connect(self.reject)
        btns.addStretch(1)
        btns.addWidget(can)
        ok = PrimaryGlowButton("Apply Weights", icon_name="", height=36, tokens=t, parent=self)
        ok.setMinimumWidth(150)
        ok.clicked.connect(self._apply)
        btns.addWidget(ok)
        lay.addLayout(btns)

    def _apply(self) -> None:
        raw = {k: max(0.0, sp.value()) for k, sp in self._spins.items()}
        tot = sum(raw.values())
        if tot <= 0:
            QMessageBox.information(self, "Invalid Weights", "At least one weight must be greater than zero.")
            return
        self.result_weights = {k: v / tot for k, v in raw.items()}
        self.accept()


class SingleDuplicateDialog(QDialog):
    """Modal prompt shown when one selected video already exists in SQLite history."""

    def __init__(self, parent: QWidget, item, *, tokens: Optional[ThemeTokens] = None) -> None:
        super().__init__(parent)
        t = tokens or get_tokens()
        self.setWindowTitle("Video Already Processed")
        self.resize(520, 290)
        self.setStyleSheet(f"background-color: {t.bg_canvas}; color: {t.fg_primary};")
        self.decision = "skip"

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(10)
        tl = QLabel("Video Already Processed", self)
        tl.setStyleSheet(f"color: {t.fg_primary}; font-size: 20px; font-weight: 600;")
        lay.addWidget(tl)
        rec = item.matched_record
        msg = QLabel(
            f"File: {item.video_path.name}\n"
            f"Matched previous run by content fingerprint"
            + (f" (previously '{rec.filename}')" if (rec and item.is_renamed_match) else "")
            + (f"\nExported photos: {rec.total_photos}  ·  Mode: {rec.photography_mode}" if rec else "")
            + ("\nWarning: previously exported photos are missing!" if item.missing_exports else ""),
            self,
        )
        msg.setWordWrap(True)
        msg.setStyleSheet(f"color: {t.fg_secondary}; font-size: 14px;")
        lay.addWidget(msg)
        lay.addStretch(1)

        btns = QHBoxLayout()
        skip = PrimaryGlowButton("Skip Video", icon_name="", height=38, tokens=t, parent=self)
        skip.setMinimumWidth(140)
        skip.clicked.connect(lambda: self._choose("skip"))
        again = SecondaryButton("Process Again", height=38, pad_x=16, font_px=13, tokens=t, parent=self)
        again.clicked.connect(lambda: self._choose("process_again"))
        btns.addWidget(skip)
        btns.addWidget(again)
        btns.addStretch(1)
        lay.addLayout(btns)

    def _choose(self, d: str) -> None:
        self.decision = d
        self.accept()


class BulkDuplicateSummaryDialog(QDialog):
    """Modal summary for folder/multi-video imports containing already-processed videos."""

    def __init__(self, parent: QWidget, analysis, *, tokens: Optional[ThemeTokens] = None) -> None:
        super().__init__(parent)
        t = tokens or get_tokens()
        self.setWindowTitle("Previously Processed Videos Detected")
        self.resize(560, 280)
        self.setStyleSheet(f"background-color: {t.bg_canvas}; color: {t.fg_primary};")
        self.decision = "skip_processed"  # skip_processed | reprocess_all | cancel

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(10)
        tl = QLabel("Duplicate Protection Summary", self)
        tl.setStyleSheet(f"color: {t.fg_primary}; font-size: 20px; font-weight: 600;")
        lay.addWidget(tl)
        new_cnt = len(getattr(analysis, "new_items", []))
        dup_cnt = len(getattr(analysis, "duplicate_items", []))
        msg = QLabel(
            f"New videos: {new_cnt}\nAlready processed (by content fingerprint): {dup_cnt}\n\n"
            "Skip already-processed videos by default to avoid duplicate work.",
            self,
        )
        msg.setStyleSheet(f"color: {t.fg_secondary}; font-size: 14px;")
        lay.addWidget(msg)
        lay.addStretch(1)

        btns = QHBoxLayout()
        skip = PrimaryGlowButton("Skip Processed (Recommended)", icon_name="", height=38, tokens=t, parent=self)
        skip.setMinimumWidth(220)
        skip.clicked.connect(lambda: self._choose("skip_processed"))
        reproc = SecondaryButton("Reprocess All", height=38, pad_x=14, font_px=13, tokens=t, parent=self)
        reproc.clicked.connect(lambda: self._choose("reprocess_all"))
        can = SecondaryButton("Cancel", height=38, pad_x=14, font_px=13, tokens=t, parent=self)
        can.clicked.connect(lambda: self._choose("cancel"))
        btns.addWidget(skip)
        btns.addWidget(reproc)
        btns.addWidget(can)
        lay.addLayout(btns)

    def _choose(self, d: str) -> None:
        self.decision = d
        self.accept()


class IncompleteBatchRecoveryDialog(QDialog):
    """Automatic crash/power-loss recovery prompt shown on startup if an incomplete batch exists."""

    def __init__(self, parent: QWidget, info, *, tokens: Optional[ThemeTokens] = None) -> None:
        super().__init__(parent)
        t = tokens or get_tokens()
        self.setWindowTitle("Incomplete Processing Batch Found")
        self.resize(560, 320)
        self.setStyleSheet(f"background-color: {t.bg_canvas}; color: {t.fg_primary};")
        self.decision = "ignore"  # resume | ignore

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(10)
        tl = QLabel("An incomplete processing batch was found.", self)
        tl.setStyleSheet(f"color: {t.fg_primary}; font-size: 20px; font-weight: 600;")
        lay.addWidget(tl)
        b = info.batch
        msg = QLabel(
            f"Batch ID: {b.batch_id}\n"
            f"Started: {b.started_at}\n"
            f"Completed: {len(info.completed_paths)} / {b.total_videos_selected}  ·  "
            f"Failed: {len(info.failed_paths)}  ·  Remaining: {info.remaining_count}\n\n"
            "Already-completed videos will be skipped automatically.",
            self,
        )
        msg.setWordWrap(True)
        msg.setStyleSheet(f"color: {t.fg_secondary}; font-size: 14px;")
        lay.addWidget(msg)
        lay.addStretch(1)

        btns = QHBoxLayout()
        res_b = PrimaryGlowButton("Resume Remaining", icon_name="", height=38, tokens=t, parent=self)
        res_b.setMinimumWidth(180)
        res_b.clicked.connect(lambda: self._choose("resume"))
        ign_b = SecondaryButton("Ignore for Now", height=38, pad_x=16, font_px=13, tokens=t, parent=self)
        ign_b.clicked.connect(lambda: self._choose("ignore"))
        btns.addWidget(res_b)
        btns.addWidget(ign_b)
        btns.addStretch(1)
        lay.addLayout(btns)

    def _choose(self, d: str) -> None:
        self.decision = d
        self.accept()
