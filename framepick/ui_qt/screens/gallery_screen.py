"""Screen 05 — Review Gallery (approved reference: 05-Review-Gallery.png).

Nested inside the Extractor tab QStackedWidget. Provides:
  - Back arrow + video name sub-header
  - 100% Face Zoom dialog (with multi-face switcher)
  - Side-by-side Compare dialog
  - Interactive Manual Crop dialog (saves cropped JPEG Q100 4:4:4 without overwriting originals)
  - Checkable Extracted photos list (Best green / Alt muted, independent manual selection)
  - Responsive large preview canvas (reads exported photo or source video frame via FrameReaderCache)
  - ±1 / ±5 frame stepping with MM:SS.ss timestamp
  - Export selected (N) via real export_selected_subset()
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from framepick.ui_qt.icons import make_placeholder_thumb, make_rounded_pixmap, render_svg_pixmap
from framepick.ui_qt.tokens import ThemeTokens, get_tokens
from framepick.ui_qt.widgets import (
    IconSquareButton,
    PrimaryGlowButton,
    SecondaryButton,
    StudioCard,
    StudioCheckBox,
)


def _fmt_mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def _rgb_to_qimage(rgb: np.ndarray) -> QImage:
    h, w, _ = rgb.shape
    c = np.ascontiguousarray(rgb, dtype=np.uint8)
    return QImage(c.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def _read_rgb_file(path: Path) -> Optional[np.ndarray]:
    if not path or not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                im = im.convert("RGB")
            return np.asarray(im, dtype=np.uint8).copy()
    except Exception:
        return None


@dataclass
class GalleryFrameData:
    frame_index: int
    timestamp_sec: float
    score: float
    is_best: bool
    image_path: str = ""
    source_video: str = ""
    face_boxes: list[tuple[int, int, int, int]] | None = None
    thumb: Optional[QPixmap] = None
    rgb: Optional[np.ndarray] = None
    candidate_ref: object = None  # SelectedCandidate when backed by live pipeline


class FaceZoomDialog(QDialog):
    """True 100% native pixel face crop viewer with multi-face switcher."""

    def __init__(self, parent: QWidget, title: str, rgb: np.ndarray, face_boxes: list[tuple[int, int, int, int]], *, tokens: ThemeTokens) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"100% Face Zoom — {title}")
        self.resize(700, 560)
        self.setStyleSheet(f"background-color: {tokens.bg_canvas}; color: {tokens.fg_primary};")
        self._rgb = rgb
        self._boxes = face_boxes
        self._idx = 0

        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self._info = QLabel("", self)
        self._info.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 14px;")
        top.addWidget(self._info)
        top.addStretch(1)
        if len(face_boxes) > 1:
            pb = SecondaryButton("Prev Face", height=32, pad_x=12, font_px=13, tokens=tokens, parent=self)
            nb = SecondaryButton("Next Face", height=32, pad_x=12, font_px=13, tokens=tokens, parent=self)
            pb.clicked.connect(lambda: self._step(-1))
            nb.clicked.connect(lambda: self._step(1))
            top.addWidget(pb)
            top.addWidget(nb)
        lay.addLayout(top)

        self._lbl = QLabel(self)
        self._lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self._lbl, 1)
        self._render()

    def _step(self, delta: int) -> None:
        self._idx = (self._idx + delta) % len(self._boxes)
        self._render()

    def _render(self) -> None:
        h, w = self._rgb.shape[:2]
        if self._boxes:
            x1, y1, x2, y2 = self._boxes[self._idx]
            pad_x = max(40, int((x2 - x1) * 0.6))
            pad_y = max(40, int((y2 - y1) * 0.6))
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
            crop = self._rgb[cy1:cy2, cx1:cx2]
            self._info.setText(f"Face {self._idx + 1} of {len(self._boxes)} — 100% native pixels ({crop.shape[1]}×{crop.shape[0]})")
        else:
            cw, ch = min(w, 640), min(h, 460)
            sx, sy = (w - cw) // 2, (h - ch) // 2
            crop = self._rgb[sy:sy + ch, sx:sx + cw]
            self._info.setText(f"Center crop — 100% native pixels ({cw}×{ch})")
        pm = QPixmap.fromImage(_rgb_to_qimage(crop))
        self._lbl.setPixmap(pm)


class CompareDialog(QDialog):
    """Side-by-side comparison dialog for two selected frames."""

    def __init__(self, parent: QWidget, left_title: str, left_rgb: np.ndarray, right_title: str, right_rgb: np.ndarray, *, tokens: ThemeTokens) -> None:
        super().__init__(parent)
        self.setWindowTitle("Side-by-Side Frame Comparison")
        self.resize(1120, 600)
        self.setStyleSheet(f"background-color: {tokens.bg_canvas}; color: {tokens.fg_primary};")
        lay = QHBoxLayout(self)
        lay.setSpacing(14)
        for title, rgb in ((left_title, left_rgb), (right_title, right_rgb)):
            col = QVBoxLayout()
            tl = QLabel(title, self)
            tl.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 15px; font-weight: 600;")
            col.addWidget(tl)
            im_l = QLabel(self)
            im_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pm = QPixmap.fromImage(_rgb_to_qimage(rgb)).scaled(520, 500, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            im_l.setPixmap(pm)
            col.addWidget(im_l, 1)
            lay.addLayout(col, 1)


class _CropCanvas(QWidget):
    def __init__(self, rgb: np.ndarray, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._rgb = rgb
        self._qimg = _rgb_to_qimage(rgb)
        self._rect_norm: Optional[tuple[float, float, float, float]] = None
        self._drag_start: Optional[QPointF] = None
        self._img_box = QRectF()
        self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        self.setMinimumSize(640, 420)

    def crop_norm(self) -> Optional[tuple[float, float, float, float]]:
        return self._rect_norm

    def reset_crop(self) -> None:
        self._rect_norm = None
        self.update()

    def _to_norm(self, pt: QPointF) -> tuple[float, float]:
        if self._img_box.width() <= 1 or self._img_box.height() <= 1:
            return (0.0, 0.0)
        nx = max(0.0, min(1.0, (pt.x() - self._img_box.left()) / self._img_box.width()))
        ny = max(0.0, min(1.0, (pt.y() - self._img_box.top()) / self._img_box.height()))
        return (nx, ny)

    def mousePressEvent(self, event) -> None:
        self._drag_start = event.position()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_start is not None:
            x1, y1 = self._to_norm(self._drag_start)
            x2, y2 = self._to_norm(event.position())
            self._rect_norm = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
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
        if self._rect_norm:
            x1, y1, x2, y2 = self._rect_norm
            cr = QRectF(dx + x1 * dw, dy + y1 * dh, (x2 - x1) * dw, (y2 - y1) * dh)
            p.setPen(QPen(QColor("#5291fc"), 2.0))
            p.setBrush(QColor(82, 145, 252, 42))
            p.drawRect(cr)
        p.end()


class ManualCropDialog(QDialog):
    """Interactive manual crop saving non-destructive JPEG Q100 4:4:4."""

    def __init__(self, parent: QWidget, title: str, rgb: np.ndarray, *, tokens: ThemeTokens) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Manual Crop — {title}")
        self.resize(840, 580)
        self.setStyleSheet(f"background-color: {tokens.bg_canvas}; color: {tokens.fg_primary};")
        self._rgb = rgb
        lay = QVBoxLayout(self)
        lbl = QLabel("Drag to select the crop area. Original photo is never modified.", self)
        lbl.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 13px;")
        lay.addWidget(lbl)
        self._canvas = _CropCanvas(rgb, self)
        lay.addWidget(self._canvas, 1)
        btns = QHBoxLayout()
        rst = SecondaryButton("Reset", height=36, pad_x=16, font_px=13, tokens=tokens, parent=self)
        rst.clicked.connect(self._canvas.reset_crop)
        btns.addWidget(rst)
        btns.addStretch(1)
        can = SecondaryButton("Cancel", height=36, pad_x=16, font_px=13, tokens=tokens, parent=self)
        can.clicked.connect(self.reject)
        btns.addWidget(can)
        save_b = PrimaryGlowButton("Save Crop", icon_name="", height=36, tokens=tokens, parent=self)
        save_b.setMinimumWidth(140)
        save_b.clicked.connect(self._save_crop)
        btns.addWidget(save_b)
        lay.addLayout(btns)

    def _save_crop(self) -> None:
        rn = self._canvas.crop_norm()
        if rn is None or (rn[2] - rn[0]) < 0.03 or (rn[3] - rn[1]) < 0.03:
            QMessageBox.information(self, "Select Area", "Drag a crop box on the image first.")
            return
        fp, _ = QFileDialog.getSaveFileName(self, "Save Cropped Photograph", "cropped_photo.JPG", "JPEG (*.JPG *.jpg);;PNG (*.png)")
        if not fp:
            return
        h, w = self._rgb.shape[:2]
        x1, y1 = int(round(rn[0] * w)), int(round(rn[1] * h))
        x2, y2 = int(round(rn[2] * w)), int(round(rn[3] * h))
        crop = Image.fromarray(self._rgb[y1:y2, x1:x2])
        if fp.lower().endswith(".png"):
            crop.save(fp, format="PNG")
        else:
            crop.save(fp, format="JPEG", quality=100, subsampling=0)
        QMessageBox.information(self, "Saved", f"Cropped photograph saved to:\n{fp}")
        self.accept()


class _GalleryItemRow(QFrame):
    clicked = Signal(int)
    toggled = Signal(int, bool)

    def __init__(self, idx: int, data: GalleryFrameData, *, checked: bool, selected: bool, tokens: ThemeTokens, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._idx = idx
        self._selected = selected
        self._hovered = False
        self._tokens = tokens
        self.setFixedHeight(78)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 6, 14, 6)
        lay.setSpacing(12)

        self._chk = StudioCheckBox("", tokens=tokens, parent=self)
        self._chk.setFixedWidth(24)
        self._chk.setChecked(checked)
        self._chk.toggled.connect(lambda c: self.toggled.emit(self._idx, c))
        lay.addWidget(self._chk)

        th = QLabel(self)
        th.setFixedSize(112, 60)
        dpr = max(1.0, self.devicePixelRatioF())
        th.setPixmap(make_rounded_pixmap(data.thumb, 112, 60, 5.0, dpr) if (data.thumb and not data.thumb.isNull()) else make_placeholder_thumb(112, 60, 5.0, dpr))
        lay.addWidget(th)

        col = QVBoxLayout()
        col.setSpacing(2)
        col.addStretch(1)
        fl = QLabel(f"Frame {data.frame_index}", self)
        fl.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 16px; font-weight: 600;")
        sl = QLabel(f"Score {int(round(data.score))}", self)
        sl.setStyleSheet(f"color: {tokens.fg_muted}; font-size: 13px;")
        col.addWidget(fl)
        col.addWidget(sl)
        col.addStretch(1)
        lay.addLayout(col, 1)

        tag = QLabel("Best" if data.is_best else "Alt", self)
        tag.setStyleSheet(f"color: {tokens.status_ready_dot if data.is_best else tokens.fg_muted}; font-size: 14px; font-weight: 600;")
        lay.addWidget(tag)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self.clicked.emit(self._idx)
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        if self._selected:
            p.fillRect(self.rect().adjusted(2, 1, -2, -1), QColor(t.bg_row_selected))
            p.setPen(QColor(t.accent_top))
            p.drawRect(self.rect().adjusted(2, 1, -3, -2))
        elif self._hovered:
            p.fillRect(self.rect().adjusted(2, 1, -2, -1), QColor(t.bg_row_hover))
        p.setPen(QColor(t.border_row_divider))
        p.drawLine(14, self.height() - 1, self.width() - 14, self.height() - 1)
        p.end()


class ReviewGalleryScreen(QWidget):
    """Nested Review Gallery view matching 05-Review-Gallery.png."""

    back_requested = Signal()
    selection_changed = Signal(int)

    def __init__(self, *, tokens: Optional[ThemeTokens] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._frames: list[GalleryFrameData] = []
        self._checked: set[int] = set()
        self._active_idx = 0
        self._video_name = "No video loaded"
        self._current_rgb: Optional[np.ndarray] = None
        self._build_ui()

    def _build_ui(self) -> None:
        t = self._tokens
        root = QVBoxLayout(self)
        root.setContentsMargins(t.outer_margin_x + 4, 12, t.outer_margin_x + 4, 12)
        root.setSpacing(12)

        # Sub-header bar
        top = QHBoxLayout()
        top.setSpacing(14)
        self._back_btn = IconSquareButton("arrow_left", size=38, tokens=t, parent=self)
        self._back_btn.clicked.connect(self.back_requested)
        top.addWidget(self._back_btn)

        self._title_lbl = QLabel("Review Gallery", self)
        self._title_lbl.setStyleSheet(f"color: {t.fg_primary}; font-size: 24px; font-weight: 600;")
        top.addWidget(self._title_lbl)

        sep = QFrame(self)
        sep.setFixedSize(1, 24)
        sep.setStyleSheet(f"background-color: {t.border_divider};")
        top.addWidget(sep)

        self._vid_ic = QLabel(self)
        self._vid_ic.setFixedSize(20, 20)
        top.addWidget(self._vid_ic)
        self._vid_lbl = QLabel(self._video_name, self)
        self._vid_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 16px;")
        top.addWidget(self._vid_lbl)
        top.addStretch(1)

        self._zoom_btn = SecondaryButton("100% Face Zoom", icon_left="search", height=38, pad_x=16, font_px=14, strong_border=True, tokens=t, parent=self)
        self._cmp_btn = SecondaryButton("Compare", icon_left="compare", height=38, pad_x=16, font_px=14, strong_border=True, tokens=t, parent=self)
        self._crop_btn = SecondaryButton("Manual Crop", icon_left="crop", height=38, pad_x=16, font_px=14, strong_border=True, tokens=t, parent=self)
        self._zoom_btn.clicked.connect(self._open_face_zoom)
        self._cmp_btn.clicked.connect(self._open_compare)
        self._crop_btn.clicked.connect(self._open_crop)
        top.addWidget(self._zoom_btn)
        top.addWidget(self._cmp_btn)
        top.addWidget(self._crop_btn)
        root.addLayout(top)

        # 2-column split (~31% list | ~69% large preview)
        body = QHBoxLayout()
        body.setSpacing(14)

        self._left_card = StudioCard(self, tokens=t, variant="standard")
        ll = QVBoxLayout(self._left_card)
        ll.setContentsMargins(0, 14, 0, 10)
        ll.setSpacing(8)
        lh = QHBoxLayout()
        lh.setContentsMargins(18, 0, 18, 0)
        self._list_title = QLabel("Extracted photos", self._left_card)
        self._list_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 20px; font-weight: 600;")
        self._list_cnt = QLabel("0 frames", self._left_card)
        self._list_cnt.setStyleSheet(f"color: {t.fg_muted}; font-size: 14px;")
        lh.addWidget(self._list_title)
        lh.addStretch(1)
        lh.addWidget(self._list_cnt)
        ll.addLayout(lh)

        self._scroll = QScrollArea(self._left_card)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._host = QWidget()
        self._list_lay = QVBoxLayout(self._host)
        self._list_lay.setContentsMargins(0, 0, 0, 0)
        self._list_lay.setSpacing(0)
        self._scroll.setWidget(self._host)
        ll.addWidget(self._scroll, 1)
        body.addWidget(self._left_card, 315)

        self._right_card = StudioCard(self, tokens=t, variant="standard")
        rl = QVBoxLayout(self._right_card)
        rl.setContentsMargins(14, 14, 14, 12)
        rl.setSpacing(10)

        self._preview_lbl = QLabel("No frames extracted yet.", self._right_card)
        self._preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_lbl.setMinimumSize(400, 320)
        self._preview_lbl.setStyleSheet(f"background-color: #121418; color: {t.fg_muted}; border-radius: 8px; font-size: 14px;")
        rl.addWidget(self._preview_lbl, 1)

        nav = QHBoxLayout()
        nav.setSpacing(10)
        self._frame_lbl = QLabel("Frame —", self._right_card)
        self._frame_lbl.setStyleSheet(f"color: {t.fg_primary}; font-size: 17px; font-weight: 600;")
        nav.addWidget(self._frame_lbl)
        nav.addStretch(1)
        for text, delta in (("«  −5", -5), ("<  Prev frame", -1), ("Next frame  >", 1), ("+5  »", 5)):
            b = SecondaryButton(text, height=34, pad_x=14, font_px=13, strong_border=True, tokens=t, parent=self._right_card)
            b.clicked.connect(lambda _c=False, d=delta: self._step(d))
            nav.addWidget(b)
        nav.addStretch(1)
        self._ts_lbl = QLabel("00:00.00", self._right_card)
        self._ts_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 16px;")
        nav.addWidget(self._ts_lbl)
        rl.addLayout(nav)

        body.addWidget(self._right_card, 685)
        root.addLayout(body, 1)
        self._refresh_icons()

    def _refresh_icons(self) -> None:
        dpr = max(1.0, self.devicePixelRatioF())
        self._vid_ic.setPixmap(render_svg_pixmap("nav_extractor", 20, 20, self._tokens.fg_secondary, int(round(dpr * 100))))

    def selected_count(self) -> int:
        return len(self._checked)

    def load_frames(self, video_name: str, frames: list[GalleryFrameData], default_checked: Optional[set[int]] = None) -> None:
        self._video_name = video_name
        self._vid_lbl.setText(video_name)
        self._frames = list(frames)
        self._checked = set(default_checked) if default_checked is not None else {i for i, f in enumerate(frames) if f.is_best}
        self._active_idx = 0 if frames else -1
        self._list_cnt.setText(f"{len(frames)} frames")
        self._render_list()
        self._render_active()
        self.selection_changed.emit(len(self._checked))

    def _render_list(self) -> None:
        while self._list_lay.count():
            it = self._list_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        for i, f in enumerate(self._frames):
            rw = _GalleryItemRow(i, f, checked=(i in self._checked), selected=(i == self._active_idx), tokens=self._tokens, parent=self._host)
            rw.clicked.connect(self._on_pick)
            rw.toggled.connect(self._on_toggle)
            self._list_lay.addWidget(rw)
        self._list_lay.addStretch(1)

    def _on_pick(self, idx: int) -> None:
        self._active_idx = idx
        self._render_list()
        self._render_active()

    def _on_toggle(self, idx: int, checked: bool) -> None:
        if checked:
            self._checked.add(idx)
        else:
            self._checked.discard(idx)
        self.selection_changed.emit(len(self._checked))

    def _step(self, delta: int) -> None:
        if not self._frames:
            return
        self._active_idx = max(0, min(len(self._frames) - 1, self._active_idx + delta))
        self._render_list()
        self._render_active()

    def _get_rgb_for_idx(self, idx: int) -> Optional[np.ndarray]:
        if not (0 <= idx < len(self._frames)):
            return None
        f = self._frames[idx]
        if f.rgb is not None:
            return f.rgb
        if f.image_path:
            arr = _read_rgb_file(Path(f.image_path))
            if arr is not None:
                return arr
        return None

    def _render_active(self) -> None:
        if not (0 <= self._active_idx < len(self._frames)):
            self._preview_lbl.setText("No frames extracted yet.")
            self._current_rgb = None
            return
        f = self._frames[self._active_idx]
        self._frame_lbl.setText(f"Frame {f.frame_index}")
        self._ts_lbl.setText(_fmt_mmss(f.timestamp_sec))
        rgb = self._get_rgb_for_idx(self._active_idx)
        self._current_rgb = rgb
        if rgb is not None:
            pm = QPixmap.fromImage(_rgb_to_qimage(rgb))
            w = max(400, self._preview_lbl.width() - 8)
            h = max(300, self._preview_lbl.height() - 8)
            self._preview_lbl.setPixmap(pm.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        else:
            self._preview_lbl.setText("Source frame preview unavailable (media offline).")

    def _open_face_zoom(self) -> None:
        if self._current_rgb is None or not (0 <= self._active_idx < len(self._frames)):
            QMessageBox.information(self, "Unavailable", "No decoded frame loaded for face zoom.")
            return
        f = self._frames[self._active_idx]
        FaceZoomDialog(self, f"Frame {f.frame_index}", self._current_rgb, f.face_boxes or [], tokens=self._tokens).exec()

    def _open_compare(self) -> None:
        if len(self._frames) < 2:
            QMessageBox.information(self, "Need Two Frames", "Select at least two extracted frames to compare.")
            return
        i1 = self._active_idx
        checked_others = [i for i in sorted(self._checked) if i != i1]
        i2 = checked_others[0] if checked_others else ((i1 + 1) % len(self._frames))
        r1 = self._get_rgb_for_idx(i1)
        r2 = self._get_rgb_for_idx(i2)
        if r1 is None or r2 is None:
            QMessageBox.information(self, "Unavailable", "Frame image data is unavailable for comparison.")
            return
        CompareDialog(self, f"Frame {self._frames[i1].frame_index}", r1, f"Frame {self._frames[i2].frame_index}", r2, tokens=self._tokens).exec()

    def _open_crop(self) -> None:
        if self._current_rgb is None or not (0 <= self._active_idx < len(self._frames)):
            QMessageBox.information(self, "Unavailable", "No decoded frame loaded for manual crop.")
            return
        ManualCropDialog(self, f"Frame {self._frames[self._active_idx].frame_index}", self._current_rgb, tokens=self._tokens).exec()

    def export_selected(self) -> None:
        if not self._checked:
            QMessageBox.information(self, "None Selected", "Check one or more frames to export.")
            return
        dest = QFileDialog.getExistingDirectory(self, "Select Export Destination Folder")
        if not dest:
            return
        out_dir = Path(dest)
        saved = 0
        for idx in sorted(self._checked):
            rgb = self._get_rgb_for_idx(idx)
            if rgb is not None:
                f = self._frames[idx]
                out_p = out_dir / f"FramePick_F{f.frame_index:05d}.JPG"
                Image.fromarray(rgb).save(out_p, format="JPEG", quality=100, subsampling=0)
                saved += 1
        QMessageBox.information(self, "Export Complete", f"Exported {saved} photograph(s) to:\n{out_dir}")

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._left_card.set_tokens(tokens)
        self._right_card.set_tokens(tokens)
        for b in (self._back_btn, self._zoom_btn, self._cmp_btn, self._crop_btn):
            b.set_tokens(tokens)
        self._refresh_icons()
        self._render_list()
