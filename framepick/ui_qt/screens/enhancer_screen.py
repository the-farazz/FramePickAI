"""Screen 02 — AI Photo Enhancer (locked visual reference: 02-AI-Photo-Enhancer.png).

Uses the locked Phase 1.1 Obsidian Studio PySide6 design system inside the single
main window QStackedWidget. Preserves all 4 enhancement modes, installed defaults
(Natural Enhancement, RealESRGAN_x2plus, 35% strength, CSV provenance ON), direct JPEG
enhancement, optional CSV source-video reconstruction, automatic saved Before/After
preview with zero duplicate AI inference, bounded LRU pair caching, synchronized
Fit/100% zoom & panning, keyboard navigation, and thread-safe background workers.
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QImage,
    QKeyEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
    QWidget,
)

try:
    from framepick.config import DEFAULT_OUTPUT_DIR
except Exception:
    DEFAULT_OUTPUT_DIR = Path(r"E:\FramePick\Output")

try:
    from framepick.enhancer.engine import (
        DEFAULT_BLEND_STRENGTH,
        ENHANCEMENT_MODES,
        MODE_COMPRESSION_REDUCTION,
        MODE_FULL_LENGTH_PORTRAIT,
        MODE_NATURAL,
        MODE_SPECS,
        MODE_STRONG,
        TARGET_LANDSCAPE,
        TARGET_PORTRAIT,
        EnhancementConfig,
        EnhancementProgress,
        EnhancementResult,
        PhotoEnhancerEngine,
        discover_photos,
    )
    _HAS_ENHANCER_BACKEND = True
except ImportError:
    _HAS_ENHANCER_BACKEND = False
    MODE_NATURAL = "Natural Enhancement"
    MODE_FULL_LENGTH_PORTRAIT = "Full-Length Portrait Enhancement"
    MODE_COMPRESSION_REDUCTION = "Compression Artifact Reduction"
    MODE_STRONG = "Strong Enhancement"
    ENHANCEMENT_MODES = (
        MODE_NATURAL,
        MODE_FULL_LENGTH_PORTRAIT,
        MODE_COMPRESSION_REDUCTION,
        MODE_STRONG,
    )
    MODE_SPECS = {
        MODE_NATURAL: {"model": "RealESRGAN_x2plus", "description": "Conservative RealESRGAN_x2plus"},
        MODE_FULL_LENGTH_PORTRAIT: {"model": "RealESRGAN_x4plus", "description": "RealESRGAN_x4plus 4x->2160x3240"},
        MODE_COMPRESSION_REDUCTION: {"model": "RealESRGAN_x2plus", "description": "RealESRGAN_x2plus deblocking"},
        MODE_STRONG: {"model": "RealESRGAN_x4plus", "description": "Stronger RealESRGAN_x4plus"},
    }
    DEFAULT_BLEND_STRENGTH = 35
    TARGET_LANDSCAPE = (3840, 2160)
    TARGET_PORTRAIT = (2160, 3240)
    EnhancementConfig = None  # type: ignore[assignment,misc]
    EnhancementProgress = Any  # type: ignore[assignment,misc]
    EnhancementResult = Any  # type: ignore[assignment,misc]
    PhotoEnhancerEngine = None  # type: ignore[assignment,misc]

    SUPPORTED_PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}

    def discover_photos(paths: list[str | Path]) -> list[Path]:
        found: list[Path] = []
        seen: set[str] = set()
        for raw in paths:
            p = Path(raw)
            if p.is_file() and p.suffix.lower() in SUPPORTED_PHOTO_EXTS:
                k = str(p.resolve()).lower()
                if k not in seen:
                    seen.add(k)
                    found.append(p)
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and child.suffix.lower() in SUPPORTED_PHOTO_EXTS:
                        parts_l = [pt.lower() for pt in child.parts]
                        if "enhanced" in parts_l or "thumbs" in parts_l:
                            continue
                        k = str(child.resolve()).lower()
                        if k not in seen:
                            seen.add(k)
                            found.append(child)
        return found


def _read_rgb_pillow(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8).copy()
from framepick.ui_qt.icons import make_placeholder_thumb, make_rounded_pixmap, render_svg_pixmap
from framepick.ui_qt.tokens import ThemeTokens, get_tokens
from framepick.ui_qt.widgets import (
    IconSquareButton,
    LinkButton,
    OutputFolderField,
    SecondaryButton,
    StudioCard,
    StudioCheckBox,
    StudioComboBox,
    StudioPillBadge,
    StudioProgressBar,
    StudioSegmentedControl,
    StudioSlider,
)

PHOTO_FILTER = "Photographs (*.jpg *.jpeg *.png *.webp *.tif *.tiff *.bmp);;All Files (*.*)"


def _photo_key(path: Path) -> str:
    try:
        return str(path.resolve()).lower()
    except Exception:
        return str(path).lower()


def _file_sig(path: Path) -> tuple[str, int, int]:
    key = _photo_key(path)
    try:
        st = path.stat()
        return (key, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (key, -1, -1)


def _format_model_name(model_key: str) -> str:
    # RealESRGAN_x2plus -> Real-ESRGAN x2plus (matches 02-AI-Photo-Enhancer.png)
    return model_key.replace("RealESRGAN_", "Real-ESRGAN ").replace("_", " ")


def _rgb_to_qimage(rgb: np.ndarray) -> QImage:
    h, w, _ch = rgb.shape
    contig = np.ascontiguousarray(rgb, dtype=np.uint8)
    return QImage(contig.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


class PreviewPairCache:
    """Thread-safe bounded LRU cache for (before_rgb, after_rgb) saved preview pairs."""

    def __init__(self, max_entries: int = 6) -> None:
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._items: OrderedDict[tuple[str, int, int, str, int, int], tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0

    def _make_key(self, input_path: Path, output_path: Path) -> tuple[str, int, int, str, int, int]:
        ik, im, isz = _file_sig(input_path)
        ok, om, osz = _file_sig(output_path)
        return (ik, im, isz, ok, om, osz)

    def get(self, input_path: Path, output_path: Path) -> Optional[tuple[np.ndarray, np.ndarray]]:
        key = self._make_key(input_path, output_path)
        with self._lock:
            pair = self._items.get(key)
            if pair is not None:
                self._items.move_to_end(key)
                self.hits += 1
                return pair
            self.misses += 1
            return None

    def put(self, input_path: Path, output_path: Path, before_rgb: np.ndarray, after_rgb: np.ndarray) -> None:
        key = self._make_key(input_path, output_path)
        with self._lock:
            self._items[key] = (before_rgb, after_rgb)
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self.hits = 0
            self.misses = 0

    def estimated_bytes(self) -> int:
        with self._lock:
            return sum(int(b.nbytes) + int(a.nbytes) for b, a in self._items.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def load_saved_preview_pair(input_path: Path, output_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read original input and actual saved enhanced output strictly read-only as RGB uint8."""
    inp = Path(input_path)
    out = Path(output_path)
    if not inp.is_file():
        raise FileNotFoundError(f"Original input photo not found: {inp}")
    if not out.is_file():
        raise FileNotFoundError(f"Saved enhanced output not found: {out}")

    before_rgb = _read_rgb_pillow(inp)
    if before_rgb.size == 0:
        raise IOError(f"Original input photo is empty or corrupt: {inp.name}")
    after_rgb = _read_rgb_pillow(out)
    if after_rgb.size == 0:
        raise IOError(f"Saved enhanced output is empty or corrupt: {out.name}")

    ah, aw = after_rgb.shape[:2]
    bh, bw = before_rgb.shape[:2]
    if (bw, bh) != (aw, ah):
        before_rgb = np.asarray(Image.fromarray(before_rgb).resize((aw, ah), Image.Resampling.LANCZOS), dtype=np.uint8)

    return before_rgb, after_rgb


def _infer_photo_orientation_label(path: Path, img: Optional[np.ndarray] = None) -> tuple[str, str]:
    """Return display (label, dims_text) matching approved reference metadata rows."""
    name_u = path.name.upper()
    if img is not None and img.size > 0:
        h, w = img.shape[:2]
        if h > w or name_u.startswith("DSCP"):
            return ("Portrait", f"{TARGET_PORTRAIT[0]} × {TARGET_PORTRAIT[1]}")
        return ("Landscape", f"{TARGET_LANDSCAPE[0]} × {TARGET_LANDSCAPE[1]}")
    if name_u.startswith("DSCP"):
        return ("Portrait", f"{TARGET_PORTRAIT[0]} × {TARGET_PORTRAIT[1]}")
    if name_u.startswith("DSCL"):
        return ("Landscape", f"{TARGET_LANDSCAPE[0]} × {TARGET_LANDSCAPE[1]}")
    return ("Output", "Auto (4K / 2:3)")


class _ComparisonPane(QWidget):
    """Anti-aliased rounded photo pane with overlay label, Fit/100% zoom, and sync drag-pan."""

    pan_changed = Signal(float, float)
    zoom_toggled = Signal()

    def __init__(self, badge_label: str, *, tokens: ThemeTokens, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._badge_label = badge_label
        self._tokens = tokens
        self._qimg: Optional[QImage] = None
        self._zoom_100 = False
        self._pan_cx = 0.5
        self._pan_cy = 0.5
        self._placeholder = ""
        self._is_error = False
        self._drag_origin: Optional[tuple[float, float, float, float]] = None
        self._cover_fit = False
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(180, 180)
        self.setMouseTracking(True)

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.update()

    def set_image(self, qimg: Optional[QImage], *, placeholder: str = "", is_error: bool = False, cover_fit: bool = False) -> None:
        self._qimg = qimg
        self._placeholder = placeholder
        self._is_error = is_error
        self._cover_fit = cover_fit
        self.update()

    def set_zoom(self, zoom_100: bool) -> None:
        self._zoom_100 = zoom_100
        self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor if zoom_100 else Qt.CursorShape.ArrowCursor))
        self.update()

    def set_pan(self, cx: float, cy: float) -> None:
        self._pan_cx = max(0.0, min(1.0, cx))
        self._pan_cy = max(0.0, min(1.0, cy))
        self.update()

    def mousePressEvent(self, event) -> None:
        if self._zoom_100 and self._qimg is not None and event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            self._drag_origin = (float(pos.x()), float(pos.y()), self._pan_cx, self._pan_cy)
            self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._zoom_100 and self._drag_origin is not None and self._qimg is not None:
            sx, sy, ox, oy = self._drag_origin
            pos = event.position()
            iw = max(1.0, float(self._qimg.width()))
            ih = max(1.0, float(self._qimg.height()))
            ncx = max(0.0, min(1.0, ox - (float(pos.x()) - sx) / iw))
            ncy = max(0.0, min(1.0, oy - (float(pos.y()) - sy) / ih))
            self._pan_cx, self._pan_cy = ncx, ncy
            self.pan_changed.emit(ncx, ncy)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_origin is not None:
            self._drag_origin = None
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor if self._zoom_100 else Qt.CursorShape.ArrowCursor))
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self.zoom_toggled.emit()
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 8.0, 8.0)

        p.fillPath(clip, QColor("#14161a"))
        p.save()
        p.setClipPath(clip)

        if self._qimg is not None and not self._qimg.isNull():
            iw, ih = self._qimg.width(), self._qimg.height()
            cw, ch = rect.width(), rect.height()
            if self._zoom_100:
                cx = self._pan_cx * iw
                cy = self._pan_cy * ih
                # 1:1 native pixel window centered at pan coordinates
                src_w = min(float(iw), cw)
                src_h = min(float(ih), ch)
                sx = max(0.0, min(float(iw) - src_w, cx - src_w * 0.5))
                sy = max(0.0, min(float(ih) - src_h, cy - src_h * 0.5))
                dx = rect.left() + (cw - src_w) * 0.5
                dy = rect.top() + (ch - src_h) * 0.5
                p.drawImage(QRectF(dx, dy, src_w, src_h), self._qimg, QRectF(sx, sy, src_w, src_h))
            elif self._cover_fit:
                scale = max(cw / max(1.0, float(iw)), ch / max(1.0, float(ih)))
                src_w = cw / scale
                src_h = ch / scale
                sx = (iw - src_w) * 0.5
                sy = (ih - src_h) * 0.42  # preserve headroom slightly above vertical center
                sy = max(0.0, min(float(ih) - src_h, sy))
                p.drawImage(rect, self._qimg, QRectF(sx, sy, src_w, src_h))
            else:
                scale = min(cw / max(1.0, float(iw)), ch / max(1.0, float(ih)))
                dw = iw * scale
                dh = ih * scale
                dx = rect.left() + (cw - dw) * 0.5
                dy = rect.top() + (ch - dh) * 0.5
                p.drawImage(QRectF(dx, dy, dw, dh), self._qimg, QRectF(0, 0, iw, ih))
        elif self._placeholder:
            f = QFont(t.font_family)
            f.setPixelSize(14)
            p.setFont(f)
            p.setPen(QColor(t.status_danger if self._is_error else t.fg_muted))
            text_rect = rect.adjusted(26.0, 44.0, -26.0, -26.0)
            p.drawText(text_rect, int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), self._placeholder)

        # Dark translucent overlay pill ("Before" / "After") matching 02-AI-Photo-Enhancer.png
        f = QFont(t.font_family)
        f.setPixelSize(14)
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        tw = QFontMetrics(f).horizontalAdvance(self._badge_label)
        pill = QRectF(rect.left() + 12.0, rect.top() + 12.0, tw + 24.0, 28.0)
        pp = QPainterPath()
        pp.addRoundedRect(pill, 6.0, 6.0)
        p.fillPath(pp, QColor(14, 16, 20, 195))
        p.setPen(QPen(QColor(255, 255, 255, 42), 1.0))
        p.drawPath(pp)
        p.setPen(QColor("#f5f7fb"))
        p.drawText(pill, int(Qt.AlignmentFlag.AlignCenter), self._badge_label)

        p.restore()
        p.setPen(QPen(QColor(t.border_card), 1.0))
        p.drawPath(clip)
        p.end()


class _FilmstripCard(QFrame):
    """Single clickable thumbnail inside the Enhancer filmstrip."""

    clicked = Signal(int)

    def __init__(
        self,
        index: int,
        pixmap: Optional[QPixmap],
        *,
        active: bool,
        status: str,  # "pending" | "done" | "failed"
        width: int,
        height: int,
        tokens: ThemeTokens,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._index = index
        self._pixmap = pixmap
        self._active = active
        self._status = status
        self._tokens = tokens
        self._hovered = False
        self.setFixedSize(width, height)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def set_state(self, *, active: bool, status: str) -> None:
        self._active = active
        self._status = status
        self.update()

    def set_pixmap(self, pm: QPixmap) -> None:
        self._pixmap = pm
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._index)
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(1.5, 1.5, self.width() - 3.0, self.height() - 3.0)
        dpr = max(1.0, self.devicePixelRatioF())
        tw = max(1, int(rect.width()))
        th = max(1, int(rect.height()))
        if self._pixmap is not None and not self._pixmap.isNull():
            rounded = make_rounded_pixmap(self._pixmap, tw, th, 6.0, dpr)
        else:
            rounded = make_placeholder_thumb(tw, th, 6.0, dpr)
        p.drawPixmap(rect, rounded, QRectF(0, 0, rounded.width(), rounded.height()))

        # Subtle status dot / badge for completed or failed items
        if self._status == "done":
            badge = QRectF(rect.right() - 20.0, rect.top() + 5.0, 15.0, 15.0)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#16a34a"))
            p.drawEllipse(badge)
            cm = render_svg_pixmap("check", 10, 10, "#ffffff", int(round(dpr * 100)))
            p.drawPixmap(QRectF(badge.left() + 2.5, badge.top() + 2.5, 10.0, 10.0), cm, QRectF(0, 0, cm.width(), cm.height()))
        elif self._status == "failed":
            badge = QRectF(rect.right() - 20.0, rect.top() + 5.0, 15.0, 15.0)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t.status_danger))
            p.drawEllipse(badge)
            f = QFont(t.font_family)
            f.setPixelSize(11)
            f.setWeight(QFont.Weight.Bold)
            p.setFont(f)
            p.setPen(QColor("#ffffff"))
            p.drawText(badge, int(Qt.AlignmentFlag.AlignCenter), "!")

        # Ensure border stroke never inherits solid badge brush!
        p.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        path.addRoundedRect(rect, 6.0, 6.0)
        if self._active:
            # Subtle blue outer glow ring matching 02-AI-Photo-Enhancer.png active thumbnail
            halo = QPainterPath()
            halo.addRoundedRect(rect.adjusted(-1.0, -1.0, 1.0, 1.0), 7.0, 7.0)
            gc = QColor(t.accent_top)
            gc.setAlpha(110)
            p.setPen(QPen(gc, 2.2))
            p.drawPath(halo)
            p.setPen(QPen(QColor(t.accent_edge_highlight), 2.0))
            p.drawPath(path)
        elif self._status == "failed":
            p.setPen(QPen(QColor(t.status_danger), 1.4))
            p.drawPath(path)
        elif self._hovered:
            p.setPen(QPen(QColor(t.border_input_hover), 1.2))
            p.drawPath(path)
        else:
            p.setPen(QPen(QColor(t.border_card), 1.0))
            p.drawPath(path)
        p.end()


class EnhancerScreen(QWidget):
    """Exact visual & functional PySide6 implementation of Screen 02 (02-AI-Photo-Enhancer.png)."""

    footer_state_changed = Signal()
    photos_changed = Signal(int)

    # Thread-safe Qt signals for background worker -> main UI thread delivery
    _sig_hw_probed = Signal(str)
    _sig_progress = Signal(object)
    _sig_photo_done = Signal(object)
    _sig_batch_done = Signal(object)
    _sig_batch_crash = Signal(str)
    _sig_preview_done = Signal(int, object, object, object)
    _sig_preview_err = Signal(int, str)
    _sig_saved_ready = Signal(int, object, object, object)
    _sig_saved_err = Signal(int, object, str)

    def __init__(
        self,
        *,
        tokens: Optional[ThemeTokens] = None,
        default_output: str = str(DEFAULT_OUTPUT_DIR),
        probe_hardware: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._compact_mode = False
        self._is_closing = False

        self._photo_paths: list[Path] = []
        self._photo_thumbs: dict[str, QPixmap] = {}
        self._film_cards: list[_FilmstripCard] = []
        self._completed_results: list[EnhancementResult] = []
        self._completed_by_key: dict[str, EnhancementResult] = {}
        self._failed_by_key: dict[str, EnhancementResult] = {}
        self._active_index: int = -1
        self._user_selected_completed: bool = False

        self._preview_cache = PreviewPairCache(max_entries=6)
        self._preview_request_id: int = 0
        self._preview_mode: str = "none"  # none | loading | temporary | saved | error
        self._active_preview_result: Optional[EnhancementResult] = None
        self._zoom_100 = False
        self._pan_cx = 0.5
        self._pan_cy = 0.5
        self._inference_calls: int = 0
        self._demo_cover_fit: bool = False

        self._is_running = False
        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._preview_worker: Optional[threading.Thread] = None
        self._saved_loader_worker: Optional[threading.Thread] = None
        self._probe_worker: Optional[threading.Thread] = None

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._connect_worker_signals()
        self._build_ui(default_output)

        if probe_hardware:
            self.probe_hardware_async()

    def _connect_worker_signals(self) -> None:
        self._sig_hw_probed.connect(self._on_hw_probed)
        self._sig_progress.connect(self._on_progress_update)
        self._sig_photo_done.connect(self._on_photo_done)
        self._sig_batch_done.connect(self._on_batch_done)
        self._sig_batch_crash.connect(self._on_batch_crash)
        self._sig_preview_done.connect(self._on_temp_preview_done)
        self._sig_preview_err.connect(self._on_temp_preview_err)
        self._sig_saved_ready.connect(self._on_saved_pair_ready)
        self._sig_saved_err.connect(self._on_saved_pair_err)

    def _build_ui(self, default_output: str) -> None:
        t = self._tokens
        root = QVBoxLayout(self)
        root.setContentsMargins(t.outer_margin_x, t.content_top_gap, t.outer_margin_x, t.batch_bottom_gap)
        root.setSpacing(t.batch_top_gap)

        # ---- Top Split (~68% Before/After | ~32% Source photos & Enhancement settings) ----
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(t.card_gap)

        self._left_card = self._build_preview_card()
        self._right_card = self._build_inspector_card(default_output)

        top_row.addWidget(self._left_card, 686)
        top_row.addWidget(self._right_card, 314)
        root.addLayout(top_row, 1)

        # ---- Bottom Full-Width Enhancement Progress Card ----
        self._progress_card = self._build_progress_card()
        root.addWidget(self._progress_card, 0)
        self._refresh_icons()

    def _build_preview_card(self) -> StudioCard:
        t = self._tokens
        card = StudioCard(self, tokens=t, variant="standard")
        card.setMinimumWidth(580)

        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 12, 16, 14)
        lay.setSpacing(10)
        self._left_lay = lay

        # Header row: Before / After + status pill + stretch + zoom icon + Fit|100% segmented
        hdr = QHBoxLayout()
        hdr.setContentsMargins(4, 0, 2, 0)
        hdr.setSpacing(12)

        self._ba_title = QLabel("Before / After", card)
        self._ba_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 24px; font-weight: 600;")
        hdr.addWidget(self._ba_title)

        self._badge = StudioPillBadge("Preview ready", "neutral", card)
        hdr.addWidget(self._badge)

        hdr.addStretch(1)

        self._zoom_icon_btn = QWidget(card)
        self._zoom_icon_btn.setFixedSize(30, 30)
        self._zoom_icon_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._zoom_icon_btn.mousePressEvent = lambda _e: self._toggle_zoom()  # type: ignore[method-assign]
        zi_lay = QHBoxLayout(self._zoom_icon_btn)
        zi_lay.setContentsMargins(3, 3, 3, 3)
        self._zoom_icon_lbl = QLabel(self._zoom_icon_btn)
        self._zoom_icon_lbl.setFixedSize(24, 24)
        zi_lay.addWidget(self._zoom_icon_lbl)
        hdr.addWidget(self._zoom_icon_btn)

        self._zoom_seg = StudioSegmentedControl(
            [("Fit", "fit"), ("100%", "100")],
            initial="fit",
            height=36,
            tokens=t,
            parent=card,
        )
        self._zoom_seg.setFixedWidth(182)
        self._zoom_seg.changed.connect(self._on_zoom_changed)
        hdr.addWidget(self._zoom_seg)
        lay.addLayout(hdr)

        # Dual side-by-side image panes
        panes_row = QHBoxLayout()
        panes_row.setContentsMargins(0, 0, 0, 0)
        panes_row.setSpacing(10)

        self._before_pane = _ComparisonPane("Before", tokens=t, parent=card)
        self._after_pane = _ComparisonPane("After", tokens=t, parent=card)
        self._before_pane.pan_changed.connect(self._after_pane.set_pan)
        self._after_pane.pan_changed.connect(self._before_pane.set_pan)
        self._before_pane.zoom_toggled.connect(self._toggle_zoom)
        self._after_pane.zoom_toggled.connect(self._toggle_zoom)

        panes_row.addWidget(self._before_pane, 1)
        panes_row.addWidget(self._after_pane, 1)
        lay.addLayout(panes_row, 1)

        # Bottom thumbnail filmstrip + selected filename/counter + < > navigation
        film_row = QHBoxLayout()
        film_row.setContentsMargins(0, 2, 0, 0)
        film_row.setSpacing(12)

        self._film_scroll = QScrollArea(card)
        self._film_scroll.setWidgetResizable(True)
        self._film_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._film_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._film_scroll.setFixedHeight(84)
        self._film_host = QWidget()
        self._film_lay = QHBoxLayout(self._film_host)
        self._film_lay.setContentsMargins(2, 2, 2, 2)
        self._film_lay.setSpacing(10)
        self._film_lay.addStretch(1)
        self._film_scroll.setWidget(self._film_host)
        film_row.addWidget(self._film_scroll, 1)

        meta_col = QVBoxLayout()
        meta_col.setContentsMargins(2, 4, 2, 4)
        meta_col.setSpacing(6)
        meta_col.addStretch(1)

        self._film_name_lbl = QLabel("No photo", card)
        self._film_name_lbl.setStyleSheet(f"color: {t.fg_primary}; font-size: 16px; font-weight: 600;")
        self._film_name_lbl.setMinimumWidth(148)
        meta_col.addWidget(self._film_name_lbl)

        pos_row = QHBoxLayout()
        pos_row.setContentsMargins(0, 0, 0, 0)
        pos_row.setSpacing(8)
        self._film_pos_lbl = QLabel("0 of 0", card)
        self._film_pos_lbl.setStyleSheet(f"color: {t.fg_muted}; font-size: 15px; font-weight: 400;")
        pos_row.addWidget(self._film_pos_lbl)
        pos_row.addStretch(1)
        self._prev_btn = IconSquareButton("chevron_left", size=34, tokens=t, parent=card)
        self._next_btn = IconSquareButton("chevron_right", size=34, tokens=t, parent=card)
        self._prev_btn.clicked.connect(lambda: self.step_selection(-1))
        self._next_btn.clicked.connect(lambda: self.step_selection(1))
        pos_row.addWidget(self._prev_btn)
        pos_row.addWidget(self._next_btn)
        meta_col.addLayout(pos_row)
        meta_col.addStretch(1)
        film_row.addLayout(meta_col)

        lay.addLayout(film_row)
        self._set_empty_placeholder("Add photographs, then click Preview selected or Start Enhancement.")
        return card

    def _build_inspector_card(self, default_output: str) -> StudioCard:
        t = self._tokens
        card = StudioCard(self, tokens=t, variant="right")
        card.setMinimumWidth(330)

        outer = QVBoxLayout(card)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea(card)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._insp_scroll = scroll

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(20, 14, 20, 14)
        lay.setSpacing(0)
        self._insp_lay = lay

        self._insp_spacers: list[tuple[QSpacerItem, int, int]] = []

        def _sp(full_px: int, comp_px: int) -> None:
            sp = QSpacerItem(0, full_px, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            lay.addItem(sp)
            self._insp_spacers.append((sp, full_px, comp_px))

        # Source photos header
        sh = QHBoxLayout()
        sh.setSpacing(10)
        self._src_title = QLabel("Source photos", body)
        self._src_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 22px; font-weight: 600;")
        sh.addWidget(self._src_title)
        self._src_count_lbl = QLabel("0 selected", body)
        self._src_count_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 14px; font-weight: 400; padding-top: 4px;")
        sh.addWidget(self._src_count_lbl)
        sh.addStretch(1)
        lay.addLayout(sh)

        _sp(10, 5)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        self._add_photos_btn = SecondaryButton("Add photos", icon_left="image_outline", height=40, pad_x=14, font_px=15, strong_border=True, tokens=t, parent=body)
        self._add_folder_btn = SecondaryButton("Add folder", icon_left="folder", height=40, pad_x=14, font_px=15, strong_border=True, tokens=t, parent=body)
        self._add_photos_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._add_folder_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._add_photos_btn.setMinimumWidth(120)
        self._add_folder_btn.setMinimumWidth(120)
        self._add_photos_btn.clicked.connect(self._on_add_photos)
        self._add_folder_btn.clicked.connect(self._on_add_folder)
        btn_row.addWidget(self._add_photos_btn, 1)
        btn_row.addWidget(self._add_folder_btn, 1)
        lay.addLayout(btn_row)

        _sp(14, 7)
        self._div1 = QFrame(body)
        self._div1.setFixedHeight(1)
        self._div1.setStyleSheet(f"background-color: {t.border_divider}; border: none;")
        lay.addWidget(self._div1)
        _sp(12, 6)

        # Enhancement settings header
        self._set_title = QLabel("Enhancement settings", body)
        self._set_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 22px; font-weight: 600;")
        lay.addWidget(self._set_title)
        _sp(10, 5)

        self._lbl_mode = QLabel("Mode", body)
        self._lbl_mode.setStyleSheet(f"color: {t.fg_secondary}; font-size: 15px; font-weight: 400;")
        lay.addWidget(self._lbl_mode)
        _sp(5, 3)

        self._mode_cb = StudioComboBox(list(ENHANCEMENT_MODES), height=40, tokens=t, parent=body)
        self._mode_cb.setCurrentText(MODE_NATURAL)  # Preserve installed default!
        self._mode_cb.currentTextChanged.connect(self._on_mode_changed)
        lay.addWidget(self._mode_cb)
        _sp(13, 6)

        # Strength label + % + premium blue slider (default 35%!)
        str_row = QHBoxLayout()
        self._lbl_strength = QLabel("Strength", body)
        self._lbl_strength.setStyleSheet(f"color: {t.fg_secondary}; font-size: 15px; font-weight: 400;")
        str_row.addWidget(self._lbl_strength)
        str_row.addStretch(1)
        self._strength_val_lbl = QLabel(f"{DEFAULT_BLEND_STRENGTH}%", body)
        self._strength_val_lbl.setStyleSheet(f"color: {t.fg_primary}; font-size: 15px; font-weight: 500;")
        str_row.addWidget(self._strength_val_lbl)
        lay.addLayout(str_row)
        _sp(3, 1)

        self._strength_slider = StudioSlider(value=DEFAULT_BLEND_STRENGTH, minimum=0, maximum=100, tokens=t, parent=body)
        self._strength_slider.value_changed.connect(self._on_strength_changed)
        lay.addWidget(self._strength_slider)
        _sp(12, 5)

        # Original video provenance checkbox (default ON for Natural Enhancement!)
        self._prov_cb = StudioCheckBox("Use original video when available", tokens=t, parent=body)
        self._prov_cb.setChecked(True)
        lay.addWidget(self._prov_cb)

        self._prov_sub = QLabel("Match the source frame using CSV.", body)
        self._prov_sub.setStyleSheet(f"color: {t.fg_muted}; font-size: 13px; padding-left: 26px;")
        lay.addWidget(self._prov_sub)
        _sp(14, 7)

        # Preview selected button (eye icon)
        self._preview_btn = SecondaryButton("Preview selected", icon_left="eye", height=42, pad_x=16, font_px=15, strong_border=True, tokens=t, parent=body)
        self._preview_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._preview_btn.clicked.connect(self.run_preview_selected)
        lay.addWidget(self._preview_btn)

        _sp(14, 7)
        self._div2 = QFrame(body)
        self._div2.setFixedHeight(1)
        self._div2.setStyleSheet(f"background-color: {t.border_divider}; border: none;")
        lay.addWidget(self._div2)
        _sp(11, 6)

        # Output folder
        self._lbl_output = QLabel("Output folder", body)
        self._lbl_output.setStyleSheet(f"color: {t.fg_secondary}; font-size: 15px; font-weight: 400;")
        lay.addWidget(self._lbl_output)
        _sp(5, 3)

        self._output_field = OutputFolderField(default_output, height=40, tokens=t, parent=body)
        self._output_field.browse_clicked.connect(self._on_browse_output)
        lay.addWidget(self._output_field)
        _sp(11, 5)

        # Metadata rows (Model / GPU / Orientation+Resolution) matching 02-AI-Photo-Enhancer.png
        self._meta_divs: list[QFrame] = []
        self._meta_lbls: list[QLabel] = []
        self._meta_vals: list[QLabel] = []
        self._meta_layouts: list[QHBoxLayout] = []

        def _meta_row(k_text: str, v_text: str) -> tuple[QLabel, QLabel]:
            rw = QHBoxLayout()
            rw.setContentsMargins(0, 6, 0, 6)
            kl = QLabel(k_text, body)
            kl.setFixedWidth(120)
            kl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 15px; font-weight: 400;")
            vl = QLabel(v_text, body)
            vl.setStyleSheet(f"color: {t.fg_primary}; font-size: 15px; font-weight: 400;")
            rw.addWidget(kl)
            rw.addWidget(vl, 1)
            lay.addLayout(rw)
            self._meta_lbls.append(kl)
            self._meta_vals.append(vl)
            self._meta_layouts.append(rw)
            return kl, vl

        def _meta_div() -> None:
            d = QFrame(body)
            d.setFixedHeight(1)
            d.setStyleSheet(f"background-color: {t.border_divider}; border: none;")
            lay.addWidget(d)
            self._meta_divs.append(d)

        init_model = _format_model_name(str(MODE_SPECS[MODE_NATURAL]["model"]))
        _, self._model_val_lbl = _meta_row("Model", init_model)
        _meta_div()
        _, self._gpu_val_lbl = _meta_row("GPU", "Detecting...")
        _meta_div()
        self._dim_key_lbl, self._dim_val_lbl = _meta_row("Output", "Auto (4K / 2:3)")

        lay.addStretch(1)

        # Subtle clear link only shown when photos exist (doesn't clutter reference!)
        self._clear_link = LinkButton("Clear photos", font_px=13, tokens=t, parent=body)
        self._clear_link.clicked.connect(self.clear_photos)
        self._clear_link.setVisible(False)
        lay.addWidget(self._clear_link, 0, Qt.AlignmentFlag.AlignRight)

        scroll.setWidget(body)
        outer.addWidget(scroll)
        return card

    def _build_progress_card(self) -> StudioCard:
        t = self._tokens
        card = StudioCard(self, tokens=t, variant="standard")
        card.setFixedHeight(90)

        lay = QVBoxLayout(card)
        lay.setContentsMargins(22, 13, 22, 14)
        lay.setSpacing(10)
        self._prog_lay = lay

        r1 = QHBoxLayout()
        self._status_lbl = QLabel("Ready to enhance", card)
        self._status_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 16px; font-weight: 400;")
        r1.addWidget(self._status_lbl)
        r1.addStretch(1)
        self._count_right_lbl = QLabel("0 of 0 photos", card)
        self._count_right_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 16px; font-weight: 400;")
        r1.addWidget(self._count_right_lbl)
        lay.addLayout(r1)

        self._progress_bar = StudioProgressBar(height=20, tokens=t, parent=card)
        lay.addWidget(self._progress_bar)
        return card

    def _refresh_icons(self) -> None:
        t = self._tokens
        dpr = max(1.0, self.devicePixelRatioF())
        self._zoom_icon_lbl.setPixmap(render_svg_pixmap("zoom_in", 22, 22, t.fg_secondary, int(round(dpr * 100))))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        compact = self.height() < 780
        if compact != self._compact_mode:
            self._compact_mode = compact
            self._apply_density(compact)

    def _apply_density(self, compact: bool) -> None:
        for sp, full_px, comp_px in self._insp_spacers:
            sp.changeSize(0, comp_px if compact else full_px, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        ctrl_h = 34 if compact else 40
        for w in (self._add_photos_btn, self._add_folder_btn, self._mode_cb, self._output_field):
            w.setFixedHeight(ctrl_h)
        self._preview_btn.setFixedHeight(36 if compact else 44)
        self._film_scroll.setFixedHeight(66 if compact else 84)
        self._left_lay.setContentsMargins(14 if compact else 16, 10 if compact else 12, 14 if compact else 16, 10 if compact else 14)
        self._left_lay.setSpacing(7 if compact else 10)
        self._insp_lay.setContentsMargins(16 if compact else 20, 10 if compact else 14, 18 if compact else 20, 10 if compact else 14)
        self._progress_card.setFixedHeight(78 if compact else 90)
        self._prog_lay.setContentsMargins(20 if compact else 22, 10 if compact else 13, 20 if compact else 22, 11 if compact else 14)
        self._rebuild_filmstrip()
        self._insp_lay.invalidate()
        self._reserve_scroll_gutter()
        for ml in self._meta_layouts:
            ml.setContentsMargins(0, 3 if compact else 6, 0, 3 if compact else 6)
        self._clear_link.setFixedHeight(22 if compact else 28)

    def _reserve_scroll_gutter(self) -> None:
        sb = self._insp_scroll.verticalScrollBar()
        right_pad = 16 if (sb is not None and sb.maximum() > 0) else (18 if self._compact_mode else 20)
        m = self._insp_lay.contentsMargins()
        if m.right() != right_pad:
            self._insp_lay.setContentsMargins(m.left(), m.top(), right_pad, m.bottom())

    def keyPressEvent(self, event: QKeyEvent) -> None:
        k = event.key()
        if k in (Qt.Key.Key_Up, Qt.Key.Key_Left):
            self.step_selection(-1)
            event.accept()
            return
        if k in (Qt.Key.Key_Down, Qt.Key.Key_Right):
            self.step_selection(1)
            event.accept()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Public API & State Getters (used by main window & tests)
    # ------------------------------------------------------------------
    def is_running(self) -> bool:
        return self._is_running

    def photo_count(self) -> int:
        return len(self._photo_paths)

    def completed_count(self) -> int:
        return len(self._completed_results)

    def inference_call_count(self) -> int:
        return self._inference_calls

    def preview_mode(self) -> str:
        return self._preview_mode

    def badge_text(self) -> str:
        return self._badge.text()

    def selected_index(self) -> int:
        return self._active_index

    def current_mode(self) -> str:
        return self._mode_cb.currentText()

    def strength_value(self) -> int:
        return self._strength_slider.value()

    def use_provenance(self) -> bool:
        return self._prov_cb.isChecked()

    def output_folder(self) -> str:
        return self._output_field.text()

    def enhanced_folder(self) -> Path:
        base = Path(self._output_field.text().strip() or str(DEFAULT_OUTPUT_DIR))
        enh = base / "Enhanced"
        return enh if enh.exists() else base

    def cache_size(self) -> int:
        return len(self._preview_cache)

    def cache_hits(self) -> int:
        return self._preview_cache.hits

    def apply_preset(self, mode: str, strength_percent: int, use_provenance: bool) -> None:
        """Apply a named preset explicitly without altering app startup defaults."""
        if mode in ENHANCEMENT_MODES:
            self._mode_cb.setCurrentText(mode)
        self._strength_slider.set_value(int(strength_percent), emit=True)
        self._prov_cb.setChecked(bool(use_provenance))

    def set_hardware_label(self, text: str) -> None:
        self._gpu_val_lbl.setText(text)

    def set_progress_state(self, fraction: float, status_text: str, count_text: str) -> None:
        self._progress_bar.set_value(fraction)
        self._status_lbl.setText(status_text)
        self._count_right_lbl.setText(count_text)

    def set_demo_preview(
        self,
        *,
        photo_paths: list[Path],
        thumbs: list[QPixmap],
        before_rgb: np.ndarray,
        after_rgb: np.ndarray,
        badge_kind: str = "preview",
        badge_text: str = "Preview only",
        status_text: str = "Ready to enhance",
        progress_fraction: float = 0.0,
        gpu_label: str = "Radeon Pro 560X",
        cover_fit: bool = True,
    ) -> None:
        """Populate non-client demonstration images for visual review without running AI inference."""
        self._photo_paths = list(photo_paths)
        self._photo_thumbs = {_photo_key(p): pm for p, pm in zip(photo_paths, thumbs)}
        self._completed_results.clear()
        self._completed_by_key.clear()
        self._failed_by_key.clear()
        self._active_index = 0 if photo_paths else -1
        self._demo_cover_fit = cover_fit
        self._src_count_lbl.setText(f"{len(photo_paths)} selected")
        self._clear_link.setVisible(len(photo_paths) > 0)
        self._gpu_val_lbl.setText(gpu_label)
        self.set_progress_state(progress_fraction, status_text, f"0 of {len(photo_paths)} photos")
        self._rebuild_filmstrip()
        self._update_filmstrip_meta()
        # Use actual before_rgb orientation (not cropped landscape filmstrip thumbnail!)
        if before_rgb.size > 0:
            bh, bw = before_rgb.shape[:2]
            if bh > bw:
                self._dim_key_lbl.setText("Portrait")
                self._dim_val_lbl.setText(f"{TARGET_PORTRAIT[0]} × {TARGET_PORTRAIT[1]}")
            else:
                self._dim_key_lbl.setText("Landscape")
                self._dim_val_lbl.setText(f"{TARGET_LANDSCAPE[0]} × {TARGET_LANDSCAPE[1]}")
        self._before_pane.set_image(_rgb_to_qimage(before_rgb), cover_fit=cover_fit)
        self._after_pane.set_image(_rgb_to_qimage(after_rgb), cover_fit=cover_fit)
        self._badge.set_kind(badge_kind, badge_text)
        self._preview_mode = "temporary" if badge_kind == "preview" else "saved"
        self.photos_changed.emit(len(photo_paths))

    def set_photos(self, paths: list[Path]) -> None:
        self._photo_paths = []
        self._photo_thumbs.clear()
        self._completed_results.clear()
        self._completed_by_key.clear()
        self._failed_by_key.clear()
        self._user_selected_completed = False
        self._preview_cache.clear()
        self._active_index = -1
        self._append_photos(paths)

    def clear_photos(self) -> None:
        if self._is_running:
            return
        self._photo_paths.clear()
        self._photo_thumbs.clear()
        self._completed_results.clear()
        self._completed_by_key.clear()
        self._failed_by_key.clear()
        self._active_index = -1
        self._user_selected_completed = False
        self._preview_request_id += 1
        self._preview_cache.clear()
        self._src_count_lbl.setText("0 selected")
        self._clear_link.setVisible(False)
        self.set_progress_state(0.0, "Ready to enhance", "0 of 0 photos")
        self._set_empty_placeholder("Add photographs, then click Preview selected or Start Enhancement.")
        self._rebuild_filmstrip()
        self._update_filmstrip_meta()
        self.photos_changed.emit(0)

    def register_completed_result(self, res: EnhancementResult, *, auto_display: bool = False) -> None:
        """Register a completed result (used by worker callback & regression tests)."""
        self._on_photo_done(res, force_display=auto_display)

    def probe_hardware_async(self) -> None:
        if not _HAS_ENHANCER_BACKEND:
            self._sig_hw_probed.emit("Backend venv required")
            return
        out_dir = Path(self._output_field.text().strip() or str(DEFAULT_OUTPUT_DIR))

        def _probe() -> None:
            if self._is_closing:
                return
            eng = PhotoEnhancerEngine(EnhancementConfig(output_dir=out_dir))
            try:
                info = eng.probe_environment()
                hw = info.get("hardware") or {}
                label = str(hw.get("acceleration_label") or "CPU")
                if not self._is_closing:
                    self._sig_hw_probed.emit(label)
            except Exception:
                if not self._is_closing:
                    self._sig_hw_probed.emit("CPU fallback")
            finally:
                eng.close()

        self._probe_worker = threading.Thread(target=_probe, daemon=True)
        self._probe_worker.start()

    # ------------------------------------------------------------------
    # Slots & Interactions
    # ------------------------------------------------------------------
    def _on_hw_probed(self, label: str) -> None:
        self._gpu_val_lbl.setText(label)

    def _on_mode_changed(self, mode_text: str) -> None:
        spec = MODE_SPECS.get(mode_text, MODE_SPECS[MODE_NATURAL])
        self._model_val_lbl.setText(_format_model_name(str(spec["model"])))

    def _on_strength_changed(self, val: int) -> None:
        self._strength_val_lbl.setText(f"{val}%")

    def _on_zoom_changed(self, val: str) -> None:
        self._zoom_100 = (val == "100")
        self._before_pane.set_zoom(self._zoom_100)
        self._after_pane.set_zoom(self._zoom_100)

    def _toggle_zoom(self) -> None:
        nxt = "fit" if self._zoom_100 else "100"
        self._zoom_seg.set_value(nxt, emit=True)

    def _on_add_photos(self) -> None:
        fps, _ = QFileDialog.getOpenFileNames(self, "Select Photographs", "", PHOTO_FILTER)
        if fps:
            self._append_photos(discover_photos([Path(p) for p in fps]))

    def _on_add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Photograph Folder")
        if folder:
            self._append_photos(discover_photos([Path(folder)]))

    def _on_browse_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder", self._output_field.text())
        if folder:
            self._output_field.set_text(folder)

    def _append_photos(self, paths: list[Path]) -> None:
        existing = {_photo_key(p) for p in self._photo_paths}
        added = 0
        for p in paths:
            k = _photo_key(p)
            if k not in existing:
                existing.add(k)
                self._photo_paths.append(p)
                added += 1
                self._load_thumb_for_photo(p)
        if added:
            if self._active_index < 0:
                self._active_index = 0
            n = len(self._photo_paths)
            self._src_count_lbl.setText(f"{n} selected")
            self._clear_link.setVisible(True)
            self.set_progress_state(0.0, f"Added {added} photo(s). Ready to enhance.", f"0 of {n} photos")
            self._rebuild_filmstrip()
            self._update_filmstrip_meta()
            self.photos_changed.emit(n)

    def _load_thumb_for_photo(self, path: Path) -> None:
        key = _photo_key(path)
        if key in self._photo_thumbs or not path.is_file():
            return
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im)
                if im.mode != "RGB":
                    im = im.convert("RGB")
                im.thumbnail((268, 268), Image.Resampling.LANCZOS)
                rgb = np.asarray(im, dtype=np.uint8).copy()
            self._photo_thumbs[key] = QPixmap.fromImage(_rgb_to_qimage(rgb))
        except Exception:
            pass

    def _rebuild_filmstrip(self) -> None:
        while self._film_lay.count():
            it = self._film_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._film_cards.clear()

        tw = 104 if self._compact_mode else 148
        th = 56 if self._compact_mode else 74

        for i, path in enumerate(self._photo_paths):
            k = _photo_key(path)
            if k in self._failed_by_key:
                st = "failed"
            elif k in self._completed_by_key:
                st = "done"
            else:
                st = "pending"
            card = _FilmstripCard(
                i,
                self._photo_thumbs.get(k),
                active=(i == self._active_index),
                status=st,
                width=tw,
                height=th,
                tokens=self._tokens,
                parent=self._film_host,
            )
            card.clicked.connect(self.select_index)
            self._film_lay.addWidget(card)
            self._film_cards.append(card)
        self._film_lay.addStretch(1)

    def _update_filmstrip_meta(self) -> None:
        if not self._photo_paths or self._active_index < 0:
            self._film_name_lbl.setText("No photo")
            self._film_pos_lbl.setText("0 of 0")
            self._dim_key_lbl.setText("Output")
            self._dim_val_lbl.setText("Auto (4K / 2:3)")
            self._prev_btn.setEnabled(False)
            self._next_btn.setEnabled(False)
            return
        idx = max(0, min(len(self._photo_paths) - 1, self._active_index))
        self._active_index = idx
        p = self._photo_paths[idx]
        self._film_name_lbl.setText(p.name)
        self._film_pos_lbl.setText(f"{idx + 1} of {len(self._photo_paths)}")
        dk, dv = _infer_photo_orientation_label(p)
        if p.exists() and not self._completed_by_key.get(_photo_key(p)):
            try:
                pm = self._photo_thumbs.get(_photo_key(p))
                if pm is not None and not pm.isNull():
                    dk, dv = ("Portrait", f"{TARGET_PORTRAIT[0]} × {TARGET_PORTRAIT[1]}") if pm.height() > pm.width() else ("Landscape", f"{TARGET_LANDSCAPE[0]} × {TARGET_LANDSCAPE[1]}")
            except Exception:
                pass
        res = self._completed_by_key.get(_photo_key(p))
        if res is not None and res.output_dimensions[0] > 0:
            dk = res.orientation or dk
            dv = f"{res.output_dimensions[0]} × {res.output_dimensions[1]}"
        elif p.is_file():
            try:
                with Image.open(p) as im:
                    w, h = im.size
                dk, dv = ("Portrait", f"{TARGET_PORTRAIT[0]} × {TARGET_PORTRAIT[1]}") if h > w else ("Landscape", f"{TARGET_LANDSCAPE[0]} × {TARGET_LANDSCAPE[1]}")
            except Exception:
                pass
        self._dim_key_lbl.setText(dk)
        self._dim_val_lbl.setText(dv)
        self._prev_btn.setEnabled(idx > 0)
        self._next_btn.setEnabled(idx < len(self._photo_paths) - 1)

    def step_selection(self, delta: int) -> None:
        if not self._photo_paths:
            return
        nxt = max(0, min(len(self._photo_paths) - 1, self._active_index + delta))
        if nxt != self._active_index:
            self.select_index(nxt)

    def select_index(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._photo_paths):
            return
        self._active_index = idx
        for i, fc in enumerate(self._film_cards):
            k = _photo_key(self._photo_paths[i])
            st = "failed" if k in self._failed_by_key else ("done" if k in self._completed_by_key else "pending")
            fc.set_state(active=(i == idx), status=st)
        self._update_filmstrip_meta()

        p = self._photo_paths[idx]
        k = _photo_key(p)
        if k in self._completed_by_key:
            self._user_selected_completed = True
            self._show_saved_result(self._completed_by_key[k])
        elif k in self._failed_by_key:
            fres = self._failed_by_key[k]
            self._set_error_placeholder(f"Enhancement failed for {p.name}: {fres.error or 'Unknown error'}", "Failed")
        else:
            # Do NOT run AI inference automatically on unenhanced photo selection
            self._preview_request_id += 1
            self._badge.set_kind("neutral", "Pending")
            self._preview_mode = "none"
            if p.is_file():
                try:
                    rgb = _read_rgb_pillow(p)
                    if rgb.size > 0:
                        qim = _rgb_to_qimage(rgb)
                        self._before_pane.set_image(qim, cover_fit=False)
                        self._after_pane.set_image(None, placeholder="Click 'Preview selected' or 'Start Enhancement' to generate output.")
                        return
                except Exception:
                    pass
            self._set_empty_placeholder(f"Selected {p.name}. Click 'Preview selected' or 'Start Enhancement'.")

    def _set_empty_placeholder(self, msg: str) -> None:
        self._preview_mode = "none"
        self._active_preview_result = None
        self._badge.set_kind("neutral", "Preview ready")
        self._before_pane.set_image(None, placeholder=msg)
        self._after_pane.set_image(None, placeholder=msg)

    def _set_error_placeholder(self, msg: str, badge_label: str = "Unavailable") -> None:
        self._preview_mode = "error"
        self._active_preview_result = None
        self._badge.set_kind("error", badge_label)
        self._before_pane.set_image(None, placeholder=msg, is_error=True)
        self._after_pane.set_image(None, placeholder=msg, is_error=True)

    # ------------------------------------------------------------------
    # Saved Output Preview (NO duplicate AI inference!)
    # ------------------------------------------------------------------
    def _show_saved_result(self, res: EnhancementResult) -> None:
        self._preview_request_id += 1
        req_id = self._preview_request_id
        inp = Path(res.input_path)
        out = Path(res.output_path) if res.output_path else None

        if not res.ok or out is None:
            self._set_error_placeholder(f"Saved enhanced output unavailable for {inp.name}: {res.error or 'Unknown error'}", "Unavailable")
            return
        if not out.is_file():
            self._set_error_placeholder(f"Saved enhanced output file is missing:\n{out}", "Missing file")
            return

        cached = self._preview_cache.get(inp, out)
        if cached is not None:
            self._apply_saved_pair(res, cached[0], cached[1], from_cache=True)
            return

        if not inp.is_file():
            self._set_error_placeholder(f"Original input file is missing:\n{inp}", "Missing file")
            return

        self._preview_mode = "loading"
        self._active_preview_result = res
        self._badge.set_kind("loading", "Loading saved...")
        msg = f"Loading saved output for {inp.name}..."
        self._before_pane.set_image(None, placeholder=msg)
        self._after_pane.set_image(None, placeholder=msg)

        def _load() -> None:
            try:
                b_rgb, a_rgb = load_saved_preview_pair(inp, out)
                self._preview_cache.put(inp, out, b_rgb, a_rgb)
                if not self._is_closing:
                    self._sig_saved_ready.emit(req_id, res, b_rgb, a_rgb)
            except Exception as exc:
                if not self._is_closing:
                    self._sig_saved_err.emit(req_id, res, str(exc))

        self._saved_loader_worker = threading.Thread(target=_load, daemon=True)
        self._saved_loader_worker.start()

    def _on_saved_pair_ready(self, req_id: int, res: object, before_rgb: object, after_rgb: object) -> None:
        if req_id != self._preview_request_id or self._is_closing:
            return
        self._apply_saved_pair(res, before_rgb, after_rgb, from_cache=False)  # type: ignore[arg-type]

    def _on_saved_pair_err(self, req_id: int, res: object, err: str) -> None:
        if req_id != self._preview_request_id or self._is_closing:
            return
        r: EnhancementResult = res  # type: ignore[assignment]
        self._set_error_placeholder(f"Unable to load saved preview for {r.input_path.name}:\n{err}", "Unavailable")

    def _apply_saved_pair(self, res: EnhancementResult, before_rgb: np.ndarray, after_rgb: np.ndarray, *, from_cache: bool) -> None:
        self._active_preview_result = res
        self._preview_mode = "saved"
        self._pan_cx, self._pan_cy = 0.5, 0.5
        self._before_pane.set_pan(0.5, 0.5)
        self._after_pane.set_pan(0.5, 0.5)
        self._before_pane.set_image(_rgb_to_qimage(before_rgb), cover_fit=False)
        self._after_pane.set_image(_rgb_to_qimage(after_rgb), cover_fit=False)
        self._badge.set_kind("saved", "Saved output · Cached" if from_cache else "Saved output")
        if res.output_dimensions[0] > 0:
            self._dim_key_lbl.setText(res.orientation or "Output")
            self._dim_val_lbl.setText(f"{res.output_dimensions[0]} × {res.output_dimensions[1]}")

    # ------------------------------------------------------------------
    # Manual Temporary Preview & Batch Enhancement
    # ------------------------------------------------------------------
    def _build_config(self) -> EnhancementConfig:
        return EnhancementConfig(
            mode=self._mode_cb.currentText(),
            strength_percent=max(0, min(100, int(self._strength_slider.value()))),
            output_dir=Path(self._output_field.text().strip() or str(DEFAULT_OUTPUT_DIR)),
            use_source_provenance=bool(self._prov_cb.isChecked()),
        )

    def run_preview_selected(self) -> None:
        if not _HAS_ENHANCER_BACKEND:
            QMessageBox.information(self, "Staging UI-Only Environment", "Run inside the full FramePick AI runtime (with OpenCV + .venv-enhancer) for live Real-ESRGAN inference.")
            return
        if self._is_running:
            QMessageBox.information(self, "Busy", "Wait for the active enhancement batch to finish first.")
            return
        if not self._photo_paths or self._active_index < 0:
            QMessageBox.information(self, "No Photo Selected", "Add and select a photograph first.")
            return
        if self._preview_worker and self._preview_worker.is_alive():
            return

        target = self._photo_paths[self._active_index]
        cfg = self._build_config()
        self._preview_request_id += 1
        req_id = self._preview_request_id
        self._inference_calls += 1
        self._preview_btn.setEnabled(False)
        self._badge.set_kind("loading", "Generating preview...")
        self._status_lbl.setText(f"Generating temporary preview for {target.name}...")

        def _job() -> None:
            eng = PhotoEnhancerEngine(cfg)
            try:
                b_bgr, a_bgr, res = eng.enhance_single_in_memory(target, photo_index=1, total_photos=1)
                if not self._is_closing:
                    self._sig_preview_done.emit(
                        req_id,
                        b_bgr[:, :, ::-1].copy(),
                        a_bgr[:, :, ::-1].copy(),
                        res,
                    )
            except Exception as exc:
                if not self._is_closing:
                    self._sig_preview_err.emit(req_id, str(exc))
            finally:
                eng.close()

        self._preview_worker = threading.Thread(target=_job, daemon=True)
        self._preview_worker.start()

    def _on_temp_preview_done(self, req_id: int, before_rgb: object, after_rgb: object, res: object) -> None:
        self._preview_btn.setEnabled(True)
        if req_id != self._preview_request_id or self._is_closing:
            return
        r: EnhancementResult = res  # type: ignore[assignment]
        self._active_preview_result = r
        self._preview_mode = "temporary"
        self._before_pane.set_image(_rgb_to_qimage(before_rgb), cover_fit=False)  # type: ignore[arg-type]
        self._after_pane.set_image(_rgb_to_qimage(after_rgb), cover_fit=False)  # type: ignore[arg-type]
        self._badge.set_kind("preview", "Preview only")
        self._status_lbl.setText(f"Temporary preview ready for {r.input_path.name} (unsaved)")

    def _on_temp_preview_err(self, req_id: int, err: str) -> None:
        self._preview_btn.setEnabled(True)
        if req_id != self._preview_request_id or self._is_closing:
            return
        self._set_error_placeholder(f"Preview failed:\n{err}", "Preview error")
        self._status_lbl.setText("Preview failed")

    def start_enhancement(self) -> None:
        if not _HAS_ENHANCER_BACKEND:
            QMessageBox.information(self, "Staging UI-Only Environment", "Run inside the full FramePick AI runtime (with OpenCV + .venv-enhancer) for live Real-ESRGAN batch enhancement.")
            return
        if self._is_running:
            return
        if not self._photo_paths:
            QMessageBox.information(self, "No Photographs", "Add at least one photograph or folder first.")
            return

        cfg = self._build_config()
        photos = list(self._photo_paths)
        self._pause_event.clear()
        self._cancel_event.clear()
        self._is_running = True
        self._user_selected_completed = False
        self._completed_results.clear()
        self._completed_by_key.clear()
        self._failed_by_key.clear()
        self._preview_request_id += 1
        self._inference_calls += len(photos)
        self._preview_btn.setEnabled(False)
        self.set_progress_state(0.0, f"Enhancing 0 of {len(photos)} photos...", f"0 of {len(photos)} photos")
        self._badge.set_kind("loading", "Enhancing...")
        self._rebuild_filmstrip()
        self.footer_state_changed.emit()

        def _run() -> None:
            eng = PhotoEnhancerEngine(
                config=cfg,
                pause_event=self._pause_event,
                cancel_event=self._cancel_event,
                progress_callback=lambda upd: None if self._is_closing else self._sig_progress.emit(upd),
            )
            try:
                results = eng.enhance_batch(
                    photos,
                    on_photo_complete=lambda r: None if self._is_closing else self._sig_photo_done.emit(r),
                )
                if not self._is_closing:
                    self._sig_batch_done.emit(results)
            except Exception as exc:
                if not self._is_closing:
                    self._sig_batch_crash.emit(str(exc))
            finally:
                eng.close()

        self._worker = threading.Thread(target=_run, daemon=True)
        self._worker.start()

    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def pause_enhancement(self) -> None:
        if self._is_running and not self._pause_event.is_set():
            self._pause_event.set()
            self._badge.set_kind("preview", "Paused")
            self._status_lbl.setText("Paused — click Resume to continue")
            self.footer_state_changed.emit()

    def resume_enhancement(self) -> None:
        if self._is_running and self._pause_event.is_set():
            self._pause_event.clear()
            self._badge.set_kind("loading", "Enhancing...")
            self._status_lbl.setText("Resuming enhancement...")
            self.footer_state_changed.emit()

    def cancel_enhancement(self) -> None:
        if self._is_running:
            self._cancel_event.set()
            self._pause_event.clear()
            self._status_lbl.setText("Cancelling after current tile...")

    def _on_progress_update(self, upd: object) -> None:
        u: EnhancementProgress = upd  # type: ignore[assignment]
        self._progress_bar.set_value(u.overall_fraction)
        self._status_lbl.setText(u.message)
        done = max(0, min(u.total_photos, u.photo_index if u.stage == "done" else max(0, u.photo_index - 1)))
        self._count_right_lbl.setText(f"{done} of {u.total_photos} photos")

    def _on_photo_done(self, res_obj: object, *, force_display: bool = False) -> None:
        res: EnhancementResult = res_obj  # type: ignore[assignment]
        k = _photo_key(res.input_path)
        if res.ok:
            self._completed_by_key[k] = res
            if not any(_photo_key(r.input_path) == k for r in self._completed_results):
                self._completed_results.append(res)
            self._failed_by_key.pop(k, None)
        else:
            self._failed_by_key[k] = res

        # Update matching filmstrip card badge without full rebuild
        for i, p in enumerate(self._photo_paths):
            if _photo_key(p) == k and i < len(self._film_cards):
                self._film_cards[i].set_state(active=(i == self._active_index), status="done" if res.ok else "failed")
                if (force_display or (res.ok and len(self._completed_results) == 1 and not self._user_selected_completed)):
                    self._active_index = i
                    for j, fc in enumerate(self._film_cards):
                        jk = _photo_key(self._photo_paths[j])
                        jst = "failed" if jk in self._failed_by_key else ("done" if jk in self._completed_by_key else "pending")
                        fc.set_state(active=(j == i), status=jst)
                    self._update_filmstrip_meta()
                    self._show_saved_result(res)
                break

    def _on_batch_done(self, results_obj: object) -> None:
        results: list[EnhancementResult] = list(results_obj)  # type: ignore[arg-type]
        self._is_running = False
        self._preview_btn.setEnabled(True)
        ok_cnt = sum(1 for r in results if r.ok)
        fail_cnt = sum(1 for r in results if not r.ok)
        total = len(self._photo_paths)
        frac = 1.0 if not self._cancel_event.is_set() else (len(results) / max(1, total))
        if self._cancel_event.is_set():
            msg = f"Cancelled — {ok_cnt} enhanced"
        elif fail_cnt > 0:
            msg = f"Completed with errors — {ok_cnt} enhanced, {fail_cnt} failed"
        else:
            msg = f"Completed — {ok_cnt} of {total} photos enhanced"
        self.set_progress_state(frac, msg, f"{ok_cnt} of {total} photos")
        if ok_cnt > 0 and not self._user_selected_completed and self._preview_mode != "saved":
            first_ok = next((r for r in results if r.ok), None)
            if first_ok is not None:
                self._on_photo_done(first_ok, force_display=True)
        self.footer_state_changed.emit()

    def _on_batch_crash(self, err: str) -> None:
        self._is_running = False
        self._preview_btn.setEnabled(True)
        self._status_lbl.setText(f"Enhancement error: {err}")
        self._badge.set_kind("error", "Error")
        self.footer_state_changed.emit()

    # ------------------------------------------------------------------
    # Theme Sync & Safe Shutdown
    # ------------------------------------------------------------------
    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        for c in (self._left_card, self._right_card, self._progress_card):
            c.set_tokens(tokens)
        self._ba_title.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 24px; font-weight: 600;")
        self._film_name_lbl.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 16px; font-weight: 600;")
        self._film_pos_lbl.setStyleSheet(f"color: {tokens.fg_muted}; font-size: 15px; font-weight: 400;")
        self._src_title.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 22px; font-weight: 600;")
        self._src_count_lbl.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 14px; font-weight: 400; padding-top: 4px;")
        self._set_title.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 22px; font-weight: 600;")
        self._lbl_mode.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 15px; font-weight: 400;")
        self._lbl_strength.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 15px; font-weight: 400;")
        self._strength_val_lbl.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 15px; font-weight: 500;")
        self._prov_sub.setStyleSheet(f"color: {tokens.fg_muted}; font-size: 13px; padding-left: 26px;")
        self._lbl_output.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 15px; font-weight: 400;")
        self._status_lbl.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 16px; font-weight: 400;")
        self._count_right_lbl.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 16px; font-weight: 400;")
        for d in [self._div1, self._div2, *self._meta_divs]:
            d.setStyleSheet(f"background-color: {tokens.border_divider}; border: none;")
        for kl in self._meta_lbls:
            kl.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 15px; font-weight: 400;")
        for vl in self._meta_vals:
            vl.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 15px; font-weight: 400;")
        for ctrl in (
            self._before_pane,
            self._after_pane,
            self._zoom_seg,
            self._prev_btn,
            self._next_btn,
            self._add_photos_btn,
            self._add_folder_btn,
            self._mode_cb,
            self._strength_slider,
            self._prov_cb,
            self._preview_btn,
            self._output_field,
            self._progress_bar,
            self._clear_link,
        ):
            ctrl.set_tokens(tokens)
        self._rebuild_filmstrip()
        self._refresh_icons()

    def shutdown(self) -> None:
        self._is_closing = True
        self._cancel_event.set()
        self._pause_event.clear()
        self._preview_request_id += 1
        for th in (self._worker, self._preview_worker, self._saved_loader_worker, self._probe_worker):
            if th is not None and th.is_alive():
                th.join(timeout=1.0)
