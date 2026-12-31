"""Pure-local crisp SVG vector icons & DPR-aware rounded thumbnail helpers for PySide6."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPixmap
from PySide6.QtSvg import QSvgRenderer

# Clean uniform-stroke SVG paths matching approved 01-Extractor.png icons (zero emoji/Unicode!)
_SVG_DEFS: dict[str, str] = {
    # EXACT brand logo: CRISP WHITE play triangle inside BLUE viewfinder corner brackets!
    "brand_logo": """
        <svg viewBox="0 0 54 46" fill="none" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <linearGradient id="fpb" x1="0" y1="0" x2="0" y2="46" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stop-color="#5aa0ff"/>
              <stop offset="100%" stop-color="#3070ef"/>
            </linearGradient>
          </defs>
          <path d="M5 15V7.5C5 5.84 6.34 4.5 8 4.5H15.5" stroke="url(#fpb)" stroke-width="4.4" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M38.5 4.5H46C47.66 4.5 49 5.84 49 7.5V15" stroke="url(#fpb)" stroke-width="4.4" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M49 31V38.5C49 40.16 47.66 41.5 46 41.5H38.5" stroke="url(#fpb)" stroke-width="4.4" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M15.5 41.5H8C6.34 41.5 5 40.16 5 38.5V31" stroke="url(#fpb)" stroke-width="4.4" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M21.5 14.2L36.2 23L21.5 31.8V14.2Z" fill="#ffffff" stroke="#ffffff" stroke-width="1.4" stroke-linejoin="round"/>
        </svg>
    """,
    # Filmstrip icon (Extractor tab)
    "nav_extractor": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <rect x="3" y="4.5" width="18" height="15" rx="2.5" stroke="{color}" stroke-width="1.75"/>
          <line x1="7.5" y1="4.5" x2="7.5" y2="19.5" stroke="{color}" stroke-width="1.6"/>
          <line x1="16.5" y1="4.5" x2="16.5" y2="19.5" stroke="{color}" stroke-width="1.6"/>
          <line x1="3" y1="9.5" x2="7.5" y2="9.5" stroke="{color}" stroke-width="1.6"/>
          <line x1="3" y1="14.5" x2="7.5" y2="14.5" stroke="{color}" stroke-width="1.6"/>
          <line x1="16.5" y1="9.5" x2="21" y2="9.5" stroke="{color}" stroke-width="1.6"/>
          <line x1="16.5" y1="14.5" x2="21" y2="14.5" stroke="{color}" stroke-width="1.6"/>
          <line x1="7.5" y1="12" x2="16.5" y2="12" stroke="{color}" stroke-width="1.5" opacity="0.65"/>
        </svg>
    """,
    # Sparkles icon (AI Photo Enhancer tab)
    "nav_enhancer": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M11 3.5L12.7 8.8L18 10.5L12.7 12.2L11 17.5L9.3 12.2L4 10.5L9.3 8.8L11 3.5Z" stroke="{color}" stroke-width="1.75" stroke-linejoin="round"/>
          <path d="M18 14.5L18.8 16.7L21 17.5L18.8 18.3L18 20.5L17.2 18.3L15 17.5L17.2 16.7L18 14.5Z" stroke="{color}" stroke-width="1.5" stroke-linejoin="round"/>
        </svg>
    """,
    # Target/crosshair icon (Video Tracker tab)
    "nav_tracker": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <circle cx="12" cy="12" r="7.5" stroke="{color}" stroke-width="1.75"/>
          <circle cx="12" cy="12" r="2.2" fill="{color}"/>
          <line x1="12" y1="2.2" x2="12" y2="6.2" stroke="{color}" stroke-width="1.75" stroke-linecap="round"/>
          <line x1="12" y1="17.8" x2="12" y2="21.8" stroke="{color}" stroke-width="1.75" stroke-linecap="round"/>
          <line x1="2.2" y1="12" x2="6.2" y2="12" stroke="{color}" stroke-width="1.75" stroke-linecap="round"/>
          <line x1="17.8" y1="12" x2="21.8" y2="12" stroke="{color}" stroke-width="1.75" stroke-linecap="round"/>
        </svg>
    """,
    # History clock with reverse arrow
    "nav_history": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M4.2 12A7.8 7.8 0 1 0 6.5 6.4L4 8.8" stroke="{color}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M4 4.8V8.8H8" stroke="{color}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M12 7.8V12.2L15 14" stroke="{color}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    # Palette icon (theme pill)
    "palette": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M12 3.2A8.8 8.8 0 0 0 3.2 12a8.8 8.8 0 0 0 8.8 8.8c1.1 0 2-.9 2-2 0-.5-.2-1-.5-1.3-.3-.4-.5-.8-.5-1.3 0-1.1.9-2 2-2h2.2a3.6 3.6 0 0 0 3.6-3.6C20.8 6.4 16.9 3.2 12 3.2Z" stroke="{color}" stroke-width="1.75" stroke-linejoin="round"/>
          <circle cx="8" cy="11.2" r="1.2" fill="{color}"/>
          <circle cx="11.2" cy="7.8" r="1.2" fill="{color}"/>
          <circle cx="15.4" cy="8.4" r="1.2" fill="{color}"/>
          <circle cx="8.8" cy="15.2" r="1.1" fill="{color}"/>
        </svg>
    """,
    # Folder outline icon
    "folder": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M3.2 7.2C3.2 6.0 4.2 5 5.4 5H9.3L11.2 7.4H18.6C19.8 7.4 20.8 8.4 20.8 9.6V17.4C20.8 18.6 19.8 19.6 18.6 19.6H5.4C4.2 19.6 3.2 18.6 3.2 17.4V7.2Z" stroke="{color}" stroke-width="1.75" stroke-linejoin="round"/>
        </svg>
    """,
    # Play triangle outline (Add videos)
    "play_outline": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M7.2 5.4L18.4 12L7.2 18.6V5.4Z" stroke="{color}" stroke-width="1.75" stroke-linejoin="round"/>
        </svg>
    """,
    # Play triangle filled (Start Processing)
    "play_filled": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M6.8 4.8L19.2 12L6.8 19.2V4.8Z" fill="{color}"/>
        </svg>
    """,
    # Horizontal sliders (Extraction settings)
    "sliders": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <line x1="3.2" y1="6.5" x2="20.8" y2="6.5" stroke="{color}" stroke-width="1.9" stroke-linecap="round"/>
          <circle cx="9.2" cy="6.5" r="2.4" fill="#31343a" stroke="{color}" stroke-width="1.9"/>
          <line x1="3.2" y1="12" x2="20.8" y2="12" stroke="{color}" stroke-width="1.9" stroke-linecap="round"/>
          <circle cx="15.2" cy="12" r="2.4" fill="#2e3137" stroke="{color}" stroke-width="1.9"/>
          <line x1="3.2" y1="17.5" x2="20.8" y2="17.5" stroke="{color}" stroke-width="1.9" stroke-linecap="round"/>
          <circle cx="11.2" cy="17.5" r="2.4" fill="#2c2f35" stroke="{color}" stroke-width="1.9"/>
        </svg>
    """,
    # Shield with checkmark (Originals protected)
    "shield_check": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M12 2.8L4.5 5.8V11.6C4.5 16.5 7.7 20.4 12 21.6C16.3 20.4 19.5 16.5 19.5 11.6V5.8L12 2.8Z" stroke="{color}" stroke-width="1.75" stroke-linejoin="round"/>
          <path d="M8.8 12.1L11.1 14.4L15.6 9.8" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    # Circular refresh / retry arrow (Retry failed only)
    "retry": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M19.2 12A7.2 7.2 0 1 1 17.1 6.9L19.5 9.2" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M19.5 4.8V9.2H15.1" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    # Chevrons
    "chevron_down": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M6.5 9.5L12 15L17.5 9.5" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    "chevron_up": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M6.5 14.5L12 9L17.5 14.5" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    "chevron_right": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M9.5 6.5L15 12L9.5 17.5" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    # Dual tiny filled triangles for SpinBoxes
    "spin_up": """
        <svg viewBox="0 0 16 10" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M8 1.5L13 8H3L8 1.5Z" fill="{color}"/>
        </svg>
    """,
    "spin_down": """
        <svg viewBox="0 0 16 10" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M8 8.5L3 2H13L8 8.5Z" fill="{color}"/>
        </svg>
    """,
    # Subtle check for custom checkbox
    "check": """
        <svg viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M3.2 8.4L6.4 11.6L12.8 4.8" stroke="{color}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    # Picture / image outline (Add photos button)
    "image_outline": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <rect x="3.2" y="4.5" width="17.6" height="15" rx="2.4" stroke="{color}" stroke-width="1.75"/>
          <circle cx="8.6" cy="9.6" r="1.7" stroke="{color}" stroke-width="1.6"/>
          <path d="M4.2 17.5L9.2 12.6L13 16L15.6 13.6L19.8 17.5" stroke="{color}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    # Eye outline (Preview selected button)
    "eye": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M2.5 12C4.6 7.9 8.1 5.8 12 5.8C15.9 5.8 19.4 7.9 21.5 12C19.4 16.1 15.9 18.2 12 18.2C8.1 18.2 4.6 16.1 2.5 12Z" stroke="{color}" stroke-width="1.75" stroke-linejoin="round"/>
          <circle cx="12" cy="12" r="3.1" stroke="{color}" stroke-width="1.75"/>
        </svg>
    """,
    # Magnifying glass with plus (zoom toggle)
    "zoom_in": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <circle cx="10.5" cy="10.5" r="6.8" stroke="{color}" stroke-width="1.9"/>
          <line x1="15.6" y1="15.6" x2="20.6" y2="20.6" stroke="{color}" stroke-width="2.0" stroke-linecap="round"/>
          <line x1="10.5" y1="7.7" x2="10.5" y2="13.3" stroke="{color}" stroke-width="1.75" stroke-linecap="round"/>
          <line x1="7.7" y1="10.5" x2="13.3" y2="10.5" stroke="{color}" stroke-width="1.75" stroke-linecap="round"/>
        </svg>
    """,
    # Left chevron (filmstrip previous)
    "chevron_left": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M14.5 6.5L9 12L14.5 17.5" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    "search": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <circle cx="10.8" cy="10.8" r="6.6" stroke="{color}" stroke-width="1.8"/>
          <line x1="15.8" y1="15.8" x2="20.4" y2="20.4" stroke="{color}" stroke-width="1.9" stroke-linecap="round"/>
        </svg>
    """,
    "download": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M12 4V14.5M12 14.5L7.8 10.3M12 14.5L16.2 10.3" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M4.5 16.5V18.2C4.5 19.3 5.4 20.2 6.5 20.2H17.5C18.6 20.2 19.5 19.3 19.5 18.2V16.5" stroke="{color}" stroke-width="1.8" stroke-linecap="round"/>
        </svg>
    """,
    "more_horiz": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <circle cx="6" cy="12" r="1.7" fill="{color}"/>
          <circle cx="12" cy="12" r="1.7" fill="{color}"/>
          <circle cx="18" cy="12" r="1.7" fill="{color}"/>
        </svg>
    """,
    "check_circle": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <circle cx="12" cy="12" r="8.6" stroke="{color}" stroke-width="1.8"/>
          <path d="M8.4 12.2L10.9 14.7L15.8 9.6" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    "alert_circle": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <circle cx="12" cy="12" r="8.6" stroke="{color}" stroke-width="1.8"/>
          <line x1="12" y1="7.8" x2="12" y2="12.8" stroke="{color}" stroke-width="2" stroke-linecap="round"/>
          <circle cx="12" cy="16.2" r="1.15" fill="{color}"/>
        </svg>
    """,
    "pause_circle": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <circle cx="12" cy="12" r="8.6" stroke="{color}" stroke-width="1.8"/>
          <line x1="9.8" y1="8.8" x2="9.8" y2="15.2" stroke="{color}" stroke-width="1.9" stroke-linecap="round"/>
          <line x1="14.2" y1="8.8" x2="14.2" y2="15.2" stroke="{color}" stroke-width="1.9" stroke-linecap="round"/>
        </svg>
    """,
    "clock": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <circle cx="12" cy="12" r="8.6" stroke="{color}" stroke-width="1.8"/>
          <path d="M12 7.4V12.2L15.2 14.2" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    "pause": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <rect x="6.5" y="5" width="4" height="14" rx="1.2" fill="{color}"/>
          <rect x="13.5" y="5" width="4" height="14" rx="1.2" fill="{color}"/>
        </svg>
    """,
    "arrow_left": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M19 12H5.5M5.5 12L11.5 6M5.5 12L11.5 18" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    "compare": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <rect x="3.5" y="5" width="17" height="14" rx="2.2" stroke="{color}" stroke-width="1.75"/>
          <line x1="12" y1="5" x2="12" y2="19" stroke="{color}" stroke-width="1.75"/>
        </svg>
    """,
    "crop": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M6.8 3.5V16.2C6.8 16.9 7.4 17.5 8.1 17.5H20.5" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M3.5 6.8H16.2C16.9 6.8 17.5 7.4 17.5 8.1V20.5" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
    "sort": """
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          <path d="M7.5 5V19M7.5 19L4.5 15.8M7.5 19L10.5 15.8" stroke="{color}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M16.5 19V5M16.5 5L13.5 8.2M16.5 5L19.5 8.2" stroke="{color}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    """,
}


@lru_cache(maxsize=256)
def render_svg_pixmap(name: str, width: int, height: int, color: str, dpr_key: int = 200) -> QPixmap:
    """Render an inline SVG icon at exact device pixel resolution for razor-sharp HiDPI display."""
    raw = _SVG_DEFS.get(name, _SVG_DEFS["folder"]).format(color=color)
    dpr = max(1.0, dpr_key / 100.0)
    pw = max(1, int(round(width * dpr)))
    ph = max(1, int(round(height * dpr)))
    pm = QPixmap(pw, ph)
    pm.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(raw.encode("utf-8")))
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    renderer.render(painter, QRectF(0, 0, pw, ph))
    painter.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def get_svg_icon(name: str, size: int, color: str, dpr: float = 2.0) -> QIcon:
    return QIcon(render_svg_pixmap(name, size, size, color, int(round(dpr * 100))))


def make_rounded_pixmap(src: QPixmap | QImage, width: int, height: int, radius: float = 6.0, dpr: float = 2.0) -> QPixmap:
    """Center-crop (cover) and clip a photo/frame into a crisp rounded-corner QPixmap."""
    if isinstance(src, QImage):
        src_pm = QPixmap.fromImage(src)
    else:
        src_pm = src
    pw = max(1, int(round(width * dpr)))
    ph = max(1, int(round(height * dpr)))
    out = QPixmap(pw, ph)
    out.fill(Qt.GlobalColor.transparent)

    if not src_pm.isNull():
        scaled = src_pm.scaled(
            QSize(pw, ph),
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        sx = max(0, (scaled.width() - pw) // 2)
        sy = max(0, (scaled.height() - ph) // 2)
        cropped = scaled.copy(sx, sy, pw, ph)
    else:
        cropped = QPixmap(pw, ph)
        cropped.fill(QColor("#2a2d34"))

    painter = QPainter(out)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    path = QPainterPath()
    r = radius * dpr
    path.addRoundedRect(QRectF(0, 0, pw, ph), r, r)
    painter.setClipPath(path)
    painter.drawPixmap(0, 0, cropped)
    painter.end()
    out.setDevicePixelRatio(dpr)
    return out


def make_placeholder_thumb(width: int, height: int, radius: float = 6.0, dpr: float = 2.0) -> QPixmap:
    """Clean neutral dark placeholder thumbnail with subtle centered play outline."""
    pw = max(1, int(round(width * dpr)))
    ph = max(1, int(round(height * dpr)))
    out = QPixmap(pw, ph)
    out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    path = QPainterPath()
    r = radius * dpr
    path.addRoundedRect(QRectF(0, 0, pw, ph), r, r)
    painter.fillPath(path, QColor("#2a2d35"))
    painter.setPen(QColor("#3c404a"))
    painter.drawPath(path)
    icon_pm = render_svg_pixmap("play_outline", 24, 24, "#747b88", int(round(dpr * 100)))
    ix = (pw - int(24 * dpr)) // 2
    iy = (ph - int(24 * dpr)) // 2
    painter.drawPixmap(QRectF(ix, iy, 24 * dpr, 24 * dpr), icon_pm, QRectF(0, 0, icon_pm.width(), icon_pm.height()))
    painter.end()
    out.setDevicePixelRatio(dpr)
    return out
