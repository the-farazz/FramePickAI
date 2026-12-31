"""Pure-local anti-aliased vector icon renderer for FramePick AI Obsidian Studio.

Draws crisp 2x-supersampled geometric icons with Pillow and caches PhotoImages by
(name, size, color) so theme switching stays instant and 100% offline with zero external assets.
"""

from __future__ import annotations

import math
import tkinter as tk
from typing import Optional

from PIL import Image, ImageDraw, ImageTk

_CACHE: dict[tuple[str, int, str, int], ImageTk.PhotoImage] = {}


def _hex_rgba(color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    h = color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def clear_icon_cache() -> None:
    _CACHE.clear()


def _draw_icon(name: str, px: int, color: str) -> Image.Image:
    s = px * 2  # 2x supersampling for clean anti-aliased edges
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = _hex_rgba(color, 255)
    w = max(2, round(s * 0.085))
    u = s / 24.0

    def pt(x: float, y: float) -> tuple[float, float]:
        return (x * u, y * u)

    def ln(x1: float, y1: float, x2: float, y2: float, width: Optional[int] = None) -> None:
        d.line([pt(x1, y1), pt(x2, y2)], fill=c, width=width or w, joint="curve")

    def rr(x1: float, y1: float, x2: float, y2: float, r: float = 2.5, fill=None, outline=True) -> None:
        d.rounded_rectangle(
            [pt(x1, y1), pt(x2, y2)],
            radius=r * u,
            fill=_hex_rgba(fill, 255) if isinstance(fill, str) else fill,
            outline=c if outline else None,
            width=w if outline else 0,
        )

    if name == "brand_logo":
        # Viewfinder corners + central play triangle (matches Obsidian Studio header mark)
        ln(3, 8, 3, 4); ln(3, 4, 8, 4)
        ln(16, 4, 21, 4); ln(21, 4, 21, 8)
        ln(3, 16, 3, 20); ln(3, 20, 8, 20)
        ln(16, 20, 21, 20); ln(21, 20, 21, 16)
        d.polygon([pt(9.5, 8.0), pt(16.8, 12.0), pt(9.5, 16.0)], fill=c)
    elif name == "nav_extractor" or name == "film":
        rr(3.5, 4.5, 20.5, 19.5, r=2.0)
        ln(7.5, 4.5, 7.5, 19.5, max(1, w - 1))
        ln(16.5, 4.5, 16.5, 19.5, max(1, w - 1))
        ln(3.5, 9.5, 7.5, 9.5, max(1, w - 1))
        ln(3.5, 14.5, 7.5, 14.5, max(1, w - 1))
        ln(16.5, 9.5, 20.5, 9.5, max(1, w - 1))
        ln(16.5, 14.5, 20.5, 14.5, max(1, w - 1))
    elif name == "nav_enhancer":
        # Four-point sparkle + mini sparkle
        d.polygon(
            [pt(10.5, 3.0), pt(12.6, 8.4), pt(18.0, 10.5), pt(12.6, 12.6),
             pt(10.5, 18.0), pt(8.4, 12.6), pt(3.0, 10.5), pt(8.4, 8.4)],
            outline=c, width=max(2, w - 1),
        )
        d.polygon(
            [pt(18.5, 13.5), pt(19.4, 15.8), pt(21.7, 16.7), pt(19.4, 17.6),
             pt(18.5, 19.9), pt(17.6, 17.6), pt(15.3, 16.7), pt(17.6, 15.8)],
            fill=c,
        )
    elif name == "nav_tracker":
        d.ellipse([pt(5, 5), pt(19, 19)], outline=c, width=w)
        d.ellipse([pt(9.8, 9.8), pt(14.2, 14.2)], fill=c)
        ln(12, 2.5, 12, 5.5); ln(12, 18.5, 12, 21.5)
        ln(2.5, 12, 5.5, 12); ln(18.5, 12, 21.5, 12)
    elif name == "nav_history":
        d.arc([pt(4.5, 4.5), pt(19.5, 19.5)], start=-55, end=255, fill=c, width=w)
        ln(4.2, 6.2, 4.2, 10.2); ln(4.2, 10.2, 8.2, 10.2)
        ln(12, 8.0, 12, 12.3); ln(12, 12.3, 15.3, 14.2)
    elif name == "palette":
        d.ellipse([pt(3.5, 4.0), pt(20.5, 20.0)], outline=c, width=w)
        for px0, py0 in ((8.5, 9.5), (12.0, 7.6), (15.6, 9.8), (15.0, 14.0)):
            d.ellipse([pt(px0 - 1.2, py0 - 1.2), pt(px0 + 1.2, py0 + 1.2)], fill=c)
    elif name == "folder":
        d.line([pt(3, 7), pt(3, 19), pt(21, 19), pt(21, 8.5), pt(12, 8.5), pt(10, 6.0), pt(3, 6.0), pt(3, 7)], fill=c, width=w, joint="curve")
    elif name == "image":
        rr(3.5, 4.5, 20.5, 19.5, r=2.2)
        d.ellipse([pt(7.2, 7.8), pt(10.0, 10.6)], fill=c)
        d.line([pt(4.2, 17.8), pt(9.8, 12.4), pt(13.5, 15.8), pt(16.6, 12.6), pt(20.0, 17.4)], fill=c, width=max(2, w - 1), joint="curve")
    elif name == "play":
        d.polygon([pt(7.0, 5.0), pt(19.0, 12.0), pt(7.0, 19.0)], fill=c)
    elif name == "pause":
        d.rounded_rectangle([pt(6.5, 5.0), pt(10.2, 19.0)], radius=1.0 * u, fill=c)
        d.rounded_rectangle([pt(13.8, 5.0), pt(17.5, 19.0)], radius=1.0 * u, fill=c)
    elif name == "sliders":
        for yy, cx in ((6.5, 9.0), (12.0, 15.5), (17.5, 10.5)):
            ln(3.5, yy, 20.5, yy, max(2, w - 1))
            d.ellipse([pt(cx - 2.1, yy - 2.1), pt(cx + 2.1, yy + 2.1)], fill=_hex_rgba("#141821", 255), outline=c, width=max(2, w - 1))
    elif name == "search":
        d.ellipse([pt(4.5, 4.5), pt(16.0, 16.0)], outline=c, width=w)
        ln(14.5, 14.5, 20.0, 20.0)
    elif name == "refresh":
        d.arc([pt(4.5, 4.5), pt(19.5, 19.5)], start=30, end=310, fill=c, width=w)
        d.polygon([pt(19.5, 5.0), pt(20.5, 10.5), pt(15.2, 9.5)], fill=c)
    elif name == "download":
        ln(12.0, 4.0, 12.0, 15.0)
        d.line([pt(7.5, 11.0), pt(12.0, 15.5), pt(16.5, 11.0)], fill=c, width=w, joint="curve")
        ln(4.5, 19.5, 19.5, 19.5)
    elif name == "eye":
        d.arc([pt(3.0, 6.0), pt(21.0, 18.0)], start=195, end=345, fill=c, width=w)
        d.arc([pt(3.0, 6.0), pt(21.0, 18.0)], start=15, end=165, fill=c, width=w)
        d.ellipse([pt(9.3, 9.3), pt(14.7, 14.7)], outline=c, width=max(2, w - 1))
    elif name == "zoom":
        d.ellipse([pt(4.5, 4.5), pt(16.0, 16.0)], outline=c, width=w)
        ln(14.5, 14.5, 20.0, 20.0)
        ln(10.25, 7.6, 10.25, 12.9, max(2, w - 1))
        ln(7.6, 10.25, 12.9, 10.25, max(2, w - 1))
    elif name == "compare":
        rr(3.5, 4.5, 20.5, 19.5, r=2.0)
        ln(12.0, 4.5, 12.0, 19.5)
    elif name == "crop":
        ln(7.0, 3.0, 7.0, 17.0); ln(7.0, 17.0, 21.0, 17.0)
        ln(3.0, 7.0, 17.0, 7.0); ln(17.0, 7.0, 17.0, 21.0)
    elif name == "shield_check":
        d.polygon([pt(12, 3), pt(19.5, 6.0), pt(19.0, 13.0), pt(12, 20.5), pt(5.0, 13.0), pt(4.5, 6.0)], outline=c, width=w)
        d.line([pt(8.5, 11.8), pt(11.0, 14.3), pt(15.6, 9.5)], fill=c, width=w, joint="curve")
    elif name == "check_circle":
        d.ellipse([pt(3.5, 3.5), pt(20.5, 20.5)], outline=c, width=w)
        d.line([pt(8.0, 12.3), pt(10.9, 15.2), pt(16.2, 9.4)], fill=c, width=w, joint="curve")
    elif name == "check_filled":
        d.ellipse([pt(3.0, 3.0), pt(21.0, 21.0)], fill=c)
        dark = _hex_rgba("#0b0d12", 255)
        d.line([pt(7.8, 12.3), pt(10.8, 15.3), pt(16.4, 9.3)], fill=dark, width=max(2, round(w * 1.1)), joint="curve")
    elif name == "alert_circle":
        d.ellipse([pt(3.5, 3.5), pt(20.5, 20.5)], outline=c, width=w)
        ln(12.0, 7.6, 12.0, 13.2)
        d.ellipse([pt(11.0, 15.4), pt(13.0, 17.4)], fill=c)
    elif name == "pause_circle":
        d.ellipse([pt(3.5, 3.5), pt(20.5, 20.5)], outline=c, width=w)
        ln(9.7, 8.8, 9.7, 15.2)
        ln(14.3, 8.8, 14.3, 15.2)
    elif name == "clock_circle":
        d.ellipse([pt(3.5, 3.5), pt(20.5, 20.5)], outline=c, width=w)
        ln(12.0, 7.4, 12.0, 12.3); ln(12.0, 12.3, 15.4, 14.2)
    elif name == "chevron_left":
        d.line([pt(15.0, 6.0), pt(9.0, 12.0), pt(15.0, 18.0)], fill=c, width=w, joint="curve")
    elif name == "chevron_right":
        d.line([pt(9.0, 6.0), pt(15.0, 12.0), pt(9.0, 18.0)], fill=c, width=w, joint="curve")
    elif name == "chevron_down":
        d.line([pt(6.5, 9.5), pt(12.0, 15.0), pt(17.5, 9.5)], fill=c, width=w, joint="curve")
    elif name == "arrow_left":
        ln(19.5, 12.0, 5.0, 12.0)
        d.line([pt(10.5, 6.5), pt(5.0, 12.0), pt(10.5, 17.5)], fill=c, width=w, joint="curve")
    elif name == "dots":
        for xx in (6.0, 12.0, 18.0):
            d.ellipse([pt(xx - 1.6, 10.4), pt(xx + 1.6, 13.6)], fill=c)
    elif name == "checkbox_on":
        rr(3.0, 3.0, 21.0, 21.0, r=4.0, fill=color, outline=False)
        d.line([pt(7.2, 12.3), pt(10.4, 15.5), pt(16.8, 8.8)], fill=(255, 255, 255, 255), width=max(3, round(w * 1.15)), joint="curve")
    elif name == "checkbox_off":
        rr(3.5, 3.5, 20.5, 20.5, r=4.0, fill=None, outline=True)
    elif name == "spinner":
        d.arc([pt(4.0, 4.0), pt(20.0, 20.0)], start=-30, end=240, fill=c, width=max(3, w))
    elif name == "dot":
        d.ellipse([pt(7.0, 7.0), pt(17.0, 17.0)], fill=c)
    else:
        d.ellipse([pt(6, 6), pt(18, 18)], outline=c, width=w)

    return img.resize((px, px), Image.Resampling.LANCZOS)


def get_icon(
    name: str,
    size: int = 16,
    color: str = "#cbd5e1",
    master: Optional[tk.Misc] = None,
) -> ImageTk.PhotoImage:
    key = (name, int(size), color.lower(), id(master.winfo_toplevel()) if master is not None else 0)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    pil_img = _draw_icon(name, int(size), color)
    photo = ImageTk.PhotoImage(pil_img, master=master)
    _CACHE[key] = photo
    return photo


def make_rounded_thumb(img: Image.Image, width: int, height: int, radius: int = 6) -> Image.Image:
    """Cover-crop PIL image to (width, height) with anti-aliased rounded corners."""
    iw, ih = img.size
    if iw <= 0 or ih <= 0:
        return Image.new("RGBA", (width, height), (20, 24, 33, 255))
    scale = max(width / float(iw), height / float(ih))
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    x1 = max(0, (nw - width) // 2)
    y1 = max(0, (nh - height) // 2)
    cropped = resized.crop((x1, y1, x1 + width, y1 + height)).convert("RGBA")
    mask = Image.new("L", (width * 2, height * 2), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, width * 2 - 1, height * 2 - 1], radius=radius * 2, fill=255)
    mask = mask.resize((width, height), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    out.paste(cropped, (0, 0), mask)
    return out


def make_placeholder_thumb(width: int, height: int, bg_hex: str = "#191e2a", fg_hex: str = "#475569", radius: int = 6) -> Image.Image:
    out = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(out)
    d.rounded_rectangle([0, 0, width - 1, height - 1], radius=radius, fill=_hex_rgba(bg_hex, 255))
    cx, cy = width // 2, height // 2
    r = max(5, min(width, height) // 6)
    d.polygon([(cx - r // 2, cy - r), (cx + r, cy), (cx - r // 2, cy + r)], fill=_hex_rgba(fg_hex, 180))
    return out
