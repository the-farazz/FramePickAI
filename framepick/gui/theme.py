"""Modern Photography Studio theme engine & Windows DWM dark titlebar helper for FramePick AI.

Provides 3 curated darkroom/studio themes:
  1. Obsidian Studio (default) — deep obsidian-slate with crisp studio blue accent.
  2. Carbon Neutral            — color-neutral darkroom for accurate skin-tone inspection.
  3. Midnight Gold             — warm editorial charcoal with refined amber-gold accent.

Preserves 100% backward-compatible module constants (BG_ROOT, BG_PANEL, BG_INPUT, etc.)
while enabling live theme switching and dark Windows 10/11 titlebars across all windows.
"""

from __future__ import annotations

import ctypes
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Optional

from framepick.config import PROJECT_ROOT

UI_PREFS_PATH = PROJECT_ROOT / ".cache" / "ui_prefs.json"

DEFAULT_THEME_NAME = "Obsidian Studio"

THEMES: dict[str, dict[str, str]] = {
    "Obsidian Studio": {
        "bg_root": "#0b0d12",
        "bg_header": "#0e1118",
        "bg_panel": "#141821",
        "bg_tile": "#11151d",
        "bg_input": "#191e2a",
        "bg_hover": "#1f2636",
        "bg_selected": "#1c2b44",
        "bg_disabled": "#10141c",
        "border": "#242a38",
        "border_strong": "#353e52",
        "fg_text": "#f1f5f9",
        "fg_muted": "#94a3b8",
        "fg_dim": "#64748b",
        "accent": "#2563eb",
        "accent_bright": "#3b82f6",
        "accent_hover": "#1d4ed8",
        "accent_soft": "#172554",
        "accent_fg": "#60a5fa",
        "success": "#4ade80",
        "success_hover": "#22c55e",
        "warning": "#fbbf24",
        "danger": "#f87171",
        "danger_bg": "#451a1d",
        "danger_border": "#7f1d1d",
        "danger_fg": "#fecaca",
        "lavender": "#a78bfa",
        "canvas_bg": "#090b10",
        "scroll_thumb": "#2c3446",
        "scroll_active": "#3d4861",
    },
    "Carbon Neutral": {
        "bg_root": "#111114",
        "bg_header": "#16161a",
        "bg_panel": "#18181c",
        "bg_tile": "#131317",
        "bg_input": "#212127",
        "bg_hover": "#2b2b34",
        "bg_selected": "#1d2d3a",
        "bg_disabled": "#151519",
        "border": "#2e2e38",
        "border_strong": "#40404d",
        "fg_text": "#f4f4f5",
        "fg_muted": "#a1a1aa",
        "fg_dim": "#71717a",
        "accent": "#0284c7",
        "accent_bright": "#0ea5e9",
        "accent_hover": "#0369a1",
        "accent_soft": "#0c2e42",
        "accent_fg": "#38bdf8",
        "success": "#4ade80",
        "success_hover": "#22c55e",
        "warning": "#fbbf24",
        "danger": "#f87171",
        "danger_bg": "#451a1d",
        "danger_border": "#7f1d1d",
        "danger_fg": "#fecaca",
        "lavender": "#c4b5fd",
        "canvas_bg": "#09090b",
        "scroll_thumb": "#353540",
        "scroll_active": "#4a4a58",
    },
    "Midnight Gold": {
        "bg_root": "#12100e",
        "bg_header": "#181512",
        "bg_panel": "#1b1815",
        "bg_tile": "#151210",
        "bg_input": "#25211d",
        "bg_hover": "#312b25",
        "bg_selected": "#33281c",
        "bg_disabled": "#171411",
        "border": "#38322b",
        "border_strong": "#4b433a",
        "fg_text": "#f5f0e8",
        "fg_muted": "#a89f94",
        "fg_dim": "#786f64",
        "accent": "#d97706",
        "accent_bright": "#f59e0b",
        "accent_hover": "#b45309",
        "accent_soft": "#3b2509",
        "accent_fg": "#fcd34d",
        "success": "#4ade80",
        "success_hover": "#22c55e",
        "warning": "#fbbf24",
        "danger": "#f87171",
        "danger_bg": "#451a1d",
        "danger_border": "#7f1d1d",
        "danger_fg": "#fecaca",
        "lavender": "#d8b4fe",
        "canvas_bg": "#0a0907",
        "scroll_thumb": "#403830",
        "scroll_active": "#574c41",
    },
}

THEME_NAMES: tuple[str, ...] = tuple(THEMES.keys())


def load_saved_theme_name() -> str:
    try:
        if UI_PREFS_PATH.is_file():
            data = json.loads(UI_PREFS_PATH.read_text(encoding="utf-8"))
            name = str(data.get("theme", "")).strip()
            if name in THEMES:
                return name
    except Exception:
        pass
    return DEFAULT_THEME_NAME


def save_theme_name(name: str) -> None:
    if name not in THEMES:
        return
    try:
        UI_PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        existing: dict[str, object] = {}
        if UI_PREFS_PATH.is_file():
            try:
                existing = json.loads(UI_PREFS_PATH.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
        existing["theme"] = name
        UI_PREFS_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    except Exception:
        pass


_ACTIVE_THEME_NAME: str = load_saved_theme_name()
_ACTIVE = THEMES[_ACTIVE_THEME_NAME]

# Backward-compatible module constants (updated when apply_dark_theme switches palettes)
BG_ROOT = _ACTIVE["bg_root"]
BG_HEADER = _ACTIVE["bg_header"]
BG_PANEL = _ACTIVE["bg_panel"]
BG_TILE = _ACTIVE["bg_tile"]
BG_INPUT = _ACTIVE["bg_input"]
BG_HOVER = _ACTIVE["bg_hover"]
BORDER = _ACTIVE["border"]
FG_TEXT = _ACTIVE["fg_text"]
FG_MUTED = _ACTIVE["fg_muted"]
FG_DIM = _ACTIVE["fg_dim"]
ACCENT = _ACTIVE["accent"]
ACCENT_HOVER = _ACTIVE["accent_hover"]
ACCENT_FG = _ACTIVE["accent_fg"]
SUCCESS = _ACTIVE["success"]
WARNING = _ACTIVE["warning"]
DANGER = _ACTIVE["danger"]
CANVAS_BG = _ACTIVE["canvas_bg"]


def get_active_theme_name() -> str:
    return _ACTIVE_THEME_NAME


def get_theme_palette(name: Optional[str] = None) -> dict[str, str]:
    key = name if (name and name in THEMES) else _ACTIVE_THEME_NAME
    return dict(THEMES[key])


def _sync_globals(palette: dict[str, str]) -> None:
    global BG_ROOT, BG_HEADER, BG_PANEL, BG_TILE, BG_INPUT, BG_HOVER, BORDER
    global FG_TEXT, FG_MUTED, FG_DIM, ACCENT, ACCENT_HOVER, ACCENT_FG
    global SUCCESS, WARNING, DANGER, CANVAS_BG
    BG_ROOT = palette["bg_root"]
    BG_HEADER = palette["bg_header"]
    BG_PANEL = palette["bg_panel"]
    BG_TILE = palette["bg_tile"]
    BG_INPUT = palette["bg_input"]
    BG_HOVER = palette["bg_hover"]
    BORDER = palette["border"]
    FG_TEXT = palette["fg_text"]
    FG_MUTED = palette["fg_muted"]
    FG_DIM = palette["fg_dim"]
    ACCENT = palette["accent"]
    ACCENT_HOVER = palette["accent_hover"]
    ACCENT_FG = palette["accent_fg"]
    SUCCESS = palette["success"]
    WARNING = palette["warning"]
    DANGER = palette["danger"]
    CANVAS_BG = palette["canvas_bg"]


def _hex_to_colorref(hex_color: str) -> int:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b << 16) | (g << 8) | r


def enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def enable_dark_titlebar(window: tk.Misc, caption_hex: Optional[str] = None) -> None:
    """Apply native Windows 10/11 immersive dark titlebar & optional matching caption color."""
    if sys.platform != "win32":
        return
    try:
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        if not hwnd:
            hwnd = window.winfo_id()
        val = ctypes.c_int(1)
        dwm = ctypes.windll.dwmapi
        # DWMWA_USE_IMMERSIVE_DARK_MODE (20 on Win10 2004+/Win11, 19 on older Win10)
        res = dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val))
        if res != 0:
            dwm.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(val), ctypes.sizeof(val))
        # DWMWA_CAPTION_COLOR (35 on Win11)
        col = caption_hex or _ACTIVE["bg_header"]
        colorref = ctypes.c_int(_hex_to_colorref(col))
        dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(colorref), ctypes.sizeof(colorref))
    except Exception:
        pass


def apply_dark_theme(root: tk.Misc, theme_name: Optional[str] = None) -> ttk.Style:
    """Apply the selected studio dark theme across ttk & tk widgets."""
    global _ACTIVE_THEME_NAME, _ACTIVE
    chosen = theme_name if (theme_name and theme_name in THEMES) else load_saved_theme_name()
    _ACTIVE_THEME_NAME = chosen
    _ACTIVE = THEMES[chosen]
    _sync_globals(_ACTIVE)

    p = _ACTIVE
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    root.configure(bg=p["bg_root"])

    # Darken native Tkinter dropdown popdowns (Combobox listboxes) & menus — zero white flashes
    root.option_add("*TCombobox*Listbox.background", p["bg_input"])
    root.option_add("*TCombobox*Listbox.foreground", p["fg_text"])
    root.option_add("*TCombobox*Listbox.selectBackground", p["accent"])
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
    root.option_add("*TCombobox*Listbox.font", ("Segoe UI", 9))
    root.option_add("*Menu.background", p["bg_panel"])
    root.option_add("*Menu.foreground", p["fg_text"])
    root.option_add("*Menu.activeBackground", p["accent"])
    root.option_add("*Menu.activeForeground", "#ffffff")
    root.option_add("*Menu.borderWidth", 1)

    style.configure(
        ".",
        background=p["bg_root"],
        foreground=p["fg_text"],
        fieldbackground=p["bg_input"],
        bordercolor=p["border"],
        troughcolor=p["bg_tile"],
        focuscolor=p["accent"],
        font=("Segoe UI", 9),
    )

    # Surfaces
    style.configure("TFrame", background=p["bg_root"])
    style.configure("Header.TFrame", background=p["bg_header"])
    style.configure("Panel.TFrame", background=p["bg_panel"], relief="flat")
    style.configure("Kpi.TFrame", background=p["bg_tile"], relief="flat")

    # Typography
    style.configure("TLabel", background=p["bg_root"], foreground=p["fg_text"], font=("Segoe UI", 9))
    style.configure("Header.TLabel", background=p["bg_header"], foreground=p["fg_text"], font=("Segoe UI", 9))
    style.configure("HeaderMuted.TLabel", background=p["bg_header"], foreground=p["fg_muted"], font=("Segoe UI", 9))
    style.configure("Panel.TLabel", background=p["bg_panel"], foreground=p["fg_text"], font=("Segoe UI", 9))
    style.configure("Muted.TLabel", background=p["bg_panel"], foreground=p["fg_muted"], font=("Segoe UI", 9))
    style.configure("Dim.TLabel", background=p["bg_panel"], foreground=p["fg_dim"], font=("Segoe UI", 8))
    style.configure("Title.TLabel", background=p["bg_root"], foreground=p["fg_text"], font=("Segoe UI", 15, "bold"))
    style.configure("Subtitle.TLabel", background=p["bg_root"], foreground=p["fg_muted"], font=("Segoe UI", 9))
    style.configure("HeaderTitle.TLabel", background=p["bg_header"], foreground=p["fg_text"], font=("Segoe UI", 16, "bold"))
    style.configure("HeaderSubtitle.TLabel", background=p["bg_header"], foreground=p["fg_muted"], font=("Segoe UI", 9))
    style.configure(
        "BrandPill.TLabel",
        background=p["accent_soft"],
        foreground=p["accent_fg"],
        font=("Segoe UI", 8, "bold"),
        padding=(8, 2),
    )
    style.configure("Section.TLabel", background=p["bg_panel"], foreground=p["accent_fg"], font=("Segoe UI", 9, "bold"))
    style.configure("StatVal.TLabel", background=p["bg_panel"], foreground=p["fg_text"], font=("Segoe UI", 10, "bold"))
    style.configure("KpiLabel.TLabel", background=p["bg_tile"], foreground=p["fg_muted"], font=("Segoe UI", 7, "bold"))
    style.configure("KpiVal.TLabel", background=p["bg_tile"], foreground=p["fg_text"], font=("Segoe UI", 10, "bold"))
    style.configure("KpiAccent.TLabel", background=p["bg_tile"], foreground=p["accent_fg"], font=("Segoe UI", 10, "bold"))
    style.configure("StatusBar.TLabel", background=p["bg_panel"], foreground=p["fg_text"], font=("Segoe UI", 9, "bold"))

    # Studio Cards (LabelFrames)
    style.configure(
        "TLabelframe",
        background=p["bg_panel"],
        foreground=p["accent_fg"],
        bordercolor=p["border"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        relief="solid",
        borderwidth=1,
    )
    style.configure(
        "TLabelframe.Label",
        background=p["bg_panel"],
        foreground=p["accent_fg"],
        font=("Segoe UI", 9, "bold"),
    )

    # Buttons
    style.configure(
        "TButton",
        background=p["bg_input"],
        foreground=p["fg_text"],
        bordercolor=p["border_strong"],
        lightcolor=p["border_strong"],
        darkcolor=p["border"],
        padding=(11, 6),
        font=("Segoe UI", 9),
        relief="flat",
    )
    style.map(
        "TButton",
        background=[("active", p["bg_hover"]), ("pressed", p["border"]), ("disabled", p["bg_disabled"])],
        foreground=[("disabled", p["fg_dim"])],
        bordercolor=[("active", p["accent"]), ("disabled", p["border"])],
    )

    style.configure(
        "Accent.TButton",
        background=p["accent"],
        foreground="#ffffff",
        bordercolor=p["accent"],
        lightcolor=p["accent"],
        darkcolor=p["accent_hover"],
        padding=(14, 7),
        font=("Segoe UI", 9, "bold"),
        relief="flat",
    )
    style.map(
        "Accent.TButton",
        background=[("active", p["accent_hover"]), ("pressed", p["accent_hover"]), ("disabled", p["accent_soft"])],
        foreground=[("disabled", p["fg_muted"])],
        bordercolor=[("active", p["accent_hover"]), ("disabled", p["border"])],
    )

    style.configure(
        "Success.TButton",
        background=p["success"],
        foreground="#ffffff",
        bordercolor=p["success"],
        padding=(14, 7),
        font=("Segoe UI", 9, "bold"),
        relief="flat",
    )
    style.map(
        "Success.TButton",
        background=[("active", p["success_hover"]), ("disabled", p["bg_disabled"])],
        foreground=[("disabled", p["fg_dim"])],
    )

    style.configure(
        "HeaderBtn.TButton",
        background=p["bg_input"],
        foreground=p["fg_text"],
        bordercolor=p["border_strong"],
        padding=(11, 6),
        font=("Segoe UI", 9),
        relief="flat",
    )
    style.map(
        "HeaderBtn.TButton",
        background=[("active", p["bg_hover"]), ("disabled", p["bg_disabled"])],
        foreground=[("disabled", p["fg_dim"])],
    )

    style.configure(
        "Danger.TButton",
        background=p["danger_bg"],
        foreground=p["danger_fg"],
        bordercolor=p["danger_border"],
        lightcolor=p["danger_border"],
        darkcolor=p["danger_bg"],
        padding=(11, 6),
        font=("Segoe UI", 9, "bold"),
        relief="flat",
    )
    style.map(
        "Danger.TButton",
        background=[("active", p["danger"]), ("disabled", p["bg_disabled"])],
        foreground=[("disabled", p["fg_dim"])],
    )

    # Inputs
    style.configure(
        "TEntry",
        fieldbackground=p["bg_input"],
        foreground=p["fg_text"],
        insertcolor=p["fg_text"],
        bordercolor=p["border_strong"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        padding=(6, 4),
    )
    style.map("TEntry", bordercolor=[("focus", p["accent"])])

    style.configure(
        "TCombobox",
        fieldbackground=p["bg_input"],
        background=p["bg_input"],
        foreground=p["fg_text"],
        arrowcolor=p["fg_muted"],
        bordercolor=p["border_strong"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        padding=(6, 4),
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", p["bg_input"]), ("disabled", p["bg_disabled"])],
        foreground=[("readonly", p["fg_text"]), ("disabled", p["fg_dim"])],
        selectbackground=[("readonly", p["bg_input"])],
        selectforeground=[("readonly", p["fg_text"])],
        bordercolor=[("focus", p["accent"])],
        arrowcolor=[("active", p["accent_fg"]), ("disabled", p["fg_dim"])],
    )

    style.configure(
        "TSpinbox",
        fieldbackground=p["bg_input"],
        foreground=p["fg_text"],
        background=p["bg_input"],
        arrowcolor=p["fg_muted"],
        bordercolor=p["border_strong"],
        lightcolor=p["border"],
        darkcolor=p["border"],
        padding=(4, 3),
    )
    style.map("TSpinbox", bordercolor=[("focus", p["accent"])])

    style.configure(
        "TCheckbutton",
        background=p["bg_panel"],
        foreground=p["fg_text"],
        indicatorbackground=p["bg_input"],
        indicatorforeground="#ffffff",
        font=("Segoe UI", 9),
    )
    style.map(
        "TCheckbutton",
        background=[("active", p["bg_panel"])],
        indicatorbackground=[("selected", p["accent"]), ("active", p["bg_hover"])],
    )

    style.configure(
        "TRadiobutton",
        background=p["bg_panel"],
        foreground=p["fg_text"],
        indicatorbackground=p["bg_input"],
        indicatorforeground="#ffffff",
        font=("Segoe UI", 9),
    )
    style.map(
        "TRadiobutton",
        background=[("active", p["bg_panel"])],
        indicatorbackground=[("selected", p["accent"]), ("active", p["bg_hover"])],
    )

    # Sliders & Separators
    style.configure(
        "Horizontal.TScale",
        background=p["bg_panel"],
        troughcolor=p["bg_input"],
        bordercolor=p["border"],
        sliderlength=16,
    )
    style.map("Horizontal.TScale", background=[("active", p["bg_panel"])])

    style.configure("TSeparator", background=p["border"])

    # Sleek Dark Scrollbars (replaces ugly light clam defaults)
    style.configure(
        "Vertical.TScrollbar",
        background=p["scroll_thumb"],
        troughcolor=p["bg_tile"],
        bordercolor=p["bg_tile"],
        arrowcolor=p["fg_muted"],
        lightcolor=p["scroll_thumb"],
        darkcolor=p["scroll_thumb"],
        width=11,
        relief="flat",
    )
    style.map("Vertical.TScrollbar", background=[("active", p["scroll_active"]), ("pressed", p["accent"])])

    style.configure(
        "Horizontal.TScrollbar",
        background=p["scroll_thumb"],
        troughcolor=p["bg_tile"],
        bordercolor=p["bg_tile"],
        arrowcolor=p["fg_muted"],
        lightcolor=p["scroll_thumb"],
        darkcolor=p["scroll_thumb"],
        width=11,
        relief="flat",
    )
    style.map("Horizontal.TScrollbar", background=[("active", p["scroll_active"]), ("pressed", p["accent"])])

    # Progressbar
    style.configure(
        "Horizontal.TProgressbar",
        troughcolor=p["bg_tile"],
        background=p["accent"],
        bordercolor=p["border"],
        lightcolor=p["accent"],
        darkcolor=p["accent_hover"],
        thickness=12,
    )

    # Treeview
    style.configure(
        "Treeview",
        background=p["bg_tile"],
        foreground=p["fg_text"],
        fieldbackground=p["bg_tile"],
        bordercolor=p["border"],
        rowheight=28,
        font=("Segoe UI", 9),
    )
    style.configure(
        "Treeview.Heading",
        background=p["bg_input"],
        foreground=p["fg_text"],
        bordercolor=p["border"],
        padding=(8, 6),
        font=("Segoe UI", 9, "bold"),
        relief="flat",
    )
    style.map("Treeview.Heading", background=[("active", p["bg_hover"])])
    style.map("Treeview", background=[("selected", p["accent"])], foreground=[("selected", "#ffffff")])

    # Notebook Tabs
    style.configure("TNotebook", background=p["bg_root"], bordercolor=p["border"], tabmargins=(2, 4, 2, 0))
    style.configure(
        "TNotebook.Tab",
        background=p["bg_panel"],
        foreground=p["fg_muted"],
        bordercolor=p["border"],
        padding=(16, 7),
        font=("Segoe UI", 9, "bold"),
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", p["bg_input"]), ("active", p["bg_hover"])],
        foreground=[("selected", p["accent_fg"]), ("active", p["fg_text"])],
    )

    enable_dark_titlebar(root, caption_hex=p["bg_header"])
    return style
