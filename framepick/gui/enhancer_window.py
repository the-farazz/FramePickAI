"""Standalone AI Photo Enhancer desktop window for FramePick AI.

Independent dark-themed interface for conservative offline Real-ESRGAN enhancement
with source-provenance reconstruction, LAB skin-tone/lighting lock, adjustable
blend strength (default 35%), automatic saved-output Before/After comparison,
instant cached switching across completed photographs, synchronized 100% zoom/pan,
Pause/Resume (excluding paused time), Cancel, and Elapsed/Remaining time tracking.
"""

from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
import webbrowser
from collections import OrderedDict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from framepick.config import DEFAULT_OUTPUT_DIR
from framepick.enhancer.engine import (
    DEFAULT_BLEND_STRENGTH,
    ENHANCEMENT_MODES,
    MODE_NATURAL,
    MODE_SPECS,
    EnhancementConfig,
    EnhancementProgress,
    EnhancementResult,
    PhotoEnhancerEngine,
    discover_photos,
)
from framepick.enhancer.provenance import read_image_unicode
from framepick.gui.theme import (
    BG_INPUT,
    BG_PANEL,
    BG_ROOT,
    BORDER,
    FG_MUTED,
    FG_TEXT,
    enable_dark_titlebar,
    get_theme_palette,
)


def _fmt_hms(sec: Optional[float]) -> str:
    if sec is None or sec < 0:
        return "--:--:--"
    total = int(sec)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _file_sig(path: Path) -> tuple[str, int, int]:
    """Return normalized (resolved_lower, mtime_ns, size_bytes) for cache keying."""
    try:
        resolved = str(path.resolve()).lower()
    except Exception:
        resolved = str(path).lower()
    try:
        st = path.stat()
        return (resolved, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (resolved, -1, -1)


class PreviewPairCache:
    """Thread-safe bounded LRU cache for (before_rgb, after_rgb) saved preview pairs.

    Keys include both input and output file mtime/size so re-enhancing or replacing a
    file automatically invalidates stale cached pixels.
    """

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
    """Load original input and actual saved enhanced output strictly read-only as RGB uint8.

    Aligns before_rgb dimensions to after_rgb using Lanczos4 when needed so 100% zoom and
    synchronized panning match pixel-for-pixel.
    """
    inp = Path(input_path)
    out = Path(output_path)
    if not inp.is_file():
        raise FileNotFoundError(f"Original input photo not found: {inp}")
    if not out.is_file():
        raise FileNotFoundError(f"Saved enhanced output not found: {out}")

    try:
        before_bgr = read_image_unicode(inp)
    except Exception as exc:
        raise IOError(f"Unable to read original input photo ({inp.name}): {exc}") from exc
    if before_bgr is None or before_bgr.size == 0:
        raise IOError(f"Original input photo is empty or corrupt: {inp.name}")

    try:
        after_bgr = read_image_unicode(out)
    except Exception as exc:
        raise IOError(f"Unable to read saved enhanced output ({out.name}): {exc}") from exc
    if after_bgr is None or after_bgr.size == 0:
        raise IOError(f"Saved enhanced output is empty or corrupt: {out.name}")

    ah, aw = after_bgr.shape[:2]
    bh, bw = before_bgr.shape[:2]
    if (bw, bh) != (aw, ah):
        before_bgr = cv2.resize(before_bgr, (aw, ah), interpolation=cv2.INTER_LANCZOS4)

    before_rgb = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2RGB)
    after_rgb = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2RGB)
    return (before_rgb, after_rgb)


# Preview source badge palette
_BADGE_STYLES: dict[str, tuple[str, str]] = {
    "none": ("#1f2937", "#9ca3af"),
    "loading": ("#1e3a8a", "#bfdbfe"),
    "saved": ("#14532d", "#bbf7d0"),
    "temporary": ("#78350f", "#fde68a"),
    "error": ("#7f1d1d", "#fecaca"),
}


class AIPhotoEnhancerWindow(tk.Toplevel):
    """Separate independent AI Photo Enhancer interface."""

    def __init__(
        self,
        master: tk.Misc,
        default_output_dir: Optional[Path] = None,
        *,
        probe_hardware: bool = True,
    ) -> None:
        super().__init__(master)
        self.title("FramePick AI — AI Photo Enhancer (Offline Real-ESRGAN)")
        p = get_theme_palette()
        self.configure(bg=p["bg_root"])
        self.geometry("1240x860")
        self.minsize(980, 740)
        enable_dark_titlebar(self, caption_hex=p["bg_header"])

        self._kpi_tiles: list[tk.Frame] = []
        self._header_divider: Optional[tk.Frame] = None
        self._is_destroyed: bool = False
        self._photo_paths: list[Path] = []
        self._completed_results: list[EnhancementResult] = []
        self._failed_results: list[EnhancementResult] = []
        self._completed_seen_keys: set[str] = set()

        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._preview_worker: Optional[threading.Thread] = None
        self._saved_loader_worker: Optional[threading.Thread] = None
        self._probe_worker: Optional[threading.Thread] = None
        self._ui_queue: queue.Queue = queue.Queue()

        # Timer state (paused duration excluded)
        self._is_running: bool = False
        self._is_paused: bool = False
        self._run_started_mono: Optional[float] = None
        self._pause_started_mono: Optional[float] = None
        self._paused_total_sec: float = 0.0
        self._final_elapsed_sec: Optional[float] = None
        self._overall_fraction: float = 0.0

        # Before/After preview state, bounded LRU cache & stale-preview token
        self._preview_cache = PreviewPairCache(max_entries=6)
        self._preview_request_id: int = 0
        self._preview_mode: str = "none"  # "none", "loading", "saved", "temporary", "error"
        self._active_preview_result: Optional[EnhancementResult] = None
        self._user_selected_completed: bool = False
        self._preview_placeholder_msg: str = ""
        self._preview_placeholder_is_error: bool = False

        self._preview_before_rgb: Optional[np.ndarray] = None
        self._preview_after_rgb: Optional[np.ndarray] = None
        self._preview_zoom_100: bool = False
        self._pan_cx: float = 0.5
        self._pan_cy: float = 0.32  # Default focus upper-center (face/portrait region)
        self._drag_start: Optional[tuple[int, int, float, float]] = None
        self._tk_before: Optional[ImageTk.PhotoImage] = None
        self._tk_after: Optional[ImageTk.PhotoImage] = None

        # Variables
        self._output_var = tk.StringVar(value=str(default_output_dir or DEFAULT_OUTPUT_DIR))
        self._mode_var = tk.StringVar(value=MODE_NATURAL)
        self._mode_desc_var = tk.StringVar(value=str(MODE_SPECS[MODE_NATURAL]["description"]))
        self._strength_var = tk.IntVar(value=DEFAULT_BLEND_STRENGTH)
        self._strength_lbl_var = tk.StringVar(value=f"{DEFAULT_BLEND_STRENGTH}%")
        self._use_provenance_var = tk.BooleanVar(value=True)

        self._hw_var = tk.StringVar(value="Hardware: Detecting GPU / CPU..." if probe_hardware else "Hardware: Ready")
        self._status_var = tk.StringVar(value="Ready — Select wedding photo(s) or folder, preview or start enhancement.")
        self._elapsed_var = tk.StringVar(value="00:00:00")
        self._remaining_var = tk.StringVar(value="--:--:--")
        self._progress_pct_var = tk.StringVar(value="0.0%")
        self._photos_count_var = tk.StringVar(value="0 / 0")
        self._completed_summary_var = tk.StringVar(value="0 enhanced")
        self._preview_badge_var = tk.StringVar(value="NO PREVIEW")
        self._before_header_var = tk.StringVar(value="BEFORE (Original Input)")
        self._after_header_var = tk.StringVar(value="AFTER (AI Enhanced)")
        self._preview_info_var = tk.StringVar(
            value="Enhanced photos automatically display Saved Before/After here. "
            "Use 'Preview Selected' to test unsaved settings first."
        )

        self._build_ui()
        self._set_badge("none", "NO PREVIEW")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_after_id: Optional[str] = self.after(100, self._poll_queue)
        self._tick_after_id: Optional[str] = self.after(1000, self._tick_timer)
        if probe_hardware:
            self._probe_hardware_async()

    def _build_ui(self) -> None:
        p = get_theme_palette()
        # Studio Header Bar
        hdr = ttk.Frame(self, style="Header.TFrame", padding=(18, 10, 18, 10))
        hdr.pack(fill="x")
        left_h = ttk.Frame(hdr, style="Header.TFrame")
        left_h.pack(side="left")
        top_h = ttk.Frame(left_h, style="Header.TFrame")
        top_h.pack(anchor="w")
        ttk.Label(top_h, text="AI Photo Enhancer", style="HeaderTitle.TLabel").pack(side="left")
        ttk.Label(top_h, text="REAL-ESRGAN", style="BrandPill.TLabel").pack(side="left", padx=(10, 0), pady=(3, 0))
        ttk.Label(
            left_h,
            text="Offline  •  Identity & Skin-Tone Safe  •  Saves to Enhanced/Landscape & Enhanced/Portrait",
            style="HeaderSubtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))
        ttk.Label(hdr, textvariable=self._hw_var, style="BrandPill.TLabel").pack(side="right", pady=(4, 0))
        self._header_divider = tk.Frame(self, bg=p["border"], height=1)
        self._header_divider.pack(fill="x")

        main = ttk.Frame(self, padding=(14, 4, 14, 10))
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=4)
        main.columnconfigure(1, weight=6)
        main.rowconfigure(0, weight=1)

        # LEFT COLUMN: Queue + Completed Enhanced List + Settings
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        left.rowconfigure(2, weight=0)

        # 1. Photo Selection
        src_box = ttk.LabelFrame(left, text=" 1. Source Photographs (Original Files Never Modified) ", padding=8)
        src_box.grid(row=0, column=0, sticky="nsew", pady=(0, 6))
        src_box.columnconfigure(0, weight=1)
        src_box.rowconfigure(1, weight=1)

        btn_row = ttk.Frame(src_box, style="Panel.TFrame")
        btn_row.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Button(btn_row, text="Select Single Photo", command=self._add_single_photo).pack(side="left", padx=(0, 4))
        ttk.Button(btn_row, text="Select Multiple Photos", command=self._add_multiple_photos).pack(side="left", padx=(0, 4))
        ttk.Button(btn_row, text="Select Folder", style="Accent.TButton", command=self._add_folder).pack(side="left", padx=(0, 4))
        ttk.Button(btn_row, text="Clear", command=self._clear_photos).pack(side="right")

        self._listbox = tk.Listbox(
            src_box,
            bg=p["bg_tile"],
            fg=p["fg_text"],
            selectbackground=p["accent"],
            selectforeground="#ffffff",
            highlightthickness=1,
            highlightbackground=p["border"],
            borderwidth=0,
            font=("Consolas", 9),
            height=6,
            exportselection=False,
        )
        self._listbox.grid(row=1, column=0, sticky="nsew")
        sb = ttk.Scrollbar(src_box, orient="vertical", command=self._listbox.yview)
        sb.grid(row=1, column=1, sticky="ns")
        self._listbox.configure(yscrollcommand=sb.set)

        # 2. Completed Enhanced Photographs (select to compare instantly without re-running AI)
        comp_box = ttk.LabelFrame(left, text=" 2. Completed Enhanced Photographs (Select to Compare) ", padding=8)
        comp_box.grid(row=1, column=0, sticky="nsew", pady=(0, 6))
        comp_box.columnconfigure(0, weight=1)
        comp_box.rowconfigure(1, weight=1)

        comp_hdr = ttk.Frame(comp_box, style="Panel.TFrame")
        comp_hdr.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        ttk.Label(comp_hdr, textvariable=self._completed_summary_var, style="Section.TLabel").pack(side="left")
        ttk.Label(comp_hdr, text="Click any item to load saved output", style="Dim.TLabel").pack(side="right")

        self._completed_listbox = tk.Listbox(
            comp_box,
            bg=p["bg_tile"],
            fg="#bbf7d0",
            selectbackground="#15803d",
            selectforeground="#ffffff",
            highlightthickness=1,
            highlightbackground=p["border"],
            borderwidth=0,
            font=("Consolas", 9),
            height=5,
            exportselection=False,
        )
        self._completed_listbox.grid(row=1, column=0, sticky="nsew")
        csb = ttk.Scrollbar(comp_box, orient="vertical", command=self._completed_listbox.yview)
        csb.grid(row=1, column=1, sticky="ns")
        self._completed_listbox.configure(yscrollcommand=csb.set)
        self._completed_listbox.bind("<<ListboxSelect>>", self._on_completed_select)
        self._completed_listbox.bind("<Up>", lambda e: self._step_completed_selection(-1))
        self._completed_listbox.bind("<Down>", lambda e: self._step_completed_selection(1))

        # 3. Enhancement Settings
        cfg_box = ttk.LabelFrame(left, text=" 3. Enhancement Settings & Output Folder ", padding=10)
        cfg_box.grid(row=2, column=0, sticky="ew")
        cfg_box.columnconfigure(1, weight=1)

        ttk.Label(cfg_box, text="Output Folder:", style="Panel.TLabel").grid(row=0, column=0, sticky="w", pady=3, padx=(0, 8))
        ttk.Entry(cfg_box, textvariable=self._output_var).grid(row=0, column=1, sticky="ew", pady=3)
        ttk.Button(cfg_box, text="Select Output Folder", command=self._choose_output).grid(row=0, column=2, padx=(6, 0), pady=3)

        ttk.Label(cfg_box, text="Enhancement Mode:", style="Panel.TLabel").grid(row=1, column=0, sticky="w", pady=5, padx=(0, 8))
        mode_cb = ttk.Combobox(cfg_box, textvariable=self._mode_var, values=ENHANCEMENT_MODES, state="readonly")
        mode_cb.grid(row=1, column=1, columnspan=2, sticky="ew", pady=5)
        mode_cb.bind("<<ComboboxSelected>>", self._on_mode_change)

        ttk.Label(cfg_box, textvariable=self._mode_desc_var, style="Dim.TLabel", wraplength=410).grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(0, 6)
        )

        ttk.Label(cfg_box, text="Enhancement Strength:", style="Panel.TLabel").grid(row=3, column=0, sticky="w", pady=4, padx=(0, 8))
        s_frm = ttk.Frame(cfg_box, style="Panel.TFrame")
        s_frm.grid(row=3, column=1, columnspan=2, sticky="ew", pady=4)
        s_frm.columnconfigure(0, weight=1)
        scale = ttk.Scale(
            s_frm,
            from_=0,
            to=100,
            orient="horizontal",
            variable=self._strength_var,
            command=self._on_strength_change,
        )
        scale.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Label(s_frm, textvariable=self._strength_lbl_var, style="StatVal.TLabel", width=5).grid(row=0, column=1, sticky="e")

        ttk.Checkbutton(
            cfg_box,
            text="Use CSV provenance to reconstruct uncompressed native video frame/crop when available",
            variable=self._use_provenance_var,
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 2))

        ttk.Label(
            cfg_box,
            text="Output: Landscape 3840×2160 • Portrait 2160×3240 • JPEG Q100 4:4:4 • Original DSCL/DSCP names preserved",
            style="Dim.TLabel",
            wraplength=420,
        ).grid(row=5, column=0, columnspan=3, sticky="w", pady=(2, 0))

        # RIGHT COLUMN: Interactive Before / After Preview
        right = ttk.LabelFrame(main, text=" Before / After Preview (Drag to Pan at 100% Zoom) ", padding=8)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.columnconfigure(1, weight=1)
        right.rowconfigure(2, weight=1)

        prev_ctrl = ttk.Frame(right, style="Panel.TFrame")
        prev_ctrl.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self._preview_btn = ttk.Button(
            prev_ctrl,
            text="Preview Selected (Before / After)",
            style="Accent.TButton",
            command=self._run_preview,
        )
        self._preview_btn.pack(side="left", padx=(0, 8))
        self._zoom_btn = ttk.Button(prev_ctrl, text="Zoom: Fit (Switch to 100%)", command=self._toggle_zoom)
        self._zoom_btn.pack(side="left", padx=(0, 8))

        self._preview_badge_lbl = tk.Label(
            prev_ctrl,
            textvariable=self._preview_badge_var,
            bg="#1f2937",
            fg="#9ca3af",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
        )
        self._preview_badge_lbl.pack(side="right")

        ttk.Label(right, textvariable=self._before_header_var, style="Section.TLabel").grid(
            row=1, column=0, sticky="w", pady=(0, 4)
        )
        ttk.Label(right, textvariable=self._after_header_var, style="Section.TLabel").grid(
            row=1, column=1, sticky="w", padx=(6, 0), pady=(0, 4)
        )

        self._before_canvas = tk.Canvas(right, bg=p["canvas_bg"], highlightthickness=1, highlightbackground=p["border"], cursor="fleur")
        self._before_canvas.grid(row=2, column=0, sticky="nsew", padx=(0, 3))
        self._after_canvas = tk.Canvas(right, bg=p["canvas_bg"], highlightthickness=1, highlightbackground=p["border"], cursor="fleur")
        self._after_canvas.grid(row=2, column=1, sticky="nsew", padx=(3, 0))

        for c in (self._before_canvas, self._after_canvas):
            c.bind("<Configure>", lambda _e: self._render_preview())
            c.bind("<ButtonPress-1>", self._on_pan_start)
            c.bind("<B1-Motion>", self._on_pan_drag)

        ttk.Label(right, textvariable=self._preview_info_var, style="Dim.TLabel", wraplength=620).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(6, 0)
        )

        # BOTTOM SECTION: Controls & Processing Progress
        prog = ttk.LabelFrame(self, text=" 4. Enhancement Controls & Processing Progress ", padding=10)
        prog.pack(fill="x", padx=14, pady=(0, 12))
        prog.columnconfigure(0, weight=1)

        ctrl = ttk.Frame(prog, style="Panel.TFrame")
        ctrl.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        self._start_btn = ttk.Button(ctrl, text="Start Enhancement", style="Accent.TButton", command=self._start)
        self._start_btn.pack(side="left", padx=(0, 8))
        self._pause_btn = ttk.Button(ctrl, text="Pause", command=self._toggle_pause, state="disabled")
        self._pause_btn.pack(side="left", padx=(0, 6))
        self._cancel_btn = ttk.Button(ctrl, text="Cancel", style="Danger.TButton", command=self._cancel, state="disabled")
        self._cancel_btn.pack(side="left")

        ttk.Button(ctrl, text="Open Enhanced Folder", command=self._open_enhanced_folder).pack(side="right")

        self._progress = ttk.Progressbar(prog, mode="determinate", maximum=100.0)
        self._progress.grid(row=1, column=0, sticky="ew", pady=(0, 6))

        ttk.Label(prog, textvariable=self._status_var, style="Panel.TLabel").grid(row=2, column=0, sticky="w", pady=(0, 8))

        stats = ttk.Frame(prog, style="Panel.TFrame")
        stats.grid(row=3, column=0, sticky="ew")
        for col in range(4):
            stats.columnconfigure(col, weight=1, uniform="enh_stat")
        self._make_stat(stats, 0, "Elapsed Time", self._elapsed_var)
        self._make_stat(stats, 1, "Estimated Remaining", self._remaining_var)
        self._make_stat(stats, 2, "Overall Progress", self._progress_pct_var)
        self._make_stat(stats, 3, "Photos Enhanced", self._photos_count_var)

    def _make_stat(self, parent: ttk.Frame, col: int, label: str, var: tk.StringVar) -> None:
        p = get_theme_palette()
        tile = tk.Frame(
            parent,
            bg=p["bg_tile"],
            highlightbackground=p["border"],
            highlightthickness=1,
            bd=0,
        )
        tile.grid(row=0, column=col, sticky="ew", padx=(0, 8))
        self._kpi_tiles.append(tile)
        inner = ttk.Frame(tile, style="Kpi.TFrame", padding=(9, 5))
        inner.pack(fill="both", expand=True)
        ttk.Label(inner, text=label.upper(), style="KpiLabel.TLabel").pack(anchor="w")
        ttk.Label(inner, textvariable=var, style="KpiVal.TLabel").pack(anchor="w", pady=(1, 0))

    def apply_theme(self, palette: Optional[dict[str, str]] = None) -> None:
        p = palette or get_theme_palette()
        self.configure(bg=p["bg_root"])
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        if self._header_divider is not None:
            self._header_divider.configure(bg=p["border"])
        self._listbox.configure(
            bg=p["bg_tile"],
            fg=p["fg_text"],
            selectbackground=p["accent"],
            highlightbackground=p["border"],
        )
        self._completed_listbox.configure(
            bg=p["bg_tile"],
            highlightbackground=p["border"],
        )
        for c in (self._before_canvas, self._after_canvas):
            c.configure(bg=p["canvas_bg"], highlightbackground=p["border"])
        for tile in self._kpi_tiles:
            try:
                tile.configure(bg=p["bg_tile"], highlightbackground=p["border"])
            except Exception:
                pass

    def _set_badge(self, style_key: str, text: str) -> None:
        bg, fg = _BADGE_STYLES.get(style_key, _BADGE_STYLES["none"])
        self._preview_badge_var.set(text)
        self._preview_badge_lbl.configure(bg=bg, fg=fg)

    def _update_completed_summary(self) -> None:
        ok_cnt = len(self._completed_results)
        fail_cnt = len(self._failed_results)
        if fail_cnt > 0:
            self._completed_summary_var.set(f"{ok_cnt} enhanced • {fail_cnt} failed")
        else:
            self._completed_summary_var.set(f"{ok_cnt} enhanced")

    def _reset_completed_list(self) -> None:
        self._completed_results.clear()
        self._failed_results.clear()
        self._completed_seen_keys.clear()
        self._completed_listbox.delete(0, "end")
        self._user_selected_completed = False
        self._update_completed_summary()

    def _clear_preview_display(
        self,
        reason: str = "",
        *,
        badge_style: str = "none",
        badge_text: str = "NO PREVIEW",
        is_error: bool = False,
    ) -> None:
        self._preview_before_rgb = None
        self._preview_after_rgb = None
        self._tk_before = None
        self._tk_after = None
        self._active_preview_result = None
        self._preview_mode = "error" if is_error else "none"
        self._preview_placeholder_msg = reason
        self._preview_placeholder_is_error = is_error
        self._set_badge(badge_style, badge_text)
        self._before_header_var.set("BEFORE (Original Input)")
        self._after_header_var.set("AFTER (AI Enhanced)")
        if reason:
            self._preview_info_var.set(reason)
        self._draw_placeholder(self._before_canvas, reason, is_error=is_error)
        self._draw_placeholder(self._after_canvas, reason, is_error=is_error)

    def _draw_placeholder(self, canvas: tk.Canvas, msg: str, *, is_error: bool = False) -> None:
        canvas.delete("all")
        if not msg:
            return
        cw = max(120, canvas.winfo_width())
        ch = max(120, canvas.winfo_height())
        canvas.create_text(
            cw // 2,
            ch // 2,
            text=msg,
            fill="#fca5a5" if is_error else FG_MUTED,
            font=("Segoe UI", 9),
            width=max(100, cw - 32),
            justify="center",
        )

    def _probe_hardware_async(self) -> None:
        out_dir = Path(self._output_var.get().strip() or str(DEFAULT_OUTPUT_DIR))

        def _probe() -> None:
            if self._is_destroyed:
                return
            eng = PhotoEnhancerEngine(EnhancementConfig(output_dir=out_dir))
            try:
                info = eng.probe_environment()
                hw = info.get("hardware") or {}
                label = str(hw.get("acceleration_label") or "CPU")
                models = info.get("models") or {}
                ready_cnt = sum(1 for v in models.values() if v)
                if not self._is_destroyed:
                    self._ui_queue.put(("hw", f"Hardware: {label}  |  Models Ready: {ready_cnt}/2"))
            except Exception as exc:
                if not self._is_destroyed:
                    self._ui_queue.put(("hw", f"Hardware check failed: {exc}"))
            finally:
                eng.close()

        self._probe_worker = threading.Thread(target=_probe, daemon=True)
        self._probe_worker.start()

    def _on_mode_change(self, _event=None) -> None:
        spec = MODE_SPECS.get(self._mode_var.get(), MODE_SPECS[MODE_NATURAL])
        self._mode_desc_var.set(str(spec["description"]))

    def _on_strength_change(self, _val=None) -> None:
        val = int(round(float(self._strength_var.get())))
        self._strength_var.set(val)
        self._strength_lbl_var.set(f"{val}%")

    def _append_photos(self, paths: list[Path]) -> None:
        existing = {str(p.resolve()).lower() for p in self._photo_paths}
        added = 0
        for p in paths:
            k = str(p.resolve()).lower()
            if k not in existing:
                existing.add(k)
                self._photo_paths.append(p)
                self._listbox.insert("end", str(p))
                added += 1
        if added:
            self._photos_count_var.set(f"0 / {len(self._photo_paths)}")
            self._status_var.set(f"Added {added} photograph(s). Total queued: {len(self._photo_paths)}")
            if not self._listbox.curselection():
                self._listbox.selection_set(0)

    def _add_single_photo(self) -> None:
        f = filedialog.askopenfilename(
            parent=self,
            title="Select Photograph",
            filetypes=[("Photographs", "*.jpg *.jpeg *.png *.webp *.tif *.tiff"), ("All files", "*.*")],
        )
        if f:
            self._append_photos(discover_photos([f]))

    def _add_multiple_photos(self) -> None:
        fs = filedialog.askopenfilenames(
            parent=self,
            title="Select Multiple Photographs",
            filetypes=[("Photographs", "*.jpg *.jpeg *.png *.webp *.tif *.tiff"), ("All files", "*.*")],
        )
        if fs:
            self._append_photos(discover_photos(list(fs)))

    def _add_folder(self) -> None:
        d = filedialog.askdirectory(parent=self, title="Select Folder Containing Photographs")
        if d:
            found = discover_photos([d])
            if not found:
                messagebox.showinfo("No Photographs Found", f"No supported images found in:\n{d}", parent=self)
                return
            self._append_photos(found)

    def _clear_photos(self) -> None:
        self._preview_request_id += 1
        self._photo_paths.clear()
        self._listbox.delete(0, "end")
        self._reset_completed_list()
        self._preview_cache.clear()
        self._clear_preview_display(
            "Select photograph(s) to preview or enhance.",
            badge_style="none",
            badge_text="NO PREVIEW",
            is_error=False,
        )
        self._photos_count_var.set("0 / 0")
        self._status_var.set("Photograph queue cleared.")

    def _choose_output(self) -> None:
        d = filedialog.askdirectory(parent=self, title="Select Output Folder")
        if d:
            self._output_var.set(d)

    def _build_config(self) -> EnhancementConfig:
        return EnhancementConfig(
            mode=self._mode_var.get(),
            strength_percent=max(0, min(100, int(self._strength_var.get()))),
            output_dir=Path(self._output_var.get().strip() or str(DEFAULT_OUTPUT_DIR)),
            use_source_provenance=bool(self._use_provenance_var.get()),
        )

    def _selected_preview_photo(self) -> Optional[Path]:
        if not self._photo_paths:
            return None
        sel = self._listbox.curselection()
        idx = int(sel[0]) if sel else 0
        if 0 <= idx < len(self._photo_paths):
            return self._photo_paths[idx]
        return self._photo_paths[0]

    def _on_completed_select(self, _event=None) -> None:
        sel = self._completed_listbox.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self._completed_results):
            self._user_selected_completed = True
            self._display_saved_result(self._completed_results[idx])

    def _step_completed_selection(self, delta: int) -> str:
        """Keyboard Up/Down navigation across completed enhanced photographs."""
        total = len(self._completed_results)
        if total == 0:
            return "break"
        sel = self._completed_listbox.curselection()
        cur = int(sel[0]) if sel else (0 if delta >= 0 else total - 1)
        new_idx = max(0, min(total - 1, cur + delta))
        if sel and new_idx == cur:
            return "break"
        self._completed_listbox.selection_clear(0, "end")
        self._completed_listbox.selection_set(new_idx)
        self._completed_listbox.activate(new_idx)
        self._completed_listbox.see(new_idx)
        self._user_selected_completed = True
        self._display_saved_result(self._completed_results[new_idx])
        return "break"

    def _apply_saved_preview(
        self,
        res: EnhancementResult,
        before_rgb: np.ndarray,
        after_rgb: np.ndarray,
        *,
        from_cache: bool,
    ) -> None:
        self._preview_before_rgb = before_rgb
        self._preview_after_rgb = after_rgb
        self._preview_mode = "saved"
        self._active_preview_result = res
        self._preview_placeholder_msg = ""
        self._preview_placeholder_is_error = False
        self._set_badge("saved", "SAVED OUTPUT")
        self._before_header_var.set("BEFORE (Original Input)")
        self._after_header_var.set("AFTER (Saved Enhanced Output)")
        cache_tag = "Cached" if from_cache else "Loaded from disk"
        w, h = after_rgb.shape[1], after_rgb.shape[0]
        self._preview_info_var.set(
            f"[SAVED] {res.input_path.name}  |  {res.model_used} ({res.acceleration})  |  "
            f"{w}×{h}  |  Blend {res.strength_percent}%  |  {res.elapsed_sec:.2f}s  |  "
            f"{cache_tag}  |  {res.output_path}"
        )
        self._render_preview()

    def _display_saved_result(self, res: EnhancementResult) -> None:
        """Display Before/After strictly from original input + actual saved enhanced output.

        Uses bounded LRU cache for instant switching, loads off the UI thread on cache miss,
        and guards against stale updates using `_preview_request_id`. Never runs AI inference.
        """
        self._preview_request_id += 1
        req_id = self._preview_request_id

        if not res.ok or res.output_path is None:
            err = res.error or "No saved output file available."
            self._clear_preview_display(
                f"Cannot preview {res.input_path.name}: {err}",
                badge_style="error",
                badge_text="PREVIEW UNAVAILABLE",
                is_error=True,
            )
            return

        out_path = Path(res.output_path)
        inp_path = Path(res.input_path)

        cached = self._preview_cache.get(inp_path, out_path)
        if cached is not None:
            before_rgb, after_rgb = cached
            self._apply_saved_preview(res, before_rgb, after_rgb, from_cache=True)
            return

        if not out_path.is_file() or not inp_path.is_file():
            missing_lbl = "saved enhanced output" if not out_path.is_file() else "original input photo"
            self._clear_preview_display(
                f"Missing {missing_lbl} for {inp_path.name}:\n{out_path if not out_path.is_file() else inp_path}",
                badge_style="error",
                badge_text="PREVIEW UNAVAILABLE",
                is_error=True,
            )
            return

        # Clear stale pixels while loading from disk asynchronously
        self._preview_before_rgb = None
        self._preview_after_rgb = None
        self._tk_before = None
        self._tk_after = None
        self._active_preview_result = res
        self._preview_mode = "loading"
        self._preview_placeholder_msg = f"Loading saved comparison for {inp_path.name}..."
        self._preview_placeholder_is_error = False
        self._set_badge("loading", "LOADING SAVED...")
        self._before_header_var.set("BEFORE (Original Input)")
        self._after_header_var.set("AFTER (Saved Enhanced Output)")
        self._preview_info_var.set(f"Loading saved output for {inp_path.name} from disk...")
        self._draw_placeholder(self._before_canvas, self._preview_placeholder_msg)
        self._draw_placeholder(self._after_canvas, self._preview_placeholder_msg)

        def _load() -> None:
            try:
                before_rgb, after_rgb = load_saved_preview_pair(inp_path, out_path)
                self._preview_cache.put(inp_path, out_path, before_rgb, after_rgb)
                self._ui_queue.put(("saved_preview_ready", (req_id, res, before_rgb, after_rgb)))
            except Exception as exc:
                self._ui_queue.put(("saved_preview_err", (req_id, res, str(exc))))

        self._saved_loader_worker = threading.Thread(target=_load, daemon=True)
        self._saved_loader_worker.start()

    def _run_preview(self) -> None:
        if self._preview_worker and self._preview_worker.is_alive():
            return
        if self._worker and self._worker.is_alive():
            messagebox.showinfo(
                "Busy",
                "Wait for current enhancement batch to finish or pause before generating a temporary preview.",
                parent=self,
            )
            return
        target = self._selected_preview_photo()
        if target is None:
            messagebox.showwarning("No Photo Selected", "Select at least one photograph first.", parent=self)
            return

        self._preview_request_id += 1
        req_id = self._preview_request_id
        cfg = self._build_config()
        self._preview_btn.configure(state="disabled")
        self._set_badge("loading", "GENERATING TEMP...")
        self._preview_info_var.set(
            f"Generating temporary (unsaved) preview for {target.name} ({cfg.mode}, {cfg.strength_percent}%)..."
        )

        def _job() -> None:
            eng = PhotoEnhancerEngine(cfg)
            try:
                before_bgr, after_bgr, res = eng.enhance_single_in_memory(target, photo_index=1, total_photos=1)
                before_rgb = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2RGB)
                after_rgb = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2RGB)
                self._ui_queue.put(("preview_done", (req_id, before_rgb, after_rgb, res)))
            except Exception as exc:
                self._ui_queue.put(("preview_err", (req_id, str(exc))))
            finally:
                eng.close()

        self._preview_worker = threading.Thread(target=_job, daemon=True)
        self._preview_worker.start()

    def _toggle_zoom(self) -> None:
        self._preview_zoom_100 = not self._preview_zoom_100
        self._zoom_btn.configure(
            text="Zoom: 100% (Switch to Fit)" if self._preview_zoom_100 else "Zoom: Fit (Switch to 100%)"
        )
        self._render_preview()

    def _on_pan_start(self, event: tk.Event) -> None:
        if not self._preview_zoom_100:
            return
        self._drag_start = (event.x, event.y, self._pan_cx, self._pan_cy)

    def _on_pan_drag(self, event: tk.Event) -> None:
        if not self._preview_zoom_100 or not self._drag_start or self._preview_before_rgb is None:
            return
        sx, sy, orig_cx, orig_cy = self._drag_start
        h, w = self._preview_before_rgb.shape[:2]
        dx = (event.x - sx) / float(max(1, w))
        dy = (event.y - sy) / float(max(1, h))
        self._pan_cx = max(0.0, min(1.0, orig_cx - dx))
        self._pan_cy = max(0.0, min(1.0, orig_cy - dy))
        self._render_preview()

    def _render_canvas_img(self, canvas: tk.Canvas, rgb: np.ndarray) -> ImageTk.PhotoImage:
        cw = max(120, canvas.winfo_width())
        ch = max(120, canvas.winfo_height())
        ih, iw = rgb.shape[:2]

        if self._preview_zoom_100:
            # 1:1 native pixel crop centered at (pan_cx, pan_cy)
            cx = int(round(self._pan_cx * iw))
            cy = int(round(self._pan_cy * ih))
            x1 = max(0, min(max(0, iw - cw), cx - cw // 2))
            y1 = max(0, min(max(0, ih - ch), cy - ch // 2))
            x2 = min(iw, x1 + cw)
            y2 = min(ih, y1 + ch)
            view = rgb[y1:y2, x1:x2]
            pil = Image.fromarray(view)
        else:
            scale = min(cw / float(iw), ch / float(ih))
            nw = max(1, int(round(iw * scale)))
            nh = max(1, int(round(ih * scale)))
            pil = Image.fromarray(rgb).resize((nw, nh), resample=Image.Resampling.LANCZOS)

        photo = ImageTk.PhotoImage(pil)
        canvas.delete("all")
        canvas.create_image(cw // 2, ch // 2, image=photo, anchor="center")
        return photo

    def _render_preview(self) -> None:
        if self._preview_before_rgb is None or self._preview_after_rgb is None:
            if self._preview_placeholder_msg:
                self._draw_placeholder(
                    self._before_canvas, self._preview_placeholder_msg, is_error=self._preview_placeholder_is_error
                )
                self._draw_placeholder(
                    self._after_canvas, self._preview_placeholder_msg, is_error=self._preview_placeholder_is_error
                )
            return
        self._tk_before = self._render_canvas_img(self._before_canvas, self._preview_before_rgb)
        self._tk_after = self._render_canvas_img(self._after_canvas, self._preview_after_rgb)

    def _active_elapsed_sec(self) -> float:
        if self._final_elapsed_sec is not None:
            return self._final_elapsed_sec
        if self._run_started_mono is None:
            return 0.0
        now = self._pause_started_mono if (self._is_paused and self._pause_started_mono is not None) else time.monotonic()
        return max(0.0, (now - self._run_started_mono) - self._paused_total_sec)

    def _refresh_timer(self) -> None:
        if self._is_running:
            elapsed = self._active_elapsed_sec()
            self._elapsed_var.set(_fmt_hms(elapsed))
            if self._is_paused:
                return
            frac = max(0.0, min(1.0, self._overall_fraction))
            if frac >= 0.01 and elapsed >= 1.0:
                rem = max(0.0, elapsed * (1.0 - frac) / frac)
                self._remaining_var.set(_fmt_hms(rem))
            else:
                self._remaining_var.set("--:--:--")
        elif self._final_elapsed_sec is not None:
            self._elapsed_var.set(_fmt_hms(self._final_elapsed_sec))
            self._remaining_var.set("00:00:00" if not self._cancel_event.is_set() else "--:--:--")

    def _tick_timer(self) -> None:
        if self._is_destroyed or not self.winfo_exists():
            return
        if self._tick_after_id is not None:
            try:
                self.after_cancel(self._tick_after_id)
            except Exception:
                pass
            self._tick_after_id = None
        if self._is_running:
            self._refresh_timer()
        if not self._is_destroyed and self.winfo_exists():
            self._tick_after_id = self.after(1000, self._tick_timer)

    def _register_result(self, res: EnhancementResult, *, auto_display_first: bool = True) -> None:
        key = f"{res.input_path}|{res.output_path or ''}|{res.ok}"
        if key in self._completed_seen_keys:
            return
        self._completed_seen_keys.add(key)

        if res.ok:
            is_first = len(self._completed_results) == 0
            self._completed_results.append(res)
            w, h = res.output_dimensions
            self._completed_listbox.insert("end", f"✓ {res.input_path.name}  [{w}×{h} • {res.strength_percent}%]")
            self._update_completed_summary()
            if auto_display_first and is_first and not self._user_selected_completed:
                self._completed_listbox.selection_clear(0, "end")
                self._completed_listbox.selection_set(0)
                self._completed_listbox.see(0)
                self._display_saved_result(res)
        else:
            self._failed_results.append(res)
            self._update_completed_summary()

    def _start(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        if not self._photo_paths:
            messagebox.showwarning("No Photos Selected", "Select at least one photograph or folder first.", parent=self)
            return

        cfg = self._build_config()
        photos = list(self._photo_paths)

        self._pause_event.clear()
        self._cancel_event.clear()
        self._is_running = True
        self._is_paused = False
        self._run_started_mono = time.monotonic()
        self._pause_started_mono = None
        self._paused_total_sec = 0.0
        self._final_elapsed_sec = None
        self._overall_fraction = 0.0

        self._preview_request_id += 1
        self._reset_completed_list()
        self._clear_preview_display(
            "Enhancing photograph(s) — saved Before/After will appear automatically.",
            badge_style="loading",
            badge_text="ENHANCING...",
            is_error=False,
        )

        self._progress["value"] = 0.0
        self._progress_pct_var.set("0.0%")
        self._elapsed_var.set("00:00:00")
        self._remaining_var.set("--:--:--")
        self._photos_count_var.set(f"0 / {len(photos)}")
        self._start_btn.configure(state="disabled")
        self._preview_btn.configure(state="disabled")
        self._pause_btn.configure(state="normal", text="Pause")
        self._cancel_btn.configure(state="normal")

        def _worker_fn() -> None:
            eng = PhotoEnhancerEngine(
                config=cfg,
                pause_event=self._pause_event,
                cancel_event=self._cancel_event,
                progress_callback=lambda upd: self._ui_queue.put(("progress", upd)),
            )
            try:
                results = eng.enhance_batch(
                    photos,
                    on_photo_complete=lambda r: self._ui_queue.put(("photo_done", r)),
                )
                self._ui_queue.put(("finished", results))
            except Exception as exc:
                self._ui_queue.put(("crash", str(exc)))
            finally:
                eng.close()

        self._worker = threading.Thread(target=_worker_fn, daemon=True)
        self._worker.start()

    def _toggle_pause(self) -> None:
        if self._pause_event.is_set():
            if self._pause_started_mono is not None:
                self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_mono)
                self._pause_started_mono = None
            self._is_paused = False
            self._pause_event.clear()
            self._pause_btn.configure(text="Pause")
            self._status_var.set("Resumed enhancement...")
            self._refresh_timer()
        else:
            self._pause_started_mono = time.monotonic()
            self._is_paused = True
            self._pause_event.set()
            self._pause_btn.configure(text="Resume")
            self._status_var.set("Paused — Click Resume to continue or Cancel to stop.")
            self._refresh_timer()

    def _cancel(self) -> None:
        if self._is_paused and self._pause_started_mono is not None:
            self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_mono)
            self._pause_started_mono = None
            self._is_paused = False
        self._cancel_event.set()
        self._pause_event.clear()
        self._status_var.set("Cancelling after current photograph...")

    def _poll_queue(self) -> None:
        if self._is_destroyed or not self.winfo_exists():
            return
        if self._poll_after_id is not None:
            try:
                self.after_cancel(self._poll_after_id)
            except Exception:
                pass
            self._poll_after_id = None
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "hw":
                    self._hw_var.set(str(payload))
                elif kind == "photo_done":
                    res: EnhancementResult = payload
                    self._register_result(res, auto_display_first=True)
                elif kind == "saved_preview_ready":
                    req_id, res, before_rgb, after_rgb = payload
                    if req_id != self._preview_request_id:
                        continue  # Discard stale load from superseded selection
                    self._apply_saved_preview(res, before_rgb, after_rgb, from_cache=False)
                elif kind == "saved_preview_err":
                    req_id, res, err_msg = payload
                    if req_id != self._preview_request_id:
                        continue  # Discard stale error from superseded selection
                    self._clear_preview_display(
                        f"Unable to load saved preview for {res.input_path.name}:\n{err_msg}",
                        badge_style="error",
                        badge_text="PREVIEW UNAVAILABLE",
                        is_error=True,
                    )
                elif kind == "preview_done":
                    req_id, before_rgb, after_rgb, res = payload
                    if not self._is_running:
                        self._preview_btn.configure(state="normal")
                    if req_id != self._preview_request_id:
                        continue  # Discard stale manual preview
                    self._preview_before_rgb = before_rgb
                    self._preview_after_rgb = after_rgb
                    self._preview_mode = "temporary"
                    self._active_preview_result = None
                    self._preview_placeholder_msg = ""
                    self._preview_placeholder_is_error = False
                    self._set_badge("temporary", "TEMPORARY PREVIEW (Not Saved)")
                    self._before_header_var.set("BEFORE (Original Input)")
                    self._after_header_var.set("AFTER (Temporary Preview — Not Saved)")
                    self._preview_info_var.set(
                        f"[TEMP — NOT SAVED] {res.input_path.name}  |  {res.model_used} ({res.acceleration})  |  "
                        f"{res.output_dimensions[0]}×{res.output_dimensions[1]}  |  "
                        f"Blend {res.strength_percent}%  |  {res.elapsed_sec:.2f}s  |  "
                        f"Peak RAM {res.peak_memory_mb:.0f} MB  |  {res.source_note}"
                    )
                    self._render_preview()
                elif kind == "preview_err":
                    req_id, err_msg = payload
                    if not self._is_running:
                        self._preview_btn.configure(state="normal")
                    if req_id != self._preview_request_id:
                        continue
                    self._clear_preview_display(
                        f"Temporary preview failed: {err_msg}",
                        badge_style="error",
                        badge_text="PREVIEW UNAVAILABLE",
                        is_error=True,
                    )
                    messagebox.showerror("Preview Error", str(err_msg), parent=self)
                elif kind == "progress":
                    u: EnhancementProgress = payload
                    self._overall_fraction = max(0.0, min(1.0, float(u.overall_fraction)))
                    pct = self._overall_fraction * 100.0
                    self._progress["value"] = pct
                    self._progress_pct_var.set(f"{pct:.1f}%")
                    self._status_var.set(u.message)
                    done_count = u.photo_index if u.stage == "done" else max(0, u.photo_index - 1)
                    self._photos_count_var.set(f"{done_count} / {u.total_photos}")
                    self._refresh_timer()
                elif kind == "finished":
                    results: list[EnhancementResult] = payload
                    if self._is_paused and self._pause_started_mono is not None:
                        self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_mono)
                        self._pause_started_mono = None
                    self._is_paused = False
                    self._final_elapsed_sec = self._active_elapsed_sec()
                    self._is_running = False

                    for r in results:
                        self._register_result(r, auto_display_first=True)

                    ok_cnt = len(self._completed_results)
                    fail_cnt = len(self._failed_results)
                    tot_cnt = len(self._photo_paths)
                    self._photos_count_var.set(f"{ok_cnt} / {tot_cnt}")
                    if not self._cancel_event.is_set():
                        self._progress["value"] = 100.0
                        self._progress_pct_var.set("100.0%")
                    self._refresh_timer()
                    self._start_btn.configure(state="normal")
                    self._preview_btn.configure(state="normal")
                    self._pause_btn.configure(state="disabled", text="Pause")
                    self._cancel_btn.configure(state="disabled")

                    if ok_cnt == 0:
                        self._clear_preview_display(
                            "Enhancement failed — no saved output available to preview.",
                            badge_style="error",
                            badge_text="PREVIEW UNAVAILABLE",
                            is_error=True,
                        )
                    elif self._active_preview_result is None and self._completed_results:
                        self._completed_listbox.selection_clear(0, "end")
                        self._completed_listbox.selection_set(0)
                        self._display_saved_result(self._completed_results[0])

                    hms = _fmt_hms(self._final_elapsed_sec)
                    if fail_cnt > 0:
                        self._status_var.set(
                            f"Finished with errors in {hms} — {ok_cnt}/{tot_cnt} saved, {fail_cnt} failed."
                        )
                    else:
                        self._status_var.set(
                            f"Finished in {hms} — {ok_cnt}/{tot_cnt} photograph(s) saved to Enhanced/Landscape & Enhanced/Portrait."
                        )
                elif kind == "crash":
                    self._is_running = False
                    self._is_paused = False
                    self._final_elapsed_sec = self._active_elapsed_sec()
                    self._refresh_timer()
                    self._start_btn.configure(state="normal")
                    self._preview_btn.configure(state="normal")
                    self._pause_btn.configure(state="disabled", text="Pause")
                    self._cancel_btn.configure(state="disabled")
                    if not self._completed_results:
                        self._clear_preview_display(
                            f"Enhancement failed: {payload}",
                            badge_style="error",
                            badge_text="PREVIEW UNAVAILABLE",
                            is_error=True,
                        )
                    messagebox.showerror("Enhancement Error", str(payload), parent=self)
        except queue.Empty:
            pass
        if not self._is_destroyed and self.winfo_exists():
            if self._poll_after_id is not None:
                try:
                    self.after_cancel(self._poll_after_id)
                except Exception:
                    pass
            self._poll_after_id = self.after(100, self._poll_queue)

    def _open_enhanced_folder(self) -> None:
        out = Path(self._output_var.get().strip() or str(DEFAULT_OUTPUT_DIR)) / "Enhanced"
        out.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(out))
        except Exception:
            webbrowser.open(out.as_uri())

    def _cancel_timers(self) -> None:
        for aid in (self._poll_after_id, self._tick_after_id):
            if aid is not None:
                try:
                    self.after_cancel(aid)
                except Exception:
                    pass
        self._poll_after_id = None
        self._tick_after_id = None

    def destroy(self) -> None:
        self._is_destroyed = True
        self._cancel_timers()
        super().destroy()

    def _on_close(self) -> None:
        if self._worker and self._worker.is_alive():
            if not messagebox.askyesno("Close Enhancer", "Enhancement is currently running. Cancel and close?", parent=self):
                return
            self._cancel_event.set()
            self._pause_event.clear()
        self._preview_request_id += 1
        self._preview_cache.clear()
        self.destroy()
