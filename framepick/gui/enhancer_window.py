"""Obsidian Studio AI Photo Enhancer view & compatible Toplevel wrapper for FramePick AI.

Provides EnhancerView(tk.Frame) for the unified single-window desktop shell and
AIPhotoEnhancerWindow(tk.Toplevel) for backward-compatible standalone tests/callers.
Preserves all enhancement modes, defaults (Natural Enhancement, 35%, provenance ON),
auto Before/After saved-output preview, zero duplicate inference, bounded LRU cache,
synchronized Fit/100% zoom & pan, Pause/Resume/Cancel, and thread-safe shutdown.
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
from typing import Callable, Optional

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
from framepick.gui.icons import get_icon
from framepick.gui.theme import (
    enable_dark_titlebar,
    get_theme_palette,
)
from framepick.gui.widgets import (
    LazyThumbLoader,
    RoundedProgressBar,
    ScrollableFrame,
    SegmentedControl,
    StudioButton,
    StudioCard,
    StudioSlider,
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
    """Load original input and actual saved enhanced output strictly read-only as RGB uint8."""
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


_BADGE_STYLES: dict[str, tuple[str, str]] = {
    "none": ("#1f2636", "#94a3b8"),
    "loading": ("#172554", "#93c5fd"),
    "saved": ("#143326", "#4ade80"),
    "temporary": ("#3a2e12", "#fbbf24"),
    "error": ("#451a1d", "#f87171"),
}


class EnhancerView(tk.Frame):
    """Embedded Obsidian Studio AI Photo Enhancer view matching reference 02-AI-Photo-Enhancer."""

    def __init__(
        self,
        master: tk.Misc,
        default_output_dir: Optional[Path] = None,
        *,
        probe_hardware: bool = True,
        embedded: bool = True,
        on_footer_update: Optional[Callable[[], None]] = None,
    ) -> None:
        p = get_theme_palette()
        super().__init__(master, bg=p["bg_root"], bd=0, highlightthickness=0)
        self._embedded = embedded
        self._on_footer_update = on_footer_update
        self._palette = p
        self._thumb_loader = LazyThumbLoader(self, max_entries=80)

        self._photo_paths: list[Path] = []
        self._completed_results: list[EnhancementResult] = []
        self._failed_results: list[EnhancementResult] = []
        self._failed_by_key: dict[str, EnhancementResult] = {}
        self._completed_by_key: dict[str, EnhancementResult] = {}
        self._completed_seen_keys: set[str] = set()
        self._active_filmstrip_idx: int = 0

        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._preview_worker: Optional[threading.Thread] = None
        self._saved_loader_worker: Optional[threading.Thread] = None
        self._probe_worker: Optional[threading.Thread] = None
        self._ui_queue: queue.Queue = queue.Queue()

        self._is_running: bool = False
        self._is_paused: bool = False
        self._run_started_mono: Optional[float] = None
        self._pause_started_mono: Optional[float] = None
        self._paused_total_sec: float = 0.0
        self._final_elapsed_sec: Optional[float] = None
        self._overall_fraction: float = 0.0

        self._preview_cache = PreviewPairCache(max_entries=6)
        self._preview_request_id: int = 0
        self._preview_mode: str = "none"
        self._active_preview_result: Optional[EnhancementResult] = None
        self._user_selected_completed: bool = False
        self._preview_placeholder_msg: str = "Select photographs and click Preview selected or Start Enhancement."
        self._preview_placeholder_is_error: bool = False

        self._preview_before_rgb: Optional[np.ndarray] = None
        self._preview_after_rgb: Optional[np.ndarray] = None
        self._preview_zoom_100: bool = False
        self._zoom_var = tk.StringVar(value="fit")
        self._pan_cx: float = 0.5
        self._pan_cy: float = 0.5
        self._drag_start: Optional[tuple[int, int, float, float]] = None
        self._tk_before: Optional[ImageTk.PhotoImage] = None
        self._tk_after: Optional[ImageTk.PhotoImage] = None
        self._film_cards: list[tk.Frame] = []
        self._film_photos: list[Optional[ImageTk.PhotoImage]] = []

        # User settings (preserve exact installed defaults!)
        self._output_var = tk.StringVar(value=str(default_output_dir or DEFAULT_OUTPUT_DIR))
        self._mode_var = tk.StringVar(value=MODE_NATURAL)
        self._mode_desc_var = tk.StringVar(value=str(MODE_SPECS[MODE_NATURAL]["description"]))
        self._strength_var = tk.IntVar(value=DEFAULT_BLEND_STRENGTH)
        self._strength_lbl_var = tk.StringVar(value=f"{DEFAULT_BLEND_STRENGTH}%")
        self._use_provenance_var = tk.BooleanVar(value=True)

        self._hw_var = tk.StringVar(value="Detecting...")
        self._model_lbl_var = tk.StringVar(value=str(MODE_SPECS[MODE_NATURAL]["model"]).replace("_", " "))
        self._target_dim_var = tk.StringVar(value="Auto (2x / 3840×2160 or 2160×3240)")
        self._status_var = tk.StringVar(value="Ready to enhance")
        self._count_right_var = tk.StringVar(value="0 of 0 photos")
        self._source_count_var = tk.StringVar(value="0 selected")
        self._film_name_var = tk.StringVar(value="No photo")
        self._film_pos_var = tk.StringVar(value="0 of 0")
        self._elapsed_var = tk.StringVar(value="00:00:00")
        self._remaining_var = tk.StringVar(value="--:--:--")
        self._progress_pct_var = tk.StringVar(value="0.0%")
        self._photos_count_var = tk.StringVar(value="0 / 0")
        self._completed_count_var = tk.StringVar(value="Completed (0)")
        self._completed_summary_var = tk.StringVar(value="0 enhanced")
        self._preview_badge_var = tk.StringVar(value="NO PREVIEW")
        self._preview_badge_style = "none"
        self._preview_info_var = tk.StringVar(value="")
        self._before_header_var = tk.StringVar(value="Before")
        self._after_header_var = tk.StringVar(value="After")

        self._is_destroyed = False
        self._poll_after_id: Optional[str] = None
        self._tick_after_id: Optional[str] = None

        self._theme_widgets: list = []
        self._build_ui()

        # Hidden synchronized Listbox preserved strictly for keyboard/selection & test compatibility
        self._completed_listbox = tk.Listbox(self, exportselection=False, height=1)
        self._completed_listbox.bind("<<ListboxSelect>>", self._on_completed_select)
        self._completed_listbox.bind("<Up>", lambda e: self._step_completed_selection(-1))
        self._completed_listbox.bind("<Down>", lambda e: self._step_completed_selection(1))

        self._set_badge("none", "NO PREVIEW")
        if probe_hardware:
            self._probe_hardware_async()
        else:
            self._hw_var.set("CPU / DirectML (deferred)")

        self._poll_after_id = self.after(100, self._poll_queue)
        self._tick_after_id = self.after(250, self._tick_timer)

    def _build_ui(self) -> None:
        p = self._palette
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        body = tk.Frame(self, bg=p["bg_root"])
        body.grid(row=0, column=0, sticky="nsew", padx=14, pady=(12, 8))
        body.columnconfigure(0, weight=17, minsize=460)
        body.columnconfigure(1, weight=11, minsize=420)
        body.rowconfigure(0, weight=1)
        self._body = body

        # ================= LEFT: Before / After + Filmstrip =================
        left_card = StudioCard(body)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left_card.columnconfigure(0, weight=1)
        left_card.rowconfigure(1, weight=1)
        self._left_card = left_card

        # Card header
        lh = tk.Frame(left_card, bg=p["bg_panel"])
        lh.grid(row=0, column=0, sticky="ew", padx=14, pady=(11, 8))
        lh.columnconfigure(2, weight=1)
        self._lh = lh

        self._ba_title = tk.Label(lh, text="Before / After", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 12, "bold"))
        self._ba_title.grid(row=0, column=0, sticky="w", padx=(0, 10))
        self._badge_lbl = tk.Label(lh, textvariable=self._preview_badge_var, font=("Segoe UI", 8, "bold"), padx=10, pady=2)
        self._badge_lbl.grid(row=0, column=1, sticky="w")

        self._zoom_icon_lbl = tk.Label(lh, bg=p["bg_panel"], image=get_icon("zoom", 16, p["fg_muted"], master=self))
        self._zoom_icon_lbl.grid(row=0, column=3, padx=(0, 8))
        self._zoom_seg = SegmentedControl(
            lh,
            [("Fit", "fit"), ("100%", "100")],
            self._zoom_var,
            command=self._on_zoom_seg,
            padx=12,
            pady=4,
        )
        self._zoom_seg.grid(row=0, column=4, sticky="e")

        # Side-by-side comparison viewport
        compare = tk.Frame(left_card, bg=p["bg_panel"])
        compare.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 10))
        compare.columnconfigure(0, weight=1, uniform="cmp")
        compare.columnconfigure(1, weight=1, uniform="cmp")
        compare.rowconfigure(0, weight=1)
        self._compare = compare

        self._before_canvas = tk.Canvas(compare, bg=p["canvas_bg"], highlightthickness=1, highlightbackground=p["border"], cursor="fleur")
        self._before_canvas.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self._after_canvas = tk.Canvas(compare, bg=p["canvas_bg"], highlightthickness=1, highlightbackground=p["border"], cursor="fleur")
        self._after_canvas.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

        for cv_w in (self._before_canvas, self._after_canvas):
            cv_w.bind("<ButtonPress-1>", self._on_pan_start)
            cv_w.bind("<B1-Motion>", self._on_pan_drag)
            cv_w.bind("<Configure>", lambda _e: self._render_preview())

        # Filmstrip row
        film_bar = tk.Frame(left_card, bg=p["bg_panel"])
        film_bar.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 12))
        film_bar.columnconfigure(0, weight=1)
        self._film_bar = film_bar

        self._film_canvas = tk.Canvas(film_bar, height=62, bg=p["bg_panel"], highlightthickness=0, bd=0)
        self._film_canvas.grid(row=0, column=0, sticky="ew")
        self._film_inner = tk.Frame(self._film_canvas, bg=p["bg_panel"])
        self._film_canvas.create_window((0, 0), window=self._film_inner, anchor="nw")
        self._film_inner.bind("<Configure>", lambda _e: self._film_canvas.configure(scrollregion=self._film_canvas.bbox("all")))

        film_meta = tk.Frame(film_bar, bg=p["bg_panel"])
        film_meta.grid(row=0, column=1, sticky="e", padx=(12, 0))
        self._film_meta = film_meta
        self._film_name_lbl = tk.Label(film_meta, textvariable=self._film_name_var, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 9, "bold"), anchor="w")
        self._film_name_lbl.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
        self._film_pos_lbl = tk.Label(film_meta, textvariable=self._film_pos_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._film_pos_lbl.grid(row=1, column=0, sticky="w", padx=(0, 8))
        self._prev_btn = StudioButton(film_meta, icon="chevron_left", icon_size=14, padx=7, pady=4, command=lambda: self._step_filmstrip(-1))
        self._prev_btn.grid(row=1, column=1, padx=(0, 4))
        self._next_btn = StudioButton(film_meta, icon="chevron_right", icon_size=14, padx=7, pady=4, command=lambda: self._step_filmstrip(1))
        self._next_btn.grid(row=1, column=2)

        # ================= RIGHT: Source Photos & Settings Inspector =================
        right_card = StudioCard(body)
        right_card.grid(row=0, column=1, sticky="nsew")
        right_card.columnconfigure(0, weight=1)
        right_card.rowconfigure(0, weight=1)
        self._right_card = right_card

        self._right_scroll = ScrollableFrame(right_card, bg_key="bg_panel")
        self._right_scroll.grid(row=0, column=0, sticky="nsew")
        rf = tk.Frame(self._right_scroll.inner, bg=p["bg_panel"])
        rf.pack(fill="both", expand=True, padx=14, pady=10)
        rf.columnconfigure(0, weight=1)
        self._rf = rf

        sh = tk.Frame(rf, bg=p["bg_panel"])
        sh.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._sh = sh
        self._src_title = tk.Label(sh, text="Source photos", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 11, "bold"))
        self._src_title.pack(side="left")
        self._src_cnt_lbl = tk.Label(sh, textvariable=self._source_count_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._src_cnt_lbl.pack(side="left", padx=(8, 0))
        self._clear_btn = StudioButton(sh, text="Clear", variant="link", font=("Segoe UI", 8), padx=2, pady=1, command=self._clear_photos)
        self._clear_btn.pack(side="right")

        src_btns = tk.Frame(rf, bg=p["bg_panel"])
        src_btns.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        src_btns.columnconfigure(0, weight=1, uniform="sb")
        src_btns.columnconfigure(1, weight=1, uniform="sb")
        self._src_btns = src_btns
        self._add_photos_btn = StudioButton(src_btns, text="Add photos", icon="image", icon_size=14, padx=6, pady=6, command=self._add_multiple_photos)
        self._add_photos_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self._add_folder_btn = StudioButton(src_btns, text="Add folder", icon="folder", icon_size=14, padx=6, pady=6, command=self._add_folder)
        self._add_folder_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self._sep1 = tk.Frame(rf, height=1, bg=p["border"])
        self._sep1.grid(row=2, column=0, sticky="ew", pady=(0, 8))

        self._set_title = tk.Label(rf, text="Enhancement settings", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 11, "bold"))
        self._set_title.grid(row=3, column=0, sticky="w", pady=(0, 6))

        self._mode_lbl = tk.Label(rf, text="Mode", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._mode_lbl.grid(row=4, column=0, sticky="w", pady=(0, 2))
        self._mode_cb = ttk.Combobox(rf, textvariable=self._mode_var, values=list(ENHANCEMENT_MODES), state="readonly")
        self._mode_cb.grid(row=5, column=0, sticky="ew", pady=(0, 8))
        self._mode_cb.bind("<<ComboboxSelected>>", self._on_mode_change)

        st_row = tk.Frame(rf, bg=p["bg_panel"])
        st_row.grid(row=6, column=0, sticky="ew", pady=(0, 4))
        self._st_row = st_row
        self._st_lbl = tk.Label(st_row, text="Strength", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._st_lbl.pack(side="left")
        self._st_val_lbl = tk.Label(st_row, textvariable=self._strength_lbl_var, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 9, "bold"))
        self._st_val_lbl.pack(side="right")

        self._strength_scale = StudioSlider(
            rf,
            variable=self._strength_var,
            from_=0,
            to=100,
            command=self._on_strength_change,
            height=24,
        )
        self._strength_scale.grid(row=7, column=0, sticky="ew", pady=(0, 6))

        # Plain-English provenance checkbox
        prov_row = tk.Frame(rf, bg=p["bg_panel"])
        prov_row.grid(row=8, column=0, sticky="ew", pady=(0, 8))
        self._prov_row = prov_row
        self._prov_cb = ttk.Checkbutton(
            prov_row,
            text="Use original video when available",
            variable=self._use_provenance_var,
        )
        self._prov_cb.pack(anchor="w")
        self._prov_sub = tk.Label(
            prov_row,
            text="Match the source frame using CSV.",
            bg=p["bg_panel"],
            fg=p["fg_dim"],
            font=("Segoe UI", 8),
            wraplength=340,
            justify="left",
        )
        self._prov_sub.pack(anchor="w", padx=(22, 0))

        self._preview_btn = StudioButton(rf, text="Preview selected", icon="eye", icon_size=15, pady=6, command=self._run_preview)
        self._preview_btn.grid(row=9, column=0, sticky="ew", pady=(0, 8))

        self._sep2 = tk.Frame(rf, height=1, bg=p["border"])
        self._sep2.grid(row=10, column=0, sticky="ew", pady=(0, 8))

        self._out_lbl = tk.Label(rf, text="Output folder", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._out_lbl.grid(row=11, column=0, sticky="w", pady=(0, 2))
        out_row = tk.Frame(rf, bg=p["bg_panel"])
        out_row.grid(row=12, column=0, sticky="ew", pady=(0, 8))
        out_row.columnconfigure(0, weight=1)
        self._out_row = out_row
        self._out_entry = ttk.Entry(out_row, textvariable=self._output_var)
        self._out_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self._browse_out_btn = StudioButton(out_row, icon="folder", icon_size=14, padx=8, pady=5, command=self._choose_output_dir)
        self._browse_out_btn.grid(row=0, column=1)

        # Metadata rows (Model / GPU / Output)
        self._meta_frame = tk.Frame(rf, bg=p["bg_panel"])
        self._meta_frame.grid(row=13, column=0, sticky="ew")
        self._meta_frame.columnconfigure(1, weight=1)
        self._meta_labels: list[tuple[tk.Label, tk.Label]] = []
        for idx, (lbl_txt, var) in enumerate((
            ("Model", self._model_lbl_var),
            ("GPU", self._hw_var),
            ("Output", self._target_dim_var),
        )):
            l1 = tk.Label(self._meta_frame, text=lbl_txt, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9), anchor="w")
            l1.grid(row=idx, column=0, sticky="w", pady=2, padx=(0, 10))
            l2 = tk.Label(self._meta_frame, textvariable=var, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 8), anchor="e", wraplength=270, justify="right")
            l2.grid(row=idx, column=1, sticky="e", pady=2)
            self._meta_labels.append((l1, l2))

        self._info_lbl = tk.Label(rf, textvariable=self._preview_info_var, bg=p["bg_panel"], fg=p["fg_dim"], font=("Segoe UI", 8), wraplength=340, justify="left", anchor="w")
        self._info_lbl.grid(row=14, column=0, sticky="ew", pady=(10, 0))

        # ================= BOTTOM PROGRESS CARD =================
        prog_card = StudioCard(self)
        prog_card.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 6))
        prog_card.columnconfigure(0, weight=1)
        self._prog_card = prog_card

        pr_top = tk.Frame(prog_card, bg=p["bg_panel"])
        pr_top.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 6))
        self._pr_top = pr_top
        self._status_lbl = tk.Label(pr_top, textvariable=self._status_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._status_lbl.pack(side="left")
        self._count_lbl = tk.Label(pr_top, textvariable=self._count_right_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._count_lbl.pack(side="right")

        self._progress_bar = RoundedProgressBar(prog_card, height=8)
        self._progress_bar.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 12))

        # Standalone footer (when used via AIPhotoEnhancerWindow Toplevel wrapper)
        if not self._embedded:
            ft = tk.Frame(self, bg=p["bg_header"], highlightbackground=p["border"], highlightthickness=1)
            ft.grid(row=2, column=0, sticky="ew")
            self._ft = ft
            self._open_out_btn_local = StudioButton(ft, text="Open enhanced folder", icon="folder", command=self._open_enhanced_folder)
            self._open_out_btn_local.pack(side="right", padx=(6, 8), pady=8)
            self._start_btn_local = StudioButton(ft, text="Start Enhancement", variant="primary", icon="play", command=self._start)
            self._start_btn_local.pack(side="right", padx=(6, 6), pady=8)
            self._pause_btn_local = StudioButton(ft, text="Pause", icon="pause", state="disabled", command=self._toggle_pause)
            self._pause_btn_local.pack(side="right", padx=(6, 0), pady=8)
            self._cancel_btn_local = StudioButton(ft, text="Cancel", variant="danger", state="disabled", command=self._cancel)
            self._cancel_btn_local.pack(side="right", padx=(6, 0), pady=8)

        # Compatibility attribute for tests expecting ttk-style controls
        self._preview_btn_enabled = True
        self._start_btn_enabled = True
        self._pause_btn_enabled = False
        self._cancel_btn_enabled = False

        # Keyboard shortcuts on canvas / filmstrip
        self.bind_all("<Left>", self._on_arrow_key, add="+")
        self.bind_all("<Right>", self._on_arrow_key, add="+")

    def _on_arrow_key(self, event: tk.Event) -> None:
        if not self.winfo_ismapped():
            return
        w = self.focus_get()
        if isinstance(w, (ttk.Entry, tk.Entry)):
            return
        if event.keysym == "Left":
            self._step_filmstrip(-1)
        elif event.keysym == "Right":
            self._step_filmstrip(1)

    def _notify_footer(self) -> None:
        if not self._embedded:
            try:
                self._start_btn_local.configure_btn(state="normal" if self._start_btn_enabled else "disabled")
                self._pause_btn_local.configure_btn(
                    state="normal" if self._pause_btn_enabled else "disabled",
                    text="Resume" if self._is_paused else "Pause",
                )
                self._cancel_btn_local.configure_btn(state="normal" if self._cancel_btn_enabled else "disabled")
            except Exception:
                pass
        if self._on_footer_update is not None:
            self._on_footer_update()

    def build_footer_buttons(self, container: tk.Frame) -> None:
        """Populate main window's persistent footer bar when Enhancer tab is active."""
        btn_open = StudioButton(container, text="Open enhanced folder", icon="folder", pady=7, padx=14, command=self._open_enhanced_folder)
        btn_open.pack(side="left", padx=(0, 8))
        if self._is_running:
            btn_cancel = StudioButton(container, text="Cancel", variant="danger", pady=7, padx=14, command=self._cancel)
            btn_cancel.pack(side="left", padx=(0, 8))
            btn_pause = StudioButton(
                container,
                text="Resume" if self._is_paused else "Pause",
                variant="primary",
                icon="play" if self._is_paused else "pause",
                pady=7,
                padx=18,
                command=self._toggle_pause,
            )
            btn_pause.pack(side="left")
        else:
            btn_start = StudioButton(
                container,
                text="Start Enhancement",
                variant="primary",
                icon="play",
                pady=7,
                padx=18,
                state="normal" if self._start_btn_enabled else "disabled",
                command=self._start,
            )
            btn_start.pack(side="left")

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        pal = p or get_theme_palette()
        self._palette = pal
        self.configure(bg=pal["bg_root"])
        self._body.configure(bg=pal["bg_root"])
        for card in (self._left_card, self._right_card, self._prog_card):
            card.apply_theme(pal)
        for frm in (self._lh, self._compare, self._film_bar, self._film_canvas, self._film_inner, self._film_meta, self._rf, self._sh, self._src_btns, self._st_row, self._prov_row, self._out_row, self._meta_frame, self._pr_top):
            frm.configure(bg=pal["bg_panel"])
        for sep in (self._sep1, self._sep2):
            sep.configure(bg=pal["border"])
        for lbl in (self._ba_title, self._film_name_lbl, self._src_title, self._set_title, self._st_val_lbl):
            lbl.configure(bg=pal["bg_panel"], fg=pal["fg_text"])
        for lbl in (self._film_pos_lbl, self._src_cnt_lbl, self._mode_lbl, self._st_lbl, self._out_lbl, self._status_lbl, self._count_lbl):
            lbl.configure(bg=pal["bg_panel"], fg=pal["fg_muted"])
        self._prov_sub.configure(bg=pal["bg_panel"], fg=pal["fg_dim"])
        self._info_lbl.configure(bg=pal["bg_panel"], fg=pal["fg_dim"])
        for l1, l2 in self._meta_labels:
            l1.configure(bg=pal["bg_panel"], fg=pal["fg_muted"])
            l2.configure(bg=pal["bg_panel"], fg=pal["fg_text"])
        self._zoom_icon_lbl.configure(bg=pal["bg_panel"], image=get_icon("zoom", 16, pal["fg_muted"], master=self))
        self._right_scroll.apply_theme(pal)
        self._strength_scale.apply_theme(pal)
        for btn in (self._prev_btn, self._next_btn, self._clear_btn, self._add_photos_btn, self._add_folder_btn, self._preview_btn, self._browse_out_btn):
            btn.apply_theme(pal)
        self._zoom_seg.apply_theme(pal)
        self._progress_bar.apply_theme(pal)
        self._before_canvas.configure(bg=pal["canvas_bg"], highlightbackground=pal["border"])
        self._after_canvas.configure(bg=pal["canvas_bg"], highlightbackground=pal["border"])
        self._set_badge(self._preview_badge_style, self._preview_badge_var.get())
        self._rebuild_filmstrip()
        self._render_preview()

    def _set_badge(self, style_key: str, text: str) -> None:
        self._preview_badge_style = style_key
        bg, fg = _BADGE_STYLES.get(style_key, _BADGE_STYLES["none"])
        self._preview_badge_var.set(text)
        try:
            self._badge_lbl.configure(bg=bg, fg=fg)
        except Exception:
            pass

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
        self._before_header_var.set("Before")
        self._after_header_var.set("After")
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
            fill=self._palette["danger"] if is_error else self._palette["fg_muted"],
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
                    self._ui_queue.put(("hw", f"{label}  ({ready_cnt}/2 models)"))
            except Exception as exc:
                if not self._is_destroyed:
                    self._ui_queue.put(("hw", f"Check failed: {exc}"))
            finally:
                eng.close()

        self._probe_worker = threading.Thread(target=_probe, daemon=True)
        self._probe_worker.start()

    def _on_mode_change(self, _event=None) -> None:
        spec = MODE_SPECS.get(self._mode_var.get(), MODE_SPECS[MODE_NATURAL])
        self._mode_desc_var.set(str(spec["description"]))
        self._model_lbl_var.set(str(spec["model"]).replace("_", " "))

    def _on_strength_change(self, _val=None) -> None:
        val = int(round(float(self._strength_var.get())))
        self._strength_var.set(val)
        self._strength_lbl_var.set(f"{val}%")

    def _photo_key(self, path: Path) -> str:
        try:
            return str(path.resolve()).lower()
        except Exception:
            return str(path).lower()

    def _append_photos(self, paths: list[Path]) -> None:
        existing = {self._photo_key(p) for p in self._photo_paths}
        added = 0
        for p in paths:
            k = self._photo_key(p)
            if k not in existing:
                existing.add(k)
                self._photo_paths.append(p)
                added += 1
        if added:
            self._source_count_var.set(f"{len(self._photo_paths)} selected")
            self._count_right_var.set(f"0 of {len(self._photo_paths)} photos")
            self._photos_count_var.set(f"0 / {len(self._photo_paths)}")
            self._status_var.set(f"Added {added} photograph(s). Ready to enhance.")
            if self._active_filmstrip_idx >= len(self._photo_paths):
                self._active_filmstrip_idx = 0
            self._rebuild_filmstrip()
            self._update_filmstrip_meta()

    def _add_single_photo(self) -> None:
        f = filedialog.askopenfilename(
            parent=self.winfo_toplevel(),
            title="Select Photograph",
            filetypes=[("Photographs", "*.jpg *.jpeg *.png *.webp *.tif *.tiff"), ("All files", "*.*")],
        )
        if f:
            self._append_photos(discover_photos([f]))

    def _add_multiple_photos(self) -> None:
        fs = filedialog.askopenfilenames(
            parent=self.winfo_toplevel(),
            title="Select Photographs (Single or Multiple)",
            filetypes=[("Photographs", "*.jpg *.jpeg *.png *.webp *.tif *.tiff"), ("All files", "*.*")],
        )
        if fs:
            self._append_photos(discover_photos(list(fs)))

    def _add_folder(self) -> None:
        d = filedialog.askdirectory(parent=self.winfo_toplevel(), title="Select Folder Containing Photographs")
        if d:
            self._append_photos(discover_photos([d]))

    def _clear_photos(self) -> None:
        if self._is_running:
            return
        self._photo_paths.clear()
        self._active_filmstrip_idx = 0
        self._preview_request_id += 1
        self._reset_completed_list()
        self._source_count_var.set("0 selected")
        self._count_right_var.set("0 of 0 photos")
        self._photos_count_var.set("0 / 0")
        self._status_var.set("Ready to enhance")
        self._progress_bar.set_value(0.0)
        self._progress_pct_var.set("0.0%")
        self._elapsed_var.set("00:00:00")
        self._remaining_var.set("--:--:--")
        self._preview_cache.clear()
        self._clear_preview_display("Select photographs and click Preview selected or Start Enhancement.")
        self._rebuild_filmstrip()
        self._update_filmstrip_meta()

    def _choose_output_dir(self) -> None:
        d = filedialog.askdirectory(parent=self.winfo_toplevel(), title="Select Output Folder")
        if d:
            self._output_var.set(d)

    def _build_config(self) -> EnhancementConfig:
        return EnhancementConfig(
            mode=self._mode_var.get(),
            strength_percent=max(0, min(100, int(self._strength_var.get()))),
            output_dir=Path(self._output_var.get().strip() or str(DEFAULT_OUTPUT_DIR)),
            use_source_provenance=bool(self._use_provenance_var.get()),
        )

    def _update_completed_summary(self) -> None:
        ok = len(self._completed_results)
        fail = len(self._failed_results)
        if fail > 0:
            self._completed_summary_var.set(f"{ok} enhanced • {fail} failed")
        else:
            self._completed_summary_var.set(f"{ok} enhanced")

    def _reset_completed_list(self) -> None:
        self._completed_results.clear()
        self._failed_results.clear()
        self._failed_by_key.clear()
        self._completed_by_key.clear()
        self._completed_seen_keys.clear()
        self._user_selected_completed = False
        self._completed_listbox.delete(0, "end")
        self._completed_count_var.set("Completed (0)")
        self._update_completed_summary()

    def _append_completed_item(self, res: EnhancementResult) -> int:
        key = self._photo_key(res.input_path)
        self._completed_by_key[key] = res
        if key in self._completed_seen_keys:
            for i, existing in enumerate(self._completed_results):
                if self._photo_key(existing.input_path) == key:
                    self._completed_results[i] = res
                    return i
        self._completed_seen_keys.add(key)
        self._completed_results.append(res)
        idx = len(self._completed_results) - 1
        self._completed_listbox.insert("end", res.input_path.name)
        self._completed_count_var.set(f"Completed ({len(self._completed_results)})")
        self._rebuild_filmstrip()
        return idx

    def _rebuild_filmstrip(self) -> None:
        p = self._palette
        for child in self._film_inner.winfo_children():
            child.destroy()
        self._film_cards.clear()
        self._film_photos.clear()

        for i, photo_path in enumerate(self._photo_paths):
            k = self._photo_key(photo_path)
            is_active = i == self._active_filmstrip_idx
            is_failed = k in self._failed_by_key
            is_done = k in self._completed_by_key
            bd = p["accent_bright"] if is_active else (p["danger"] if is_failed else p["border"])
            card = tk.Frame(self._film_inner, bg=bd, padx=2 if is_active else 1, pady=2 if is_active else 1, cursor="hand2")
            card.pack(side="left", padx=(0, 8))
            lbl = tk.Label(card, bg=p["bg_tile"], bd=0, highlightthickness=0, cursor="hand2")
            lbl.pack()

            def _apply_thumb(ph: ImageTk.PhotoImage, target_lbl=lbl) -> None:
                try:
                    if target_lbl.winfo_exists():
                        target_lbl.configure(image=ph)
                        target_lbl._img_ref = ph  # type: ignore[attr-defined]
                except Exception:
                    pass

            thumb = self._thumb_loader.request(photo_path, 96, 54, _apply_thumb, is_video=False, radius=5)
            lbl.configure(image=thumb)
            self._film_photos.append(thumb)

            if is_failed:
                badge = tk.Label(card, text="!", bg=p["danger"], fg="#ffffff", font=("Segoe UI", 7, "bold"), padx=3)
                badge.place(relx=1.0, rely=0.0, anchor="ne", x=-2, y=2)
            elif is_done:
                badge = tk.Label(card, text="✓", bg="#16a34a", fg="#ffffff", font=("Segoe UI", 7, "bold"), padx=2)
                badge.place(relx=1.0, rely=0.0, anchor="ne", x=-2, y=2)

            lbl.bind("<ButtonRelease-1>", lambda _e, idx=i: self._select_filmstrip_index(idx))
            card.bind("<ButtonRelease-1>", lambda _e, idx=i: self._select_filmstrip_index(idx))
            self._film_cards.append(card)

    def _update_filmstrip_meta(self) -> None:
        if not self._photo_paths:
            self._film_name_var.set("No photo")
            self._film_pos_var.set("0 of 0")
            return
        idx = max(0, min(len(self._photo_paths) - 1, self._active_filmstrip_idx))
        self._active_filmstrip_idx = idx
        self._film_name_var.set(self._photo_paths[idx].name)
        self._film_pos_var.set(f"{idx + 1} of {len(self._photo_paths)}")

    def _step_filmstrip(self, delta: int) -> None:
        if not self._photo_paths:
            return
        nxt = max(0, min(len(self._photo_paths) - 1, self._active_filmstrip_idx + delta))
        if nxt != self._active_filmstrip_idx:
            self._select_filmstrip_index(nxt)

    def _select_filmstrip_index(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._photo_paths):
            return
        self._active_filmstrip_idx = idx
        self._rebuild_filmstrip()
        self._update_filmstrip_meta()
        p = self._photo_paths[idx]
        k = self._photo_key(p)
        if k in self._completed_by_key:
            res = self._completed_by_key[k]
            for ci, cr in enumerate(self._completed_results):
                if self._photo_key(cr.input_path) == k:
                    self._completed_listbox.selection_clear(0, "end")
                    self._completed_listbox.selection_set(ci)
                    self._completed_listbox.see(ci)
                    break
            self._user_selected_completed = True
            self._show_saved_result(res)
        elif k in self._failed_by_key:
            fres = self._failed_by_key[k]
            self._clear_preview_display(
                f"Enhancement failed for {p.name}: {fres.error or 'Unknown error'}",
                badge_style="error",
                badge_text="FAILED",
                is_error=True,
            )

    def _selected_preview_photo(self) -> Optional[Path]:
        if not self._photo_paths:
            return None
        return self._photo_paths[max(0, min(len(self._photo_paths) - 1, self._active_filmstrip_idx))]

    def _select_and_show_completed(self, index: int, *, user_initiated: bool) -> None:
        if index < 0 or index >= len(self._completed_results):
            return
        if user_initiated:
            self._user_selected_completed = True
        self._completed_listbox.selection_clear(0, "end")
        self._completed_listbox.selection_set(index)
        self._completed_listbox.see(index)
        res = self._completed_results[index]
        k = self._photo_key(res.input_path)
        for fi, fp in enumerate(self._photo_paths):
            if self._photo_key(fp) == k:
                self._active_filmstrip_idx = fi
                self._rebuild_filmstrip()
                self._update_filmstrip_meta()
                break
        self._show_saved_result(res)

    def _on_completed_select(self, _event=None) -> None:
        sel = self._completed_listbox.curselection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self._completed_results):
            self._user_selected_completed = True
            self._show_saved_result(self._completed_results[idx])

    def _step_completed_selection(self, delta: int) -> str:
        n = len(self._completed_results)
        if n == 0:
            return "break"
        sel = self._completed_listbox.curselection()
        cur = int(sel[0]) if sel else 0
        nxt = max(0, min(n - 1, cur + delta))
        if nxt != cur or not sel:
            self._select_and_show_completed(nxt, user_initiated=True)
        return "break"

    def _apply_saved_preview_pair(
        self,
        res: EnhancementResult,
        before_rgb: np.ndarray,
        after_rgb: np.ndarray,
        *,
        from_cache: bool,
    ) -> None:
        self._preview_before_rgb = before_rgb
        self._preview_after_rgb = after_rgb
        self._active_preview_result = res
        self._preview_mode = "saved"
        self._preview_placeholder_msg = ""
        self._preview_placeholder_is_error = False
        self._pan_cx, self._pan_cy = 0.5, 0.5
        self._set_badge("saved", "SAVED OUTPUT")
        self._before_header_var.set("Before")
        self._after_header_var.set("After")
        cache_tag = " [Cached]" if from_cache else ""
        self._preview_info_var.set(
            f"[SAVED{cache_tag}] {res.input_path.name}  •  {res.model_used} ({res.acceleration})  •  "
            f"Strength {res.strength_percent}%  •  {res.output_dimensions[0]}×{res.output_dimensions[1]}"
        )
        self._target_dim_var.set(f"{res.output_dimensions[0]} × {res.output_dimensions[1]}")
        self._render_preview()

    def _display_saved_result(self, res: EnhancementResult) -> None:
        self._show_saved_result(res)

    def _show_saved_result(self, res: EnhancementResult) -> None:
        self._preview_request_id += 1
        req_id = self._preview_request_id

        inp_path = Path(res.input_path)
        out_path = Path(res.output_path) if res.output_path else None
        if not res.ok or out_path is None:
            self._clear_preview_display(
                f"Saved enhanced output unavailable for {inp_path.name}: {res.error or 'Unknown error'}",
                badge_style="error",
                badge_text="PREVIEW UNAVAILABLE",
                is_error=True,
            )
            return
        if not out_path.is_file():
            self._clear_preview_display(
                f"Saved enhanced output file is missing:\n{out_path}",
                badge_style="error",
                badge_text="PREVIEW UNAVAILABLE",
                is_error=True,
            )
            return

        cached = self._preview_cache.get(inp_path, out_path)
        if cached is not None:
            self._apply_saved_preview_pair(res, cached[0], cached[1], from_cache=True)
            return

        if not inp_path.is_file():
            self._clear_preview_display(
                f"Original input file is missing:\n{inp_path}",
                badge_style="error",
                badge_text="PREVIEW UNAVAILABLE",
                is_error=True,
            )
            return

        self._preview_before_rgb = None
        self._preview_after_rgb = None
        self._tk_before = None
        self._tk_after = None
        self._active_preview_result = res
        self._preview_mode = "loading"
        self._preview_placeholder_msg = f"Loading saved comparison for {inp_path.name}..."
        self._preview_placeholder_is_error = False
        self._set_badge("loading", "LOADING SAVED...")
        self._draw_placeholder(self._before_canvas, self._preview_placeholder_msg)
        self._draw_placeholder(self._after_canvas, self._preview_placeholder_msg)

        def _load() -> None:
            try:
                before_rgb, after_rgb = load_saved_preview_pair(inp_path, out_path)
                self._preview_cache.put(inp_path, out_path, before_rgb, after_rgb)
                if not self._is_destroyed:
                    self._ui_queue.put(("saved_preview_ready", (req_id, res, before_rgb, after_rgb)))
            except Exception as exc:
                if not self._is_destroyed:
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
                parent=self.winfo_toplevel(),
            )
            return
        target = self._selected_preview_photo()
        if target is None:
            messagebox.showwarning("No Photo Selected", "Select at least one photograph first.", parent=self.winfo_toplevel())
            return

        self._preview_request_id += 1
        req_id = self._preview_request_id
        cfg = self._build_config()
        self._preview_btn.configure_btn(state="disabled")
        self._set_badge("loading", "GENERATING TEMP...")
        self._preview_info_var.set(f"Generating temporary (unsaved) preview for {target.name}...")

        def _job() -> None:
            eng = PhotoEnhancerEngine(cfg)
            try:
                before_bgr, after_bgr, res = eng.enhance_single_in_memory(target, photo_index=1, total_photos=1)
                before_rgb = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2RGB)
                after_rgb = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2RGB)
                if not self._is_destroyed:
                    self._ui_queue.put(("preview_done", (req_id, before_rgb, after_rgb, res)))
            except Exception as exc:
                if not self._is_destroyed:
                    self._ui_queue.put(("preview_err", (req_id, str(exc))))
            finally:
                eng.close()

        self._preview_worker = threading.Thread(target=_job, daemon=True)
        self._preview_worker.start()

    def _on_zoom_seg(self, val: str) -> None:
        self._preview_zoom_100 = (val == "100")
        self._render_preview()

    def _toggle_zoom(self) -> None:
        self._preview_zoom_100 = not self._preview_zoom_100
        self._zoom_var.set("100" if self._preview_zoom_100 else "fit")
        self._render_preview()

    def _on_pan_start(self, event: tk.Event) -> None:
        if not self._preview_zoom_100:
            return
        self._drag_start = (event.x, event.y, self._pan_cx, self._pan_cy)

    def _on_pan_drag(self, event: tk.Event) -> None:
        if not self._preview_zoom_100 or not self._drag_start or self._preview_before_rgb is None:
            return
        sx, sy, ox, oy = self._drag_start
        h, w = self._preview_before_rgb.shape[:2]
        dx = (event.x - sx) / max(1.0, float(w))
        dy = (event.y - sy) / max(1.0, float(h))
        self._pan_cx = float(np.clip(ox - dx, 0.0, 1.0))
        self._pan_cy = float(np.clip(oy - dy, 0.0, 1.0))
        self._render_preview()

    def _render_single_canvas(self, canvas: tk.Canvas, rgb: np.ndarray, badge_label: str) -> ImageTk.PhotoImage:
        cw = max(80, canvas.winfo_width())
        ch = max(80, canvas.winfo_height())
        ih, iw = rgb.shape[:2]
        if self._preview_zoom_100:
            cx = int(round(self._pan_cx * iw))
            cy = int(round(self._pan_cy * ih))
            x1 = max(0, min(iw - cw, cx - cw // 2)) if iw > cw else 0
            y1 = max(0, min(ih - ch, cy - ch // 2)) if ih > ch else 0
            x2 = min(iw, x1 + cw)
            y2 = min(ih, y1 + ch)
            crop = rgb[y1:y2, x1:x2]
            pil_img = Image.fromarray(crop)
        else:
            scale = min(cw / max(1.0, float(iw)), ch / max(1.0, float(ih)))
            dw = max(1, int(round(iw * scale)))
            dh = max(1, int(round(ih * scale)))
            pil_img = Image.fromarray(rgb).resize((dw, dh), Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil_img, master=canvas)
        canvas.delete("all")
        canvas.create_image(cw // 2, ch // 2, image=tk_img, anchor="center")
        # Draw subtle dark overlay pill ("Before" / "After")
        canvas.create_rectangle(10, 10, 68, 32, fill="#0b0d12", outline="#2d3648", width=1)
        canvas.create_text(39, 21, text=badge_label, fill="#f1f5f9", font=("Segoe UI", 8, "bold"))
        return tk_img

    def _render_preview(self) -> None:
        if self._preview_before_rgb is None or self._preview_after_rgb is None:
            if self._preview_placeholder_msg:
                self._draw_placeholder(self._before_canvas, self._preview_placeholder_msg, is_error=self._preview_placeholder_is_error)
                self._draw_placeholder(self._after_canvas, self._preview_placeholder_msg, is_error=self._preview_placeholder_is_error)
            return
        self._tk_before = self._render_single_canvas(self._before_canvas, self._preview_before_rgb, "Before")
        self._tk_after = self._render_single_canvas(self._after_canvas, self._preview_after_rgb, "After")

    def _start(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        if self._preview_worker and self._preview_worker.is_alive():
            messagebox.showinfo("Busy", "Wait for the current preview to finish first.", parent=self.winfo_toplevel())
            return
        if not self._photo_paths:
            messagebox.showwarning("No Photographs", "Add at least one photograph or folder first.", parent=self.winfo_toplevel())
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
        self._rebuild_filmstrip()
        self._clear_preview_display(
            "Enhancing photograph(s) — saved Before/After will appear automatically.",
            badge_style="loading",
            badge_text="ENHANCING...",
            is_error=False,
        )

        self._progress_bar.set_value(0.0)
        self._progress_pct_var.set("0.0%")
        self._count_right_var.set(f"0 of {len(photos)} photos")
        self._elapsed_var.set("00:00:00")
        self._remaining_var.set("--:--:--")
        self._photos_count_var.set(f"0 / {len(photos)}")
        self._start_btn_enabled = False
        self._preview_btn_enabled = False
        self._pause_btn_enabled = True
        self._cancel_btn_enabled = True
        self._preview_btn.configure_btn(state="disabled")
        self._notify_footer()

        def _worker_fn() -> None:
            eng = PhotoEnhancerEngine(
                config=cfg,
                pause_event=self._pause_event,
                cancel_event=self._cancel_event,
                progress_callback=lambda upd: None if self._is_destroyed else self._ui_queue.put(("progress", upd)),
            )
            try:
                results = eng.enhance_batch(
                    photos,
                    on_photo_complete=lambda r: None if self._is_destroyed else self._ui_queue.put(("photo_done", r)),
                )
                if not self._is_destroyed:
                    self._ui_queue.put(("finished", results))
            except Exception as exc:
                if not self._is_destroyed:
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
            self._status_var.set("Resumed enhancement...")
        else:
            self._pause_started_mono = time.monotonic()
            self._is_paused = True
            self._pause_event.set()
            self._status_var.set("Paused — Click Resume to continue or Cancel to stop.")
        self._refresh_timer()
        self._notify_footer()

    def _cancel(self) -> None:
        if self._is_paused and self._pause_started_mono is not None:
            self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_mono)
            self._pause_started_mono = None
            self._is_paused = False
        self._cancel_event.set()
        self._pause_event.clear()
        self._status_var.set("Cancelling after current photograph...")
        self._notify_footer()

    def _active_elapsed_sec(self) -> float:
        if self._final_elapsed_sec is not None:
            return self._final_elapsed_sec
        if self._run_started_mono is None:
            return 0.0
        now_m = (
            self._pause_started_mono
            if (self._is_paused and self._pause_started_mono is not None)
            else time.monotonic()
        )
        return max(0.0, (now_m - self._run_started_mono) - self._paused_total_sec)

    def _refresh_timer(self) -> None:
        if self._run_started_mono is None:
            return
        active = self._active_elapsed_sec()
        self._elapsed_var.set(_fmt_hms(active))
        frac = max(0.0, min(1.0, self._overall_fraction))
        if not self._is_running and frac >= 1.0:
            self._remaining_var.set("00:00:00")
        elif frac >= 0.03 and active >= 2.0:
            self._remaining_var.set(_fmt_hms((active / frac) * (1.0 - frac)))
        else:
            self._remaining_var.set("--:--:--")

    def _tick_timer(self) -> None:
        if self._is_destroyed:
            return
        if self._is_running:
            self._refresh_timer()
        if not self._is_destroyed and self.winfo_exists():
            if self._tick_after_id is not None:
                try:
                    self.after_cancel(self._tick_after_id)
                except Exception:
                    pass
            self._tick_after_id = self.after(250, self._tick_timer)

    def _handle_saved_preview_ready(self, req_id: int, res: EnhancementResult, before_rgb: np.ndarray, after_rgb: np.ndarray) -> None:
        if req_id != self._preview_request_id:
            return
        self._apply_saved_preview_pair(res, before_rgb, after_rgb, from_cache=False)

    def _handle_saved_preview_err(self, req_id: int, res: EnhancementResult, err: str) -> None:
        if req_id != self._preview_request_id:
            return
        self._clear_preview_display(
            f"Unable to load saved comparison for {res.input_path.name}:\n{err}",
            badge_style="error",
            badge_text="PREVIEW UNAVAILABLE",
            is_error=True,
        )

    def _handle_preview_done(self, req_id: int, before_rgb: np.ndarray, after_rgb: np.ndarray, res: EnhancementResult) -> None:
        self._preview_btn.configure_btn(state="normal")
        if req_id != self._preview_request_id:
            return
        self._preview_before_rgb = before_rgb
        self._preview_after_rgb = after_rgb
        self._active_preview_result = res
        self._preview_mode = "temporary"
        self._preview_placeholder_msg = ""
        self._preview_placeholder_is_error = False
        self._pan_cx, self._pan_cy = 0.5, 0.5
        self._set_badge("temporary", "TEMPORARY PREVIEW (Not Saved)")
        self._preview_info_var.set(
            f"[TEMP — NOT SAVED] {res.input_path.name}  •  {res.model_used} ({res.acceleration})  •  "
            f"Strength {res.strength_percent}%  •  {res.elapsed_sec:.2f}s"
        )
        self._target_dim_var.set(f"{res.output_dimensions[0]} × {res.output_dimensions[1]}")
        self._render_preview()

    def _handle_preview_err(self, req_id: int, err: str) -> None:
        self._preview_btn.configure_btn(state="normal")
        if req_id != self._preview_request_id:
            return
        self._clear_preview_display(
            f"Preview failed: {err}",
            badge_style="error",
            badge_text="PREVIEW UNAVAILABLE",
            is_error=True,
        )

    def _register_result(self, res: EnhancementResult, *, auto_display_first: bool = True) -> None:
        key = self._photo_key(res.input_path)
        if res.ok and res.output_path is not None:
            self._failed_by_key.pop(key, None)
            idx = self._append_completed_item(res)
            self._update_completed_summary()
            if auto_display_first and idx == 0 and not self._user_selected_completed:
                self._select_and_show_completed(0, user_initiated=False)
        else:
            self._failed_results.append(res)
            self._failed_by_key[key] = res
            self._update_completed_summary()
            self._rebuild_filmstrip()

    def _handle_photo_done(self, res: EnhancementResult) -> None:
        self._register_result(res, auto_display_first=True)

    def _poll_queue(self) -> None:
        if self._is_destroyed:
            return
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "hw":
                    self._hw_var.set(str(payload))
                elif kind == "progress":
                    upd: EnhancementProgress = payload
                    self._overall_fraction = float(upd.overall_fraction)
                    self._progress_bar.set_value(self._overall_fraction)
                    self._progress_pct_var.set(f"{upd.overall_fraction * 100:.1f}%")
                    self._photos_count_var.set(f"{upd.photo_index} / {upd.total_photos}")
                    self._count_right_var.set(f"{upd.photo_index} of {upd.total_photos} photos")
                    self._status_var.set(upd.message)
                    self._refresh_timer()
                elif kind == "photo_done":
                    self._handle_photo_done(payload)
                elif kind == "saved_preview_ready":
                    self._handle_saved_preview_ready(*payload)
                elif kind == "saved_preview_err":
                    self._handle_saved_preview_err(*payload)
                elif kind == "preview_done":
                    self._handle_preview_done(*payload)
                elif kind == "preview_err":
                    self._handle_preview_err(*payload)
                elif kind == "finished":
                    results: list[EnhancementResult] = payload
                    if self._is_paused and self._pause_started_mono is not None:
                        self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_mono)
                        self._pause_started_mono = None
                    self._final_elapsed_sec = self._active_elapsed_sec()
                    self._is_running = False
                    self._is_paused = False
                    self._start_btn_enabled = True
                    self._preview_btn_enabled = True
                    self._pause_btn_enabled = False
                    self._cancel_btn_enabled = False
                    self._preview_btn.configure_btn(state="normal")
                    self._notify_footer()

                    for r in results:
                        k = self._photo_key(r.input_path)
                        if r.ok and k not in self._completed_seen_keys:
                            self._append_completed_item(r)
                        elif not r.ok and k not in self._failed_by_key:
                            self._failed_results.append(r)
                            self._failed_by_key[k] = r
                    self._rebuild_filmstrip()
                    self._update_completed_summary()

                    ok_cnt = len(self._completed_results)
                    fail_cnt = len(self._failed_results)
                    self._count_right_var.set(f"{ok_cnt} of {len(self._photo_paths)} photos")
                    if self._cancel_event.is_set():
                        self._status_var.set(f"Cancelled — {ok_cnt} enhanced, {fail_cnt} failed.")
                    else:
                        self._progress_bar.set_value(1.0)
                        self._progress_pct_var.set("100.0%")
                        self._remaining_var.set("00:00:00")
                        self._status_var.set(f"Done — {ok_cnt} enhanced, {fail_cnt} failed.")

                    if ok_cnt > 0 and not self._user_selected_completed:
                        self._select_and_show_completed(0, user_initiated=False)
                    elif ok_cnt == 0:
                        msg = (
                            f"No photographs were saved. {fail_cnt} failure(s)."
                            if fail_cnt > 0
                            else "Enhancement stopped before any photograph completed."
                        )
                        self._clear_preview_display(msg, badge_style="error", badge_text="PREVIEW UNAVAILABLE", is_error=True)
                elif kind == "crash":
                    self._final_elapsed_sec = self._active_elapsed_sec()
                    self._is_running = False
                    self._is_paused = False
                    self._start_btn_enabled = True
                    self._preview_btn_enabled = True
                    self._pause_btn_enabled = False
                    self._cancel_btn_enabled = False
                    self._preview_btn.configure_btn(state="normal")
                    self._status_var.set(f"Error: {payload}")
                    self._notify_footer()
                    if not self._completed_results:
                        self._clear_preview_display(f"Enhancement failed: {payload}", badge_style="error", badge_text="PREVIEW UNAVAILABLE", is_error=True)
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

    def shutdown(self) -> None:
        self._is_destroyed = True
        self._preview_request_id += 1
        self._cancel_event.set()
        self._pause_event.clear()
        for aid in (self._poll_after_id, self._tick_after_id):
            if aid is not None:
                try:
                    self.after_cancel(aid)
                except Exception:
                    pass
        self._poll_after_id = None
        self._tick_after_id = None
        self._thumb_loader.close()
        self._preview_cache.clear()

    def destroy(self) -> None:
        self.shutdown()
        super().destroy()


class AIPhotoEnhancerWindow(tk.Toplevel):
    """Backward-compatible Toplevel wrapper embedding EnhancerView."""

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
        self.geometry("1320x820")
        self.minsize(980, 650)
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        self._view = EnhancerView(self, default_output_dir=default_output_dir, probe_hardware=probe_hardware, embedded=False)
        self._view.pack(fill="both", expand=True)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def __getattr__(self, name: str):
        view = self.__dict__.get("_view")
        if view is not None and hasattr(view, name):
            return getattr(view, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        pal = p or get_theme_palette()
        self.configure(bg=pal["bg_root"])
        enable_dark_titlebar(self, caption_hex=pal["bg_header"])
        self._view.apply_theme(pal)

    def _on_close(self) -> None:
        if self._view._worker and self._view._worker.is_alive():
            if not messagebox.askyesno("Close Enhancer", "Enhancement is currently running. Cancel and close?", parent=self):
                return
        self.destroy()

    def destroy(self) -> None:
        view = self.__dict__.get("_view")
        if view is not None:
            view.shutdown()
        super().destroy()
