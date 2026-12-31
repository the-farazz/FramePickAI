"""FramePick AI — Obsidian Studio Single-Window Desktop Application.

Unifies all 6 approved screens inside ONE persistent tk.Tk root with one persistent header
(logo, brand, 4 primary nav tabs: Extractor, AI Photo Enhancer, Video Tracker, History,
and live theme selector pill) and one contextual bottom footer.

Nested under Extractor:
  - Screen 1: Idle Extractor (01-Extractor.png)
  - Screen 6: Active Processing (06-Active-Processing.png)
  - Screen 5: Review Gallery (05-Review-Gallery.png)

All views remain alive in memory via grid()/grid_remove() so switching tabs never loses
selections, queue, settings, previews, progress, filters, or scroll position.
"""

from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from framepick import __app_name__, __version__
from framepick.config import (
    DEFAULT_OUTPUT_DIR,
    EXPORT_ORIENTATION_MODES,
    MODE_AUTO,
    MODE_DESCRIPTIONS,
    MODE_WEIGHTS,
    ORIENT_BOTH,
    ORIENT_LANDSCAPE,
    ORIENT_PORTRAIT,
    OUTPUT_RESOLUTION_MODES,
    PHOTOGRAPHY_MODES,
    RES_2X_UHD,
    RES_CUSTOM,
    RES_ORIGINAL,
    WEIGHT_KEYS,
    ExtractionConfig,
)
from framepick.drive_monitor import DriveMonitor, DriveWaitController
from framepick.gui.duplicate_dialogs import BulkDuplicateSummaryDialog, SingleDuplicateDialog
from framepick.gui.enhancer_window import EnhancerView
from framepick.gui.history_window import HistoryView, _BatchDetailsDialog
from framepick.gui.icons import get_icon
from framepick.gui.review_gallery import ReviewGalleryView
from framepick.gui.theme import (
    THEME_NAMES,
    apply_dark_theme,
    enable_dark_titlebar,
    enable_windows_dpi_awareness,
    get_active_theme_name,
    get_theme_palette,
    save_theme_name,
)
from framepick.gui.tracker_window import IncompleteBatchRecoveryDialog, VideoTrackerView
from framepick.gui.widgets import (
    LazyThumbLoader,
    RoundedProgressBar,
    ScrollableFrame,
    SegmentedControl,
    StudioButton,
    StudioCard,
)
from framepick.history import (
    BATCH_STATUS_CANCELLED,
    BATCH_STATUS_COMPLETED_ERRORS,
    BATCH_STATUS_COMPLETED_OK,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_PROCESSING,
    ProcessingHistoryStore,
)
from framepick.models_data import ProgressUpdate, SelectedCandidate, VideoExtractionResult
from framepick.pipeline import FramePickPipeline, discover_videos
from framepick.video_io import iter_video_frames, probe_video


def _fmt_hms(sec: Optional[float]) -> str:
    if sec is None or sec < 0:
        return "--:--:--"
    total = int(sec)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _fmt_eta(sec: Optional[float]) -> str:
    return _fmt_hms(sec)


def _fmt_mmss(sec: float) -> str:
    if sec <= 0:
        return "—"
    total = int(round(sec))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _fmt_clock(dt: datetime, reference_start: Optional[datetime] = None) -> str:
    if reference_start is not None and dt.date() != reference_start.date():
        return dt.strftime("%Y-%m-%d %I:%M:%S %p")
    return dt.strftime("%I:%M:%S %p")


_MODE_DISPLAY_TO_VAL = {
    "Auto Detect": MODE_AUTO,
    "Portrait": "Portrait",
    "Couple": "Couple",
    "Family Group": "Family Group",
    "Candid": "Candid",
    "Movement": "Movement",
    "Details": "Details",
    "Manual": "Manual",
}
_MODE_VAL_TO_DISPLAY = {v: k for k, v in _MODE_DISPLAY_TO_VAL.items()}

_RES_DISPLAY_TO_VAL = {
    "4K UHD · 2× upscale": RES_2X_UHD,
    "Original Resolution": RES_ORIGINAL,
    "Custom Resolution": RES_CUSTOM,
}
_RES_VAL_TO_DISPLAY = {v: k for k, v in _RES_DISPLAY_TO_VAL.items()}


class _ROISelectorDialog(tk.Toplevel):
    """Interactive normalized foreground region selector drawn on a sample video frame."""

    def __init__(self, master: tk.Misc, video_path: Path, existing_roi: Optional[tuple[float, float, float, float]] = None) -> None:
        super().__init__(master)
        self.title(f"Manual Foreground Region — {video_path.name}")
        p = get_theme_palette()
        self.configure(bg=p["bg_root"])
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        self._accent_hex = p["accent"]
        self.geometry("920x600")
        self.roi: Optional[tuple[float, float, float, float]] = existing_roi
        self.applied = False

        sample_bgr = None
        for _idx, _pts, _ts, bgr in iter_video_frames(video_path, step=1, start_index=0, end_index=1):
            sample_bgr = bgr
            break
        if sample_bgr is None:
            messagebox.showerror("Error", f"Could not read frame from {video_path.name}", parent=self)
            self.destroy()
            return

        h, w = sample_bgr.shape[:2]
        scale = min(1.0, 860.0 / max(1, w), 480.0 / max(1, h))
        self._dw = max(1, int(round(w * scale)))
        self._dh = max(1, int(round(h * scale)))
        rgb = cv2.cvtColor(sample_bgr, cv2.COLOR_BGR2RGB)
        disp = cv2.resize(rgb, (self._dw, self._dh), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
        self._photo = ImageTk.PhotoImage(Image.fromarray(disp))

        ttk.Label(self, text="Drag a box around the foreground subject(s) you want scored.", style="Subtitle.TLabel").pack(pady=(8, 4))
        self._canvas = tk.Canvas(
            self,
            width=self._dw,
            height=self._dh,
            bg=p["canvas_bg"],
            cursor="crosshair",
            highlightthickness=1,
            highlightbackground=p["border"],
        )
        self._canvas.pack(pady=4)
        self._canvas.create_image(0, 0, image=self._photo, anchor="nw")
        self._rect_id = None
        self._start = None

        if existing_roi:
            rx1, ry1, rx2, ry2 = existing_roi
            self._rect_id = self._canvas.create_rectangle(
                rx1 * self._dw, ry1 * self._dh, rx2 * self._dw, ry2 * self._dh, outline=self._accent_hex, width=2
            )

        self._canvas.bind("<ButtonPress-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)

        btns = ttk.Frame(self, padding=8)
        btns.pack()
        ttk.Button(btns, text="Use Region", style="Accent.TButton", command=self._apply).pack(side="left", padx=6)
        ttk.Button(btns, text="Clear Region", command=self._clear).pack(side="left", padx=6)
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="left", padx=6)
        self.grab_set()

    def _on_press(self, event: tk.Event) -> None:
        self._start = (event.x, event.y)
        if self._rect_id:
            self._canvas.delete(self._rect_id)
            self._rect_id = None

    def _on_drag(self, event: tk.Event) -> None:
        if not self._start:
            return
        if self._rect_id:
            self._canvas.delete(self._rect_id)
        self._rect_id = self._canvas.create_rectangle(self._start[0], self._start[1], event.x, event.y, outline=self._accent_hex, width=2)

    def _on_release(self, event: tk.Event) -> None:
        if not self._start:
            return
        x1, y1 = max(0, min(self._start[0], event.x)), max(0, min(self._start[1], event.y))
        x2, y2 = min(self._dw, max(self._start[0], event.x)), min(self._dh, max(self._start[1], event.y))
        if x2 - x1 < 20 or y2 - y1 < 20:
            self.roi = None
            return
        self.roi = (x1 / self._dw, y1 / self._dh, x2 / self._dw, y2 / self._dh)

    def _clear(self) -> None:
        self.roi = None
        if self._rect_id:
            self._canvas.delete(self._rect_id)
            self._rect_id = None

    def _apply(self) -> None:
        self.applied = True
        self.destroy()


class _WeightsDialog(tk.Toplevel):
    """Adjust heuristic ranking weights for Manual mode."""

    LABELS = {
        "facial_sharpness": "Facial Sharpness",
        "camera_facing": "Camera-Facing / Gaze",
        "eyes_open": "Eyes Open",
        "motion_stability": "Motion Stability",
        "natural_expression": "Natural Expression",
        "exposure_quality": "Exposure Quality",
    }

    def __init__(self, master: tk.Misc, weights: dict[str, float]) -> None:
        super().__init__(master)
        self.title("Custom Scoring Weights (Manual Mode)")
        p = get_theme_palette()
        self.configure(bg=p["bg_root"])
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        self.geometry("420x320")
        self.result: Optional[dict[str, float]] = None
        self._vars: dict[str, tk.DoubleVar] = {}

        frm = ttk.Frame(self, style="Panel.TFrame", padding=16)
        frm.pack(fill="both", expand=True, padx=10, pady=10)
        for r, key in enumerate(WEIGHT_KEYS):
            ttk.Label(frm, text=self.LABELS[key], style="Panel.TLabel").grid(row=r, column=0, sticky="w", pady=4)
            var = tk.DoubleVar(value=round(weights.get(key, 0.1) * 100.0, 1))
            self._vars[key] = var
            sc = ttk.Scale(frm, from_=0.0, to=60.0, variable=var, orient="horizontal", length=160)
            sc.grid(row=r, column=1, padx=8)
            ttk.Label(frm, textvariable=var, width=5, style="Muted.TLabel").grid(row=r, column=2)

        btns = ttk.Frame(frm, style="Panel.TFrame")
        btns.grid(row=len(WEIGHT_KEYS), column=0, columnspan=3, pady=(14, 0))
        ttk.Button(btns, text="Apply", style="Accent.TButton", command=self._apply).pack(side="left", padx=6)
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="left", padx=6)
        self.grab_set()

    def _apply(self) -> None:
        self.result = {k: float(v.get()) for k, v in self._vars.items()}
        self.destroy()


class FramePickApp:
    """Single-window Obsidian Studio desktop controller unifying all 6 approved screens."""

    def __init__(self, history_db_path: Optional[str | Path] = None, check_recovery: bool = True) -> None:
        enable_windows_dpi_awareness()
        self.root = tk.Tk()
        self.root.title("FramePick AI — Automated Local Video Frame Extractor")
        self._active_theme = get_active_theme_name()
        apply_dark_theme(self.root, theme_name=self._active_theme)
        self._palette = get_theme_palette(self._active_theme)
        self.root.geometry("1500x920")
        self.root.minsize(1024, 680)
        enable_dark_titlebar(self.root, caption_hex=self._palette["bg_header"])

        self._history = ProcessingHistoryStore(history_db_path)
        self._drive_monitor = DriveMonitor()
        self._drive_wait_ctrl = DriveWaitController(poll_interval_sec=5.0)
        self._thumb_loader = LazyThumbLoader(self.root, max_entries=120)

        self._video_paths: list[Path] = []
        self._video_meta_cache: dict[str, tuple[float, int, int]] = {}  # key -> (dur_sec, w, h)
        self._queue_statuses: dict[str, str] = {}  # key -> Ready/Pending/Processing/Completed/Failed
        self._selected_queue_idx: int = 0
        self._all_candidates: list[SelectedCandidate] = []
        self._last_contact_sheet: Optional[Path] = None
        self._last_output_dir: Path = DEFAULT_OUTPUT_DIR
        self._last_export_settings: dict[str, object] = {}
        self._manual_roi: Optional[tuple[float, float, float, float]] = None
        self._custom_weights: Optional[dict[str, float]] = None
        self._active_batch_id: Optional[str] = None
        self._active_parent_batch_id: str = ""
        self._active_video_path: Optional[Path] = None
        self._last_failed_count: int = 0
        self._last_failed_batch_id: Optional[str] = None
        self._batch_started_wall_dt: Optional[datetime] = None

        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._ui_queue: queue.Queue = queue.Queue()
        self._preview_queue: queue.Queue = queue.Queue(maxsize=2)
        self._active_preview_photo: Optional[ImageTk.PhotoImage] = None
        self._active_preview_rgb: Optional[np.ndarray] = None

        # Timing & status state
        self._is_running: bool = False
        self._is_paused: bool = False
        self._run_started_mono: Optional[float] = None
        self._pause_started_mono: Optional[float] = None
        self._paused_total_sec: float = 0.0
        self._final_elapsed_sec: Optional[float] = None
        self._final_paused_sec: Optional[float] = None
        self._sleep_total_sec: float = 0.0
        self._drive_wait_total_sec: float = 0.0
        self._overall_fraction: float = 0.0
        self._video_fraction: float = 0.0
        self._current_eta_sec: Optional[float] = None
        self._alt_stats_visible: bool = False
        self._adv_open: bool = False
        self._active_details_open: bool = False
        self._drive_banner_visible: bool = False

        # Core settings vars (preserve exact defaults!)
        self._theme_var = tk.StringVar(value=self._active_theme)
        self._output_var = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR))
        self._mode_var = tk.StringVar(value=MODE_AUTO)
        self._mode_disp_var = tk.StringVar(value=_MODE_VAL_TO_DISPLAY.get(MODE_AUTO, "Auto Detect"))
        self._analysis_var = tk.StringVar(value="full")
        self._count_var = tk.IntVar(value=5)
        self._alt_count_var = tk.IntVar(value=3)
        self._min_sep_var = tk.DoubleVar(value=1.5)
        self._res_mode_var = tk.StringVar(value=RES_2X_UHD)
        self._res_disp_var = tk.StringVar(value=_RES_VAL_TO_DISPLAY.get(RES_2X_UHD, "4K UHD · 2× upscale"))
        self._orient_var = tk.StringVar(value=ORIENT_BOTH)
        self._format_var = tk.StringVar(value="jpeg")
        self._format_disp_var = tk.StringVar(value="JPEG")
        self._jpeg_quality_var = tk.IntVar(value=100)
        self._custom_w_var = tk.IntVar(value=3840)
        self._custom_h_var = tk.IntVar(value=2160)
        self._subtle_sharpen_var = tk.BooleanVar(value=False)

        # Live dashboard vars
        self._src_count_var = tk.StringVar(value="0 videos")
        self._src_crumb_var = tk.StringVar(value="No folder selected")
        self._idle_status_var = tk.StringVar(value="Ready to process")
        self._idle_progress_right_var = tk.StringVar(value="0 of 0 videos")
        self._active_status_badge_var = tk.StringVar(value="●  Running")
        self._active_vid_count_var = tk.StringVar(value="0 of 0")
        self._active_vid_name_var = tk.StringVar(value="Waiting...")
        self._active_vid_pct_var = tk.StringVar(value="0%")
        self._active_vid_frames_var = tk.StringVar(value="0 of 0 frames")
        self._active_vid_mode_var = tk.StringVar(value="Auto Detect")
        self._active_batch_pct_var = tk.StringVar(value="0%")
        self._active_best_tot_var = tk.StringVar(value="0")
        self._active_lp_var = tk.StringVar(value="0 / 0")
        self._active_completed_var = tk.StringVar(value="0 / 0")
        self._active_frames_var = tk.StringVar(value="0")
        self._active_fps_var = tk.StringVar(value="0.0 FPS")
        self._active_time_var = tk.StringVar(value="00:00:00")
        self._active_eta_var = tk.StringVar(value="--:--:--")
        self._paused_dur_var = tk.StringVar(value="00:00:00 / 00:00:00 / 00:00:00")
        self._active_details_txt_var = tk.StringVar(value="")
        self._drive_alert_var = tk.StringVar(value="")
        self._roi_status_var = tk.StringVar(value="Full frame (auto)")

        # Navigation state
        self._current_tab = "extractor"  # extractor | enhancer | tracker | history
        self._extractor_subview = "idle"  # idle | active | gallery
        self._is_destroyed = False
        self._poll_after_id: Optional[str] = None
        self._tick_after_id: Optional[str] = None

        # Compat refs (views live embedded inside ONE window!)
        self._enhancer_window: Optional[EnhancerView] = None
        self._tracker_window: Optional[VideoTrackerView] = None
        self._history_window: Optional[HistoryView] = None

        self._build_shell()
        self._switch_tab("extractor")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._poll_after_id = self.root.after(100, self._poll_queue)
        self._tick_after_id = self.root.after(250, self._tick_timer)
        if check_recovery:
            self.root.after(300, self._check_incomplete_batches_on_launch)

    # ------------------------------------------------------------------
    # Persistent Single-Window Shell (Header + Content Host + Footer)
    # ------------------------------------------------------------------
    def _build_shell(self) -> None:
        p = self._palette
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)

        # ---- Persistent Top Header ----
        hdr = tk.Frame(self.root, bg=p["bg_header"])
        hdr.grid(row=0, column=0, sticky="ew")
        hdr.columnconfigure(2, weight=1)
        self._hdr = hdr

        # Brand block
        brand = tk.Frame(hdr, bg=p["bg_header"])
        brand.grid(row=0, column=0, sticky="w", padx=(14, 14), pady=6)
        self._brand = brand
        self._logo_lbl = tk.Label(brand, bg=p["bg_header"], image=get_icon("brand_logo", 28, p["accent_bright"], master=self.root))
        self._logo_lbl.pack(side="left", padx=(0, 8))
        bt = tk.Frame(brand, bg=p["bg_header"])
        bt.pack(side="left")
        self._bt = bt
        self._brand_name_lbl = tk.Label(bt, text="FramePick AI", bg=p["bg_header"], fg=p["fg_text"], font=("Segoe UI", 12, "bold"))
        self._brand_name_lbl.pack(anchor="w")
        self._brand_sub_lbl = tk.Label(bt, text="by 6A Solutions", bg=p["bg_header"], fg=p["fg_muted"], font=("Segoe UI", 8))
        self._brand_sub_lbl.pack(anchor="w")

        self._brand_sep = tk.Frame(hdr, width=1, height=26, bg=p["border"])
        self._brand_sep.grid(row=0, column=1, sticky="ns", pady=10, padx=(0, 8))

        # 4 Primary Navigation Tabs
        nav = tk.Frame(hdr, bg=p["bg_header"])
        nav.grid(row=0, column=2, sticky="w", padx=4)
        self._nav_frame = nav
        self._nav_tabs: dict[str, tuple[tk.Frame, tk.Label, tk.Label, tk.Frame, str]] = {}
        tab_defs = (
            ("extractor", "Extractor", "nav_extractor"),
            ("enhancer", "AI Photo Enhancer", "nav_enhancer"),
            ("tracker", "Video Tracker", "nav_tracker"),
            ("history", "History", "nav_history"),
        )
        for key, title, icon_name in tab_defs:
            tf = tk.Frame(nav, bg=p["bg_header"], cursor="hand2", takefocus=1)
            tf.pack(side="left", padx=(0, 10), fill="y")
            row_f = tk.Frame(tf, bg=p["bg_header"])
            row_f.pack(padx=4, pady=(10, 8))
            ic_lbl = tk.Label(row_f, bg=p["bg_header"], cursor="hand2")
            ic_lbl.pack(side="left", padx=(0, 6))
            tx_lbl = tk.Label(row_f, text=title, bg=p["bg_header"], font=("Segoe UI", 9, "bold"), cursor="hand2")
            tx_lbl.pack(side="left")
            bar = tk.Frame(tf, height=3, bg=p["bg_header"])
            bar.pack(fill="x", side="bottom")
            for w in (tf, row_f, ic_lbl, tx_lbl):
                w.bind("<ButtonRelease-1>", lambda _e, k=key: self._switch_tab(k))
            tf.bind("<Return>", lambda _e, k=key: self._switch_tab(k))
            tf.bind("<space>", lambda _e, k=key: self._switch_tab(k))
            self._nav_tabs[key] = (tf, ic_lbl, tx_lbl, bar, icon_name)

        self._theme_sep = tk.Frame(hdr, width=1, height=26, bg=p["border"])
        self._theme_sep.grid(row=0, column=3, sticky="ns", pady=10, padx=(0, 8))

        # Right Theme Selector Pill
        self._theme_pill = tk.Frame(hdr, bg=p["bg_input"], highlightbackground=p["border"], highlightthickness=1, cursor="hand2", takefocus=1)
        self._theme_pill.grid(row=0, column=4, sticky="e", padx=(0, 14), pady=8)
        self._theme_icon = tk.Label(self._theme_pill, bg=p["bg_input"], image=get_icon("palette", 15, p["fg_muted"], master=self.root))
        self._theme_icon.pack(side="left", padx=(10, 6), pady=6)
        self._theme_lbl = tk.Label(self._theme_pill, textvariable=self._theme_var, bg=p["bg_input"], fg=p["fg_text"], font=("Segoe UI", 9))
        self._theme_lbl.pack(side="left", pady=6)
        self._theme_chev = tk.Label(self._theme_pill, bg=p["bg_input"], image=get_icon("chevron_down", 13, p["fg_muted"], master=self.root))
        self._theme_chev.pack(side="left", padx=(6, 10), pady=6)
        for w in (self._theme_pill, self._theme_icon, self._theme_lbl, self._theme_chev):
            w.bind("<ButtonRelease-1>", self._show_theme_menu)

        self._hdr_divider = tk.Frame(self.root, height=1, bg=p["border"])
        self._hdr_divider.grid(row=1, column=0, sticky="ew")

        # ---- Persistent Content Host ----
        self._content_host = tk.Frame(self.root, bg=p["bg_root"])
        self._content_host.grid(row=2, column=0, sticky="nsew")
        self._content_host.columnconfigure(0, weight=1)
        self._content_host.rowconfigure(0, weight=1)

        # Build Extractor subviews immediately
        self._extractor_idle_view = self._build_extractor_idle(self._content_host)
        self._extractor_active_view = self._build_extractor_active(self._content_host)
        self._gallery_view = ReviewGalleryView(
            self._content_host,
            [],
            self._last_output_dir,
            on_back=self._back_from_gallery,
            on_footer_update=self._refresh_footer,
            embedded=True,
        )

        # Lazy-built persistent tab views (kept alive once created so state never resets!)
        self._enhancer_window = EnhancerView(
            self._content_host,
            default_output_dir=DEFAULT_OUTPUT_DIR,
            probe_hardware=False,
            embedded=True,
            on_footer_update=self._refresh_footer,
        )
        self._tracker_window = VideoTrackerView(
            self._content_host,
            self._history,
            initial_paths=[],
            on_queue_videos=self._queue_from_tracker,
            on_open_history=lambda: self._switch_tab("history"),
            on_footer_update=self._refresh_footer,
            embedded=True,
        )
        self._history_window = HistoryView(
            self._content_host,
            self._history,
            on_process_again=self._process_single_from_history,
            initial_tab="batches",
            embedded=True,
            on_footer_update=self._refresh_footer,
        )

        # ---- Persistent Bottom Footer ----
        self._ft_divider = tk.Frame(self.root, height=1, bg=p["border"])
        self._ft_divider.grid(row=3, column=0, sticky="ew")

        ft = tk.Frame(self.root, bg=p["bg_header"])
        ft.grid(row=4, column=0, sticky="ew")
        ft.columnconfigure(1, weight=1)
        self._footer = ft

        trust = tk.Frame(ft, bg=p["bg_header"])
        trust.grid(row=0, column=0, sticky="w", padx=18, pady=12)
        self._trust = trust
        self._shield_icon = tk.Label(trust, bg=p["bg_header"], image=get_icon("shield_check", 16, p["fg_muted"], master=self.root))
        self._shield_icon.pack(side="left", padx=(0, 8))
        self._trust_lbl = tk.Label(trust, text="Local processing  ·  Originals protected", bg=p["bg_header"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._trust_lbl.pack(side="left")

        self._footer_actions = tk.Frame(ft, bg=p["bg_header"])
        self._footer_actions.grid(row=0, column=2, sticky="e", padx=18, pady=8)

    # ------------------------------------------------------------------
    # Screen 1 — Idle Extractor (01-Extractor.png)
    # ------------------------------------------------------------------
    def _build_extractor_idle(self, parent: tk.Misc) -> tk.Frame:
        p = self._palette
        root_f = tk.Frame(parent, bg=p["bg_root"])
        root_f.columnconfigure(0, weight=1)
        root_f.rowconfigure(0, weight=1)
        self._idle_root = root_f

        body = tk.Frame(root_f, bg=p["bg_root"])
        body.grid(row=0, column=0, sticky="nsew", padx=16, pady=(14, 10))
        body.columnconfigure(0, weight=19, minsize=480)
        body.columnconfigure(1, weight=11, minsize=340)
        body.rowconfigure(0, weight=1)
        self._idle_body = body

        # ---- Left Card: Source videos ----
        sc = StudioCard(body)
        sc.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        sc.columnconfigure(0, weight=1)
        sc.rowconfigure(2, weight=1)
        self._src_card = sc

        sh = tk.Frame(sc, bg=p["bg_panel"])
        sh.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 8))
        sh.columnconfigure(1, weight=1)
        self._src_hdr = sh
        self._src_title = tk.Label(sh, text="Source videos", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 13, "bold"))
        self._src_title.grid(row=0, column=0, sticky="w")
        self._src_cnt_lbl = tk.Label(sh, textvariable=self._src_count_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._src_cnt_lbl.grid(row=0, column=1, sticky="w", padx=(10, 0))
        self._add_folder_btn = StudioButton(sh, text="Add folder", icon="folder", icon_size=14, pady=6, padx=12, command=self._add_folder)
        self._add_folder_btn.grid(row=0, column=2, padx=(0, 8))
        self._add_videos_btn = StudioButton(sh, text="Add videos", icon="play", icon_right="chevron_down", icon_size=13, pady=6, padx=12, command=self._show_add_videos_menu)
        self._add_videos_btn.grid(row=0, column=3)

        sub_row = tk.Frame(sc, bg=p["bg_panel"])
        sub_row.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 6))
        sub_row.columnconfigure(1, weight=1)
        self._src_sub_row = sub_row
        self._src_crumb_icon = tk.Label(sub_row, bg=p["bg_panel"], image=get_icon("folder", 14, p["fg_muted"], master=self.root))
        self._src_crumb_icon.grid(row=0, column=0, padx=(0, 6))
        self._src_crumb_lbl = tk.Label(sub_row, textvariable=self._src_crumb_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9), anchor="w")
        self._src_crumb_lbl.grid(row=0, column=1, sticky="ew")
        self._clear_list_btn = StudioButton(sub_row, text="Clear list", variant="link", font=("Segoe UI", 9), padx=2, pady=1, command=self._clear_list)
        self._clear_list_btn.grid(row=0, column=2, sticky="e")

        list_wrap = tk.Frame(sc, bg=p["bg_panel"])
        list_wrap.grid(row=2, column=0, sticky="nsew", padx=8, pady=(0, 6))
        list_wrap.columnconfigure(0, weight=1)
        list_wrap.rowconfigure(1, weight=1)
        self._idle_list_wrap = list_wrap

        lhdr = tk.Frame(list_wrap, bg=p["bg_panel"])
        lhdr.grid(row=0, column=0, sticky="ew", padx=10, pady=(2, 4))
        lhdr.columnconfigure(0, weight=1)
        self._idle_lhdr = lhdr
        self._idle_col_lbls = [
            tk.Label(lhdr, text="Video", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9, "bold"), anchor="w"),
            tk.Label(lhdr, text="Duration", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9, "bold"), width=10),
            tk.Label(lhdr, text="Status", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9, "bold"), width=12, anchor="w"),
        ]
        self._idle_col_lbls[0].grid(row=0, column=0, sticky="ew", padx=(4, 0))
        self._idle_col_lbls[1].grid(row=0, column=1)
        self._idle_col_lbls[2].grid(row=0, column=2, sticky="w")

        self._idle_scroll = ScrollableFrame(list_wrap, bg_key="bg_panel")
        self._idle_scroll.grid(row=1, column=0, sticky="nsew")

        bot_links = tk.Frame(sc, bg=p["bg_panel"])
        bot_links.grid(row=3, column=0, sticky="ew", padx=16, pady=(6, 12))
        self._bot_links = bot_links
        self._lnk_folder = StudioButton(bot_links, text="Folder status", variant="link", icon="folder", icon_size=13, font=("Segoe UI", 9), padx=2, command=lambda: self._switch_tab("tracker"))
        self._lnk_folder.pack(side="left")
        self._lnk_sep1 = tk.Label(bot_links, text="  |  ", bg=p["bg_panel"], fg=p["fg_dim"])
        self._lnk_sep1.pack(side="left")
        self._lnk_retry = StudioButton(bot_links, text="Retry failed only", variant="link", icon="refresh", icon_size=13, font=("Segoe UI", 9), padx=2, command=self._retry_failed_videos)
        self._lnk_retry.pack(side="left")
        self._lnk_gallery = StudioButton(bot_links, text="Review Gallery", variant="link", icon="image", icon_size=13, font=("Segoe UI", 9), padx=2, command=self._open_gallery)
        self._lnk_sheet = StudioButton(bot_links, text="Contact sheet", variant="link", icon="eye", icon_size=13, font=("Segoe UI", 9), padx=2, command=self._open_contact_sheet)

        # ---- Right Card: Extraction settings ----
        ec = StudioCard(body)
        ec.grid(row=0, column=1, sticky="nsew")
        ec.columnconfigure(0, weight=1)
        ec.rowconfigure(0, weight=1)
        self._set_card = ec

        self._set_scroll = ScrollableFrame(ec, bg_key="bg_panel")
        self._set_scroll.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
        sf = self._set_scroll.inner
        sf.columnconfigure(1, weight=1)
        self._sf = sf

        pad_x = 16
        hdr_s = tk.Frame(sf, bg=p["bg_panel"])
        hdr_s.grid(row=0, column=0, columnspan=2, sticky="ew", padx=pad_x, pady=(14, 12))
        self._hdr_s = hdr_s
        self._set_icon = tk.Label(hdr_s, bg=p["bg_panel"], image=get_icon("sliders", 17, p["fg_text"], master=self.root))
        self._set_icon.pack(side="left", padx=(0, 8))
        self._set_title = tk.Label(hdr_s, text="Extraction settings", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 12, "bold"))
        self._set_title.pack(side="left")

        self._lbl_pm = tk.Label(sf, text="Photography mode", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9), anchor="w")
        self._lbl_pm.grid(row=1, column=0, sticky="w", padx=(pad_x, 8), pady=6)
        self._mode_cb = ttk.Combobox(sf, textvariable=self._mode_disp_var, values=list(_MODE_DISPLAY_TO_VAL.keys()), state="readonly")
        self._mode_cb.grid(row=1, column=1, sticky="ew", padx=(0, pad_x), pady=6)
        self._mode_cb.bind("<<ComboboxSelected>>", self._on_mode_disp_change)

        self._lbl_an = tk.Label(sf, text="Analysis", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9), anchor="w")
        self._lbl_an.grid(row=2, column=0, sticky="w", padx=(pad_x, 8), pady=6)
        self._analysis_seg = SegmentedControl(sf, [("Full scan", "full"), ("Fast scan", "fast")], self._analysis_var, padx=10, pady=5)
        self._analysis_seg.grid(row=2, column=1, sticky="ew", padx=(0, pad_x), pady=6)

        row3 = tk.Frame(sf, bg=p["bg_panel"])
        row3.grid(row=3, column=0, columnspan=2, sticky="ew", padx=pad_x, pady=6)
        row3.columnconfigure(1, weight=1)
        row3.columnconfigure(3, weight=1)
        self._row3 = row3
        self._lbl_ppv = tk.Label(row3, text="Photos per video", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._lbl_ppv.grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Spinbox(row3, from_=1, to=50, textvariable=self._count_var, width=6).grid(row=0, column=1, sticky="ew", padx=(0, 14))
        self._lbl_mg = tk.Label(row3, text="Min. gap", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._lbl_mg.grid(row=0, column=2, sticky="w", padx=(0, 8))
        ttk.Spinbox(row3, from_=0.2, to=10.0, increment=0.1, textvariable=self._min_sep_var, width=6).grid(row=0, column=3, sticky="ew")

        self._set_sep1 = tk.Frame(sf, height=1, bg=p["border"])
        self._set_sep1.grid(row=4, column=0, columnspan=2, sticky="ew", padx=pad_x, pady=12)

        self._exp_title = tk.Label(sf, text="Export", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 11, "bold"), anchor="w")
        self._exp_title.grid(row=5, column=0, columnspan=2, sticky="w", padx=pad_x, pady=(0, 8))

        self._lbl_res = tk.Label(sf, text="Resolution", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._lbl_res.grid(row=6, column=0, sticky="w", padx=(pad_x, 8), pady=6)
        self._res_cb = ttk.Combobox(sf, textvariable=self._res_disp_var, values=list(_RES_DISPLAY_TO_VAL.keys()), state="readonly")
        self._res_cb.grid(row=6, column=1, sticky="ew", padx=(0, pad_x), pady=6)
        self._res_cb.bind("<<ComboboxSelected>>", self._on_res_disp_change)

        self._lbl_ori = tk.Label(sf, text="Orientation", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._lbl_ori.grid(row=7, column=0, sticky="w", padx=(pad_x, 8), pady=6)
        self._orient_seg = SegmentedControl(
            sf,
            [("Landscape", ORIENT_LANDSCAPE), ("Portrait", ORIENT_PORTRAIT), ("Both", ORIENT_BOTH)],
            self._orient_var,
            padx=6,
            pady=5,
            font=("Segoe UI", 8, "bold"),
        )
        self._orient_seg.grid(row=7, column=1, sticky="ew", padx=(0, pad_x), pady=6)

        row8 = tk.Frame(sf, bg=p["bg_panel"])
        row8.grid(row=8, column=0, columnspan=2, sticky="ew", padx=pad_x, pady=6)
        row8.columnconfigure(1, weight=1)
        row8.columnconfigure(3, weight=1)
        self._row8 = row8
        self._lbl_fmt = tk.Label(row8, text="Format", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._lbl_fmt.grid(row=0, column=0, sticky="w", padx=(0, 8))
        fmt_cb = ttk.Combobox(row8, textvariable=self._format_disp_var, values=["JPEG", "PNG"], state="readonly", width=8)
        fmt_cb.grid(row=0, column=1, sticky="ew", padx=(0, 14))
        fmt_cb.bind("<<ComboboxSelected>>", lambda _e: self._format_var.set(self._format_disp_var.get().lower()))
        self._lbl_q = tk.Label(row8, text="Quality", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._lbl_q.grid(row=0, column=2, sticky="w", padx=(0, 8))
        ttk.Spinbox(row8, from_=98, to=100, textvariable=self._jpeg_quality_var, width=5).grid(row=0, column=3, sticky="ew")

        # Collapsible Advanced settings (ROI, weights, subtle sharpen, custom WxH, alternatives)
        self._adv_btn = StudioButton(sf, text="Advanced settings", variant="ghost", icon="chevron_right", icon_size=13, font=("Segoe UI", 9, "bold"), padx=4, pady=4, command=self._toggle_advanced)
        self._adv_btn.grid(row=9, column=0, columnspan=2, sticky="w", padx=pad_x - 4, pady=(8, 4))

        self._adv_frame = tk.Frame(sf, bg=p["bg_tile"], highlightbackground=p["border"], highlightthickness=1)
        self._adv_frame.columnconfigure(1, weight=1)
        ttk.Checkbutton(self._adv_frame, text="Subtle optical sharpening", variable=self._subtle_sharpen_var).grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(8, 4))
        tk.Label(self._adv_frame, text="Alternative frames:", bg=p["bg_tile"], fg=p["fg_muted"], font=("Segoe UI", 8)).grid(row=1, column=0, sticky="w", padx=10, pady=3)
        ttk.Spinbox(self._adv_frame, from_=0, to=20, textvariable=self._alt_count_var, width=6).grid(row=1, column=1, sticky="w", padx=6, pady=3)
        tk.Label(self._adv_frame, text="Custom W × H:", bg=p["bg_tile"], fg=p["fg_muted"], font=("Segoe UI", 8)).grid(row=2, column=0, sticky="w", padx=10, pady=3)
        cwh = tk.Frame(self._adv_frame, bg=p["bg_tile"])
        cwh.grid(row=2, column=1, sticky="w", padx=6, pady=3)
        ttk.Spinbox(cwh, from_=320, to=7680, textvariable=self._custom_w_var, width=6).pack(side="left", padx=(0, 4))
        ttk.Spinbox(cwh, from_=240, to=7680, textvariable=self._custom_h_var, width=6).pack(side="left")
        arow = tk.Frame(self._adv_frame, bg=p["bg_tile"])
        arow.grid(row=3, column=0, columnspan=2, sticky="ew", padx=10, pady=(4, 8))
        StudioButton(arow, text="Manual ROI", pady=4, padx=10, font=("Segoe UI", 8, "bold"), command=self._open_roi).pack(side="left", padx=(0, 6))
        StudioButton(arow, text="Custom Weights", pady=4, padx=10, font=("Segoe UI", 8, "bold"), command=self._open_weights).pack(side="left")
        tk.Label(arow, textvariable=self._roi_status_var, bg=p["bg_tile"], fg=p["fg_dim"], font=("Segoe UI", 8)).pack(side="left", padx=(8, 0))

        self._set_sep2 = tk.Frame(sf, height=1, bg=p["border"])
        self._set_sep2.grid(row=11, column=0, columnspan=2, sticky="ew", padx=pad_x, pady=10)

        self._lbl_out = tk.Label(sf, text="Output folder", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._lbl_out.grid(row=12, column=0, columnspan=2, sticky="w", padx=pad_x, pady=(0, 4))
        out_r = tk.Frame(sf, bg=p["bg_panel"])
        out_r.grid(row=13, column=0, columnspan=2, sticky="ew", padx=pad_x, pady=(0, 14))
        out_r.columnconfigure(0, weight=1)
        self._out_r = out_r
        ttk.Entry(out_r, textvariable=self._output_var).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self._browse_out_btn = StudioButton(out_r, icon="folder", icon_size=14, padx=8, pady=5, command=self._select_output)
        self._browse_out_btn.grid(row=0, column=1)

        # ---- Bottom Batch progress card ----
        pc = StudioCard(root_f)
        pc.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 10))
        pc.columnconfigure(0, weight=1)
        self._idle_prog_card = pc

        ptop = tk.Frame(pc, bg=p["bg_panel"])
        ptop.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 4))
        self._idle_ptop = ptop
        self._idle_bp_title = tk.Label(ptop, text="Batch progress", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 11, "bold"))
        self._idle_bp_title.pack(side="left")
        self._idle_det_btn = StudioButton(ptop, text="Show details", variant="link", icon_right="chevron_right", icon_size=13, font=("Segoe UI", 9), padx=2, command=self._toggle_alt_stats)
        self._idle_det_btn.pack(side="right")

        psub = tk.Frame(pc, bg=p["bg_panel"])
        psub.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 6))
        self._idle_psub = psub
        self._idle_status_lbl = tk.Label(psub, textvariable=self._idle_status_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._idle_status_lbl.pack(side="left")
        self._idle_cnt_lbl = tk.Label(psub, textvariable=self._idle_progress_right_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._idle_cnt_lbl.pack(side="right")

        self._idle_bar = RoundedProgressBar(pc, height=8)
        self._idle_bar.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 12))

        self._render_idle_video_list()
        return root_f

    # ------------------------------------------------------------------
    # Screen 6 — Active Processing (06-Active-Processing.png)
    # ------------------------------------------------------------------
    def _build_extractor_active(self, parent: tk.Misc) -> tk.Frame:
        p = self._palette
        root_f = tk.Frame(parent, bg=p["bg_root"])
        root_f.columnconfigure(0, weight=1)
        root_f.rowconfigure(2, weight=1)
        self._act_root = root_f

        # Sub-header
        sub = tk.Frame(root_f, bg=p["bg_root"])
        sub.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 8))
        sub.columnconfigure(2, weight=1)
        self._act_sub = sub
        self._act_title = tk.Label(sub, text="Processing videos", bg=p["bg_root"], fg=p["fg_text"], font=("Segoe UI", 15, "bold"))
        self._act_title.grid(row=0, column=0, padx=(0, 12))
        self._act_status_lbl = tk.Label(sub, textvariable=self._active_status_badge_var, bg=p["bg_root"], fg=p["accent_bright"], font=("Segoe UI", 10, "bold"))
        self._act_status_lbl.grid(row=0, column=1, sticky="w")
        self._act_crumb_wrap = tk.Frame(sub, bg=p["bg_root"])
        self._act_crumb_wrap.grid(row=0, column=3, sticky="e")
        self._act_crumb_icon = tk.Label(self._act_crumb_wrap, bg=p["bg_root"], image=get_icon("folder", 14, p["fg_muted"], master=self.root))
        self._act_crumb_icon.pack(side="left", padx=(0, 6))
        self._act_crumb_lbl = tk.Label(self._act_crumb_wrap, textvariable=self._src_crumb_var, bg=p["bg_root"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._act_crumb_lbl.pack(side="left")

        # Always-visible drive-wait / alert banner (NEVER hidden inside Details!)
        self._drive_banner = tk.Frame(root_f, bg="#3a2e12", highlightbackground=p["warning"], highlightthickness=1)
        tk.Label(self._drive_banner, textvariable=self._drive_alert_var, bg="#3a2e12", fg=p["warning"], font=("Segoe UI", 9, "bold"), anchor="w").pack(side="left", padx=14, pady=8)
        StudioButton(self._drive_banner, text="Skip video", pady=4, padx=10, command=self._drive_skip).pack(side="right", padx=(4, 12), pady=5)
        StudioButton(self._drive_banner, text="Change source", pady=4, padx=10, command=self._drive_change_source).pack(side="right", padx=4, pady=5)
        StudioButton(self._drive_banner, text="Retry now", variant="primary", pady=4, padx=10, command=self._drive_retry).pack(side="right", padx=4, pady=5)

        # Top 2-column body
        body = tk.Frame(root_f, bg=p["bg_root"])
        body.grid(row=2, column=0, sticky="nsew", padx=16, pady=(0, 10))
        body.columnconfigure(0, weight=16, minsize=480)
        body.columnconfigure(1, weight=11, minsize=340)
        body.rowconfigure(0, weight=1)
        self._act_body = body

        # Current video card
        cv_card = StudioCard(body)
        cv_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        cv_card.columnconfigure(0, weight=1)
        cv_card.rowconfigure(1, weight=1)
        self._cv_card = cv_card

        cvh = tk.Frame(cv_card, bg=p["bg_panel"])
        cvh.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 8))
        self._cvh = cvh
        self._cv_title = tk.Label(cvh, text="Current video", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 12, "bold"))
        self._cv_title.pack(side="left")
        self._cv_cnt_lbl = tk.Label(cvh, textvariable=self._active_vid_count_var, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 10, "bold"))
        self._cv_cnt_lbl.pack(side="right")

        self._active_canvas = tk.Canvas(cv_card, bg=p["canvas_bg"], highlightthickness=0, bd=0)
        self._active_canvas.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 10))
        self._active_canvas.bind("<Configure>", lambda _e: self._render_active_preview())

        cvm = tk.Frame(cv_card, bg=p["bg_panel"])
        cvm.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 4))
        self._cvm = cvm
        self._cv_name_lbl = tk.Label(cvm, textvariable=self._active_vid_name_var, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 12, "bold"))
        self._cv_name_lbl.pack(side="left")
        self._cv_pct_lbl = tk.Label(cvm, textvariable=self._active_vid_pct_var, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 12, "bold"))
        self._cv_pct_lbl.pack(side="right")

        self._vid_bar = RoundedProgressBar(cv_card, height=10)
        self._vid_bar.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 6))

        cvf = tk.Frame(cv_card, bg=p["bg_panel"])
        cvf.grid(row=4, column=0, sticky="ew", padx=16, pady=(0, 12))
        self._cvf = cvf
        self._cv_frames_lbl = tk.Label(cvf, textvariable=self._active_vid_frames_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._cv_frames_lbl.pack(side="left")
        self._cv_mode_lbl = tk.Label(cvf, textvariable=self._active_vid_mode_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._cv_mode_lbl.pack(side="right")

        # Processing queue card
        pq_card = StudioCard(body)
        pq_card.grid(row=0, column=1, sticky="nsew")
        pq_card.columnconfigure(0, weight=1)
        pq_card.rowconfigure(1, weight=1)
        self._pq_card = pq_card

        pqh = tk.Frame(pq_card, bg=p["bg_panel"])
        pqh.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 8))
        self._pqh = pqh
        self._pq_title = tk.Label(pqh, text="Processing queue", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 12, "bold"))
        self._pq_title.pack(side="left")
        self._pq_cnt_lbl = tk.Label(pqh, textvariable=self._src_count_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._pq_cnt_lbl.pack(side="right")

        self._pq_scroll = ScrollableFrame(pq_card, bg_key="bg_panel")
        self._pq_scroll.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 6))

        self._pq_sep = tk.Frame(pq_card, height=1, bg=p["border"])
        self._pq_sep.grid(row=2, column=0, sticky="ew", padx=16, pady=(4, 8))

        pq_stats = tk.Frame(pq_card, bg=p["bg_panel"])
        pq_stats.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 12))
        pq_stats.columnconfigure(0, weight=1)
        pq_stats.columnconfigure(2, weight=1)
        self._pq_stats = pq_stats
        s0 = tk.Frame(pq_stats, bg=p["bg_panel"])
        s0.grid(row=0, column=0, sticky="w")
        self._pq_s0 = s0
        self._pq_best_lbl = tk.Label(s0, text="Best photos", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._pq_best_lbl.pack(anchor="w")
        self._pq_best_val = tk.Label(s0, textvariable=self._active_best_tot_var, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 15, "bold"))
        self._pq_best_val.pack(anchor="w")
        self._pq_vsep = tk.Frame(pq_stats, width=1, height=34, bg=p["border"])
        self._pq_vsep.grid(row=0, column=1, padx=16)
        s1 = tk.Frame(pq_stats, bg=p["bg_panel"])
        s1.grid(row=0, column=2, sticky="w")
        self._pq_s1 = s1
        self._pq_lp_lbl = tk.Label(s1, text="Landscape / Portrait", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._pq_lp_lbl.pack(anchor="w")
        self._pq_lp_val = tk.Label(s1, textvariable=self._active_lp_var, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 15, "bold"))
        self._pq_lp_val.pack(anchor="w")

        # Bottom Batch Progress + 5-col KPI strip
        bp = StudioCard(root_f)
        bp.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 10))
        bp.columnconfigure(0, weight=1)
        self._act_bp_card = bp

        bph = tk.Frame(bp, bg=p["bg_panel"])
        bph.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 6))
        self._act_bph = bph
        self._act_bp_title = tk.Label(bph, text="Batch progress", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 12, "bold"))
        self._act_bp_title.pack(side="left")
        self._act_bp_pct = tk.Label(bph, textvariable=self._active_batch_pct_var, bg=p["bg_panel"], fg=p["accent_bright"], font=("Segoe UI", 12, "bold"))
        self._act_bp_pct.pack(side="left", padx=(10, 0))
        self._act_det_btn = StudioButton(bph, text="Show details", variant="link", icon_right="chevron_right", icon_size=13, font=("Segoe UI", 9), padx=2, command=self._toggle_active_details)
        self._act_det_btn.pack(side="right")

        self._act_batch_bar = RoundedProgressBar(bp, height=10)
        self._act_batch_bar.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 10))

        self._act_details_drawer = tk.Frame(bp, bg=p["bg_tile"], highlightbackground=p["border"], highlightthickness=1)
        self._act_details_lbl = tk.Label(self._act_details_drawer, textvariable=self._active_details_txt_var, bg=p["bg_tile"], fg=p["fg_muted"], font=("Segoe UI", 9), justify="left", anchor="w")
        self._act_details_lbl.pack(fill="x", padx=14, pady=8)

        kpi = tk.Frame(bp, bg=p["bg_panel"])
        kpi.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 12))
        self._act_kpi = kpi
        self._act_kpi_seps: list[tk.Frame] = []
        self._act_kpi_lbls: list[tuple[tk.Frame, tk.Label, tk.Label]] = []
        for idx, (label, var) in enumerate((
            ("Videos completed", self._active_completed_var),
            ("Frames analyzed", self._active_frames_var),
            ("Speed", self._active_fps_var),
            ("Active time", self._active_time_var),
            ("Est. remaining", self._active_eta_var),
        )):
            col = idx * 2
            kpi.columnconfigure(col, weight=1)
            box = tk.Frame(kpi, bg=p["bg_panel"])
            box.grid(row=0, column=col, sticky="w", padx=(0 if idx == 0 else 8, 8))
            tl = tk.Label(box, text=label, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
            tl.pack(anchor="w")
            vl = tk.Label(box, textvariable=var, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 14, "bold"))
            vl.pack(anchor="w")
            self._act_kpi_lbls.append((box, tl, vl))
            if idx < 4:
                sep = tk.Frame(kpi, width=1, height=34, bg=p["border"])
                sep.grid(row=0, column=col + 1, sticky="ns", padx=8)
                self._act_kpi_seps.append(sep)

        return root_f

    # ------------------------------------------------------------------
    # Navigation & Persistent Footer Bar
    # ------------------------------------------------------------------
    def _switch_tab(self, tab: str) -> None:
        self._current_tab = tab
        # Hide all views without destroying them (preserves all state!)
        for w in (
            self._extractor_idle_view,
            self._extractor_active_view,
            self._gallery_view,
            self._enhancer_window,
            self._tracker_window,
            self._history_window,
        ):
            if w is not None:
                w.grid_remove()

        if tab == "extractor":
            target = (
                self._gallery_view
                if self._extractor_subview == "gallery"
                else (self._extractor_active_view if self._extractor_subview == "active" else self._extractor_idle_view)
            )
            target.grid(row=0, column=0, sticky="nsew")
        elif tab == "enhancer" and self._enhancer_window is not None:
            self._enhancer_window.grid(row=0, column=0, sticky="nsew")
        elif tab == "tracker" and self._tracker_window is not None:
            self._tracker_window.set_source_paths(self._video_paths, batch_id=self._active_batch_id, active_video_path=self._active_video_path)
            self._tracker_window.grid(row=0, column=0, sticky="nsew")
        elif tab == "history" and self._history_window is not None:
            self._history_window.refresh_all()
            self._history_window.grid(row=0, column=0, sticky="nsew")

        self._refresh_nav_styles()
        self._refresh_footer()

    def _refresh_nav_styles(self) -> None:
        p = self._palette
        for key, (tf, ic_lbl, tx_lbl, bar, icon_name) in self._nav_tabs.items():
            active = key == self._current_tab
            fg = p["accent_fg"] if active else p["fg_muted"]
            ic = get_icon(icon_name, 16, fg, master=self.root)
            ic_lbl.configure(image=ic, bg=p["bg_header"])
            ic_lbl._img_ref = ic  # type: ignore[attr-defined]
            tx_lbl.configure(fg=fg, bg=p["bg_header"])
            bar.configure(bg=p["accent_bright"] if active else p["bg_header"])

    def _refresh_footer(self) -> None:
        if not hasattr(self, "_footer_actions"):
            return
        for ch in self._footer_actions.winfo_children():
            ch.destroy()
        c = self._footer_actions
        if self._current_tab == "extractor":
            if self._extractor_subview == "gallery":
                self._gallery_view.build_footer_buttons(c)
            elif self._extractor_subview == "active":
                StudioButton(c, text="Open output folder", icon="folder", pady=7, padx=14, command=self._open_output_folder).pack(side="left", padx=(0, 8))
                if self._is_running:
                    StudioButton(c, text="Cancel", variant="danger", pady=7, padx=14, command=self._cancel_processing).pack(side="left", padx=(0, 8))
                    StudioButton(
                        c,
                        text="Resume" if self._is_paused else "Pause",
                        variant="primary",
                        icon="play" if self._is_paused else "pause",
                        pady=7,
                        padx=18,
                        command=self._toggle_pause,
                    ).pack(side="left")
                else:
                    if self._last_failed_count > 0:
                        StudioButton(c, text=f"Retry {self._last_failed_count} failed", variant="danger", icon="refresh", pady=7, padx=14, command=self._retry_failed_videos).pack(side="left", padx=(0, 8))
                    if self._all_candidates:
                        StudioButton(c, text="Open Review Gallery", icon="image", pady=7, padx=14, command=self._open_gallery).pack(side="left", padx=(0, 8))
                    if self._last_contact_sheet and self._last_contact_sheet.is_file():
                        StudioButton(c, text="Contact sheet", icon="eye", pady=7, padx=14, command=self._open_contact_sheet).pack(side="left", padx=(0, 8))
                    StudioButton(c, text="Back to Extractor", variant="primary", pady=7, padx=16, command=self._back_to_idle_extractor).pack(side="left")
            else:
                StudioButton(c, text="Open output folder", icon="folder", pady=7, padx=14, command=self._open_output_folder).pack(side="left", padx=(0, 8))
                StudioButton(c, text="Start Processing", variant="primary", icon="play", pady=7, padx=18, command=self._start_processing).pack(side="left")
        elif self._current_tab == "enhancer" and self._enhancer_window is not None:
            self._enhancer_window.build_footer_buttons(c)
        elif self._current_tab == "tracker" and self._tracker_window is not None:
            self._tracker_window.build_footer_buttons(c)
        elif self._current_tab == "history" and self._history_window is not None:
            self._history_window.build_footer_buttons(c)

    # ------------------------------------------------------------------
    # Theme Switching (Live Across All 6 Screens)
    # ------------------------------------------------------------------
    def _show_theme_menu(self, _event=None) -> None:
        m = tk.Menu(self.root, tearoff=0)
        for name in THEME_NAMES:
            m.add_command(label=("●  " if name == self._theme_var.get() else "    ") + name, command=lambda n=name: self._apply_theme_by_name(n))
        m.tk_popup(self._theme_pill.winfo_rootx(), self._theme_pill.winfo_rooty() + self._theme_pill.winfo_height())

    def _on_theme_change(self, _event=None) -> None:
        self._apply_theme_by_name(self._theme_var.get())

    def _apply_theme_by_name(self, name: str) -> None:
        self._theme_var.set(name)
        self._active_theme = name
        save_theme_name(name)
        apply_dark_theme(self.root, theme_name=name)
        p = get_theme_palette(name)
        self._palette = p
        enable_dark_titlebar(self.root, caption_hex=p["bg_header"])

        self._hdr.configure(bg=p["bg_header"])
        self._brand.configure(bg=p["bg_header"])
        self._bt.configure(bg=p["bg_header"])
        self._logo_lbl.configure(bg=p["bg_header"], image=get_icon("brand_logo", 28, p["accent_bright"], master=self.root))
        self._brand_name_lbl.configure(bg=p["bg_header"], fg=p["fg_text"])
        self._brand_sub_lbl.configure(bg=p["bg_header"], fg=p["fg_muted"])
        self._brand_sep.configure(bg=p["border"])
        self._theme_sep.configure(bg=p["border"])
        self._nav_frame.configure(bg=p["bg_header"])
        self._theme_pill.configure(bg=p["bg_input"], highlightbackground=p["border"])
        self._theme_icon.configure(bg=p["bg_input"], image=get_icon("palette", 15, p["fg_muted"], master=self.root))
        self._theme_lbl.configure(bg=p["bg_input"], fg=p["fg_text"])
        self._theme_chev.configure(bg=p["bg_input"], image=get_icon("chevron_down", 13, p["fg_muted"], master=self.root))
        self._hdr_divider.configure(bg=p["border"])
        self._ft_divider.configure(bg=p["border"])
        self._content_host.configure(bg=p["bg_root"])
        self._footer.configure(bg=p["bg_header"])
        self._trust.configure(bg=p["bg_header"])
        self._shield_icon.configure(bg=p["bg_header"], image=get_icon("shield_check", 16, p["fg_muted"], master=self.root))
        self._trust_lbl.configure(bg=p["bg_header"], fg=p["fg_muted"])
        self._footer_actions.configure(bg=p["bg_header"])

        # Re-theme Idle Extractor
        self._idle_root.configure(bg=p["bg_root"])
        self._idle_body.configure(bg=p["bg_root"])
        for c in (self._src_card, self._set_card, self._idle_prog_card):
            c.apply_theme(p)
        for frm in (self._src_hdr, self._src_sub_row, self._idle_list_wrap, self._idle_lhdr, self._bot_links, self._sf, self._hdr_s, self._row3, self._row8, self._out_r, self._idle_ptop, self._idle_psub):
            frm.configure(bg=p["bg_panel"])
        self._src_title.configure(bg=p["bg_panel"], fg=p["fg_text"])
        self._src_cnt_lbl.configure(bg=p["bg_panel"], fg=p["fg_muted"])
        self._src_crumb_icon.configure(bg=p["bg_panel"], image=get_icon("folder", 14, p["fg_muted"], master=self.root))
        self._src_crumb_lbl.configure(bg=p["bg_panel"], fg=p["fg_muted"])
        for lbl in self._idle_col_lbls:
            lbl.configure(bg=p["bg_panel"], fg=p["fg_muted"])
        self._lnk_sep1.configure(bg=p["bg_panel"], fg=p["fg_dim"])
        self._set_icon.configure(bg=p["bg_panel"], image=get_icon("sliders", 17, p["fg_text"], master=self.root))
        self._set_title.configure(bg=p["bg_panel"], fg=p["fg_text"])
        self._exp_title.configure(bg=p["bg_panel"], fg=p["fg_text"])
        for lbl in (self._lbl_pm, self._lbl_an, self._lbl_ppv, self._lbl_mg, self._lbl_res, self._lbl_ori, self._lbl_fmt, self._lbl_q, self._lbl_out, self._idle_status_lbl, self._idle_cnt_lbl):
            lbl.configure(bg=p["bg_panel"], fg=p["fg_muted"])
        self._idle_bp_title.configure(bg=p["bg_panel"], fg=p["fg_text"])
        for sep in (self._set_sep1, self._set_sep2):
            sep.configure(bg=p["border"])
        for btn in (self._add_folder_btn, self._add_videos_btn, self._clear_list_btn, self._lnk_folder, self._lnk_retry, self._lnk_gallery, self._lnk_sheet, self._adv_btn, self._browse_out_btn, self._idle_det_btn):
            btn.apply_theme(p)
        self._analysis_seg.apply_theme(p)
        self._orient_seg.apply_theme(p)
        self._idle_scroll.apply_theme(p)
        self._set_scroll.apply_theme(p)
        self._idle_bar.apply_theme(p)
        self._render_idle_video_list()

        # Re-theme Active Processing
        self._act_root.configure(bg=p["bg_root"])
        self._act_sub.configure(bg=p["bg_root"])
        self._act_title.configure(bg=p["bg_root"], fg=p["fg_text"])
        self._act_status_lbl.configure(bg=p["bg_root"], fg=p["accent_bright"])
        self._act_crumb_wrap.configure(bg=p["bg_root"])
        self._act_crumb_icon.configure(bg=p["bg_root"], image=get_icon("folder", 14, p["fg_muted"], master=self.root))
        self._act_crumb_lbl.configure(bg=p["bg_root"], fg=p["fg_muted"])
        self._act_body.configure(bg=p["bg_root"])
        for c in (self._cv_card, self._pq_card, self._act_bp_card):
            c.apply_theme(p)
        for frm in (self._cvh, self._cvm, self._cvf, self._pqh, self._pq_stats, self._pq_s0, self._pq_s1, self._act_bph, self._act_kpi):
            frm.configure(bg=p["bg_panel"])
        self._cv_title.configure(bg=p["bg_panel"], fg=p["fg_text"])
        self._cv_cnt_lbl.configure(bg=p["bg_panel"], fg=p["fg_text"])
        self._cv_name_lbl.configure(bg=p["bg_panel"], fg=p["fg_text"])
        self._cv_pct_lbl.configure(bg=p["bg_panel"], fg=p["fg_text"])
        self._cv_frames_lbl.configure(bg=p["bg_panel"], fg=p["fg_muted"])
        self._cv_mode_lbl.configure(bg=p["bg_panel"], fg=p["fg_muted"])
        self._pq_title.configure(bg=p["bg_panel"], fg=p["fg_text"])
        self._pq_cnt_lbl.configure(bg=p["bg_panel"], fg=p["fg_muted"])
        self._pq_best_lbl.configure(bg=p["bg_panel"], fg=p["fg_muted"])
        self._pq_best_val.configure(bg=p["bg_panel"], fg=p["fg_text"])
        self._pq_lp_lbl.configure(bg=p["bg_panel"], fg=p["fg_muted"])
        self._pq_lp_val.configure(bg=p["bg_panel"], fg=p["fg_text"])
        self._pq_sep.configure(bg=p["border"])
        self._pq_vsep.configure(bg=p["border"])
        self._act_bp_title.configure(bg=p["bg_panel"], fg=p["fg_text"])
        self._act_bp_pct.configure(bg=p["bg_panel"], fg=p["accent_bright"])
        self._act_det_btn.apply_theme(p)
        self._act_details_drawer.configure(bg=p["bg_tile"], highlightbackground=p["border"])
        self._act_details_lbl.configure(bg=p["bg_tile"], fg=p["fg_muted"])
        for box, tl, vl in self._act_kpi_lbls:
            box.configure(bg=p["bg_panel"])
            tl.configure(bg=p["bg_panel"], fg=p["fg_muted"])
            vl.configure(bg=p["bg_panel"], fg=p["fg_text"])
        for sep in self._act_kpi_seps:
            sep.configure(bg=p["border"])
        self._active_canvas.configure(bg=p["canvas_bg"])
        self._vid_bar.apply_theme(p)
        self._act_batch_bar.apply_theme(p)
        self._pq_scroll.apply_theme(p)
        self._render_active_queue()

        # Re-theme sibling views
        self._gallery_view.apply_theme(p)
        if self._enhancer_window is not None:
            self._enhancer_window.apply_theme(p)
        if self._tracker_window is not None:
            self._tracker_window.apply_theme(p)
        if self._history_window is not None:
            self._history_window.apply_theme(p)

        self._refresh_nav_styles()
        self._refresh_footer()

    # ------------------------------------------------------------------
    # Compatibility Navigation & Toggle Methods (for existing tests)
    # ------------------------------------------------------------------
    def _open_history(self) -> None:
        self._switch_tab("history")

    def _open_enhancer(self) -> None:
        self._switch_tab("enhancer")

    def _open_tracker(self) -> None:
        self._switch_tab("tracker")

    def _open_gallery(self) -> None:
        self._extractor_subview = "gallery"
        if self._all_candidates:
            self._gallery_view.set_candidates(
                self._all_candidates,
                self._last_output_dir,
                export_format=str(self._last_export_settings.get("export_format", self._format_var.get())),
                jpeg_quality=int(self._last_export_settings.get("jpeg_quality", self._jpeg_quality_var.get())),
                output_resolution_mode=str(self._last_export_settings.get("output_resolution_mode", self._res_mode_var.get())),
                export_orientation=str(self._last_export_settings.get("export_orientation", self._orient_var.get())),
                custom_width=int(self._last_export_settings.get("custom_width", self._custom_w_var.get())),
                custom_height=int(self._last_export_settings.get("custom_height", self._custom_h_var.get())),
                subtle_sharpen=bool(self._last_export_settings.get("subtle_sharpen", self._subtle_sharpen_var.get())),
            )
        self._switch_tab("extractor")

    def _back_from_gallery(self) -> None:
        self._extractor_subview = "active" if (self._is_running or self._all_candidates) else "idle"
        self._switch_tab("extractor")

    def _back_to_idle_extractor(self) -> None:
        self._extractor_subview = "idle"
        self._switch_tab("extractor")

    def _toggle_alt_stats(self) -> None:
        self._alt_stats_visible = not self._alt_stats_visible
        self._active_details_open = self._alt_stats_visible
        if self._alt_stats_visible:
            self._idle_det_btn.configure_btn(icon_right="chevron_down")
            self._act_details_drawer.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 10))
            self._act_det_btn.configure_btn(icon_right="chevron_down")
        else:
            self._idle_det_btn.configure_btn(icon_right="chevron_right")
            self._act_details_drawer.grid_remove()
            self._act_det_btn.configure_btn(icon_right="chevron_right")

    def _toggle_active_details(self) -> None:
        self._toggle_alt_stats()

    def _toggle_advanced(self) -> None:
        self._adv_open = not self._adv_open
        if self._adv_open:
            self._adv_frame.grid(row=10, column=0, columnspan=2, sticky="ew", padx=16, pady=(0, 6))
            self._adv_btn.configure_btn(icon="chevron_down")
        else:
            self._adv_frame.grid_remove()
            self._adv_btn.configure_btn(icon="chevron_right")

    def _on_mode_disp_change(self, _e=None) -> None:
        self._mode_var.set(_MODE_DISPLAY_TO_VAL.get(self._mode_disp_var.get(), MODE_AUTO))

    def _on_res_disp_change(self, _e=None) -> None:
        self._res_mode_var.set(_RES_DISPLAY_TO_VAL.get(self._res_disp_var.get(), RES_2X_UHD))

    # ------------------------------------------------------------------
    # Source Video Management
    # ------------------------------------------------------------------
    def _show_add_videos_menu(self) -> None:
        m = tk.Menu(self.root, tearoff=0)
        m.add_command(label="Select Single Video...", command=self._add_single_video)
        m.add_command(label="Select Multiple Videos...", command=self._add_multiple_videos)
        m.tk_popup(self._add_videos_btn.winfo_rootx(), self._add_videos_btn.winfo_rooty() + self._add_videos_btn.winfo_height())

    def _add_single_video(self) -> None:
        f = filedialog.askopenfilename(parent=self.root, title="Select Video", filetypes=[("Videos", "*.mov *.mp4 *.m4v *.mkv *.avi *.mts *.m2ts"), ("All files", "*.*")])
        if f:
            self._append_videos([Path(f)])

    def _add_multiple_videos(self) -> None:
        fs = filedialog.askopenfilenames(parent=self.root, title="Select Multiple Videos", filetypes=[("Videos", "*.mov *.mp4 *.m4v *.mkv *.avi *.mts *.m2ts"), ("All files", "*.*")])
        if fs:
            self._append_videos([Path(f) for f in fs])

    def _add_folder(self) -> None:
        d = filedialog.askdirectory(parent=self.root, title="Select Folder Containing Videos")
        if d:
            vids = discover_videos([d])
            if not vids:
                messagebox.showinfo("No Videos", f"No supported video files found in:\n{d}", parent=self.root)
                return
            self._append_videos(vids)

    def _clear_list(self) -> None:
        if self._is_running:
            return
        self._video_paths.clear()
        self._queue_statuses.clear()
        self._src_count_var.set("0 videos")
        self._src_crumb_var.set("No folder selected")
        self._idle_progress_right_var.set("0 of 0 videos")
        self._render_idle_video_list()

    def _append_videos(self, raw_paths: list[Path]) -> None:
        existing_keys = {str(p.resolve()).lower() for p in self._video_paths}
        unique_new: list[Path] = []
        for p in raw_paths:
            k = str(p.resolve()).lower()
            if k not in existing_keys:
                existing_keys.add(k)
                unique_new.append(p)
        if not unique_new:
            return

        # Fingerprint duplicate check against history
        if len(unique_new) == 1:
            analysis = self._history.analyze_batch_duplicates(unique_new, self._video_paths)
            if analysis.already_processed or analysis.previously_failed:
                item = (analysis.already_processed or analysis.previously_failed)[0]
                dlg = SingleDuplicateDialog(self.root, item)
                self.root.wait_window(dlg)
                if dlg.decision == "skip":
                    return
                to_add = unique_new
            else:
                to_add = unique_new
        else:
            analysis = self._history.analyze_batch_duplicates(unique_new, self._video_paths)
            if analysis.already_processed or analysis.previously_failed:
                dlg = BulkDuplicateSummaryDialog(self.root, analysis)
                self.root.wait_window(dlg)
                if dlg.decision == "cancel":
                    return
                if dlg.decision == "skip_dups":
                    to_add = [it.video_path for it in analysis.new_items]
                elif dlg.decision == "retry_failed":
                    to_add = [it.video_path for it in analysis.new_items + analysis.previously_failed]
                else:
                    to_add = unique_new
            else:
                to_add = unique_new

        for p in to_add:
            k = str(p).lower()
            self._video_paths.append(p)
            self._queue_statuses[k] = "Ready"
            if k not in self._video_meta_cache and p.is_file():
                try:
                    m = probe_video(p)
                    self._video_meta_cache[k] = (m.duration_sec, m.width, m.height)
                except Exception:
                    self._video_meta_cache[k] = (0.0, 0, 0)

        self._src_count_var.set(f"{len(self._video_paths)} video{'s' if len(self._video_paths) != 1 else ''}")
        self._idle_progress_right_var.set(f"0 of {len(self._video_paths)} videos")
        if self._video_paths:
            parent = self._video_paths[0].parent
            self._src_crumb_var.set(f"{parent.parent.name}  /  {parent.name}" if parent.parent.name else str(parent))
        self._render_idle_video_list()
        self._render_active_queue()

    def _render_idle_video_list(self) -> None:
        p = self._palette
        inner = self._idle_scroll.inner
        for ch in inner.winfo_children():
            ch.destroy()

        if not self._video_paths:
            tk.Label(inner, text="No source videos added yet.\nClick 'Add folder' or 'Add videos' to begin.", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 10), pady=48).pack()
            self._lnk_gallery.pack_forget()
            self._lnk_sheet.pack_forget()
            return

        for idx, vp in enumerate(self._video_paths):
            k = str(vp).lower()
            is_sel = idx == self._selected_queue_idx
            bg = p["bg_selected"] if is_sel else p["bg_panel"]
            rf = tk.Frame(inner, bg=bg, cursor="hand2")
            rf.pack(fill="x", padx=4, pady=2)
            rf.columnconfigure(0, weight=1)

            left_blk = tk.Frame(rf, bg=bg)
            left_blk.grid(row=0, column=0, sticky="w", padx=(8, 6), pady=7)
            tl = tk.Label(left_blk, bg=bg, bd=0)
            tl.pack(side="left", padx=(0, 12))

            def _apply(ph: ImageTk.PhotoImage, target=tl) -> None:
                try:
                    if target.winfo_exists():
                        target.configure(image=ph)
                        target._img_ref = ph  # type: ignore[attr-defined]
                except Exception:
                    pass

            ph = self._thumb_loader.request(vp, 112, 62, _apply, is_video=True, radius=6)
            tl.configure(image=ph)

            dur, vw, vh = self._video_meta_cache.get(k, (0.0, 0, 0))
            meta = tk.Frame(left_blk, bg=bg)
            meta.pack(side="left")
            tk.Label(meta, text=vp.name, bg=bg, fg=p["fg_text"], font=("Segoe UI", 10, "bold"), anchor="w").pack(anchor="w")
            res_txt = f"{vw} × {vh}" if vw > 0 and vh > 0 else "Video"
            tk.Label(meta, text=res_txt, bg=bg, fg=p["fg_muted"], font=("Segoe UI", 9), anchor="w").pack(anchor="w")

            tk.Label(rf, text=_fmt_mmss(dur), bg=bg, fg=p["fg_muted"], font=("Segoe UI", 10), width=10).grid(row=0, column=1)
            st = self._queue_statuses.get(k, "Ready")
            scol = p["success"] if st in ("Ready", "Completed") else (p["danger"] if st == "Failed" else p["accent_fg"])
            tk.Label(rf, text=f"●  {st}", bg=bg, fg=scol, font=("Segoe UI", 9, "bold"), width=12, anchor="w").grid(row=0, column=2, sticky="w")

            for w in (rf, left_blk, meta, tl):
                w.bind("<ButtonRelease-1>", lambda _e, i=idx: self._select_idle_row(i))
            if not is_sel:
                tk.Frame(inner, height=1, bg=p["border"]).pack(fill="x", padx=12)

        if self._all_candidates:
            self._lnk_gallery.pack(side="right", padx=(10, 0))
        if self._last_contact_sheet and self._last_contact_sheet.is_file():
            self._lnk_sheet.pack(side="right", padx=(10, 0))

    def _select_idle_row(self, idx: int) -> None:
        self._selected_queue_idx = idx
        self._render_idle_video_list()

    def _render_active_queue(self) -> None:
        p = self._palette
        inner = self._pq_scroll.inner
        for ch in inner.winfo_children():
            ch.destroy()

        for vp in self._video_paths:
            k = str(vp).lower()
            st = self._queue_statuses.get(k, "Pending")
            is_act = (self._active_video_path is not None and str(self._active_video_path).lower() == k) or st == "Processing"
            bg = p["bg_selected"] if is_act else p["bg_panel"]
            bd = p["accent_bright"] if is_act else p["bg_panel"]
            rf = tk.Frame(inner, bg=bg, highlightbackground=bd, highlightthickness=1)
            rf.pack(fill="x", padx=6, pady=2)
            rf.columnconfigure(1, weight=1)

            tl = tk.Label(rf, bg=bg, bd=0)
            tl.grid(row=0, column=0, padx=(8, 10), pady=6)

            def _apply(ph: ImageTk.PhotoImage, target=tl) -> None:
                try:
                    if target.winfo_exists():
                        target.configure(image=ph)
                        target._img_ref = ph  # type: ignore[attr-defined]
                except Exception:
                    pass

            ph = self._thumb_loader.request(vp, 76, 42, _apply, is_video=True, radius=5)
            tl.configure(image=ph)
            tk.Label(rf, text=vp.name, bg=bg, fg=p["fg_text"], font=("Segoe UI", 9, "bold"), anchor="w").grid(row=0, column=1, sticky="w")

            if st == "Completed":
                ic_n, scol = "check_filled", p["success"]
            elif st == "Processing":
                ic_n, scol = "spinner", p["accent_bright"]
            elif st == "Failed":
                ic_n, scol = "alert_circle", p["danger"]
            else:
                ic_n, scol = "clock_circle", p["fg_muted"]
            ic = get_icon(ic_n, 16, scol, master=self.root)
            st_f = tk.Frame(rf, bg=bg)
            st_f.grid(row=0, column=2, sticky="e", padx=(6, 10))
            il = tk.Label(st_f, bg=bg, image=ic)
            il._img_ref = ic  # type: ignore[attr-defined]
            il.pack(side="left", padx=(0, 6))
            tk.Label(st_f, text=st, bg=bg, fg=p["fg_text"] if is_act else p["fg_muted"], font=("Segoe UI", 9)).pack(side="left")

    def _render_active_preview(self) -> None:
        cv_w = self._active_canvas
        cv_w.delete("all")
        cw = max(120, cv_w.winfo_width())
        ch = max(120, cv_w.winfo_height())
        if self._active_preview_rgb is None:
            cv_w.create_text(cw // 2, ch // 2, text="Waiting for decoded frame...", fill=self._palette["fg_muted"], font=("Segoe UI", 10))
            return
        rgb = self._active_preview_rgb
        ih, iw = rgb.shape[:2]
        sc = min(cw / max(1.0, float(iw)), ch / max(1.0, float(ih)))
        dw, dh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
        pil = Image.fromarray(rgb).resize((dw, dh), Image.Resampling.LANCZOS)
        self._active_preview_photo = ImageTk.PhotoImage(pil, master=cv_w)
        cv_w.create_image(cw // 2, ch // 2, image=self._active_preview_photo, anchor="center")

    # ------------------------------------------------------------------
    # Dialogs & Settings
    # ------------------------------------------------------------------
    def _select_output(self) -> None:
        d = filedialog.askdirectory(parent=self.root, title="Select Output Folder")
        if d:
            self._output_var.set(d)

    def _open_output_folder(self) -> None:
        out = Path(self._output_var.get().strip() or str(DEFAULT_OUTPUT_DIR))
        out.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(out))
        except Exception:
            webbrowser.open(out.as_uri())

    def _open_contact_sheet(self) -> None:
        if self._last_contact_sheet and self._last_contact_sheet.is_file():
            webbrowser.open(self._last_contact_sheet.as_uri())
        else:
            messagebox.showinfo("Contact Sheet", "No contact sheet generated yet.", parent=self.root)

    def _open_roi(self) -> None:
        if not self._video_paths:
            messagebox.showinfo("Add Video First", "Add a source video first to draw a foreground ROI.", parent=self.root)
            return
        dlg = _ROISelectorDialog(self.root, self._video_paths[0], self._manual_roi)
        self.root.wait_window(dlg)
        if dlg.applied:
            self._manual_roi = dlg.roi
            self._roi_status_var.set("Custom ROI set" if dlg.roi else "Full frame (auto)")

    def _open_weights(self) -> None:
        base = self._custom_weights or MODE_WEIGHTS.get(self._mode_var.get(), MODE_WEIGHTS["Portrait"])
        dlg = _WeightsDialog(self.root, dict(base))
        self.root.wait_window(dlg)
        if dlg.result is not None:
            self._custom_weights = dlg.result

    # ------------------------------------------------------------------
    # Processing Pipeline Lifecycle (Active Processing Screen 6)
    # ------------------------------------------------------------------
    def _build_config(self) -> ExtractionConfig:
        return ExtractionConfig(
            mode=self._mode_var.get(),
            num_best=max(1, int(self._count_var.get())),
            num_alternatives=max(0, int(self._alt_count_var.get())),
            min_time_sep_sec=max(0.1, float(self._min_sep_var.get())),
            analysis_mode=self._analysis_var.get(),
            export_format=self._format_var.get(),
            jpeg_quality=max(98, min(100, int(self._jpeg_quality_var.get()))),
            output_resolution_mode=self._res_mode_var.get(),
            export_orientation=self._orient_var.get(),
            custom_width=max(320, int(self._custom_w_var.get())),
            custom_height=max(240, int(self._custom_h_var.get())),
            subtle_sharpen=bool(self._subtle_sharpen_var.get()),
            manual_roi=self._manual_roi,
            custom_weights=self._custom_weights,
            output_dir=Path(self._output_var.get().strip() or str(DEFAULT_OUTPUT_DIR)),
        )

    def _start_processing(self) -> None:
        if self._is_running:
            return
        if not self._video_paths:
            messagebox.showwarning("No Videos", "Add at least one source video or folder first.", parent=self.root)
            return

        cfg = self._build_config()
        videos = list(self._video_paths)
        self._last_output_dir = cfg.output_dir
        self._last_export_settings = {
            "export_format": cfg.export_format,
            "jpeg_quality": cfg.jpeg_quality,
            "output_resolution_mode": cfg.output_resolution_mode,
            "export_orientation": cfg.export_orientation,
            "custom_width": cfg.custom_width,
            "custom_height": cfg.custom_height,
            "subtle_sharpen": cfg.subtle_sharpen,
        }

        self._pause_event.clear()
        self._cancel_event.clear()
        self._drive_wait_ctrl.reset()
        self._drive_banner.grid_forget()
        self._drive_banner_visible = False

        self._is_running = True
        self._is_paused = False
        self._run_started_mono = time.monotonic()
        self._batch_started_wall_dt = datetime.now()
        self._pause_started_mono = None
        self._paused_total_sec = 0.0
        self._final_elapsed_sec = None
        self._final_paused_sec = None
        self._overall_fraction = 0.0
        self._video_fraction = 0.0
        self._current_eta_sec = None
        self._all_candidates.clear()
        self._last_failed_count = 0

        for vp in videos:
            self._queue_statuses[str(vp).lower()] = "Pending"
        self._active_status_badge_var.set("●  Running")
        self._active_completed_var.set(f"0 / {len(videos)}")
        self._active_frames_var.set("0")
        self._active_fps_var.set("0.0 FPS")
        self._active_time_var.set("00:00:00")
        self._active_eta_var.set("--:--:--")
        self._active_batch_pct_var.set("0%")
        self._active_best_tot_var.set("0")
        self._active_lp_var.set("0 / 0")
        self._act_batch_bar.set_value(0.0)
        self._vid_bar.set_value(0.0)

        # Auto-switch nested Extractor subview to Screen 6 (Active Processing)
        self._extractor_subview = "active"
        self._switch_tab("extractor")
        self._render_active_queue()

        batch_rec = self._history.create_batch_record(
            total_videos_selected=len(videos),
            selected_mode=cfg.mode,
            output_folder=cfg.output_dir,
            settings=self._last_export_settings,
            parent_batch_id=self._active_parent_batch_id,
        )
        self._active_batch_id = batch_rec.batch_id
        self._active_parent_batch_id = ""

        def _on_preview(rgb_small: np.ndarray, vname: str, f_idx: int) -> None:
            if self._is_destroyed:
                return
            try:
                if self._preview_queue.full():
                    try:
                        self._preview_queue.get_nowait()
                    except queue.Empty:
                        pass
                self._preview_queue.put_nowait((rgb_small, vname, f_idx))
            except Exception:
                pass

        def worker() -> None:
            pipeline = FramePickPipeline(
                config=cfg,
                pause_event=self._pause_event,
                cancel_event=self._cancel_event,
                progress_callback=lambda upd: None if self._is_destroyed else self._ui_queue.put(("progress", upd)),
                preview_callback=_on_preview,
                drive_monitor=self._drive_monitor,
                drive_wait_controller=self._drive_wait_ctrl,
                batch_id=batch_rec.batch_id,
                history_store=self._history,
            )
            try:
                res_list, master_sheet = pipeline.process_batch(videos)
                if not self._is_destroyed:
                    self._ui_queue.put(("done", (res_list, master_sheet, batch_rec.batch_id)))
            except Exception as exc:
                if not self._is_destroyed:
                    self._ui_queue.put(("error", str(exc)))
            finally:
                pipeline.close()

        self._worker = threading.Thread(target=worker, daemon=True)
        self._worker.start()

    def _current_paused_sec(self) -> float:
        if self._final_paused_sec is not None:
            return self._final_paused_sec
        extra = 0.0
        if self._is_paused and self._pause_started_mono is not None:
            extra = max(0.0, time.monotonic() - self._pause_started_mono)
        return max(0.0, self._paused_total_sec + extra)

    def _active_elapsed_sec(self) -> float:
        if self._final_elapsed_sec is not None:
            return self._final_elapsed_sec
        if self._run_started_mono is None:
            return 0.0
        now_mono = (
            self._pause_started_mono
            if (self._is_paused and self._pause_started_mono is not None)
            else time.monotonic()
        )
        return max(0.0, (now_mono - self._run_started_mono) - self._paused_total_sec)

    def _toggle_pause(self) -> None:
        if not self._is_running:
            return
        if self._is_paused:
            if self._pause_started_mono is not None:
                self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_mono)
                self._pause_started_mono = None
            self._is_paused = False
            self._pause_event.clear()
            self._active_status_badge_var.set("●  Running")
        else:
            self._pause_started_mono = time.monotonic()
            self._is_paused = True
            self._pause_event.set()
            self._active_status_badge_var.set("●  Paused")
        self._refresh_footer()

    def _cancel_processing(self) -> None:
        if not self._is_running:
            return
        if self._is_paused and self._pause_started_mono is not None:
            self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_mono)
            self._pause_started_mono = None
            self._is_paused = False
        self._cancel_event.set()
        self._pause_event.clear()
        self._active_status_badge_var.set("●  Cancelling...")
        self._refresh_footer()

    def _drive_retry(self) -> None:
        self._drive_wait_ctrl.request_retry()

    def _drive_skip(self) -> None:
        self._drive_wait_ctrl.request_skip()

    def _drive_change_source(self) -> None:
        f = filedialog.askopenfilename(parent=self.root, title="Locate Source Video")
        if f:
            self._drive_wait_ctrl.request_change_source(Path(f))

    def _queue_from_tracker(self, paths: list[Path], reason: str, parent_batch_id: Optional[str]) -> None:
        self._video_paths = list(paths)
        self._queue_statuses = {str(p).lower(): "Ready" for p in paths}
        self._active_parent_batch_id = parent_batch_id or ""
        self._src_count_var.set(f"{len(paths)} video{'s' if len(paths) != 1 else ''}")
        self._idle_progress_right_var.set(f"0 of {len(paths)} videos")
        self._extractor_subview = "idle"
        self._switch_tab("extractor")
        self._render_idle_video_list()

    def _process_single_from_history(self, path: Path) -> None:
        self._video_paths = [path]
        self._queue_statuses = {str(path).lower(): "Ready"}
        self._src_count_var.set("1 video")
        self._extractor_subview = "idle"
        self._switch_tab("extractor")
        self._render_idle_video_list()

    def _retry_failed_videos(self) -> None:
        unresolved = self._history.get_unresolved_failed_videos(batch_id=self._last_failed_batch_id)
        if not unresolved:
            messagebox.showinfo("Retry Failed", "No unresolved failed videos found.", parent=self.root)
            return
        paths = [Path(r.source_path) for r in unresolved if Path(r.source_path).is_file()]
        if not paths:
            messagebox.showwarning("Sources Offline", "Previously failed video source files are currently unavailable.", parent=self.root)
            return
        self._queue_from_tracker(paths, "Retry Failed Only", self._last_failed_batch_id)

    def _check_incomplete_batches_on_launch(self) -> None:
        try:
            items = self._history.list_incomplete_batches(limit=3)
        except Exception:
            return
        if not items:
            return
        info = items[0]
        dlg = IncompleteBatchRecoveryDialog(self.root, info)
        self.root.wait_window(dlg)
        if dlg.decision == "resume":
            paths = [Path(p) for p in info.remaining_paths if Path(p).is_file()]
            if paths:
                self._queue_from_tracker(paths, "Resume Incomplete Batch", info.batch.batch_id)
        elif dlg.decision == "details":
            _BatchDetailsDialog(self.root, info.batch)

    def _tick_timer(self) -> None:
        if self._is_destroyed:
            return
        if self._is_running:
            self._active_time_var.set(_fmt_hms(self._active_elapsed_sec()))
            if self._current_eta_sec is not None:
                self._active_eta_var.set(_fmt_eta(self._current_eta_sec))
        if not self._is_destroyed and self.root.winfo_exists():
            if self._tick_after_id is not None:
                try:
                    self.root.after_cancel(self._tick_after_id)
                except Exception:
                    pass
            self._tick_after_id = self.root.after(250, self._tick_timer)

    def _poll_queue(self) -> None:
        if self._is_destroyed:
            return
        # Drain latest throttled preview frame (drop stale!)
        latest_prev = None
        while True:
            try:
                latest_prev = self._preview_queue.get_nowait()
            except queue.Empty:
                break
        if latest_prev is not None:
            rgb_small, _vn, _fi = latest_prev
            self._active_preview_rgb = rgb_small
            if self._current_tab == "extractor" and self._extractor_subview == "active":
                self._render_active_preview()

        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "progress":
                    self._handle_progress(payload)
                elif kind == "done":
                    self._handle_batch_done(*payload)
                elif kind == "error":
                    self._handle_batch_error(str(payload))
        except queue.Empty:
            pass

        if not self._is_destroyed and self.root.winfo_exists():
            if self._poll_after_id is not None:
                try:
                    self.root.after_cancel(self._poll_after_id)
                except Exception:
                    pass
            self._poll_after_id = self.root.after(100, self._poll_queue)

    def _handle_progress(self, upd: ProgressUpdate) -> None:
        self._overall_fraction = float(upd.overall_fraction)
        self._video_fraction = float(upd.video_fraction or 0.0)
        self._current_eta_sec = upd.eta_sec

        self._active_vid_count_var.set(f"{upd.video_index} of {upd.total_videos}")
        self._active_vid_name_var.set(upd.current_video_name)
        pct_v = int(round(max(0.0, min(1.0, self._video_fraction)) * 100))
        if upd.total_frames_in_video > 0 and pct_v == 0:
            pct_v = int(round(min(100.0, (upd.frame_in_video / float(upd.total_frames_in_video)) * 100.0)))
        self._active_vid_pct_var.set(f"{pct_v}%")
        self._vid_bar.set_value(pct_v / 100.0)
        self._active_vid_frames_var.set(f"{upd.frame_in_video:,} of {upd.total_frames_in_video:,} frames" if upd.total_frames_in_video else f"{upd.frame_in_video:,} frames")
        mode_txt = f"Auto Detect · {upd.detected_mode}" if upd.detected_mode else (upd.selected_mode or self._mode_var.get())
        self._active_vid_mode_var.set(mode_txt)

        bpct = int(round(max(0.0, min(1.0, self._overall_fraction)) * 100))
        self._active_batch_pct_var.set(f"{bpct}%")
        self._act_batch_bar.set_value(self._overall_fraction)
        self._active_completed_var.set(f"{upd.videos_completed} / {upd.total_videos}")
        self._active_frames_var.set(f"{upd.total_frames_analyzed:,}")
        self._active_fps_var.set(f"{upd.processing_fps:.1f} FPS")
        self._active_best_tot_var.set(str(upd.best_landscape_exported + upd.best_portrait_exported))
        self._active_lp_var.set(f"{upd.best_landscape_exported} / {upd.best_portrait_exported}")

        self._paused_dur_var.set(
            f"{_fmt_hms(upd.paused_duration_sec)} / {_fmt_hms(upd.sleep_duration_sec)} / {_fmt_hms(upd.drive_wait_duration_sec)}"
        )
        self._active_details_txt_var.set(
            f"Queue Progress: {upd.queue_progress_pct:.1f}%   •   Success Rate: {upd.success_rate_pct:.1f}%   •   "
            f"Paused: {_fmt_hms(upd.paused_duration_sec)}   •   Sleep: {_fmt_hms(upd.sleep_duration_sec)}   •   "
            f"Drive Wait: {_fmt_hms(upd.drive_wait_duration_sec)}   •   "
            f"Alternatives: {upd.alt_landscape_exported}L / {upd.alt_portrait_exported}P   •   "
            f"Failed: {upd.failed_videos}"
        )

        # Always-visible drive wait alert banner
        if upd.drive_wait_message:
            self._drive_alert_var.set(upd.drive_wait_message)
            if not self._drive_banner_visible:
                self._drive_banner.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 8))
                self._drive_banner_visible = True
            self._active_status_badge_var.set("●  Waiting for drive")
        elif self._drive_banner_visible:
            self._drive_banner.grid_forget()
            self._drive_banner_visible = False
            self._active_status_badge_var.set("●  Running" if not self._is_paused else "●  Paused")

        # Update queue statuses
        for vp in self._video_paths:
            if vp.name == upd.current_video_name:
                self._active_video_path = vp
                if self._queue_statuses.get(str(vp).lower()) != "Completed":
                    self._queue_statuses[str(vp).lower()] = "Processing"
                break
        if upd.stage == "video_done":
            for vp in self._video_paths:
                if vp.name == upd.current_video_name:
                    self._queue_statuses[str(vp).lower()] = "Failed" if upd.error_category else "Completed"
        self._render_active_queue()

    def _handle_batch_done(self, results: list[VideoExtractionResult], master_sheet: Optional[Path], batch_id: str) -> None:
        self._final_elapsed_sec = self._active_elapsed_sec()
        self._final_paused_sec = self._current_paused_sec()
        self._is_running = False
        self._is_paused = False
        self._active_video_path = None
        if self._drive_banner_visible:
            self._drive_banner.grid_forget()
            self._drive_banner_visible = False

        self._all_candidates.clear()
        failed = 0
        completed = 0
        for r in results:
            k = str(r.video_path).lower()
            if r.error_message:
                failed += 1
                self._queue_statuses[k] = "Failed"
            else:
                completed += 1
                self._queue_statuses[k] = "Completed"
                self._all_candidates.extend(r.best_candidates)
                self._all_candidates.extend(r.alt_candidates)

        self._last_contact_sheet = master_sheet
        self._last_failed_count = failed
        self._last_failed_batch_id = batch_id if failed > 0 else None
        self._render_active_queue()
        self._render_idle_video_list()

        if self._cancel_event.is_set():
            self._active_status_badge_var.set(f"●  Cancelled ({completed}/{len(results)})")
            self._act_status_lbl.configure(fg=self._palette["warning"])
        elif failed > 0:
            self._active_status_badge_var.set(f"●  Completed With Errors — {completed} of {len(results)} succeeded, {failed} failed")
            self._act_status_lbl.configure(fg=self._palette["danger"])
        else:
            self._active_status_badge_var.set(f"●  Completed ({completed} of {len(results)})")
            self._act_status_lbl.configure(fg=self._palette["success"])
            self._act_batch_bar.set_value(1.0)
            self._active_batch_pct_var.set("100%")
        self._active_eta_var.set("00:00:00")
        self._refresh_footer()

    def _handle_batch_error(self, err: str) -> None:
        self._final_elapsed_sec = self._active_elapsed_sec()
        self._final_paused_sec = self._current_paused_sec()
        self._is_running = False
        self._is_paused = False
        self._active_status_badge_var.set(f"●  Error: {err}")
        self._act_status_lbl.configure(fg=self._palette["danger"])
        self._refresh_footer()

    def _on_close(self) -> None:
        if self._is_running:
            if not messagebox.askyesno("Quit FramePick AI", "A processing batch is running. Cancel and close?", parent=self.root):
                return
            self._cancel_event.set()
            self._pause_event.clear()
        self.shutdown()
        self.root.destroy()

    def shutdown(self) -> None:
        self._is_destroyed = True
        self._cancel_event.set()
        self._pause_event.clear()
        for aid in (self._poll_after_id, self._tick_after_id):
            if aid is not None:
                try:
                    self.root.after_cancel(aid)
                except Exception:
                    pass
        self._poll_after_id = None
        self._tick_after_id = None
        self._thumb_loader.close()
        for view in (self._enhancer_window, self._tracker_window, self._history_window, self._gallery_view):
            if view is not None:
                try:
                    view.shutdown()
                except Exception:
                    pass

    def run(self) -> None:
        self.root.mainloop()
