"""Main dark-themed desktop application window for FramePick AI.

Automated primary workflow: Select Folder -> Start Processing -> Export Best Photos.
No reference photos, no comparison with existing photos, no manual approval gate.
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
    OUTPUT_RESOLUTION_MODES,
    PHOTOGRAPHY_MODES,
    RES_2X_UHD,
    RES_CUSTOM,
    WEIGHT_KEYS,
    ExtractionConfig,
)
from framepick.drive_monitor import DriveMonitor, DriveWaitController
from framepick.gui.duplicate_dialogs import BulkDuplicateSummaryDialog, SingleDuplicateDialog
from framepick.gui.enhancer_window import AIPhotoEnhancerWindow
from framepick.gui.history_window import ProcessingHistoryWindow
from framepick.gui.review_gallery import ReviewGalleryWindow
from framepick.gui.theme import (
    BG_INPUT,
    BG_PANEL,
    BG_ROOT,
    BORDER,
    FG_MUTED,
    FG_TEXT,
    THEME_NAMES,
    WARNING,
    apply_dark_theme,
    enable_dark_titlebar,
    enable_windows_dpi_awareness,
    get_active_theme_name,
    get_theme_palette,
    save_theme_name,
)
from framepick.gui.tracker_window import IncompleteBatchRecoveryDialog, VideoTrackerWindow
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
from framepick.video_io import iter_video_frames
from framepick.video_tracker import VideoTrackerEngine


def _fmt_hms(sec: Optional[float]) -> str:
    """Format seconds strictly as HH:MM:SS (or --:--:-- when unknown)."""
    if sec is None or sec < 0:
        return "--:--:--"
    total = int(sec)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _fmt_eta(sec: Optional[float]) -> str:
    return _fmt_hms(sec)


def _fmt_clock(dt: datetime, reference_start: Optional[datetime] = None) -> str:
    """Format local wall clock as HH:MM:SS AM/PM, including date when spanning midnight."""
    if reference_start is not None and dt.date() != reference_start.date():
        return dt.strftime("%Y-%m-%d %I:%M:%S %p")
    return dt.strftime("%I:%M:%S %p")


def _truncate_filename(name: str, max_len: int = 24) -> str:
    if len(name) <= max_len:
        return name
    return name[: max_len - 3] + "..."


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
    """Main desktop GUI controller."""

    def __init__(self, history_db_path: Optional[str | Path] = None, check_recovery: bool = True) -> None:
        enable_windows_dpi_awareness()
        self.root = tk.Tk()
        self.root.title("FramePick AI — Automated Local Video Frame Extractor")
        self.root.geometry("1180x930")
        self.root.minsize(960, 720)
        apply_dark_theme(self.root)
        self._theme_var = tk.StringVar(value=get_active_theme_name())
        self._kpi_tiles: list[tk.Frame] = []
        self._header_divider: Optional[tk.Frame] = None

        self._history = ProcessingHistoryStore(db_path=history_db_path)
        self._history.recover_interrupted_jobs()
        if history_db_path is None:
            self._history.import_existing_csv_reports([DEFAULT_OUTPUT_DIR])
        self._tracker_engine = VideoTrackerEngine(self._history)
        self._history_window: Optional[ProcessingHistoryWindow] = None
        self._enhancer_window: Optional[AIPhotoEnhancerWindow] = None
        self._tracker_window: Optional[VideoTrackerWindow] = None
        self._drive_wait_ctrl = DriveWaitController(poll_interval_sec=5.0)
        self._active_parent_batch_id: str = ""
        self._last_failed_video_paths: list[Path] = []
        self._sleep_dur_sec: float = 0.0
        self._drive_wait_dur_sec: float = 0.0
        self._active_wall_sec: float = 0.0
        self._current_batch_status: str = ""
        self._drive_wait_kind: str = ""
        self._drive_wait_root: str = ""

        self._video_paths: list[Path] = []
        self._manual_roi: Optional[tuple[float, float, float, float]] = None
        self._custom_weights: dict[str, float] = dict(MODE_WEIGHTS["Portrait"])
        self._results: list[VideoExtractionResult] = []
        self._all_candidates: list[SelectedCandidate] = []

        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._ui_queue: queue.Queue = queue.Queue()

        # Real-time timer & batch progress tracking (monotonic durations + wall-clock timestamps)
        self._is_running: bool = False
        self._is_paused: bool = False
        self._run_started_mono: Optional[float] = None
        self._run_started_wall: Optional[datetime] = None
        self._run_finished_wall: Optional[datetime] = None
        self._pause_started_mono: Optional[float] = None
        self._paused_total_sec: float = 0.0
        self._final_elapsed_sec: Optional[float] = None
        self._final_paused_sec: Optional[float] = None
        self._final_wall_sec: Optional[float] = None
        self._finished_clock_str: Optional[str] = None
        self._was_cancelled: bool = False
        self._overall_fraction: float = 0.0
        self._last_pipeline_eta_sec: Optional[float] = None
        self._last_eta_mono: Optional[float] = None
        self._last_remaining_sec: Optional[float] = None
        self._active_batch_id: Optional[str] = None
        self._pending_skipped_count: int = 0
        self._batch_total_videos: int = 0
        self._batch_videos_completed: int = 0
        self._batch_failed_videos: int = 0
        self._batch_skipped_videos: int = 0
        self._batch_best_landscape: int = 0
        self._batch_best_portrait: int = 0
        self._batch_alt_landscape: int = 0
        self._batch_alt_portrait: int = 0
        self._batch_landscape_exported: int = 0
        self._batch_portrait_exported: int = 0
        self._alt_stats_visible: bool = False

        # Variables
        self._output_var = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR))
        self._mode_var = tk.StringVar(value=MODE_AUTO)
        self._analysis_var = tk.StringVar(value="full")
        self._num_best_var = tk.IntVar(value=5)
        self._num_alt_var = tk.IntVar(value=3)
        self._min_sep_var = tk.DoubleVar(value=1.5)
        self._format_var = tk.StringVar(value="jpeg")
        self._jpeg_q_var = tk.IntVar(value=100)
        self._res_mode_var = tk.StringVar(value=RES_2X_UHD)
        self._orientation_var = tk.StringVar(value=ORIENT_BOTH)
        self._custom_w_var = tk.IntVar(value=3840)
        self._custom_h_var = tk.IntVar(value=2160)
        self._subtle_sharpen_var = tk.BooleanVar(value=False)

        self._status_var = tk.StringVar(value="Ready — Select video folder or files, then click Start Processing.")
        # Phase 8 Live Auto Detection vars
        self._selected_mode_var = tk.StringVar(value=MODE_AUTO)
        self._detected_mode_var = tk.StringVar(value="--")
        self._primary_subjects_var = tk.StringVar(value="--")
        self._confidence_var = tk.StringVar(value="--")
        self._scene_num_var = tk.StringVar(value="--")
        self._video_prog_pct_var = tk.StringVar(value="0%")

        # Phase 9 Time Dashboard vars (all 8 simultaneous)
        self._started_at_var = tk.StringVar(value="--:--:--")
        self._elapsed_label_var = tk.StringVar(value="Active Processing Time")
        self._elapsed_var = tk.StringVar(value="00:00:00")
        self._paused_dur_var = tk.StringVar(value="00:00:00 / 00:00:00 / 00:00:00")
        self._sleep_dur_var = tk.StringVar(value="00:00:00")
        self._drive_wait_dur_var = tk.StringVar(value="00:00:00")
        self._wall_dur_var = tk.StringVar(value="00:00:00")
        self._success_pct_var = tk.StringVar(value="0.0%")
        self._batch_status_var = tk.StringVar(value="Idle")
        self._folder_summary_var = tk.StringVar(value="No folder selected — open Video Tracker to audit all history.")
        self._drive_warn_var = tk.StringVar(value="")
        self._eta_var = tk.StringVar(value="--:--:--")
        self._completion_clock_var = tk.StringVar(value="--:--:--")
        self._finished_at_var = tk.StringVar(value="--")
        self._active_dur_var = tk.StringVar(value="00:00:00")
        self._progress_pct_var = tk.StringVar(value="0.0%")

        # Phase 9 & 10 Processing + Best/Alternative separated counters
        self._cur_video_var = tk.StringVar(value="-")
        self._total_videos_var = tk.StringVar(value="0")
        self._videos_progress_var = tk.StringVar(value="0 / 0")
        self._remaining_videos_var = tk.StringVar(value="0")
        self._failed_skipped_var = tk.StringVar(value="0 / 0")
        self._speed_var = tk.StringVar(value="0.0 FPS")
        self._frames_var = tk.StringVar(value="0")
        self._selected_var = tk.StringVar(value="0")
        self._landscape_exported_var = tk.StringVar(value="0")
        self._portrait_exported_var = tk.StringVar(value="0")
        self._best_total_var = tk.StringVar(value="0")
        self._alt_landscape_var = tk.StringVar(value="0")
        self._alt_portrait_var = tk.StringVar(value="0")
        self._alt_total_var = tk.StringVar(value="0")
        self._grand_total_exported_var = tk.StringVar(value="0")
        self._roi_label_var = tk.StringVar(value="Region: Auto (Full Frame)")
        self._mode_desc_var = tk.StringVar(value=MODE_DESCRIPTIONS[MODE_AUTO])

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll_queue)
        self.root.after(1000, self._tick_stats)
        if check_recovery:
            self.root.after(300, self._check_incomplete_batches_on_launch)

    def _build_ui(self) -> None:
        p = get_theme_palette()
        # Studio Header Bar
        hdr = ttk.Frame(self.root, style="Header.TFrame", padding=(18, 11, 18, 11))
        hdr.pack(fill="x")
        title_grp = ttk.Frame(hdr, style="Header.TFrame")
        title_grp.pack(side="left", fill="y")
        title_top = ttk.Frame(title_grp, style="Header.TFrame")
        title_top.pack(anchor="w")
        ttk.Label(title_top, text=f"{__app_name__}", style="HeaderTitle.TLabel").pack(side="left")
        ttk.Label(title_top, text="6A SOLUTIONS", style="BrandPill.TLabel").pack(side="left", padx=(10, 0), pady=(3, 0))
        ttk.Label(
            title_grp,
            text="100% Local  •  Offline  •  Select Folder → Start Processing → Export Best Photos",
            style="HeaderSubtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        self._history_btn = ttk.Button(hdr, text="History", style="HeaderBtn.TButton", command=self._open_history)
        self._history_btn.pack(side="right", pady=(2, 0))
        self._tracker_btn = ttk.Button(hdr, text="Video Tracker", style="HeaderBtn.TButton", command=self._open_tracker)
        self._tracker_btn.pack(side="right", padx=(0, 8), pady=(2, 0))
        self._enhancer_btn = ttk.Button(hdr, text="AI Photo Enhancer", style="Accent.TButton", command=self._open_enhancer)
        self._enhancer_btn.pack(side="right", padx=(0, 10), pady=(2, 0))

        theme_grp = ttk.Frame(hdr, style="Header.TFrame")
        theme_grp.pack(side="right", padx=(0, 12), pady=(2, 0))
        ttk.Label(theme_grp, text="Theme:", style="HeaderMuted.TLabel").pack(side="left", padx=(0, 6))
        self._theme_cb = ttk.Combobox(
            theme_grp,
            textvariable=self._theme_var,
            values=THEME_NAMES,
            state="readonly",
            width=15,
        )
        self._theme_cb.pack(side="left")
        self._theme_cb.bind("<<ComboboxSelected>>", self._on_theme_change)

        self._header_divider = tk.Frame(self.root, bg=p["border"], height=1)
        self._header_divider.pack(fill="x")

        body = ttk.Frame(self.root, padding=(16, 10, 16, 12))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        # 1. Input Videos
        src_box = ttk.LabelFrame(body, text=" 1. Source Wedding Videos (Read-Only — Never Modified) ", padding=10)
        src_box.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        src_box.columnconfigure(0, weight=1)
        src_box.rowconfigure(1, weight=1)

        src_btns = ttk.Frame(src_box, style="Panel.TFrame")
        src_btns.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Button(src_btns, text="Select Folder", style="Accent.TButton", command=self._add_folder).pack(side="left", padx=(0, 6))
        ttk.Button(src_btns, text="Select Video", command=self._add_single_video).pack(side="left", padx=(0, 6))
        ttk.Button(src_btns, text="Select Multiple Videos", command=self._add_multiple_videos).pack(side="left", padx=(0, 6))
        ttk.Button(src_btns, text="Clear List", command=self._clear_videos).pack(side="right")
        ttk.Button(src_btns, text="Retry Failed Only", command=self._quick_retry_failed).pack(side="right", padx=(0, 6))
        ttk.Button(src_btns, text="Folder Status", command=self._open_tracker_for_queue).pack(side="right", padx=(0, 6))

        ttk.Label(src_box, textvariable=self._folder_summary_var, style="Dim.TLabel").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(4, 0)
        )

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
        )
        self._listbox.grid(row=1, column=0, sticky="nsew")
        lsb = ttk.Scrollbar(src_box, orient="vertical", command=self._listbox.yview)
        lsb.grid(row=1, column=1, sticky="ns")
        self._listbox.configure(yscrollcommand=lsb.set)

        # 2. Settings & Output Folder
        cfg_box = ttk.LabelFrame(body, text=" 2. Extraction Settings & Automatic Export Folder ", padding=10)
        cfg_box.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        cfg_box.columnconfigure(1, weight=1)

        ttk.Label(cfg_box, text="Output Folder:", style="Panel.TLabel").grid(row=0, column=0, sticky="w", pady=3, padx=(0, 8))
        ttk.Entry(cfg_box, textvariable=self._output_var).grid(row=0, column=1, columnspan=4, sticky="ew", pady=3)
        ttk.Button(cfg_box, text="Select Output Folder", command=self._choose_output).grid(row=0, column=5, padx=(8, 0), pady=3)

        ttk.Label(cfg_box, text="Photography Mode:", style="Panel.TLabel").grid(row=1, column=0, sticky="w", pady=4, padx=(0, 8))
        mode_cb = ttk.Combobox(cfg_box, textvariable=self._mode_var, values=PHOTOGRAPHY_MODES, state="readonly", width=26)
        mode_cb.grid(row=1, column=1, sticky="w", pady=4)
        mode_cb.bind("<<ComboboxSelected>>", self._on_mode_change)

        ttk.Label(cfg_box, text="Best Photos / Video:", style="Panel.TLabel").grid(row=1, column=2, sticky="e", padx=(14, 6))
        ttk.Spinbox(cfg_box, from_=1, to=50, textvariable=self._num_best_var, width=5).grid(row=1, column=3, sticky="w")

        ttk.Label(cfg_box, text="Min Time Gap (s):", style="Panel.TLabel").grid(row=1, column=4, sticky="e", padx=(14, 6))
        ttk.Spinbox(cfg_box, from_=0.0, to=30.0, increment=0.5, textvariable=self._min_sep_var, width=5).grid(row=1, column=5, sticky="w")

        ttk.Label(cfg_box, text="Analysis Mode:", style="Panel.TLabel").grid(row=2, column=0, sticky="w", pady=4, padx=(0, 8))
        scan_frm = ttk.Frame(cfg_box, style="Panel.TFrame")
        scan_frm.grid(row=2, column=1, sticky="w")
        ttk.Radiobutton(scan_frm, text="Full (Every Frame)", variable=self._analysis_var, value="full").pack(side="left", padx=(0, 8))
        ttk.Radiobutton(scan_frm, text="Fast Scan", variable=self._analysis_var, value="fast").pack(side="left")

        ttk.Label(cfg_box, text="Format:", style="Panel.TLabel").grid(row=2, column=2, sticky="e", padx=(14, 6))
        fmt_cb = ttk.Combobox(cfg_box, textvariable=self._format_var, values=("jpeg", "png"), state="readonly", width=6)
        fmt_cb.grid(row=2, column=3, sticky="w")

        ttk.Label(cfg_box, text="JPEG Quality:", style="Panel.TLabel").grid(row=2, column=4, sticky="e", padx=(14, 6))
        ttk.Spinbox(cfg_box, from_=98, to=100, textvariable=self._jpeg_q_var, width=5).grid(row=2, column=5, sticky="w")

        ttk.Label(cfg_box, text="Output Resolution:", style="Panel.TLabel").grid(row=3, column=0, sticky="w", pady=4, padx=(0, 8))
        res_cb = ttk.Combobox(
            cfg_box,
            textvariable=self._res_mode_var,
            values=OUTPUT_RESOLUTION_MODES,
            state="readonly",
            width=28,
        )
        res_cb.grid(row=3, column=1, sticky="w", pady=4)
        res_cb.bind("<<ComboboxSelected>>", self._on_res_mode_change)

        custom_frm = ttk.Frame(cfg_box, style="Panel.TFrame")
        custom_frm.grid(row=3, column=2, columnspan=2, sticky="w", padx=(14, 0))
        ttk.Label(custom_frm, text="W:", style="Panel.TLabel").pack(side="left", padx=(0, 2))
        self._custom_w_spin = ttk.Spinbox(custom_frm, from_=64, to=15360, increment=16, textvariable=self._custom_w_var, width=6, state="disabled")
        self._custom_w_spin.pack(side="left", padx=(0, 6))
        ttk.Label(custom_frm, text="H:", style="Panel.TLabel").pack(side="left", padx=(0, 2))
        self._custom_h_spin = ttk.Spinbox(custom_frm, from_=64, to=15360, increment=16, textvariable=self._custom_h_var, width=6, state="disabled")
        self._custom_h_spin.pack(side="left")

        self._sharpen_chk = ttk.Checkbutton(
            cfg_box,
            text="Subtle Sharpening",
            variable=self._subtle_sharpen_var,
        )
        self._sharpen_chk.grid(row=3, column=4, columnspan=2, sticky="e", padx=(10, 0))

        ttk.Label(cfg_box, text="Export Orientation:", style="Panel.TLabel").grid(row=4, column=0, sticky="w", pady=4, padx=(0, 8))
        orient_cb = ttk.Combobox(
            cfg_box,
            textvariable=self._orientation_var,
            values=EXPORT_ORIENTATION_MODES,
            state="readonly",
            width=28,
        )
        orient_cb.grid(row=4, column=1, sticky="w", pady=4)

        ttk.Label(
            cfg_box,
            text="Landscape 3840×2160  •  Smart 2:3 Portrait 2160×3240  •  JPEG Q100 4:4:4",
            style="Dim.TLabel",
        ).grid(row=4, column=2, columnspan=4, sticky="w", padx=(14, 0))

        ttk.Label(cfg_box, textvariable=self._mode_desc_var, style="Dim.TLabel").grid(row=5, column=0, columnspan=4, sticky="w", pady=(4, 0))
        opt_frm = ttk.Frame(cfg_box, style="Panel.TFrame")
        opt_frm.grid(row=5, column=4, columnspan=2, sticky="e", pady=(4, 0))
        ttk.Button(opt_frm, text="Manual ROI", command=self._open_roi).pack(side="left", padx=(0, 4))
        ttk.Button(opt_frm, text="Weights", command=self._open_weights).pack(side="left")

        ttk.Label(cfg_box, textvariable=self._roi_label_var, style="Dim.TLabel").grid(row=6, column=0, columnspan=6, sticky="w", pady=(2, 0))

        # 3. Controls & Progress
        prog_box = ttk.LabelFrame(body, text=" 3. Processing & Automatic Export Progress ", padding=10)
        prog_box.grid(row=2, column=0, sticky="ew")
        prog_box.columnconfigure(0, weight=1)

        ctrl = ttk.Frame(prog_box, style="Panel.TFrame")
        ctrl.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._start_btn = ttk.Button(ctrl, text="Start Processing", style="Accent.TButton", command=self._start)
        self._start_btn.pack(side="left", padx=(0, 8))
        self._pause_btn = ttk.Button(ctrl, text="Pause", command=self._toggle_pause, state="disabled")
        self._pause_btn.pack(side="left", padx=(0, 6))
        self._cancel_btn = ttk.Button(ctrl, text="Cancel", style="Danger.TButton", command=self._cancel, state="disabled")
        self._cancel_btn.pack(side="left")

        ttk.Button(ctrl, text="Open Output Folder", command=self._open_output_folder).pack(side="right", padx=(4, 0))
        self._gallery_btn = ttk.Button(ctrl, text="Open Review Gallery", command=self._open_gallery, state="disabled")
        self._gallery_btn.pack(side="right", padx=(4, 0))
        self._html_btn = ttk.Button(ctrl, text="Open Contact Sheet", command=self._open_contact_sheet, state="disabled")
        self._html_btn.pack(side="right", padx=(4, 0))
        self._retry_failed_btn = ttk.Button(ctrl, text="Retry Failed Videos", style="Danger.TButton", command=self._retry_last_failed)

        # Non-blocking Drive Disconnection Warning Banner (hidden unless waiting for drive)
        self._drive_banner = tk.Frame(prog_box, bg="#3b2608", highlightbackground=WARNING, highlightthickness=1, padx=8, pady=6)
        tk.Label(
            self._drive_banner,
            textvariable=self._drive_warn_var,
            bg="#3b2608",
            fg="#fde68a",
            font=("Segoe UI", 9, "bold"),
            justify="left",
            wraplength=680,
        ).pack(side="left", fill="x", expand=True)
        ttk.Button(self._drive_banner, text="Cancel", style="Danger.TButton", command=self._drive_wait_ctrl.request_cancel).pack(side="right", padx=(4, 0))
        ttk.Button(self._drive_banner, text="Skip Video", command=self._drive_wait_ctrl.request_skip).pack(side="right", padx=(4, 0))
        ttk.Button(self._drive_banner, text="Change Source", command=self._change_source_location).pack(side="right", padx=(4, 0))
        ttk.Button(self._drive_banner, text="Retry Now", style="Accent.TButton", command=self._drive_wait_ctrl.request_retry).pack(side="right", padx=(4, 0))

        self._progress = ttk.Progressbar(prog_box, mode="determinate", maximum=100.0)
        self._progress.grid(row=1, column=0, sticky="ew", pady=(0, 6))

        # Drive banner occupies dedicated row 2 (hidden via grid_remove until needed)
        self._drive_banner.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        self._drive_banner.grid_remove()

        ttk.Label(prog_box, textvariable=self._status_var, style="Panel.TLabel").grid(row=3, column=0, sticky="w", pady=(0, 8))

        # Live Auto Detection & Scene Strip (Phase 8)
        auto_strip = ttk.Frame(prog_box, style="Panel.TFrame")
        auto_strip.grid(row=4, column=0, sticky="ew", pady=(0, 6))
        for col in range(6):
            auto_strip.columnconfigure(col, weight=1, uniform="auto_col")
        self._make_stat(auto_strip, 0, 0, "Selected Mode", self._selected_mode_var)
        self._make_stat(auto_strip, 0, 1, "Detected Mode", self._detected_mode_var)
        self._make_stat(auto_strip, 0, 2, "Primary Subjects", self._primary_subjects_var)
        self._make_stat(auto_strip, 0, 3, "Confidence", self._confidence_var)
        self._make_stat(auto_strip, 0, 4, "Current Scene", self._scene_num_var)
        self._make_stat(auto_strip, 0, 5, "Current Video Progress", self._video_prog_pct_var)

        ttk.Separator(prog_box, orient="horizontal").grid(row=5, column=0, sticky="ew", pady=(0, 6))

        # Complete Time, Queue & Best_Photos Dashboard (Phases 9 & 10)
        stats = ttk.Frame(prog_box, style="Panel.TFrame")
        stats.grid(row=6, column=0, sticky="ew")
        for col in range(4):
            stats.columnconfigure(col, weight=1, uniform="stat_col")

        # Row 0: Start, Active Elapsed, Paused, Sleep/Hibernate
        self._make_stat(stats, 0, 0, "Processing Started At", self._started_at_var)
        self._make_stat(stats, 0, 1, self._elapsed_label_var, self._elapsed_var)
        self._make_stat(stats, 0, 2, "Paused / Sleep / Drive Wait", self._paused_dur_var)
        self._make_stat(stats, 0, 3, "Est. Remaining Time", self._eta_var)

        # Row 1: Est. Completion, Actual Finished At, Queue vs Success, Batch Status
        self._make_stat(stats, 1, 0, "Est. Completion Time", self._completion_clock_var)
        self._make_stat(stats, 1, 1, "Actual Finished At", self._finished_at_var)
        self._make_stat(stats, 1, 2, "Queue Progress / Success %", self._progress_pct_var)
        self._make_stat(stats, 1, 3, "Batch Status", self._batch_status_var)

        # Row 2: Video Queue Stats
        self._make_stat(stats, 2, 0, "Current Video", self._cur_video_var)
        self._make_stat(stats, 2, 1, "Videos Completed / Total", self._videos_progress_var)
        self._make_stat(stats, 2, 2, "Remaining Videos", self._remaining_videos_var)
        self._make_stat(stats, 2, 3, "Failed / Skipped Videos", self._failed_skipped_var)

        # Row 3: Throughput & Primary Best_Photos Counters (Phase 10)
        self._make_stat(stats, 3, 0, "Processing Speed", self._speed_var)
        self._make_stat(stats, 3, 1, "Total Frames Analysed", self._frames_var)
        self._make_stat(stats, 3, 2, "Best Landscape / Portrait", self._landscape_exported_var)
        self._make_stat(stats, 3, 3, "Total Best Photos", self._best_total_var)

        # Expandable Secondary Statistics (Alternative_Frames + Grand Total)
        alt_toggle_row = ttk.Frame(prog_box, style="Panel.TFrame")
        alt_toggle_row.grid(row=7, column=0, sticky="ew", pady=(4, 0))
        self._alt_toggle_btn = ttk.Button(
            alt_toggle_row,
            text="▸ Show Alternative Frames & Grand Total Exports",
            command=self._toggle_alt_stats,
        )
        self._alt_toggle_btn.pack(side="left")

        self._alt_stats_frame = ttk.Frame(prog_box, style="Panel.TFrame", padding=(0, 6, 0, 0))
        self._alt_stats_frame.grid(row=8, column=0, sticky="ew")
        for col in range(4):
            self._alt_stats_frame.columnconfigure(col, weight=1, uniform="alt_col")
        self._make_stat(self._alt_stats_frame, 0, 0, "Alternative Landscape", self._alt_landscape_var)
        self._make_stat(self._alt_stats_frame, 0, 1, "Alternative Portrait", self._alt_portrait_var)
        self._make_stat(self._alt_stats_frame, 0, 2, "Total Alternative Photos", self._alt_total_var)
        self._make_stat(self._alt_stats_frame, 0, 3, "Grand Total Exported", self._grand_total_exported_var)
        self._make_stat(self._alt_stats_frame, 1, 0, "Wall Clock Duration", self._wall_dur_var)
        self._make_stat(self._alt_stats_frame, 1, 1, "Sleep / Hibernate Duration", self._sleep_dur_var)
        self._make_stat(self._alt_stats_frame, 1, 2, "Drive Wait Duration", self._drive_wait_dur_var)
        self._make_stat(self._alt_stats_frame, 1, 3, "Successful Completion %", self._success_pct_var)
        self._alt_stats_frame.grid_remove()

    def _toggle_alt_stats(self) -> None:
        self._alt_stats_visible = not self._alt_stats_visible
        if self._alt_stats_visible:
            self._alt_stats_frame.grid()
            self._alt_toggle_btn.configure(text="▾ Hide Alternative Frames & Grand Total Exports")
        else:
            self._alt_stats_frame.grid_remove()
            self._alt_toggle_btn.configure(text="▸ Show Alternative Frames & Grand Total Exports")

    def _on_theme_change(self, _event=None) -> None:
        name = self._theme_var.get()
        save_theme_name(name)
        apply_dark_theme(self.root, theme_name=name)
        p = get_theme_palette(name)
        if self._header_divider is not None:
            self._header_divider.configure(bg=p["border"])
        self._listbox.configure(
            bg=p["bg_tile"],
            fg=p["fg_text"],
            selectbackground=p["accent"],
            highlightbackground=p["border"],
        )
        for tile in self._kpi_tiles:
            try:
                tile.configure(bg=p["bg_tile"], highlightbackground=p["border"])
            except Exception:
                pass
        for win in (self._enhancer_window, self._tracker_window, self._history_window):
            if win is not None and win.winfo_exists():
                if hasattr(win, "apply_theme"):
                    win.apply_theme(p)
                else:
                    enable_dark_titlebar(win, caption_hex=p["bg_header"])

    def _make_stat(
        self,
        parent: ttk.Frame,
        row: int,
        col: int,
        label: str | tk.StringVar,
        var: tk.StringVar,
    ) -> None:
        p = get_theme_palette()
        tile = tk.Frame(
            parent,
            bg=p["bg_tile"],
            highlightbackground=p["border"],
            highlightthickness=1,
            bd=0,
        )
        tile.grid(row=row, column=col, sticky="ew", padx=(0, 8), pady=(0, 6))
        self._kpi_tiles.append(tile)
        inner = ttk.Frame(tile, style="Kpi.TFrame", padding=(9, 5))
        inner.pack(fill="both", expand=True)
        if isinstance(label, tk.StringVar):
            ttk.Label(inner, textvariable=label, style="KpiLabel.TLabel").pack(anchor="w")
        else:
            ttk.Label(inner, text=label.upper(), style="KpiLabel.TLabel").pack(anchor="w")
        ttk.Label(inner, textvariable=var, style="KpiVal.TLabel").pack(anchor="w", pady=(1, 0))

    def _on_mode_change(self, _event) -> None:
        mode = self._mode_var.get()
        self._mode_desc_var.set(MODE_DESCRIPTIONS.get(mode, ""))
        if not self._is_running:
            self._selected_mode_var.set("Auto Detect" if mode == MODE_AUTO else mode)
        if mode != "Manual":
            self._custom_weights = dict(MODE_WEIGHTS.get(mode, MODE_WEIGHTS["Portrait"]))

    def _on_res_mode_change(self, _event=None) -> None:
        is_custom = self._res_mode_var.get() == RES_CUSTOM
        state = "normal" if is_custom else "disabled"
        self._custom_w_spin.configure(state=state)
        self._custom_h_spin.configure(state=state)

    def _sync_idle_video_counts(self) -> None:
        """Update queue count statistics when not actively processing a batch."""
        if self._is_running:
            return
        total = len(self._video_paths)
        self._total_videos_var.set(f"{total:,}")
        self._videos_progress_var.set(f"0 / {total}")
        self._remaining_videos_var.set(f"{total:,}")
        if total == 0:
            self._folder_summary_var.set("No videos queued — click Select Folder or open Video Tracker.")
        else:
            s = self._tracker_engine.analyze_paths(self._video_paths, probe_headers=False)
            self._folder_summary_var.set(
                f"Queued Unique: {s.total_unique}  |  Completed: {s.completed}  |  "
                f"Failed: {s.failed}  |  Interrupted: {s.interrupted}  |  "
                f"Remaining: {s.remaining_unique}  |  Est. {_fmt_hms(s.estimated_remaining_sec)}"
            )

    def _append_videos(self, paths: list[Path]) -> int:
        existing_paths = {str(p.resolve()).lower() for p in self._video_paths}
        existing_fps: set[tuple[int, str]] = set()
        for p in self._video_paths:
            try:
                existing_fps.add(self._history.get_fingerprint(p))
            except Exception:
                pass

        added = 0
        for p in paths:
            k = str(p.resolve()).lower()
            if k in existing_paths:
                continue
            fp_key = None
            try:
                fp_key = self._history.get_fingerprint(p)
                if fp_key in existing_fps:
                    continue
            except Exception:
                pass
            existing_paths.add(k)
            if fp_key is not None:
                existing_fps.add(fp_key)
            self._video_paths.append(p)
            self._listbox.insert("end", str(p))
            added += 1
        if added:
            self._status_var.set(f"Added {added} video(s). Total queued: {len(self._video_paths)}")
            self._sync_idle_video_counts()
        return added

    def _handle_video_selection(self, paths: list[Path], is_bulk: bool) -> None:
        if not paths:
            return
        analysis = self._history.analyze_selection(paths, current_queue_paths=self._video_paths)

        if not is_bulk and len(paths) == 1:
            if analysis.in_queue_duplicates:
                dup_name = analysis.in_queue_duplicates[0].video_path.name
                self._status_var.set(f"'{dup_name}' is already in the current queue.")
                messagebox.showinfo(
                    "Already in Queue",
                    f"'{dup_name}' (or an identical copy) is already in the current processing queue.",
                    parent=self.root,
                )
                return

            if analysis.already_processed:
                item = analysis.already_processed[0]
                dlg = SingleDuplicateDialog(self.root, item)
                self.root.wait_window(dlg)
                if dlg.decision == "process_again":
                    added = self._append_videos([item.video_path])
                    if added:
                        self._status_var.set(
                            f"Queued '{item.video_path.name}' for reprocessing. Total queued: {len(self._video_paths)}"
                        )
                else:
                    self._pending_skipped_count += 1
                    self._status_var.set(f"Skipped already processed video: {item.video_path.name}")
                return

            eligible = [i.video_path for i in analysis.new_videos] + [
                i.video_path for i in analysis.previously_failed
            ]
            added = self._append_videos(eligible)
            if added and analysis.previously_failed:
                prev_status = analysis.previously_failed[0].matched_record.status if analysis.previously_failed[0].matched_record else "Failed"
                self._status_var.set(
                    f"Added previously {prev_status.lower()} video '{eligible[0].name}' for processing. "
                    f"Total queued: {len(self._video_paths)}"
                )
            return

        # Bulk / multi-video selection
        if analysis.already_processed:
            dlg = BulkDuplicateSummaryDialog(self.root, analysis)
            self.root.wait_window(dlg)
            added = self._append_videos(dlg.videos_to_add)
            skipped = len(analysis.already_processed) - max(
                0, added - len(analysis.new_videos) - len(analysis.previously_failed)
            )
            if skipped > 0:
                self._pending_skipped_count += skipped
            in_q = len(analysis.in_queue_duplicates)
            parts = [f"Added {added} video(s)"]
            if skipped > 0:
                parts.append(f"skipped {skipped} processed")
            if in_q > 0:
                parts.append(f"skipped {in_q} already in queue")
            self._status_var.set(f"{', '.join(parts)}. Total queued: {len(self._video_paths)}")
            return

        eligible = [i.video_path for i in analysis.new_videos] + [
            i.video_path for i in analysis.previously_failed
        ]
        added = self._append_videos(eligible)
        in_q = len(analysis.in_queue_duplicates)
        if added == 0 and in_q > 0:
            self._status_var.set(f"All {in_q} selected video(s) are already in the current queue.")
            messagebox.showinfo(
                "Already in Queue",
                f"All {in_q} selected video(s) are already in the current processing queue.",
                parent=self.root,
            )
        elif in_q > 0:
            self._status_var.set(
                f"Added {added} video(s) ({in_q} duplicate(s) already in queue skipped). "
                f"Total queued: {len(self._video_paths)}"
            )

    def _add_single_video(self) -> None:
        f = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video files", "*.mov *.mp4 *.m4v *.mkv *.avi *.mts *.m2ts"), ("All files", "*.*")],
        )
        if f:
            self._handle_video_selection(discover_videos([f]), is_bulk=False)

    def _add_multiple_videos(self) -> None:
        fs = filedialog.askopenfilenames(
            title="Select Multiple Videos",
            filetypes=[("Video files", "*.mov *.mp4 *.m4v *.mkv *.avi *.mts *.m2ts"), ("All files", "*.*")],
        )
        if fs:
            paths = discover_videos(list(fs))
            self._handle_video_selection(paths, is_bulk=(len(paths) > 1))

    def _add_folder(self) -> None:
        d = filedialog.askdirectory(title="Select Folder Containing Wedding Videos")
        if d:
            found = discover_videos([d])
            if not found:
                messagebox.showinfo("No Videos Found", f"No supported video files found in:\n{d}", parent=self.root)
                return
            self._handle_video_selection(found, is_bulk=True)

    def _clear_videos(self) -> None:
        self._video_paths.clear()
        self._listbox.delete(0, "end")
        self._pending_skipped_count = 0
        self._status_var.set("Video queue cleared.")
        self._sync_idle_video_counts()

    def _choose_output(self) -> None:
        d = filedialog.askdirectory(title="Select Output Folder")
        if d:
            self._output_var.set(d)
            self._history.import_existing_csv_reports([Path(d)])
            self._refresh_history_window()

    def _open_history(self) -> None:
        if self._history_window is not None and self._history_window.winfo_exists():
            self._history_window.refresh()
            self._history_window.lift()
            self._history_window.focus_force()
            return
        self._history_window = ProcessingHistoryWindow(
            self.root,
            self._history,
            on_process_again=self._queue_reprocess_from_history,
        )

    def _open_enhancer(self) -> None:
        if self._enhancer_window is not None and self._enhancer_window.winfo_exists():
            self._enhancer_window.lift()
            self._enhancer_window.focus_force()
            return
        self._enhancer_window = AIPhotoEnhancerWindow(
            self.root,
            default_output_dir=Path(self._output_var.get().strip() or str(DEFAULT_OUTPUT_DIR)),
        )

    def _open_tracker(self, initial_paths: Optional[list[Path]] = None, batch_id: Optional[str] = None) -> None:
        if self._tracker_window is not None and self._tracker_window.winfo_exists():
            if initial_paths is not None:
                self._tracker_window._batch_id = None
                self._tracker_window._selected_paths = list(initial_paths)
            elif batch_id is not None:
                self._tracker_window._batch_id = batch_id
                self._tracker_window._selected_paths = None
            self._tracker_window.refresh()
            self._tracker_window.lift()
            self._tracker_window.focus_force()
            return
        self._tracker_window = VideoTrackerWindow(
            self.root,
            self._history,
            initial_paths=initial_paths,
            batch_id=batch_id,
            on_queue_videos=self._queue_videos_from_tracker,
        )

    def _open_tracker_for_queue(self) -> None:
        self._open_tracker(initial_paths=self._video_paths if self._video_paths else None)

    def _queue_videos_from_tracker(self, paths: list[Path], label: str, parent_batch_id: Optional[str] = None) -> None:
        self._clear_videos()
        added = self._append_videos(paths)
        if parent_batch_id:
            self._active_parent_batch_id = parent_batch_id
        self._status_var.set(f"{label}: queued {added} video(s). Click Start Processing when ready.")

    def _quick_retry_failed(self) -> None:
        unresolved = self._history.get_unresolved_failed_videos()
        paths = [Path(r.source_path) for r in unresolved if Path(r.source_path).is_file()]
        if not paths:
            messagebox.showinfo("Retry Failed Only", "No accessible unresolved failed videos found in history.", parent=self.root)
            return
        parent_bid = unresolved[0].batch_id if unresolved else ""
        self._queue_videos_from_tracker(paths, "Retry Failed Only", parent_batch_id=parent_bid)

    def _retry_last_failed(self) -> None:
        paths = [p for p in self._last_failed_video_paths if p.is_file()]
        if not paths:
            self._quick_retry_failed()
            return
        self._queue_videos_from_tracker(paths, f"Retry {len(paths)} Failed Videos", parent_batch_id=self._active_batch_id or "")

    def _change_source_location(self) -> None:
        if self._drive_wait_kind == "output":
            d = filedialog.askdirectory(title="Select Alternative Output Folder", parent=self.root)
            if d:
                self._output_var.set(d)
                self._drive_wait_ctrl.request_change_source(d)
        else:
            f = filedialog.askopenfilename(
                title="Locate Relocated Source Video",
                filetypes=[("Video files", "*.mov *.mp4 *.m4v *.mkv *.avi *.mts *.m2ts"), ("All files", "*.*")],
                parent=self.root,
            )
            if f:
                self._drive_wait_ctrl.request_change_source(f)

    def _check_incomplete_batches_on_launch(self) -> None:
        try:
            incomplete = self._history.list_incomplete_batches(limit=3)
        except Exception:
            return
        if not incomplete:
            return
        info = incomplete[0]
        dlg = IncompleteBatchRecoveryDialog(self.root, info)
        self.root.wait_window(dlg)
        if dlg.decision == "resume":
            st = info.settings or {}
            if st.get("mode"):
                self._mode_var.set(str(st["mode"]))
            if st.get("analysis_mode"):
                self._analysis_var.set(str(st["analysis_mode"]))
            if st.get("export_orientation"):
                self._orientation_var.set(str(st["export_orientation"]))
            if st.get("export_format"):
                self._format_var.set(str(st["export_format"]))
            if st.get("output_resolution_mode"):
                self._res_mode_var.set(str(st["output_resolution_mode"]))
            if info.batch.output_folder:
                self._output_var.set(info.batch.output_folder)
            rem_paths = [Path(p) for p in info.remaining_paths if Path(p).is_file()]
            self._queue_videos_from_tracker(rem_paths, f"Resume Batch {info.batch.batch_id}", parent_batch_id=info.batch.batch_id)
        elif dlg.decision == "details":
            self._open_tracker(batch_id=info.batch.batch_id)

    def _refresh_history_window(self) -> None:
        if self._history_window is not None and self._history_window.winfo_exists():
            self._history_window.refresh()

    def _queue_reprocess_from_history(self, video_path: Path) -> None:
        added = self._append_videos([video_path])
        if added:
            self._status_var.set(
                f"Queued '{video_path.name}' from History for reprocessing. Total queued: {len(self._video_paths)}"
            )
        else:
            self._status_var.set(f"'{video_path.name}' is already in the current queue.")

    def _open_roi(self) -> None:
        if not self._video_paths:
            messagebox.showinfo("Manual Region", "Select at least one video first to preview a frame.", parent=self.root)
            return
        dlg = _ROISelectorDialog(self.root, self._video_paths[0], self._manual_roi)
        self.root.wait_window(dlg)
        if dlg.applied:
            self._manual_roi = dlg.roi
            if dlg.roi:
                x1, y1, x2, y2 = dlg.roi
                self._roi_label_var.set(f"Region: Manual ROI ({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f})")
            else:
                self._roi_label_var.set("Region: Auto (Full Frame)")

    def _open_weights(self) -> None:
        dlg = _WeightsDialog(self.root, self._custom_weights)
        self.root.wait_window(dlg)
        if dlg.result:
            self._custom_weights = dlg.result
            self._mode_var.set("Manual")
            self._mode_desc_var.set(MODE_DESCRIPTIONS["Manual"])

    def _start(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        if not self._video_paths:
            messagebox.showwarning("No Videos Selected", "Please select a video folder or video file(s) first.", parent=self.root)
            return

        out_dir = Path(self._output_var.get().strip() or str(DEFAULT_OUTPUT_DIR))
        dm = DriveMonitor()
        sp_rep = dm.check_preflight_disk_space(
            out_dir,
            num_videos=len(self._video_paths),
            best_per_video=max(1, int(self._num_best_var.get())),
            alt_per_video=max(0, int(self._num_alt_var.get())),
            export_both_orientations=(self._orientation_var.get() == ORIENT_BOTH),
            export_format=self._format_var.get(),
            output_resolution_mode=self._res_mode_var.get(),
        )
        if not sp_rep.accessible or not sp_rep.writable:
            messagebox.showerror("Output Folder Error", sp_rep.message, parent=self.root)
            return
        if not sp_rep.sufficient:
            if not messagebox.askyesno(
                "Low Disk Space Warning",
                f"{sp_rep.message}\n\nContinue processing anyway?",
                parent=self.root,
            ):
                return

        cfg = ExtractionConfig(
            mode=self._mode_var.get(),
            num_best=max(1, int(self._num_best_var.get())),
            num_alternatives=max(0, int(self._num_alt_var.get())),
            min_time_sep_sec=max(0.0, float(self._min_sep_var.get())),
            analysis_mode=self._analysis_var.get(),
            export_format=self._format_var.get(),
            jpeg_quality=max(98, min(100, int(self._jpeg_q_var.get()))),
            jpeg_subsampling=0,
            output_resolution_mode=self._res_mode_var.get(),
            export_orientation=self._orientation_var.get(),
            custom_width=max(64, int(self._custom_w_var.get())),
            custom_height=max(64, int(self._custom_h_var.get())),
            subtle_sharpen=bool(self._subtle_sharpen_var.get()),
            manual_roi=self._manual_roi,
            custom_weights=self._custom_weights if self._mode_var.get() == "Manual" else None,
            output_dir=out_dir,
        )

        self._pause_event.clear()
        self._cancel_event.clear()
        self._progress["value"] = 0.0
        self._start_btn.configure(state="disabled")
        self._pause_btn.configure(state="normal", text="Pause")
        self._cancel_btn.configure(state="normal")
        self._results.clear()
        self._all_candidates.clear()

        videos = list(self._video_paths)
        total_vids = len(videos)
        skipped_vids = self._pending_skipped_count
        self._pending_skipped_count = 0

        # Initialize real-time statistics & wall-clock timestamps for this new batch
        now_wall = datetime.now()
        self._is_running = True
        self._is_paused = False
        self._was_cancelled = False
        self._run_started_mono = time.monotonic()
        self._run_started_wall = now_wall
        self._run_finished_wall = None
        self._pause_started_mono = None
        self._paused_total_sec = 0.0
        self._sleep_dur_sec = 0.0
        self._drive_wait_dur_sec = 0.0
        self._active_wall_sec = 0.0
        self._final_elapsed_sec = None
        self._final_paused_sec = None
        self._final_wall_sec = None
        self._finished_clock_str = None
        self._overall_fraction = 0.0
        self._last_pipeline_eta_sec = None
        self._last_eta_mono = None
        self._last_remaining_sec = None
        self._batch_total_videos = total_vids
        self._batch_videos_completed = 0
        self._batch_failed_videos = 0
        self._batch_skipped_videos = skipped_vids
        self._batch_best_landscape = 0
        self._batch_best_portrait = 0
        self._batch_alt_landscape = 0
        self._batch_alt_portrait = 0
        self._batch_landscape_exported = 0
        self._batch_portrait_exported = 0

        is_auto_mode = cfg.mode == MODE_AUTO
        self._selected_mode_var.set("Auto Detect" if is_auto_mode else cfg.mode)
        self._detected_mode_var.set("Analyzing..." if is_auto_mode else cfg.mode)
        self._primary_subjects_var.set("0")
        self._confidence_var.set("Pending" if is_auto_mode else "Manual")
        self._scene_num_var.set("1")
        self._video_prog_pct_var.set("0%")

        self._started_at_var.set(_fmt_clock(now_wall))
        self._elapsed_label_var.set("Elapsed Processing Time")
        self._elapsed_var.set("00:00:00")
        self._paused_dur_var.set("00:00:00 / 00:00:00 / 00:00:00")
        self._sleep_dur_var.set("00:00:00")
        self._drive_wait_dur_var.set("00:00:00")
        self._wall_dur_var.set("00:00:00")
        self._eta_var.set("--:--:--")
        self._completion_clock_var.set("Calculating...")
        self._finished_at_var.set("--")
        self._active_dur_var.set("00:00:00")
        self._progress_pct_var.set("0.0%")
        self._cur_video_var.set("-")
        self._total_videos_var.set(f"{total_vids:,}")
        self._videos_progress_var.set(f"0 / {total_vids}")
        self._remaining_videos_var.set(f"{total_vids:,}")
        self._failed_skipped_var.set(f"0 / {skipped_vids}")
        self._speed_var.set("0.0 FPS")
        self._frames_var.set("0")
        self._selected_var.set("0")
        self._landscape_exported_var.set("0 L / 0 P")
        self._portrait_exported_var.set("0")
        self._best_total_var.set("0")
        self._alt_landscape_var.set("0")
        self._alt_portrait_var.set("0")
        self._alt_total_var.set("0")
        self._grand_total_exported_var.set("0")

        # Create persistent Batch History record + linked Pending video records
        batch_settings = {
            "mode": cfg.mode,
            "analysis_mode": cfg.analysis_mode,
            "num_best": cfg.num_best,
            "num_alternatives": cfg.num_alternatives,
            "min_time_sep_sec": cfg.min_time_sep_sec,
            "export_format": cfg.export_format,
            "jpeg_quality": cfg.jpeg_quality,
            "output_resolution_mode": cfg.output_resolution_mode,
            "export_orientation": cfg.export_orientation,
            "subtle_sharpen": cfg.subtle_sharpen,
        }
        parent_bid = self._active_parent_batch_id
        self._active_parent_batch_id = ""
        self._last_failed_video_paths.clear()
        self._retry_failed_btn.pack_forget()
        self._drive_banner.grid_remove()

        batch_rec = self._history.create_batch_record(
            total_videos_selected=total_vids,
            selected_mode=cfg.mode,
            output_folder=out_dir,
            skipped_videos=skipped_vids,
            started_at=now_wall.strftime("%Y-%m-%d %H:%M:%S"),
            settings=batch_settings,
            parent_batch_id=parent_bid,
        )
        self._active_batch_id = batch_rec.batch_id
        batch_id = batch_rec.batch_id

        run_record_ids: dict[str, int] = {}
        for vp in videos:
            rec = self._history.create_run_record(
                video_path=vp,
                photography_mode=cfg.mode,
                output_folder=out_dir,
                status=STATUS_PENDING,
                batch_id=batch_id,
                parent_batch_id=parent_bid,
            )
            run_record_ids[str(vp.resolve()).lower()] = rec.id
        self._refresh_history_window()
        self._batch_status_var.set("Processing")

        batch_accum = {
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
            "frames": 0,
            "best_l": 0,
            "best_p": 0,
            "alt_l": 0,
            "alt_p": 0,
            "modes": [],
        }

        def on_video_event(event: str, vpath: Path, res: Optional[VideoExtractionResult]) -> None:
            key = str(vpath.resolve()).lower()
            rec_id = run_record_ids.get(key)
            if rec_id is None:
                return
            if event == "started":
                self._history.update_run_record(rec_id, status=STATUS_PROCESSING)
            elif event == "cancelled":
                batch_accum["cancelled"] += 1
                self._history.update_run_record(
                    rec_id,
                    status=STATUS_CANCELLED,
                    error_message="Cancelled by user before processing started",
                )
            elif event == "finished" and res is not None:
                exported_paths: list[str] = []
                best_l = best_p = alt_l = alt_p = 0
                for c in res.best_candidates:
                    if c.exported_path is not None and c.exported_path != c.portrait_exported_path:
                        best_l += 1
                        exported_paths.append(str(c.exported_path))
                    if c.portrait_exported_path is not None:
                        best_p += 1
                        exported_paths.append(str(c.portrait_exported_path))
                for c in res.alternative_candidates:
                    if c.exported_path is not None and c.exported_path != c.portrait_exported_path:
                        alt_l += 1
                        exported_paths.append(str(c.exported_path))
                    if c.portrait_exported_path is not None:
                        alt_p += 1
                        exported_paths.append(str(c.portrait_exported_path))

                if res.ok:
                    final_status = STATUS_COMPLETED
                    err_msg = ""
                    batch_accum["completed"] += 1
                elif res.error == "Cancelled by user":
                    final_status = STATUS_CANCELLED
                    err_msg = res.error or ""
                    batch_accum["cancelled"] += 1
                else:
                    final_status = STATUS_FAILED
                    err_msg = res.error or "Processing failed"
                    batch_accum["failed"] += 1

                batch_accum["frames"] += res.frames_analyzed
                batch_accum["best_l"] += best_l
                batch_accum["best_p"] += best_p
                batch_accum["alt_l"] += alt_l
                batch_accum["alt_p"] += alt_p
                for dm in (res.detected_modes or [res.mode]):
                    if dm and dm not in batch_accum["modes"]:
                        batch_accum["modes"].append(dm)

                self._history.update_run_record(
                    rec_id,
                    status=final_status,
                    landscape_count=best_l + alt_l,
                    portrait_count=best_p + alt_p,
                    best_landscape_count=best_l,
                    best_portrait_count=best_p,
                    alt_landscape_count=alt_l,
                    alt_portrait_count=alt_p,
                    processing_duration_sec=res.elapsed_sec,
                    output_folder=out_dir,
                    exported_files=exported_paths,
                    error_message=err_msg,
                    detected_modes=res.detected_modes or [res.mode],
                    classification_confidence=res.classification_confidence or "Manual",
                    classification_uncertain=res.classification_uncertain,
                    scenes=[s.to_dict() for s in res.scene_segments],
                    error_category=res.error_category,
                    last_analyzed_frame=res.last_analyzed_frame,
                    source_drive_available=res.source_drive_available,
                    output_drive_available=res.output_drive_available,
                    video_duration_sec=res.metadata.duration_sec if res.metadata else 0.0,
                    total_frames=res.metadata.frame_count if res.metadata else res.frames_analyzed,
                )
                self._history.update_batch_record(
                    batch_id,
                    videos_completed=batch_accum["completed"],
                    failed_videos=batch_accum["failed"],
                    cancelled_videos=batch_accum["cancelled"],
                    total_frames_analyzed=batch_accum["frames"],
                    detected_modes=list(batch_accum["modes"]),
                    best_landscape_count=batch_accum["best_l"],
                    best_portrait_count=batch_accum["best_p"],
                    alt_landscape_count=batch_accum["alt_l"],
                    alt_portrait_count=batch_accum["alt_p"],
                    total_photos_exported=(
                        batch_accum["best_l"] + batch_accum["best_p"] + batch_accum["alt_l"] + batch_accum["alt_p"]
                    ),
                )
            self._ui_queue.put(("history_refresh", None))

        def worker() -> None:
            pipeline = FramePickPipeline(
                config=cfg,
                pause_event=self._pause_event,
                cancel_event=self._cancel_event,
                progress_callback=lambda upd: self._ui_queue.put(("progress", upd)),
                video_event_callback=on_video_event,
                drive_wait_controller=self._drive_wait_ctrl,
                batch_id=batch_id,
                history_store=self._history,
            )
            try:
                res = pipeline.process_batch(videos, skipped_videos=skipped_vids)
                self._ui_queue.put(("finished", (res, batch_id, list(batch_accum["modes"]), batch_accum["cancelled"])))
            except Exception as exc:
                for rid in run_record_ids.values():
                    cur = self._history.get_record(rid)
                    if cur and cur.status in (STATUS_PENDING, STATUS_PROCESSING):
                        self._history.update_run_record(
                            rid,
                            status=STATUS_FAILED,
                            error_message=str(exc),
                        )
                self._ui_queue.put(("history_refresh", None))
                self._ui_queue.put(("crash", (str(exc), batch_id)))
            finally:
                pipeline.close()

        self._worker = threading.Thread(target=worker, daemon=True)
        self._worker.start()

    def _current_paused_sec(self) -> float:
        """Total accumulated paused seconds including any live in-progress pause."""
        if self._final_paused_sec is not None:
            return self._final_paused_sec
        extra = 0.0
        if self._is_paused and self._pause_started_mono is not None:
            extra = max(0.0, time.monotonic() - self._pause_started_mono)
        return max(0.0, self._paused_total_sec + extra)

    def _active_elapsed_sec(self) -> float:
        """Elapsed active processing seconds (strictly excluding paused intervals)."""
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

    def _compute_remaining_sec(self, active_elapsed: float) -> Optional[float]:
        """Compute estimated remaining seconds for the entire batch."""
        frac = max(0.0, min(1.0, self._overall_fraction))
        if frac >= 1.0:
            return 0.0

        # Prefer batch-wide rate once meaningful progress is observed
        if frac >= 0.005 and active_elapsed >= 1.0:
            batch_est = active_elapsed * (1.0 - frac) / frac
            if (
                self._batch_total_videos == 1
                and frac < 0.05
                and self._last_pipeline_eta_sec is not None
                and self._last_eta_mono is not None
            ):
                delta = max(0.0, time.monotonic() - self._last_eta_mono)
                return max(0.0, self._last_pipeline_eta_sec - delta)
            return max(0.0, batch_est)

        # Early single-video fallback from frame-rate ETA
        if (
            self._batch_total_videos == 1
            and self._last_pipeline_eta_sec is not None
            and self._last_eta_mono is not None
        ):
            delta = max(0.0, time.monotonic() - self._last_eta_mono)
            return max(0.0, self._last_pipeline_eta_sec - delta)

        return None

    def _refresh_time_stats(self) -> None:
        """Refresh all time statistics simultaneously (supports >24h & overnight dates)."""
        if self._is_running:
            elapsed = self._active_elapsed_sec()
            paused = self._current_paused_sec()
            self._elapsed_var.set(_fmt_hms(elapsed))
            self._active_dur_var.set(_fmt_hms(elapsed))
            self._paused_dur_var.set(
                f"{_fmt_hms(paused)} / {_fmt_hms(self._sleep_dur_sec)} / {_fmt_hms(self._drive_wait_dur_sec)}"
            )
            self._finished_at_var.set("--")
            if self._is_paused:
                self._eta_var.set(_fmt_hms(self._last_remaining_sec))
                self._completion_clock_var.set("Paused")
                return

            rem = self._compute_remaining_sec(elapsed)
            self._last_remaining_sec = rem
            if rem is not None:
                self._eta_var.set(_fmt_hms(rem))
                est_done = datetime.now() + timedelta(seconds=rem)
                self._completion_clock_var.set(_fmt_clock(est_done, reference_start=self._run_started_wall))
            else:
                self._eta_var.set("--:--:--")
                self._completion_clock_var.set("Calculating...")
            return

        if self._final_elapsed_sec is not None:
            self._elapsed_var.set(_fmt_hms(self._final_elapsed_sec))
            self._active_dur_var.set(_fmt_hms(self._final_elapsed_sec))
            self._paused_dur_var.set(
                f"{_fmt_hms(self._final_paused_sec or 0.0)} / {_fmt_hms(self._sleep_dur_sec)} / {_fmt_hms(self._drive_wait_dur_sec)}"
            )
            self._finished_at_var.set(self._finished_clock_str or "--")
            if self._was_cancelled:
                self._eta_var.set("--:--:--")
                self._completion_clock_var.set("Stopped")
            else:
                self._eta_var.set("00:00:00")
                self._completion_clock_var.set(self._finished_clock_str or "--")

    def _tick_stats(self) -> None:
        """1-second real-time UI ticker for processing statistics."""
        if self._is_running:
            self._refresh_time_stats()
        self.root.after(1000, self._tick_stats)

    def _toggle_pause(self) -> None:
        if self._pause_event.is_set():
            if self._pause_started_mono is not None:
                self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_mono)
                self._pause_started_mono = None
            self._is_paused = False
            self._pause_event.clear()
            self._pause_btn.configure(text="Pause")
            self._status_var.set("Resumed processing...")
            self._refresh_time_stats()
        else:
            self._pause_started_mono = time.monotonic()
            self._is_paused = True
            self._pause_event.set()
            self._pause_btn.configure(text="Resume")
            self._status_var.set("Paused. Click Resume to continue or Cancel to stop.")
            self._refresh_time_stats()

    def _cancel(self) -> None:
        if self._is_paused and self._pause_started_mono is not None:
            self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_mono)
            self._pause_started_mono = None
            self._is_paused = False
        self._cancel_event.set()
        self._pause_event.clear()
        self._drive_wait_ctrl.request_cancel()
        self._status_var.set("Cancelling after current frame...")

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "history_refresh":
                    self._refresh_history_window()
                elif kind == "progress":
                    u: ProgressUpdate = payload
                    frac = max(0.0, min(1.0, float(u.overall_fraction)))
                    self._overall_fraction = frac
                    q_pct = u.queue_progress_pct if u.queue_progress_pct > 0 else (frac * 100.0)
                    s_pct = u.success_rate_pct
                    self._progress["value"] = q_pct
                    self._progress_pct_var.set(f"{q_pct:.1f}% / {s_pct:.1f}%")
                    self._success_pct_var.set(f"{s_pct:.2f}%")
                    self._status_var.set(u.message)
                    if u.batch_status:
                        self._current_batch_status = u.batch_status
                        self._batch_status_var.set(u.batch_status)
                    if u.stage == "waiting_drive":
                        self._drive_wait_kind = u.drive_wait_kind
                        self._drive_wait_root = u.drive_wait_root
                        self._drive_warn_var.set(u.drive_wait_message or u.message)
                        self._drive_banner.grid()
                    else:
                        self._drive_banner.grid_remove()
                    if u.active_duration_sec > 0 or u.sleep_duration_sec > 0 or u.drive_wait_duration_sec > 0:
                        self._sleep_dur_sec = u.sleep_duration_sec
                        self._drive_wait_dur_sec = u.drive_wait_duration_sec
                        self._active_wall_sec = u.wall_duration_sec
                        self._sleep_dur_var.set(_fmt_hms(u.sleep_duration_sec))
                        self._drive_wait_dur_var.set(_fmt_hms(u.drive_wait_duration_sec))
                        self._wall_dur_var.set(_fmt_hms(u.wall_duration_sec))
                        self._paused_dur_var.set(
                            f"{_fmt_hms(u.paused_duration_sec)} / {_fmt_hms(u.sleep_duration_sec)} / {_fmt_hms(u.drive_wait_duration_sec)}"
                        )
                    if u.current_video_name:
                        self._cur_video_var.set(_truncate_filename(u.current_video_name))
                    if u.processing_fps > 0:
                        self._speed_var.set(f"{u.processing_fps:.1f} FPS")
                    if u.eta_sec is not None:
                        self._last_pipeline_eta_sec = float(u.eta_sec)
                        self._last_eta_mono = time.monotonic()

                    # Phase 8 Live Auto Detection indicators
                    if u.selected_mode:
                        self._selected_mode_var.set("Auto Detect" if u.selected_mode == MODE_AUTO else u.selected_mode)
                    if u.detected_mode:
                        self._detected_mode_var.set(u.detected_mode)
                    self._primary_subjects_var.set(str(max(0, int(u.primary_subjects))))
                    if u.classification_confidence:
                        conf_txt = (
                            f"{u.classification_confidence} (Uncertain)"
                            if u.classification_uncertain and "Uncertain" not in u.classification_confidence
                            else u.classification_confidence
                        )
                        self._confidence_var.set(conf_txt)
                    if u.current_scene_number > 0:
                        self._scene_num_var.set(str(u.current_scene_number))
                    v_pct = max(0.0, min(100.0, float(u.video_fraction) * 100.0))
                    self._video_prog_pct_var.set(f"{v_pct:.0f}%")

                    total_v = max(u.total_videos, self._batch_total_videos)
                    completed_v = max(0, min(total_v, int(u.videos_completed)))
                    failed_v = max(0, int(u.failed_videos))
                    skipped_v = max(self._batch_skipped_videos, int(u.skipped_videos))
                    remaining_v = max(0, total_v - completed_v - failed_v)
                    self._batch_total_videos = total_v
                    self._batch_videos_completed = completed_v
                    self._batch_failed_videos = failed_v
                    self._batch_skipped_videos = skipped_v

                    best_l = max(0, int(u.best_landscape_exported))
                    best_p = max(0, int(u.best_portrait_exported))
                    alt_l = max(0, int(u.alt_landscape_exported))
                    alt_p = max(0, int(u.alt_portrait_exported))
                    self._batch_best_landscape = best_l
                    self._batch_best_portrait = best_p
                    self._batch_alt_landscape = alt_l
                    self._batch_alt_portrait = alt_p
                    self._batch_landscape_exported = best_l + alt_l
                    self._batch_portrait_exported = best_p + alt_p

                    self._total_videos_var.set(f"{total_v:,}")
                    self._videos_progress_var.set(f"{completed_v} / {total_v}")
                    self._remaining_videos_var.set(f"{remaining_v:,}")
                    self._failed_skipped_var.set(f"{failed_v} / {skipped_v}")
                    self._frames_var.set(f"{u.total_frames_analyzed:,}")
                    self._selected_var.set(f"{u.total_photos_selected:,}")
                    self._landscape_exported_var.set(f"{best_l:,} L / {best_p:,} P")
                    self._portrait_exported_var.set(f"{best_p:,}")
                    self._best_total_var.set(f"{best_l + best_p:,}")
                    self._alt_landscape_var.set(f"{alt_l:,}")
                    self._alt_portrait_var.set(f"{alt_p:,}")
                    self._alt_total_var.set(f"{alt_l + alt_p:,}")
                    self._grand_total_exported_var.set(f"{best_l + best_p + alt_l + alt_p:,}")
                    self._refresh_time_stats()
                elif kind == "finished":
                    res_list, batch_id, batch_modes, cancelled_cnt = payload
                    self._results = res_list
                    self._all_candidates = [c for r in self._results if r.ok for c in r.all_candidates]
                    if self._is_paused and self._pause_started_mono is not None:
                        self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_mono)
                        self._pause_started_mono = None
                    self._is_paused = False
                    finished_wall = datetime.now()
                    self._run_finished_wall = finished_wall
                    self._final_elapsed_sec = self._active_elapsed_sec()
                    self._final_paused_sec = max(0.0, self._paused_total_sec)
                    self._final_wall_sec = (
                        max(0.0, time.monotonic() - self._run_started_mono)
                        if self._run_started_mono is not None
                        else (self._final_elapsed_sec + self._final_paused_sec)
                    )
                    self._is_running = False
                    self._was_cancelled = self._cancel_event.is_set()
                    self._finished_clock_str = _fmt_clock(finished_wall, reference_start=self._run_started_wall)

                    total_v = max(self._batch_total_videos, len(self._results))
                    completed_v = sum(1 for r in self._results if r.ok)
                    failed_v = sum(1 for r in self._results if (not r.ok) and r.error != "Cancelled by user")
                    remaining_v = max(0, total_v - completed_v - failed_v)

                    best_l = sum(
                        1
                        for r in self._results
                        if r.ok
                        for c in r.best_candidates
                        if c.exported_path is not None and c.exported_path != c.portrait_exported_path
                    )
                    best_p = sum(
                        1
                        for r in self._results
                        if r.ok
                        for c in r.best_candidates
                        if c.portrait_exported_path is not None
                    )
                    alt_l = sum(
                        1
                        for r in self._results
                        if r.ok
                        for c in r.alternative_candidates
                        if c.exported_path is not None and c.exported_path != c.portrait_exported_path
                    )
                    alt_p = sum(
                        1
                        for r in self._results
                        if r.ok
                        for c in r.alternative_candidates
                        if c.portrait_exported_path is not None
                    )
                    grand_tot = best_l + best_p + alt_l + alt_p
                    frames_total = sum(r.frames_analyzed for r in self._results)

                    self._batch_videos_completed = completed_v
                    self._batch_failed_videos = failed_v
                    self._batch_best_landscape = best_l
                    self._batch_best_portrait = best_p
                    self._batch_alt_landscape = alt_l
                    self._batch_alt_portrait = alt_p
                    self._batch_landscape_exported = best_l + alt_l
                    self._batch_portrait_exported = best_p + alt_p

                    # Finalize persistent Batch History record with honest completion status
                    self._drive_banner.grid_remove()
                    self._last_failed_video_paths = [
                        r.video_path for r in self._results if (not r.ok) and r.error != "Cancelled by user" and not r.skipped_by_user
                    ]
                    if self._was_cancelled:
                        final_batch_status = BATCH_STATUS_CANCELLED
                    elif failed_v > 0:
                        final_batch_status = BATCH_STATUS_COMPLETED_ERRORS
                    else:
                        final_batch_status = BATCH_STATUS_COMPLETED_OK
                    self._batch_status_var.set(final_batch_status)

                    if batch_id:
                        self._history.update_batch_record(
                            batch_id,
                            status=final_batch_status,
                            finished_at=finished_wall.strftime("%Y-%m-%d %H:%M:%S"),
                            wall_duration_sec=self._final_wall_sec,
                            active_duration_sec=self._final_elapsed_sec,
                            paused_duration_sec=self._final_paused_sec,
                            sleep_duration_sec=self._sleep_dur_sec,
                            drive_wait_duration_sec=self._drive_wait_dur_sec,
                            attempted_videos=completed_v + failed_v,
                            videos_completed=completed_v,
                            failed_videos=failed_v,
                            skipped_videos=self._batch_skipped_videos,
                            cancelled_videos=cancelled_cnt,
                            total_frames_analyzed=frames_total,
                            detected_modes=batch_modes,
                            best_landscape_count=best_l,
                            best_portrait_count=best_p,
                            alt_landscape_count=alt_l,
                            alt_portrait_count=alt_p,
                            total_photos_exported=grand_tot,
                        )
                        self._refresh_history_window()

                    success_pct = (completed_v / float(total_v) * 100.0) if total_v > 0 else 0.0
                    queue_pct = ((completed_v + failed_v) / float(total_v) * 100.0) if total_v > 0 else 0.0
                    self._success_pct_var.set(f"{success_pct:.2f}%")

                    self._total_videos_var.set(f"{total_v:,}")
                    self._videos_progress_var.set(f"{completed_v} / {total_v}")
                    self._remaining_videos_var.set(f"{remaining_v:,}")
                    self._failed_skipped_var.set(f"{failed_v} / {self._batch_skipped_videos}")
                    self._frames_var.set(f"{frames_total:,}")
                    self._landscape_exported_var.set(f"{best_l:,} L / {best_p:,} P")
                    self._portrait_exported_var.set(f"{best_p:,}")
                    self._best_total_var.set(f"{best_l + best_p:,}")
                    self._alt_landscape_var.set(f"{alt_l:,}")
                    self._alt_portrait_var.set(f"{alt_p:,}")
                    self._alt_total_var.set(f"{alt_l + alt_p:,}")
                    self._grand_total_exported_var.set(f"{grand_tot:,}")

                    self._start_btn.configure(state="normal")
                    self._pause_btn.configure(state="disabled", text="Pause")
                    self._cancel_btn.configure(state="disabled")
                    has_cands = len(self._all_candidates) > 0
                    self._gallery_btn.configure(state="normal" if has_cands else "disabled")
                    index_html = Path(self._output_var.get()) / "Review" / "index.html"
                    self._html_btn.configure(state="normal" if index_html.is_file() else "disabled")

                    final_pct = 100.0 if not self._was_cancelled else float(self._progress["value"])
                    self._progress["value"] = final_pct
                    self._progress_pct_var.set(f"{queue_pct:.0f}% / {success_pct:.1f}%")
                    if not self._was_cancelled:
                        self._video_prog_pct_var.set("100%")
                    self._refresh_time_stats()

                    total_hms = _fmt_hms(self._final_elapsed_sec)
                    if self._was_cancelled:
                        self._cur_video_var.set("Cancelled")
                        self._status_var.set(
                            f"Cancelled after {total_hms} — {completed_v}/{total_v} video(s) completed, "
                            f"{best_l + best_p:,} best photos ({best_l:,}L / {best_p:,}P) + {alt_l + alt_p:,} alternatives."
                        )
                    elif failed_v > 0:
                        self._cur_video_var.set(f"{failed_v} Failed")
                        self._retry_failed_btn.configure(text=f"Retry {failed_v} Failed Videos")
                        self._retry_failed_btn.pack(side="left", padx=(8, 0))
                        self._status_var.set(
                            f"Completed With Errors — {completed_v} of {total_v} videos "
                            f"processed successfully. {failed_v} videos require retry."
                        )
                    else:
                        self._cur_video_var.set("All Done")
                        self._status_var.set(
                            f"Completed Successfully in {total_hms} — {completed_v}/{total_v} video(s), "
                            f"{frames_total:,} frames analysed, "
                            f"{best_l + best_p:,} best photos ({best_l:,}L / {best_p:,}P) exported."
                        )
                elif kind == "crash":
                    err_text, batch_id = payload if isinstance(payload, tuple) else (str(payload), self._active_batch_id)
                    if self._is_paused and self._pause_started_mono is not None:
                        self._paused_total_sec += max(0.0, time.monotonic() - self._pause_started_mono)
                        self._pause_started_mono = None
                    self._is_paused = False
                    finished_wall = datetime.now()
                    self._final_elapsed_sec = self._active_elapsed_sec()
                    self._final_paused_sec = max(0.0, self._paused_total_sec)
                    self._final_wall_sec = (
                        max(0.0, time.monotonic() - self._run_started_mono)
                        if self._run_started_mono is not None
                        else (self._final_elapsed_sec + self._final_paused_sec)
                    )
                    self._finished_clock_str = _fmt_clock(finished_wall, reference_start=self._run_started_wall)
                    self._is_running = False
                    self._was_cancelled = True
                    if batch_id:
                        self._history.update_batch_record(
                            batch_id,
                            status=STATUS_FAILED,
                            finished_at=finished_wall.strftime("%Y-%m-%d %H:%M:%S"),
                            wall_duration_sec=self._final_wall_sec,
                            active_duration_sec=self._final_elapsed_sec,
                            paused_duration_sec=self._final_paused_sec,
                        )
                        self._refresh_history_window()
                    self._refresh_time_stats()
                    self._start_btn.configure(state="normal")
                    self._pause_btn.configure(state="disabled", text="Pause")
                    self._cancel_btn.configure(state="disabled")
                    messagebox.showerror("Processing Error", err_text, parent=self.root)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _open_output_folder(self) -> None:
        out_dir = Path(self._output_var.get())
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(out_dir))
        except Exception:
            webbrowser.open(out_dir.as_uri())

    def _open_contact_sheet(self) -> None:
        index_html = Path(self._output_var.get()) / "Review" / "index.html"
        if index_html.is_file():
            webbrowser.open(index_html.as_uri())
        else:
            messagebox.showinfo("Contact Sheet", "No contact sheet found yet. Run processing first.", parent=self.root)

    def _open_gallery(self) -> None:
        if not self._all_candidates:
            messagebox.showinfo("Review Gallery", "No extracted photographs available yet.", parent=self.root)
            return
        ReviewGalleryWindow(
            self.root,
            self._all_candidates,
            output_dir=Path(self._output_var.get()),
            export_format=self._format_var.get(),
            jpeg_quality=int(self._jpeg_q_var.get()),
            output_resolution_mode=self._res_mode_var.get(),
            export_orientation=self._orientation_var.get(),
            custom_width=max(64, int(self._custom_w_var.get())),
            custom_height=max(64, int(self._custom_h_var.get())),
            subtle_sharpen=bool(self._subtle_sharpen_var.get()),
        )

    def _on_close(self) -> None:
        if self._worker and self._worker.is_alive():
            if not messagebox.askyesno("Quit", "Processing is running. Cancel and close FramePick AI?", parent=self.root):
                return
            self._cancel_event.set()
            self._pause_event.clear()
            self._drive_wait_ctrl.request_cancel()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()

