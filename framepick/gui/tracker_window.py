"""Video Processing Tracker window, Folder Status Dashboard, and Incomplete Batch Recovery dialog.

100% local & offline. Compact dark-themed Tkinter UI designed to fit comfortably on laptop screens.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional

from framepick.gui.theme import (
    ACCENT,
    BG_INPUT,
    BG_PANEL,
    BG_ROOT,
    BORDER,
    DANGER,
    FG_DIM,
    FG_MUTED,
    FG_TEXT,
    SUCCESS,
    WARNING,
    enable_dark_titlebar,
    get_theme_palette,
)
from framepick.history import IncompleteBatchInfo, ProcessingHistoryStore
from framepick.video_tracker import (
    ALL_TRACKER_STATUSES,
    TRK_CANCELLED,
    TRK_COMPLETED,
    TRK_FAILED,
    TRK_INTERRUPTED,
    TRK_MISSING_EXPORTS,
    TRK_MISSING_SOURCE,
    TRK_PARTIAL_EXPORTS,
    TRK_PENDING,
    TRK_PROCESSING,
    FolderTrackerSummary,
    VideoTrackerEngine,
    VideoTrackerEntry,
    export_status_csv,
)


def _fmt_hms(sec: Optional[float]) -> str:
    if sec is None or sec < 0:
        return "--:--:--"
    total = int(sec)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _open_path(parent: tk.Misc, path: str | Path, select_file: bool = False) -> None:
    p = Path(path)
    if select_file and p.is_file() and sys.platform == "win32":
        try:
            subprocess.Popen(["explorer", "/select,", str(p)])
            return
        except Exception:
            pass
    target = p if p.is_dir() else p.parent
    if not target.exists():
        messagebox.showinfo("Location Not Found", f"Path does not exist:\n{target}", parent=parent)
        return
    try:
        os.startfile(str(target))
    except Exception as exc:
        messagebox.showerror("Cannot Open Folder", str(exc), parent=parent)


class IncompleteBatchRecoveryDialog(tk.Toplevel):
    """Modal dialog shown on launch when an incomplete batch is found in SQLite."""

    def __init__(self, master: tk.Misc, info: IncompleteBatchInfo) -> None:
        super().__init__(master)
        self.title("Incomplete Processing Batch Found")
        p = get_theme_palette()
        self.configure(bg=p["bg_root"])
        self.geometry("600x430")
        self.minsize(520, 380)
        self.transient(master)
        enable_dark_titlebar(self, caption_hex=p["bg_header"])

        self.info = info
        self.decision: str = "ignore"  # "resume", "details", "ignore"

        outer = ttk.Frame(self, padding=16)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="An incomplete processing batch was found.", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            outer,
            text=(
                f"Batch ID: {info.batch.batch_id}  —  Previous session ended before all videos finished. "
                "Completed videos will be skipped automatically."
            ),
            style="Subtitle.TLabel",
            wraplength=560,
        ).pack(anchor="w", pady=(4, 12))

        card = ttk.LabelFrame(outer, text=" Batch Recovery Summary ", padding=12)
        card.pack(fill="x", pady=(0, 10))
        card.columnconfigure(1, weight=1)

        st = info.settings or {}
        settings_desc = (
            f"Mode: {st.get('mode', info.batch.selected_mode)} | "
            f"Analysis: {st.get('analysis_mode', 'full')} | "
            f"Orientation: {st.get('export_orientation', 'Both')} | "
            f"Format: {str(st.get('export_format', 'jpeg')).upper()}"
        )
        rows = [
            ("Original Batch Date:", info.batch.started_at),
            ("Total Videos:", f"{info.batch.total_videos_selected:,}"),
            ("Successfully Completed:", f"{len(info.completed_paths):,}"),
            ("Failed Videos:", f"{len(info.failed_paths):,}"),
            ("Interrupted Video:", Path(info.interrupted_video_path).name if info.interrupted_video_path else (info.batch.interrupted_video or "--")),
            ("Remaining Videos:", f"{info.remaining_count:,}"),
            ("Recorded Settings:", settings_desc),
        ]
        for r_idx, (lbl, val) in enumerate(rows):
            ttk.Label(card, text=lbl, style="Panel.TLabel").grid(row=r_idx, column=0, sticky="w", pady=3, padx=(0, 12))
            ttk.Label(card, text=val, style="StatVal.TLabel" if r_idx in (1, 2, 3, 5) else "Muted.TLabel", wraplength=380, justify="left").grid(
                row=r_idx, column=1, sticky="w", pady=3
            )

        btns = ttk.Frame(outer, padding=(0, 10, 0, 0))
        btns.pack(fill="x")
        resume_btn = ttk.Button(
            btns,
            text="Resume Remaining Videos (Recommended)",
            style="Accent.TButton",
            command=self._choose_resume,
        )
        resume_btn.pack(side="left", padx=(0, 8))
        ttk.Button(btns, text="View Batch Details", command=self._choose_details).pack(side="left", padx=(0, 8))
        ttk.Button(btns, text="Ignore for Now", command=self._choose_ignore).pack(side="right")

        self.protocol("WM_DELETE_WINDOW", self._choose_ignore)
        resume_btn.focus_set()
        self.grab_set()

    def _choose_resume(self) -> None:
        self.decision = "resume"
        self.destroy()

    def _choose_details(self) -> None:
        self.decision = "details"
        self.destroy()

    def _choose_ignore(self) -> None:
        self.decision = "ignore"
        self.destroy()


class VideoTrackerWindow(tk.Toplevel):
    """Folder Status Dashboard + Searchable, Sortable, Filterable Video Processing Tracker."""

    FILTER_OPTIONS = (
        "All Videos",
        "Remaining Only",
        TRK_COMPLETED,
        TRK_PROCESSING,
        TRK_PENDING,
        TRK_FAILED,
        TRK_INTERRUPTED,
        TRK_CANCELLED,
        TRK_MISSING_SOURCE,
        TRK_MISSING_EXPORTS,
        TRK_PARTIAL_EXPORTS,
    )

    COLUMNS = (
        ("filename", "Video Filename", 145),
        ("source_folder", "Source Folder", 180),
        ("duration", "Duration", 72),
        ("size", "File Size", 75),
        ("status", "Processing Status", 135),
        ("mode", "Photography Mode Used", 150),
        ("last_date", "Last Processing Date", 135),
        ("proc_dur", "Proc. Duration", 85),
        ("best_l", "Best L", 55),
        ("best_p", "Best P", 55),
        ("alt", "Alt", 48),
        ("total_exp", "Total Exported", 85),
        ("reason", "Failure Reason", 210),
        ("output", "Output Location", 170),
    )

    def __init__(
        self,
        master: tk.Misc,
        history_store: ProcessingHistoryStore,
        *,
        initial_paths: Optional[list[Path]] = None,
        batch_id: Optional[str] = None,
        active_video_path: Optional[Path] = None,
        on_queue_videos: Optional[Callable[[list[Path], str, Optional[str]], None]] = None,
    ) -> None:
        super().__init__(master)
        self.title("FramePick AI — Video Processing Tracker")
        p = get_theme_palette()
        self.configure(bg=p["bg_root"])
        self.geometry("1180x720")
        self.minsize(920, 560)
        self.transient(master)
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        self._kpi_tiles: list[tk.Frame] = []
        self._header_divider: Optional[tk.Frame] = None

        self._history = history_store
        self._engine = VideoTrackerEngine(history_store)
        self._selected_paths: Optional[list[Path]] = list(initial_paths) if initial_paths else None
        self._batch_id: Optional[str] = batch_id
        self._active_video_path: Optional[Path] = active_video_path
        self._on_queue_videos = on_queue_videos

        self._summary: FolderTrackerSummary = FolderTrackerSummary()
        self._filtered_entries: list[VideoTrackerEntry] = []
        self._sort_col: str = "filename"
        self._sort_desc: bool = False

        # Dashboard metric variables
        self._m_total = tk.StringVar(value="0")
        self._m_completed = tk.StringVar(value="0")
        self._m_never = tk.StringVar(value="0")
        self._m_failed = tk.StringVar(value="0")
        self._m_interrupted = tk.StringVar(value="0")
        self._m_cancelled = tk.StringVar(value="0")
        self._m_missing_src = tk.StringVar(value="0")
        self._m_missing_exp = tk.StringVar(value="0")
        self._m_remaining = tk.StringVar(value="0")
        self._m_est_dur = tk.StringVar(value="--:--:--")

        self._search_var = tk.StringVar(value="")
        self._filter_var = tk.StringVar(value="All Videos")
        self._scope_var = tk.StringVar(value=self._scope_label())

        self._build_ui()
        self.refresh()

    def apply_theme(self, palette: Optional[dict[str, str]] = None) -> None:
        p = palette or get_theme_palette()
        self.configure(bg=p["bg_root"])
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        if self._header_divider is not None:
            self._header_divider.configure(bg=p["border"])
        for tile in self._kpi_tiles:
            try:
                tile.configure(bg=p["bg_tile"], highlightbackground=p["border"])
            except Exception:
                pass

    def _scope_label(self) -> str:
        if self._batch_id:
            return f"Scope: Batch {self._batch_id}"
        if self._selected_paths:
            return f"Scope: {len(self._selected_paths)} selected video(s)"
        return "Scope: All SQLite History (unique videos)"

    def _build_ui(self) -> None:
        p = get_theme_palette()
        # Studio Header Bar
        hdr = ttk.Frame(self, style="Header.TFrame", padding=(16, 10, 16, 10))
        hdr.pack(fill="x")
        left_h = ttk.Frame(hdr, style="Header.TFrame")
        left_h.pack(side="left")
        ttk.Label(left_h, text="Video Processing Tracker", style="HeaderTitle.TLabel").pack(anchor="w")
        ttk.Label(left_h, textvariable=self._scope_var, style="HeaderSubtitle.TLabel").pack(anchor="w", pady=(2, 0))
        ttk.Button(hdr, text="Refresh", style="HeaderBtn.TButton", command=self.refresh).pack(side="right", padx=(6, 0))
        ttk.Button(hdr, text="Show All History", style="HeaderBtn.TButton", command=self._show_all_history).pack(side="right", padx=(6, 0))
        ttk.Button(hdr, text="Scan Folder...", style="Accent.TButton", command=self._scan_folder).pack(side="right")
        self._header_divider = tk.Frame(self, bg=p["border"], height=1)
        self._header_divider.pack(fill="x")

        outer = ttk.Frame(self, padding=10)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(1, weight=1)

        # Folder Status Dashboard
        dash = ttk.LabelFrame(outer, text=" Folder Status Dashboard (Unique Videos — Zero Double Counting) ", padding=8)
        dash.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        for col in range(5):
            dash.columnconfigure(col, weight=1, uniform="trk_dash")

        metrics = [
            (0, 0, "Total Unique Videos", self._m_total),
            (0, 1, "Successfully Processed", self._m_completed),
            (0, 2, "Never Processed", self._m_never),
            (0, 3, "Previously Failed", self._m_failed),
            (0, 4, "Interrupted", self._m_interrupted),
            (1, 0, "Cancelled", self._m_cancelled),
            (1, 1, "Missing Source Files", self._m_missing_src),
            (1, 2, "Missing / Incomplete Exports", self._m_missing_exp),
            (1, 3, "Remaining Videos", self._m_remaining),
            (1, 4, "Est. Processing Duration", self._m_est_dur),
        ]
        for r, c, lbl, var in metrics:
            tile = tk.Frame(
                dash,
                bg=p["bg_tile"],
                highlightbackground=p["border"],
                highlightthickness=1,
                bd=0,
            )
            tile.grid(row=r, column=c, sticky="ew", padx=(0, 6), pady=(0, 5))
            self._kpi_tiles.append(tile)
            cell = ttk.Frame(tile, style="Kpi.TFrame", padding=(8, 4))
            cell.pack(fill="both", expand=True)
            ttk.Label(cell, text=lbl.upper(), style="KpiLabel.TLabel").pack(anchor="w")
            ttk.Label(cell, textvariable=var, style="KpiVal.TLabel").pack(anchor="w", pady=(1, 0))

        dbtn_row1 = ttk.Frame(dash, style="Panel.TFrame")
        dbtn_row1.grid(row=2, column=0, columnspan=5, sticky="ew", pady=(6, 2))
        ttk.Button(dbtn_row1, text="Process Remaining Only (Recommended)", style="Accent.TButton", command=self._action_process_remaining).pack(side="left", padx=(0, 5))
        ttk.Button(dbtn_row1, text="Retry Failed Only", command=self._action_retry_failed).pack(side="left", padx=(0, 5))
        ttk.Button(dbtn_row1, text="Resume Interrupted Videos", command=self._action_resume_interrupted).pack(side="left", padx=(0, 5))
        ttk.Button(dbtn_row1, text="Reprocess Selected Videos", command=self._action_reprocess_selected).pack(side="right")

        dbtn_row2 = ttk.Frame(dash, style="Panel.TFrame")
        dbtn_row2.grid(row=3, column=0, columnspan=5, sticky="ew", pady=(2, 0))
        ttk.Button(dbtn_row2, text="View Completed Videos", command=lambda: self._set_filter(TRK_COMPLETED)).pack(side="left", padx=(0, 5))
        ttk.Button(dbtn_row2, text="View Remaining Videos", command=lambda: self._set_filter("Remaining Only")).pack(side="left", padx=(0, 5))
        ttk.Button(dbtn_row2, text="Review Missing Exports", command=lambda: self._set_filter(TRK_MISSING_EXPORTS)).pack(side="left", padx=(0, 5))
        ttk.Button(dbtn_row2, text="Export Status Report", command=self._export_csv).pack(side="right")

        # Search + Filter + Table
        tbl_box = ttk.Frame(outer, style="Panel.TFrame", padding=6)
        tbl_box.grid(row=1, column=0, sticky="nsew")
        tbl_box.columnconfigure(0, weight=1)
        tbl_box.rowconfigure(1, weight=1)

        fbar = ttk.Frame(tbl_box, style="Panel.TFrame")
        fbar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Label(fbar, text="Search:", style="Panel.TLabel").pack(side="left", padx=(0, 4))
        se = ttk.Entry(fbar, textvariable=self._search_var, width=28)
        se.pack(side="left", padx=(0, 12))
        self._search_var.trace_add("write", lambda *_: self._apply_filters())

        ttk.Label(fbar, text="Status Filter:", style="Panel.TLabel").pack(side="left", padx=(0, 4))
        fcb = ttk.Combobox(fbar, textvariable=self._filter_var, values=self.FILTER_OPTIONS, state="readonly", width=24)
        fcb.pack(side="left")
        fcb.bind("<<ComboboxSelected>>", lambda _e: self._apply_filters())

        col_ids = [c[0] for c in self.COLUMNS]
        self._tree = ttk.Treeview(tbl_box, columns=col_ids, show="headings", selectmode="extended")
        for cid, label, width in self.COLUMNS:
            self._tree.heading(cid, text=label, command=lambda k=cid: self._sort_by(k))
            self._tree.column(cid, width=width, anchor="w")

        # Color-coded status tags
        self._tree.tag_configure(TRK_COMPLETED, foreground="#4ade80")       # Green
        self._tree.tag_configure(TRK_PROCESSING, foreground="#60a5fa")      # Blue
        self._tree.tag_configure(TRK_PENDING, foreground="#facc15")         # Yellow
        self._tree.tag_configure(TRK_FAILED, foreground="#f87171")          # Red
        self._tree.tag_configure(TRK_INTERRUPTED, foreground="#fb923c")     # Orange
        self._tree.tag_configure(TRK_MISSING_EXPORTS, foreground="#fb923c") # Orange
        self._tree.tag_configure(TRK_PARTIAL_EXPORTS, foreground="#fb923c") # Orange
        self._tree.tag_configure(TRK_CANCELLED, foreground="#94a3b8")       # Grey
        self._tree.tag_configure(TRK_MISSING_SOURCE, foreground="#94a3b8")  # Grey

        self._tree.grid(row=1, column=0, sticky="nsew")
        vsb = ttk.Scrollbar(tbl_box, orient="vertical", command=self._tree.yview)
        vsb.grid(row=1, column=1, sticky="ns")
        hsb = ttk.Scrollbar(tbl_box, orient="horizontal", command=self._tree.xview)
        hsb.grid(row=2, column=0, sticky="ew")
        self._tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        # Row action bar
        abar = ttk.Frame(outer, padding=(0, 6, 0, 0))
        abar.grid(row=3, column=0, sticky="ew")
        ttk.Button(abar, text="Open Source Location", command=self._open_selected_source).pack(side="left", padx=(0, 5))
        ttk.Button(abar, text="Open Output Folder", command=self._open_selected_output).pack(side="left", padx=(0, 5))
        ttk.Button(abar, text="View Exported Photos", command=self._view_exported_photos).pack(side="left", padx=(0, 5))
        ttk.Button(abar, text="Retry Selected Videos", command=self._action_retry_selected).pack(side="left", padx=(0, 5))
        ttk.Button(abar, text="Retry All Failed Videos", command=self._action_retry_failed).pack(side="left", padx=(0, 5))
        ttk.Button(abar, text="Process All Remaining Videos", command=self._action_process_remaining).pack(side="left", padx=(0, 5))
        ttk.Button(abar, text="Export CSV Report", command=self._export_csv).pack(side="right")

    def refresh(self) -> None:
        self._scope_var.set(self._scope_label())
        if self._batch_id:
            self._summary = self._engine.analyze_from_history(
                batch_id=self._batch_id, active_video_path=self._active_video_path
            )
        elif self._selected_paths:
            self._summary = self._engine.analyze_paths(
                self._selected_paths, active_video_path=self._active_video_path
            )
        else:
            self._summary = self._engine.analyze_from_history(active_video_path=self._active_video_path)

        s = self._summary
        self._m_total.set(f"{s.total_unique:,}")
        self._m_completed.set(f"{s.completed:,}")
        self._m_never.set(f"{s.never_processed:,}")
        self._m_failed.set(f"{s.failed:,}")
        self._m_interrupted.set(f"{s.interrupted:,}")
        self._m_cancelled.set(f"{s.cancelled:,}")
        self._m_missing_src.set(f"{s.missing_source:,}")
        self._m_missing_exp.set(f"{s.missing_or_partial_exports:,}")
        self._m_remaining.set(f"{s.remaining_unique:,}")
        self._m_est_dur.set(_fmt_hms(s.estimated_remaining_sec))
        self._apply_filters()

    def _show_all_history(self) -> None:
        self._batch_id = None
        self._selected_paths = None
        self.refresh()

    def _scan_folder(self) -> None:
        from framepick.pipeline import discover_videos

        d = filedialog.askdirectory(title="Select Folder to Track (Recursive)", parent=self)
        if not d:
            return
        found = discover_videos([d])
        self._batch_id = None
        self._selected_paths = found
        self.refresh()

    def _set_filter(self, filt: str) -> None:
        self._filter_var.set(filt)
        self._apply_filters()

    def _sort_by(self, col: str) -> None:
        if self._sort_col == col:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_col = col
            self._sort_desc = False
        self._apply_filters()

    def _sort_key(self, e: VideoTrackerEntry):
        k = self._sort_col
        if k == "filename":
            return e.filename.lower()
        if k == "source_folder":
            return e.source_folder.lower()
        if k == "duration":
            return e.duration_sec
        if k == "size":
            return e.file_size_bytes
        if k == "status":
            return e.status
        if k == "mode":
            return e.photography_mode.lower()
        if k == "last_date":
            return e.last_processed_at
        if k == "proc_dur":
            return e.processing_duration_sec
        if k == "best_l":
            return e.best_landscape
        if k == "best_p":
            return e.best_portrait
        if k == "alt":
            return e.alt_photos
        if k == "total_exp":
            return e.total_exported
        if k == "reason":
            return e.failure_reason.lower()
        return e.output_location.lower()

    def _apply_filters(self) -> None:
        q = self._search_var.get().strip().lower()
        flt = self._filter_var.get()
        items: list[VideoTrackerEntry] = []
        for e in self._summary.entries:
            if flt == "Remaining Only" and not e.needs_processing:
                continue
            elif flt not in ("All Videos", "Remaining Only") and e.status != flt:
                continue
            if q:
                blob = f"{e.filename} {e.source_folder} {e.status} {e.photography_mode} {e.failure_reason} {e.output_location}".lower()
                if q not in blob:
                    continue
            items.append(e)

        items.sort(key=self._sort_key, reverse=self._sort_desc)
        self._filtered_entries = items

        self._tree.delete(*self._tree.get_children())
        for idx, e in enumerate(items):
            dur_txt = f"{e.duration_sec:.1f}s" if e.duration_sec > 0 else "--"
            sz_txt = f"{e.file_size_mb:.1f} MB" if e.file_size_bytes > 0 else "--"
            pd_txt = _fmt_hms(e.processing_duration_sec) if e.processing_duration_sec > 0 else "--"
            self._tree.insert(
                "",
                "end",
                iid=str(idx),
                tags=(e.status,),
                values=(
                    e.filename,
                    e.source_folder,
                    dur_txt,
                    sz_txt,
                    e.status,
                    e.photography_mode or "--",
                    e.last_processed_at or "--",
                    pd_txt,
                    e.best_landscape,
                    e.best_portrait,
                    e.alt_photos,
                    e.total_exported,
                    e.failure_reason,
                    e.output_location,
                ),
            )

    def _selected_entries(self) -> list[VideoTrackerEntry]:
        return [self._filtered_entries[int(iid)] for iid in self._tree.selection() if int(iid) < len(self._filtered_entries)]

    def _open_selected_source(self) -> None:
        sel = self._selected_entries()
        if not sel:
            messagebox.showinfo("Select Video", "Select a row first.", parent=self)
            return
        _open_path(self, sel[0].video_path, select_file=True)

    def _open_selected_output(self) -> None:
        sel = self._selected_entries()
        if not sel or not sel[0].output_location:
            messagebox.showinfo("Output Folder", "No output location recorded for selected row.", parent=self)
            return
        _open_path(self, sel[0].output_location)

    def _view_exported_photos(self) -> None:
        sel = self._selected_entries()
        if not sel:
            return
        entry = sel[0]
        existing = [Path(fp) for fp in entry.exported_files if Path(fp).is_file()]
        if existing:
            _open_path(self, existing[0], select_file=True)
        elif entry.output_location:
            _open_path(self, entry.output_location)
        else:
            messagebox.showinfo("No Exports", f"No exported photographs found for {entry.filename}.", parent=self)

    def _dispatch_paths(self, paths: list[Path], label: str) -> None:
        available = [p for p in paths if p.is_file()]
        if not available:
            messagebox.showinfo(label, "No accessible video files match this action.", parent=self)
            return
        if self._on_queue_videos is not None:
            self._on_queue_videos(available, label, self._batch_id)
            self.lift()
        else:
            messagebox.showinfo(label, f"{len(available)} video(s) ready.", parent=self)

    def _action_process_remaining(self) -> None:
        paths = [e.video_path for e in self._summary.entries if e.needs_processing and e.source_exists]
        self._dispatch_paths(paths, "Process Remaining Videos")

    def _action_retry_failed(self) -> None:
        paths = [e.video_path for e in self._summary.entries if e.status == TRK_FAILED and e.source_exists]
        if not paths:
            # Also check unresolved failed videos across SQLite history
            unresolved = self._history.get_unresolved_failed_videos(batch_id=self._batch_id)
            paths = [Path(r.source_path) for r in unresolved if Path(r.source_path).is_file()]
        self._dispatch_paths(paths, "Retry Failed Videos")

    def _action_resume_interrupted(self) -> None:
        paths = [e.video_path for e in self._summary.entries if e.status == TRK_INTERRUPTED and e.source_exists]
        self._dispatch_paths(paths, "Resume Interrupted Videos")

    def _action_retry_selected(self) -> None:
        sel = self._selected_entries()
        paths = [e.video_path for e in sel if e.source_exists]
        self._dispatch_paths(paths, "Retry Selected Videos")

    def _action_reprocess_selected(self) -> None:
        sel = self._selected_entries()
        if not sel:
            messagebox.showinfo("Reprocess Selected", "Select one or more videos in the table first.", parent=self)
            return
        paths = [e.video_path for e in sel if e.source_exists]
        self._dispatch_paths(paths, "Reprocess Selected Videos")

    def _export_csv(self) -> None:
        dest = filedialog.asksaveasfilename(
            title="Export Video Tracker Status CSV",
            defaultextension=".csv",
            initialfile="video_tracker_status.csv",
            filetypes=[("CSV files", "*.csv")],
            parent=self,
        )
        if not dest:
            return
        rows = self._filtered_entries if self._filtered_entries else self._summary.entries
        export_status_csv(rows, dest)
        messagebox.showinfo("Export Complete", f"Saved {len(rows)} row(s) to:\n{dest}", parent=self)
