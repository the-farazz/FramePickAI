"""Obsidian Studio Video Processing Tracker view & compatible Toplevel wrapper.

Matches reference 03-Video-Tracker.png: Donut progress ring KPI strip with expandable
Details drawer (secondary statuses + selected row paths/failure reason), searchable
and filterable sortable paginated table with thumbnails & row actions, and recovery actions.
"""

from __future__ import annotations

import os
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional

from framepick.gui.icons import get_icon
from framepick.gui.theme import enable_dark_titlebar, get_theme_palette
from framepick.gui.widgets import (
    DonutProgressRing,
    LazyThumbLoader,
    ScrollableFrame,
    StudioButton,
    StudioCard,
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


def _fmt_dur(sec: float) -> str:
    if sec <= 0:
        return "—"
    total = int(round(sec))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _status_color(status: str, p: dict[str, str]) -> str:
    if status == TRK_COMPLETED:
        return p["success"]
    if status == TRK_PROCESSING:
        return p["accent_fg"]
    if status in (TRK_FAILED, TRK_MISSING_SOURCE):
        return p["danger"]
    if status in (TRK_INTERRUPTED, TRK_MISSING_EXPORTS, TRK_PARTIAL_EXPORTS):
        return p["warning"]
    return p["fg_muted"]


def _status_label(status: str) -> str:
    if status == TRK_PENDING:
        return "Unprocessed"
    return status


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
        self.decision: str = "ignore"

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


class VideoTrackerView(tk.Frame):
    """Embedded Obsidian Studio Video Tracker matching reference 03-Video-Tracker.png."""

    FILTER_OPTIONS = ("All statuses",) + ALL_TRACKER_STATUSES
    PAGE_SIZE = 10

    def __init__(
        self,
        master: tk.Misc,
        history_store: ProcessingHistoryStore,
        *,
        initial_paths: Optional[list[Path]] = None,
        batch_id: Optional[str] = None,
        active_video_path: Optional[Path] = None,
        on_queue_videos: Optional[Callable[[list[Path], str, Optional[str]], None]] = None,
        on_open_history: Optional[Callable[[], None]] = None,
        on_footer_update: Optional[Callable[[], None]] = None,
        embedded: bool = True,
    ) -> None:
        p = get_theme_palette()
        super().__init__(master, bg=p["bg_root"], bd=0, highlightthickness=0)
        self._palette = p
        self._history = history_store
        self._engine = VideoTrackerEngine(history_store)
        self._source_paths: list[Path] = list(initial_paths or [])
        self._batch_id = batch_id
        self._active_video_path = active_video_path
        self._on_queue_videos = on_queue_videos
        self._on_open_history = on_open_history
        self._on_footer_update = on_footer_update
        self._embedded = embedded
        self._thumb_loader = LazyThumbLoader(self, max_entries=100)

        self._summary: FolderTrackerSummary = FolderTrackerSummary()
        self._filtered_entries: list[VideoTrackerEntry] = []
        self._selected_keys: set[str] = set()
        self._active_entry: Optional[VideoTrackerEntry] = None
        self._sort_col = "filename"
        self._sort_desc = False
        self._page = 0
        self._details_open = False
        self._show_all_history = not bool(self._source_paths)

        self._search_var = tk.StringVar(value="")
        self._status_filter_var = tk.StringVar(value="All statuses")
        self._folder_crumb_var = tk.StringVar(value="All historical videos")
        self._kpi_main_var = tk.StringVar(value="0 of 0 completed")
        self._kpi_rem_var = tk.StringVar(value="0 remaining")
        self._cnt_completed = tk.StringVar(value="0")
        self._cnt_failed = tk.StringVar(value="0")
        self._cnt_interrupted = tk.StringVar(value="0")
        self._cnt_pending = tk.StringVar(value="0")
        self._page_info_var = tk.StringVar(value="Showing 0 videos")
        self._details_text_var = tk.StringVar(value="")

        self._build_ui()
        self._search_var.trace_add("write", lambda *_: self._apply_filter_reset_page())
        self.refresh_data()

    def _entry_key(self, e: VideoTrackerEntry) -> str:
        return str(e.video_path).lower()

    def _build_ui(self) -> None:
        p = self._palette
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        # ---- Top bar ----
        top = tk.Frame(self, bg=p["bg_root"])
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 8))
        top.columnconfigure(1, weight=1)
        self._top = top

        title_blk = tk.Frame(top, bg=p["bg_root"])
        title_blk.grid(row=0, column=0, sticky="w")
        self._title_blk = title_blk
        self._title_lbl = tk.Label(title_blk, text="Video Tracker", bg=p["bg_root"], fg=p["fg_text"], font=("Segoe UI", 15, "bold"))
        self._title_lbl.pack(anchor="w")
        crumb_row = tk.Frame(title_blk, bg=p["bg_root"])
        crumb_row.pack(anchor="w")
        self._crumb_row = crumb_row
        self._crumb_icon = tk.Label(crumb_row, bg=p["bg_root"], image=get_icon("folder", 14, p["fg_muted"], master=self))
        self._crumb_icon.pack(side="left", padx=(0, 6))
        self._crumb_lbl = tk.Label(crumb_row, textvariable=self._folder_crumb_var, bg=p["bg_root"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._crumb_lbl.pack(side="left")

        right_actions = tk.Frame(top, bg=p["bg_root"])
        right_actions.grid(row=0, column=2, sticky="e")
        self._right_actions = right_actions
        self._show_all_btn = StudioButton(right_actions, text="Show all history", variant="link", font=("Segoe UI", 9), pady=5, command=self._toggle_all_history)
        self._show_all_btn.pack(side="left", padx=(0, 8))
        self._refresh_btn = StudioButton(right_actions, icon="refresh", icon_size=15, padx=8, pady=6, command=self.refresh_data)
        self._refresh_btn.pack(side="left", padx=(0, 8))
        self._scan_btn = StudioButton(right_actions, text="Scan folder", icon="folder", icon_size=14, pady=6, padx=12, command=self._scan_folder)
        self._scan_btn.pack(side="left")

        # ---- KPI card with Donut Ring ----
        kpi_card = StudioCard(self)
        kpi_card.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 10))
        kpi_card.columnconfigure(0, weight=1)
        self._kpi_card = kpi_card

        kr = tk.Frame(kpi_card, bg=p["bg_panel"])
        kr.grid(row=0, column=0, sticky="ew", padx=18, pady=12)
        kr.columnconfigure(1, weight=2)
        kr.columnconfigure(3, weight=1)
        kr.columnconfigure(5, weight=1)
        kr.columnconfigure(7, weight=1)
        kr.columnconfigure(9, weight=1)
        self._kr = kr

        self._donut = DonutProgressRing(kr, size=62, thickness=6)
        self._donut.grid(row=0, column=0, padx=(0, 16))

        main_kpi = tk.Frame(kr, bg=p["bg_panel"])
        main_kpi.grid(row=0, column=1, sticky="w")
        self._main_kpi = main_kpi
        self._kpi_main_lbl = tk.Label(main_kpi, textvariable=self._kpi_main_var, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 12, "bold"))
        self._kpi_main_lbl.pack(anchor="w")
        self._kpi_rem_lbl = tk.Label(main_kpi, textvariable=self._kpi_rem_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._kpi_rem_lbl.pack(anchor="w")

        self._k_seps: list[tk.Frame] = []
        self._k_items: list[tuple[tk.Frame, tk.Label, tk.Label, tk.Label, str, str]] = []
        kpi_defs = (
            (2, 3, "check_circle", "success", "Completed", self._cnt_completed),
            (4, 5, "alert_circle", "danger", "Failed", self._cnt_failed),
            (6, 7, "pause_circle", "warning", "Interrupted", self._cnt_interrupted),
            (8, 9, "clock_circle", "fg_muted", "Unprocessed", self._cnt_pending),
        )
        for scol, col, icon_name, ckey, label, var in kpi_defs:
            sep = tk.Frame(kr, width=1, height=40, bg=p["border"])
            sep.grid(row=0, column=scol, padx=14, sticky="ns")
            self._k_seps.append(sep)
            box = tk.Frame(kr, bg=p["bg_panel"])
            box.grid(row=0, column=col, sticky="w")
            ic = tk.Label(box, bg=p["bg_panel"], image=get_icon(icon_name, 20, p[ckey], master=self))
            ic.grid(row=0, column=0, rowspan=2, padx=(0, 10))
            tl = tk.Label(box, text=label, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
            tl.grid(row=0, column=1, sticky="w")
            vl = tk.Label(box, textvariable=var, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 15, "bold"))
            vl.grid(row=1, column=1, sticky="w")
            self._k_items.append((box, ic, tl, vl, icon_name, ckey))

        self._details_btn = StudioButton(kr, text="Details", variant="ghost", icon_right="chevron_right", icon_size=14, command=self._toggle_details)
        self._details_btn.grid(row=0, column=10, sticky="e", padx=(10, 0))

        self._details_drawer = tk.Frame(kpi_card, bg=p["bg_tile"], highlightbackground=p["border"], highlightthickness=1)
        self._details_lbl = tk.Label(self._details_drawer, textvariable=self._details_text_var, bg=p["bg_tile"], fg=p["fg_muted"], font=("Segoe UI", 9), justify="left", anchor="w", wraplength=1200)
        self._details_lbl.pack(fill="x", padx=14, pady=8)

        # ---- Table card ----
        table_card = StudioCard(self)
        table_card.grid(row=2, column=0, sticky="nsew", padx=16, pady=(0, 6))
        table_card.columnconfigure(0, weight=1)
        table_card.rowconfigure(2, weight=1)
        self._table_card = table_card

        toolbar = tk.Frame(table_card, bg=p["bg_panel"])
        toolbar.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 8))
        toolbar.columnconfigure(2, weight=1)
        self._toolbar = toolbar

        srch_wrap = tk.Frame(toolbar, bg=p["bg_input"], highlightbackground=p["border"], highlightthickness=1)
        srch_wrap.grid(row=0, column=0, sticky="w", padx=(0, 10))
        self._srch_wrap = srch_wrap
        self._srch_icon = tk.Label(srch_wrap, bg=p["bg_input"], image=get_icon("search", 14, p["fg_muted"], master=self))
        self._srch_icon.pack(side="left", padx=(8, 4))
        self._search_entry = tk.Entry(srch_wrap, textvariable=self._search_var, bg=p["bg_input"], fg=p["fg_text"], insertbackground=p["fg_text"], relief="flat", width=26, font=("Segoe UI", 9))
        self._search_entry.pack(side="left", padx=(0, 8), pady=5)

        self._status_cb = ttk.Combobox(toolbar, textvariable=self._status_filter_var, values=list(self.FILTER_OPTIONS), state="readonly", width=20)
        self._status_cb.grid(row=0, column=1, sticky="w")
        self._status_cb.bind("<<ComboboxSelected>>", lambda _e: self._apply_filter_reset_page())

        self._export_btn = StudioButton(toolbar, text="Export status report", icon="download", icon_size=14, pady=5, padx=12, command=self._export_csv)
        self._export_btn.grid(row=0, column=3, sticky="e", padx=(0, 6))
        self._more_btn = StudioButton(toolbar, icon="dots", icon_size=15, padx=8, pady=5, command=self._show_bulk_menu)
        self._more_btn.grid(row=0, column=4, sticky="e")

        # Column header strip
        hdr = tk.Frame(table_card, bg=p["bg_tile"], highlightbackground=p["border"], highlightthickness=1)
        hdr.grid(row=1, column=0, sticky="ew", padx=1)
        self._hdr = hdr
        self._hdr_labels: list[tk.Widget] = []
        col_specs = [
            (0, "", 36, 0, "center", None),
            (1, "Video", 240, 0, "w", "filename"),
            (2, "Duration", 84, 8, "center", "duration"),
            (3, "Size", 80, 7, "center", "size"),
            (4, "Status", 155, 15, "w", "status"),
            (5, "Mode", 130, 13, "w", "mode"),
            (6, "Best L / P", 92, 9, "center", "best"),
            (7, "Alt", 58, 5, "center", "alt"),
            (8, "Total", 66, 6, "center", "total"),
            (9, "", 40, 0, "center", None),
        ]
        for ci, txt, minw, cw, anc, skey in col_specs:
            if ci == 1:
                hdr.columnconfigure(ci, weight=1, minsize=minw)
            else:
                hdr.columnconfigure(ci, minsize=minw)
            if ci == 0:
                chk = tk.Label(hdr, bg=p["bg_tile"], image=get_icon("checkbox_off", 16, p["fg_dim"], master=self), cursor="hand2")
                chk.grid(row=0, column=ci, pady=8)
                chk.bind("<ButtonRelease-1>", lambda _e: self._toggle_select_all_page())
                self._hdr_labels.append(chk)
                continue
            lbl = tk.Label(hdr, text=txt, bg=p["bg_tile"], fg=p["fg_muted"], font=("Segoe UI", 9, "bold"), anchor=anc, width=cw if cw else 0, cursor="hand2" if skey else "arrow")
            lbl.grid(row=0, column=ci, sticky="ew", padx=5, pady=8)
            if skey:
                lbl.bind("<ButtonRelease-1>", lambda _e, k=skey: self._sort_by(k))
            self._hdr_labels.append(lbl)

        self._rows_scroll = ScrollableFrame(table_card, bg_key="bg_panel")
        self._rows_scroll.grid(row=2, column=0, sticky="nsew")

        # Pagination footer
        pag = tk.Frame(table_card, bg=p["bg_panel"])
        pag.grid(row=3, column=0, sticky="ew", padx=14, pady=8)
        self._pag = pag
        self._page_lbl = tk.Label(pag, textvariable=self._page_info_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._page_lbl.pack(side="left")
        self._next_page_btn = StudioButton(pag, icon="chevron_right", icon_size=14, padx=7, pady=4, command=lambda: self._step_page(1))
        self._next_page_btn.pack(side="right")
        self._prev_page_btn = StudioButton(pag, icon="chevron_left", icon_size=14, padx=7, pady=4, command=lambda: self._step_page(-1))
        self._prev_page_btn.pack(side="right", padx=(0, 6))

        if not self._embedded:
            ft = tk.Frame(self, bg=p["bg_header"], highlightbackground=p["border"], highlightthickness=1)
            ft.grid(row=3, column=0, sticky="ew")
            self._local_ft = ft
            self.build_footer_buttons(ft)

    def build_footer_buttons(self, container: tk.Frame) -> None:
        rem = self._summary.remaining_unique
        btn_int = StudioButton(container, text="Resume interrupted", pady=7, padx=14, command=self._resume_interrupted)
        btn_int.pack(side="left", padx=(0, 8))
        btn_fail = StudioButton(container, text="Retry failed only", icon="refresh", icon_size=14, pady=7, padx=14, command=self._retry_failed_only)
        btn_fail.pack(side="left", padx=(0, 8))
        btn_rem = StudioButton(container, text=f"Process remaining ({rem})", variant="primary", icon="play", icon_size=13, pady=7, padx=16, command=self._process_remaining)
        btn_rem.pack(side="left")

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        pal = p or get_theme_palette()
        self._palette = pal
        self.configure(bg=pal["bg_root"])
        for frm in (self._top, self._title_blk, self._crumb_row, self._right_actions):
            frm.configure(bg=pal["bg_root"])
        self._title_lbl.configure(bg=pal["bg_root"], fg=pal["fg_text"])
        self._crumb_lbl.configure(bg=pal["bg_root"], fg=pal["fg_muted"])
        self._crumb_icon.configure(bg=pal["bg_root"], image=get_icon("folder", 14, pal["fg_muted"], master=self))
        for card in (self._kpi_card, self._table_card):
            card.apply_theme(pal)
        for frm in (self._kr, self._main_kpi, self._toolbar, self._pag):
            frm.configure(bg=pal["bg_panel"])
        self._kpi_main_lbl.configure(bg=pal["bg_panel"], fg=pal["fg_text"])
        self._kpi_rem_lbl.configure(bg=pal["bg_panel"], fg=pal["fg_muted"])
        self._donut.apply_theme(pal)
        for sep in self._k_seps:
            sep.configure(bg=pal["border"])
        for box, ic, tl, vl, icon_name, ckey in self._k_items:
            box.configure(bg=pal["bg_panel"])
            ic.configure(bg=pal["bg_panel"], image=get_icon(icon_name, 20, pal[ckey], master=self))
            tl.configure(bg=pal["bg_panel"], fg=pal["fg_muted"])
            vl.configure(bg=pal["bg_panel"], fg=pal["fg_text"])
        self._details_drawer.configure(bg=pal["bg_tile"], highlightbackground=pal["border"])
        self._details_lbl.configure(bg=pal["bg_tile"], fg=pal["fg_muted"])
        self._srch_wrap.configure(bg=pal["bg_input"], highlightbackground=pal["border"])
        self._srch_icon.configure(bg=pal["bg_input"], image=get_icon("search", 14, pal["fg_muted"], master=self))
        self._search_entry.configure(bg=pal["bg_input"], fg=pal["fg_text"], insertbackground=pal["fg_text"])
        self._hdr.configure(bg=pal["bg_tile"], highlightbackground=pal["border"])
        for w in self._hdr_labels:
            w.configure(bg=pal["bg_tile"])
            if isinstance(w, tk.Label) and w.cget("text"):
                w.configure(fg=pal["fg_muted"])
        self._page_lbl.configure(bg=pal["bg_panel"], fg=pal["fg_muted"])
        self._rows_scroll.apply_theme(pal)
        for btn in (self._show_all_btn, self._refresh_btn, self._scan_btn, self._details_btn, self._export_btn, self._more_btn, self._prev_page_btn, self._next_page_btn):
            btn.apply_theme(pal)
        self._render_rows()

    def set_source_paths(self, paths: list[Path], *, batch_id: Optional[str] = None, active_video_path: Optional[Path] = None) -> None:
        self._source_paths = list(paths)
        self._batch_id = batch_id
        self._active_video_path = active_video_path
        self._show_all_history = not bool(paths)
        self.refresh_data()

    def _toggle_all_history(self) -> None:
        self._show_all_history = not self._show_all_history
        self._show_all_btn.configure_btn(text="Show current folder" if self._show_all_history and self._source_paths else "Show all history")
        self.refresh_data()

    def _scan_folder(self) -> None:
        d = filedialog.askdirectory(parent=self.winfo_toplevel(), title="Select Folder to Scan")
        if not d:
            return
        from framepick.pipeline import discover_videos
        vids = discover_videos([d])
        self._source_paths = vids
        self._show_all_history = False
        self._show_all_btn.configure_btn(text="Show all history")
        self._folder_crumb_var.set(str(d))
        self.refresh_data()

    def refresh_data(self) -> None:
        if self._show_all_history or not self._source_paths:
            self._summary = self._engine.analyze_from_history(active_video_path=self._active_video_path)
            if not self._source_paths:
                self._folder_crumb_var.set("All historical videos")
        else:
            self._summary = self._engine.analyze_paths(
                self._source_paths,
                active_video_path=self._active_video_path,
            )
            parent = self._source_paths[0].parent
            self._folder_crumb_var.set(f"{parent.parent.name}  /  {parent.name}" if parent.parent.name else str(parent))

        s = self._summary
        pct = (s.completed / float(s.total_unique) * 100.0) if s.total_unique > 0 else 0.0
        self._donut.set_percent(pct)
        self._kpi_main_var.set(f"{s.completed} of {s.total_unique} completed")
        self._kpi_rem_var.set(f"{s.remaining_unique} remaining")
        self._cnt_completed.set(str(s.completed))
        self._cnt_failed.set(str(s.failed))
        self._cnt_interrupted.set(str(s.interrupted))
        self._cnt_pending.set(str(s.never_processed))
        self._update_details_text()
        self._apply_filter_reset_page()
        if self._on_footer_update is not None:
            self._on_footer_update()

    def _update_details_text(self) -> None:
        s = self._summary
        lines = [
            f"Unique: {s.total_unique}   •   Currently processing: {s.currently_processing}   •   "
            f"Missing source: {s.missing_source}   •   Missing/partial exports: {s.missing_or_partial_exports}   •   "
            f"Cancelled: {s.cancelled}   •   Est. remaining: {_fmt_dur(s.estimated_remaining_sec)}"
        ]
        if self._active_entry is not None:
            e = self._active_entry
            lines.append(f"Selected: {e.filename}   |   Source: {e.video_path}   |   Output: {e.output_location or '—'}")
            if e.failure_reason:
                lines.append(f"Failure reason: {e.failure_reason}")
        self._details_text_var.set("\n".join(lines))

    def _toggle_details(self) -> None:
        self._details_open = not self._details_open
        if self._details_open:
            self._details_drawer.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 10))
            self._details_btn.configure_btn(icon_right="chevron_down")
            self._update_details_text()
        else:
            self._details_drawer.grid_remove()
            self._details_btn.configure_btn(icon_right="chevron_right")

    def _apply_filter_reset_page(self) -> None:
        self._page = 0
        self._apply_filter()

    def _apply_filter(self) -> None:
        q = self._search_var.get().strip().lower()
        st_f = self._status_filter_var.get()
        items = list(self._summary.entries)
        if st_f and st_f != "All statuses":
            items = [e for e in items if e.status == st_f]
        if q:
            items = [e for e in items if q in e.filename.lower() or q in e.source_folder.lower() or q in e.status.lower()]
        key_fn = {
            "filename": lambda e: e.filename.lower(),
            "duration": lambda e: e.duration_sec,
            "size": lambda e: e.file_size_bytes,
            "status": lambda e: e.status.lower(),
            "mode": lambda e: e.photography_mode.lower(),
            "best": lambda e: e.best_landscape + e.best_portrait,
            "alt": lambda e: e.alt_photos,
            "total": lambda e: e.total_exported,
        }.get(self._sort_col, lambda e: e.filename.lower())
        items.sort(key=key_fn, reverse=self._sort_desc)
        self._filtered_entries = items
        self._render_rows()

    def _sort_by(self, col: str) -> None:
        if self._sort_col == col:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_col = col
            self._sort_desc = False
        self._apply_filter()

    def _step_page(self, delta: int) -> None:
        max_page = max(0, (len(self._filtered_entries) - 1) // self.PAGE_SIZE)
        self._page = max(0, min(max_page, self._page + delta))
        self._render_rows()

    def _toggle_select_all_page(self) -> None:
        start = self._page * self.PAGE_SIZE
        slice_e = self._filtered_entries[start:start + self.PAGE_SIZE]
        all_sel = slice_e and all(self._entry_key(e) in self._selected_keys for e in slice_e)
        for e in slice_e:
            if all_sel:
                self._selected_keys.discard(self._entry_key(e))
            else:
                self._selected_keys.add(self._entry_key(e))
        self._render_rows()

    def _render_rows(self) -> None:
        p = self._palette
        inner = self._rows_scroll.inner
        for child in inner.winfo_children():
            child.destroy()

        total = len(self._filtered_entries)
        if total == 0:
            self._page_info_var.set("Showing 0 videos")
            tk.Label(inner, text="No videos match the current filter. Click 'Scan folder' or clear filters.", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 10), pady=40).pack()
            return

        start = self._page * self.PAGE_SIZE
        end = min(total, start + self.PAGE_SIZE)
        self._page_info_var.set(f"Showing {start + 1}–{end} of {total} videos")
        self._thumb_loader.cancel_pending()

        for row_idx, entry in enumerate(self._filtered_entries[start:end]):
            key = self._entry_key(entry)
            is_sel = key in self._selected_keys
            is_act = self._active_entry is not None and self._entry_key(self._active_entry) == key
            bg = p["bg_selected"] if is_act else p["bg_panel"]

            rf = tk.Frame(inner, bg=bg, cursor="hand2")
            rf.pack(fill="x")
            rf.columnconfigure(1, weight=1, minsize=240)
            for ci, minw in ((0, 36), (2, 84), (3, 80), (4, 155), (5, 130), (6, 92), (7, 58), (8, 66), (9, 40)):
                rf.columnconfigure(ci, minsize=minw)

            chk = tk.Label(rf, bg=bg, image=get_icon("checkbox_on" if is_sel else "checkbox_off", 16, p["accent"] if is_sel else p["fg_dim"], master=self), cursor="hand2")
            chk.grid(row=0, column=0, padx=6, pady=8)
            chk.bind("<ButtonRelease-1>", lambda _e, k=key: self._toggle_row_check(k))

            vid_cell = tk.Frame(rf, bg=bg)
            vid_cell.grid(row=0, column=1, sticky="ew", padx=6, pady=6)
            t_lbl = tk.Label(vid_cell, bg=bg, bd=0)
            t_lbl.pack(side="left", padx=(0, 12))

            def _apply(ph: ImageTk.PhotoImage, tl=t_lbl) -> None:
                try:
                    if tl.winfo_exists():
                        tl.configure(image=ph)
                        tl._img_ref = ph  # type: ignore[attr-defined]
                except Exception:
                    pass

            thumb_src = entry.exported_files[0] if (entry.exported_files and Path(entry.exported_files[0]).is_file()) else entry.video_path
            is_vid = thumb_src == entry.video_path
            t_ph = self._thumb_loader.request(thumb_src, 92, 48, _apply, is_video=is_vid, radius=5)
            t_lbl.configure(image=t_ph)
            tk.Label(vid_cell, text=entry.filename, bg=bg, fg=p["fg_text"], font=("Segoe UI", 9, "bold"), anchor="w").pack(side="left")

            tk.Label(rf, text=_fmt_dur(entry.duration_sec), bg=bg, fg=p["fg_muted"], font=("Segoe UI", 9), width=8).grid(row=0, column=2, padx=5)
            tk.Label(rf, text=f"{entry.file_size_mb:.0f} MB" if entry.file_size_mb >= 1 else "—", bg=bg, fg=p["fg_muted"], font=("Segoe UI", 9), width=7).grid(row=0, column=3, padx=5)

            st_col = _status_color(entry.status, p)
            st_lbl = tk.Label(rf, text=f"●  {_status_label(entry.status)}", bg=bg, fg=st_col, font=("Segoe UI", 9, "bold"), anchor="w", width=15)
            st_lbl.grid(row=0, column=4, sticky="w", padx=5)

            m_txt = entry.photography_mode or "—"
            if m_txt.startswith("Auto Detect"):
                m_txt = "Auto Detect"
            tk.Label(rf, text=m_txt, bg=bg, fg=p["fg_muted"], font=("Segoe UI", 9), anchor="w", width=13).grid(row=0, column=5, sticky="w", padx=5)
            best_txt = f"{entry.best_landscape} / {entry.best_portrait}" if (entry.best_landscape or entry.best_portrait) else "—"
            tk.Label(rf, text=best_txt, bg=bg, fg=p["fg_text"] if best_txt != "—" else p["fg_dim"], font=("Segoe UI", 9), width=9).grid(row=0, column=6, padx=5)
            tk.Label(rf, text=str(entry.alt_photos) if entry.alt_photos else "—", bg=bg, fg=p["fg_muted"], font=("Segoe UI", 9), width=5).grid(row=0, column=7, padx=5)
            tk.Label(rf, text=str(entry.total_exported) if entry.total_exported else "—", bg=bg, fg=p["fg_text"] if entry.total_exported else p["fg_dim"], font=("Segoe UI", 9, "bold"), width=6).grid(row=0, column=8, padx=5)

            menu_lbl = tk.Label(rf, bg=bg, image=get_icon("dots", 16, p["fg_muted"], master=self), cursor="hand2")
            menu_lbl.grid(row=0, column=9, padx=6)
            menu_lbl.bind("<ButtonRelease-1>", lambda e, ent=entry: self._show_row_menu(e, ent))

            for w in (rf, vid_cell, st_lbl):
                w.bind("<ButtonRelease-1>", lambda _e, ent=entry: self._select_active_entry(ent))

            tk.Frame(inner, height=1, bg=p["border"]).pack(fill="x", padx=10)

    def _toggle_row_check(self, key: str) -> None:
        if key in self._selected_keys:
            self._selected_keys.discard(key)
        else:
            self._selected_keys.add(key)
        self._render_rows()

    def _select_active_entry(self, entry: VideoTrackerEntry) -> None:
        self._active_entry = entry
        self._update_details_text()
        self._render_rows()

    def _show_row_menu(self, event: tk.Event, entry: VideoTrackerEntry) -> None:
        m = tk.Menu(self, tearoff=0)
        m.add_command(label="Open source location", command=lambda: self._open_path(entry.video_path.parent))
        m.add_command(label="Open output folder", command=lambda: self._open_path(Path(entry.output_location)) if entry.output_location else None)
        m.add_separator()
        m.add_command(label="Retry / Reprocess video", command=lambda: self._queue([entry.video_path], "Reprocess Selected", self._batch_id))
        if entry.failure_reason:
            m.add_command(label="Show failure reason", command=lambda: messagebox.showinfo(entry.filename, entry.failure_reason, parent=self.winfo_toplevel()))
        m.tk_popup(event.x_root, event.y_root)

    def _show_bulk_menu(self) -> None:
        m = tk.Menu(self, tearoff=0)
        sel_paths = [e.video_path for e in self._summary.entries if self._entry_key(e) in self._selected_keys]
        m.add_command(label=f"Retry selected ({len(sel_paths)})", command=lambda: self._queue(sel_paths, "Retry Selected", self._batch_id) if sel_paths else None)
        m.add_command(label="Review missing exports", command=lambda: (self._status_filter_var.set(TRK_MISSING_EXPORTS), self._apply_filter_reset_page()))
        m.add_command(label="View completed videos", command=lambda: (self._status_filter_var.set(TRK_COMPLETED), self._apply_filter_reset_page()))
        bx = self._more_btn.winfo_rootx()
        by = self._more_btn.winfo_rooty() + self._more_btn.winfo_height()
        m.tk_popup(bx, by)

    def _open_path(self, path: Path) -> None:
        if not path.exists():
            messagebox.showwarning("Not Found", f"Path does not exist:\n{path}", parent=self.winfo_toplevel())
            return
        try:
            os.startfile(str(path))
        except Exception:
            webbrowser.open(path.as_uri())

    def _export_csv(self) -> None:
        dest = filedialog.asksaveasfilename(
            parent=self.winfo_toplevel(),
            title="Export Video Tracker Status Report",
            defaultextension=".csv",
            initialfile="video_tracker_status.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not dest:
            return
        export_status_csv(self._filtered_entries, Path(dest))
        messagebox.showinfo("Exported", f"Status report saved to:\n{dest}", parent=self.winfo_toplevel())

    def _queue(self, paths: list[Path], reason: str, parent_batch_id: Optional[str]) -> None:
        existing = [p for p in paths if p.is_file()]
        if not existing:
            messagebox.showinfo("No Videos Available", "No accessible source video files match this action.", parent=self.winfo_toplevel())
            return
        if self._on_queue_videos is not None:
            self._on_queue_videos(existing, reason, parent_batch_id)

    def _process_remaining(self) -> None:
        paths = [e.video_path for e in self._summary.entries if e.needs_processing]
        self._queue(paths, "Process Remaining", self._batch_id)

    def _retry_failed_only(self) -> None:
        paths = [e.video_path for e in self._summary.entries if e.status == TRK_FAILED]
        self._queue(paths, "Retry Failed Only", self._batch_id)

    def _resume_interrupted(self) -> None:
        paths = [e.video_path for e in self._summary.entries if e.status == TRK_INTERRUPTED]
        self._queue(paths, "Resume Interrupted", self._batch_id)

    def shutdown(self) -> None:
        self._thumb_loader.close()


class VideoTrackerWindow(tk.Toplevel):
    """Backward-compatible Toplevel wrapper embedding VideoTrackerView."""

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
        self.geometry("1280x760")
        self.minsize(980, 600)
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        self._view = VideoTrackerView(
            self,
            history_store,
            initial_paths=initial_paths,
            batch_id=batch_id,
            active_video_path=active_video_path,
            on_queue_videos=on_queue_videos,
            embedded=False,
        )
        self._view.pack(fill="both", expand=True)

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

    def destroy(self) -> None:
        view = self.__dict__.get("_view")
        if view is not None:
            view.shutdown()
        super().destroy()
