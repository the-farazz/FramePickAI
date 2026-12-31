"""Processing History & Batch History Dashboard window for FramePick AI.

Displays two tabs:
  1. Video History — searchable, sortable individual video records with status filters,
     optional Batch ID filter, and actions (Open Output Folder, Open Source Location,
     Process Again, Export History to CSV).
  2. Batch History — searchable, sortable batch processing session records with
     Batch Details modal, View Individual Videos cross-link, Open Output Folder,
     and Export Batch History to CSV.
"""

from __future__ import annotations

import os
import subprocess
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional

from framepick.gui.theme import BG_PANEL, BG_ROOT, WARNING, enable_dark_titlebar, get_theme_palette
from framepick.history import (
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_PENDING,
    STATUS_PROCESSING,
    BatchRecord,
    HistoryRecord,
    ProcessingHistoryStore,
)

FILTER_OPTIONS = (
    "All Videos",
    STATUS_COMPLETED,
    STATUS_PENDING,
    STATUS_PROCESSING,
    STATUS_FAILED,
    STATUS_CANCELLED,
    STATUS_INTERRUPTED,
)

BATCH_FILTER_OPTIONS = (
    "All Batches",
    STATUS_COMPLETED,
    STATUS_PROCESSING,
    STATUS_FAILED,
    STATUS_CANCELLED,
    STATUS_INTERRUPTED,
)


def _fmt_hms(sec: float) -> str:
    """Format duration as HH:MM:SS (supports >24h without modulo wrap)."""
    total = max(0, int(sec))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _fmt_time_short(ts: Optional[str]) -> str:
    if not ts:
        return "--"
    # "YYYY-MM-DD HH:MM:SS" -> "HH:MM:SS" if same date, keep full if needed
    parts = ts.split(" ")
    return parts[1] if len(parts) == 2 else ts


class _BatchDetailsDialog(tk.Toplevel):
    """Detailed read-only modal showing complete timing, mode, and export breakdown for one batch."""

    def __init__(self, master: tk.Misc, batch: BatchRecord) -> None:
        super().__init__(master)
        self.title(f"Batch Details — {batch.batch_id}")
        p = get_theme_palette()
        self.configure(bg=p["bg_root"])
        self.geometry("620x520")
        self.minsize(540, 460)
        self.transient(master)
        enable_dark_titlebar(self, caption_hex=p["bg_header"])

        outer = ttk.Frame(self, padding=16)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text=batch.batch_id, style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            outer,
            text=f"Status: {batch.status}   •   Date: {batch.batch_date}   •   Selected Mode: {batch.selected_mode or 'Unknown'}",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 10))

        card = ttk.LabelFrame(outer, text=" Complete Batch Statistics ", padding=12)
        card.pack(fill="both", expand=True)
        card.columnconfigure(1, weight=1)

        rows = [
            ("Batch Started At:", batch.started_at or "Unknown"),
            ("Batch Finished At:", batch.finished_at or "--"),
            ("Total Wall-Clock Duration:", _fmt_hms(batch.wall_duration_sec)),
            ("Total Active Processing:", _fmt_hms(batch.active_duration_sec)),
            ("Total Paused Duration:", _fmt_hms(batch.paused_duration_sec)),
            (
                "Videos:",
                f"Selected: {batch.total_videos_selected}  |  Completed: {batch.videos_completed}  |  "
                f"Failed: {batch.failed_videos}  |  Skipped: {batch.skipped_videos}  |  Cancelled: {batch.cancelled_videos}",
            ),
            ("Total Frames Analysed:", f"{batch.total_frames_analyzed:,}"),
            ("Selected Mode:", batch.selected_mode or "Unknown"),
            ("Detected Modes:", batch.display_modes),
            (
                "Best Photos Exported:",
                f"Landscape: {batch.best_landscape_count:,}  |  Portrait: {batch.best_portrait_count:,}  |  Total Best: {batch.total_best_photos:,}",
            ),
            (
                "Alternative Photos Exported:",
                f"Landscape: {batch.alt_landscape_count:,}  |  Portrait: {batch.alt_portrait_count:,}  |  Total Alt: {batch.total_alt_photos:,}",
            ),
            ("Grand Total Exported:", f"{batch.total_photos_exported:,}"),
            ("Output Folder:", batch.output_folder or "Unknown"),
        ]

        for r_idx, (lbl, val) in enumerate(rows):
            ttk.Label(card, text=lbl, style="Dim.TLabel").grid(row=r_idx, column=0, sticky="nw", padx=(0, 12), pady=3)
            ttk.Label(card, text=val, style="Panel.TLabel", wraplength=390).grid(row=r_idx, column=1, sticky="w", pady=3)

        btns = ttk.Frame(outer, padding=(0, 10, 0, 0))
        btns.pack(fill="x")
        ttk.Button(btns, text="Close", style="Accent.TButton", command=self.destroy).pack(side="right")
        self.bind("<Escape>", lambda _e: self.destroy())
        self.grab_set()


class ProcessingHistoryWindow(tk.Toplevel):
    """Searchable and sortable Processing History & Batch History Dashboard."""

    COLUMNS = (
        ("filename", "Filename", 175, "w"),
        ("date", "Date", 130, "w"),
        ("mode", "Photography Mode", 145, "w"),
        ("status", "Status", 90, "center"),
        ("landscape", "Best L", 60, "e"),
        ("portrait", "Best P", 60, "e"),
        ("total", "Total Photos", 85, "e"),
        ("duration", "Processing Time", 95, "center"),
        ("output", "Output Location", 220, "w"),
    )

    BATCH_COLUMNS = (
        ("batch_id", "Batch ID", 180, "w"),
        ("date", "Date", 88, "center"),
        ("start_time", "Start Time", 82, "center"),
        ("end_time", "End Time", 82, "center"),
        ("active_dur", "Active Duration", 98, "center"),
        ("paused_dur", "Paused Duration", 98, "center"),
        ("videos", "Videos Processed", 105, "center"),
        ("modes", "Modes Used", 150, "w"),
        ("best_l", "Landscape Photos", 100, "e"),
        ("best_p", "Portrait Photos", 95, "e"),
        ("best_tot", "Total Best Photos", 105, "e"),
        ("status", "Final Status", 90, "center"),
    )

    def __init__(
        self,
        master: tk.Misc,
        history_store: ProcessingHistoryStore,
        on_process_again: Callable[[Path], None],
        initial_tab: str = "videos",
    ) -> None:
        super().__init__(master)
        self.title("FramePick AI — Processing & Batch History")
        p = get_theme_palette()
        self.configure(bg=p["bg_root"])
        self.geometry("1240x700")
        self.minsize(980, 540)
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        self._header_divider: Optional[tk.Frame] = None

        self._history = history_store
        self._on_process_again = on_process_again

        # Video History state
        self._search_var = tk.StringVar(value="")
        self._filter_var = tk.StringVar(value="All Videos")
        self._batch_filter_id: Optional[str] = None
        self._batch_filter_lbl_var = tk.StringVar(value="")
        self._summary_var = tk.StringVar(value="0 records")
        self._warning_var = tk.StringVar(value="")
        self._sort_col: str = "date"
        self._sort_desc: bool = True
        self._records_by_id: dict[str, HistoryRecord] = {}
        self._displayed_records: list[HistoryRecord] = []
        self._filter_buttons: dict[str, ttk.Button] = {}

        # Batch History state
        self._batch_search_var = tk.StringVar(value="")
        self._batch_status_var = tk.StringVar(value="All Batches")
        self._batch_summary_var = tk.StringVar(value="0 batches")
        self._batch_sort_col: str = "start_time"
        self._batch_sort_desc: bool = True
        self._batches_by_id: dict[str, BatchRecord] = {}
        self._displayed_batches: list[BatchRecord] = []
        self._batch_filter_buttons: dict[str, ttk.Button] = {}

        self._build_ui()
        if initial_tab == "batches":
            self._notebook.select(self._batch_tab)
        self.refresh()

    def apply_theme(self, palette: Optional[dict[str, str]] = None) -> None:
        p = palette or get_theme_palette()
        self.configure(bg=p["bg_root"])
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        if self._header_divider is not None:
            self._header_divider.configure(bg=p["border"])

    def _build_ui(self) -> None:
        p = get_theme_palette()
        hdr = ttk.Frame(self, style="Header.TFrame", padding=(16, 10, 16, 10))
        hdr.pack(fill="x")
        left_h = ttk.Frame(hdr, style="Header.TFrame")
        left_h.pack(side="left")
        ttk.Label(left_h, text="Processing & Batch History", style="HeaderTitle.TLabel").pack(anchor="w")
        ttk.Label(
            left_h,
            text="Local SQLite audit log  •  Search, filter, inspect batch details, or export CSV reports",
            style="HeaderSubtitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))
        self._header_divider = tk.Frame(self, bg=p["border"], height=1)
        self._header_divider.pack(fill="x")

        outer = ttk.Frame(self, padding=12)
        outer.pack(fill="both", expand=True)

        self._notebook = ttk.Notebook(outer)
        self._notebook.pack(fill="both", expand=True)

        self._video_tab = ttk.Frame(self._notebook, padding=10)
        self._batch_tab = ttk.Frame(self._notebook, padding=10)
        self._notebook.add(self._video_tab, text="  Video History  ")
        self._notebook.add(self._batch_tab, text="  Batch History  ")

        self._build_video_tab(self._video_tab)
        self._build_batch_tab(self._batch_tab)

        self.bind("<Escape>", lambda _e: self.destroy())

    # ------------------------------------------------------------------
    # Tab 1: Individual Video History
    # ------------------------------------------------------------------
    def _build_video_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(3, weight=1)

        top = ttk.Frame(parent)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(top, text="Video Processing History", style="Title.TLabel").pack(side="left")
        ttk.Label(top, textvariable=self._summary_var, style="Subtitle.TLabel").pack(side="left", padx=(12, 0), pady=(4, 0))

        search_frm = ttk.Frame(top)
        search_frm.pack(side="right")
        ttk.Label(search_frm, text="Search:", style="TLabel").pack(side="left", padx=(0, 6))
        ttk.Entry(search_frm, textvariable=self._search_var, width=30).pack(side="left", padx=(0, 6))
        self._search_var.trace_add("write", lambda *_args: self.refresh())
        ttk.Button(search_frm, text="Clear", command=lambda: self._search_var.set("")).pack(side="left", padx=(0, 6))
        ttk.Button(search_frm, text="Refresh", command=self.refresh).pack(side="left")

        flt_bar = ttk.Frame(parent, style="Panel.TFrame", padding=(8, 6))
        flt_bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Label(flt_bar, text="Filter:", style="Panel.TLabel").pack(side="left", padx=(0, 8))
        for name in FILTER_OPTIONS:
            btn = ttk.Button(
                flt_bar,
                text=name,
                style="Accent.TButton" if name == "All Videos" else "TButton",
                command=lambda n=name: self._set_filter(n),
            )
            btn.pack(side="left", padx=(0, 5))
            self._filter_buttons[name] = btn

        # Active Batch ID filter strip (shown when navigated from Batch History -> View Individual Videos)
        self._batch_filter_bar = ttk.Frame(parent, style="Panel.TFrame", padding=(8, 4))
        self._batch_filter_bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Label(self._batch_filter_bar, textvariable=self._batch_filter_lbl_var, style="Section.TLabel").pack(side="left")
        ttk.Button(
            self._batch_filter_bar,
            text="Clear Batch Filter",
            command=self._clear_batch_filter,
        ).pack(side="right")
        self._batch_filter_bar.grid_remove()

        col_ids = tuple(c[0] for c in self.COLUMNS)
        self._tree = ttk.Treeview(parent, columns=col_ids, show="headings", selectmode="browse")
        for col_id, title, width, anchor in self.COLUMNS:
            self._tree.heading(col_id, text=title, command=lambda c=col_id: self._sort_by(c))
            self._tree.column(col_id, width=width, anchor=anchor, minwidth=55)

        self._tree.grid(row=3, column=0, sticky="nsew")
        vsb = ttk.Scrollbar(parent, orient="vertical", command=self._tree.yview)
        vsb.grid(row=3, column=1, sticky="ns")
        hsb = ttk.Scrollbar(parent, orient="horizontal", command=self._tree.xview)
        hsb.grid(row=4, column=0, sticky="ew")
        self._tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self._tree.bind("<<TreeviewSelect>>", self._on_row_select)

        self._warn_label = tk.Label(
            parent,
            textvariable=self._warning_var,
            bg=BG_ROOT,
            fg=WARNING,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        )
        self._warn_label.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(6, 4))

        actions = ttk.Frame(parent, style="Panel.TFrame", padding=(8, 8))
        actions.grid(row=6, column=0, columnspan=2, sticky="ew")
        ttk.Button(actions, text="Open Output Folder", command=self._open_output_folder).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="Open Source Location", command=self._open_source_location).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="Process Again", style="Accent.TButton", command=self._process_again).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="Export History to CSV", command=self._export_csv).pack(side="right")

    # ------------------------------------------------------------------
    # Tab 2: Batch History
    # ------------------------------------------------------------------
    def _build_batch_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)

        top = ttk.Frame(parent)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(top, text="Batch Processing History", style="Title.TLabel").pack(side="left")
        ttk.Label(top, textvariable=self._batch_summary_var, style="Subtitle.TLabel").pack(side="left", padx=(12, 0), pady=(4, 0))

        search_frm = ttk.Frame(top)
        search_frm.pack(side="right")
        ttk.Label(search_frm, text="Search:", style="TLabel").pack(side="left", padx=(0, 6))
        ttk.Entry(search_frm, textvariable=self._batch_search_var, width=28).pack(side="left", padx=(0, 6))
        self._batch_search_var.trace_add("write", lambda *_args: self._refresh_batches())
        ttk.Button(search_frm, text="Clear", command=lambda: self._batch_search_var.set("")).pack(side="left", padx=(0, 6))
        ttk.Button(search_frm, text="Refresh", command=self.refresh).pack(side="left")

        bflt = ttk.Frame(parent, style="Panel.TFrame", padding=(8, 6))
        bflt.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(bflt, text="Status:", style="Panel.TLabel").pack(side="left", padx=(0, 8))
        for name in BATCH_FILTER_OPTIONS:
            btn = ttk.Button(
                bflt,
                text=name,
                style="Accent.TButton" if name == "All Batches" else "TButton",
                command=lambda n=name: self._set_batch_filter(n),
            )
            btn.pack(side="left", padx=(0, 5))
            self._batch_filter_buttons[name] = btn

        bcol_ids = tuple(c[0] for c in self.BATCH_COLUMNS)
        self._batch_tree = ttk.Treeview(parent, columns=bcol_ids, show="headings", selectmode="browse")
        for col_id, title, width, anchor in self.BATCH_COLUMNS:
            self._batch_tree.heading(col_id, text=title, command=lambda c=col_id: self._sort_batches_by(c))
            self._batch_tree.column(col_id, width=width, anchor=anchor, minwidth=60)

        self._batch_tree.grid(row=2, column=0, sticky="nsew")
        bvsb = ttk.Scrollbar(parent, orient="vertical", command=self._batch_tree.yview)
        bvsb.grid(row=2, column=1, sticky="ns")
        bhsb = ttk.Scrollbar(parent, orient="horizontal", command=self._batch_tree.xview)
        bhsb.grid(row=3, column=0, sticky="ew")
        self._batch_tree.configure(yscrollcommand=bvsb.set, xscrollcommand=bhsb.set)
        self._batch_tree.bind("<Double-1>", lambda _e: self._view_batch_details())

        bactions = ttk.Frame(parent, style="Panel.TFrame", padding=(8, 8))
        bactions.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Button(bactions, text="View Batch Details", style="Accent.TButton", command=self._view_batch_details).pack(side="left", padx=(0, 8))
        ttk.Button(bactions, text="View Individual Videos", command=self._view_batch_videos).pack(side="left", padx=(0, 8))
        ttk.Button(bactions, text="Open Output Folder", command=self._open_batch_output_folder).pack(side="left", padx=(0, 8))
        ttk.Button(bactions, text="Export Batch History to CSV", command=self._export_batch_csv).pack(side="right")

    # ------------------------------------------------------------------
    # Video History logic
    # ------------------------------------------------------------------
    def _set_filter(self, name: str) -> None:
        self._filter_var.set(name)
        for fname, btn in self._filter_buttons.items():
            btn.configure(style="Accent.TButton" if fname == name else "TButton")
        self._refresh_videos()

    def _clear_batch_filter(self) -> None:
        self._batch_filter_id = None
        self._batch_filter_bar.grid_remove()
        self._refresh_videos()

    def _sort_by(self, col_id: str) -> None:
        if self._sort_col == col_id:
            self._sort_desc = not self._sort_desc
        else:
            self._sort_col = col_id
            self._sort_desc = col_id in ("date", "landscape", "portrait", "total", "duration")
        self._refresh_videos()

    def _sort_key(self, rec: HistoryRecord) -> object:
        col = self._sort_col
        bl, bp = rec.effective_best_counts
        if col == "filename":
            return rec.filename.lower()
        if col == "date":
            return (rec.display_date, rec.id)
        if col == "mode":
            return rec.display_modes.lower()
        if col == "status":
            return rec.status.lower()
        if col == "landscape":
            return bl
        if col == "portrait":
            return bp
        if col == "total":
            return rec.total_photos
        if col == "duration":
            return rec.processing_duration_sec
        if col == "output":
            return rec.output_folder.lower()
        return rec.id

    def refresh(self) -> None:
        if not self.winfo_exists():
            return
        self._refresh_videos()
        self._refresh_batches()

    def _refresh_videos(self) -> None:
        if not self.winfo_exists():
            return
        for col_id, title, _w, _a in self.COLUMNS:
            suffix = (" ▼" if self._sort_desc else " ▲") if col_id == self._sort_col else ""
            self._tree.heading(col_id, text=title + suffix)

        all_count = len(self._history.list_records())
        records = self._history.list_records(
            status_filter=self._filter_var.get(),
            search_query=self._search_var.get(),
            batch_id=self._batch_filter_id,
        )
        records.sort(key=self._sort_key, reverse=self._sort_desc)
        self._displayed_records = records
        self._records_by_id = {str(r.id): r for r in records}

        selected = self._tree.selection()
        selected_id = selected[0] if selected else None

        self._tree.delete(*self._tree.get_children())
        for r in records:
            run_tag = f" (Run #{r.run_number})" if r.run_number > 1 else ""
            bl, bp = r.effective_best_counts
            self._tree.insert(
                "",
                "end",
                iid=str(r.id),
                values=(
                    f"{r.filename}{run_tag}",
                    r.display_date,
                    r.display_modes,
                    r.status,
                    f"{bl:,}",
                    f"{bp:,}",
                    f"{r.total_photos:,}",
                    _fmt_hms(r.processing_duration_sec),
                    r.output_folder,
                ),
            )

        if selected_id and selected_id in self._records_by_id:
            self._tree.selection_set(selected_id)
        self._on_row_select()

        best_tot = sum(r.total_best_photos for r in records)
        grand_tot = sum(r.total_photos for r in records)
        self._summary_var.set(
            f"Showing {len(records):,} of {all_count:,} record(s)   •   "
            f"Best Photos: {best_tot:,}   •   Grand Total (incl. Alt): {grand_tot:,}"
        )

    def _selected_record(self) -> Optional[HistoryRecord]:
        sel = self._tree.selection()
        if not sel:
            return None
        return self._records_by_id.get(sel[0])

    def _on_row_select(self, _event=None) -> None:
        rec = self._selected_record()
        if rec is None:
            self._warning_var.set("")
            return
        has_missing, missing_cnt, expected_cnt = rec.check_missing_exports()
        if has_missing:
            self._warning_var.set(
                f"Warning: {missing_cnt} of {expected_cnt} exported photograph(s) for '{rec.filename}' "
                f"are missing from disk."
            )
        elif rec.classification_uncertain:
            self._warning_var.set(
                f"Note: Classification uncertainty flagged for '{rec.filename}' (Batch: {rec.display_batch_id})."
            )
        elif rec.error_message:
            self._warning_var.set(f"Note: {rec.error_message}")
        else:
            bl, bp = rec.effective_best_counts
            al, ap = rec.effective_alt_counts
            self._warning_var.set(
                f"Batch: {rec.display_batch_id}  •  Best: {bl}L / {bp}P ({bl+bp})  •  "
                f"Alternatives: {al}L / {ap}P ({al+ap})  •  Confidence: {rec.classification_confidence or 'Manual'}"
            )

    def _open_output_folder(self) -> None:
        rec = self._selected_record()
        if rec is None:
            messagebox.showinfo("Open Output Folder", "Please select a history record first.", parent=self)
            return
        if not rec.output_folder:
            messagebox.showinfo("Open Output Folder", "No output folder recorded for this entry.", parent=self)
            return
        p = Path(rec.output_folder)
        if not p.exists():
            messagebox.showwarning("Output Folder Missing", f"The output folder no longer exists:\n{p}", parent=self)
            return
        has_missing, missing_cnt, expected_cnt = rec.check_missing_exports()
        if has_missing:
            messagebox.showwarning(
                "Missing Exported Photographs",
                f"{missing_cnt} of {expected_cnt} previously exported photograph(s) are missing.\nOpening folder:\n{p}",
                parent=self,
            )
        try:
            os.startfile(str(p))
        except Exception:
            webbrowser.open(p.as_uri())

    def _open_source_location(self) -> None:
        rec = self._selected_record()
        if rec is None:
            messagebox.showinfo("Open Source Location", "Please select a history record first.", parent=self)
            return
        src = Path(rec.source_path)
        if src.is_file():
            try:
                subprocess.Popen(["explorer", "/select,", str(src)])
                return
            except Exception:
                pass
        parent = src.parent
        if parent.is_dir():
            try:
                os.startfile(str(parent))
                return
            except Exception:
                webbrowser.open(parent.as_uri())
                return
        messagebox.showwarning(
            "Source File Not Found",
            f"The original source video or folder could not be found:\n{src}",
            parent=self,
        )

    def _process_again(self) -> None:
        rec = self._selected_record()
        if rec is None:
            messagebox.showinfo("Process Again", "Please select a history record first.", parent=self)
            return
        src = Path(rec.source_path)
        if not src.is_file():
            messagebox.showwarning(
                "Source Video Missing",
                f"Cannot reprocess because the original source video no longer exists:\n{src}",
                parent=self,
            )
            return
        self._on_process_again(src)
        messagebox.showinfo(
            "Queued for Reprocessing",
            f"'{src.name}' has been added to the processing queue.\n"
            f"Click 'Start Processing' in the main window to create a new processing run.",
            parent=self,
        )

    def _export_csv(self) -> None:
        if not self._displayed_records:
            messagebox.showinfo("Export History", "There are no history records to export.", parent=self)
            return
        dest = filedialog.asksaveasfilename(
            parent=self,
            title="Export Processing History to CSV",
            defaultextension=".csv",
            initialfile="framepick_processing_history.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not dest:
            return
        try:
            out = self._history.export_history_csv(dest, self._displayed_records)
            messagebox.showinfo("Export Complete", f"Exported {len(self._displayed_records):,} record(s) to:\n{out}", parent=self)
        except Exception as exc:
            messagebox.showerror("Export Failed", f"Could not export CSV:\n{exc}", parent=self)

    # ------------------------------------------------------------------
    # Batch History logic
    # ------------------------------------------------------------------
    def _set_batch_filter(self, name: str) -> None:
        self._batch_status_var.set(name)
        for fname, btn in self._batch_filter_buttons.items():
            btn.configure(style="Accent.TButton" if fname == name else "TButton")
        self._refresh_batches()

    def _sort_batches_by(self, col_id: str) -> None:
        if self._batch_sort_col == col_id:
            self._batch_sort_desc = not self._batch_sort_desc
        else:
            self._batch_sort_col = col_id
            self._batch_sort_desc = col_id in ("date", "start_time", "active_dur", "paused_dur", "best_l", "best_p", "best_tot")
        self._refresh_batches()

    def _batch_sort_key(self, b: BatchRecord) -> object:
        c = self._batch_sort_col
        if c == "batch_id":
            return b.batch_id.lower()
        if c == "date":
            return b.batch_date
        if c == "start_time":
            return b.started_at
        if c == "end_time":
            return b.finished_at or ""
        if c == "active_dur":
            return b.active_duration_sec
        if c == "paused_dur":
            return b.paused_duration_sec
        if c == "videos":
            return b.videos_completed
        if c == "modes":
            return b.display_modes.lower()
        if c == "best_l":
            return b.best_landscape_count
        if c == "best_p":
            return b.best_portrait_count
        if c == "best_tot":
            return b.total_best_photos
        if c == "status":
            return b.status.lower()
        return b.started_at

    def _refresh_batches(self) -> None:
        if not self.winfo_exists():
            return
        for col_id, title, _w, _a in self.BATCH_COLUMNS:
            suffix = (" ▼" if self._batch_sort_desc else " ▲") if col_id == self._batch_sort_col else ""
            self._batch_tree.heading(col_id, text=title + suffix)

        all_b = len(self._history.list_batch_records())
        batches = self._history.list_batch_records(
            status_filter=self._batch_status_var.get(),
            search_query=self._batch_search_var.get(),
        )
        batches.sort(key=self._batch_sort_key, reverse=self._batch_sort_desc)
        self._displayed_batches = batches
        self._batches_by_id = {b.batch_id: b for b in batches}

        self._batch_tree.delete(*self._batch_tree.get_children())
        for b in batches:
            self._batch_tree.insert(
                "",
                "end",
                iid=b.batch_id,
                values=(
                    b.batch_id,
                    b.batch_date,
                    _fmt_time_short(b.started_at),
                    _fmt_time_short(b.finished_at),
                    _fmt_hms(b.active_duration_sec),
                    _fmt_hms(b.paused_duration_sec),
                    f"{b.videos_completed} / {b.total_videos_selected}",
                    b.display_modes,
                    f"{b.best_landscape_count:,}",
                    f"{b.best_portrait_count:,}",
                    f"{b.total_best_photos:,}",
                    b.status,
                ),
            )

        total_best = sum(b.total_best_photos for b in batches)
        total_active = sum(b.active_duration_sec for b in batches)
        self._batch_summary_var.set(
            f"Showing {len(batches):,} of {all_b:,} batch(es)   •   "
            f"Total Best Photos: {total_best:,}   •   Cumulative Active Time: {_fmt_hms(total_active)}"
        )

    def _selected_batch(self) -> Optional[BatchRecord]:
        sel = self._batch_tree.selection()
        if not sel:
            return None
        return self._batches_by_id.get(sel[0])

    def _view_batch_details(self) -> None:
        batch = self._selected_batch()
        if batch is None:
            messagebox.showinfo("Batch Details", "Please select a batch record first.", parent=self)
            return
        _BatchDetailsDialog(self, batch)

    def _view_batch_videos(self) -> None:
        batch = self._selected_batch()
        if batch is None:
            messagebox.showinfo("View Individual Videos", "Please select a batch record first.", parent=self)
            return
        self._batch_filter_id = batch.batch_id
        self._batch_filter_lbl_var.set(f"Filtered to Batch: {batch.batch_id} ({batch.batch_date})")
        self._batch_filter_bar.grid()
        self._notebook.select(self._video_tab)
        self._refresh_videos()

    def _open_batch_output_folder(self) -> None:
        batch = self._selected_batch()
        if batch is None:
            messagebox.showinfo("Open Output Folder", "Please select a batch record first.", parent=self)
            return
        p = Path(batch.output_folder) if batch.output_folder else None
        if p is None or not p.exists():
            messagebox.showwarning("Output Folder Missing", f"The output folder does not exist:\n{batch.output_folder}", parent=self)
            return
        try:
            os.startfile(str(p))
        except Exception:
            webbrowser.open(p.as_uri())

    def _export_batch_csv(self) -> None:
        if not self._displayed_batches:
            messagebox.showinfo("Export Batch History", "There are no batch records to export.", parent=self)
            return
        dest = filedialog.asksaveasfilename(
            parent=self,
            title="Export Batch History to CSV",
            defaultextension=".csv",
            initialfile="framepick_batch_history.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not dest:
            return
        try:
            out = self._history.export_batch_history_csv(dest, self._displayed_batches)
            messagebox.showinfo("Export Complete", f"Exported {len(self._displayed_batches):,} batch record(s) to:\n{out}", parent=self)
        except Exception as exc:
            messagebox.showerror("Export Failed", f"Could not export Batch CSV:\n{exc}", parent=self)
