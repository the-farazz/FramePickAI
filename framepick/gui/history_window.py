"""Obsidian Studio Processing History view & compatible Toplevel wrapper.

Matches reference 04-Processing-History.png: Video History | Batch History segmented tabs,
searchable/filterable/sortable left list with thumbnails, and live inline right Details panel
with 3-photo preview strip and SplitExportBar (Best photos blue vs Alternatives lavender).
Preserves _BatchDetailsDialog and test-compatible attributes (_batch_tree, _displayed_batches,
_displayed_records, _sort_batches_by, _notebook, _batch_tab, _view_batch_videos, _clear_batch_filter).
"""

from __future__ import annotations

import os
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional

from PIL import ImageTk

from framepick.gui.icons import get_icon
from framepick.gui.theme import enable_dark_titlebar, get_theme_palette
from framepick.gui.widgets import (
    LazyThumbLoader,
    ScrollableFrame,
    SegmentedControl,
    SplitExportBar,
    StudioButton,
    StudioCard,
)
from framepick.history import (
    BATCH_STATUS_CANCELLED,
    BATCH_STATUS_COMPLETED_ERRORS,
    BATCH_STATUS_COMPLETED_OK,
    BATCH_STATUS_INTERRUPTED,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    BatchRecord,
    HistoryRecord,
    ProcessingHistoryStore,
)


def _fmt_hms(sec: float) -> str:
    if sec < 0:
        sec = 0.0
    total = int(round(sec))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _fmt_time_12h(ts: Optional[str]) -> str:
    if not ts:
        return "--"
    try:
        dt = datetime.strptime(ts[:19], "%Y-%m-%d %H:%M:%S")
        return dt.strftime("%I:%M %p")
    except Exception:
        parts = ts.split(" ")
        return parts[1][:5] if len(parts) == 2 else ts


def _fmt_date_short(date_str: str) -> str:
    try:
        dt = datetime.strptime(date_str[:10], "%Y-%m-%d")
        return dt.strftime("%d %b %Y")
    except Exception:
        return date_str


def _status_color(status: str, p: dict[str, str]) -> str:
    s = (status or "").lower()
    if "error" in s or "fail" in s:
        return p["danger"]
    if "interrupt" in s:
        return p["warning"]
    if "complete" in s:
        return p["success"]
    return p["fg_muted"]


def _status_short(status: str) -> str:
    if status == BATCH_STATUS_COMPLETED_ERRORS:
        return "With errors"
    if status == BATCH_STATUS_COMPLETED_OK:
        return "Completed"
    return status or "Unknown"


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
            ("Sleep / Drive Wait:", f"{_fmt_hms(batch.sleep_duration_sec)} / {_fmt_hms(batch.drive_wait_duration_sec)}"),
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


FILTER_OPTIONS = (
    "All statuses",
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_CANCELLED,
)


class HistoryView(tk.Frame):
    """Embedded Obsidian Studio Processing History matching reference 04-Processing-History.png."""

    def __init__(
        self,
        master: tk.Misc,
        history_store: ProcessingHistoryStore,
        on_process_again: Callable[[Path], None],
        initial_tab: str = "batches",
        embedded: bool = True,
        on_footer_update: Optional[Callable[[], None]] = None,
    ) -> None:
        p = get_theme_palette()
        super().__init__(master, bg=p["bg_root"], bd=0, highlightthickness=0)
        self._palette = p
        self._history = history_store
        self._on_process_again = on_process_again
        self._embedded = embedded
        self._on_footer_update = on_footer_update
        self._thumb_loader = LazyThumbLoader(self, max_entries=96)

        self._tab_var = tk.StringVar(value="batches" if initial_tab == "batches" else "videos")
        self._search_var = tk.StringVar(value="")
        self._status_var = tk.StringVar(value="All statuses")
        self._sort_var = tk.StringVar(value="Newest first")
        self._batch_filter_id: Optional[str] = None
        self._batch_sort_col = "date"
        self._batch_sort_desc = True

        self._displayed_batches: list[BatchRecord] = []
        self._displayed_records: list[HistoryRecord] = []
        self._batches_by_id: dict[str, BatchRecord] = {}
        self._records_by_id: dict[int, HistoryRecord] = {}
        self._selected_batch_id: Optional[str] = None
        self._selected_record_id: Optional[int] = None
        self._count_lbl_var = tk.StringVar(value="0 batches")
        self._detail_thumbs: list[ImageTk.PhotoImage] = []

        self._build_ui()

        # Hidden compatibility widgets for existing tests referencing _notebook / _batch_tab / _batch_tree
        self._notebook = ttk.Notebook(self)
        self._video_tab = ttk.Frame(self._notebook)
        self._batch_tab = ttk.Frame(self._notebook)
        self._notebook.add(self._video_tab, text="Videos")
        self._notebook.add(self._batch_tab, text="Batches")
        self._batch_tree = ttk.Treeview(self._batch_tab, columns=("batch_id",), show="headings")
        self._notebook.select(self._batch_tab if self._tab_var.get() == "batches" else self._video_tab)
        self._notebook.bind("<<NotebookTabChanged>>", self._on_compat_nb_change)

        self._search_var.trace_add("write", lambda *_: self.refresh_all())
        self.refresh_all()

    def _on_compat_nb_change(self, _e=None) -> None:
        try:
            sel = self._notebook.select()
            if sel == str(self._batch_tab):
                self._tab_var.set("batches")
            elif sel == str(self._video_tab):
                self._tab_var.set("videos")
            self.refresh_all()
        except Exception:
            pass

    def _build_ui(self) -> None:
        p = self._palette
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # ---- Top header row ----
        top = tk.Frame(self, bg=p["bg_root"])
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 10))
        top.columnconfigure(2, weight=1)
        self._top = top

        self._title_lbl = tk.Label(top, text="Processing History", bg=p["bg_root"], fg=p["fg_text"], font=("Segoe UI", 15, "bold"))
        self._title_lbl.grid(row=0, column=0, sticky="w", padx=(0, 16))

        self._tab_seg = SegmentedControl(
            top,
            [("Video History", "videos"), ("Batch History", "batches")],
            self._tab_var,
            command=lambda _v: self._on_tab_change(),
            padx=16,
            pady=6,
        )
        self._tab_seg.grid(row=0, column=1, sticky="w")

        self._refresh_btn = StudioButton(top, text="Refresh", variant="ghost", icon="refresh", icon_size=14, command=self.refresh_all)
        self._refresh_btn.grid(row=0, column=3, sticky="e", padx=(0, 8))
        self._export_btn = StudioButton(top, text="Export CSV", icon="download", icon_size=14, pady=6, padx=12, command=self._export_csv)
        self._export_btn.grid(row=0, column=4, sticky="e")

        # ---- Main 2-column split ----
        body = tk.Frame(self, bg=p["bg_root"])
        body.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 8))
        body.columnconfigure(0, weight=18, minsize=560)
        body.columnconfigure(1, weight=10, minsize=340)
        body.rowconfigure(0, weight=1)
        self._body = body

        # Left list card
        left = StudioCard(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(2, weight=1)
        self._left_card = left

        lbar = tk.Frame(left, bg=p["bg_panel"])
        lbar.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 8))
        lbar.columnconfigure(2, weight=1)
        self._lbar = lbar

        srch_wrap = tk.Frame(lbar, bg=p["bg_input"], highlightbackground=p["border"], highlightthickness=1)
        srch_wrap.grid(row=0, column=0, sticky="w", padx=(0, 10))
        self._srch_wrap = srch_wrap
        self._srch_icon = tk.Label(srch_wrap, bg=p["bg_input"], image=get_icon("search", 14, p["fg_muted"], master=self))
        self._srch_icon.pack(side="left", padx=(8, 4))
        self._search_entry = tk.Entry(srch_wrap, textvariable=self._search_var, bg=p["bg_input"], fg=p["fg_text"], insertbackground=p["fg_text"], relief="flat", width=26, font=("Segoe UI", 9))
        self._search_entry.pack(side="left", padx=(0, 8), pady=5)

        self._status_cb = ttk.Combobox(lbar, textvariable=self._status_var, values=list(FILTER_OPTIONS), state="readonly", width=18)
        self._status_cb.grid(row=0, column=1, sticky="w")
        self._status_cb.bind("<<ComboboxSelected>>", lambda _e: self.refresh_all())

        # Optional batch drill-down chip
        self._filter_chip = tk.Frame(lbar, bg=p["accent_soft"], highlightbackground=p["accent"], highlightthickness=1)
        self._filter_chip_lbl = tk.Label(self._filter_chip, text="", bg=p["accent_soft"], fg=p["accent_fg"], font=("Segoe UI", 8, "bold"), padx=6, pady=2)
        self._filter_chip_lbl.pack(side="left")
        clr_chip = tk.Label(self._filter_chip, text="✕", bg=p["accent_soft"], fg=p["accent_fg"], font=("Segoe UI", 8, "bold"), cursor="hand2", padx=4)
        clr_chip.pack(side="left")
        clr_chip.bind("<ButtonRelease-1>", lambda _e: self._clear_batch_filter())

        hdr = tk.Frame(left, bg=p["bg_tile"], highlightbackground=p["border"], highlightthickness=1)
        hdr.grid(row=1, column=0, sticky="ew", padx=1)
        self._hdr = hdr
        self._hdr_widgets: list[tk.Label] = []

        self._rows_scroll = ScrollableFrame(left, bg_key="bg_panel")
        self._rows_scroll.grid(row=2, column=0, sticky="nsew")

        lfoot = tk.Frame(left, bg=p["bg_panel"])
        lfoot.grid(row=3, column=0, sticky="ew", padx=14, pady=8)
        self._lfoot = lfoot
        self._count_lbl = tk.Label(lfoot, textvariable=self._count_lbl_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._count_lbl.pack(side="left")
        self._sort_cb = ttk.Combobox(lfoot, textvariable=self._sort_var, values=["Newest first", "Oldest first", "Most photos"], state="readonly", width=15)
        self._sort_cb.pack(side="right")
        self._sort_cb.bind("<<ComboboxSelected>>", lambda _e: self.refresh_all())

        # Right inline Details card
        right = StudioCard(body)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        self._right_card = right
        self._detail_scroll = ScrollableFrame(right, bg_key="bg_panel")
        self._detail_scroll.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)

        if not self._embedded:
            ft = tk.Frame(self, bg=p["bg_header"], highlightbackground=p["border"], highlightthickness=1)
            ft.grid(row=2, column=0, sticky="ew")
            self._local_ft = ft
            self.build_footer_buttons(ft)

    def build_footer_buttons(self, container: tk.Frame) -> None:
        btn_out = StudioButton(container, text="Open output folder", icon="folder", pady=7, padx=14, command=self._open_selected_output)
        btn_out.pack(side="left", padx=(0, 8))
        if self._tab_var.get() == "batches":
            btn_act = StudioButton(container, text="View individual videos", variant="primary", icon="play", icon_size=13, pady=7, padx=16, command=self._view_batch_videos)
            btn_act.pack(side="left")
        else:
            btn_act = StudioButton(container, text="Reprocess video", variant="primary", icon="refresh", icon_size=13, pady=7, padx=16, command=self._reprocess_selected_video)
            btn_act.pack(side="left")

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        pal = p or get_theme_palette()
        self._palette = pal
        self.configure(bg=pal["bg_root"])
        for frm in (self._top, self._body):
            frm.configure(bg=pal["bg_root"])
        self._title_lbl.configure(bg=pal["bg_root"], fg=pal["fg_text"])
        self._tab_seg.apply_theme(pal)
        self._refresh_btn.apply_theme(pal)
        self._export_btn.apply_theme(pal)
        for card in (self._left_card, self._right_card):
            card.apply_theme(pal)
        for frm in (self._lbar, self._lfoot):
            frm.configure(bg=pal["bg_panel"])
        self._srch_wrap.configure(bg=pal["bg_input"], highlightbackground=pal["border"])
        self._srch_icon.configure(bg=pal["bg_input"], image=get_icon("search", 14, pal["fg_muted"], master=self))
        self._search_entry.configure(bg=pal["bg_input"], fg=pal["fg_text"], insertbackground=pal["fg_text"])
        self._hdr.configure(bg=pal["bg_tile"], highlightbackground=pal["border"])
        self._count_lbl.configure(bg=pal["bg_panel"], fg=pal["fg_muted"])
        self._rows_scroll.apply_theme(pal)
        self._detail_scroll.apply_theme(pal)
        self.refresh_all()

    def _on_tab_change(self) -> None:
        self.refresh_all()
        if self._on_footer_update is not None:
            self._on_footer_update()

    def _sort_batches_by(self, col: str) -> None:
        if self._batch_sort_col == col:
            self._batch_sort_desc = not self._batch_sort_desc
        else:
            self._batch_sort_col = col
            self._batch_sort_desc = True
        self.refresh_all()

    def refresh_all(self) -> None:
        tab = self._tab_var.get()
        if tab == "batches":
            self._refresh_batches()
        else:
            self._refresh_videos()

    def _refresh_batches(self) -> None:
        p = self._palette
        self._filter_chip.grid_forget()
        all_b = self._history.list_batch_records(
            status_filter=self._status_var.get() if self._status_var.get() != "All statuses" else "",
            search_query=self._search_var.get().strip(),
        )
        sort_choice = self._sort_var.get()
        if sort_choice == "Oldest first":
            all_b.sort(key=lambda b: b.started_at or "", reverse=False)
        elif sort_choice == "Most photos":
            all_b.sort(key=lambda b: b.total_photos_exported, reverse=True)
        elif self._batch_sort_col == "modes":
            all_b.sort(key=lambda b: b.display_modes.lower(), reverse=self._batch_sort_desc)
        elif self._batch_sort_col == "best_tot":
            all_b.sort(key=lambda b: b.total_best_photos, reverse=self._batch_sort_desc)
        else:
            all_b.sort(key=lambda b: b.started_at or "", reverse=True)

        self._displayed_batches = all_b
        self._batches_by_id = {b.batch_id: b for b in all_b}
        self._count_lbl_var.set(f"{len(all_b)} batch{'es' if len(all_b) != 1 else ''}")

        # Keep hidden compat _batch_tree synced
        self._batch_tree.delete(*self._batch_tree.get_children())
        for b in all_b:
            self._batch_tree.insert("", "end", iid=b.batch_id, values=(b.batch_id,))

        if self._selected_batch_id not in self._batches_by_id:
            self._selected_batch_id = all_b[0].batch_id if all_b else None

        # Header
        for c in self._hdr.winfo_children():
            c.destroy()
        for ci, (txt, minw, cw, anc) in enumerate((("Batch / Date", 250, 0, "w"), ("Status", 118, 12, "w"), ("Videos", 70, 7, "center"), ("Photos", 68, 6, "center"), ("Elapsed", 82, 8, "center"))):
            self._hdr.columnconfigure(ci, weight=1 if ci == 0 else 0, minsize=minw)
            tk.Label(self._hdr, text=txt, bg=p["bg_tile"], fg=p["fg_muted"], font=("Segoe UI", 9, "bold"), anchor=anc, width=cw if cw else 0).grid(row=0, column=ci, sticky="ew", padx=5, pady=8)

        inner = self._rows_scroll.inner
        for c in inner.winfo_children():
            c.destroy()
        self._thumb_loader.cancel_pending()

        if not all_b:
            tk.Label(inner, text="No processing batches found.", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 10), pady=40).pack()
            self._render_batch_details(None)
            return

        for b in all_b:
            is_sel = b.batch_id == self._selected_batch_id
            bg = p["bg_selected"] if is_sel else p["bg_panel"]
            rf = tk.Frame(inner, bg=bg, cursor="hand2")
            rf.pack(fill="x")
            for ci, minw in ((0, 250), (1, 118), (2, 70), (3, 68), (4, 82)):
                rf.columnconfigure(ci, weight=1 if ci == 0 else 0, minsize=minw)

            c0 = tk.Frame(rf, bg=bg)
            c0.grid(row=0, column=0, sticky="w", padx=8, pady=8)
            tl = tk.Label(c0, bg=bg, bd=0)
            tl.pack(side="left", padx=(0, 8))
            self._load_batch_thumb_into(b.batch_id, tl, 64, 38)
            meta = tk.Frame(c0, bg=bg)
            meta.pack(side="left")
            tk.Label(meta, text=_fmt_time_12h(b.started_at), bg=bg, fg=p["fg_text"], font=("Segoe UI", 9, "bold"), anchor="w").pack(anchor="w")
            tk.Label(meta, text=_fmt_date_short(b.batch_date), bg=bg, fg=p["fg_muted"], font=("Segoe UI", 8), anchor="w").pack(anchor="w")

            scol = _status_color(b.status, p)
            tk.Label(rf, text=f"●  {_status_short(b.status)}", bg=bg, fg=scol, font=("Segoe UI", 9, "bold"), anchor="w", width=12).grid(row=0, column=1, sticky="w", padx=5)
            tk.Label(rf, text=f"{b.videos_completed} / {b.total_videos_selected}", bg=bg, fg=p["fg_text"], font=("Segoe UI", 9), width=7).grid(row=0, column=2, padx=5)
            tk.Label(rf, text=f"{b.total_photos_exported:,}", bg=bg, fg=p["fg_text"], font=("Segoe UI", 9), width=6).grid(row=0, column=3, padx=5)
            tk.Label(rf, text=_fmt_hms(b.active_duration_sec), bg=bg, fg=p["fg_muted"], font=("Segoe UI", 9), width=8).grid(row=0, column=4, padx=5)

            def _bind_sel(w: tk.Widget, bid=b.batch_id) -> None:
                w.bind("<ButtonRelease-1>", lambda _e: self._select_batch(bid))

            for w in (rf, c0, meta):
                _bind_sel(w)
            for child in rf.winfo_children():
                _bind_sel(child)
            tk.Frame(inner, height=1, bg=p["border"]).pack(fill="x", padx=10)

        self._render_batch_details(self._batches_by_id.get(self._selected_batch_id or ""))

    def _load_batch_thumb_into(self, batch_id: str, lbl: tk.Label, w: int, h: int) -> None:
        recs = self._history.list_records(batch_id=batch_id)
        img_path: Optional[Path] = None
        for r in recs:
            for fp in r.exported_files:
                pp = Path(fp)
                if pp.is_file():
                    img_path = pp
                    break
            if img_path:
                break

        def _apply(ph: ImageTk.PhotoImage, target=lbl) -> None:
            try:
                if target.winfo_exists():
                    target.configure(image=ph)
                    target._img_ref = ph  # type: ignore[attr-defined]
            except Exception:
                pass

        if img_path is not None:
            ph = self._thumb_loader.request(img_path, w, h, _apply, is_video=False, radius=5)
            lbl.configure(image=ph)
        else:
            lbl.configure(image=self._thumb_loader.placeholder(w, h))

    def _select_batch(self, batch_id: str) -> None:
        self._selected_batch_id = batch_id
        self._batch_tree.selection_set(batch_id)
        self._refresh_batches()

    def _render_batch_details(self, batch: Optional[BatchRecord]) -> None:
        p = self._palette
        inner = self._detail_scroll.inner
        for c in inner.winfo_children():
            c.destroy()
        self._detail_thumbs.clear()
        wrap = tk.Frame(inner, bg=p["bg_panel"])
        wrap.pack(fill="both", expand=True, padx=16, pady=14)
        if batch is None:
            tk.Label(wrap, text="Select a batch to view details.", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 10)).pack(pady=30)
            return

        hdr = tk.Frame(wrap, bg=p["bg_panel"])
        hdr.pack(fill="x")
        tk.Label(hdr, text="Batch details", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 12, "bold")).pack(side="left")
        scol = _status_color(batch.status, p)
        tk.Label(hdr, text=f"✓  {batch.status}" if "complete" in batch.status.lower() and "error" not in batch.status.lower() else f"●  {batch.status}", bg=p["bg_panel"], fg=scol, font=("Segoe UI", 9, "bold")).pack(side="right")
        tk.Label(wrap, text=batch.batch_id, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 10))

        # 3-photo preview strip
        strip = tk.Frame(wrap, bg=p["bg_panel"])
        strip.pack(fill="x", pady=(0, 12))
        recs = self._history.list_records(batch_id=batch.batch_id)
        previews: list[Path] = []
        for r in recs:
            for fp in r.exported_files:
                pp = Path(fp)
                if pp.is_file():
                    previews.append(pp)
                    if len(previews) >= 3:
                        break
            if len(previews) >= 3:
                break
        for i in range(3):
            tl = tk.Label(strip, bg=p["bg_tile"], bd=0)
            tl.pack(side="left", padx=(0, 6 if i < 2 else 0))
            if i < len(previews):
                def _apply(ph: ImageTk.PhotoImage, target=tl) -> None:
                    try:
                        if target.winfo_exists():
                            target.configure(image=ph)
                            target._img_ref = ph  # type: ignore[attr-defined]
                    except Exception:
                        pass
                ph = self._thumb_loader.request(previews[i], 106, 62, _apply, is_video=False, radius=5)
                tl.configure(image=ph)
                self._detail_thumbs.append(ph)
            else:
                ph = self._thumb_loader.placeholder(106, 62)
                tl.configure(image=ph)
                self._detail_thumbs.append(ph)

        kv = tk.Frame(wrap, bg=p["bg_panel"])
        kv.pack(fill="x", pady=(0, 10))
        kv.columnconfigure(1, weight=1)
        stats = [
            ("Mode", batch.display_modes),
            ("Videos completed", f"{batch.videos_completed} of {batch.total_videos_selected}"),
            ("Frames analyzed", f"{batch.total_frames_analyzed:,}"),
            ("Active time", _fmt_hms(batch.active_duration_sec)),
        ]
        if batch.paused_duration_sec > 0 or batch.sleep_duration_sec > 0 or batch.drive_wait_duration_sec > 0:
            stats.append(("Paused / Sleep / Drive", f"{_fmt_hms(batch.paused_duration_sec)} / {_fmt_hms(batch.sleep_duration_sec)} / {_fmt_hms(batch.drive_wait_duration_sec)}"))
        for idx, (k, v) in enumerate(stats):
            tk.Label(kv, text=k, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9), anchor="w").grid(row=idx, column=0, sticky="w", pady=3, padx=(0, 8))
            tk.Label(kv, text=v, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 9), anchor="e", wraplength=240, justify="right").grid(row=idx, column=1, sticky="e", pady=3)

        tk.Frame(wrap, height=1, bg=p["border"]).pack(fill="x", pady=10)

        ex_hdr = tk.Frame(wrap, bg=p["bg_panel"])
        ex_hdr.pack(fill="x", pady=(0, 6))
        tk.Label(ex_hdr, text="Photo exports", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 11, "bold")).pack(side="left")
        tk.Label(ex_hdr, text=f"{batch.total_photos_exported:,} total", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 10, "bold")).pack(side="right")

        bar = SplitExportBar(wrap, height=12)
        bar.pack(fill="x", pady=(0, 10))
        bar.set_counts(batch.total_best_photos, batch.total_alt_photos)

        br = tk.Frame(wrap, bg=p["bg_panel"])
        br.pack(fill="x", pady=2)
        tk.Label(br, text="●  Best photos", bg=p["bg_panel"], fg=p["accent_bright"], font=("Segoe UI", 9, "bold")).pack(side="left")
        tk.Label(br, text=str(batch.total_best_photos), bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 10, "bold")).pack(side="right")
        tk.Label(wrap, text=f"{batch.best_landscape_count} landscape · {batch.best_portrait_count} portrait", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 8)).pack(anchor="w", padx=(16, 0), pady=(0, 6))

        ar = tk.Frame(wrap, bg=p["bg_panel"])
        ar.pack(fill="x", pady=2)
        tk.Label(ar, text="●  Alternatives", bg=p["bg_panel"], fg=p["lavender"], font=("Segoe UI", 9, "bold")).pack(side="left")
        tk.Label(ar, text=str(batch.total_alt_photos), bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 10, "bold")).pack(side="right")

    def _refresh_videos(self) -> None:
        p = self._palette
        if self._batch_filter_id:
            self._filter_chip_lbl.configure(text=f"Batch: {self._batch_filter_id}")
            self._filter_chip.grid(row=0, column=3, sticky="e")
        else:
            self._filter_chip.grid_forget()

        recs = self._history.list_records(
            status_filter=self._status_var.get() if self._status_var.get() != "All statuses" else "",
            search_query=self._search_var.get().strip(),
            batch_id=self._batch_filter_id or "",
        )
        sort_choice = self._sort_var.get()
        if sort_choice == "Oldest first":
            recs.sort(key=lambda r: r.display_date, reverse=False)
        elif sort_choice == "Most photos":
            recs.sort(key=lambda r: r.total_photos, reverse=True)
        else:
            recs.sort(key=lambda r: r.display_date, reverse=True)

        self._displayed_records = recs
        self._records_by_id = {r.id: r for r in recs}
        self._count_lbl_var.set(f"{len(recs)} video record{'s' if len(recs) != 1 else ''}")

        if self._selected_record_id not in self._records_by_id:
            self._selected_record_id = recs[0].id if recs else None

        for c in self._hdr.winfo_children():
            c.destroy()
        for ci, (txt, minw, cw, anc) in enumerate((("Video / Date", 200, 0, "w"), ("Status", 125, 13, "w"), ("Mode", 110, 12, "w"), ("Best", 56, 5, "center"), ("Alt", 50, 4, "center"))):
            self._hdr.columnconfigure(ci, weight=1 if ci == 0 else 0, minsize=minw)
            tk.Label(self._hdr, text=txt, bg=p["bg_tile"], fg=p["fg_muted"], font=("Segoe UI", 9, "bold"), anchor=anc, width=cw if cw else 0).grid(row=0, column=ci, sticky="ew", padx=6, pady=8)

        inner = self._rows_scroll.inner
        for c in inner.winfo_children():
            c.destroy()

        if not recs:
            tk.Label(inner, text="No video records found.", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 10), pady=40).pack()
            self._render_video_details(None)
            return

        for r in recs[:150]:
            is_sel = r.id == self._selected_record_id
            bg = p["bg_selected"] if is_sel else p["bg_panel"]
            rf = tk.Frame(inner, bg=bg, cursor="hand2")
            rf.pack(fill="x")
            for ci, minw in ((0, 200), (1, 125), (2, 110), (3, 56), (4, 50)):
                rf.columnconfigure(ci, weight=1 if ci == 0 else 0, minsize=minw)

            c0 = tk.Frame(rf, bg=bg)
            c0.grid(row=0, column=0, sticky="w", padx=10, pady=8)
            tk.Label(c0, text=r.filename, bg=bg, fg=p["fg_text"], font=("Segoe UI", 9, "bold"), anchor="w").pack(anchor="w")
            tk.Label(c0, text=r.display_date[:19], bg=bg, fg=p["fg_muted"], font=("Segoe UI", 8), anchor="w").pack(anchor="w")
            m_txt = r.display_modes or "—"
            if m_txt.startswith("Auto Detect"):
                m_txt = "Auto Detect"
            tk.Label(rf, text=f"●  {r.status}", bg=bg, fg=_status_color(r.status, p), font=("Segoe UI", 9, "bold"), anchor="w", width=13).grid(row=0, column=1, sticky="w", padx=6)
            tk.Label(rf, text=m_txt, bg=bg, fg=p["fg_muted"], font=("Segoe UI", 8), anchor="w", width=12).grid(row=0, column=2, sticky="w", padx=6)
            tk.Label(rf, text=str(r.total_best_photos), bg=bg, fg=p["fg_text"], font=("Segoe UI", 9), width=5).grid(row=0, column=3, padx=6)
            tk.Label(rf, text=str(r.total_alt_photos), bg=bg, fg=p["fg_muted"], font=("Segoe UI", 9), width=4).grid(row=0, column=4, padx=6)

            for w in (rf, c0):
                w.bind("<ButtonRelease-1>", lambda _e, rid=r.id: self._select_video(rid))
            for child in rf.winfo_children():
                child.bind("<ButtonRelease-1>", lambda _e, rid=r.id: self._select_video(rid))
            tk.Frame(inner, height=1, bg=p["border"]).pack(fill="x", padx=10)

        self._render_video_details(self._records_by_id.get(self._selected_record_id or -1))

    def _select_video(self, rec_id: int) -> None:
        self._selected_record_id = rec_id
        self._refresh_videos()

    def _render_video_details(self, rec: Optional[HistoryRecord]) -> None:
        p = self._palette
        inner = self._detail_scroll.inner
        for c in inner.winfo_children():
            c.destroy()
        wrap = tk.Frame(inner, bg=p["bg_panel"])
        wrap.pack(fill="both", expand=True, padx=16, pady=14)
        if rec is None:
            tk.Label(wrap, text="Select a video record to view details.", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 10)).pack(pady=30)
            return

        tk.Label(wrap, text="Video details", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 12, "bold")).pack(anchor="w")
        tk.Label(wrap, text=rec.filename, bg=p["bg_panel"], fg=p["accent_fg"], font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(2, 10))
        rows = [
            ("Status", rec.status),
            ("Mode", rec.display_modes),
            ("Batch ID", rec.display_batch_id),
            ("Date", rec.display_date),
            ("Processing time", _fmt_hms(rec.processing_duration_sec)),
            ("Best L / P", f"{rec.effective_best_counts[0]} / {rec.effective_best_counts[1]}"),
            ("Alt L / P", f"{rec.effective_alt_counts[0]} / {rec.effective_alt_counts[1]}"),
            ("Source path", rec.source_path),
            ("Output folder", rec.output_folder or "—"),
        ]
        if rec.error_message:
            rows.append(("Error", rec.error_message))
        for k, v in rows:
            tk.Label(wrap, text=k, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 8)).pack(anchor="w", pady=(4, 0))
            tk.Label(wrap, text=v, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 9), wraplength=340, justify="left").pack(anchor="w")

        StudioButton(wrap, text="Open source folder", icon="folder", icon_size=13, pady=5, command=lambda: self._open_dir(Path(rec.source_path).parent)).pack(anchor="w", pady=(12, 0))

    def _view_batch_videos(self) -> None:
        sel = self._batch_tree.selection()
        bid = sel[0] if sel else self._selected_batch_id
        if not bid:
            return
        self._batch_filter_id = bid
        self._tab_var.set("videos")
        self._notebook.select(self._video_tab)
        self.refresh_all()
        if self._on_footer_update is not None:
            self._on_footer_update()

    def _clear_batch_filter(self) -> None:
        self._batch_filter_id = None
        self.refresh_all()

    def _open_selected_output(self) -> None:
        out_str = ""
        if self._tab_var.get() == "batches" and self._selected_batch_id in self._batches_by_id:
            out_str = self._batches_by_id[self._selected_batch_id].output_folder
        elif self._selected_record_id in self._records_by_id:
            out_str = self._records_by_id[self._selected_record_id].output_folder
        if out_str:
            self._open_dir(Path(out_str))

    def _open_dir(self, path: Path) -> None:
        if not path.exists():
            messagebox.showwarning("Missing Folder", f"Folder does not exist:\n{path}", parent=self.winfo_toplevel())
            return
        try:
            os.startfile(str(path))
        except Exception:
            webbrowser.open(path.as_uri())

    def _reprocess_selected_video(self) -> None:
        rec = self._records_by_id.get(self._selected_record_id or -1)
        if rec is None:
            return
        p = Path(rec.source_path)
        if not p.is_file():
            messagebox.showwarning("Source Missing", f"Source video not found:\n{p}", parent=self.winfo_toplevel())
            return
        self._on_process_again(p)

    def _export_csv(self) -> None:
        if self._tab_var.get() == "batches":
            dest = filedialog.asksaveasfilename(parent=self.winfo_toplevel(), defaultextension=".csv", initialfile="batch_history.csv", filetypes=[("CSV files", "*.csv")])
            if dest:
                self._history.export_batch_history_csv(Path(dest))
                messagebox.showinfo("Exported", f"Saved to {dest}", parent=self.winfo_toplevel())
        else:
            dest = filedialog.asksaveasfilename(parent=self.winfo_toplevel(), defaultextension=".csv", initialfile="processing_history.csv", filetypes=[("CSV files", "*.csv")])
            if dest:
                self._history.export_csv(Path(dest))
                messagebox.showinfo("Exported", f"Saved to {dest}", parent=self.winfo_toplevel())

    def shutdown(self) -> None:
        self._thumb_loader.close()


class ProcessingHistoryWindow(tk.Toplevel):
    """Backward-compatible Toplevel wrapper embedding HistoryView."""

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
        self.geometry("1260x720")
        self.minsize(980, 560)
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        self._view = HistoryView(self, history_store, on_process_again, initial_tab=initial_tab, embedded=False)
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
