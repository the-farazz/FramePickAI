"""Dark-themed duplicate video detection dialogs for FramePick AI.

Provides:
- SingleDuplicateDialog ("Video Already Processed") with Skip Video (Default),
  Process Again, and View Output.
- BulkDuplicateSummaryDialog for multi-video / folder imports with Skip All Processed
  (Default), Reprocess All, and Review Duplicates.
- ReviewDuplicatesDialog for per-video review & decision on duplicate videos.
"""

from __future__ import annotations

import os
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Optional

from framepick.gui.theme import (
    BG_INPUT,
    BG_PANEL,
    BG_ROOT,
    BORDER,
    FG_MUTED,
    FG_TEXT,
    WARNING,
    enable_dark_titlebar,
    get_theme_palette,
)
from framepick.history import BatchDuplicateAnalysis, DuplicateCheckItem


def _fmt_duration(sec: float) -> str:
    total = max(0, int(sec))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _fmt_size_mb(size_bytes: int) -> str:
    if size_bytes <= 0:
        return "Unknown"
    return f"{size_bytes / (1024.0 * 1024.0):.1f} MB"


def _open_folder_safe(master: tk.Misc, folder_str: str) -> None:
    if not folder_str:
        messagebox.showinfo("Output Folder", "No output folder recorded for this run.", parent=master)
        return
    p = Path(folder_str)
    if not p.exists():
        messagebox.showwarning(
            "Output Folder Missing",
            f"The previously recorded output folder no longer exists:\n{p}",
            parent=master,
        )
        return
    try:
        os.startfile(str(p))
    except Exception:
        webbrowser.open(p.as_uri())


class SingleDuplicateDialog(tk.Toplevel):
    """Modal dialog shown when a single selected video was already processed."""

    def __init__(self, master: tk.Misc, item: DuplicateCheckItem) -> None:
        super().__init__(master)
        self.title("Video Already Processed")
        p = get_theme_palette()
        self.configure(bg=p["bg_root"])
        self.geometry("620x420")
        self.minsize(560, 380)
        self.transient(master)
        enable_dark_titlebar(self, caption_hex=p["bg_header"])

        self.item = item
        self.decision: str = "skip"  # "skip" (default) | "process_again"

        rec = item.matched_record
        outer = ttk.Frame(self, padding=16)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="Video Already Processed", style="Title.TLabel").pack(anchor="w")

        sub_text = (
            f"Matched existing completed video by content fingerprint"
            + (f" (renamed from '{rec.filename}')" if (rec and item.is_renamed_match) else "")
            + "."
        )
        ttk.Label(outer, text=sub_text, style="Subtitle.TLabel").pack(anchor="w", pady=(2, 10))

        # Warning banner if previously exported photographs are missing
        if item.missing_exports:
            warn_frm = tk.Frame(outer, bg="#3b2608", highlightbackground=WARNING, highlightthickness=1, padx=10, pady=8)
            warn_frm.pack(fill="x", pady=(0, 10))
            warn_msg = (
                f"Warning: {item.missing_exports_count} of {item.expected_exports_count} previously "
                f"exported photograph(s) are missing from the output folder. You may want to Process Again."
            )
            tk.Label(
                warn_frm,
                text=warn_msg,
                bg="#3b2608",
                fg="#fde68a",
                font=("Segoe UI", 9, "bold"),
                wraplength=560,
                justify="left",
            ).pack(anchor="w")

        # Details card
        card = ttk.LabelFrame(outer, text=" Previous Processing Details ", padding=12)
        card.pack(fill="both", expand=True)
        card.columnconfigure(1, weight=1)

        rows: list[tuple[str, str]] = [
            ("Selected File:", f"{item.video_path.name}  ({_fmt_size_mb(item.file_size)})"),
        ]
        if rec is not None:
            if item.is_renamed_match:
                rows.append(("Previously Named:", rec.filename))
            rows.extend(
                [
                    ("Processed On:", rec.display_date or "--"),
                    ("Photography Mode:", rec.photography_mode or "--"),
                    (
                        "Photos Exported:",
                        f"Landscape: {rec.landscape_count}   |   Portrait: {rec.portrait_count}   |   Total: {rec.total_photos}",
                    ),
                    ("Processing Time:", _fmt_duration(rec.processing_duration_sec)),
                    ("Output Folder:", rec.output_folder or "--"),
                ]
            )

        for r_idx, (label, value) in enumerate(rows):
            ttk.Label(card, text=label, style="Dim.TLabel").grid(row=r_idx, column=0, sticky="nw", padx=(0, 12), pady=3)
            ttk.Label(card, text=value, style="Panel.TLabel", wraplength=420).grid(row=r_idx, column=1, sticky="w", pady=3)

        # Action buttons — Skip Video is the default
        btns = ttk.Frame(outer, padding=(0, 12, 0, 0))
        btns.pack(fill="x")

        skip_btn = ttk.Button(btns, text="Skip Video", style="Accent.TButton", command=self._choose_skip)
        skip_btn.pack(side="left", padx=(0, 8))
        ttk.Button(btns, text="Process Again", command=self._choose_reprocess).pack(side="left", padx=(0, 8))
        ttk.Button(
            btns,
            text="View Output",
            command=lambda: _open_folder_safe(self, rec.output_folder if rec else ""),
        ).pack(side="right")

        self.bind("<Return>", lambda _e: self._choose_skip())
        self.bind("<Escape>", lambda _e: self._choose_skip())
        self.protocol("WM_DELETE_WINDOW", self._choose_skip)
        skip_btn.focus_set()
        self.grab_set()

    def _choose_skip(self) -> None:
        self.decision = "skip"
        self.destroy()

    def _choose_reprocess(self) -> None:
        self.decision = "process_again"
        self.destroy()


class ReviewDuplicatesDialog(tk.Toplevel):
    """Per-video review list allowing the user to Skip or Process Again each duplicate."""

    def __init__(self, master: tk.Misc, duplicates: list[DuplicateCheckItem]) -> None:
        super().__init__(master)
        self.title("Review Duplicate Videos")
        self.configure(bg=get_theme_palette()["bg_root"])
        self.geometry("920x500")
        self.minsize(780, 420)
        self.transient(master)
        enable_dark_titlebar(self)

        self._duplicates = list(duplicates)
        # Default action for every duplicate is "Skip"
        self._actions: dict[int, str] = {i: "Skip" for i in range(len(self._duplicates))}
        self.confirmed: bool = False

        outer = ttk.Frame(self, padding=14)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(1, weight=1)

        ttk.Label(
            outer,
            text="Review Duplicate Videos — Double-click a row or use the buttons below to toggle Skip / Process Again.",
            style="Subtitle.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 8))

        cols = ("action", "filename", "match", "date", "mode", "photos", "warning", "output")
        self._tree = ttk.Treeview(outer, columns=cols, show="headings", selectmode="extended")
        headings = {
            "action": ("Action", 105),
            "filename": ("Selected Video", 180),
            "match": ("Match Type", 130),
            "date": ("Processed Date", 130),
            "mode": ("Mode", 90),
            "photos": ("L / P Photos", 85),
            "warning": ("Exports Check", 125),
            "output": ("Output Folder", 180),
        }
        for c, (text, w) in headings.items():
            self._tree.heading(c, text=text)
            self._tree.column(c, width=w, anchor="w")

        self._tree.grid(row=1, column=0, sticky="nsew")
        vsb = ttk.Scrollbar(outer, orient="vertical", command=self._tree.yview)
        vsb.grid(row=1, column=1, sticky="ns")
        hsb = ttk.Scrollbar(outer, orient="horizontal", command=self._tree.xview)
        hsb.grid(row=2, column=0, sticky="ew")
        self._tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self._tree.bind("<Double-1>", self._toggle_selected)

        self._populate()

        bar = ttk.Frame(outer, padding=(0, 10, 0, 0))
        bar.grid(row=3, column=0, columnspan=2, sticky="ew")

        ttk.Button(bar, text="Mark Skip", command=lambda: self._set_selected("Skip")).pack(side="left", padx=(0, 6))
        ttk.Button(bar, text="Mark Process Again", command=lambda: self._set_selected("Process Again")).pack(side="left", padx=(0, 6))
        ttk.Button(bar, text="View Output", command=self._view_selected_output).pack(side="left", padx=(0, 6))

        ttk.Button(bar, text="Apply Selection", style="Accent.TButton", command=self._apply).pack(side="right")
        ttk.Button(bar, text="Cancel", command=self.destroy).pack(side="right", padx=(0, 8))

        self.bind("<Escape>", lambda _e: self.destroy())
        self.grab_set()

    def _populate(self) -> None:
        self._tree.delete(*self._tree.get_children())
        for idx, item in enumerate(self._duplicates):
            rec = item.matched_record
            match_txt = f"Renamed ({rec.filename})" if (rec and item.is_renamed_match) else "Exact Content"
            date_txt = rec.display_date if rec else "--"
            mode_txt = rec.photography_mode if rec else "--"
            photos_txt = f"{rec.landscape_count} L / {rec.portrait_count} P" if rec else "--"
            warn_txt = (
                f"MISSING {item.missing_exports_count}/{item.expected_exports_count}"
                if item.missing_exports
                else "OK"
            )
            out_txt = rec.output_folder if rec else "--"
            self._tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(
                    self._actions[idx],
                    item.video_path.name,
                    match_txt,
                    date_txt,
                    mode_txt,
                    photos_txt,
                    warn_txt,
                    out_txt,
                ),
            )

    def _toggle_selected(self, _event=None) -> None:
        for iid in self._tree.selection():
            idx = int(iid)
            self._actions[idx] = "Process Again" if self._actions[idx] == "Skip" else "Skip"
        self._populate()

    def _set_selected(self, action: str) -> None:
        sel = self._tree.selection()
        if not sel:
            return
        for iid in sel:
            self._actions[int(iid)] = action
        self._populate()

    def _view_selected_output(self) -> None:
        sel = self._tree.selection()
        if not sel:
            return
        item = self._duplicates[int(sel[0])]
        rec = item.matched_record
        _open_folder_safe(self, rec.output_folder if rec else "")

    def _apply(self) -> None:
        self.confirmed = True
        self.destroy()

    def selected_for_reprocess(self) -> list[Path]:
        return [
            self._duplicates[idx].video_path
            for idx, action in self._actions.items()
            if action == "Process Again"
        ]


class BulkDuplicateSummaryDialog(tk.Toplevel):
    """Summary dialog shown on folder / multi-video imports when duplicates are detected."""

    def __init__(self, master: tk.Misc, analysis: BatchDuplicateAnalysis) -> None:
        super().__init__(master)
        self.title("Duplicate Videos Detected — Import Summary")
        self.configure(bg=get_theme_palette()["bg_root"])
        self.geometry("580x390")
        self.minsize(520, 350)
        self.transient(master)
        enable_dark_titlebar(self)

        self.analysis = analysis
        # Paths chosen by the user to be added to the queue
        self.videos_to_add: list[Path] = []
        self.decision: str = "skip_processed"  # "skip_processed" | "reprocess_all" | "reviewed"

        outer = ttk.Frame(self, padding=16)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="Duplicate Video Detection Summary", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            outer,
            text="Already processed videos were matched using file size and fast content fingerprint (including renamed files).",
            style="Subtitle.TLabel",
            wraplength=540,
        ).pack(anchor="w", pady=(2, 10))

        # Missing exports warning if any already-processed videos lost their exported photos
        missing_items = analysis.missing_export_duplicates
        if missing_items:
            warn_frm = tk.Frame(outer, bg="#3b2608", highlightbackground=WARNING, highlightthickness=1, padx=10, pady=8)
            warn_frm.pack(fill="x", pady=(0, 10))
            tk.Label(
                warn_frm,
                text=(
                    f"Warning: {len(missing_items)} already-processed video(s) have missing exported "
                    f"photographs on disk. Click 'Review Duplicates' to inspect or reprocess them."
                ),
                bg="#3b2608",
                fg="#fde68a",
                font=("Segoe UI", 9, "bold"),
                wraplength=530,
                justify="left",
            ).pack(anchor="w")

        # 4 required summary metrics
        card = ttk.LabelFrame(outer, text=" Selection Breakdown ", padding=12)
        card.pack(fill="x", pady=(0, 10))
        for col in range(2):
            card.columnconfigure(col, weight=1)

        summary_rows = [
            ("Total videos selected:", f"{analysis.total_selected:,}"),
            ("Already processed videos:", f"{len(analysis.already_processed):,}"),
            ("New videos:", f"{len(analysis.new_videos):,}"),
            ("Previously failed videos:", f"{len(analysis.previously_failed):,}  (eligible to retry)"),
        ]
        if analysis.in_queue_duplicates:
            summary_rows.append(("Already in current queue:", f"{len(analysis.in_queue_duplicates):,}  (auto-skipped)"))

        for r_idx, (lbl, val) in enumerate(summary_rows):
            ttk.Label(card, text=lbl, style="Panel.TLabel").grid(row=r_idx, column=0, sticky="w", pady=3)
            ttk.Label(card, text=val, style="StatVal.TLabel").grid(row=r_idx, column=1, sticky="e", pady=3)

        # Default action buttons
        btns = ttk.Frame(outer, padding=(0, 8, 0, 0))
        btns.pack(fill="x")

        skip_btn = ttk.Button(
            btns,
            text="Skip All Processed",
            style="Accent.TButton",
            command=self._skip_all_processed,
        )
        skip_btn.pack(side="left", padx=(0, 8))
        ttk.Button(btns, text="Reprocess All", command=self._reprocess_all).pack(side="left", padx=(0, 8))
        ttk.Button(btns, text="Review Duplicates", command=self._review_duplicates).pack(side="left")

        self.bind("<Return>", lambda _e: self._skip_all_processed())
        self.bind("<Escape>", lambda _e: self._skip_all_processed())
        self.protocol("WM_DELETE_WINDOW", self._skip_all_processed)
        skip_btn.focus_set()
        self.grab_set()

    def _eligible_non_duplicates(self) -> list[Path]:
        return [i.video_path for i in self.analysis.new_videos] + [
            i.video_path for i in self.analysis.previously_failed
        ]

    def _skip_all_processed(self) -> None:
        self.decision = "skip_processed"
        self.videos_to_add = self._eligible_non_duplicates()
        self.destroy()

    def _reprocess_all(self) -> None:
        self.decision = "reprocess_all"
        self.videos_to_add = self._eligible_non_duplicates() + [
            i.video_path for i in self.analysis.already_processed
        ]
        self.destroy()

    def _review_duplicates(self) -> None:
        dlg = ReviewDuplicatesDialog(self, self.analysis.already_processed)
        self.wait_window(dlg)
        if dlg.confirmed:
            self.decision = "reviewed"
            self.videos_to_add = self._eligible_non_duplicates() + dlg.selected_for_reprocess()
            self.destroy()
