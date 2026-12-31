"""Screen 03 — Video Tracker (approved reference: 03-Video-Tracker.png).

Reuses VideoTrackerEngine and ProcessingHistoryStore with real fingerprint matching,
non-overlapping status counts, donut progress ring, expandable Details drawer,
searchable/filterable/sortable paginated table with checkboxes & row menus, CSV export,
and real Resume Interrupted / Retry Failed Only / Process Remaining actions.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QSize, QUrl, Qt, Signal
from PySide6.QtGui import QAction, QColor, QCursor, QDesktopServices, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from framepick.ui_qt.icons import make_placeholder_thumb, make_rounded_pixmap, render_svg_pixmap
from framepick.ui_qt.tokens import ThemeTokens, get_tokens
from framepick.ui_qt.widgets import (
    DonutProgressRing,
    IconSquareButton,
    LinkButton,
    SecondaryButton,
    StudioCard,
    StudioCheckBox,
    StudioComboBox,
    StudioSearchField,
)

try:
    from framepick.history import ProcessingHistoryStore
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
    _HAS_TRACKER_BACKEND = True
except ImportError:
    _HAS_TRACKER_BACKEND = False
    TRK_COMPLETED = "Completed"
    TRK_PROCESSING = "Currently Processing"
    TRK_PENDING = "Pending"
    TRK_FAILED = "Failed"
    TRK_INTERRUPTED = "Interrupted"
    TRK_CANCELLED = "Cancelled"
    TRK_MISSING_SOURCE = "Missing Source"
    TRK_MISSING_EXPORTS = "Missing Exported Photos"
    TRK_PARTIAL_EXPORTS = "Partially Exported"
    ALL_TRACKER_STATUSES = (
        TRK_COMPLETED, TRK_PROCESSING, TRK_PENDING, TRK_FAILED, TRK_INTERRUPTED,
        TRK_CANCELLED, TRK_MISSING_SOURCE, TRK_MISSING_EXPORTS, TRK_PARTIAL_EXPORTS,
    )
    ProcessingHistoryStore = None  # type: ignore[assignment,misc]
    VideoTrackerEngine = None  # type: ignore[assignment,misc]
    FolderTrackerSummary = None  # type: ignore[assignment,misc]
    VideoTrackerEntry = None  # type: ignore[assignment,misc]
    export_status_csv = None  # type: ignore[assignment]


@dataclass
class TrackerRowData:
    path: str
    filename: str
    source_folder: str
    duration_sec: float
    size_bytes: int
    status: str
    mode: str
    best_l: int
    best_p: int
    alt: int
    total: int
    last_date: str = ""
    proc_dur_sec: float = 0.0
    failure_reason: str = ""
    output_folder: str = ""
    thumb: Optional[QPixmap] = None


def _fmt_dur(sec: float) -> str:
    if sec <= 0:
        return "—"
    total = int(round(sec))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _fmt_size(b: int) -> str:
    if b <= 0:
        return "—"
    mb = b / (1024.0 * 1024.0)
    return f"{mb / 1024.0:.2f} GB" if mb >= 1024 else f"{mb:.0f} MB"


def _status_display(status: str) -> str:
    return "Unprocessed" if status == TRK_PENDING else status


def _status_color(status: str, t: ThemeTokens) -> str:
    if status == TRK_COMPLETED:
        return t.status_ready_dot
    if status == TRK_PROCESSING:
        return t.status_info
    if status in (TRK_FAILED, TRK_MISSING_SOURCE):
        return t.status_danger
    if status in (TRK_INTERRUPTED, TRK_MISSING_EXPORTS, TRK_PARTIAL_EXPORTS):
        return t.status_warning
    return t.fg_muted


class _TrackerRowWidget(QFrame):
    """Single styled tracker table row matching 03-Video-Tracker.png."""

    toggled = Signal(int, bool)
    selected = Signal(int)
    menu_requested = Signal(int, object)

    def __init__(self, row_idx: int, data: TrackerRowData, *, checked: bool, tokens: ThemeTokens, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._row_idx = row_idx
        self._data = data
        self._tokens = tokens
        self._hovered = False
        self.setFixedHeight(62)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 4, 14, 4)
        lay.setSpacing(12)

        self._chk = StudioCheckBox("", tokens=tokens, parent=self)
        self._chk.setFixedWidth(26)
        self._chk.setChecked(checked)
        self._chk.toggled.connect(lambda c: self.toggled.emit(self._row_idx, c))
        lay.addWidget(self._chk)

        self._thumb = QLabel(self)
        self._thumb.setFixedSize(98, 48)
        dpr = max(1.0, self.devicePixelRatioF())
        if data.thumb is not None and not data.thumb.isNull():
            self._thumb.setPixmap(make_rounded_pixmap(data.thumb, 98, 48, 5.0, dpr))
        else:
            self._thumb.setPixmap(make_placeholder_thumb(98, 48, 5.0, dpr))
        lay.addWidget(self._thumb)

        self._name = QLabel(data.filename, self)
        self._name.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 15px; font-weight: 600;")
        lay.addWidget(self._name, 22)

        self._dur = QLabel(_fmt_dur(data.duration_sec), self)
        self._dur.setFixedWidth(74)
        self._dur.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._dur.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 14px;")
        lay.addWidget(self._dur)

        self._sz = QLabel(_fmt_size(data.size_bytes), self)
        self._sz.setFixedWidth(84)
        self._sz.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._sz.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 14px;")
        lay.addWidget(self._sz)

        st_wrap = QWidget(self)
        st_wrap.setFixedWidth(156)
        sl = QHBoxLayout(st_wrap)
        sl.setContentsMargins(6, 0, 0, 0)
        sl.setSpacing(8)
        dot = QLabel(st_wrap)
        dot.setFixedSize(10, 10)
        sc = _status_color(data.status, tokens)
        dot.setStyleSheet(f"background-color: {sc}; border-radius: 5px;")
        sl.addWidget(dot)
        st_lbl = QLabel(_status_display(data.status), st_wrap)
        st_lbl.setStyleSheet(f"color: {sc}; font-size: 14px; font-weight: 500;")
        sl.addWidget(st_lbl)
        sl.addStretch(1)
        lay.addWidget(st_wrap)

        self._mode = QLabel(data.mode or "—", self)
        self._mode.setFixedWidth(134)
        self._mode.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 14px;")
        lay.addWidget(self._mode)

        blp = f"{data.best_l} / {data.best_p}" if (data.best_l or data.best_p) else "—"
        self._blp = QLabel(blp, self)
        self._blp.setFixedWidth(92)
        self._blp.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._blp.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 14px;")
        lay.addWidget(self._blp)

        self._alt = QLabel(str(data.alt) if data.alt else "—", self)
        self._alt.setFixedWidth(56)
        self._alt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._alt.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 14px;")
        lay.addWidget(self._alt)

        self._tot = QLabel(str(data.total) if data.total else "—", self)
        self._tot.setFixedWidth(64)
        self._tot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._tot.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 14px; font-weight: 500;")
        lay.addWidget(self._tot)

        self._more_btn = IconSquareButton("more_horiz", size=30, tokens=tokens, parent=self)
        self._more_btn.clicked.connect(lambda: self.menu_requested.emit(self._row_idx, self._more_btn))
        lay.addWidget(self._more_btn)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self.selected.emit(self._row_idx)
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        if self._hovered:
            p.fillRect(self.rect().adjusted(4, 1, -4, -1), QColor(t.bg_row_hover))
        p.setPen(QColor(t.border_row_divider))
        p.drawLine(14, self.height() - 1, self.width() - 14, self.height() - 1)
        p.end()


class VideoTrackerScreen(QWidget):
    """Full-featured Video Processing Tracker matching 03-Video-Tracker.png."""

    process_videos_requested = Signal(list, str)  # (list[Path], reason_label)
    footer_state_changed = Signal()

    def __init__(
        self,
        *,
        history_store: Optional[ProcessingHistoryStore] = None,
        tokens: Optional[ThemeTokens] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._history = history_store
        self._entries: list[TrackerRowData] = []
        self._filtered: list[TrackerRowData] = []
        self._checked_paths: set[str] = set()
        self._selected_entry: Optional[TrackerRowData] = None
        self._sort_asc = True
        self._page = 0
        self._page_size = 6
        self._details_open = False
        self._last_folder: Optional[Path] = None
        self._last_summary: Optional[FolderTrackerSummary] = None
        self._raw_entries_by_path: dict[str, object] = {}

        self._build_ui()

    def _build_ui(self) -> None:
        t = self._tokens
        root = QVBoxLayout(self)
        root.setContentsMargins(t.outer_margin_x + 4, 12, t.outer_margin_x + 4, 12)
        root.setSpacing(12)

        # ---- Top Title Row ----
        top = QHBoxLayout()
        top.setSpacing(12)
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self._title_lbl = QLabel("Video Tracker", self)
        self._title_lbl.setStyleSheet(f"color: {t.fg_primary}; font-size: 26px; font-weight: 600;")
        title_col.addWidget(self._title_lbl)

        crumb = QHBoxLayout()
        crumb.setSpacing(8)
        self._crumb_ic = QLabel(self)
        self._crumb_ic.setFixedSize(16, 16)
        crumb.addWidget(self._crumb_ic)
        self._crumb_lbl = QLabel("All tracked history", self)
        self._crumb_lbl.setStyleSheet(f"color: {t.fg_muted}; font-size: 14px;")
        crumb.addWidget(self._crumb_lbl)
        crumb.addStretch(1)
        title_col.addLayout(crumb)
        top.addLayout(title_col)
        top.addStretch(1)

        self._all_hist_btn = LinkButton("Show all history", font_px=14, tokens=t, parent=self)
        self._all_hist_btn.clicked.connect(self.load_all_history)
        top.addWidget(self._all_hist_btn)

        self._refresh_btn = IconSquareButton("retry", size=38, tokens=t, parent=self)
        self._refresh_btn.setToolTip("Refresh tracker")
        self._refresh_btn.clicked.connect(self.refresh)
        top.addWidget(self._refresh_btn)

        self._scan_btn = SecondaryButton("Scan folder", icon_left="folder", height=38, pad_x=16, font_px=14, strong_border=True, tokens=t, parent=self)
        self._scan_btn.clicked.connect(self._on_scan_folder)
        top.addWidget(self._scan_btn)
        root.addLayout(top)

        # ---- KPI Strip Card (Donut ring + 4 primary counts + expandable Details) ----
        self._kpi_card = StudioCard(self, tokens=t, variant="standard")
        kl = QVBoxLayout(self._kpi_card)
        kl.setContentsMargins(20, 12, 20, 12)
        kl.setSpacing(8)

        kr = QHBoxLayout()
        kr.setSpacing(20)
        self._ring = DonutProgressRing(size=80, tokens=t, parent=self._kpi_card)
        kr.addWidget(self._ring)

        ring_txt = QVBoxLayout()
        ring_txt.setSpacing(2)
        ring_txt.addStretch(1)
        self._ring_main = QLabel("0 of 0 completed", self._kpi_card)
        self._ring_main.setStyleSheet(f"color: {t.fg_primary}; font-size: 18px; font-weight: 600;")
        self._ring_sub = QLabel("0 remaining", self._kpi_card)
        self._ring_sub.setStyleSheet(f"color: {t.fg_muted}; font-size: 14px;")
        ring_txt.addWidget(self._ring_main)
        ring_txt.addWidget(self._ring_sub)
        ring_txt.addStretch(1)
        kr.addLayout(ring_txt)

        self._kpi_vals: dict[str, QLabel] = {}
        self._kpi_icons: dict[str, QLabel] = {}
        for key, title, _ic, col in (
            ("completed", "Completed", "check_circle", t.status_ready_dot),
            ("failed", "Failed", "alert_circle", t.status_danger),
            ("interrupted", "Interrupted", "pause_circle", t.status_warning),
            ("pending", "Unprocessed", "clock", t.fg_muted),
        ):
            sep = QFrame(self._kpi_card)
            sep.setFixedSize(1, 52)
            sep.setStyleSheet(f"background-color: {t.border_divider};")
            kr.addWidget(sep)

            box = QHBoxLayout()
            box.setSpacing(10)
            ic_l = QLabel(self._kpi_card)
            ic_l.setFixedSize(28, 28)
            self._kpi_icons[key] = ic_l
            box.addWidget(ic_l, 0, Qt.AlignmentFlag.AlignTop)
            tx = QVBoxLayout()
            tx.setSpacing(0)
            tl = QLabel(title, self._kpi_card)
            tl.setStyleSheet(f"color: {t.fg_muted}; font-size: 13px;")
            vl = QLabel("0", self._kpi_card)
            vl.setStyleSheet(f"color: {t.fg_primary}; font-size: 28px; font-weight: 600;")
            self._kpi_vals[key] = vl
            tx.addWidget(tl)
            tx.addWidget(vl)
            box.addLayout(tx)
            kr.addLayout(box, 1)

        self._details_btn = LinkButton("Details", icon_right="chevron_right", font_px=14, tokens=t, parent=self._kpi_card)
        self._details_btn.clicked.connect(self._toggle_details)
        kr.addWidget(self._details_btn)
        kl.addLayout(kr)

        self._details_lbl = QLabel("Cancelled: 0  ·  Missing source: 0  ·  Missing/partial exports: 0  ·  Est. remaining: --", self._kpi_card)
        self._details_lbl.setStyleSheet(f"color: {t.fg_muted}; font-size: 13px; padding-top: 4px;")
        self._details_lbl.setVisible(False)
        kl.addWidget(self._details_lbl)
        root.addWidget(self._kpi_card)

        # ---- Main Table Card ----
        self._tbl_card = StudioCard(self, tokens=t, variant="standard")
        tl = QVBoxLayout(self._tbl_card)
        tl.setContentsMargins(0, 12, 0, 10)
        tl.setSpacing(8)

        # Toolbar
        bar = QHBoxLayout()
        bar.setContentsMargins(16, 0, 16, 0)
        bar.setSpacing(12)
        self._search = StudioSearchField("Search videos", height=38, tokens=t, parent=self._tbl_card)
        self._search.setMaximumWidth(400)
        self._search.text_changed.connect(self._apply_filter)
        bar.addWidget(self._search, 1)

        self._status_cb = StudioComboBox(["All statuses", *ALL_TRACKER_STATUSES], height=38, tokens=t, parent=self._tbl_card)
        self._status_cb.setFixedWidth(188)
        self._status_cb.currentTextChanged.connect(self._apply_filter)
        bar.addWidget(self._status_cb)

        bar.addStretch(1)

        self._export_btn = SecondaryButton("Export status report", icon_left="download", height=38, pad_x=16, font_px=14, strong_border=True, tokens=t, parent=self._tbl_card)
        self._export_btn.clicked.connect(self._on_export_csv)
        bar.addWidget(self._export_btn)

        self._more_btn = IconSquareButton("more_horiz", size=38, tokens=t, parent=self._tbl_card)
        self._more_btn.clicked.connect(self._show_bulk_menu)
        bar.addWidget(self._more_btn)
        tl.addLayout(bar)

        # Column Header
        ch = QHBoxLayout()
        ch.setContentsMargins(16, 4, 14, 4)
        ch.setSpacing(12)
        self._chk_all = StudioCheckBox("", tokens=t, parent=self._tbl_card)
        self._chk_all.setFixedWidth(26)
        self._chk_all.toggled.connect(self._on_toggle_all)
        ch.addWidget(self._chk_all)

        pad_th = QLabel("", self._tbl_card)
        pad_th.setFixedWidth(98)
        ch.addWidget(pad_th)

        self._sort_wrap = QWidget(self._tbl_card)
        sw_l = QHBoxLayout(self._sort_wrap)
        sw_l.setContentsMargins(0, 0, 0, 0)
        self._sort_btn = LinkButton("Video ↑", font_px=14, tokens=t, parent=self._sort_wrap)
        self._sort_btn.clicked.connect(self._toggle_sort)
        sw_l.addWidget(self._sort_btn)
        sw_l.addStretch(1)
        ch.addWidget(self._sort_wrap, 22)

        for label, w, align in (
            ("Duration", 74, Qt.AlignmentFlag.AlignCenter),
            ("Size", 84, Qt.AlignmentFlag.AlignCenter),
            ("Status", 156, Qt.AlignmentFlag.AlignLeft),
            ("Mode", 134, Qt.AlignmentFlag.AlignLeft),
            ("Best L / P", 92, Qt.AlignmentFlag.AlignCenter),
            ("Alt", 56, Qt.AlignmentFlag.AlignCenter),
            ("Total", 64, Qt.AlignmentFlag.AlignCenter),
        ):
            lbl = QLabel(label, self._tbl_card)
            lbl.setFixedWidth(w)
            lbl.setAlignment(align | Qt.AlignmentFlag.AlignVCenter)
            lbl.setStyleSheet(f"color: {t.fg_primary}; font-size: 14px; font-weight: 600;")
            ch.addWidget(lbl)
        sp_m = QLabel("", self._tbl_card)
        sp_m.setFixedWidth(30)
        ch.addWidget(sp_m)
        tl.addLayout(ch)

        div = QFrame(self._tbl_card)
        div.setFixedHeight(1)
        div.setStyleSheet(f"background-color: {t.border_row_divider};")
        tl.addWidget(div)

        self._rows_scroll = QScrollArea(self._tbl_card)
        self._rows_scroll.setWidgetResizable(True)
        self._rows_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._rows_host = QWidget()
        self._rows_lay = QVBoxLayout(self._rows_host)
        self._rows_lay.setContentsMargins(0, 0, 0, 0)
        self._rows_lay.setSpacing(0)
        self._rows_scroll.setWidget(self._rows_host)
        tl.addWidget(self._rows_scroll, 1)

        # Pagination footer
        pg = QHBoxLayout()
        pg.setContentsMargins(18, 2, 16, 2)
        self._pg_lbl = QLabel("Showing 0 of 0 videos", self._tbl_card)
        self._pg_lbl.setStyleSheet(f"color: {t.fg_muted}; font-size: 13px;")
        pg.addWidget(self._pg_lbl)
        pg.addStretch(1)
        self._pg_prev = IconSquareButton("chevron_left", size=32, tokens=t, parent=self._tbl_card)
        self._pg_next = IconSquareButton("chevron_right", size=32, tokens=t, parent=self._tbl_card)
        self._pg_prev.clicked.connect(lambda: self._step_page(-1))
        self._pg_next.clicked.connect(lambda: self._step_page(1))
        pg.addWidget(self._pg_prev)
        pg.addWidget(self._pg_next)
        tl.addLayout(pg)

        root.addWidget(self._tbl_card, 1)
        self._refresh_icons()

    def _refresh_icons(self) -> None:
        t = self._tokens
        dpr = max(1.0, self.devicePixelRatioF())
        dk = int(round(dpr * 100))
        self._crumb_ic.setPixmap(render_svg_pixmap("folder", 16, 16, t.fg_muted, dk))
        self._kpi_icons["completed"].setPixmap(render_svg_pixmap("check_circle", 26, 26, t.status_ready_dot, dk))
        self._kpi_icons["failed"].setPixmap(render_svg_pixmap("alert_circle", 26, 26, t.status_danger, dk))
        self._kpi_icons["interrupted"].setPixmap(render_svg_pixmap("pause_circle", 26, 26, t.status_warning, dk))
        self._kpi_icons["pending"].setPixmap(render_svg_pixmap("clock", 26, 26, t.fg_muted, dk))

    # ------------------------------------------------------------------
    # Public Data Loading & Footer Counters
    # ------------------------------------------------------------------
    def remaining_count(self) -> int:
        return sum(1 for e in self._entries if e.status in (TRK_PENDING, TRK_FAILED, TRK_INTERRUPTED, TRK_CANCELLED, TRK_MISSING_EXPORTS, TRK_PARTIAL_EXPORTS))

    def set_history_store(self, store: ProcessingHistoryStore) -> None:
        self._history = store

    def set_demo_entries(self, items: list[TrackerRowData], breadcrumb: str = "DemoSession / Session_A") -> None:
        self._entries = list(items)
        self._crumb_lbl.setText(breadcrumb)
        self._last_summary = None
        self._update_kpis()
        self._apply_filter()

    def scan_folder(self, folder: Path) -> None:
        if not _HAS_TRACKER_BACKEND or self._history is None:
            return
        from framepick.pipeline import discover_videos
        vids = discover_videos([folder])
        self._last_folder = folder
        self._crumb_lbl.setText(str(folder))
        eng = VideoTrackerEngine(self._history)
        summary = eng.analyze_paths(vids, probe_headers=False)
        self._ingest_summary(summary)

    def load_all_history(self) -> None:
        if not _HAS_TRACKER_BACKEND or self._history is None:
            return
        self._last_folder = None
        self._crumb_lbl.setText("All tracked history")
        eng = VideoTrackerEngine(self._history)
        summary = eng.analyze_from_history()
        self._ingest_summary(summary)

    def refresh(self) -> None:
        if self._last_folder and self._last_folder.exists():
            self.scan_folder(self._last_folder)
        elif self._history is not None:
            self.load_all_history()

    def _ingest_summary(self, summary: FolderTrackerSummary) -> None:
        self._last_summary = summary
        self._raw_entries_by_path.clear()
        rows: list[TrackerRowData] = []
        for e in summary.entries:
            pkey = str(e.video_path)
            self._raw_entries_by_path[pkey] = e
            rows.append(
                TrackerRowData(
                    path=pkey,
                    filename=e.filename,
                    source_folder=e.source_folder,
                    duration_sec=e.duration_sec,
                    size_bytes=e.file_size_bytes,
                    status=e.status,
                    mode=e.photography_mode,
                    best_l=e.best_landscape,
                    best_p=e.best_portrait,
                    alt=e.alt_photos,
                    total=e.total_exported,
                    last_date=e.last_processed_at,
                    proc_dur_sec=e.processing_duration_sec,
                    failure_reason=e.failure_reason,
                    output_folder=e.output_location,
                )
            )
        self._entries = rows
        self._page = 0
        self._update_kpis()
        self._apply_filter()

    def _update_kpis(self) -> None:
        total = len(self._entries)
        comp = sum(1 for e in self._entries if e.status == TRK_COMPLETED)
        fail = sum(1 for e in self._entries if e.status == TRK_FAILED)
        intr = sum(1 for e in self._entries if e.status == TRK_INTERRUPTED)
        pend = sum(1 for e in self._entries if e.status == TRK_PENDING)
        canc = sum(1 for e in self._entries if e.status == TRK_CANCELLED)
        msrc = sum(1 for e in self._entries if e.status == TRK_MISSING_SOURCE)
        mexp = sum(1 for e in self._entries if e.status in (TRK_MISSING_EXPORTS, TRK_PARTIAL_EXPORTS))
        rem = self.remaining_count()

        self._ring.set_value(comp / float(total) if total > 0 else 0.0)
        self._ring_main.setText(f"{comp} of {total} completed")
        self._ring_sub.setText(f"{rem} remaining")
        self._kpi_vals["completed"].setText(str(comp))
        self._kpi_vals["failed"].setText(str(fail))
        self._kpi_vals["interrupted"].setText(str(intr))
        self._kpi_vals["pending"].setText(str(pend))
        eta = "--"
        if self._last_summary and self._last_summary.estimated_remaining_sec:
            eta = _fmt_dur(self._last_summary.estimated_remaining_sec)
        self._details_lbl.setText(
            f"Cancelled: {canc}  ·  Missing source: {msrc}  ·  Missing/partial exports: {mexp}  ·  Est. remaining: {eta}"
        )
        self.footer_state_changed.emit()

    def _apply_filter(self) -> None:
        q = self._search.text().strip().lower()
        st_f = self._status_cb.currentText()
        items = [
            e for e in self._entries
            if (not q or q in e.filename.lower() or q in e.source_folder.lower() or q in e.mode.lower())
            and (st_f == "All statuses" or e.status == st_f)
        ]
        items.sort(key=lambda e: e.filename.lower(), reverse=not self._sort_asc)
        self._filtered = items
        self._page = max(0, min(self._page, max(0, (len(items) - 1) // self._page_size)))
        self._render_page()

    def _render_page(self) -> None:
        while self._rows_lay.count():
            it = self._rows_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        total = len(self._filtered)
        if total == 0:
            emp = QLabel("No tracked videos match the current filter. Click 'Scan folder' or 'Show all history'.", self._rows_host)
            emp.setAlignment(Qt.AlignmentFlag.AlignCenter)
            emp.setStyleSheet(f"color: {self._tokens.fg_muted}; font-size: 14px; padding: 48px;")
            self._rows_lay.addWidget(emp)
            self._rows_lay.addStretch(1)
            self._pg_lbl.setText("Showing 0 of 0 videos")
            self._pg_prev.setEnabled(False)
            self._pg_next.setEnabled(False)
            return

        start = self._page * self._page_size
        end = min(total, start + self._page_size)
        for i in range(start, end):
            e = self._filtered[i]
            rw = _TrackerRowWidget(i, e, checked=(e.path in self._checked_paths), tokens=self._tokens, parent=self._rows_host)
            rw.toggled.connect(self._on_row_toggled)
            rw.selected.connect(self._on_row_selected)
            rw.menu_requested.connect(self._show_row_menu)
            self._rows_lay.addWidget(rw)
        self._rows_lay.addStretch(1)
        self._pg_lbl.setText(f"Showing {start + 1}–{end} of {total} videos")
        self._pg_prev.setEnabled(self._page > 0)
        self._pg_next.setEnabled(end < total)

    def _toggle_details(self) -> None:
        self._details_open = not self._details_open
        self._details_lbl.setVisible(self._details_open)
        self._details_btn.set_icon_right("chevron_down" if self._details_open else "chevron_right")

    def _toggle_sort(self) -> None:
        self._sort_asc = not self._sort_asc
        self._sort_btn.set_text("Video ↑" if self._sort_asc else "Video ↓")
        self._apply_filter()

    def _step_page(self, delta: int) -> None:
        self._page = max(0, self._page + delta)
        self._render_page()

    def _on_toggle_all(self, checked: bool) -> None:
        for e in self._filtered:
            if checked:
                self._checked_paths.add(e.path)
            else:
                self._checked_paths.discard(e.path)
        self._render_page()

    def _on_row_toggled(self, idx: int, checked: bool) -> None:
        if 0 <= idx < len(self._filtered):
            p = self._filtered[idx].path
            if checked:
                self._checked_paths.add(p)
            else:
                self._checked_paths.discard(p)

    def _on_row_selected(self, idx: int) -> None:
        if 0 <= idx < len(self._filtered):
            self._selected_entry = self._filtered[idx]
            if self._details_open and self._selected_entry.failure_reason:
                self._details_lbl.setText(f"{self._selected_entry.filename}: {self._selected_entry.failure_reason}")

    def _show_row_menu(self, idx: int, anchor: QWidget) -> None:
        if not (0 <= idx < len(self._filtered)):
            return
        e = self._filtered[idx]
        menu = QMenu(self)
        a_src = QAction("Open source location", menu)
        a_out = QAction("Open output folder", menu)
        a_retry = QAction("Queue this video", menu)
        a_src.triggered.connect(lambda: self._open_path(Path(e.path).parent))
        a_out.triggered.connect(lambda: self._open_path(Path(e.output_folder)) if e.output_folder else None)
        a_retry.triggered.connect(lambda: self.process_videos_requested.emit([Path(e.path)], "Selected"))
        menu.addAction(a_src)
        menu.addAction(a_out)
        menu.addSeparator()
        menu.addAction(a_retry)
        menu.exec(anchor.mapToGlobal(anchor.rect().bottomLeft()))

    def _show_bulk_menu(self) -> None:
        menu = QMenu(self)
        a_sel = QAction(f"Queue checked videos ({len(self._checked_paths)})", menu)
        a_miss = QAction("Filter missing / partial exports", menu)
        a_reproc = QAction("Reprocess all completed", menu)
        a_sel.triggered.connect(self._queue_checked)
        a_miss.triggered.connect(lambda: self._status_cb.setCurrentText(TRK_MISSING_EXPORTS))
        a_reproc.triggered.connect(lambda: self.process_videos_requested.emit([Path(e.path) for e in self._entries if Path(e.path).is_file()], "Reprocess all"))
        menu.addAction(a_sel)
        menu.addAction(a_miss)
        menu.addSeparator()
        menu.addAction(a_reproc)
        menu.exec(self._more_btn.mapToGlobal(self._more_btn.rect().bottomLeft()))

    def _open_path(self, p: Path) -> None:
        if p.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))
        else:
            QMessageBox.information(self, "Unavailable", f"Path does not exist:\n{p}")

    def _queue_checked(self) -> None:
        paths = [Path(p) for p in sorted(self._checked_paths) if Path(p).is_file()]
        if paths:
            self.process_videos_requested.emit(paths, "Checked")
        else:
            QMessageBox.information(self, "No Videos Checked", "Select one or more existing videos first.")

    def trigger_resume_interrupted(self) -> None:
        paths = [Path(e.path) for e in self._entries if e.status == TRK_INTERRUPTED and Path(e.path).is_file()]
        if paths:
            self.process_videos_requested.emit(paths, "Interrupted")
        else:
            QMessageBox.information(self, "None Found", "No available interrupted videos to resume.")

    def trigger_retry_failed(self) -> None:
        paths = [Path(e.path) for e in self._entries if e.status == TRK_FAILED and Path(e.path).is_file()]
        if paths:
            self.process_videos_requested.emit(paths, "Failed")
        else:
            QMessageBox.information(self, "None Found", "No available failed videos to retry.")

    def trigger_process_remaining(self) -> None:
        paths = [Path(e.path) for e in self._entries if e.status in (TRK_PENDING, TRK_FAILED, TRK_INTERRUPTED, TRK_CANCELLED, TRK_MISSING_EXPORTS, TRK_PARTIAL_EXPORTS) and Path(e.path).is_file()]
        if paths:
            self.process_videos_requested.emit(paths, "Remaining")
        else:
            QMessageBox.information(self, "All Caught Up", "No remaining videos require processing.")

    def _on_scan_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Source Folder to Scan")
        if folder:
            self.scan_folder(Path(folder))

    def _on_export_csv(self) -> None:
        if not self._entries:
            QMessageBox.information(self, "No Data", "Scan a folder or load history first.")
            return
        fp, _ = QFileDialog.getSaveFileName(self, "Export Tracker Status Report", "video_tracker_status.csv", "CSV Files (*.csv)")
        if not fp:
            return
        if _HAS_TRACKER_BACKEND and self._last_summary is not None:
            export_status_csv(self._last_summary.entries, Path(fp))
        else:
            import csv
            with open(fp, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["Filename", "Folder", "Status", "Mode", "Best L", "Best P", "Alt", "Total", "Failure Reason"])
                for e in self._entries:
                    w.writerow([e.filename, e.source_folder, e.status, e.mode, e.best_l, e.best_p, e.alt, e.total, e.failure_reason])
        QMessageBox.information(self, "Exported", f"Status report saved to:\n{fp}")

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._kpi_card.set_tokens(tokens)
        self._tbl_card.set_tokens(tokens)
        self._ring.set_tokens(tokens)
        self._title_lbl.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 26px; font-weight: 600;")
        for w in (self._all_hist_btn, self._refresh_btn, self._scan_btn, self._details_btn, self._search, self._status_cb, self._export_btn, self._more_btn, self._chk_all, self._sort_btn, self._pg_prev, self._pg_next):
            w.set_tokens(tokens)
        self._refresh_icons()
        self._render_page()
