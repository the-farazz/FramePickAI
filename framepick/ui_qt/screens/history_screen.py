"""Screen 04 — Processing History (approved reference: 04-Processing-History.png).

Connects directly to ProcessingHistoryStore with Video History | Batch History tabs,
searchable/filterable/sortable left list with thumbnails, live inline right Details
card with 3-photo preview strip and SplitExportBar (Best photos vs Alternatives),
CSV export, and batch-to-video drilldown.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from framepick.ui_qt.icons import make_placeholder_thumb, make_rounded_pixmap, render_svg_pixmap
from framepick.ui_qt.tokens import ThemeTokens, get_tokens
from framepick.ui_qt.widgets import (
    IconSquareButton,
    SecondaryButton,
    SplitExportBar,
    StudioCard,
    StudioComboBox,
    StudioPillBadge,
    StudioSearchField,
    StudioSegmentedControl,
)

try:
    from framepick.history import (
        BATCH_STATUS_COMPLETED_ERRORS,
        BATCH_STATUS_COMPLETED_OK,
        BATCH_STATUS_INTERRUPTED,
        BatchRecord,
        HistoryRecord,
        ProcessingHistoryStore,
    )
    _HAS_HISTORY_BACKEND = True
except ImportError:
    _HAS_HISTORY_BACKEND = False
    BATCH_STATUS_COMPLETED_OK = "Completed Successfully"
    BATCH_STATUS_COMPLETED_ERRORS = "Completed With Errors"
    BATCH_STATUS_INTERRUPTED = "Interrupted"
    ProcessingHistoryStore = None  # type: ignore[assignment,misc]
    BatchRecord = None  # type: ignore[assignment,misc]
    HistoryRecord = None  # type: ignore[assignment,misc]


def _fmt_hms(sec: float) -> str:
    total = max(0, int(round(sec)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _fmt_time_date(ts: str) -> tuple[str, str]:
    if not ts:
        return ("--", "--")
    try:
        dt = datetime.strptime(ts[:19], "%Y-%m-%d %H:%M:%S")
        return (dt.strftime("%I:%M %p"), dt.strftime("%d %b %Y"))
    except Exception:
        return (ts[:10], ts[11:19] if len(ts) >= 19 else "")


def _status_short(status: str) -> str:
    if status == BATCH_STATUS_COMPLETED_ERRORS:
        return "With errors"
    if status == BATCH_STATUS_COMPLETED_OK:
        return "Completed"
    return status or "Unknown"


def _status_color(status: str, t: ThemeTokens) -> str:
    s = (status or "").lower()
    if "error" in s or "fail" in s:
        return t.status_danger
    if "interrupt" in s:
        return t.status_warning
    if "complete" in s:
        return t.status_ready_dot
    return t.fg_muted


@dataclass
class BatchRowData:
    batch_id: str
    started_at: str
    status: str
    completed_videos: int
    total_videos: int
    frames_analyzed: int
    active_sec: float
    wall_sec: float
    paused_sec: float
    sleep_sec: float
    drive_wait_sec: float
    best_l: int
    best_p: int
    alt_l: int
    alt_p: int
    mode: str
    output_folder: str = ""
    thumbs: list[QPixmap] = field(default_factory=list)

    @property
    def total_best(self) -> int:
        return self.best_l + self.best_p

    @property
    def total_alt(self) -> int:
        return self.alt_l + self.alt_p

    @property
    def total_photos(self) -> int:
        return self.total_best + self.total_alt


@dataclass
class VideoHistRowData:
    filename: str
    batch_id: str
    processed_at: str
    status: str
    mode: str
    best_l: int
    best_p: int
    alt_l: int
    alt_p: int
    duration_sec: float
    output_folder: str = ""
    error_message: str = ""
    exported_files: list[str] = field(default_factory=list)


class _HistoryRowWidget(QFrame):
    clicked = Signal(int)

    def __init__(
        self,
        idx: int,
        title: str,
        subtitle: str,
        status: str,
        col_videos: str,
        col_photos: str,
        col_elapsed: str,
        thumb: Optional[QPixmap],
        *,
        selected: bool,
        tokens: ThemeTokens,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._idx = idx
        self._selected = selected
        self._hovered = False
        self._tokens = tokens
        self.setFixedHeight(78)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(18, 6, 16, 6)
        lay.setSpacing(14)

        th = QLabel(self)
        th.setFixedSize(116, 60)
        dpr = max(1.0, self.devicePixelRatioF())
        th.setPixmap(make_rounded_pixmap(thumb, 116, 60, 5.0, dpr) if (thumb and not thumb.isNull()) else make_placeholder_thumb(116, 60, 5.0, dpr))
        lay.addWidget(th)

        meta = QVBoxLayout()
        meta.setSpacing(2)
        meta.addStretch(1)
        t_lbl = QLabel(title, self)
        t_lbl.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 16px; font-weight: 600;")
        s_lbl = QLabel(subtitle, self)
        s_lbl.setStyleSheet(f"color: {tokens.fg_muted}; font-size: 13px;")
        meta.addWidget(t_lbl)
        meta.addWidget(s_lbl)
        meta.addStretch(1)
        lay.addLayout(meta, 1)

        sw = QWidget(self)
        sw.setFixedWidth(128)
        sl = QHBoxLayout(sw)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(7)
        dot = QLabel(sw)
        dot.setFixedSize(9, 9)
        sc = _status_color(status, tokens)
        dot.setStyleSheet(f"background-color: {sc}; border-radius: 4px;")
        sl.addWidget(dot)
        st_l = QLabel(_status_short(status), sw)
        st_l.setStyleSheet(f"color: {sc}; font-size: 14px; font-weight: 500;")
        sl.addWidget(st_l)
        sl.addStretch(1)
        lay.addWidget(sw)

        for txt, w in ((col_videos, 82), (col_photos, 72), (col_elapsed, 90)):
            lbl = QLabel(txt, self)
            lbl.setFixedWidth(w)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 14px;")
            lay.addWidget(lbl)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self.clicked.emit(self._idx)
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        if self._selected:
            p.fillRect(self.rect().adjusted(2, 1, -2, -1), QColor(t.bg_row_selected))
            p.setPen(QColor(t.border_row_selected))
            p.drawRect(self.rect().adjusted(2, 1, -3, -2))
        elif self._hovered:
            p.fillRect(self.rect().adjusted(2, 1, -2, -1), QColor(t.bg_row_hover))
        p.setPen(QColor(t.border_row_divider))
        p.drawLine(14, self.height() - 1, self.width() - 14, self.height() - 1)
        p.end()


class HistoryScreen(QWidget):
    """Full-featured Processing History matching 04-Processing-History.png."""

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
        self._tab = "batches"  # "batches" | "videos"
        self._batch_filter_id: Optional[str] = None
        self._batches: list[BatchRowData] = []
        self._videos: list[VideoHistRowData] = []
        self._displayed_batches: list[BatchRowData] = []
        self._displayed_videos: list[VideoHistRowData] = []
        self._selected_idx = 0

        self._build_ui()

    def _build_ui(self) -> None:
        t = self._tokens
        root = QVBoxLayout(self)
        root.setContentsMargins(t.outer_margin_x + 4, 12, t.outer_margin_x + 4, 12)
        root.setSpacing(12)

        # Header
        top = QHBoxLayout()
        top.setSpacing(16)
        self._title_lbl = QLabel("Processing History", self)
        self._title_lbl.setStyleSheet(f"color: {t.fg_primary}; font-size: 26px; font-weight: 600;")
        top.addWidget(self._title_lbl)

        self._tab_seg = StudioSegmentedControl(
            [("Video History", "videos"), ("Batch History", "batches")],
            initial="batches",
            height=38,
            tokens=t,
            parent=self,
        )
        self._tab_seg.setFixedWidth(296)
        self._tab_seg.changed.connect(self._on_tab_changed)
        top.addWidget(self._tab_seg)

        top.addStretch(1)

        self._refresh_btn = SecondaryButton("Refresh", icon_left="retry", height=38, pad_x=16, font_px=14, tokens=t, parent=self)
        self._refresh_btn.clicked.connect(self.load_from_store)
        top.addWidget(self._refresh_btn)

        self._export_btn = SecondaryButton("Export CSV", icon_left="download", height=38, pad_x=16, font_px=14, strong_border=True, tokens=t, parent=self)
        self._export_btn.clicked.connect(self._on_export_csv)
        top.addWidget(self._export_btn)
        root.addLayout(top)

        # 2-Column split (~62% list | ~38% inline details)
        body = QHBoxLayout()
        body.setSpacing(14)

        # Left card
        self._left_card = StudioCard(self, tokens=t, variant="standard")
        ll = QVBoxLayout(self._left_card)
        ll.setContentsMargins(0, 12, 0, 10)
        ll.setSpacing(8)

        tb = QHBoxLayout()
        tb.setContentsMargins(16, 0, 16, 0)
        tb.setSpacing(12)
        self._search = StudioSearchField("Search batches", height=38, tokens=t, parent=self._left_card)
        self._search.text_changed.connect(self._apply_filter)
        tb.addWidget(self._search, 1)

        self._status_cb = StudioComboBox(
            ["All statuses", "Completed", "With errors", "Interrupted", "Cancelled", "Failed"],
            height=38,
            tokens=t,
            parent=self._left_card,
        )
        self._status_cb.setFixedWidth(164)
        self._status_cb.currentTextChanged.connect(self._apply_filter)
        tb.addWidget(self._status_cb)
        ll.addLayout(tb)

        ch = QHBoxLayout()
        ch.setContentsMargins(18, 4, 16, 4)
        ch.setSpacing(14)
        self._col_title = QLabel("Batch / Date", self._left_card)
        self._col_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 14px; font-weight: 600;")
        ch.addWidget(self._col_title, 1)
        for lbl_t, w in (("Status", 128), ("Videos", 82), ("Photos", 72), ("Elapsed", 90)):
            l = QLabel(lbl_t, self._left_card)
            l.setFixedWidth(w)
            l.setAlignment(Qt.AlignmentFlag.AlignCenter if w < 100 else Qt.AlignmentFlag.AlignLeft)
            l.setStyleSheet(f"color: {t.fg_primary}; font-size: 14px; font-weight: 600;")
            ch.addWidget(l)
        ll.addLayout(ch)

        div = QFrame(self._left_card)
        div.setFixedHeight(1)
        div.setStyleSheet(f"background-color: {t.border_row_divider};")
        ll.addWidget(div)

        self._scroll = QScrollArea(self._left_card)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._host = QWidget()
        self._list_lay = QVBoxLayout(self._host)
        self._list_lay.setContentsMargins(0, 0, 0, 0)
        self._list_lay.setSpacing(0)
        self._scroll.setWidget(self._host)
        ll.addWidget(self._scroll, 1)

        ft = QHBoxLayout()
        ft.setContentsMargins(18, 2, 16, 2)
        self._count_lbl = QLabel("0 batches", self._left_card)
        self._count_lbl.setStyleSheet(f"color: {t.fg_muted}; font-size: 13px;")
        ft.addWidget(self._count_lbl)
        ft.addStretch(1)
        self._sort_cb = StudioComboBox(["Newest first", "Oldest first", "Most photos", "Longest time"], height=32, tokens=t, parent=self._left_card)
        self._sort_cb.setFixedWidth(152)
        self._sort_cb.currentTextChanged.connect(self._apply_filter)
        ft.addWidget(self._sort_cb)
        ll.addLayout(ft)

        body.addWidget(self._left_card, 625)

        # Right inline details card
        self._right_card = StudioCard(self, tokens=t, variant="right")
        rl = QVBoxLayout(self._right_card)
        rl.setContentsMargins(20, 16, 20, 16)
        rl.setSpacing(10)

        dh = QHBoxLayout()
        self._det_title = QLabel("Batch details", self._right_card)
        self._det_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 22px; font-weight: 600;")
        dh.addWidget(self._det_title)
        dh.addStretch(1)
        self._det_badge = StudioPillBadge("Completed", "saved", self._right_card)
        dh.addWidget(self._det_badge)
        rl.addLayout(dh)

        self._det_id = QLabel("Select a batch", self._right_card)
        self._det_id.setStyleSheet(f"color: {t.fg_muted}; font-size: 13px;")
        rl.addWidget(self._det_id)

        # 3-photo preview strip
        strip = QHBoxLayout()
        strip.setSpacing(8)
        self._strip_lbls: list[QLabel] = []
        for _ in range(3):
            pl = QLabel(self._right_card)
            pl.setFixedHeight(112)
            pl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            pl.setScaledContents(False)
            strip.addWidget(pl, 1)
            self._strip_lbls.append(pl)
        rl.addLayout(strip)

        self._det_rows: dict[str, QLabel] = {}
        for key, label in (
            ("mode", "Mode"),
            ("videos", "Videos completed"),
            ("frames", "Frames analyzed"),
            ("active", "Active time"),
        ):
            r = QHBoxLayout()
            r.setContentsMargins(0, 4, 0, 4)
            kl = QLabel(label, self._right_card)
            kl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 14px;")
            vl = QLabel("—", self._right_card)
            vl.setAlignment(Qt.AlignmentFlag.AlignRight)
            vl.setStyleSheet(f"color: {t.fg_primary}; font-size: 14px; font-weight: 500;")
            r.addWidget(kl)
            r.addWidget(vl, 1)
            rl.addLayout(r)
            self._det_rows[key] = vl
            d = QFrame(self._right_card)
            d.setFixedHeight(1)
            d.setStyleSheet(f"background-color: {t.border_divider};")
            rl.addWidget(d)

        rl.addSpacing(4)
        exp_h = QHBoxLayout()
        el = QLabel("Photo exports", self._right_card)
        el.setStyleSheet(f"color: {t.fg_primary}; font-size: 18px; font-weight: 600;")
        self._exp_total = QLabel("0 total", self._right_card)
        self._exp_total.setStyleSheet(f"color: {t.fg_primary}; font-size: 16px; font-weight: 600;")
        exp_h.addWidget(el)
        exp_h.addStretch(1)
        exp_h.addWidget(self._exp_total)
        rl.addLayout(exp_h)

        self._split_bar = SplitExportBar(height=20, tokens=t, parent=self._right_card)
        rl.addWidget(self._split_bar)

        # Legend
        for dot_col, key, title, sub_key in (
            (t.accent_top, "best_val", "Best photos", "best_sub"),
            ("#a79bf2", "alt_val", "Alternatives", ""),
        ):
            lr = QHBoxLayout()
            lr.setSpacing(10)
            dot = QLabel(self._right_card)
            dot.setFixedSize(11, 11)
            dot.setStyleSheet(f"background-color: {dot_col}; border-radius: 5px;")
            lr.addWidget(dot, 0, Qt.AlignmentFlag.AlignTop)
            tc = QVBoxLayout()
            tc.setSpacing(1)
            tl = QLabel(title, self._right_card)
            tl.setStyleSheet(f"color: {t.fg_primary}; font-size: 14px; font-weight: 500;")
            tc.addWidget(tl)
            if sub_key:
                sl = QLabel("0 landscape · 0 portrait", self._right_card)
                sl.setStyleSheet(f"color: {t.fg_muted}; font-size: 12px;")
                tc.addWidget(sl)
                self._det_rows[sub_key] = sl
            lr.addLayout(tc, 1)
            vl = QLabel("0", self._right_card)
            vl.setStyleSheet(f"color: {t.fg_primary}; font-size: 15px; font-weight: 600;")
            self._det_rows[key] = vl
            lr.addWidget(vl)
            rl.addLayout(lr)

        rl.addStretch(1)
        body.addWidget(self._right_card, 375)
        root.addLayout(body, 1)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def current_output_folder(self) -> str:
        if self._tab == "batches" and 0 <= self._selected_idx < len(self._displayed_batches):
            return self._displayed_batches[self._selected_idx].output_folder
        if self._tab == "videos" and 0 <= self._selected_idx < len(self._displayed_videos):
            return self._displayed_videos[self._selected_idx].output_folder
        return ""

    def active_sub_tab(self) -> str:
        return self._tab

    def set_history_store(self, store: ProcessingHistoryStore) -> None:
        self._history = store

    def set_demo_batches(self, batches: list[BatchRowData]) -> None:
        self._batches = list(batches)
        self._videos = []
        self._apply_filter()

    def load_from_store(self) -> None:
        if not _HAS_HISTORY_BACKEND or self._history is None:
            return
        batches: list[BatchRowData] = []
        for b in self._history.list_batch_records():
            st_disp = b.status
            # Honest completion status even for legacy rows recorded before reliability upgrade!
            if (b.failed_videos > 0 or (b.videos_completed < b.total_videos_selected and b.total_videos_selected > 0)) and "complete" in (b.status or "").lower() and "error" not in (b.status or "").lower():
                st_disp = BATCH_STATUS_COMPLETED_ERRORS
            batches.append(
                BatchRowData(
                    batch_id=b.batch_id,
                    started_at=b.started_at,
                    status=st_disp,
                    completed_videos=b.videos_completed,
                    total_videos=b.total_videos_selected,
                    frames_analyzed=b.total_frames_analyzed,
                    active_sec=b.active_duration_sec,
                    wall_sec=b.wall_duration_sec,
                    paused_sec=b.paused_duration_sec,
                    sleep_sec=b.sleep_duration_sec,
                    drive_wait_sec=b.drive_wait_duration_sec,
                    best_l=int(b.best_landscape_count),
                    best_p=int(b.best_portrait_count),
                    alt_l=int(b.alt_landscape_count),
                    alt_p=int(b.alt_portrait_count),
                    mode=b.display_modes or b.selected_mode,
                    output_folder=b.output_folder,
                )
            )
        videos: list[VideoHistRowData] = []
        for r in self._history.list_records():
            bl, bp = r.effective_best_counts
            al, ap = r.effective_alt_counts
            videos.append(
                VideoHistRowData(
                    filename=r.filename,
                    batch_id=r.batch_id,
                    processed_at=r.processed_at or r.added_at,
                    status=r.status,
                    mode=r.photography_mode,
                    best_l=bl,
                    best_p=bp,
                    alt_l=al,
                    alt_p=ap,
                    duration_sec=r.processing_duration_sec,
                    output_folder=r.output_folder,
                    error_message=r.error_message,
                    exported_files=list(r.exported_files),
                )
            )
        self._batches = batches
        self._videos = videos
        self._apply_filter()

    def view_individual_videos(self) -> None:
        if self._tab == "batches" and 0 <= self._selected_idx < len(self._displayed_batches):
            self._batch_filter_id = self._displayed_batches[self._selected_idx].batch_id
            self._tab_seg.set_value("videos", emit=True)
        else:
            self._batch_filter_id = None
            self._tab_seg.set_value("batches", emit=True)

    def _on_tab_changed(self, tab: str) -> None:
        self._tab = tab
        if tab == "batches":
            self._batch_filter_id = None
            self._col_title.setText("Batch / Date")
            self._search.set_placeholder("Search batches")
            self._det_title.setText("Batch details")
        else:
            self._col_title.setText("Video / Date")
            self._search.set_placeholder("Search videos")
            self._det_title.setText("Video details")
        self._selected_idx = 0
        self._apply_filter()
        self.footer_state_changed.emit()

    def _apply_filter(self) -> None:
        q = self._search.text().strip().lower()
        sf = self._status_cb.currentText()
        sort_k = self._sort_cb.currentText()

        if self._tab == "batches":
            items = [
                b for b in self._batches
                if (not q or q in b.batch_id.lower() or q in b.mode.lower() or q in b.started_at.lower())
                and (sf == "All statuses" or _status_short(b.status) == sf or sf.lower() in b.status.lower())
            ]
            if sort_k == "Oldest first":
                items.sort(key=lambda x: x.started_at)
            elif sort_k == "Most photos":
                items.sort(key=lambda x: x.total_photos, reverse=True)
            elif sort_k == "Longest time":
                items.sort(key=lambda x: x.active_sec, reverse=True)
            else:
                items.sort(key=lambda x: x.started_at, reverse=True)
            self._displayed_batches = items
            self._count_lbl.setText(f"{len(items)} batches")
        else:
            items_v = [
                v for v in self._videos
                if (not self._batch_filter_id or v.batch_id == self._batch_filter_id)
                and (not q or q in v.filename.lower() or q in v.mode.lower())
                and (sf == "All statuses" or sf.lower() in v.status.lower())
            ]
            if sort_k == "Oldest first":
                items_v.sort(key=lambda x: x.processed_at)
            elif sort_k == "Most photos":
                items_v.sort(key=lambda x: (x.best_l + x.best_p + x.alt_l + x.alt_p), reverse=True)
            elif sort_k == "Longest time":
                items_v.sort(key=lambda x: x.duration_sec, reverse=True)
            else:
                items_v.sort(key=lambda x: x.processed_at, reverse=True)
            self._displayed_videos = items_v
            suffix = f" (batch {self._batch_filter_id[-4:]})" if self._batch_filter_id else ""
            self._count_lbl.setText(f"{len(items_v)} videos{suffix}")

        self._selected_idx = 0
        self._render_rows()
        self._update_details()

    def _render_rows(self) -> None:
        while self._list_lay.count():
            it = self._list_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        if self._tab == "batches":
            if not self._displayed_batches:
                self._show_empty("No processing batches found.")
                return
            for i, b in enumerate(self._displayed_batches):
                tm, dt = _fmt_time_date(b.started_at)
                th = b.thumbs[0] if b.thumbs else None
                rw = _HistoryRowWidget(
                    i, tm, dt, b.status,
                    f"{b.completed_videos} / {b.total_videos}",
                    str(b.total_photos),
                    _fmt_hms(b.active_sec),
                    th,
                    selected=(i == self._selected_idx),
                    tokens=self._tokens,
                    parent=self._host,
                )
                rw.clicked.connect(self._on_row_clicked)
                self._list_lay.addWidget(rw)
        else:
            if not self._displayed_videos:
                self._show_empty("No video records match the filter.")
                return
            for i, v in enumerate(self._displayed_videos[:120]):
                _tm, dt = _fmt_time_date(v.processed_at)
                tot = v.best_l + v.best_p + v.alt_l + v.alt_p
                rw = _HistoryRowWidget(
                    i, v.filename, dt, v.status,
                    "1 / 1",
                    str(tot),
                    _fmt_hms(v.duration_sec),
                    None,
                    selected=(i == self._selected_idx),
                    tokens=self._tokens,
                    parent=self._host,
                )
                rw.clicked.connect(self._on_row_clicked)
                self._list_lay.addWidget(rw)
        self._list_lay.addStretch(1)

    def _show_empty(self, msg: str) -> None:
        emp = QLabel(msg, self._host)
        emp.setAlignment(Qt.AlignmentFlag.AlignCenter)
        emp.setStyleSheet(f"color: {self._tokens.fg_muted}; font-size: 14px; padding: 48px;")
        self._list_lay.addWidget(emp)
        self._list_lay.addStretch(1)

    def _on_row_clicked(self, idx: int) -> None:
        self._selected_idx = idx
        self._render_rows()
        self._update_details()

    def _update_details(self) -> None:
        dpr = max(1.0, self.devicePixelRatioF())
        if self._tab == "batches" and 0 <= self._selected_idx < len(self._displayed_batches):
            b = self._displayed_batches[self._selected_idx]
            kind = "saved" if "complete" in b.status.lower() and "error" not in b.status.lower() else ("error" if "error" in b.status.lower() else "preview")
            self._det_badge.set_kind(kind, _status_short(b.status))
            self._det_id.setText(b.batch_id)
            mode_txt = b.mode or "Auto Detect"
            if len(mode_txt) > 34:
                mode_txt = mode_txt[:33].rstrip(", ") + "…"
            self._det_rows["mode"].setText(mode_txt)
            self._det_rows["videos"].setText(f"{b.completed_videos} of {b.total_videos}")
            self._det_rows["frames"].setText(f"{b.frames_analyzed:,}")
            self._det_rows["active"].setText(_fmt_hms(b.active_sec))
            self._exp_total.setText(f"{b.total_photos} total")
            self._split_bar.set_counts(b.total_best, b.total_alt)
            self._det_rows["best_val"].setText(str(b.total_best))
            self._det_rows["best_sub"].setText(f"{b.best_l} landscape · {b.best_p} portrait")
            self._det_rows["alt_val"].setText(str(b.total_alt))
            for i, pl in enumerate(self._strip_lbls):
                pm = b.thumbs[i] if i < len(b.thumbs) else None
                w = max(90, pl.width() or 140)
                pl.setPixmap(make_rounded_pixmap(pm, w, 112, 6.0, dpr) if (pm and not pm.isNull()) else make_placeholder_thumb(w, 112, 6.0, dpr))
        elif self._tab == "videos" and 0 <= self._selected_idx < len(self._displayed_videos):
            v = self._displayed_videos[self._selected_idx]
            kind = "saved" if v.status == "Completed" else ("error" if v.status == "Failed" else "preview")
            self._det_badge.set_kind(kind, _status_short(v.status))
            self._det_id.setText(v.filename)
            self._det_rows["mode"].setText(v.mode or "Auto Detect")
            self._det_rows["videos"].setText(v.batch_id or "—")
            self._det_rows["frames"].setText("—")
            self._det_rows["active"].setText(_fmt_hms(v.duration_sec))
            tot_b = v.best_l + v.best_p
            tot_a = v.alt_l + v.alt_p
            self._exp_total.setText(f"{tot_b + tot_a} total")
            self._split_bar.set_counts(tot_b, tot_a)
            self._det_rows["best_val"].setText(str(tot_b))
            self._det_rows["best_sub"].setText(f"{v.best_l} landscape · {v.best_p} portrait")
            self._det_rows["alt_val"].setText(str(tot_a))
            for pl in self._strip_lbls:
                w = max(90, pl.width() or 140)
                pl.setPixmap(make_placeholder_thumb(w, 112, 6.0, dpr))
        else:
            self._det_id.setText("No selection")
            self._split_bar.set_counts(0, 0)

    def _on_export_csv(self) -> None:
        fp, _ = QFileDialog.getSaveFileName(self, "Export Processing History CSV", "processing_history.csv", "CSV Files (*.csv)")
        if not fp:
            return
        if _HAS_HISTORY_BACKEND and self._history is not None:
            if self._tab == "batches":
                self._history.export_batch_history_csv(Path(fp))
            else:
                self._history.export_csv(Path(fp))
        else:
            import csv
            with open(fp, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["Batch ID", "Date", "Status", "Completed", "Total", "Best", "Alt", "Active Sec"])
                for b in self._batches:
                    w.writerow([b.batch_id, b.started_at, b.status, b.completed_videos, b.total_videos, b.total_best, b.total_alt, int(b.active_sec)])
        QMessageBox.information(self, "Exported", f"History CSV exported to:\n{fp}")

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        for c in (self._left_card, self._right_card):
            c.set_tokens(tokens)
        self._title_lbl.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 26px; font-weight: 600;")
        for w in (self._tab_seg, self._refresh_btn, self._export_btn, self._search, self._status_cb, self._sort_cb, self._split_bar):
            w.set_tokens(tokens)
        self._render_rows()
        self._update_details()
