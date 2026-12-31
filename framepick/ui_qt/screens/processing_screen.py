"""Screen 06 — Active Processing (approved reference: 06-Active-Processing.png).

Nested inside the Extractor tab QStackedWidget. Shows live throttled frame preview,
current video progress bar, Processing queue with real-time status icons, Best / L-P
counters, optional Drive Disconnection recovery banner (Retry / Change Source / Skip /
Cancel), full-width Batch progress bar with expandable Show details drawer, and the
5-column KPI strip (Videos completed, Frames analyzed, Speed, Active time, Est. remaining).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from framepick.ui_qt.icons import make_placeholder_thumb, make_rounded_pixmap, render_svg_pixmap
from framepick.ui_qt.tokens import ThemeTokens, get_tokens
from framepick.ui_qt.widgets import (
    LinkButton,
    SecondaryButton,
    StudioCard,
    StudioProgressBar,
)


def _fmt_hms(sec: Optional[float]) -> str:
    if sec is None or sec < 0:
        return "--:--:--"
    total = int(round(sec))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


@dataclass
class QueueItemState:
    filename: str
    status: str = "Pending"  # Pending | Processing | Completed | Failed | Interrupted
    thumb: Optional[QPixmap] = None


class _QueueRowWidget(QFrame):
    def __init__(self, item: QueueItemState, *, tokens: ThemeTokens, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._item = item
        self._tokens = tokens
        self.setFixedHeight(62)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 5, 14, 5)
        lay.setSpacing(12)

        th = QLabel(self)
        th.setFixedSize(98, 48)
        dpr = max(1.0, self.devicePixelRatioF())
        th.setPixmap(make_rounded_pixmap(item.thumb, 98, 48, 5.0, dpr) if (item.thumb and not item.thumb.isNull()) else make_placeholder_thumb(98, 48, 5.0, dpr))
        lay.addWidget(th)

        nl = QLabel(item.filename, self)
        nl.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 15px; font-weight: 600;")
        lay.addWidget(nl, 1)

        ic = QLabel(self)
        ic.setFixedSize(18, 18)
        st_l = item.status.lower()
        if "complete" in st_l:
            ic_name, col = "check_circle", tokens.status_ready_dot
        elif "process" in st_l:
            ic_name, col = "retry", tokens.status_info
        elif "fail" in st_l:
            ic_name, col = "alert_circle", tokens.status_danger
        elif "interrupt" in st_l or "wait" in st_l:
            ic_name, col = "pause_circle", tokens.status_warning
        else:
            ic_name, col = "clock", tokens.fg_muted
        ic.setPixmap(render_svg_pixmap(ic_name, 18, 18, col, int(round(dpr * 100))))
        lay.addWidget(ic)

        sl = QLabel(item.status, self)
        sl.setFixedWidth(88)
        sl.setStyleSheet(f"color: {col}; font-size: 14px; font-weight: 500;")
        lay.addWidget(sl)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        if self._item.status == "Processing":
            p.fillRect(self.rect().adjusted(2, 1, -2, -1), QColor(t.bg_row_selected))
            p.setPen(QColor(t.border_row_selected))
            p.drawRect(self.rect().adjusted(2, 1, -3, -2))
        p.setPen(QColor(t.border_row_divider))
        p.drawLine(14, self.height() - 1, self.width() - 14, self.height() - 1)
        p.end()


class ActiveProcessingScreen(QWidget):
    """Nested Active Processing screen matching 06-Active-Processing.png."""

    drive_retry_requested = Signal()
    drive_change_source_requested = Signal()
    drive_skip_requested = Signal()
    drive_cancel_requested = Signal()
    review_gallery_requested = Signal()

    def __init__(self, *, tokens: Optional[ThemeTokens] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._queue: list[QueueItemState] = []
        self._details_open = False
        self._last_preview_pm: Optional[QPixmap] = None
        self._build_ui()

    def _build_ui(self) -> None:
        t = self._tokens
        root = QVBoxLayout(self)
        root.setContentsMargins(t.outer_margin_x + 4, 12, t.outer_margin_x + 4, 12)
        root.setSpacing(12)

        # Header row
        top = QHBoxLayout()
        top.setSpacing(12)
        self._title_lbl = QLabel("Processing videos", self)
        self._title_lbl.setStyleSheet(f"color: {t.fg_primary}; font-size: 26px; font-weight: 600;")
        top.addWidget(self._title_lbl)

        self._run_dot = QLabel(self)
        self._run_dot.setFixedSize(10, 10)
        self._run_dot.setStyleSheet(f"background-color: {t.status_info}; border-radius: 5px;")
        top.addWidget(self._run_dot)

        self._state_lbl = QLabel("Running", self)
        self._state_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 16px;")
        top.addWidget(self._state_lbl)
        top.addStretch(1)

        self._crumb_ic = QLabel(self)
        self._crumb_ic.setFixedSize(18, 18)
        top.addWidget(self._crumb_ic)
        self._crumb_lbl = QLabel("", self)
        self._crumb_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 15px;")
        top.addWidget(self._crumb_lbl)
        root.addLayout(top)

        # Hidden-by-default Drive Disconnection Recovery Banner
        self._drive_bar = QFrame(self)
        self._drive_bar.setStyleSheet(f"background-color: #3a2b10; border: 1px solid {t.status_warning}; border-radius: 8px;")
        dbl = QHBoxLayout(self._drive_bar)
        dbl.setContentsMargins(14, 8, 14, 8)
        dbl.setSpacing(10)
        self._drive_msg = QLabel("", self._drive_bar)
        self._drive_msg.setStyleSheet("color: #fde68a; font-size: 13px; font-weight: 500; border: none;")
        dbl.addWidget(self._drive_msg, 1)
        for lbl, sig in (
            ("Retry", self.drive_retry_requested),
            ("Change Source", self.drive_change_source_requested),
            ("Skip Video", self.drive_skip_requested),
            ("Cancel", self.drive_cancel_requested),
        ):
            b = SecondaryButton(lbl, height=30, pad_x=12, font_px=13, tokens=t, parent=self._drive_bar)
            b.clicked.connect(sig)
            dbl.addWidget(b)
        self._drive_bar.setVisible(False)
        root.addWidget(self._drive_bar)

        # Top split (~58% live preview | ~42% queue + totals)
        mid = QHBoxLayout()
        mid.setSpacing(14)

        self._cur_card = StudioCard(self, tokens=t, variant="standard")
        cl = QVBoxLayout(self._cur_card)
        cl.setContentsMargins(18, 14, 18, 14)
        cl.setSpacing(10)

        ch = QHBoxLayout()
        self._cur_title = QLabel("Current video", self._cur_card)
        self._cur_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 20px; font-weight: 600;")
        self._cur_pos = QLabel("0 of 0", self._cur_card)
        self._cur_pos.setStyleSheet(f"color: {t.fg_secondary}; font-size: 16px;")
        ch.addWidget(self._cur_title)
        ch.addStretch(1)
        ch.addWidget(self._cur_pos)
        cl.addLayout(ch)

        self._preview_lbl = QLabel("Waiting for first decoded frame...", self._cur_card)
        self._preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_lbl.setMinimumSize(420, 260)
        self._preview_lbl.setStyleSheet(f"background-color: #121418; color: {t.fg_muted}; border-radius: 8px; font-size: 14px;")
        cl.addWidget(self._preview_lbl, 1)

        fn_row = QHBoxLayout()
        self._cur_name = QLabel("—", self._cur_card)
        self._cur_name.setStyleSheet(f"color: {t.fg_primary}; font-size: 18px; font-weight: 600;")
        self._cur_pct = QLabel("0%", self._cur_card)
        self._cur_pct.setStyleSheet(f"color: {t.fg_primary}; font-size: 18px; font-weight: 600;")
        fn_row.addWidget(self._cur_name)
        fn_row.addStretch(1)
        fn_row.addWidget(self._cur_pct)
        cl.addLayout(fn_row)

        self._cur_bar = StudioProgressBar(height=14, tokens=t, parent=self._cur_card)
        cl.addWidget(self._cur_bar)

        sub_row = QHBoxLayout()
        self._cur_frames = QLabel("0 of 0 frames", self._cur_card)
        self._cur_frames.setStyleSheet(f"color: {t.fg_muted}; font-size: 14px;")
        self._cur_mode = QLabel("Auto Detect", self._cur_card)
        self._cur_mode.setStyleSheet(f"color: {t.fg_muted}; font-size: 14px;")
        sub_row.addWidget(self._cur_frames)
        sub_row.addStretch(1)
        sub_row.addWidget(self._cur_mode)
        cl.addLayout(sub_row)
        mid.addWidget(self._cur_card, 58)

        self._q_card = StudioCard(self, tokens=t, variant="right")
        ql = QVBoxLayout(self._q_card)
        ql.setContentsMargins(0, 14, 0, 14)
        ql.setSpacing(8)

        qh = QHBoxLayout()
        qh.setContentsMargins(18, 0, 18, 0)
        self._q_title = QLabel("Processing queue", self._q_card)
        self._q_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 20px; font-weight: 600;")
        self._q_cnt = QLabel("0 videos", self._q_card)
        self._q_cnt.setStyleSheet(f"color: {t.fg_muted}; font-size: 14px;")
        qh.addWidget(self._q_title)
        qh.addStretch(1)
        qh.addWidget(self._q_cnt)
        ql.addLayout(qh)

        self._q_scroll = QScrollArea(self._q_card)
        self._q_scroll.setWidgetResizable(True)
        self._q_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._q_host = QWidget()
        self._q_lay = QVBoxLayout(self._q_host)
        self._q_lay.setContentsMargins(0, 0, 0, 0)
        self._q_lay.setSpacing(0)
        self._q_scroll.setWidget(self._q_host)
        ql.addWidget(self._q_scroll, 1)

        div_q = QFrame(self._q_card)
        div_q.setFixedHeight(1)
        div_q.setStyleSheet(f"background-color: {t.border_divider};")
        ql.addWidget(div_q)

        # Best photos | Landscape / Portrait summary
        tot_r = QHBoxLayout()
        tot_r.setContentsMargins(20, 4, 20, 2)
        c1 = QVBoxLayout()
        c1.addWidget(QLabel("Best photos", self._q_card))
        self._best_lbl = QLabel("0", self._q_card)
        self._best_lbl.setStyleSheet(f"color: {t.fg_primary}; font-size: 26px; font-weight: 600;")
        c1.addWidget(self._best_lbl)
        tot_r.addLayout(c1, 1)
        sep_t = QFrame(self._q_card)
        sep_t.setFixedSize(1, 44)
        sep_t.setStyleSheet(f"background-color: {t.border_divider};")
        tot_r.addWidget(sep_t)
        tot_r.addSpacing(16)
        c2 = QVBoxLayout()
        c2.addWidget(QLabel("Landscape / Portrait", self._q_card))
        self._lp_lbl = QLabel("0 / 0", self._q_card)
        self._lp_lbl.setStyleSheet(f"color: {t.fg_primary}; font-size: 26px; font-weight: 600;")
        c2.addWidget(self._lp_lbl)
        tot_r.addLayout(c2, 1)
        ql.addLayout(tot_r)

        mid.addWidget(self._q_card, 42)
        root.addLayout(mid, 1)

        # Bottom Batch Progress + 5-column KPI strip
        self._bp_card = StudioCard(self, tokens=t, variant="standard")
        bl = QVBoxLayout(self._bp_card)
        bl.setContentsMargins(20, 12, 20, 14)
        bl.setSpacing(10)

        bh = QHBoxLayout()
        self._bp_title = QLabel("Batch progress", self._bp_card)
        self._bp_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 22px; font-weight: 600;")
        self._bp_pct = QLabel("0%", self._bp_card)
        self._bp_pct.setStyleSheet(f"color: {t.accent_top}; font-size: 22px; font-weight: 600;")
        bh.addWidget(self._bp_title)
        bh.addSpacing(12)
        bh.addWidget(self._bp_pct)
        bh.addStretch(1)
        self._det_btn = LinkButton("Show details", icon_right="chevron_right", font_px=14, tokens=t, parent=self._bp_card)
        self._det_btn.clicked.connect(self._toggle_details)
        bh.addWidget(self._det_btn)
        bl.addLayout(bh)

        self._bp_bar = StudioProgressBar(height=18, tokens=t, parent=self._bp_card)
        bl.addWidget(self._bp_bar)

        self._det_lbl = QLabel("Paused: 00:00:00  ·  Sleep: 00:00:00  ·  Drive wait: 00:00:00  ·  Alternatives: 0L / 0P", self._bp_card)
        self._det_lbl.setStyleSheet(f"color: {t.fg_muted}; font-size: 13px;")
        self._det_lbl.setVisible(False)
        bl.addWidget(self._det_lbl)

        kpis = QHBoxLayout()
        kpis.setSpacing(14)
        self._kpis: dict[str, QLabel] = {}
        for i, (key, title, init) in enumerate((
            ("videos", "Videos completed", "0 / 0"),
            ("frames", "Frames analyzed", "0"),
            ("speed", "Speed", "0.0 FPS"),
            ("active", "Active time", "00:00:00"),
            ("eta", "Est. remaining", "--:--:--"),
        )):
            if i > 0:
                sp = QFrame(self._bp_card)
                sp.setFixedSize(1, 42)
                sp.setStyleSheet(f"background-color: {t.border_divider};")
                kpis.addWidget(sp)
            col = QVBoxLayout()
            col.setSpacing(1)
            tl = QLabel(title, self._bp_card)
            tl.setStyleSheet(f"color: {t.fg_muted}; font-size: 13px;")
            vl = QLabel(init, self._bp_card)
            vl.setStyleSheet(f"color: {t.fg_primary}; font-size: 20px; font-weight: 600;")
            self._kpis[key] = vl
            col.addWidget(tl)
            col.addWidget(vl)
            kpis.addLayout(col, 1)
        bl.addLayout(kpis)
        root.addWidget(self._bp_card)
        self._refresh_icons()

    def _refresh_icons(self) -> None:
        dpr = max(1.0, self.devicePixelRatioF())
        self._crumb_ic.setPixmap(render_svg_pixmap("folder", 18, 18, self._tokens.fg_secondary, int(round(dpr * 100))))

    def set_queue(self, items: list[QueueItemState], breadcrumb: str = "") -> None:
        self._queue = list(items)
        self._crumb_lbl.setText(breadcrumb)
        self._q_cnt.setText(f"{len(items)} videos")
        self._render_queue()

    def update_queue_status(self, filename: str, status: str) -> None:
        for it in self._queue:
            if it.filename == filename:
                it.status = status
                break
        self._render_queue()

    def _render_queue(self) -> None:
        while self._q_lay.count():
            it = self._q_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        for q in self._queue:
            self._q_lay.addWidget(_QueueRowWidget(q, tokens=self._tokens, parent=self._q_host))
        self._q_lay.addStretch(1)

    def set_preview_frame(self, rgb_small: np.ndarray, video_name: str = "", frame_index: int = 0) -> None:
        if rgb_small is None or rgb_small.size == 0:
            return
        h, w, _ = rgb_small.shape
        c = np.ascontiguousarray(rgb_small, dtype=np.uint8)
        qi = QImage(c.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._last_preview_pm = QPixmap.fromImage(qi)
        self._rescale_preview()
        if video_name:
            self._cur_name.setText(video_name)

    def _rescale_preview(self) -> None:
        if self._last_preview_pm is None or self._last_preview_pm.isNull():
            return
        pw = max(320, self._preview_lbl.width() - 4)
        ph = max(200, self._preview_lbl.height() - 4)
        self._preview_lbl.setPixmap(self._last_preview_pm.scaled(pw, ph, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, self._rescale_preview)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale_preview()

    def set_state_label(self, text: str, kind: str = "running") -> None:
        t = self._tokens
        self._state_lbl.setText(text)
        col = t.status_info if kind == "running" else (t.status_warning if kind == "paused" else (t.status_danger if kind == "error" else t.status_ready_dot))
        self._run_dot.setStyleSheet(f"background-color: {col}; border-radius: 5px;")

    def set_drive_alert(self, msg: str) -> None:
        self._drive_msg.setText(msg)
        self._drive_bar.setVisible(bool(msg))

    def apply_progress(
        self,
        *,
        video_idx: int,
        total_videos: int,
        video_name: str,
        cur_frame: int,
        total_frames: int,
        mode_text: str,
        batch_frac: float,
        videos_done: int,
        frames_analyzed: int,
        fps: float,
        active_sec: float,
        eta_sec: Optional[float],
        best_l: int,
        best_p: int,
        alt_l: int = 0,
        alt_p: int = 0,
        paused_sec: float = 0.0,
        sleep_sec: float = 0.0,
        drive_wait_sec: float = 0.0,
    ) -> None:
        self._cur_pos.setText(f"{video_idx} of {total_videos}")
        self._cur_name.setText(video_name)
        cf = (cur_frame / float(max(1, total_frames))) if total_frames > 0 else 0.0
        self._cur_pct.setText(f"{int(round(cf * 100))}%")
        self._cur_bar.set_value(cf)
        self._cur_frames.setText(f"{cur_frame:,} of {total_frames:,} frames")
        self._cur_mode.setText(mode_text)
        self._bp_pct.setText(f"{int(round(batch_frac * 100))}%")
        self._bp_bar.set_value(batch_frac)
        self._kpis["videos"].setText(f"{videos_done} / {total_videos}")
        self._kpis["frames"].setText(f"{frames_analyzed:,}")
        self._kpis["speed"].setText(f"{fps:.1f} FPS")
        self._kpis["active"].setText(_fmt_hms(active_sec))
        self._kpis["eta"].setText(_fmt_hms(eta_sec))
        self._best_lbl.setText(str(best_l + best_p))
        self._lp_lbl.setText(f"{best_l} / {best_p}")
        self._det_lbl.setText(
            f"Paused: {_fmt_hms(paused_sec)}  ·  Sleep: {_fmt_hms(sleep_sec)}  ·  "
            f"Drive wait: {_fmt_hms(drive_wait_sec)}  ·  Alternatives: {alt_l}L / {alt_p}P"
        )

    def _toggle_details(self) -> None:
        self._details_open = not self._details_open
        self._det_lbl.setVisible(self._details_open)
        self._det_btn.set_icon_right("chevron_down" if self._details_open else "chevron_right")

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        for c in (self._cur_card, self._q_card, self._bp_card):
            c.set_tokens(tokens)
        self._cur_bar.set_tokens(tokens)
        self._bp_bar.set_tokens(tokens)
        self._det_btn.set_tokens(tokens)
        self._refresh_icons()
        self._render_queue()
