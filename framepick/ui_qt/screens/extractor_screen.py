"""Screen 01 — Extractor (locked visual reference: 01-Extractor.png).

Implements ONLY Screen 01 for Phase 1 while preserving all real extraction controls,
defaults (Auto Detect, Full scan, 5 photos, 1.5 s gap, 4K UHD 2x, Both, JPEG Q100),
and clean signal hooks to the single-window shell & BackendBridge.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from framepick.ui_qt.icons import render_svg_pixmap
from framepick.ui_qt.tokens import ThemeTokens, get_tokens
from framepick.ui_qt.widgets import (
    LinkButton,
    OutputFolderField,
    SecondaryButton,
    StudioCard,
    StudioCheckBox,
    StudioComboBox,
    StudioNumericInput,
    StudioProgressBar,
    StudioSegmentedControl,
    VideoItemData,
    VideoRowWidget,
)

VIDEO_FILTER = "Videos (*.mov *.mp4 *.m4v *.mkv *.avi *.mts *.m2ts);;All Files (*.*)"


class ExtractorScreen(QWidget):
    """Exact visual composition of approved 01-Extractor.png."""

    folder_status_requested = Signal()
    retry_failed_requested = Signal()
    review_gallery_requested = Signal()
    contact_sheet_requested = Signal()
    videos_changed = Signal(int)

    def __init__(self, *, tokens: Optional[ThemeTokens] = None, default_output: str = r"E:\FramePick\Output", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._videos: list[VideoItemData] = []
        self._row_widgets: list[VideoRowWidget] = []
        self._selected_index: int = 0
        self._adv_open: bool = False
        self._details_open: bool = False
        self._compact_mode: bool = False
        self._manual_roi: Optional[tuple[float, float, float, float]] = None
        self._custom_weights: Optional[dict[str, float]] = None

        self._build_ui(default_output)

    def _build_ui(self, default_output: str) -> None:
        t = self._tokens
        root = QVBoxLayout(self)
        root.setContentsMargins(t.outer_margin_x, t.content_top_gap, t.outer_margin_x, t.batch_bottom_gap)
        root.setSpacing(t.batch_top_gap)

        # ---- Top 2-Column Split (Source videos ~63.5% | Extraction settings ~36.5%) ----
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(t.card_gap)

        self._left_card = self._build_source_card()
        self._right_card = self._build_settings_card(default_output)

        top_row.addWidget(self._left_card, t.left_stretch)
        top_row.addWidget(self._right_card, t.right_stretch)
        root.addLayout(top_row, 1)

        # ---- Bottom Full-Width Batch Progress Card ----
        self._batch_card = self._build_batch_card()
        root.addWidget(self._batch_card, 0)
        self._refresh_svg_icons()

    def _build_source_card(self) -> StudioCard:
        t = self._tokens
        card = StudioCard(self, tokens=t, variant="standard")
        card.setMinimumWidth(520)

        lay = QVBoxLayout(card)
        lay.setContentsMargins(0, 14, 0, 16)
        lay.setSpacing(0)
        self._src_outer_lay = lay

        # Card header row
        hdr = QHBoxLayout()
        hdr.setContentsMargins(20, 0, 18, 0)
        hdr.setSpacing(12)

        self._src_title = QLabel("Source videos", card)
        self._src_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 26px; font-weight: 600;")
        hdr.addWidget(self._src_title)

        self._src_count_lbl = QLabel("0 videos", card)
        self._src_count_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 15px; font-weight: 400; padding-top: 5px;")
        hdr.addWidget(self._src_count_lbl)

        hdr.addStretch(1)

        self._add_folder_btn = SecondaryButton("Add folder", icon_left="folder", height=40, pad_x=18, font_px=15, tokens=t, parent=card)
        self._add_folder_btn.clicked.connect(self._on_add_folder)
        hdr.addWidget(self._add_folder_btn)

        self._add_videos_btn = SecondaryButton("Add videos", icon_left="play_outline", icon_right="chevron_down", height=40, pad_x=16, font_px=15, tokens=t, parent=card)
        self._add_videos_btn.clicked.connect(self._show_add_videos_menu)
        hdr.addWidget(self._add_videos_btn)
        lay.addLayout(hdr)

        # Breadcrumb + Clear list row (matched to reference Y=161..179)
        crumb_row = QHBoxLayout()
        crumb_row.setContentsMargins(24, 18, 24, 12)
        crumb_row.setSpacing(10)
        self._crumb_row_lay = crumb_row

        self._crumb_icon = QLabel(card)
        self._crumb_icon.setFixedSize(20, 20)
        crumb_row.addWidget(self._crumb_icon)

        self._crumb_lbl = QLabel("No folder selected", card)
        self._crumb_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 15px; font-weight: 400;")
        crumb_row.addWidget(self._crumb_lbl, 1)

        self._clear_btn = LinkButton("Clear list", font_px=15, tokens=t, parent=card)
        self._clear_btn.clicked.connect(self.clear_videos)
        crumb_row.addWidget(self._clear_btn)
        lay.addLayout(crumb_row)

        # Table column header bar (first row lands at reference Y=238!)
        col_hdr = QHBoxLayout()
        col_hdr.setContentsMargins(34, 4, 20, 8)
        col_hdr.setSpacing(20)
        self._col_hdr_lay = col_hdr

        self._col_video = QLabel("Video", card)
        self._col_video.setStyleSheet(f"color: {t.fg_primary}; font-size: 15px; font-weight: 600;")
        col_hdr.addWidget(self._col_video, 1)

        self._col_dur = QLabel("Duration", card)
        self._col_dur.setFixedWidth(116)
        self._col_dur.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._col_dur.setStyleSheet(f"color: {t.fg_primary}; font-size: 15px; font-weight: 600;")
        col_hdr.addWidget(self._col_dur)

        self._col_status = QLabel("Status", card)
        self._col_status.setFixedWidth(164)
        self._col_status.setContentsMargins(32, 0, 0, 0)
        self._col_status.setStyleSheet(f"color: {t.fg_primary}; font-size: 15px; font-weight: 600;")
        col_hdr.addWidget(self._col_status)
        lay.addLayout(col_hdr)

        # Header divider line
        self._table_div = QFrame(card)
        self._table_div.setFixedHeight(1)
        self._table_div.setStyleSheet(f"background-color: {t.border_row_divider}; border: none;")
        lay.addWidget(self._table_div)

        # Scrollable video list
        self._list_scroll = QScrollArea(card)
        self._list_scroll.setWidgetResizable(True)
        self._list_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list_host = QWidget()
        self._list_layout = QVBoxLayout(self._list_host)
        self._list_layout.setContentsMargins(0, 0, 0, 0)
        self._list_layout.setSpacing(0)
        self._list_scroll.setWidget(self._list_host)
        lay.addWidget(self._list_scroll, 1)

        # Bottom links row (Folder status | Retry failed only — clean open space above, matching reference)
        self._bottom_div = QFrame(card)
        self._bottom_div.setFixedHeight(1)
        self._bottom_div.setStyleSheet("background-color: transparent; border: none;")
        lay.addWidget(self._bottom_div)

        bot_row = QHBoxLayout()
        bot_row.setContentsMargins(24, 10, 20, 2)
        bot_row.setSpacing(16)

        self._folder_status_btn = LinkButton("Folder status", icon_left="folder", font_px=14, tokens=t, parent=card)
        self._folder_status_btn.clicked.connect(self.folder_status_requested)
        bot_row.addWidget(self._folder_status_btn)

        self._bot_sep = QFrame(card)
        self._bot_sep.setFixedSize(1, 18)
        self._bot_sep.setStyleSheet(f"background-color: {t.border_divider}; border: none;")
        bot_row.addWidget(self._bot_sep)

        self._retry_failed_btn = LinkButton("Retry failed only", icon_left="retry", font_px=14, tokens=t, parent=card)
        self._retry_failed_btn.clicked.connect(self.retry_failed_requested)
        bot_row.addWidget(self._retry_failed_btn)

        self._gallery_link = LinkButton("Review gallery", icon_left="eye", font_px=14, tokens=t, parent=card)
        self._gallery_link.clicked.connect(self.review_gallery_requested)
        bot_row.addWidget(self._gallery_link)

        self._sheet_link = LinkButton("Contact sheet", font_px=14, tokens=t, parent=card)
        self._sheet_link.clicked.connect(self.contact_sheet_requested)
        bot_row.addWidget(self._sheet_link)

        bot_row.addStretch(1)
        lay.addLayout(bot_row)

        self._rebuild_video_rows()
        return card

    def _build_settings_card(self, default_output: str) -> StudioCard:
        t = self._tokens
        card = StudioCard(self, tokens=t, variant="right")
        card.setMinimumWidth(400)

        outer_lay = QVBoxLayout(card)
        outer_lay.setContentsMargins(0, 0, 0, 0)
        outer_lay.setSpacing(0)

        # Scroll wrapper protects smaller heights (e.g., 1366x768) without clipping controls
        scroll = QScrollArea(card)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._settings_scroll = scroll

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(24, 16, 24, 16)
        lay.setSpacing(0)
        self._set_body_lay = lay

        # Section header: sliders icon + Extraction settings
        sh = QHBoxLayout()
        sh.setSpacing(14)
        self._set_icon = QLabel(body)
        self._set_icon.setFixedSize(25, 25)
        sh.addWidget(self._set_icon)
        self._set_title = QLabel("Extraction settings", body)
        self._set_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 25px; font-weight: 600;")
        sh.addWidget(self._set_title)
        sh.addStretch(1)
        lay.addLayout(sh)

        self._set_spacers: list[tuple[object, int, int]] = []  # (QSpacerItem, full_px, compact_px)

        def _add_sp(full_px: int, compact_px: int) -> None:
            from PySide6.QtWidgets import QSpacerItem, QSizePolicy as _SP
            sp = QSpacerItem(0, full_px, _SP.Policy.Minimum, _SP.Policy.Fixed)
            lay.addItem(sp)
            self._set_spacers.append((sp, full_px, compact_px))

        _add_sp(12, 6)
        self._set_div1 = QFrame(body)
        self._set_div1.setFixedHeight(1)
        self._set_div1.setStyleSheet(f"background-color: {t.border_divider}; border: none;")
        lay.addWidget(self._set_div1)
        _add_sp(16, 8)

        # Grid for aligned label | control rows (calibrated to reference Y=153..310)
        form1 = QGridLayout()
        form1.setContentsMargins(0, 0, 0, 0)
        form1.setHorizontalSpacing(14)
        form1.setVerticalSpacing(15)
        form1.setColumnMinimumWidth(0, 166)
        form1.setColumnStretch(1, 1)
        self._form1 = form1

        self._lbl_mode = QLabel("Photography mode", body)
        self._mode_cb = StudioComboBox(
            ["Auto Detect", "Portrait", "Couple", "Family Group", "Candid", "Movement", "Details", "Manual"],
            tokens=t,
            parent=body,
        )
        form1.addWidget(self._lbl_mode, 0, 0)
        form1.addWidget(self._mode_cb, 0, 1)

        self._lbl_analysis = QLabel("Analysis", body)
        self._analysis_seg = StudioSegmentedControl(
            [("Full scan", "full"), ("Fast scan", "fast")],
            initial="full",
            tokens=t,
            parent=body,
        )
        form1.addWidget(self._lbl_analysis, 1, 0)
        form1.addWidget(self._analysis_seg, 1, 1)

        self._lbl_ppv = QLabel("Photos per video", body)
        row_nums = QHBoxLayout()
        row_nums.setContentsMargins(0, 0, 0, 0)
        row_nums.setSpacing(14)
        self._count_spin = StudioNumericInput(value=5, minimum=1, maximum=50, step=1, decimals=0, tokens=t, parent=body)
        self._count_spin.setMinimumWidth(70)
        row_nums.addWidget(self._count_spin, 1)

        self._lbl_gap = QLabel("Min. gap", body)
        self._lbl_gap.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row_nums.addWidget(self._lbl_gap)

        self._gap_spin = StudioNumericInput(value=1.5, minimum=0.1, maximum=30.0, step=0.1, decimals=1, suffix=" s", tokens=t, parent=body)
        self._gap_spin.setMinimumWidth(78)
        row_nums.addWidget(self._gap_spin, 1)

        form1.addWidget(self._lbl_ppv, 2, 0)
        form1.addLayout(row_nums, 2, 1)
        lay.addLayout(form1)

        _add_sp(16, 10)
        self._set_div2 = QFrame(body)
        self._set_div2.setFixedHeight(1)
        self._set_div2.setStyleSheet(f"background-color: {t.border_divider}; border: none;")
        lay.addWidget(self._set_div2)
        _add_sp(12, 8)

        # Export section (matched to reference Y=350!)
        self._exp_title = QLabel("Export", body)
        self._exp_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 20px; font-weight: 600;")
        lay.addWidget(self._exp_title)
        _add_sp(12, 8)

        form2 = QGridLayout()
        form2.setContentsMargins(0, 0, 0, 0)
        form2.setHorizontalSpacing(14)
        form2.setVerticalSpacing(14)
        form2.setColumnMinimumWidth(0, 166)
        form2.setColumnStretch(1, 1)
        self._form2 = form2

        self._lbl_res = QLabel("Resolution", body)
        self._res_cb = StudioComboBox(
            ["4K UHD · 2× upscale", "Original Resolution", "Custom Resolution"],
            tokens=t,
            parent=body,
        )
        form2.addWidget(self._lbl_res, 0, 0)
        form2.addWidget(self._res_cb, 0, 1)

        self._lbl_orient = QLabel("Orientation", body)
        self._orient_seg = StudioSegmentedControl(
            [("Landscape", "landscape"), ("Portrait", "portrait"), ("Both", "both")],
            initial="both",
            tokens=t,
            parent=body,
        )
        form2.addWidget(self._lbl_orient, 1, 0)
        form2.addWidget(self._orient_seg, 1, 1)

        self._lbl_fmt = QLabel("Format", body)
        fmt_row = QHBoxLayout()
        fmt_row.setContentsMargins(0, 0, 0, 0)
        fmt_row.setSpacing(14)
        self._fmt_cb = StudioComboBox(["JPEG", "PNG"], tokens=t, parent=body)
        self._fmt_cb.setMinimumWidth(96)
        fmt_row.addWidget(self._fmt_cb, 1)

        self._lbl_quality = QLabel("Quality", body)
        self._lbl_quality.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        fmt_row.addWidget(self._lbl_quality)

        self._quality_spin = StudioNumericInput(value=100, minimum=85, maximum=100, step=1, decimals=0, tokens=t, parent=body)
        self._quality_spin.setMinimumWidth(76)
        fmt_row.addWidget(self._quality_spin, 1)

        form2.addWidget(self._lbl_fmt, 2, 0)
        form2.addLayout(fmt_row, 2, 1)
        lay.addLayout(form2)

        _add_sp(16, 10)
        self._set_div3 = QFrame(body)
        self._set_div3.setFixedHeight(1)
        self._set_div3.setStyleSheet(f"background-color: {t.border_divider}; border: none;")
        lay.addWidget(self._set_div3)
        _add_sp(12, 6)

        # Collapsible Advanced settings toggle (crisp white DemiBold matching approved reference)
        self._adv_toggle = LinkButton("Advanced settings", icon_left="chevron_right", font_px=16, tokens=t, parent=body)
        from PySide6.QtGui import QFont as _QF
        self._adv_toggle.set_text_style(color=t.fg_primary, weight=_QF.Weight.DemiBold)
        self._adv_toggle.clicked.connect(self._toggle_advanced)
        lay.addWidget(self._adv_toggle, 0, Qt.AlignmentFlag.AlignLeft)

        self._adv_panel = QWidget(body)
        adv_lay = QVBoxLayout(self._adv_panel)
        adv_lay.setContentsMargins(10, 10, 0, 6)
        adv_lay.setSpacing(10)
        self._sharpen_cb = StudioCheckBox("Subtle optical sharpening", tokens=t, parent=self._adv_panel)
        adv_lay.addWidget(self._sharpen_cb)
        adv_row = QHBoxLayout()
        adv_row.setSpacing(10)
        self._lbl_alt = QLabel("Alternative frames", self._adv_panel)
        self._lbl_alt.setStyleSheet(f"color: {t.fg_muted}; font-size: 13px;")
        adv_row.addWidget(self._lbl_alt)
        self._alt_spin = StudioNumericInput(value=3, minimum=0, maximum=10, step=1, decimals=0, height=34, tokens=t, parent=self._adv_panel)
        self._alt_spin.setFixedWidth(78)
        adv_row.addWidget(self._alt_spin)
        adv_row.addStretch(1)
        adv_lay.addLayout(adv_row)

        roi_row = QHBoxLayout()
        roi_row.setSpacing(8)
        self._roi_btn = SecondaryButton("Manual ROI", height=32, pad_x=12, font_px=13, tokens=t, parent=self._adv_panel)
        self._roi_btn.clicked.connect(self._on_open_roi)
        self._weights_btn = SecondaryButton("Custom Weights", height=32, pad_x=12, font_px=13, tokens=t, parent=self._adv_panel)
        self._weights_btn.clicked.connect(self._on_open_weights)
        self._roi_status_lbl = QLabel("Full frame (auto)", self._adv_panel)
        self._roi_status_lbl.setStyleSheet(f"color: {t.fg_muted}; font-size: 12px;")
        roi_row.addWidget(self._roi_btn)
        roi_row.addWidget(self._weights_btn)
        roi_row.addWidget(self._roi_status_lbl, 1)
        adv_lay.addLayout(roi_row)

        dim_row = QHBoxLayout()
        dim_row.setSpacing(8)
        cw_lbl = QLabel("Custom W×H", self._adv_panel)
        cw_lbl.setStyleSheet(f"color: {t.fg_muted}; font-size: 12px;")
        self._custom_w_spin = StudioNumericInput(value=3840, minimum=320, maximum=7680, step=16, decimals=0, height=32, tokens=t, parent=self._adv_panel)
        self._custom_w_spin.setFixedWidth(84)
        self._custom_h_spin = StudioNumericInput(value=2160, minimum=320, maximum=7680, step=16, decimals=0, height=32, tokens=t, parent=self._adv_panel)
        self._custom_h_spin.setFixedWidth(84)
        dim_row.addWidget(cw_lbl)
        dim_row.addWidget(self._custom_w_spin)
        dim_row.addWidget(self._custom_h_spin)
        dim_row.addStretch(1)
        adv_lay.addLayout(dim_row)

        self._adv_panel.setVisible(False)
        lay.addWidget(self._adv_panel)

        _add_sp(12, 6)
        self._set_div4 = QFrame(body)
        self._set_div4.setFixedHeight(1)
        self._set_div4.setStyleSheet(f"background-color: {t.border_divider}; border: none;")
        lay.addWidget(self._set_div4)
        _add_sp(14, 8)

        # Output folder (matched to reference Y=620!)
        self._lbl_output = QLabel("Output folder", body)
        self._lbl_output.setStyleSheet(f"color: {t.fg_secondary}; font-size: 16px; font-weight: 400;")
        lay.addWidget(self._lbl_output)
        _add_sp(8, 5)

        self._output_field = OutputFolderField(default_output, tokens=t, parent=body)
        self._output_field.browse_clicked.connect(self._on_browse_output)
        lay.addWidget(self._output_field)

        lay.addStretch(1)

        self._form_labels = [
            self._lbl_mode,
            self._lbl_analysis,
            self._lbl_ppv,
            self._lbl_gap,
            self._lbl_res,
            self._lbl_orient,
            self._lbl_fmt,
            self._lbl_quality,
            self._lbl_output,
        ]
        self._apply_label_styles()

        scroll.setWidget(body)
        outer_lay.addWidget(scroll)
        return card

    def _build_batch_card(self) -> StudioCard:
        t = self._tokens
        card = StudioCard(self, tokens=t, variant="standard")
        card.setFixedHeight(138)

        lay = QVBoxLayout(card)
        lay.setContentsMargins(22, 12, 22, 14)
        lay.setSpacing(4)
        self._batch_lay = lay

        r1 = QHBoxLayout()
        self._bp_title = QLabel("Batch progress", card)
        self._bp_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 22px; font-weight: 600;")
        r1.addWidget(self._bp_title)
        r1.addStretch(1)
        self._show_details_btn = LinkButton("Show details", icon_right="chevron_right", font_px=15, tokens=t, parent=card)
        self._show_details_btn.clicked.connect(self._toggle_details)
        r1.addWidget(self._show_details_btn)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        self._status_lbl = QLabel("Ready to process", card)
        self._status_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 17px; font-weight: 400;")
        r2.addWidget(self._status_lbl)
        r2.addStretch(1)
        self._progress_count_lbl = QLabel("0 of 0 videos", card)
        self._progress_count_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 17px; font-weight: 400;")
        r2.addWidget(self._progress_count_lbl)
        lay.addLayout(r2)

        lay.addSpacing(6)
        self._progress_bar = StudioProgressBar(height=t.progress_height, tokens=t, parent=card)
        lay.addWidget(self._progress_bar)

        self._details_lbl = QLabel("Paused: 00:00:00   ·   Sleep: 00:00:00   ·   Drive wait: 00:00:00   ·   Alternatives: 0L / 0P", card)
        self._details_lbl.setStyleSheet(f"color: {t.fg_muted}; font-size: 13px; padding-top: 6px;")
        self._details_lbl.setVisible(False)
        lay.addWidget(self._details_lbl)
        return card

    def _refresh_svg_icons(self) -> None:
        t = self._tokens
        dpr = max(1.0, self.devicePixelRatioF())
        self._crumb_icon.setPixmap(render_svg_pixmap("folder", 20, 20, t.fg_secondary, int(round(dpr * 100))))
        self._set_icon.setPixmap(render_svg_pixmap("sliders", 25, 25, t.fg_primary, int(round(dpr * 100))))

    def set_progress_state(self, fraction: float, status_text: str, count_text: str) -> None:
        """Update batch progress display cleanly (used by worker signals & verification states)."""
        self._progress_bar.set_value(fraction)
        self._status_lbl.setText(status_text)
        self._progress_count_lbl.setText(count_text)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        compact = self.height() < 780
        if compact != self._compact_mode:
            self._compact_mode = compact
            self._apply_density(compact)

    def _apply_density(self, compact: bool) -> None:
        """Responsive vertical rhythm: reference spacing on 1586x992, zero partial clipping on 1366x768."""
        from PySide6.QtWidgets import QSizePolicy as _SP
        for sp, full_px, comp_px in self._set_spacers:
            sp.changeSize(0, max(3, comp_px - 2) if compact else full_px, _SP.Policy.Minimum, _SP.Policy.Fixed)
        ctrl_h = 33 if compact else 40
        for ctrl in (self._mode_cb, self._analysis_seg, self._count_spin, self._gap_spin, self._res_cb, self._orient_seg, self._fmt_cb, self._quality_spin, self._output_field):
            ctrl.setFixedHeight(ctrl_h)
        if compact:
            self._src_outer_lay.setContentsMargins(0, 10, 0, 10)
            self._crumb_row_lay.setContentsMargins(20, 10, 20, 8)
            self._col_hdr_lay.setContentsMargins(24, 2, 16, 6)
            self._set_body_lay.setContentsMargins(18, 9, 20, 12)
            self._form1.setVerticalSpacing(6)
            self._form2.setVerticalSpacing(6)
            self._form1.setColumnMinimumWidth(0, 140)
            self._form2.setColumnMinimumWidth(0, 140)
            self._form1.setHorizontalSpacing(10)
            self._form2.setHorizontalSpacing(10)
            self._batch_card.setFixedHeight(114 if not self._details_open else 142)
            self._batch_lay.setContentsMargins(20, 9, 20, 10)
        else:
            self._src_outer_lay.setContentsMargins(0, 14, 0, 16)
            self._crumb_row_lay.setContentsMargins(24, 18, 24, 12)
            self._col_hdr_lay.setContentsMargins(34, 4, 20, 8)
            self._set_body_lay.setContentsMargins(24, 16, 24, 16)
            self._form1.setVerticalSpacing(15)
            self._form2.setVerticalSpacing(14)
            self._form1.setColumnMinimumWidth(0, 166)
            self._form2.setColumnMinimumWidth(0, 166)
            self._form1.setHorizontalSpacing(14)
            self._form2.setHorizontalSpacing(14)
            self._batch_card.setFixedHeight(138 if not self._details_open else 166)
            self._batch_lay.setContentsMargins(22, 12, 22, 14)
        self._set_body_lay.invalidate()
        self._reserve_scroll_gutter()
        for rw in self._row_widgets:
            rw.set_compact(compact)

    def _apply_label_styles(self) -> None:
        t = self._tokens
        fs = 14 if self._compact_mode else 16
        for lbl in self._form_labels:
            lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: {fs}px; font-weight: 400;")

    def _reserve_scroll_gutter(self) -> None:
        """Keep right-edge control borders clear of the vertical scrollbar when overflow occurs."""
        sb = self._settings_scroll.verticalScrollBar()
        right_pad = 22 if (sb is not None and sb.maximum() > 0) else (20 if self._compact_mode else 24)
        m = self._set_body_lay.contentsMargins()
        if m.right() != right_pad:
            self._set_body_lay.setContentsMargins(m.left(), m.top(), right_pad, m.bottom())

    # ------------------------------------------------------------------
    # Public API & Interactive Slots
    # ------------------------------------------------------------------
    def set_videos(self, items: list[VideoItemData], breadcrumb: str = "") -> None:
        self._videos = list(items)
        self._selected_index = 0 if self._videos else -1
        if breadcrumb:
            self._crumb_lbl.setText(breadcrumb)
        elif self._videos:
            p = Path(self._videos[0].path)
            self._crumb_lbl.setText(f"{p.parent.parent.name}  /  {p.parent.name}" if p.parent.parent.name else str(p.parent))
        else:
            self._crumb_lbl.setText("No folder selected")
        n = len(self._videos)
        self._src_count_lbl.setText(f"{n} video" if n == 1 else f"{n} videos")
        self._progress_count_lbl.setText(f"0 of {n} videos")
        self._rebuild_video_rows()
        self.videos_changed.emit(n)

    def clear_videos(self) -> None:
        self.set_videos([], "No folder selected")

    def output_folder(self) -> str:
        return self._output_field.text()

    def video_count(self) -> int:
        return len(self._videos)

    def video_paths(self) -> list[Path]:
        return [Path(v.path) for v in self._videos]

    def breadcrumb_text(self) -> str:
        return self._crumb_lbl.text()

    def build_extraction_config(self):
        """Construct a real backend ExtractionConfig from the current UI controls."""
        from framepick.config import (
            MODE_AUTO,
            ORIENT_BOTH,
            ORIENT_LANDSCAPE,
            ORIENT_PORTRAIT,
            RES_2X_UHD,
            RES_CUSTOM,
            RES_ORIGINAL,
            ExtractionConfig,
        )
        res_map = {
            "4K UHD · 2× upscale": RES_2X_UHD,
            "Original Resolution": RES_ORIGINAL,
            "Custom Resolution": RES_CUSTOM,
        }
        ori_map = {
            "both": ORIENT_BOTH,
            "landscape": ORIENT_LANDSCAPE,
            "portrait": ORIENT_PORTRAIT,
        }
        mode_txt = self._mode_cb.currentText()
        mode_val = MODE_AUTO if mode_txt == "Auto Detect" else mode_txt
        return ExtractionConfig(
            output_dir=Path(self._output_field.text().strip() or r"E:\FramePick\Output"),
            mode=mode_val,
            num_best=self._count_spin.int_value(),
            num_alternatives=self._alt_spin.int_value(),
            min_time_sep_sec=self._gap_spin.value(),
            analysis_mode=self._analysis_seg.value(),
            export_format=self._fmt_cb.currentText().lower(),
            jpeg_quality=self._quality_spin.int_value(),
            output_resolution_mode=res_map.get(self._res_cb.currentText(), RES_2X_UHD),
            custom_width=self._custom_w_spin.int_value(),
            custom_height=self._custom_h_spin.int_value(),
            subtle_sharpen=bool(self._sharpen_cb.isChecked()),
            export_orientation=ori_map.get(self._orient_seg.value(), ORIENT_BOTH),
            manual_roi=self._manual_roi,
            custom_weights=self._custom_weights,
        )

    def _on_open_roi(self) -> None:
        from PySide6.QtWidgets import QMessageBox
        if not self._videos:
            QMessageBox.information(self, "Add Video First", "Add a source video first to draw a foreground ROI.")
            return
        from framepick.ui_qt.dialogs import ROISelectorDialog
        dlg = ROISelectorDialog(self, Path(self._videos[0].path), self._manual_roi, tokens=self._tokens)
        if dlg.exec() and dlg.applied:
            self._manual_roi = dlg.roi
            self._roi_status_lbl.setText("Custom ROI set" if dlg.roi else "Full frame (auto)")

    def _on_open_weights(self) -> None:
        from framepick.config import MODE_WEIGHTS
        from framepick.ui_qt.dialogs import WeightsDialog
        base = self._custom_weights or MODE_WEIGHTS.get(self._mode_cb.currentText(), MODE_WEIGHTS.get("Portrait", {}))
        dlg = WeightsDialog(self, dict(base), tokens=self._tokens)
        if dlg.exec() and dlg.result_weights:
            self._custom_weights = dlg.result_weights
            self._mode_cb.setCurrentText("Manual")

    def _rebuild_video_rows(self) -> None:
        while self._list_layout.count():
            it = self._list_layout.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
        self._row_widgets.clear()

        if not self._videos:
            empty = QLabel("Click 'Add folder' or 'Add videos' to select source footage.", self._list_host)
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setStyleSheet(f"color: {self._tokens.fg_muted}; font-size: 14px; padding: 60px;")
            self._list_layout.addWidget(empty)
            self._list_layout.addStretch(1)
            return

        total = len(self._videos)
        for i, item in enumerate(self._videos):
            rw = VideoRowWidget(
                i,
                item,
                selected=(i == self._selected_index),
                show_divider=(i < total - 1),
                tokens=self._tokens,
                parent=self._list_host,
            )
            rw.set_compact(self._compact_mode)
            rw.clicked.connect(self._on_row_clicked)
            self._list_layout.addWidget(rw)
            self._row_widgets.append(rw)
        self._list_layout.addStretch(1)

    def _on_row_clicked(self, idx: int) -> None:
        self._selected_index = idx
        for i, rw in enumerate(self._row_widgets):
            rw.set_selected(i == idx)

    def _toggle_advanced(self) -> None:
        self._adv_open = not self._adv_open
        self._adv_panel.setVisible(self._adv_open)
        self._adv_toggle._icon_left = "chevron_down" if self._adv_open else "chevron_right"
        self._adv_toggle.update()
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, self._reserve_scroll_gutter)

    def _toggle_details(self) -> None:
        self._details_open = not self._details_open
        self._details_lbl.setVisible(self._details_open)
        self._show_details_btn.set_icon_right("chevron_down" if self._details_open else "chevron_right")
        self._apply_density(self._compact_mode)

    def _on_add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Source Video Folder")
        if not folder:
            return
        from framepick.pipeline import discover_videos
        vids = discover_videos([folder])
        items = [VideoItemData(path=str(v), filename=v.name, resolution_text="Video", duration_text="--:--", status="Ready") for v in vids]
        self.set_videos(items, str(folder))

    def _show_add_videos_menu(self) -> None:
        menu = QMenu(self)
        act_one = QAction("Select Single Video...", menu)
        act_many = QAction("Select Multiple Videos...", menu)
        act_one.triggered.connect(self._on_add_single_video)
        act_many.triggered.connect(self._on_add_multiple_videos)
        menu.addAction(act_one)
        menu.addAction(act_many)
        menu.exec(self._add_videos_btn.mapToGlobal(self._add_videos_btn.rect().bottomLeft()))

    def _on_add_single_video(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "Select Video", "", VIDEO_FILTER)
        if fp:
            p = Path(fp)
            self.set_videos(self._videos + [VideoItemData(path=str(p), filename=p.name, resolution_text="Video", duration_text="--:--", status="Ready")])

    def _on_add_multiple_videos(self) -> None:
        fps, _ = QFileDialog.getOpenFileNames(self, "Select Videos", "", VIDEO_FILTER)
        if fps:
            extra = [VideoItemData(path=fp, filename=Path(fp).name, resolution_text="Video", duration_text="--:--", status="Ready") for fp in fps]
            self.set_videos(self._videos + extra)

    def _on_browse_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder", self._output_field.text())
        if folder:
            self._output_field.set_text(folder)

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        for card in (self._left_card, self._right_card, self._batch_card):
            card.set_tokens(tokens)
        self._src_title.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 26px; font-weight: 600;")
        self._src_count_lbl.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 15px; font-weight: 400; padding-top: 5px;")
        self._crumb_lbl.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 15px; font-weight: 400;")
        self._set_title.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 25px; font-weight: 600;")
        self._exp_title.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 20px; font-weight: 600;")
        self._bp_title.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 22px; font-weight: 600;")
        self._status_lbl.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 17px; font-weight: 400;")
        self._progress_count_lbl.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 17px; font-weight: 400;")
        self._details_lbl.setStyleSheet(f"color: {tokens.fg_muted}; font-size: 13px; padding-top: 6px;")
        self._apply_label_styles()
        for div in (self._table_div, self._bot_sep, self._set_div1, self._set_div2, self._set_div3, self._set_div4):
            div.setStyleSheet(f"background-color: {tokens.border_divider}; border: none;")
        self._bottom_div.setStyleSheet("background-color: transparent; border: none;")
        from PySide6.QtGui import QFont as _QF
        self._adv_toggle.set_text_style(color=tokens.fg_primary, weight=_QF.Weight.DemiBold)
        for btn in (self._add_folder_btn, self._add_videos_btn, self._clear_btn, self._folder_status_btn, self._retry_failed_btn, self._gallery_link, self._sheet_link, self._adv_toggle, self._show_details_btn, self._roi_btn, self._weights_btn):
            btn.set_tokens(tokens)
        for ctrl in (self._mode_cb, self._analysis_seg, self._count_spin, self._gap_spin, self._res_cb, self._orient_seg, self._fmt_cb, self._quality_spin, self._sharpen_cb, self._alt_spin, self._custom_w_spin, self._custom_h_spin, self._output_field, self._progress_bar):
            ctrl.set_tokens(tokens)
        for rw in self._row_widgets:
            rw.set_tokens(tokens)
        self._refresh_svg_icons()
