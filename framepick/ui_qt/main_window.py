"""Unified single-window PySide6 (Qt 6) shell connecting all 6 FramePick AI screens.

Screens inside ONE persistent QMainWindow + QStackedWidget:
  - Tab 1 (Extractor): nested stack of
      * Screen 01: ExtractorScreen (01-Extractor.png)
      * Screen 06: ActiveProcessingScreen (06-Active-Processing.png)
      * Screen 05: ReviewGalleryScreen (05-Review-Gallery.png)
  - Tab 2 (AI Photo Enhancer): Screen 02 EnhancerScreen (02-AI-Photo-Enhancer.png)
  - Tab 3 (Video Tracker): Screen 03 VideoTrackerScreen (03-Video-Tracker.png)
  - Tab 4 (History): Screen 04 HistoryScreen (04-Processing-History.png)

Zero placeholder screens, zero dummy buttons. Switching tabs preserves all selections,
settings, progress, filters, and loaded images.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QUrl, Qt
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from framepick.ui_qt.backend_bridge import BackendBridge
from framepick.ui_qt.dialogs import (
    BulkDuplicateSummaryDialog,
    IncompleteBatchRecoveryDialog,
    SingleDuplicateDialog,
)
from framepick.ui_qt.icons import render_svg_pixmap
from framepick.ui_qt.qss import build_stylesheet
from framepick.ui_qt.screens.enhancer_screen import EnhancerScreen
from framepick.ui_qt.screens.extractor_screen import ExtractorScreen
from framepick.ui_qt.screens.gallery_screen import GalleryFrameData, ReviewGalleryScreen
from framepick.ui_qt.screens.history_screen import HistoryScreen
from framepick.ui_qt.screens.processing_screen import ActiveProcessingScreen, QueueItemState
from framepick.ui_qt.screens.tracker_screen import VideoTrackerScreen
from framepick.ui_qt.tokens import THEME_ORDER, ThemeTokens, get_tokens
from framepick.ui_qt.widgets import (
    HeaderNavTab,
    PrimaryGlowButton,
    SecondaryButton,
    ThemePillButton,
    VideoItemData,
)


def apply_windows_dark_titlebar(hwnd: int, caption_hex: str = "#191b1f") -> None:
    if sys.platform != "win32":
        return
    try:
        dwmapi = ctypes.windll.dwmapi
        val = ctypes.c_int(1)
        dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), 20, ctypes.byref(val), ctypes.sizeof(val))
        h = caption_hex.lstrip("#")
        if len(h) == 6:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            colorref = ctypes.c_int((b << 16) | (g << 8) | r)
            dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), 35, ctypes.byref(colorref), ctypes.sizeof(colorref))
    except Exception:
        pass


class FramePickMainWindow(QMainWindow):
    """Complete unified FramePick AI PySide6 desktop application (all 6 screens)."""

    def __init__(
        self,
        *,
        theme_name: str = "Obsidian Studio",
        default_output: str = r"E:\FramePick\Output",
        history_db_path: Optional[Path] = None,
        check_recovery: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = get_tokens(theme_name)
        self._current_tab = "extractor"
        self._extractor_subview = "idle"  # idle | processing | gallery
        self._last_contact_sheet: Optional[Path] = None
        self._last_results: list = []

        self._history = None
        if history_db_path is not None:
            try:
                from framepick.history import ProcessingHistoryStore
                self._history = ProcessingHistoryStore(history_db_path)
            except Exception:
                self._history = None

        self.bridge = BackendBridge(history_db_path=history_db_path, parent=self)

        self.setWindowTitle("FramePick AI — by 6A Solutions")
        self.setMinimumSize(1024, 680)
        self.resize(1586, 992)

        central = QWidget(self)
        central.setObjectName("RootCanvas")
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- Persistent Header ----
        self._header = self._build_header()
        root.addWidget(self._header)

        self._hdr_div = QFrame(central)
        self._hdr_div.setFixedHeight(1)
        root.addWidget(self._hdr_div)

        # ---- Top-level 4-Tab QStackedWidget ----
        self._stack = QStackedWidget(central)

        # Tab 1: Nested Extractor stack (Screens 01, 06, 05)
        self._ext_stack = QStackedWidget(self._stack)
        self.extractor_screen = ExtractorScreen(tokens=self._tokens, default_output=default_output, parent=self._ext_stack)
        self.processing_screen = ActiveProcessingScreen(tokens=self._tokens, parent=self._ext_stack)
        self.gallery_screen = ReviewGalleryScreen(tokens=self._tokens, parent=self._ext_stack)
        self._ext_indices = {
            "idle": self._ext_stack.addWidget(self.extractor_screen),
            "processing": self._ext_stack.addWidget(self.processing_screen),
            "gallery": self._ext_stack.addWidget(self.gallery_screen),
        }

        # Tabs 2, 3, 4
        self.enhancer_screen = EnhancerScreen(tokens=self._tokens, default_output=default_output, probe_hardware=False, parent=self._stack)
        self.tracker_screen = VideoTrackerScreen(history_store=self._history, tokens=self._tokens, parent=self._stack)
        self.history_screen = HistoryScreen(history_store=self._history, tokens=self._tokens, parent=self._stack)

        self._tab_indices = {
            "extractor": self._stack.addWidget(self._ext_stack),
            "enhancer": self._stack.addWidget(self.enhancer_screen),
            "tracker": self._stack.addWidget(self.tracker_screen),
            "history": self._stack.addWidget(self.history_screen),
        }
        root.addWidget(self._stack, 1)

        # ---- Persistent Contextual Footer ----
        self._ftr_div = QFrame(central)
        self._ftr_div.setFixedHeight(1)
        root.addWidget(self._ftr_div)

        self._footer = self._build_footer()
        root.addWidget(self._footer)

        # ---- Connect Signals ----
        self.extractor_screen.folder_status_requested.connect(self._open_tracker_for_current)
        self.extractor_screen.retry_failed_requested.connect(self._on_retry_failed_shortcut)
        self.extractor_screen.review_gallery_requested.connect(lambda: self.show_extractor_subview("gallery"))
        self.extractor_screen.contact_sheet_requested.connect(self._open_contact_sheet)
        self.enhancer_screen.footer_state_changed.connect(self._sync_footer)
        self.tracker_screen.footer_state_changed.connect(self._sync_footer)
        self.tracker_screen.process_videos_requested.connect(self._on_tracker_queue_videos)
        self.history_screen.footer_state_changed.connect(self._sync_footer)
        self.gallery_screen.back_requested.connect(lambda: self.show_extractor_subview("idle"))
        self.gallery_screen.selection_changed.connect(lambda _n: self._sync_footer())
        self.processing_screen.drive_retry_requested.connect(self.bridge.drive_retry)
        self.processing_screen.drive_change_source_requested.connect(self._on_drive_change_source)
        self.processing_screen.drive_skip_requested.connect(self.bridge.drive_skip)
        self.processing_screen.drive_cancel_requested.connect(self.bridge.cancel)
        self.processing_screen.review_gallery_requested.connect(lambda: self.show_extractor_subview("gallery"))

        self.bridge.progress_updated.connect(self._on_pipeline_progress)
        self.bridge.preview_frame_ready.connect(self.processing_screen.set_preview_frame)
        self.bridge.batch_completed.connect(self._on_pipeline_completed)
        self.bridge.batch_error.connect(self._on_pipeline_error)
        self.bridge.running_changed.connect(lambda _r: self._sync_footer())

        if self._history is not None:
            self.tracker_screen.load_all_history()
            self.history_screen.load_from_store()

        self.apply_theme(self._tokens.name)
        self.switch_tab("extractor")
        apply_windows_dark_titlebar(int(self.winId()), self._tokens.bg_header)

        if check_recovery and self._history is not None:
            self._check_incomplete_recovery()

    def _build_header(self) -> QFrame:
        t = self._tokens
        hdr = QFrame(self)
        hdr.setFixedHeight(t.header_height)
        lay = QHBoxLayout(hdr)
        lay.setContentsMargins(28, 0, 16, 0)
        lay.setSpacing(0)

        self._logo_lbl = QLabel(hdr)
        self._logo_lbl.setFixedSize(54, 46)
        lay.addWidget(self._logo_lbl)
        lay.addSpacing(18)

        brand_col = QVBoxLayout()
        brand_col.setContentsMargins(0, 0, 0, 0)
        brand_col.setSpacing(0)
        brand_col.addStretch(1)
        self._brand_title = QLabel("FramePick AI", hdr)
        self._brand_sub = QLabel("by 6A Solutions", hdr)
        brand_col.addWidget(self._brand_title)
        brand_col.addWidget(self._brand_sub)
        brand_col.addStretch(1)
        lay.addLayout(brand_col)

        lay.addSpacing(34)
        self._brand_sep = QFrame(hdr)
        self._brand_sep.setFixedSize(1, 38)
        lay.addWidget(self._brand_sep)
        self._nav_lead_sp = lay.addSpacing(138)
        lay.removeItem(lay.itemAt(lay.count() - 1))
        from PySide6.QtWidgets import QSpacerItem, QSizePolicy
        self._nav_spacer = QSpacerItem(138, 1, QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)
        lay.addItem(self._nav_spacer)

        self._nav_tabs: dict[str, HeaderNavTab] = {}
        for key, label, icon_name in (
            ("extractor", "Extractor", "nav_extractor"),
            ("enhancer", "AI Photo Enhancer", "nav_enhancer"),
            ("tracker", "Video Tracker", "nav_tracker"),
            ("history", "History", "nav_history"),
        ):
            btn = HeaderNavTab(label, icon_name, parent=hdr, tokens=t)
            btn.clicked.connect(lambda _c=False, k=key: self.switch_tab(k))
            self._nav_tabs[key] = btn
            lay.addWidget(btn)
            lay.addSpacing(18)

        lay.addStretch(1)
        self._theme_sep = QFrame(hdr)
        self._theme_sep.setFixedSize(1, 38)
        lay.addWidget(self._theme_sep)
        lay.addSpacing(18)

        self._theme_pill = ThemePillButton(t.name, parent=hdr, tokens=t)
        self._theme_pill.clicked.connect(self._show_theme_menu)
        lay.addWidget(self._theme_pill)
        return hdr

    def _build_footer(self) -> QFrame:
        t = self._tokens
        ft = QFrame(self)
        ft.setFixedHeight(t.footer_height)
        lay = QHBoxLayout(ft)
        lay.setContentsMargins(24, 0, 14, 0)
        lay.setSpacing(12)

        self._shield_lbl = QLabel(ft)
        self._shield_lbl.setFixedSize(20, 20)
        lay.addWidget(self._shield_lbl)

        self._trust_lbl = QLabel("Local processing  ·  Originals protected", ft)
        lay.addWidget(self._trust_lbl)

        lay.addStretch(1)

        self._footer_info_lbl = QLabel("", ft)
        self._footer_info_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 15px;")
        self._footer_info_lbl.setVisible(False)
        lay.addWidget(self._footer_info_lbl)

        self._aux_btn = SecondaryButton("", height=t.button_lg_height, pad_x=20, font_px=15, strong_border=True, tokens=t, parent=ft)
        self._aux_btn.clicked.connect(self._on_aux_click)
        self._aux_btn.setVisible(False)
        lay.addWidget(self._aux_btn)

        self._open_out_btn = SecondaryButton(
            "Open output folder",
            icon_left="folder",
            height=t.button_lg_height,
            pad_x=22,
            font_px=15,
            strong_border=True,
            tokens=t,
            parent=ft,
        )
        self._open_out_btn.setMinimumWidth(210)
        self._open_out_btn.clicked.connect(self._on_secondary_click)
        lay.addWidget(self._open_out_btn)

        self._start_btn = PrimaryGlowButton("Start Processing", "play_filled", height=t.button_lg_height, tokens=t, parent=ft)
        self._start_btn.clicked.connect(self._on_primary_click)
        lay.addWidget(self._start_btn)
        return ft

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        from PySide6.QtWidgets import QSizePolicy
        lead = 32 if self.width() < 1420 else 138
        self._nav_spacer.changeSize(lead, 1, QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)
        self._header.layout().invalidate()

    # ------------------------------------------------------------------
    # Navigation & Contextual Footer
    # ------------------------------------------------------------------
    def switch_tab(self, tab_key: str) -> None:
        if tab_key not in self._tab_indices:
            return
        self._current_tab = tab_key
        self._stack.setCurrentIndex(self._tab_indices[tab_key])
        for k, btn in self._nav_tabs.items():
            btn.set_active(k == tab_key)
        # Lazy hardware probe on first visit to AI Photo Enhancer keeps startup instant
        if tab_key == "enhancer" and not getattr(self, "_enh_probed_once", False):
            self._enh_probed_once = True
            if self.enhancer_screen._gpu_val_lbl.text() == "Detecting...":
                self.enhancer_screen.probe_hardware_async()
        self._sync_footer()

    def show_extractor_subview(self, view: str) -> None:
        if view not in self._ext_indices:
            return
        self._extractor_subview = view
        self._ext_stack.setCurrentIndex(self._ext_indices[view])
        if self._current_tab != "extractor":
            self.switch_tab("extractor")
        else:
            self._sync_footer()

    def current_tab(self) -> str:
        return self._current_tab

    def current_extractor_subview(self) -> str:
        return self._extractor_subview

    def _sync_footer(self) -> None:
        self._footer_info_lbl.setVisible(False)
        self._aux_btn.setVisible(False)
        self._open_out_btn.setVisible(True)
        self._open_out_btn._icon_left = "folder"
        self._start_btn.setVisible(True)
        self._start_btn._icon_name = "play_filled"

        if self._current_tab == "enhancer":
            self._open_out_btn.set_text("Open enhanced folder")
            if self.enhancer_screen.is_running():
                self._aux_btn.setVisible(True)
                self._aux_btn.set_text("Resume" if self.enhancer_screen.is_paused() else "Pause")
                self._start_btn._icon_name = ""
                self._start_btn.set_label("Cancel")
            else:
                self._start_btn.set_label("Start Enhancement")
        elif self._current_tab == "tracker":
            rem = self.tracker_screen.remaining_count()
            self._aux_btn.setVisible(True)
            self._aux_btn.set_text("Resume interrupted")
            self._open_out_btn._icon_left = "retry"
            self._open_out_btn.set_text("Retry failed only")
            self._start_btn.set_label(f"Process remaining ({rem})")
        elif self._current_tab == "history":
            self._open_out_btn.set_text("Open output folder")
            self._start_btn.set_label("Back to batches" if self.history_screen.active_sub_tab() == "videos" else "View individual videos")
        elif self._extractor_subview == "processing":
            self._open_out_btn.set_text("Open output folder")
            if self.bridge.is_running:
                self._aux_btn.setVisible(True)
                self._aux_btn.set_text("Cancel")
                self._start_btn._icon_name = "pause"
                self._start_btn.set_label("Pause")
            else:
                self._start_btn._icon_name = ""
                self._start_btn.set_label("Open Review Gallery")
        elif self._extractor_subview == "gallery":
            n = self.gallery_screen.selected_count()
            self._open_out_btn.setVisible(False)
            self._footer_info_lbl.setVisible(True)
            self._footer_info_lbl.setText(f"{n} selected")
            self._start_btn._icon_name = "download"
            self._start_btn.set_label(f"Export selected ({n})")
        else:
            self._open_out_btn.set_text("Open output folder")
            self._start_btn.set_label("Start Processing")

        self._open_out_btn.update()
        self._start_btn.update()

    # ------------------------------------------------------------------
    # Contextual Footer Handlers
    # ------------------------------------------------------------------
    def _on_aux_click(self) -> None:
        if self._current_tab == "enhancer" and self.enhancer_screen.is_running():
            if self.enhancer_screen.is_paused():
                self.enhancer_screen.resume_enhancement()
            else:
                self.enhancer_screen.pause_enhancement()
            self._sync_footer()
        elif self._current_tab == "tracker":
            self.tracker_screen.trigger_resume_interrupted()
        elif self._current_tab == "extractor" and self._extractor_subview == "processing":
            self.bridge.cancel()
            self.processing_screen.set_state_label("Cancelling...", "paused")

    def _on_secondary_click(self) -> None:
        if self._current_tab == "tracker":
            self.tracker_screen.trigger_retry_failed()
        elif self._current_tab == "enhancer":
            self._open_dir(self.enhancer_screen.enhanced_folder(), "Enhanced Folder")
        elif self._current_tab == "history":
            f = self.history_screen.current_output_folder()
            self._open_dir(Path(f) if f else Path(self.extractor_screen.output_folder()), "Output Folder")
        else:
            self._open_dir(Path(self.extractor_screen.output_folder()), "Output Folder")

    def _on_primary_click(self) -> None:
        if self._current_tab == "enhancer":
            if self.enhancer_screen.is_running():
                self.enhancer_screen.cancel_enhancement()
            else:
                self.enhancer_screen.start_enhancement()
        elif self._current_tab == "tracker":
            self.tracker_screen.trigger_process_remaining()
        elif self._current_tab == "history":
            self.history_screen.view_individual_videos()
        elif self._extractor_subview == "processing":
            if self.bridge.is_running:
                if self._start_btn._label_text == "Pause":
                    self.bridge.pause()
                    self._start_btn.set_label("Resume")
                    self._start_btn._icon_name = "play_filled"
                    self.processing_screen.set_state_label("Paused", "paused")
                else:
                    self.bridge.resume()
                    self._start_btn.set_label("Pause")
                    self._start_btn._icon_name = "pause"
                    self.processing_screen.set_state_label("Running", "running")
            else:
                self.show_extractor_subview("gallery")
        elif self._extractor_subview == "gallery":
            self.gallery_screen.export_selected()
        else:
            self.start_extraction_batch()

    # ------------------------------------------------------------------
    # Live Backend Pipeline Wiring
    # ------------------------------------------------------------------
    def start_extraction_batch(self, video_paths: Optional[list[Path]] = None) -> None:
        paths = video_paths if video_paths is not None else self.extractor_screen.video_paths()
        if not paths:
            QMessageBox.information(self, "No Videos Selected", "Click 'Add folder' or 'Add videos' first.")
            return
        try:
            cfg = self.extractor_screen.build_extraction_config()
        except Exception as exc:
            QMessageBox.warning(self, "Backend Unavailable", f"Extraction backend could not be loaded:\n{exc}")
            return

        # Fingerprint duplicate check when history store is active
        if self._history is not None and video_paths is None:
            try:
                analysis = self._history.analyze_batch_duplicates(paths, [])
                dups = getattr(analysis, "duplicate_items", [])
                if len(paths) == 1 and dups:
                    dlg = SingleDuplicateDialog(self, dups[0], tokens=self._tokens)
                    dlg.exec()
                    if dlg.decision == "skip":
                        return
                elif dups:
                    dlg = BulkDuplicateSummaryDialog(self, analysis, tokens=self._tokens)
                    dlg.exec()
                    if dlg.decision == "cancel":
                        return
                    if dlg.decision == "skip_processed":
                        paths = [it.video_path for it in analysis.new_items]
                        if not paths:
                            QMessageBox.information(self, "All Already Processed", "Every selected video has already been processed.")
                            return
            except Exception:
                pass

        q_items = [QueueItemState(filename=p.name, status="Pending") for p in paths]
        self.processing_screen.set_queue(q_items, self.extractor_screen.breadcrumb_text())
        self.processing_screen.set_state_label("Running", "running")
        self.processing_screen.set_drive_alert("")
        self.show_extractor_subview("processing")
        self.bridge.start_extraction(cfg, paths)

    def _on_pipeline_progress(self, upd) -> None:
        self.processing_screen.apply_progress(
            video_idx=getattr(upd, "video_index", 0),
            total_videos=getattr(upd, "total_videos", 0),
            video_name=getattr(upd, "current_video_name", ""),
            cur_frame=getattr(upd, "current_frame", 0),
            total_frames=getattr(upd, "total_frames", 0),
            mode_text=getattr(upd, "detected_mode", "") or getattr(upd, "selected_mode", "Auto Detect"),
            batch_frac=getattr(upd, "overall_fraction", 0.0),
            videos_done=getattr(upd, "completed_videos", 0),
            frames_analyzed=getattr(upd, "total_frames_analyzed", 0),
            fps=getattr(upd, "fps", 0.0),
            active_sec=getattr(upd, "active_duration_sec", 0.0),
            eta_sec=getattr(upd, "eta_sec", None),
            best_l=getattr(upd, "best_landscape", 0),
            best_p=getattr(upd, "best_portrait", 0),
            alt_l=getattr(upd, "alt_landscape", 0),
            alt_p=getattr(upd, "alt_portrait", 0),
            paused_sec=getattr(upd, "paused_duration_sec", 0.0),
            sleep_sec=getattr(upd, "sleep_duration_sec", 0.0),
            drive_wait_sec=getattr(upd, "drive_wait_duration_sec", 0.0),
        )
        msg = getattr(upd, "drive_wait_message", "")
        self.processing_screen.set_drive_alert(msg)
        vn = getattr(upd, "current_video_name", "")
        if vn:
            self.processing_screen.update_queue_status(vn, "Processing")

    def _on_pipeline_completed(self, results, master_sheet, _batch_id: str) -> None:
        self._last_results = list(results or [])
        if master_sheet:
            self._last_contact_sheet = Path(master_sheet)
        errs = 0
        gallery_frames: list[GalleryFrameData] = []
        vname = "Batch Output"
        for res in self._last_results:
            st = "Failed" if getattr(res, "error", None) else "Completed"
            if st == "Failed":
                errs += 1
            self.processing_screen.update_queue_status(Path(res.video_path).name, st)
            vname = Path(res.video_path).name
            for c in getattr(res, "best_candidates", []):
                exp = getattr(c, "exported_path", None)
                gallery_frames.append(GalleryFrameData(frame_index=c.metrics.frame_index, timestamp_sec=c.metrics.timestamp_sec, score=c.final_score, is_best=True, image_path=str(exp) if exp else "", source_video=str(res.video_path)))
            for c in getattr(res, "alt_candidates", []):
                exp = getattr(c, "exported_path", None)
                gallery_frames.append(GalleryFrameData(frame_index=c.metrics.frame_index, timestamp_sec=c.metrics.timestamp_sec, score=c.final_score, is_best=False, image_path=str(exp) if exp else "", source_video=str(res.video_path)))
        if gallery_frames:
            self.gallery_screen.load_frames(vname, gallery_frames)
        self.processing_screen.set_state_label("Completed with errors" if errs else "Completed", "error" if errs else "done")
        if self._history is not None:
            self.tracker_screen.load_all_history()
            self.history_screen.load_from_store()
        self._sync_footer()

    def _on_pipeline_error(self, err: str) -> None:
        self.processing_screen.set_state_label("Error", "error")
        QMessageBox.warning(self, "Extraction Error", err)
        self._sync_footer()

    def _open_tracker_for_current(self) -> None:
        self.switch_tab("tracker")
        if self._history is not None and self.extractor_screen.video_count() > 0:
            self.tracker_screen.scan_folder(Path(self.extractor_screen.video_paths()[0]).parent)

    def _on_drive_change_source(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "Locate Relocated Source Video", "", "Videos (*.mov *.mp4 *.m4v *.mkv *.avi *.mts *.m2ts);;All Files (*.*)")
        if fp:
            self.bridge.drive_change_source(Path(fp))

    def _on_retry_failed_shortcut(self) -> None:
        self.switch_tab("tracker")
        self.tracker_screen.trigger_retry_failed()

    def _on_tracker_queue_videos(self, paths: list, _reason: str) -> None:
        if not paths:
            return
        items = [VideoItemData(path=str(p), filename=p.name, resolution_text="Video", duration_text="--:--", status="Ready") for p in paths]
        self.extractor_screen.set_videos(items, str(paths[0].parent))
        self.show_extractor_subview("idle")

    def _open_contact_sheet(self) -> None:
        if self._last_contact_sheet and self._last_contact_sheet.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._last_contact_sheet)))
        else:
            QMessageBox.information(self, "Contact Sheet", "No contact sheet generated yet.")

    def _open_dir(self, path: Path, title: str) -> None:
        if path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        else:
            QMessageBox.information(self, title, f"Folder does not exist yet:\n{path}")

    def _check_incomplete_recovery(self) -> None:
        try:
            incomp = self._history.list_incomplete_batches(limit=1)
            info = incomp[0] if incomp else None
            if info is not None and info.remaining_count > 0:
                dlg = IncompleteBatchRecoveryDialog(self, info, tokens=self._tokens)
                if dlg.exec() and dlg.decision == "resume":
                    rem = [Path(p) for p in info.remaining_paths if Path(p).is_file()]
                    if rem:
                        self.start_extraction_batch(rem)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Themes & Shutdown
    # ------------------------------------------------------------------
    def apply_theme(self, theme_name: str) -> None:
        t = get_tokens(theme_name)
        self._tokens = t
        self.setStyleSheet(build_stylesheet(t))

        self._header.setStyleSheet(f"background-color: {t.bg_header}; border: none;")
        self._hdr_div.setStyleSheet(f"background-color: {t.border_header_divider}; border: none;")
        self._ftr_div.setStyleSheet(f"background-color: {t.border_divider}; border: none;")
        self._footer.setStyleSheet(f"background-color: {t.bg_footer}; border: none;")

        self._brand_title.setStyleSheet(f"color: {t.fg_primary}; font-size: 25px; font-weight: 700; letter-spacing: 0.2px;")
        self._brand_sub.setStyleSheet(f"color: {t.fg_secondary}; font-size: 14px; font-weight: 400;")
        self._brand_sep.setStyleSheet(f"background-color: {t.border_divider}; border: none;")
        self._theme_sep.setStyleSheet(f"background-color: {t.border_divider}; border: none;")
        self._trust_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 15px; font-weight: 400;")
        self._footer_info_lbl.setStyleSheet(f"color: {t.fg_secondary}; font-size: 15px;")

        dpr = max(1.0, self.devicePixelRatioF())
        self._logo_lbl.setPixmap(render_svg_pixmap("brand_logo", 54, 46, t.accent_tab_bar, int(round(dpr * 100))))
        self._shield_lbl.setPixmap(render_svg_pixmap("shield_check", 22, 22, t.fg_secondary, int(round(dpr * 100))))

        for btn in self._nav_tabs.values():
            btn.set_tokens(t)
        self._theme_pill.set_theme_name(t.name, t)
        self._aux_btn.set_tokens(t)
        self._open_out_btn.set_tokens(t)
        self._start_btn.set_tokens(t)

        for scr in (self.extractor_screen, self.processing_screen, self.gallery_screen, self.enhancer_screen, self.tracker_screen, self.history_screen):
            scr.set_tokens(t)
        apply_windows_dark_titlebar(int(self.winId()), t.bg_header)

    def _show_theme_menu(self) -> None:
        menu = QMenu(self)
        for name in THEME_ORDER:
            act = QAction(name, menu)
            act.setCheckable(True)
            act.setChecked(name == self._tokens.name)
            act.triggered.connect(lambda _c=False, n=name: self.apply_theme(n))
            menu.addAction(act)
        menu.exec(self._theme_pill.mapToGlobal(self._theme_pill.rect().bottomLeft()))

    def closeEvent(self, event) -> None:
        self.enhancer_screen.shutdown()
        self.bridge.shutdown()
        if self._history is not None:
            try:
                self._history.close()
            except Exception:
                pass
        super().closeEvent(event)
