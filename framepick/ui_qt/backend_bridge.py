"""Clean Qt 6 Signals/Slots bridge isolating FramePick AI backend workers from GUI widgets.

Phase 1 implements the architecture contract and non-blocking QThread runner so Screen 01
(and future Screens 02–06) can trigger real FramePickPipeline batches safely with zero direct
background-thread widget mutation.
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal, Slot


class ExtractionWorker(QObject):
    """Runs FramePickPipeline sequentially inside a dedicated QThread."""

    progress_updated = Signal(object)
    preview_frame_ready = Signal(object, str, int)
    batch_completed = Signal(object, object, str)
    batch_error = Signal(str)
    finished = Signal()

    def __init__(
        self,
        *,
        config,
        video_paths: list[Path],
        history_store=None,
        batch_id: str = "",
    ) -> None:
        super().__init__()
        self._config = config
        self._video_paths = list(video_paths)
        self._history_store = history_store
        self._batch_id = batch_id
        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._preview_queue: queue.Queue = queue.Queue(maxsize=2)
        self._drive_wait_ctrl = None

    @Slot()
    def run(self) -> None:
        try:
            from framepick.drive_monitor import DriveMonitor, DriveWaitController
            from framepick.pipeline import FramePickPipeline

            if self._drive_wait_ctrl is None:
                self._drive_wait_ctrl = DriveWaitController(poll_interval_sec=5.0)

            def _on_preview(rgb_small: np.ndarray, vname: str, f_idx: int) -> None:
                if self._cancel_event.is_set():
                    return
                try:
                    if self._preview_queue.full():
                        try:
                            self._preview_queue.get_nowait()
                        except queue.Empty:
                            pass
                    self._preview_queue.put_nowait((rgb_small, vname, f_idx))
                    self.preview_frame_ready.emit(rgb_small, vname, f_idx)
                except Exception:
                    pass

            pipeline = FramePickPipeline(
                config=self._config,
                pause_event=self._pause_event,
                cancel_event=self._cancel_event,
                progress_callback=lambda upd: self.progress_updated.emit(upd),
                preview_callback=_on_preview,
                drive_monitor=DriveMonitor(),
                drive_wait_controller=self._drive_wait_ctrl,
                batch_id=self._batch_id,
                history_store=self._history_store,
            )
            try:
                results = pipeline.process_batch(self._video_paths)
                master_sheet = self._config.output_dir / "Reports" / "contact_sheet.html"
                self.batch_completed.emit(results, str(master_sheet) if master_sheet.is_file() else "", self._batch_id)
            finally:
                pipeline.close()
        except Exception as exc:
            self.batch_error.emit(str(exc))
        finally:
            self.finished.emit()

    def pause(self) -> None:
        self._pause_event.set()

    def resume(self) -> None:
        self._pause_event.clear()

    def cancel(self) -> None:
        self._cancel_event.set()
        self._pause_event.clear()

    def attach_drive_controller(self, ctrl) -> None:
        self._drive_wait_ctrl = ctrl

    def drive_retry(self) -> None:
        if self._drive_wait_ctrl is not None:
            self._drive_wait_ctrl.request_retry()

    def drive_skip(self) -> None:
        if self._drive_wait_ctrl is not None:
            self._drive_wait_ctrl.request_skip()

    def drive_change_source(self, new_path: Path) -> None:
        if self._drive_wait_ctrl is not None:
            self._drive_wait_ctrl.request_change_source(Path(new_path))


class BackendBridge(QObject):
    """Main-thread façade managing QThread lifecycles and isolated database access."""

    progress_updated = Signal(object)
    preview_frame_ready = Signal(object, str, int)
    batch_completed = Signal(object, object, str)
    batch_error = Signal(str)
    running_changed = Signal(bool)

    def __init__(self, history_db_path: Optional[Path] = None, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._history_db_path = history_db_path
        self._thread: Optional[QThread] = None
        self._worker: Optional[ExtractionWorker] = None
        self._is_running = False

    @property
    def is_running(self) -> bool:
        return self._is_running

    def start_extraction(self, config, video_paths: list[Path], batch_id: str = "") -> None:
        if self._is_running or not video_paths:
            return
        thread = QThread(self)
        worker = ExtractionWorker(config=config, video_paths=video_paths, batch_id=batch_id)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.progress_updated.connect(self.progress_updated)
        worker.preview_frame_ready.connect(self.preview_frame_ready)
        worker.batch_completed.connect(self.batch_completed)
        worker.batch_error.connect(self.batch_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(self._on_finished)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)

        self._thread = thread
        self._worker = worker
        self._is_running = True
        self.running_changed.emit(True)
        thread.start()

    @Slot()
    def _on_finished(self) -> None:
        self._is_running = False
        self._worker = None
        self._thread = None
        self.running_changed.emit(False)

    def pause(self) -> None:
        if self._worker is not None:
            self._worker.pause()

    def resume(self) -> None:
        if self._worker is not None:
            self._worker.resume()

    def cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def drive_retry(self) -> None:
        if self._worker is not None:
            self._worker.drive_retry()

    def drive_skip(self) -> None:
        if self._worker is not None:
            self._worker.drive_skip()

    def drive_change_source(self, new_path: Path) -> None:
        if self._worker is not None:
            self._worker.drive_change_source(new_path)

    def shutdown(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(3000)
