# Volume 6 — GUI, Threading & Performance (Chapters 39–42)

[← Back to Developer Guide Index](../DEVELOPER_GUIDE.md) | [← Volume 5](05-database-and-reliability.md)

---

## Chapter 39 — Desktop GUI and Theme Management

- **Technologies:** Python built-in `tkinter` + `ttk` styled by `framepick/gui/theme.py` (580 lines).
- **3 Curated Darkroom/Studio Themes (`THEMES`):**
  1. **`Obsidian Studio`** *(default)* — deep obsidian-slate (`#0b0f17`) with studio blue accent (`#3b82f6`).
  2. **`Carbon Neutral`** — color-neutral darkroom (`#111114`) with cyan-blue accent (`#0ea5e9`) for accurate skin-tone inspection.
  3. **`Midnight Gold`** — editorial charcoal (`#12100e`) with warm amber-gold accent (`#d97706`).
- **Persistence:** Saved in `.cache/ui_prefs.json` via `save_theme_name()` / `load_saved_theme_name()`.
- **Windows Polish:** `enable_windows_dpi_awareness()` (crisp HiDPI scaling) and `enable_dark_titlebar()` (`DwmSetWindowAttribute`).
- **All GUI Windows & Dialogs (`framepick/gui/`):**
  - `main_window.py` (1,831 lines): `FramePickApp`, `_ROISelectorDialog`, `_WeightsDialog`.
  - `enhancer_window.py` (1,251 lines): `AIPhotoEnhancerWindow`, `PreviewPairCache`.
  - `history_window.py` (748 lines): `ProcessingHistoryWindow` (2 tabs: Videos & Batches), `_BatchDetailsDialog`.
  - `tracker_window.py` (599 lines): `VideoTrackerWindow`, `IncompleteBatchRecoveryDialog`.
  - `review_gallery.py` (511 lines): `ReviewGalleryWindow`, `_FaceZoomDialog`, `_CompareDialog`, `_ManualCropDialog`.
  - `duplicate_dialogs.py` (407 lines): `SingleDuplicateDialog`, `ReviewDuplicatesDialog`, `BulkDuplicateSummaryDialog`.
- **Golden Tkinter rules:** Always read theme colors via `get_theme_palette()` (not static import-time `BG_ROOT`), never pass unsupported `width` to `ttk.Treeview`, and call `enable_dark_titlebar()` on every `Toplevel`.

---

## Chapter 40 — Background Threads and Worker Processes

**Why threads matter:** If video decoding or AI inference ran on the GUI's main thread, Windows would show `"Not Responding"` until it finished!

FramePick AI uses **two concurrency tools**:
1. **Python `threading.Thread` (daemon threads)** inside `.venv`:
   - `FramePickApp` runs `FramePickPipeline` in a worker thread.
   - `AIPhotoEnhancerWindow` runs `_probe_worker`, `_saved_loader_worker`, `_preview_worker`, and `_worker` (batch enhancement).
   - **Rule:** NEVER read or write Tkinter widgets or `tk.Variable` objects (`_var.get()`) inside a background thread! Capture values on the main thread first, then send results back via `queue.Queue` polled by `self.after(100, self._poll_queue)`.
   - **Clean destroy:** Always guard `after()` callbacks and thread queue puts with `self._is_destroyed` and call `after_cancel()` inside `destroy()`.
2. **Isolated Subprocess (`_PersistentWorkerBridge` ↔ `enhancer/worker.py`)**:
   - Runs Real-ESRGAN in `.venv-enhancer` via JSON-lines stdin/stdout.
   - Always close `stdin`, `stdout`, and `stderr` in `finally:` blocks to avoid handle leaks.

---

## Chapter 41 — CPU, GPU and RAM Management

Designed for a typical **Intel Core i7 9th Gen / 16 GB RAM** laptop:
- **Sequential processing:** One video at a time; one photo at a time. Bounded RAM instead of parallel memory spikes.
- **No full video in RAM:** Only lightweight `FrameMetrics` + small grayscale thumbnails live in RAM; shortlisted frames are re-decoded full-res during export.
- **Downscaled preview for fast detection:** `full_preview_max_width=1280` (`fast_preview_max_width=960`), while **final sharpness is always measured on original-resolution crops**.
- **Bounded caches:**
  - `FrameReaderCache(max_items=16)` in Review Gallery.
  - `PreviewPairCache(max_entries=6)` in AI Enhancer (~41 MB for 2 pairs).
  - `max_candidate_pool=300` in pipeline.
- **GPU & RAM observed (`2026-12-31`, AMD Radeon Pro 560X DirectML):**
  - `RealESRGAN_x2plus` enhancement: ~`358 MB` peak worker RAM, ~`2.7s`–`14.7s`.
  - `RealESRGAN_x4plus` `80%` `2160×3240` portrait: ~`454 MB` peak worker RAM, `34.05s`.
  - Idle GUI: ~`104 MB` RAM.
  - Leak check over 3 consecutive enhancer sessions: `delta_handles=+0`, `delta_rss=-1.0 MB`, `alive_workers=0`.

---

## Chapter 42 — Error Handling and Diagnostics

- **File location:** `framepick/error_diagnostics.py` (193 lines).
- **Important class / functions:** `FailureRecord`, `classify_error()`, `make_failure_record()`, `write_failed_videos_csv()`.
- **8 Canonical Error Categories:**
  1. `Drive Disconnected`
  2. `File Not Found`
  3. `Video Decoding Error`
  4. `Corrupt Video`
  5. `Insufficient Disk Space`
  6. `Permission Error`
  7. `Memory Error`
  8. `Unexpected Application Error`
- **10-column `failed_videos.csv`:** Non-overwriting per-batch report recording filename, full path, timestamp, batch ID, category, error message, last analyzed frame, retry count, source drive status, and output drive status.
- **Failure isolation:** One corrupt or unreadable clip logs an error and moves cleanly to the next video instead of killing the batch.

[Next: Volume 7 — Testing, Operations & Handover →](07-testing-operations-and-handover.md)
