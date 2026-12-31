# Troubleshooting Guide — FramePick AI

Practical diagnostics and safe fixes, including historical defects that are **already resolved and deployed**.

---

## Quick Status Index

| Issue | Status |
|---|---|
| History Window & Batch Details crash (`display_modes`) | **Resolved & Deployed (`2026-12-31`)** |
| Review Gallery crash (`unknown option "-width"`) | **Resolved & Deployed (`2026-12-31`)** |
| AI Enhancer background probe thread error | **Resolved & Deployed (`2026-12-31`)** |
| ROI & Weights dialogs theme mismatch | **Resolved & Deployed (`2026-12-31`)** |
| Portrait `2160×3238` integer-rounding bug | **Resolved & Deployed (`2026-12-31`)** |
| Excessive Auto Detect scene switching | **Resolved & Deployed (`2026-12-31`)** |
| Tkinter `_poll_queue` destroy warnings | **Resolved & Deployed (`2026-12-31`)** |
| `_PersistentWorkerBridge` `ResourceWarning` leaks | **Resolved & Deployed (`2026-12-31`)** |
| Sleep inflating active duration & ETA | **Resolved & Deployed (`2026-12-30`)** |
| Misleading "All Done" after failed batch | **Resolved & Deployed (`2026-12-30`)** |
| External drive disconnect killing remaining queue | **Resolved & Deployed (`2026-12-30`)** |

---

## 1. External Drive Disconnection
- **Symptoms:** Warning banner `"Source drive X: disconnected. Processing paused. Waiting for reconnection."` (or output drive equivalent).
- **Causes:** Loose USB cable, power-saving USB suspend, external HDD disconnected overnight.
- **Diagnosis:** Check Windows File Explorer and `Get-PSDrive -PSProvider FileSystem`. Verify the drive letter and volume serial match the original drive.
- **Safe Resolution:** Reconnect the same drive. `DriveWaitController` automatically polls every 5 seconds and resumes/retries safely. Alternatively use **Retry**, **Change Source Location**, **Skip Video**, or **Cancel**.
- **Prevention:** Use a powered USB port and disable USB selective suspend during overnight batches.
- **Status:** **Protected by Design** (deployed `2026-12-30`).

## 2. Windows Sleep & Hibernation During Long Batches
- **Symptoms:** Overnight batch stops progressing until laptop wakes; previously inflated elapsed time.
- **Causes:** Windows idle sleep timer, lid close, or critical battery hibernation.
- **Diagnosis:** Check `batch_history.sleep_duration_sec` in History / Batch Details.
- **Safe Resolution:** Automatic idle sleep is blocked during processing via `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` (monitor may still turn off). Keep laptop plugged into AC power and lid open for multi-hour jobs.
- **Verification:** `test_01_sleep_prevention_and_enhancer` and `test_10_accurate_timer_and_frame_weighted_eta` pass.
- **Status:** **Resolved & Deployed (`2026-12-30`)**.

## 3. Missing Source Videos
- **Symptoms:** `Video Tracker` flags videos as `Missing Source`; error category `File Not Found`.
- **Causes:** Moved/renamed folders or disconnected external drive.
- **Diagnosis:** Distinguish temporary drive disconnect (`Drive Disconnected`) from a missing file on a mounted drive (`File Not Found`).
- **Safe Resolution:** Reconnect the drive or use **Change Source Location** / re-select the folder; fingerprint matching recognizes renamed/moved videos automatically.
- **Status:** Active operational guidance.

## 4. Video Decoding Failures / Corrupt Clips
- **Symptoms:** Logs show `PyAV probe failed ... trying OpenCV fallback` or `Video Decoding Error` / `Corrupt Video` in `failed_videos.csv`.
- **Causes:** Truncated file, missing `moov` atom, unsupported codec, or unstable USB read.
- **Diagnosis:** Inspect `Reports/failed_videos*.csv` for `error_category`, `technical_error_message`, and `last_successfully_analysed_frame`.
- **Safe Resolution:** Copy the clip locally off the external drive and retry via **Retry Failed Only**. Never overwrite the original clip.
- **Status:** Handled gracefully (single corrupt clip does not abort the remaining batch).

## 5. Interrupted Processing / Power Loss
- **Symptoms:** On next launch, dialog appears: `"An incomplete processing batch was found."`
- **Causes:** Laptop crash, forced shutdown, battery drain, or unexpected close during a batch.
- **Diagnosis:** Click **View Batch Details** to see completed, failed, interrupted, and remaining counts.
- **Safe Resolution:** Choose **Resume Remaining Videos (Recommended)**. Orphan `.tmp` files are cleaned automatically by `reconcile_partial_exports()` without touching completed exports.
- **Status:** **Resolved & Deployed (`2026-12-30`)**.

## 6. Incorrect ETA Calculations
- **Symptoms:** Early ETA fluctuates or jumps when mixing short and very long clips.
- **Causes:** Insufficient analyzed frames early in a run, or historical bugs where sleep/pause time was included in FPS.
- **Diagnosis:** Check `active_duration_sec`, `paused_duration_sec`, `sleep_duration_sec`, and `drive_wait_duration_sec` in Batch Details.
- **Safe Resolution:** `ProcessingTimer` + `QueryUnbiasedInterruptTime` now exclude sleep/pause/wait time strictly, and `BatchETAEstimator` weights remaining work by probed frame counts rather than equal clip durations.
- **Status:** **Resolved & Deployed (`2026-12-30`)**.

## 7. Excessive Auto Detect Scene Switching
- **Symptoms:** Short flickering micro-scenes (<0.6s) during brief face dropouts or background guests walking past.
- **Causes:** Per-frame noise in face detection or missing temporal smoothing.
- **Diagnosis:** Check `detected_modes` and `scene_number` columns in CSV report.
- **Safe Resolution:** Time-based dropout bridging (`≤ 1.10s`), FPS-invariant smoothing (`±0.28s`), and hysteresis are now active in `framepick/auto_classifier.py`.
- **Verification:** Synthetic 120s/3000f benchmark: live switches `26 → 6`, micro-scenes `9 → 0`, accuracy `96.10% → 100.00%`. Real-world `NWV_2270.MOV` verification remains deferred while external drive `G:` is offline.
- **Status:** **Resolved & Deployed (`2026-12-31`)**.

## 8. Portrait Output Rounding (`2160×3238` Instead of `2160×3240`)
- **Symptoms:** Older exported portrait JPEGs measured `2160×3238`.
- **Causes:** Integer rounding drift when computing crop and upscale dimensions for certain aspect ratios/tightened crops.
- **Diagnosis:** Inspect dimensions with Pillow (`Image.open(p).size`).
- **Safe Resolution:** Fixed in `config.py`, `portrait_cropper.py`, `exporter.py`, and `enhancer/engine.py` for **all future exports** (existing exported photographs were intentionally left untouched).
- **Verification:** `test_refinement_stability.py` (9 cases) and `test_realesrgan_and_distortion.py` (`circle ratio=1.00000`) pass.
- **Status:** **Resolved & Deployed (`2026-12-31`)**.

## 9. Real-ESRGAN Model Loading Failures
- **Symptoms:** `Model file not found: ...\models\realesrgan\RealESRGAN_x*.onnx`.
- **Causes:** One-time model download/export not yet completed, or running inside a staging folder without models.
- **Diagnosis:** Check `models/realesrgan/` contains `RealESRGAN_x2plus_tile256.onnx` (~63.97 MB) and `RealESRGAN_x4plus_tile256.onnx` (~63.95 MB).
- **Safe Resolution:** Run `.venv-enhancer\Scripts\python.exe -m framepick.enhancer.rrdbnet` once with internet access.
- **Status:** Operational setup check.

## 10. GPU Unavailable / CPU Fallback
- **Symptoms:** Enhancer hardware line shows `CPU (ONNX Runtime)` instead of `DirectML GPU (...)`.
- **Causes:** Missing/outdated GPU driver, non-DirectML runtime, or `--force-cpu` flag.
- **Diagnosis:** Check `.venv-enhancer\Scripts\python.exe -c "import onnxruntime as ort; print(ort.get_available_providers())"`.
- **Safe Resolution:** Update AMD/Intel/NVIDIA Windows drivers so `DmlExecutionProvider` initializes cleanly; CPU fallback still works offline with identical quality (just slower).
- **Status:** Handled automatically by `worker.py`.

## 11. Missing CSV Provenance During Enhancement
- **Symptoms:** Enhancer status notes `Direct JPEG enhancement (provenance disabled)` or provenance not matched.
- **Causes:** CSV reports moved/deleted, file renamed, or user turned CSV provenance off (recommended when enhancing `Full-Length Portrait` `x4plus` 80% directly).
- **Safe Resolution:** Either point to the original output folder containing `Reports/*.csv`, or proceed safely with direct JPEG enhancement.
- **Status:** Graceful fallback by design.

## 12. Before/After Preview Generation Failures
- **Symptoms:** Preview badge shows `PREVIEW UNAVAILABLE` in red.
- **Causes:** Output photo moved/deleted after enhancement, unreadable file, or worker error.
- **Diagnosis:** Read the status bar message below the preview canvases.
- **Safe Resolution:** Verify the enhanced file exists in `Output/Enhanced/` and decodes cleanly. Switching to another completed item clears stale error states automatically.
- **Status:** Handled gracefully (deployed `2026-12-31`).

## 13. SQLite Database Errors
- **Symptoms:** `database is locked`, schema mismatch, or corrupt DB warning.
- **Causes:** Multiple app instances writing simultaneously, abrupt kill, or manual DB edits.
- **Diagnosis:** Run read-only integrity check:
  `sqlite3.connect('file:.cache/processing_history.db?mode=ro', uri=True).execute('PRAGMA integrity_check').fetchone()`
- **Safe Resolution:** Close duplicate FramePick AI instances; never run tests against the production DB. If corrupt, restore the latest verified copy from `.cache/backup_before_audit_fixes_20261231_161147/.cache/processing_history.db`.
- **Status:** Operational guidance.

## 14. History Window & Batch Details Crash (`AttributeError: 'BatchRecord' object has no attribute 'display_modes'`)
- **Symptoms:** Opening **History** on a populated database raised `AttributeError`.
- **Root Cause:** `total_best_photos`, `total_alt_photos`, and `display_modes` properties were misplaced inside `IncompleteBatchInfo` instead of `BatchRecord` in `framepick/history.py`.
- **Resolution:** Moved all 3 properties onto `BatchRecord`.
- **Verification:** `test_01_history_window_and_batch_details_with_populated_prod_db_copy` passes across all 3 themes (`5` batches, `BATCH-20261230-014304-611F` `total_best_photos == 168`).
- **Status:** **Resolved & Deployed (`2026-12-31`)**.

## 15. Review Gallery Crash (`_tkinter.TclError: unknown option "-width"`)
- **Symptoms:** Clicking **Open Review Gallery** crashed immediately on window creation.
- **Root Cause:** Unsupported `width=360` keyword argument passed to `ttk.Treeview(...)` in `framepick/gui/review_gallery.py`.
- **Resolution:** Removed `width=360` (column widths are configured individually via `self._tree.column(...)`).
- **Verification:** `test_02_review_gallery_and_all_subdialogs_realistic_data` passes (Review Gallery, `_FaceZoomDialog`, `_CompareDialog`, `_ManualCropDialog` across all 3 themes).
- **Status:** **Resolved & Deployed (`2026-12-31`)**.

## 16. Background Thread Errors on Enhancer Window Close / Dialog Theme Mismatch
- **Symptoms:** Closing `AIPhotoEnhancerWindow` immediately after opening could log `RuntimeError: main thread is not in main loop` inside `_probe()`; `_ROISelectorDialog` and `_WeightsDialog` kept Obsidian Studio `#0b0f17` under other themes.
- **Root Cause:** `_probe()` read `self._output_var.get()` on a background thread; the two modal dialogs used static `BG_ROOT` instead of `get_theme_palette()`.
- **Resolution:** Captured `out_dir` on the main thread before spawning `_probe_worker` with `_is_destroyed` guards (`enhancer_window.py`); switched both dialogs to `get_theme_palette()` + `enable_dark_titlebar()` (`main_window.py`).
- **Verification:** `test_03` (5× rapid open/close, `0` thread exceptions) and `test_04` (all 3 themes) pass in `tests/test_audit_defect_fixes.py`.
- **Status:** **Resolved & Deployed (`2026-12-31`)**.
