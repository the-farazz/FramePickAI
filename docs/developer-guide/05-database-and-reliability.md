# Volume 5 — Database & Reliability (Chapters 33–38)

[← Back to Developer Guide Index](../DEVELOPER_GUIDE.md) | [← Volume 4](04-export-and-ai-enhancement.md)

---

## Chapter 33 — SQLite Database Management

- **What it is:** Local single-file database (`.cache/processing_history.db`) remembering every processed video and batch session across restarts.
- **File location:** `framepick/history.py` (1,755 lines).
- **Important classes:** `HistoryRecord`, `BatchRecord`, `IncompleteBatchInfo`, `DuplicateCheckItem`, `BatchDuplicateAnalysis`, `ProcessingHistoryStore`.
- **Important function:** `compute_video_fingerprint(path)` — content-based hash (combined with `file_size`) so renamed or moved videos are still recognized!
- **3 Tables:**
  1. `processing_history` (`35` columns) — one row per video processing attempt (`run_number`, `status`, `batch_id`, `file_fingerprint`, counts, `exported_files_json`, error diagnostics, scenes JSON).
  2. `batch_history` (`29` columns) — one row per batch (`wall`, `active`, `paused`, `sleep`, `drive_wait` durations, counts, `settings_json`, `interrupted_video`, `parent_batch_id`).
  3. `imported_csv_reports` (`2` columns) — prevents re-importing legacy CSV reports twice.
- **Additive Migrations:** `ProcessingHistoryStore.__init__()` checks missing columns and safely migrates older DBs with `ALTER TABLE` after creating a `.bak_*` safety copy.
- **Key property fix (resolved `2026-12-31`):** `BatchRecord` owns `total_best_photos`, `total_alt_photos`, and `display_modes` (used by `ProcessingHistoryWindow` and `_BatchDetailsDialog`).
- **What not to break:** Never run destructive `DROP TABLE` statements; always use `self._lock` + transactions.

---

## Chapter 34 — Video Tracking and Duplicate Processing Protection

- **What it is:** Compares any selected folder (recursively) against SQLite history + actual filesystem export files to classify every **unique** source video cleanly.
- **File location:** `framepick/video_tracker.py` (490 lines) + `framepick/gui/tracker_window.py` (599 lines).
- **Important classes / functions:** `VideoTrackerEntry`, `FolderTrackerSummary`, `VideoTrackerEngine`, `export_status_csv()`.
- **9 Canonical Statuses (`ALL_TRACKER_STATUSES`):** `Completed`, `Currently Processing`, `Pending`, `Failed`, `Interrupted`, `Cancelled`, `Missing Source`, `Missing Exported Photos`, `Partially Exported`.
- **Smart protection rules:**
  - Deduplicates multiple historical runs into **unique** source videos (never double counts!).
  - A later failed or cancelled attempt does **not** invalidate an earlier intact `Completed` export.
  - `REMAINING_STATUSES` powers **Process Remaining Only (Recommended)** and **Retry Failed Only** without accidentally reprocessing completed videos.
- **Duplicate dialogs (`gui/duplicate_dialogs.py`):** `SingleDuplicateDialog`, `ReviewDuplicatesDialog`, `BulkDuplicateSummaryDialog`.

---

## Chapter 35 — Reliability and Recovery System

- **Crash & power-loss recovery:** Every video's start/finish commits to SQLite immediately. On the next launch, `list_incomplete_batches()` finds any `Interrupted` batch that still has unresolved videos (ignoring videos later completed in an intact run elsewhere) and displays `IncompleteBatchRecoveryDialog`.
- **Safe retry flow:** Clicking **Resume Remaining Videos** restores recorded batch settings, calls `reconcile_partial_exports()` to delete only orphan `.tmp` files, skips completed videos, and retries the interrupted video cleanly.
- **Honest completion status:** Batches differentiate **Queue Progress (`100%`)** from **Success Rate**, displaying `"Completed With Errors"` (never `"All Done"`) with a prominent **Retry Failed Videos** button whenever failures exist.

---

## Chapter 36 — External Drive Monitoring

- **What it is:** Detects USB source or output drive disconnection without aborting the entire queue.
- **File location:** `framepick/drive_monitor.py` (444 lines).
- **Important classes:** `DriveIdentity`, `DiskSpaceReport`, `DriveWaitState`, `DriveMonitor`, `DriveWaitController`, `OutputDriveUnavailableError`, `InsufficientDiskSpaceError`.
- **How it works:**
  - Reads Windows volume serial number via `GetVolumeInformationW` so plugging in a *different* drive with the same letter is caught!
  - On disconnect, pauses processing safely, preserves the queue, shows a warning banner, and polls every **5 seconds** without freezing the GUI.
  - On reconnect, verifies volume identity & file accessibility and automatically resumes/retries.
  - Checks available output disk space before and during export, maintaining a **250 MB safety reserve**.

---

## Chapter 37 — Sleep Prevention

- **What it is:** Stops Windows from automatically entering idle sleep during active video extraction or AI enhancement.
- **File location:** `framepick/power_manager.py` (174 lines).
- **Important class / functions:** `SleepPreventionManager`, `get_sleep_manager()`, `query_unbiased_interrupt_time_sec()`.
- **How it works:**
  - Calls `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` while **deliberately NOT setting `ES_DISPLAY_REQUIRED`** so the monitor can turn off normally!
  - Uses reference-counted `active_holders` so concurrent extraction + enhancer sessions don't prematurely release the lock.
  - Restores `ES_CONTINUOUS` on completion, failure, pause, cancel, or process exit (`atexit`). Never modifies permanent Windows power settings; respects manual sleep/shutdown, critical battery, and thermal protection.

---

## Chapter 38 — Processing Time and ETA Calculation

- **What it is:** Prevents overnight sleep or USB disconnects from falsely inflating processing duration or breaking FPS/ETA.
- **File location:** `framepick/timing.py` (266 lines).
- **Important classes:** `TimerSnapshot`, `ProcessingTimer`, `BatchETAEstimator`.
- **How sleep subtraction works:** Compares monotonic wall delta against Windows `QueryUnbiasedInterruptTime` delta (which **pauses** while sleeping/hibernating). If `diff >= 2.0s`, that sleep jump is carved out of active/pause/wait buckets and placed strictly in `sleep_duration_sec`.
- **Invariant:** `wall_duration = active + paused + sleep + drive_wait`.
- **Frame-weighted ETA:** `BatchETAEstimator.from_videos()` uses actual probed frame counts (not assuming all videos have equal length!) and current measured FPS.

[Next: Volume 6 — GUI, Threading & Performance →](06-gui-threading-and-performance.md)
