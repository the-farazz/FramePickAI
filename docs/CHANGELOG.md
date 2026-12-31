# Changelog — FramePick AI by 6A Solutions

Format inspired by [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Repository initialized on `main` (`https://github.com/the-farazz/FramePickAI.git`, initial commit `e5c5e02`, `2026-12-31`). Earlier milestones reference verified deployment dates.

---

## [Unreleased]

### Added
- Complete repository documentation & knowledge-transfer system (`AGENTS.md`, `.agents/rules/framepick-workflow.md`, `.gitignore`, `docs/DEVELOPER_GUIDE.md` + 7-volume 50-chapter guide, `TECH_STACK.md`, `ARCHITECTURE.md`, `PROJECT_STATUS.md`, `CHANGELOG.md`, `ROADMAP.md`, `DECISIONS.md`, `TESTING.md`, `TROUBLESHOOTING.md`).
- Initialized Git repository on `main` and pushed clean `66`-file baseline (`e5c5e02`) to public GitHub remote (`origin`).

### Changed
- Sanitized optional real-footage path lines in `tests/test_smart_auto_upgrade.py` to read from `FRAMEPICK_REAL_FOOTAGE_DIR` so no private client paths enter Git history.

### Deferred
- Real-world read-only Auto Detect benchmark on `NWV_2270.MOV` (external source drive intentionally disconnected).

---

## [1.0.0] — Obsidian Studio Single-Window UI Redesign Deployed (2026-12-31, Commit `bbac287`)

### Added
- **Single-window persistent shell (`framepick/gui/main_window.py`)**: Persistent top header (`FramePick AI / by 6A Solutions`, 4 navigation tabs, live theme selector pill), persistent content host keeping all views alive via `grid()`/`grid_remove()` so switching tabs preserves state, and persistent contextual footer (`Local processing · Originals protected` + screen-specific actions).
- **All 6 redesigned screens**: `Extractor` (idle queue & settings), `AI Photo Enhancer` (`EnhancerView`), `Video Tracker` (`VideoTrackerView`), `Processing History` (`HistoryView`, defaulting to `Batch History`), nested `Review Gallery` (`ReviewGalleryView`), and nested `Active Processing` (live preview frame, progress bars, queue icons, drive-wait alert banner, KPI strip). Compatible `Toplevel` wrappers preserved for standalone callers/tests.
- **Pure-local vector icons (`framepick/gui/icons.py`)**: 2×-supersampled Pillow icons with theme-color caching plus rounded thumbnail and placeholder generators.
- **Custom darkroom widgets (`framepick/gui/widgets.py`)**: `StudioCard`, `StudioButton`, `SegmentedControl`, `RoundedProgressBar`, `SplitExportBar`, `DonutProgressRing`, `StudioSlider`, `_DarkScrollbar` (slim auto-hiding dark pill scrollbar), `ScrollableFrame`, and `LazyThumbLoader` (single worker thread, bounded LRU `max_entries=120`, cancellation).
- **Throttled live preview hook (`framepick/pipeline.py`)**: Optional `preview_callback` (default `None`), throttled to `≥ 0.5s` (`≤ 2 Hz`), downscaled to max width `640px` (`cv2.INTER_AREA`), BGR→RGB, delivered via drop-stale `queue.Queue(maxsize=2)`.
- **Regression suite (`tests/test_obsidian_ui_redesign.py`)**: 5 automated tests verifying single-window state retention, independent manual checkboxes, failed enhancer visibility without duplicate inference, 3 live themes + responsive viewports, and preview-hook speed/memory benchmark.

### Fixed
- High-DPI (`200% DPI` on `2880×1800`) layout adjustments: removed fixed header/footer `grid_propagate(False)` heights, widened Enhancer right sidebar and wrapped it in `ScrollableFrame`, enforced uniform Video Tracker column widths, fixed `HistoryView` `initial_tab="batches"` initialization order, tightened Review Gallery frame-step controls, ensured uniform KPI strip theme colors and folder icon on Active Processing.

### Testing Evidence (`-W error::ResourceWarning`, Isolated Temp Dir)
- `test_obsidian_ui_redesign.py`: **5 / 5 PASS** (`23.04s`, `0` warnings; preview hook 120fr bench: Off `4.61s / 30.0 FPS / 7.4 MB` vs On `3.44s / 39.1 FPS / 7.6 MB`, 5 callbacks)
- `test_audit_defect_fixes.py`: **4 / 4 PASS** (`9.47s`, `0` warnings)
- `test_smart_auto_upgrade.py`: **PASS** (Phases 14A–C, `0` warnings; `G:` skipped)
- `test_refinement_stability.py`: **9 / 9 PASS** (`19.99s`, `0` warnings)
- `test_reliability_upgrade.py`: **15 / 15 PASS** (`10.10s`, `0` warnings)
- `test_realesrgan_and_distortion.py`: **5 / 5 PASS** (`78.74s`, `0` warnings; `Zero runtime dependency on .staging`)

### Deployment Status
- **Deployed to Production & Pushed (`bbac287`)** (`2026-12-31`). Backup: `.cache/backup_before_obsidian_ui_20261231_175249`. Staging-only `rrdbnet.py` fallback excluded.

---

## [1.0.0] — Production Audit Defect Fixes Deployed (2026-12-31)

### Fixed
- **History Window & Batch Details crash (`framepick/history.py`)**: Moved misplaced `total_best_photos`, `total_alt_photos`, and `display_modes` properties from `IncompleteBatchInfo` back onto `BatchRecord`. Verified against an isolated copy of the populated production DB (`5` batches, `BATCH-20261230-014304-611F` `total_best_photos == 168`).
- **Review Gallery crash (`framepick/gui/review_gallery.py`)**: Removed unsupported `width=360` option from `ttk.Treeview(...)`. Verified Review Gallery, `_FaceZoomDialog`, `_CompareDialog`, and `_ManualCropDialog` across all 3 themes.
- **AI Enhancer background probe thread safety (`framepick/gui/enhancer_window.py`)**: Captured `out_dir` on the main thread before spawning `_probe_hardware_async`, stored `_probe_worker`, and guarded engine creation and `_ui_queue.put()` with `if not self._is_destroyed:`.
- **ROI & Weights dialog theme synchronization (`framepick/gui/main_window.py`)**: Switched `_ROISelectorDialog` and `_WeightsDialog` from static `BG_ROOT` to dynamic `get_theme_palette()` and added `enable_dark_titlebar()`.

### Changed (Tests Only)
- Added `tests/test_audit_defect_fixes.py` (4 regression tests covering all 4 fixes + crash recovery preservation).
- Updated `tests/test_smart_auto_upgrade.py`: replaced outdated window title assertion (`"ChatGPT"`) with `"FramePick AI — Automated Local Video Frame Extractor"`, and updated deprecated PyAV `stream.*` attributes to `stream.cctx.*`.

### Testing Evidence
- `test_audit_defect_fixes.py`: **4 / 4 PASS** (`4.56s`, `0` warnings)
- `test_smart_auto_upgrade.py`: **PASS** (Phases 14A, 14B, 14C, `0` warnings; `G:` drive skipped)
- `test_refinement_stability.py`: **9 / 9 PASS** (`8.17s`, `0` warnings)
- `test_reliability_upgrade.py`: **15 / 15 PASS** (`8.12s`, `0` warnings)
- `test_realesrgan_and_distortion.py`: **5 / 5 PASS** (`80.10s`, `0` warnings)

### Deployment Status
- **Deployed to Production** (`2026-12-31`). Backup: `.cache/backup_before_audit_fixes_20261231_161147`. Staging-only `rrdbnet.py` fallback excluded.

---

## [1.0.0] — Studio 3-Theme UI/UX Polish (2026-12-31)

### Added
- Three curated darkroom/studio themes in `framepick/gui/theme.py`: `Obsidian Studio` (default), `Carbon Neutral`, and `Midnight Gold`.
- Live theme switching persisted in `.cache/ui_prefs.json`, Windows 10/11 DWM dark titlebars, and HiDPI awareness.

### Deployment Status
- **Deployed to Production** (`2026-12-31`). Backup: `.cache/backup_before_ui_theme_20261231_143545`.

---

## [1.0.0] — Refinement & Stability Upgrade (2026-12-31)

### Added / Changed
- **Automatic Before/After Preview (`gui/enhancer_window.py`)**: Automatically displays original vs actual saved output after single/batch enhancement with zero extra AI inference, clickable completed list, Up/Down keyboard navigation, bounded LRU `PreviewPairCache(max_entries=6)`, stale-request ID guard, and Fit/100% synchronized pan/zoom.
- **Exact `2160×3240` Portrait Resolution (`config.py`, `portrait_cropper.py`, `exporter.py`, `enhancer/engine.py`)**: Eliminated integer-rounding drift (`2160×3238` → exact `2160×3240`) across even, odd, and headroom-tightened crops with no stretching (`circle ratio=1.00000`).
- **Auto Detect Scene Stability (`auto_classifier.py`)**: Added time-based dropout bridging (`≤ 1.10s`), FPS-invariant temporal majority smoothing (`±0.28s` half-window), and hysteresis. Synthetic 120s/3000f benchmark improved live switches `26 → 6`, micro-scenes `<0.6s` `9 → 0`, and primary accuracy `96.10% → 100.00%`.

### Fixed
- Eliminated Tkinter invalid command `_poll_queue` errors during `AIPhotoEnhancerWindow` destruction via `_is_destroyed` + `after_cancel()`.
- Closed `stdin`/`stdout`/`stderr` pipes cleanly in `_PersistentWorkerBridge.close()` (fixed 3 `ResourceWarning: unclosed file` warnings).

### Deployment Status
- **Deployed to Production** (`2026-12-31`). Backup: `.cache/backup_before_refinement_stability_20261231_143403`.

---

## [1.0.0] — Reliability, Recovery & Video Tracking System (2026-12-30)

### Added
- **Sleep Prevention (`power_manager.py`)**: `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` while allowing monitor sleep; restored cleanly on pause/exit.
- **External Drive Monitoring (`drive_monitor.py`)**: Volume serial checks, disconnect auto-pause, 5-second non-blocking reconnect polling, output drive protection, and 250 MB disk-space safety reserve.
- **Video Tracker & Folder Dashboard (`video_tracker.py`, `gui/tracker_window.py`)**: Fingerprint-based unique video tracking across 9 statuses, non-overlapping remaining counts, and `Retry Failed Only`.
- **Crash & Power-Loss Recovery (`history.py`, `IncompleteBatchRecoveryDialog`)**: Persistent SQLite batch queue, orphan `.tmp` reconciliation (`reconcile_partial_exports()`), and atomic non-overwriting writes.
- **Accurate Timing & Error Diagnostics (`timing.py`, `error_diagnostics.py`)**: Tracks active, paused, sleep (`QueryUnbiasedInterruptTime`), and drive-wait durations separately; frame-weighted ETA; 8 canonical error categories; non-overwriting `failed_videos.csv`.
- **Honest Completion Statuses**: Distinguished `Completed Successfully` vs `Completed With Errors` instead of reporting 100% / "All Done" when failures occurred.

### Fixed
- Fixed false recovery prompts on superseded interrupted batches once their videos succeeded elsewhere.
- Fixed two unclosed SQLite `ResourceWarning`s in reliability tests.

### Deployment Status
- **Deployed to Production** (`2026-12-30`). Backup: `.cache/backup_before_reliability_20261230_135012`.

---

## [Pre-Release Milestones] — Core Extractor, Dual Orientation, Auto Detect & AI Enhancer

*(Exact dates for earliest phases are not recorded in Git since no repo exists yet; summarized from verified deployed modules.)*

### Added
- **Core Video Extraction Engine (Phases 1–4)**: Sequential PyAV/FFmpeg decoding (OpenCV fallback), YuNet + MediaPipe Face Landmarker analysis, sharpness/eyes/gaze/expression metrics, 7 initial scoring profiles, `dHash`/`pHash`/`SSIM` duplicate filtering, Tkinter desktop GUI, Review Gallery, offline HTML contact sheets, CSV reports, and `extract_cli.py`.
- **4K UHD Lanczos & Camera Naming**: Default JPEG Q100 `4:4:4` (`subsampling=0`), `2x Upscale` (`3840×2160` for 1080p), optional subtle optical sharpening, and collision-safe `DSCL`/`DSCP` camera-style filenames.
- **Smart 2:3 Portrait Cropping & Dual-Orientation Export**: Subject-aware crop using face position, lead room, and torso/jewellery/dupatta saliency; `Both Landscape & Portrait` default (`3840×2160` + `2160×3240`).
- **Smart Auto Detection & Batch History**: `Auto Detect (Recommended)` dynamic scene segmentation, 40-column CSV scene provenance, and SQLite `processing_history` + `batch_history` tables.
- **AI Photo Enhancer**: Isolated `.venv-enhancer` worker running official `RealESRGAN_x2plus` / `RealESRGAN_x4plus` ONNX models via DirectML GPU (or CPU fallback), 4 conservative identity-preserving modes, blend strength control (default `35%`; preferred bridal full-length preset `80%`), and optional CSV provenance source reconstruction.
