# System Architecture — FramePick AI

Verified against the deployed production codebase (`v1.1.0-qt`, `2026-12-31`).

- **Default desktop UI (`run.bat` → `app_qt.py`):** **PySide6 (Qt 6)** Obsidian Studio shell (`framepick/ui_qt/`) running inside `.venv`, using `QStackedWidget` across all 6 screens, `QPainter` custom controls, crisp inline SVG icons, and Qt Signals/Slots (`backend_bridge.py`).
- **Legacy fallback UI (`run_legacy.bat` → `app.py`):** Preserved **Tkinter / ttk** shell (`framepick/gui/`).

---

## 1. Architectural Style

FramePick AI is a **local modular monolith** written in Python with **one isolated worker subprocess** for Real-ESRGAN AI enhancement:

- **Main process (`.venv`)**: Tkinter/ttk desktop GUI, background worker thread(s), video decoding (PyAV/FFmpeg), computer vision & MediaPipe/YuNet analysis, scoring, deduplication, portrait cropping, export, SQLite history, and Windows reliability monitors.
- **Enhancer worker process (`.venv-enhancer`)**: Persistent JSON-lines stdio subprocess (`framepick/enhancer/worker.py`) executing tiled ONNX Runtime DirectML (or CUDA/CPU) inference so heavy ML runtimes remain isolated from GUI and MediaPipe dependencies.

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    U["Photographer"] --> GUI["Desktop GUI (framepick/gui/)"]
    CLI["CLI (extract_cli.py)"] --> PIPE["Extraction Pipeline (pipeline.py)"]
    GUI --> PIPE
    GUI --> ENH_UI["AI Photo Enhancer UI (enhancer_window.py)"]
    GUI --> TRK_UI["Video Tracker & History UI"]

    PIPE --> VIO["Video Decoder (video_io.py / PyAV)"]
    VIO --> QM["Quality Metrics (quality_metrics.py)"]
    VIO --> FA["Face Analyzer (face_analyzer.py / MediaPipe + YuNet)"]
    QM --> AC["Auto Classifier & Scenes (auto_classifier.py)"]
    FA --> AC
    AC --> SC["Two-Pass Scorer (scorer.py)"]
    SC --> DD["Deduplicator (deduplicator.py)"]
    DD --> PC["Smart Portrait Cropper (portrait_cropper.py)"]
    DD --> EXP["Atomic Exporter & Reports (exporter.py)"]
    PC --> EXP

    PIPE --> REL["Reliability Layer (power_manager, drive_monitor, timing, error_diagnostics)"]
    PIPE --> DB[("SQLite DB (.cache/processing_history.db)")]
    TRK_UI --> DB
    EXP --> OUT["Output/ (Best_Photos, Alternative_Frames, Review, Reports)"]

    OUT --> MAN["Manual Photographer Selection"]
    MAN --> ENH_UI
    ENH_UI --> ENG["Enhancer Engine (enhancer/engine.py)"]
    ENG --> PROV["CSV Provenance (enhancer/provenance.py)"]
    ENG <-->|"JSON-lines stdin/stdout"| WRK["Isolated Worker (.venv-enhancer / worker.py)"]
    WRK --> EOUT["Output/Enhanced/"]
```

---

## 3. Application Startup Sequence

```mermaid
sequenceDiagram
    participant L as run.bat
    participant A as app.py
    participant T as gui/theme.py
    participant M as FramePickApp (main_window.py)
    participant H as ProcessingHistoryStore
    participant R as Recovery Dialog

    L->>A: Start .venv\Scripts\python.exe app.py
    A->>M: Instantiate FramePickApp()
    M->>T: enable_windows_dpi_awareness()
    M->>T: load_saved_theme_name() (.cache/ui_prefs.json)
    M->>T: apply_dark_theme(root) + DWM dark titlebar
    M->>H: Open .cache/processing_history.db & run safe schema migration
    M->>M: Build Single-Window Shell (Header + Content Host + Footer)
    M->>M: Instantiate Views (Extractor, Active Processing, Review Gallery, Enhancer, Video Tracker, History)
    M->>M: Switch active view via grid() / grid_remove() (state always preserved)
    M->>H: list_incomplete_batches() (after GUI idle)
    alt Unresolved interrupted batch exists
        M->>R: Show IncompleteBatchRecoveryDialog
    end
    M->>M: Start queue polling loop (root.after)
```

---

## 4. Module Dependency Map

| Layer | Modules | Depends On |
|---|---|---|
| **Entry Points** | `app.py`, `extract_cli.py`, `download_models.py` | `gui/main_window.py`, `pipeline.py`, `exporter.py`, `config.py` |
| **Core Contracts** | `config.py`, `models_data.py` | Python stdlib, `numpy` |
| **Media & Analysis** | `video_io.py`, `quality_metrics.py`, `face_analyzer.py` | `av`, `cv2`, `numpy`, `mediapipe`, `config.py`, `models_data.py` |
| **Decision Logic** | `auto_classifier.py`, `scorer.py`, `deduplicator.py`, `portrait_cropper.py` | `numpy`, `cv2`, `config.py`, `models_data.py`, `quality_metrics.py` |
| **Export & Reports** | `exporter.py` | `PIL`, `cv2`, `config.py`, `models_data.py`, `portrait_cropper.py` |
| **Reliability & Data** | `history.py`, `video_tracker.py`, `drive_monitor.py`, `power_manager.py`, `timing.py`, `error_diagnostics.py` | `sqlite3`, `ctypes`, `config.py`, `history.py` |
| **Orchestration** | `pipeline.py` | Media, Analysis, Decision, Export, Reliability |
| **AI Enhancement** | `enhancer/engine.py`, `enhancer/provenance.py`, `enhancer/rrdbnet.py`, `enhancer/worker.py` | `subprocess`, `cv2`, `PIL`, `onnxruntime-directml`, `psutil`, `torch` (setup only) |
| **Presentation** | `gui/theme.py`, `gui/icons.py`, `gui/widgets.py`, `gui/main_window.py`, `gui/enhancer_window.py`, `gui/history_window.py`, `gui/tracker_window.py`, `gui/review_gallery.py`, `gui/duplicate_dialogs.py` | `tkinter`, `PIL` (`ImageDraw`, `ImageTk`), `cv2`, `pipeline.py`, `history.py`, `video_tracker.py`, `enhancer/engine.py` |

---

## 5. Video Processing & Two-Pass Selection Pipeline

1. **Pre-flight checks**: `DriveMonitor` checks source readability, output writability, and available disk space (including 250 MB safety reserve). `SleepPreventionManager` acquires `ES_CONTINUOUS | ES_SYSTEM_REQUIRED`.
2. **Metadata probe**: `probe_video()` reads resolution, FPS, frame count, duration, and rotation metadata via PyAV (with OpenCV fallback).
3. **Pass 1 — Sequential scan & analysis**:
   - In `full` mode, every frame is decoded once; in `fast` mode, strided frames are scored and local windows around peaks are refined.
   - `quality_metrics.py` computes global/central/background sharpness, detail density, noise sigma, exposure, motion stability, `dHash`, `pHash`, and downscaled grayscale thumb.
   - `face_analyzer.py` runs MediaPipe Face Landmarker (supplemented by YuNet for crowded shots up to 20 faces) and computes original-resolution face/eye sharpness, EAR + blendshape eye openness, glasses check, head pose (transform matrix or `solvePnP`), iris gaze, and expression.
   - In `Auto Detect`, `LiveAutoDetector` provides provisional live mode/scene updates with hysteresis.
   - When `preview_callback` is supplied, `pipeline.py` throttles live preview delivery to `≥ 0.5s` (`≤ 2 Hz`), resizes already-decoded frames to max width `640px` (`cv2.INTER_AREA`), converts BGR→RGB, and wraps the callback in `try/except: pass` so UI preview can never interrupt processing.
4. **Scene segmentation**: `segment_video_scenes()` detects hard cuts (`dHash ≥ 22` and `pHash ≥ 20`), bridges temporary face dropouts (`≤ 1.10s`), applies time-based temporal smoothing (`±0.28s` half-window), and assigns final `SceneSegment` objects.
5. **Pass 2 — Normalization & scoring**: `score_frames_by_scenes()` (Auto) or `score_frames()` (Manual/fixed) normalizes sharpness across comparable frames using the **5th–95th percentile**, applies `focus_miss_penalty`, `missing_face_penalty`, and `group_bonus`, and writes `total_score` (`0–100` heuristic).
6. **Duplicate filtering & selection**: `select_distinct_frames_by_scenes()` or `select_distinct_frames()` picks up to `num_best` best + `num_alternatives` runner-up frames respecting `dHash`, `pHash`, `SSIM`, pose distance, and `min_time_sep_sec`.
7. **Exact re-decode & export**: `redecode_exact_frames()` re-reads only shortlisted full-resolution frames from the source video. `portrait_cropper.py` computes subject-aware 2:3 crops. `exporter.py` applies optional Lanczos upscaling (`3840×2160` landscape, `2160×3240` portrait) and optional subtle sharpening, then writes JPEG Q100 `4:4:4` (or lossless PNG) via atomic `.tmp → fsync → os.link/os.rename`.
8. **Reports & persistence**: Writes 40-column CSV reports, offline HTML contact sheets, thumbnails, and commits the video record + running batch stats to SQLite.

---

## 6. AI Photo Enhancer IPC & Preview Cache

```mermaid
sequenceDiagram
    participant UI as AIPhotoEnhancerWindow (Main Thread)
    participant BG as Worker Thread
    participant BR as _PersistentWorkerBridge
    participant WK as worker.py (.venv-enhancer)
    participant FS as Output/Enhanced/

    UI->>UI: Capture EnhancementConfig & out_dir on main thread
    UI->>BG: Start thread (probe / temp preview / batch enhance)
    BG->>BR: start() (spawns worker.py subprocess)
    BR->>WK: JSON line request {cmd, model, input_png, tile_size=256, overlap=16}
    loop Each overlapping tile
        WK-->>BR: {"event":"tile","done":k,"total":N}
        BR-->>UI: ui_queue.put(("progress", ...))
    end
    WK-->>BR: {"ok":true,"output_png":...,"accel":...,"peak_mb":...}
    BG->>BG: Color-lock & blend strength (mode caps)
    BG->>FS: Save enhanced photo
    BG-->>UI: ui_queue.put(("photo_done", result))
    UI->>UI: Auto-load saved output into PreviewPairCache (LRU max_entries=6)
    Note over UI: Switching completed items reads cache/disk — ZERO extra AI inference
```

- **Subprocess cleanup:** `_PersistentWorkerBridge.close()` terminates/waits for the worker and explicitly closes `stdin`, `stdout`, and `stderr` in `finally:` blocks (verified `+0` handle leak, `0` alive workers across repeated sessions).
- **Stale-preview protection:** Every preview/load request increments `self._preview_request_id`; late responses with outdated IDs are silently ignored.
- **Shutdown safety:** `destroy()` sets `self._is_destroyed = True` and cancels all `after()` callbacks (`_poll_after_id`, `_tick_after_id`). Background `_probe` captures Tkinter variables on the main thread and checks `_is_destroyed` before queueing UI updates.

---

## 7. Single-Window Navigation, Threading & GUI Event Model

- **Persistent Single-Window Shell (`FramePickApp`):** One `tk.Tk` root owns a persistent top header (`Extractor`, `AI Photo Enhancer`, `Video Tracker`, `History`, live theme pill), a content host, and a contextual footer (`Local processing · Originals protected` + active-view actions). All 6 views remain instantiated in memory and switch via `grid()` / `grid_remove()` — preserving queue selections, settings, Before/After previews, active progress, filters, and scroll position. Compatible `Toplevel` wrappers (`AIPhotoEnhancerWindow`, `VideoTrackerWindow`, `ProcessingHistoryWindow`, `ReviewGalleryWindow`) remain for standalone callers/tests.
- **Pure-local icons & custom widgets:** `gui/icons.py` generates cached 2×-supersampled Pillow vector icons; `gui/widgets.py` provides `StudioCard`, `StudioButton`, `SegmentedControl`, `RoundedProgressBar`, `SplitExportBar`, `DonutProgressRing`, `StudioSlider`, `_DarkScrollbar` (slim auto-hiding dark pill scrollbar), `ScrollableFrame`, and `LazyThumbLoader`.
- Tkinter widgets and `tk.Variable` objects are strictly owned by the **main thread**.
- Background worker threads communicate back via `queue.Queue` (and live preview frames pass through a bounded `queue.Queue(maxsize=2)` that drops stale frames).
- `LazyThumbLoader` decodes rounded thumbnails on a single background thread with a bounded LRU cache (`max_entries=120`) and safe cancellation on view refresh/close.
- Main windows poll queues on a `100 ms` `root.after()` loop (`FramePickApp` and `EnhancerView`).
- Pause and cancel use `threading.Event` flags for cooperative, clean interruption between frames/tiles.

---

## 8. SQLite Database Schema

Location: `.cache/processing_history.db` (excluded from Git). Safe additive migrations run automatically on startup.

```mermaid
erDiagram
    batch_history ||--o{ processing_history : "batch_id"
    batch_history {
        TEXT batch_id PK
        TEXT batch_date
        TEXT started_at
        TEXT finished_at
        REAL wall_duration_sec
        REAL active_duration_sec
        REAL paused_duration_sec
        REAL sleep_duration_sec
        REAL drive_wait_duration_sec
        INTEGER total_videos_selected
        INTEGER videos_completed
        INTEGER failed_videos
        INTEGER skipped_videos
        INTEGER cancelled_videos
        INTEGER attempted_videos
        INTEGER total_frames_analyzed
        TEXT selected_mode
        TEXT detected_modes_json
        INTEGER best_landscape_count
        INTEGER best_portrait_count
        INTEGER alt_landscape_count
        INTEGER alt_portrait_count
        INTEGER total_photos_exported
        TEXT output_folder
        TEXT status
        TEXT session_id
        TEXT settings_json
        TEXT interrupted_video
        TEXT parent_batch_id
    }
    processing_history {
        INTEGER id PK
        INTEGER run_number
        TEXT filename
        TEXT source_path
        INTEGER file_size
        TEXT file_fingerprint
        TEXT added_at
        TEXT processed_at
        TEXT photography_mode
        TEXT status
        INTEGER landscape_count
        INTEGER portrait_count
        INTEGER best_landscape_count
        INTEGER best_portrait_count
        INTEGER alt_landscape_count
        INTEGER alt_portrait_count
        TEXT output_folder
        REAL processing_duration_sec
        TEXT exported_files_json
        TEXT error_message
        TEXT error_category
        INTEGER last_analyzed_frame
        INTEGER retry_count
        TEXT source_drive_available
        TEXT output_drive_available
        REAL video_duration_sec
        INTEGER total_frames
        TEXT source_origin
        TEXT session_id
        TEXT batch_id FK
        TEXT parent_batch_id
        TEXT detected_modes_json
        TEXT classification_confidence
        INTEGER classification_uncertain
        TEXT scenes_json
    }
    imported_csv_reports {
        TEXT report_key PK
        TEXT imported_at
    }
```

**Indexes (7):** `idx_bh_started_at`, `idx_bh_status`, `idx_ph_batch_id`, `idx_ph_fp_size`, `idx_ph_name_size`, `idx_ph_source_path`, `idx_ph_status`.

*(Table column counts verified directly against live schema: `processing_history = 35 cols`, `batch_history = 29 cols`, `imported_csv_reports = 2 cols`.)*

---

## 9. Reliability, Error Diagnostics & Recovery Architecture

- **Sleep Prevention (`power_manager.py`)**: Reference-counted `SleepPreventionManager` sets `ES_CONTINUOUS | ES_SYSTEM_REQUIRED` during active extraction/enhancement and always restores `ES_CONTINUOUS` on pause, completion, failure, or exit (`atexit`).
- **Accurate Timing (`timing.py`)**: `ProcessingTimer` compares monotonic wall delta against `QueryUnbiasedInterruptTime` delta; jumps `≥ 2.0s` are carved strictly into `sleep_duration_sec` so sleep/hibernate never inflates active time, pause time, drive-wait time, or FPS.
- **External Drive Monitoring (`drive_monitor.py`)**: Checks drive root availability and volume serial identity (`GetVolumeInformationW`). On disconnect, `DriveWaitController` pauses safely, preserves the queue, polls every 5 seconds, and resumes/retries once the matching volume returns. Also verifies output disk space with a 250 MB safety reserve.
- **Error Diagnostics (`error_diagnostics.py`)**: Maps exceptions into 8 canonical categories (`Drive Disconnected`, `File Not Found`, `Video Decoding Error`, `Corrupt Video`, `Insufficient Disk Space`, `Permission Error`, `Memory Error`, `Unexpected Application Error`) and writes non-overwriting 10-column `failed_videos.csv` reports.
- **Crash Recovery (`history.py` + `tracker_window.py`)**: Persists batch state and per-video status inside SQLite transactions. On next launch, `list_incomplete_batches()` identifies unfinished `Interrupted` batches (excluding videos later resolved by intact `Completed` runs) and offers `IncompleteBatchRecoveryDialog`. Before retrying an interrupted video, `reconcile_partial_exports()` deletes only orphan `.tmp` files and never touches completed photographs.

---

## 10. Configuration & Key Architectural Trade-Offs

- **Configuration (`config.py`)**: `ExtractionConfig` dataclass holds defaults (`Auto Detect`, `5` best, `3` alts, `1.5s` min separation, `full` analysis, JPEG Q100 `4:4:4`, `2x Upscale`, `Both Landscape & Portrait`). Theme preferences are persisted separately in `.cache/ui_prefs.json`.
- **Two-pass extraction vs streaming**: Keeping only lightweight `FrameMetrics` in RAM (re-decoding shortlisted full-res frames at export time) dramatically lowers peak memory on 16 GB laptops at the modest cost of one quick targeted re-decode per video.
- **Separate `.venv-enhancer` subprocess vs in-process ONNX**: Slightly higher IPC startup overhead (~1–2s), but eliminates DLL/NumPy/OpenCV/PyTorch dependency conflicts and allows clean worker lifecycle/memory reclamation.
- **Atomic non-overwriting writes vs overwrite**: Slight extra sequence-resolution logic, but guarantees zero silent photo loss or partial JPEG corruption.
