# Volume 1 — Foundations & Architecture (Chapters 01–12)

[← Back to Developer Guide Index](../DEVELOPER_GUIDE.md)

---

## Chapter 01 — Project Introduction

**FramePick AI by 6A Solutions** (*"Every Frame Holds a Memory."*) is a 100% local, offline Windows desktop application and CLI utility that analyzes video footage, picks the sharpest, clearest, open-eyed, distinct photographic moments, exports landscape and smart 2:3 portrait stills, and optionally enhances photographer-selected images using Real-ESRGAN.

**In simple words:** A 10-minute wedding video contains tens of thousands of still images. Instead of scrubbing through the video taking manual screenshots, FramePick AI inspects those frames for you, ranks them by technical and photographic suitability, and exports the strongest distinct candidates—leaving the **final creative choice** to the photographer.

---

## Chapter 02 — Original Problem Statement

The project started after a real wedding photography incident:
- Original camera photographs were accidentally deleted and could not be recovered.
- Original cinematography footage (e.g., `1920×1080`, `25 FPS`, `~29 Mbps` `.MOV` clips) was still available.
- Scrubbing thousands of frames manually was exhausting and produced blurry, blinking, or duplicate captures.
- Cloud AI APIs were unacceptable due to **client privacy** and **recurring cost**.

> **Honest boundary:** FramePick AI extracts genuine new photographs from existing video footage. It cannot reconstruct deleted original camera files.

---

## Chapter 03 — Project Objectives and Scope

**Core objectives:**
1. Fully local, offline processing with zero paid/cloud APIs.
2. Strictly read-only source videos and collision-safe non-overwriting exports.
3. No generative face reconstruction, eye replacement, skin smoothing, or identity modification.
4. Automated extraction (`Select Folder → Start Processing → Export Best Photos`) without reference photos or pre-export approval gates.
5. Reliable overnight processing on standard Windows laptops (i7 / 16 GB RAM, CPU-only extraction + optional DirectML GPU enhancement).

**Explicitly out of scope:** Automatic final photo culling, web servers, authentication, SaaS dashboards, or cloud storage.

---

## Chapter 04 — Understanding Digital Images and Pixels

A **digital image** is a grid of tiny colored squares called **pixels**.
- Each color pixel stores 3 numbers (`0`–`255`): Red, Green, and Blue.
- **BGR vs RGB:** OpenCV (`cv2`) stores pixels in **Blue-Green-Red** order (`BGR`), while Pillow (`PIL`) and Tkinter display **Red-Green-Blue** order (`RGB`). Forgetting to convert causes blue/orange swapped colors—so you will frequently see `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.
- **Grayscale:** One brightness number per pixel (`0` = black, `255` = white). Sharpness, exposure, and hashing run faster on grayscale.
- **NumPy shape:** A `1920×1080` color image is a NumPy array of shape `(1080, 1920, 3)` (height first, width second, 3 channels) with dtype `uint8`.

---

## Chapter 05 — Understanding Videos, Frames and FPS

A **video** is simply many still images (**frames**) shown rapidly in sequence to create the illusion of motion.
- **FPS (Frames Per Second):** How many frames are displayed each second.
  - `25 FPS × 60s = 1,500 frames/minute`
  - `60 FPS × 60s × 10 min = 36,000 frames`
- **PTS (Presentation Timestamp):** The exact time index embedded inside the video container telling players *when* a frame belongs. FramePick AI records both `frame_index` and `pts` / `timestamp_sec` so it can jump back and re-decode the exact winning frame later.
- **Container vs Codec:** `.MOV` or `.MP4` is the *container* (wrapper box). `H.264` is the *codec* (compression math) inside it. **PyAV / FFmpeg** unpacks the container and decompresses the frames.

---

## Chapter 06 — Understanding Image Resolution and Aspect Ratio

- **Resolution:** Pixel dimensions written as `width × height` (e.g., `1920 × 1080` = Full HD).
- **Aspect Ratio:** The shape ratio `width : height`:
  - Landscape video `1920×1080` has ratio `16:9` (`1.778`).
  - Portrait photo `2160×3240` has ratio `2:3` (`0.667`).
- **Why you can't just resize `16:9` to `2:3`:** That would stretch people tall and skinny! Instead, `portrait_cropper.py` cuts a clean `2:3` vertical window (e.g., `720×1080` from a `1920×1080` frame) centered intelligently around the subject, and *then* upscales cleanly `3×` to `2160×3240`.
- **Chroma Subsampling (`4:4:4` vs `4:2:0`):** Standard JPEGs throw away half the color detail (`4:2:0`). FramePick AI saves JPEGs with `subsampling=0` (**`4:4:4`**), keeping full color sharpness on jewellery, makeup, and fabric edges.

---

## Chapter 07 — Complete Technology Stack

See [TECH_STACK.md](../TECH_STACK.md) for the full verified version table. In summary:
- **Runtime:** Python `3.13.6` on Windows 10/11 across **two isolated venvs** (`.venv` for extraction/GUI, `.venv-enhancer` for Real-ESRGAN).
- **Video:** `av` (PyAV `19.1.0` with bundled FFmpeg) + OpenCV fallback.
- **CV & Math:** `opencv-contrib-python` (`5.1.0.95`), `numpy` (`2.6.0`), `Pillow` (`13.0.0`). *(Note: `scipy 1.18.1` is declared in `requirements.txt` and installed in `.venv`, but currently unused.)*
- **Pretrained AI:** MediaPipe Face Landmarker (`1.5.0`, `3.58 MB`), OpenCV Zoo YuNet (`0.22 MB`), Real-ESRGAN `x2plus` / `x4plus` (`~64 MB` each, ONNX Runtime DirectML `1.24.4`).
- **GUI & DB:** Built-in `tkinter` / `ttk` + built-in `sqlite3`.
- **Cloud / Paid APIs:** **None.**

---

## Chapter 08 — Software Architecture

FramePick AI uses a **modular monolith** plus **one isolated AI enhancement worker subprocess**. See [ARCHITECTURE.md](../ARCHITECTURE.md) for full Mermaid diagrams.

- **Presentation layer (`framepick/gui/`):** Tkinter windows, themes, dialogs. Never runs heavy video/AI math on the main thread.
- **Orchestrator (`framepick/pipeline.py`):** Coordinates decoding, analysis, classification, scoring, deduplication, export, drive/sleep guards, and DB writes.
- **Intelligence layer:** `video_io.py` → `quality_metrics.py` & `face_analyzer.py` → `auto_classifier.py` → `scorer.py` → `deduplicator.py` → `portrait_cropper.py`.
- **Persistence & reliability layer:** `history.py`, `video_tracker.py`, `drive_monitor.py`, `power_manager.py`, `timing.py`, `error_diagnostics.py`.
- **Enhancer subsystem (`framepick/enhancer/`):** `engine.py` spawns `worker.py` in `.venv-enhancer` over JSON-lines stdin/stdout.

---

## Chapter 09 — Complete Project Folder Structure

```text
<project-root>/                  (internal dev folder name: norai)
├── app.py                       Desktop GUI entry point
├── extract_cli.py               CLI batch / benchmark entry point
├── download_models.py           One-time extraction model downloader/verifier
├── requirements.txt             Core .venv dependencies
├── setup.bat / run.bat          Windows setup & launch scripts
├── README.md / AGENTS.md        Intro & permanent AI agent instructions
├── .gitignore                   Protects DB, backups, media, venvs, models
├── framepick/                   33 Python source modules
│   ├── config.py                Paths, defaults, mode weights, target dimensions
│   ├── models_data.py           Shared dataclasses across modules
│   ├── pipeline.py              Main extraction orchestrator
│   ├── video_io.py              PyAV probe, sequential decode, exact re-decode
│   ├── quality_metrics.py       Sharpness, noise, exposure, motion, hashes, SSIM
│   ├── face_analyzer.py         MediaPipe + YuNet facial analysis
│   ├── auto_classifier.py       Live & offline scene segmentation
│   ├── scorer.py                Two-pass normalization & group-aware ranking
│   ├── deduplicator.py          Hash/SSIM/pose/time distinct frame filter
│   ├── portrait_cropper.py      Subject-aware 2:3 crop engine
│   ├── exporter.py              Atomic DSCL/DSCP export, CSV & HTML reports
│   ├── history.py               SQLite DB, migrations, duplicate check, recovery
│   ├── video_tracker.py         Unique video status reconciliation
│   ├── drive_monitor.py         External drive disconnect & disk-space checks
│   ├── power_manager.py         Win32 sleep prevention & unbiased interrupt time
│   ├── timing.py                Active/pause/sleep/wait timer & weighted ETA
│   ├── error_diagnostics.py     8 error categories & failed_videos.csv
│   ├── enhancer/                Real-ESRGAN engine, worker, provenance, RRDBNet
│   └── gui/                     Single-window shell, theme, icons, widgets, enhancer, tracker, history, review, duplicates
├── models/                      Local AI weights (gitignored)
├── tests/                       8 test suites + 2 enhancer benchmarks
├── docs/                        Technical docs & this 50-chapter guide
├── .cache/                      SQLite DB, UI prefs, backups, pip cache (gitignored)
├── .tmp/                        Temporary workspace files (gitignored)
├── .staging/                    Isolated upgrade sandboxes (gitignored)
├── .venv/ / .venv-enhancer/     Isolated Python environments (gitignored)
└── Output/                      Exported photos, HTML & CSV reports (gitignored)
```

---

## Chapter 10 — Application Entry Point and Startup Sequence

- **What it is / Why it exists:** `app.py` and `run.bat` provide a clean, double-click Windows launcher.
- **File locations:** `run.bat`, `app.py` (25 lines).
- **Important functions:** `main()` in `app.py`.
- **Execution flow:**
  1. `run.bat` sets `TEMP` and `TMP` to `.tmp\` inside the project folder and verifies `.venv\Scripts\python.exe` exists.
  2. `app.py` adds `PROJECT_ROOT` to `sys.path`, configures logging (`INFO`), creates `FramePickApp()`, and calls `app.run()` (`root.mainloop()`).
  3. Inside `FramePickApp.__init__`: enables Windows DPI awareness → loads saved theme from `.cache/ui_prefs.json` → applies ttk dark theme & DWM titlebar → opens `.cache/processing_history.db` (running safe additive migrations) → builds single-window persistent shell (header, content host, contextual footer) and instantiates all 6 views (`grid()`/`grid_remove()` state retention) → checks `list_incomplete_batches()` to offer crash recovery if needed.
- **Common failures:** Missing `.venv` (run `setup.bat`), or launching two copies simultaneously (avoid for concurrent DB writes).
- **What not to break:** Keep `TEMP`/`TMP` redirection so recovery drives are never touched.

---

## Chapter 11 — Configuration and Application Settings

- **What it is:** Central constants, photography mode weights, dimension calculators, and `ExtractionConfig`.
- **File location:** `framepick/config.py` (255 lines).
- **Important class:** `ExtractionConfig` (defaults: `mode=MODE_AUTO`, `num_best=5`, `num_alternatives=3`, `min_time_sep_sec=1.5`, `analysis_mode="full"`, `export_format="jpeg"`, `jpeg_quality=100`, `jpeg_subsampling=0`, `output_resolution_mode=RES_2X_UHD`, `export_orientation=ORIENT_BOTH`, `max_faces=20`).
- **Important functions:**
  - `normalize_weights(weights)` — guarantees custom weights sum to `1.0` (falls back to `Portrait` if all zero).
  - `compute_target_dimensions(src_w, src_h, mode, ...)` — preserves aspect ratio (`1920×1080 → 3840×2160` in `2x Upscale`).
  - `compute_portrait_target_dimensions(crop_w, crop_h, mode, ...)` — returns exact `(2160, 3240)` when crop matches `2:3` within `0.004` tolerance (prevents `2160×3238` rounding drift!).
- **Staging fallback note:** `MODELS_DIR` resolves `PROJECT_ROOT / "models"` in production and falls back to `../../models` **only** when `PROJECT_ROOT.parent.name == ".staging"`.
- **Where to edit:** To tweak default settings or mode weights, edit `MODE_WEIGHTS` or `ExtractionConfig` in `config.py`.
- **What not to break:** Keep `WEIGHT_KEYS` synchronized with `scorer.py` and `_WeightsDialog` in `gui/main_window.py`.

---

## Chapter 12 — Data Structures and Python Dataclasses

A Python **`@dataclass`** is a clean container object with named, typed fields—much safer and easier to read than passing loose dictionaries everywhere.

- **File location:** `framepick/models_data.py` (377 lines).
- **Important classes:**
  - `VideoMetadata` — probed path, width, height, FPS, frame count, duration, rotation, codec, file size.
  - `FaceMetrics` — bbox, confidence, `is_foreground`, landmarks flag, `source` (`"mediapipe"` or `"yunet+mediapipe"`), sharpness/noise, eye openness/status/confidence/glasses, head yaw/pitch/roll, gaze, smile/expression, pose vector, eye boxes.
  - `SceneSegment` — scene number, start/end frame & timestamp, detected primary mode, modifiers, confidence, uncertainty flag, applied scoring weights.
  - `FrameMetrics` — complete analysis record for **one** frame (sharpness, exposure, motion, `faces[]`, counts, normalized scores, penalties, `total_score`, `dhash`, `phash`, `thumb_gray`, scene fields).
  - `SelectedCandidate` — a winning Best or Alternative frame ready for export/review (paths, orientation, sequence number, portrait crop box, skip reason, `metrics`).
  - `VideoExtractionResult` — final summary returned per processed video (counts, exported paths, scenes, timing, errors).
  - `ProgressUpdate` — lightweight message pushed from worker thread to GUI queue.
- **Why this matters:** `pipeline.py` keeps only lightweight `FrameMetrics` objects (no full `1920×1080` RGB frames!) in RAM during analysis, keeping memory low on 16 GB machines.

[Next: Volume 2 — Video, CV & AI Analysis →](02-video-cv-and-ai-analysis.md)
