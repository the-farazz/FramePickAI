# FramePick AI by 6A Solutions

### Every Frame Holds a Memory.

**FramePick AI** is a 100% local, offline Windows desktop application and CLI utility that analyzes video footage, identifies the sharpest, open-eyed, camera-facing, distinct photographic moments, exports high-resolution landscape and smart 2:3 portrait photographs, and optionally enhances photographer-selected stills with Real-ESRGAN.

> **Product Version:** `1.0.0` • **Status:** Production Deployed (`2026-12-31`, **PySide6 / Qt 6 Obsidian Studio default via `run.bat`**; legacy Tkinter fallback via `run_legacy.bat`) • **4 / 4 PySide6 Suites + Core Backend Verification Passing**

---

## Problem Statement

FramePick AI was created after a real wedding photography incident where original camera photographs were accidentally deleted and unrecoverable, while original cinematography footage remained intact. Manually scrubbing through thousands of video frames and taking screenshots is slow and produces blurry, blinking, or duplicate captures.

FramePick AI solves that workflow by automatically evaluating video frames and exporting genuine, usable photographic candidates directly from the source footage—while **preserving full creative control for the photographer** to choose the final deliverables. *(It extracts new photographs from existing video; it cannot reconstruct deleted camera RAW/JPEG files.)*

## Project Objectives

- Extract the highest-quality genuine frames from wedding and event video footage without cloud uploads or paid APIs.
- Keep source videos strictly read-only and protect previously exported photographs from accidental overwrite.
- Prioritize facial sharpness, open eyes, camera gaze (or emotion in Candid mode), and distinct poses.
- Support optional, identity-preserving Real-ESRGAN enhancement after manual photo shortlisting.
- Remain reliable during long overnight batches (sleep prevention, external drive disconnection pause/resume, crash recovery, accurate active timing).

## Main Features

- **Smart Auto Detection (`Auto Detect (Recommended)`)** — Dynamically segments videos into sustained scenes (`Portrait`, `Couple`, `Family Group`, `Candid`, `Movement`, `Details`, plus conservative `Balanced (Uncertain)`) with time-based dropout bridging and hysteresis.
- **8 Photography Modes** — `Auto Detect`, `Portrait`, `Couple`, `Family Group`, `Candid`, `Movement`, `Details`, and `Manual` (custom weights and optional foreground ROI box).
- **Two-Pass Scoring & Duplicate Filtering** — Robust 5th–95th percentile sharpness normalization, focus-miss and missing-face penalties, plus `dHash`, `pHash`, fast `SSIM`, facial pose vectors, and minimum time separation.
- **Automatic Smart 2:3 Portrait Cropping & Dual-Orientation Export** — Subject-aware crop using face position, gaze lead room, and torso/jewellery/dupatta saliency below the face (`Landscape Only`, `Portrait Only`, or `Both Landscape & Portrait`).
- **Camera-Style Naming & High-Quality Export** — `DSCL<num><seq>.JPG` (`3840×2160`) and `DSCP<num><seq>.JPG` (`2160×3240`), JPEG Quality 100 with true `4:4:4` chroma subsampling (`subsampling=0`), optional Lanczos upscaling and subtle optical sharpening, or lossless PNG.
- **Independent AI Photo Enhancer** — Isolated `.venv-enhancer` worker running official `RealESRGAN_x2plus` / `RealESRGAN_x4plus` ONNX models (AMD/DirectML GPU, optional CUDA, or CPU fallback) with automatic Before/After saved preview, Up/Down keyboard navigation, bounded LRU cache, Fit/100% synchronized zoom & pan, and optional CSV provenance reconstruction.
- **Reliability, Recovery & Video Tracker** — Windows sleep prevention (`SetThreadExecutionState`), source/output drive disconnect detection and auto-resume polling, SQLite processing & batch history, fingerprint-based duplicate detection, `Video Tracker` dashboard, incomplete batch recovery, `failed_videos.csv` diagnostics, and disk-space / atomic non-overwriting writes.
- **Obsidian Studio Single-Window Desktop UI (6 Redesigned Screens) & 3 Studio Themes** — Unified single-window navigation (`Extractor`, `AI Photo Enhancer`, `Video Tracker`, `History`, plus nested `Active Processing` and `Review Gallery`) preserving state across tab switches via `grid()`/`grid_remove()`, custom Canvas widgets (`StudioCard`, `StudioButton`, `SegmentedControl`, `RoundedProgressBar`, `SplitExportBar`, `DonutProgressRing`, `StudioSlider`, slim auto-hiding dark scrollbars), lazy rounded thumbnails (`LazyThumbLoader`), pure-local 2×-supersampled Pillow vector icons, throttled live video preview (`≤ 2 Hz`, `640px`), and live switching between `Obsidian Studio` (default), `Carbon Neutral`, and `Midnight Gold`.

## Supported Workflows

1. **Automated Extraction (GUI or CLI):**
   `Select Folder / Videos → Start Processing → Automatic Export (Landscape + Smart Portrait + CSV + HTML)`
2. **Manual Shortlisting (Outside or via Review Gallery):**
   `Photographer Reviews Extracted Candidates → Chooses Final Favorites`
3. **Optional AI Enhancement:**
   `Open AI Photo Enhancer → Select Favorites → Enhance with Real-ESRGAN → Automatic Before/After Review`

*(The application never performs automatic final photo culling and never requires reference photographs or a pre-export approval gate.)*

## System & Hardware Requirements

Verified against the current codebase and test environment:

- **Operating System:** Windows 10 or Windows 11 (native Win32 APIs used for DPI awareness, dark titlebars, sleep prevention, drive identity, and disk space checks).
- **Python:** Python `3.11+` declared in `setup.bat`; **actually installed and verified on Python `3.13.6`** in both `.venv` and `.venv-enhancer`.
- **Hardware Verified:** Standard multi-core x64 CPU (works 100% CPU-only for extraction and enhancement). Tested real-world reference machine uses an Intel Core i7 9th Gen, 16 GB RAM, and AMD Radeon Pro 560X (accelerated via ONNX Runtime DirectML for Real-ESRGAN). *No formal minimum CPU/RAM floor has been benchmarked beyond this environment.*
- **Disk Space:** Keep the project, virtual environments, `.cache/`, `.tmp/`, `models/`, and `Output/` on a healthy local disk separate from any drive awaiting data recovery. Model assets occupy ~259 MB total (`~3.8 MB` extraction + `~255.8 MB` Real-ESRGAN `.pth` and `.onnx` files).

## Installation & One-Time Model Setup

### 1. Core Extraction Environment (`.venv`)

Run once from the repository root:

```bat
setup.bat
```

`setup.bat` creates `.venv`, directs pip cache and temp files inside `.cache\pip` and `.tmp`, installs `requirements.txt`, and downloads the two official extraction models into `models/`:

- `models/face_landmarker.task` (MediaPipe Tasks Face Landmarker, `3.58 MB`)
- `models/face_detection_yunet_2023mar.onnx` (OpenCV Zoo YuNet, `0.22 MB`)

Verify offline extraction models anytime:

```bat
.venv\Scripts\python.exe download_models.py --verify-only
```

### 2. Optional AI Photo Enhancer Environment (`.venv-enhancer`)

The AI Photo Enhancer runs in a separate isolated virtual environment so PyTorch, ONNX, and DirectML never conflict with MediaPipe or OpenCV GUI packages. There is currently no automated `.bat` wrapper for `.venv-enhancer`; see [docs/TECH_STACK.md](docs/TECH_STACK.md) and [docs/TESTING.md](docs/TESTING.md) for the exact verified package list and one-time model export command:

```bat
.venv-enhancer\Scripts\python.exe -m framepick.enhancer.rrdbnet
```

That downloads the official `RealESRGAN_x2plus.pth` / `RealESRGAN_x4plus.pth` weights and exports fixed `256×256` tile ONNX graphs into `models/realesrgan/`.

## Launch & Basic Usage

### Desktop GUI

```bat
run.bat
```

Or directly:

```bat
.venv\Scripts\python.exe app.py
```

1. Use **Extractor** to click **Add folder** or **Add videos** (`Select Folder / Videos`).
2. Configure **Output folder**, **Photography mode** (`Auto Detect` default), **Photos per video** (`5` default), **Analysis** (`Full scan` examines every frame; `Fast scan` strides and refines around peaks), **Format** (`JPEG` Q100 `4:4:4` default, or lossless `PNG`), **Resolution** (`4K UHD · 2× upscale` default), and **Orientation** (`Both` default).
3. Click **Start Processing**. The nested **Active Processing** screen displays a live throttled decoded frame preview (`≤ 2 Hz`, `640px`), current video and batch progress bars, live queue status icons, active/paused/sleep/drive-wait timing, KPI strip, and `Cancel` / `Pause` footer controls.
4. Switch tabs anytime without losing state: **Video Tracker** (donut progress ring, 4 KPI counters, fingerprint status table, `Retry failed only` / `Process remaining`), **History** (`Batch History` & `Video History` with inline details and split export bar), nested **Review Gallery** (`100% Face Zoom`, `Compare`, `Manual Crop`, independent manual checkboxes, frame stepping `« -5` / `‹ Prev` / `Next ›` / `+5 »`), and **AI Photo Enhancer** (side-by-side saved Before/After, filmstrip check/fail badges, custom `StudioSlider`, scrollable settings sidebar, zero duplicate AI inference).

### Command-Line Usage (`extract_cli.py`)

```bat
:: Default: JPEG Q100 4:4:4, 2x Lanczos (3840x2160 landscape + 2160x3240 portrait)
.venv\Scripts\python.exe extract_cli.py --input "D:\Wedding_Footage\NWV_2068.MOV" --output "Output" --mode "Auto Detect (Recommended)" --count 5 --speed full --benchmark

:: Family Group, Landscape Only, Subtle Sharpening
.venv\Scripts\python.exe extract_cli.py --input "D:\Wedding_Footage" --output "Output" --mode "Family Group" --count 5 --orientation landscape --subtle-sharpen

:: Original Resolution, Lossless PNG
.venv\Scripts\python.exe extract_cli.py --input "D:\Wedding_Footage\NWV_2068.MOV" --output "Output" --mode Portrait --count 5 --format png --resolution original --benchmark
```

Supported video extensions (`framepick/config.py`): `.mov`, `.mp4`, `.m4v`, `.mkv`, `.avi`, `.mts`, `.m2ts`.
Supported enhancer image extensions (`framepick/enhancer/engine.py`): `.jpg`, `.jpeg`, `.png`, `.webp`, `.tif`, `.tiff`, `.bmp`.

## Output Structure & Naming

```text
Output/
├── Best_Photos/
│   ├── Landscape/          DSCL20681.JPG  (3840x2160, JPEG Q100 4:4:4)
│   └── Portrait/           DSCP20681.JPG  (2160x3240, smart 2:3 crop, JPEG Q100 4:4:4)
├── Alternative_Frames/
│   ├── Landscape/          Distinct runner-up landscape poses
│   └── Portrait/           Distinct runner-up portrait poses
├── Enhanced/               Optional AI-enhanced exports (separate from originals)
├── Review/                 index.html + per-video offline contact sheets + thumbs/
└── Reports/                all_extracted_photos.csv (40 cols) + per-video CSV + failed_videos*.csv
```

- **Camera-style filenames:** `DSCL` (landscape) or `DSCP` (portrait) + digits extracted from source video name + 1-based per-video sequence + uppercase `.JPG`/`.PNG` (e.g., `NWV_2068.MOV` → `DSCL20681.JPG` and `DSCP20681.JPG`).
- **Collision-safe atomic writes:** Written to `.tmp` → `fsync` → hard-link/rename without ever overwriting existing photographs.

## Offline Processing & Privacy

- Zero cloud calls, zero telemetry, zero paid APIs, and zero internet needed during normal extraction or enhancement (internet is used only once during initial model download).
- No generative face reconstruction, artificial eye replacement, skin smoothing, or identity modification.
- Source videos are strictly read-only.
- Database records (`.cache/processing_history.db`), backups, media files, virtual environments, and models are excluded by [.gitignore](.gitignore).

## Current Development Status

- **Version:** `1.0.0` (deployed `2026-12-31`, UI implementation commit `bbac287`, development currently **frozen**).
- **Obsidian Studio Single-Window UI Deployed:** All six approved screens, custom Canvas widgets, pure-local Pillow icons, lazy thumbnail loader, slim dark scrollbars, and throttled live frame preview are deployed and verified in production.
- **Audit Fixes Deployed:** All 4 defects identified in the prior production audit (`History Window` crash, `Review Gallery` crash, `AI Enhancer` background probe thread safety, and `ROI`/`Weights` dialog theme sync) remain resolved and verified.
- **Tests:** All **6 production regression suites** pass with **0 warnings** (`-W error::ResourceWarning`).
- **Remaining Limitations:** Real-world `NWV_2270.MOV` Auto Detect benchmark is intentionally deferred while external drive `G:` is disconnected; physical `125%` DPI monitor verification was not run (verified live at `2880×1800 @ 200% DPI` + `1366×768` geometry); outer cards/buttons retain native 1px rectangular Tkinter borders and Windows `ttk` dropdown/spinner styling.

See [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for the live handover snapshot.

## Documentation Index

| Document | Purpose |
|---|---|
| [AGENTS.md](AGENTS.md) | Permanent workflow instructions for AI coding agents |
| [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) | 50-chapter beginner-friendly developer onboarding guide |
| [docs/TECH_STACK.md](docs/TECH_STACK.md) | Verified inventory of languages, packages, models, APIs & AI vs custom code |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System architecture, Mermaid diagrams, IPC, threading & SQLite schema |
| [docs/DEPLOYMENT_AND_WORKFLOW.md](docs/DEPLOYMENT_AND_WORKFLOW.md) | Production vs. staging, local deployment, backups, rollback vs. UI fallback & GitHub |
| [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) | Current status, deployed features, backups & handover notes |
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | Chronological development & deployment history |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Approved priorities, deferred items & excluded scope |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Architecture Decision Records (ADR-001 through ADR-013) |
| [docs/TESTING.md](docs/TESTING.md) | Test suites, verified commands, isolation rules & testing gaps |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Diagnostic playbooks and resolved historical defects |
