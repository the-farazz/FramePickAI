# Technology Stack Inventory — FramePick AI

Verified directly against the deployed production codebase and virtual environments on **31 December 2026**.

---

## 1. Platform & Runtime Environments

| Technology | Version | Purpose | Where Used | Required? |
|---|---|---|---|---|
| **Windows OS** | Windows 10 / 11 | Desktop host OS & native Win32 APIs | Entire app (`ctypes.windll`) | Yes |
| **Python (`.venv`)** | `3.13.6` (installed); `3.11+` checked in `setup.bat` | Core extraction, GUI, database & reliability runtime | Root scripts, `framepick/` | Yes |
| **Python (`.venv-enhancer`)** | `3.13.6` (installed) | Isolated AI Photo Enhancer worker runtime | `framepick/enhancer/worker.py`, `rrdbnet.py` | Optional (for AI Enhancer) |
| **PySide6 (Qt 6)** | `6.12.1` (`requirements.txt`: `>=6.10.0`) | Default desktop UI framework (`QPainter`, SVG icons, `QStackedWidget`, Qt Signals/Slots, high-DPI rendering) | `app_qt.py`, `framepick/ui_qt/*.py` | Yes (Default GUI) |
| **Tkinter / ttk** | Bundled with Python `3.13.6` | Preserved legacy desktop GUI fallback (`run_legacy.bat`) | `app.py`, `framepick/gui/*.py` | Optional (Legacy fallback) |
| **SQLite** | Bundled with Python `sqlite3` | Local embedded relational database | `framepick/history.py` | Yes |
| **FFmpeg (via PyAV)** | Bundled inside `av==19.1.0` wheel | Video container demuxing & codec decoding | `framepick/video_io.py` | Yes |
| **ONNX Runtime DirectML** | `1.24.4` (`.venv-enhancer`) | Hardware-accelerated GPU inference (AMD/Intel/NVIDIA on Windows) with CPU fallback | `framepick/enhancer/worker.py` | Optional (for AI Enhancer) |

> **Note:** Two separate Python environments exist intentionally so `torch`, `onnxruntime-directml`, and `opencv-python-headless` never conflict with `mediapipe` and `opencv-contrib-python` in the main environment.

---

## 2. Core Extraction Environment (`.venv`)

### Direct Declared Dependencies (`requirements.txt`)

| Technology | Declared (`requirements.txt`) | Installed Version | Purpose | Where Used | Required? |
|---|---|---|---|---|---|
| `mediapipe` | `>=0.10.14` | `1.5.0` | Face Landmarker (478 landmarks, iris gaze, blendshapes, 3D transform matrix) | `framepick/face_analyzer.py` | Yes |
| `opencv-contrib-python` | `>=4.9.0` | `5.1.0.95` | YuNet DNN face detector, Laplacian/Sobel, `solvePnP`, resizing, color transforms, fallback video decode | `face_analyzer.py`, `quality_metrics.py`, `portrait_cropper.py`, `video_io.py`, `exporter.py`, `gui/` | Yes |
| `av` (PyAV) | `>=12.0.0` | `19.1.0` | Primary video probe, sequential decode, PTS/timestamp extraction, rotation metadata, exact re-decode | `framepick/video_io.py` | Yes |
| `numpy` | `>=1.26.0` | `2.6.0` | Array math, sharpness/noise/SSIM metrics, percentiles, pose vectors, image buffers | Across all CV/scoring/export modules | Yes |
| `Pillow` (`PIL`) | `>=10.3.0` | `13.0.0` | Lanczos upscaling, unsharp masking, JPEG Q100 `4:4:4` (`subsampling=0`) encoding, 2×-supersampled vector icons (`ImageDraw`), `DonutProgressRing`, rounded thumbnails, Tkinter `ImageTk.PhotoImage` | `exporter.py`, `gui/icons.py`, `gui/widgets.py`, `gui/*.py`, `enhancer/` | Yes |
| `scipy` | `>=1.13.0` | `1.18.1` | **Declared & installed, currently UNUSED** (zero imports in `framepick/`) | None | No (cleanup candidate) |

> **Important conflict note:** Do **not** install `opencv-python` alongside `opencv-contrib-python` in `.venv` to avoid `cv2` namespace collisions.

### Indirect / Transitive Dependencies (`.venv`)

Installed automatically by `mediapipe`, `matplotlib`, and `av` (not directly imported by FramePick AI):

`absl-py==2.5.1`, `certifi==2026.11.20`, `cffi==2.1.1`, `contourpy==1.4.0`, `cycler==0.12.1`, `flatbuffers==25.12.19`, `fonttools==4.69.1`, `kiwisolver==1.5.1`, `matplotlib==3.11.2`, `packaging==26.4`, `pycparser==3.12`, `pyparsing==3.3.4`, `python-dateutil==4.0.0`, `sounddevice==0.5.6`, `tzdata==2026.6`, `pip==26.3.1`.

---

## 3. AI Photo Enhancer Environment (`.venv-enhancer`)

No `requirements-enhancer.txt` currently exists; packages below are verified directly from `.venv-enhancer`:

| Technology | Installed Version | Purpose | Category / Where Used | Required? |
|---|---|---|---|---|
| `onnxruntime-directml` | `1.24.4` | Executes Real-ESRGAN `.onnx` graphs on DirectML GPU (or CPU fallback) | Runtime (`worker.py`) | Yes (for enhancer) |
| `opencv-python-headless` | `5.1.0.95` | Tile padding/stitching, image read/write in worker without GUI overhead | Runtime (`worker.py`) | Yes (for enhancer) |
| `numpy` | `2.6.0` | Tile tensors, linear feathering masks, float32 accumulation | Runtime (`worker.py`) | Yes (for enhancer) |
| `pillow` | `13.0.0` | Image I/O support | Runtime / support | Optional |
| `psutil` | `7.2.2` | Worker RSS / peak memory reporting | Runtime (`worker.py`) | Recommended |
| `torch` (CPU wheel) | `2.16.0+cpu` | Builds `RRDBNet` and loads `.pth` weights for one-time ONNX export | One-time model prep (`rrdbnet.py`) | One-time setup only |
| `onnx` | `1.24.0` | ONNX graph serialization during export | One-time model prep (`rrdbnet.py`) | One-time setup only |
| `onnx-ir` | `1.2.0` | Transitive ONNX exporter IR library | One-time model prep | One-time setup only |
| `onnxscript` | `0.7.2` | PyTorch ONNX exporter backend | One-time model prep | One-time setup only |
| `protobuf` | `7.37.1` | Transitive ONNX serialization | One-time model prep | One-time setup only |

Other indirect packages in `.venv-enhancer`: `filelock==4.6.1`, `flatbuffers==26.12.11`, `fsspec==2026.9.0`, `Jinja2==3.1.6`, `MarkupSafe==3.0.3`, `ml_dtypes==0.7.0`, `mpmath==1.3.0`, `networkx==3.7`, `packaging==26.4`, `pip==26.3.1`, `setuptools==78.1.0`, `sympy==1.14.0`, `typing_extensions==4.16.0`.

---

## 4. Python Standard Library Modules Used

`argparse`, `atexit`, `collections`, `contextlib`, `csv`, `ctypes`, `dataclasses`, `datetime`, `errno`, `hashlib`, `html`, `json`, `logging`, `math`, `os`, `pathlib`, `queue`, `re`, `shutil`, `sqlite3`, `subprocess`, `sys`, `tempfile`, `threading`, `time`, `tkinter`, `tracemalloc`, `typing`, `urllib`, `uuid`, `webbrowser`, `zlib`.

*(No external logging framework, ORM, web framework, REST client, or cloud SDK is used.)*

---

## 5. Pretrained AI Models (Stored Locally in `models/`)

| Model File | Architecture / Source | Format | Verified Size | Purpose | Setup Script |
|---|---|---|---:|---|---|
| `face_detection_yunet_2023mar.onnx` | OpenCV Zoo YuNet | ONNX | `0.22 MB` | Multi-face detector (up to 20 faces) | `download_models.py` |
| `face_landmarker.task` | MediaPipe Tasks Face Landmarker | MediaPipe Task bundle | `3.58 MB` | 478 3D landmarks, iris gaze, blendshapes, transformation matrix | `download_models.py` |
| `realesrgan/RealESRGAN_x2plus.pth` | Tencent/Xintao RRDBNet (23 blocks, 2x) | PyTorch `.pth` | `63.96 MB` | Source pretrained weights (for ONNX export) | `framepick.enhancer.rrdbnet` |
| `realesrgan/RealESRGAN_x2plus_tile256.onnx` | Fixed `256×256` tile RRDBNet (2x) | ONNX | `63.97 MB` | `Natural Enhancement` & `Compression Artifact Reduction` | `framepick.enhancer.rrdbnet` |
| `realesrgan/RealESRGAN_x4plus.pth` | Tencent/Xintao RRDBNet (23 blocks, 4x) | PyTorch `.pth` | `63.94 MB` | Source pretrained weights (for ONNX export) | `framepick.enhancer.rrdbnet` |
| `realesrgan/RealESRGAN_x4plus_tile256.onnx` | Fixed `256×256` tile RRDBNet (4x) | ONNX | `63.95 MB` | `Full-Length Portrait Enhancement` & `Strong Enhancement` | `framepick.enhancer.rrdbnet` |

> All `models/` assets are downloaded once from official upstream URLs and excluded from Git via `.gitignore`. Processing works **100% offline** after setup.

---

## 6. Native Windows Components & Win32 APIs

| API / Component | DLL | Purpose | Where Used |
|---|---|---|---|
| `SetThreadExecutionState` | `kernel32.dll` | Prevents automatic idle system sleep (`ES_CONTINUOUS \| ES_SYSTEM_REQUIRED`) while allowing monitor turn-off | `framepick/power_manager.py` |
| `QueryUnbiasedInterruptTime` | `kernel32.dll` | Measures elapsed awake time excluding system sleep/hibernate | `framepick/power_manager.py`, `framepick/timing.py` |
| `GetVolumeInformationW` | `kernel32.dll` | Verifies external drive volume identity/serial on reconnect | `framepick/drive_monitor.py` |
| `GetDiskFreeSpaceExW` / `shutil.disk_usage` | `kernel32.dll` / stdlib | Pre-flight and live output disk-space checks (with 250 MB safety reserve) | `framepick/drive_monitor.py` |
| `DwmSetWindowAttribute` | `dwmapi.dll` | Applies Windows 10/11 dark/themed window titlebars | `framepick/gui/theme.py` |
| `SetProcessDpiAwarenessContext` / `SetProcessDpiAwareness` | `user32.dll` / `shcore.dll` | Crisp HiDPI rendering on laptop displays | `framepick/gui/theme.py` |
| `os.startfile` | stdlib (Windows) | Opens output folders / HTML contact sheets in Explorer/browser | `gui/*.py` |

---

## 7. External Services & Paid API Requirements

- **Cloud APIs:** None.
- **Paid APIs (OpenAI, Gemini, etc.):** None.
- **External Servers / Telemetry / Auth / Databases:** None.
- **Internet Usage:** One-time model asset download only (`download_models.py` and `framepick.enhancer.rrdbnet`). Zero network calls during extraction, review, tracking, or enhancement.

---

## 8. Pretrained AI vs Traditional CV vs Custom Engineering

FramePick AI **did NOT train any proprietary AI models**. Its engineering value comes from integrating proven pretrained models with custom computer vision, geometry, reliability, and workflow logic:

| Category | Components in FramePick AI |
|---|---|
| **Pretrained Deep Learning Models (Integrated)** | YuNet face detector, MediaPipe Face Landmarker (478 landmarks + blendshapes + iris), Real-ESRGAN `x2plus` and `x4plus` (RRDBNet 23-block super-resolution) |
| **Traditional Computer Vision & Signal Processing** | Laplacian variance, Sobel/Tenengrad gradients, noise sigma estimation, OpenCV `solvePnP` head-pose fallback, bilateral/compression mild pre-denoise, `dHash`, `pHash`, fast `SSIM`, saliency maps, Lanczos resampling, optional unsharp masking |
| **Mathematics & Statistics** | 5th–95th percentile robust normalization, weighted linear scoring, Eye Aspect Ratio (EAR), Hamming distance, pose/landmark Euclidean distance, aspect-exact 2:3 crop geometry, linear tile-overlap feathering, monotonic/unbiased-interrupt timing math |
| **Custom Software Engineering** | Dynamic multi-scene classifier & hysteresis (`auto_classifier.py`), two-pass group-aware scorer (`scorer.py`), cross-scene deduplicator (`deduplicator.py`), anti-slicing smart portrait cropper (`portrait_cropper.py`), camera-style atomic exporter (`exporter.py`), CSV provenance reconstruction (`provenance.py`), blend/chroma-lock enhancer controller (`engine.py`), SQLite history/tracker/crash recovery (`history.py`, `video_tracker.py`), external drive monitor & sleep prevention (`drive_monitor.py`, `power_manager.py`), throttled live preview hook (`pipeline.py`), single-window Obsidian Studio UI + custom Canvas widgets + pure-local Pillow icons + lazy LRU thumbnail loader (`gui/`). |
