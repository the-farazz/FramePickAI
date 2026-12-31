# Volume 7 — Testing, Operations & Handover (Chapters 43–50)

[← Back to Developer Guide Index](../DEVELOPER_GUIDE.md) | [← Volume 6](06-gui-threading-and-performance.md)

---

## Chapter 43 — Testing and Quality Assurance

See [TESTING.md](../TESTING.md) for exact commands and fixture notes. Key rules:
- Run all 6 core production suites with **`-W error::ResourceWarning`** so unclosed DB connections, files, or subprocess pipes fail immediately!
- Use isolated temp folders and copied DBs (never `.cache/processing_history.db`).
- Monkey-patch `theme.save_theme_name` in GUI tests so `.cache/ui_prefs.json` is never touched.
- Always check **actual image dimensions**, **circle aspect ratio (`1.00000`)**, **JPEG `subsampling=0` (`4:4:4`)**, **zero extra AI inference (`tiled_calls`)**, and **handle/worker leak counts**.

---

## Chapter 44 — Staging and Production Deployment

Always follow the **safe staging-first deployment gate**:
1. Create a fresh staging copy under `.staging/<task>/` (never reuse an outdated pre-reliability folder).
2. Implement and run all 6 regression suites inside staging.
3. Confirm **zero** FramePick AI processes are running (`app.py`, `extract_cli.py`, `worker.py`). Never kill active user batches!
4. Create and SHA-256-verify a timestamped backup under `.cache/backup_<reason>_<YYYYMMDD_HHMMSS>/` including `.cache/processing_history.db` (`PRAGMA integrity_check = ok`).
5. Copy **only** approved files to production. **Never deploy staging-only `rrdbnet.py` fallback edits.**
6. Verify production DB integrity read-only (`mode=ro`), rerun all 6 suites against production, launch one clean idle window, and document rollback instructions.

---

## Chapter 45 — Common Developer Tasks

| Requested Change | Start Here | Key Caution |
|---|---|---|
| Change default settings / mode weights | `framepick/config.py` | Keep `WEIGHT_KEYS` synced with `scorer.py` & `_WeightsDialog` |
| Improve closed-eye / gaze / glasses detection | `framepick/face_analyzer.py` | Do not break MediaPipe 478-landmark index tuples |
| Tune Auto Detect scene stability / smoothing | `framepick/auto_classifier.py` | Keep thresholds **time-based** (FPS-invariant) |
| Adjust scoring penalties or group weighting | `framepick/scorer.py` | Keep 5th–95th percentile normalization & heuristic honesty |
| Reduce near-duplicate exported poses | `framepick/deduplicator.py` | Preserve distinct expressions on static tripod shots |
| Adjust smart 2:3 portrait framing | `framepick/portrait_cropper.py` | Maintain anti-face-slicing & exact `2160×3240` output |
| Change filenames, JPEG quality, or CSV columns | `framepick/exporter.py` | Never break atomic non-overwriting writes or `DSCL`/`DSCP` pairing |
| Improve Real-ESRGAN modes / blending / worker | `framepick/enhancer/engine.py`, `worker.py` | Keep `stdin`/`stdout`/`stderr` closed in `finally:` |
| Update Before/After preview or zoom | `framepick/gui/enhancer_window.py` | Preserve `_preview_request_id` stale guard & `PreviewPairCache` |
| Adjust UI colors / themes / dark titlebar | `framepick/gui/theme.py` | Use `get_theme_palette()` dynamically in all windows/modals |
| Modify custom widgets, slider, scrollbars, or icons | `framepick/gui/widgets.py`, `framepick/gui/icons.py` | Keep pure-local Pillow icons cached and avoid fixed `grid_propagate(False)` heights |
| Fix history, tracking, or recovery logic | `framepick/history.py`, `video_tracker.py` | Preserve historical audit rows & additive schema migrations |
| Fix drive disconnect / disk-space logic | `framepick/drive_monitor.py` | Verify volume serial identity on reconnect |
| Fix active time / sleep / ETA calculations | `framepick/timing.py`, `power_manager.py` | Keep sleep subtracted from active/pause/wait buckets |

---

## Chapter 46 — Recommended Code Reading Order

Read these 16 files in order (skipping giant helper details on your first pass):

1. `app.py` — desktop entry point
2. `framepick/config.py` — defaults, modes, weights, dimension math
3. `framepick/models_data.py` — shared dataclasses
4. `framepick/gui/main_window.py` — user workflow & queue loop
5. `framepick/pipeline.py` — master orchestrator
6. `framepick/video_io.py` — PyAV decode & exact re-decode
7. `framepick/quality_metrics.py` — sharpness, noise, hashes, SSIM
8. `framepick/face_analyzer.py` — MediaPipe + YuNet facial analysis
9. `framepick/auto_classifier.py` — scene segmentation & hysteresis
10. `framepick/scorer.py` — two-pass scoring & penalties
11. `framepick/deduplicator.py` — distinct frame selection
12. `framepick/portrait_cropper.py` — smart 2:3 crop geometry
13. `framepick/exporter.py` — atomic `DSCL`/`DSCP` export & reports
14. `framepick/history.py` — SQLite DB, migrations & recovery
15. `framepick/enhancer/engine.py` — Real-ESRGAN controller & blending
16. `framepick/enhancer/worker.py` — isolated DirectML/CPU tiled worker

---

## Chapter 47 — How to Add New Features Safely

1. Read `AGENTS.md`, `docs/PROJECT_STATUS.md`, and `docs/DECISIONS.md` to confirm the feature aligns with approved scope (offline-first, manual selection, no generative face alteration).
2. Work inside an isolated `.staging/<feature>/` folder with isolated temp DBs and outputs.
3. Add or extend unit/regression tests in `tests/` covering edge cases and `-W error::ResourceWarning`.
4. Verify zero regressions across all 6 core suites.
5. Deploy with backup + zero active processes gate.
6. Update `PROJECT_STATUS.md`, `CHANGELOG.md`, and affected docs after user confirmation.

---

## Chapter 48 — Current Limitations

- Windows 10/11 only (Win32 APIs).
- No `.bat` setup wrapper yet for optional `.venv-enhancer`.
- `scipy` is declared/installed in `.venv` but currently unused.
- Sequential processing (1 video / 1 photo at a time) favors low RAM over max parallel throughput.
- Real-ESRGAN `x4plus` 80% portrait takes ~`34s` per `2160×3240` image on AMD Radeon Pro 560X DirectML.
- Real-world `NWV_2270.MOV` Auto Detect benchmark is intentionally deferred while external drive `G:` is offline.
- Physical `125%` DPI monitor verification has not been run (verified live at `2880×1800 @ 200% DPI` + `1366×768` geometry).
- Inherent Tkinter styling limits (crisp 1px rectangular card/button borders, native `ttk.Combobox`/`ttk.Spinbox` dropdown/spinner styling).
- Public Git repository on `main` (`https://github.com/the-farazz/FramePickAI.git`); earlier pre-push history is summarized in `docs/CHANGELOG.md`.

---

## Chapter 49 — Developer Onboarding Checklist

- [ ] Read `AGENTS.md`, `README.md`, and `docs/PROJECT_STATUS.md`.
- [ ] Skim `docs/ARCHITECTURE.md` Mermaid diagrams and `docs/TECH_STACK.md`.
- [ ] Confirm `.venv` and (optionally) `.venv-enhancer` exist and run `download_models.py --verify-only`.
- [ ] Verify `.cache/processing_history.db` read-only (`PRAGMA integrity_check = ok`).
- [ ] Run the 6 production test suites with `-W error::ResourceWarning` (see `docs/TESTING.md`).
- [ ] Launch `run.bat`, inspect main window, Video Tracker, History, Review Gallery, and AI Photo Enhancer (do NOT start a job on real client folders).
- [ ] Confirm you understand the staging-first workflow and why `Output/`, `.cache/`, `models/`, and source videos are strictly protected.

---

## Chapter 50 — Technical Glossary

| Term | Plain-English Meaning |
|---|---|
| **4:4:4 Chroma Subsampling** | Full color resolution saved per pixel (`subsampling=0` in JPEG); avoids color bleeding on edges. |
| **Aspect Ratio** | Shape proportion `width : height` (e.g., `16:9` widescreen video vs `2:3` vertical portrait). |
| **Atomic Write** | Writing to a `.tmp` file first, flushing to disk (`fsync`), then renaming/linking so crashes never corrupt finished photos. |
| **BGR / RGB** | Channel order of pixels: OpenCV uses Blue-Green-Red; Pillow/Tkinter use Red-Green-Blue. |
| **Blendshapes** | AI-estimated expression intensities (`0.0`–`1.0`) like eye blink or smile strength from MediaPipe. |
| **Chroma Lock** | Preserving the original photo's color hues while keeping the AI model's cleaner luminance detail. |
| **Dataclass** | Structured Python class (`@dataclass`) holding typed fields passed between modules. |
| **dHash / pHash** | Compact 64-bit "fingerprints" of an image used to spot cuts and near-duplicate frames quickly. |
| **DirectML** | Microsoft Windows API letting ONNX Runtime run AI models on AMD, Intel, or NVIDIA GPUs. |
| **EAR (Eye Aspect Ratio)** | Geometry ratio comparing eyelid opening height to eye width. |
| **FPS** | Frames Per Second — how many still images play in one second of video. |
| **Hamming Distance** | Number of differing bits between two 64-bit image hashes. |
| **Heuristic Score** | A practical ranking number (`0–100`) to compare candidates—not a statistical accuracy percentage. |
| **Hysteresis** | Requiring a new scene/mode to stay dominant long enough before switching, preventing rapid flicker. |
| **IPC** | Inter-Process Communication (JSON lines over stdin/stdout between `engine.py` and `worker.py`). |
| **Lanczos** | High-quality optical image resizing algorithm preserving sharp edges without cartoon smoothing. |
| **Laplacian Variance** | Classic CV blur measure; higher variance usually means crisper fine edges. |
| **LRU Cache** | Least Recently Used cache with fixed max size; evicts the oldest unused item to cap RAM. |
| **Modular Monolith** | One app cleanly organized into focused modules (plus one isolated AI worker here). |
| **ONNX / ONNX Runtime** | Open portable format & fast engine for running pretrained neural networks offline. |
| **PTS** | Presentation Timestamp — exact frame timing inside a video container. |
| **PyAV** | Python bindings to FFmpeg libraries for accurate frame-level video decoding. |
| **Real-ESRGAN / RRDBNet** | Pretrained neural network that enhances resolution & texture cleanly from compressed inputs. |
| **solvePnP** | OpenCV 3D geometry solver estimating head tilt/turn (yaw, pitch, roll) from 2D landmarks. |
| **SSIM** | Structural Similarity Index — measures how visually similar two images look (`1.0` = identical). |
| **Tenengrad** | Sobel-gradient energy measure of edge sharpness/contrast. |
| **Unbiased Interrupt Time** | Windows clock that pauses during sleep/hibernation, letting FramePick AI exclude sleep from active time. |
| **YuNet** | Lightweight OpenCV Zoo ONNX model for fast multi-face detection in crowded photos. |
