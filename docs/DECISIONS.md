# Architecture Decision Records (DECISIONS.md)

Each record distinguishes **explicit historical/product directives** from **inferred technical rationale** based on the verified implementation.

---

### ADR-014 — Migrate Default Presentation Layer to PySide6 (Qt 6) with Tkinter Fallback
- **Context:** Tkinter rendered crisp rectangular borders and native Windows dropdowns/spinners that could not cleanly reproduce anti-aliased rounded charcoal gradients, luminous blue active indicators, and high-DPI SVG icons of the approved Obsidian Studio design kit.
- **Decision:** Build the complete 6-screen presentation layer in **PySide6 (`>=6.10.0`, pinned `6.12.1` in `.venv`)** under `framepick/ui_qt/` launched by `run.bat` → `app_qt.py`, while retaining `run_legacy.bat` → `app.py` (Tkinter) as an instant fallback. All backend CV, AI, export, SQLite, and reliability modules remain unchanged.
- **Status:** Accepted & Deployed (`2026-12-31`).

---

### ADR-001 — Python as Primary Language
- **Context:** Rapid development of a local computer vision utility integrating FFmpeg, OpenCV, MediaPipe, PIL, SQLite, and ONNX Runtime on Windows.
- **Decision:** Build the entire application in Python (`3.11+` declared; `3.13.6` deployed).
- **Reasoning:** *(Inferred from stack)* Best ecosystem coverage for OpenCV, MediaPipe, PyAV, NumPy, Pillow, and ONNX Runtime with minimal boilerplate.
- **Alternatives Considered:** None documented.
- **Advantages:** Fast iteration, mature CV/ML bindings, single-language codebase across GUI/backend/tests.
- **Limitations:** Slower raw loops than C++/Rust; requires virtual environments for distribution.
- **Status:** Accepted.

### ADR-002 — 100% Local & Offline Processing
- **Context:** Urgent recovery of private client wedding photographs; strict privacy and zero recurring cost.
- **Decision:** All video decoding, CV analysis, tracking, and AI enhancement execute strictly on the local Windows machine with zero paid APIs or cloud uploads.
- **Reasoning:** *(Documented product directive)* Client wedding footage must never leave the local disk; no OpenAI/Gemini/cloud services allowed.
- **Alternatives Considered:** Cloud AI APIs (explicitly rejected).
- **Advantages:** Full privacy, zero API cost, works offline after one-time model download.
- **Limitations:** Throughput depends on local CPU/GPU hardware.
- **Status:** Accepted.

### ADR-003 — Embedded SQLite for Persistence
- **Context:** Track processed videos, batch stats, duplicate fingerprints, and crash recovery without running a database server.
- **Decision:** Use Python's built-in `sqlite3` storing `.cache/processing_history.db`.
- **Reasoning:** *(Documented requirement & technical fit)* Zero-configuration, single-file, ACID transactions for reliable per-video progress persistence.
- **Alternatives Considered:** External DB servers (explicitly excluded as unnecessary commercial complexity).
- **Advantages:** Reliable crash recovery, fast indexed fingerprint lookups, zero install overhead.
- **Limitations:** Single-writer concurrency model (mitigated via `threading.Lock` + sequential processing).
- **Status:** Accepted.

### ADR-004 — Integrate Pretrained AI Models Instead of Training Custom Models
- **Context:** Urgent project timeline, no proprietary labeled wedding-frame dataset, need for accurate face/landmark/enhancement capabilities.
- **Decision:** Integrate official pretrained models (`YuNet`, `MediaPipe Face Landmarker`, `Real-ESRGAN x2plus/x4plus`) and build custom CV/scoring/cropping/reliability engineering around them.
- **Reasoning:** *(Documented scope & implementation fact)* Proven accuracy, free/official local assets, zero training cost or data risk.
- **Alternatives Considered:** Training proprietary models (out of scope).
- **Advantages:** Reliable out-of-the-box facial landmarks and super-resolution; explainable scoring rules.
- **Limitations:** Inherits base model limitations (e.g., tiny/blurred profile faces or extreme glare).
- **Status:** Accepted.

### ADR-005 — Combine OpenCV (YuNet + Classic CV) with MediaPipe Face Landmarker
- **Context:** Wedding scenes range from solo close-ups to 20-person family groups with glasses, side angles, and compression blur.
- **Decision:** Use MediaPipe Face Landmarker (478 landmarks, blendshapes, iris gaze, transform matrix) alongside OpenCV YuNet multi-face detection and classic CV (`Laplacian`, `Tenengrad`, `solvePnP`, `SSIM`).
- **Reasoning:** *(Implementation evidence)* MediaPipe gives detailed eyes/pose/expression signals; YuNet catches additional small/crowded faces for up to 20-face group analysis; classic CV measures pixel sharpness/noise/blur directly.
- **Alternatives Considered:** Single-detector pipelines (less accurate on large groups or eye-blink uncertainty).
- **Advantages:** High-signal facial analysis with explicit uncertainty flagging.
- **Limitations:** Higher CPU cost per frame than a bare detector.
- **Status:** Accepted.

### ADR-006 — Support AMD DirectML GPU Acceleration with CPU Fallback
- **Context:** Development/production laptop includes an AMD Radeon Pro 560X GPU on Windows; CUDA is unavailable.
- **Decision:** Use `onnxruntime-directml` (`DmlExecutionProvider`), attempting CUDA if present, DirectML next, and cleanly falling back to `CPUExecutionProvider`.
- **Reasoning:** *(Implementation evidence)* Enables vendor-agnostic Windows GPU acceleration for Real-ESRGAN without requiring NVIDIA hardware.
- **Alternatives Considered:** CUDA-only PyTorch (would fall back to slow CPU on AMD laptops).
- **Advantages:** Fast tiled Real-ESRGAN inference (~2.7s for `x2plus` single test, ~34s for `x4plus` 80% `2160×3240` portrait) while remaining CPU-compatible.
- **Limitations:** Fixed `256×256` tile ONNX export required for predictable DirectML memory/stability.
- **Status:** Accepted.

### ADR-007 — Isolated Enhancement Worker Process & Separate `.venv-enhancer`
- **Context:** Real-ESRGAN requires PyTorch (for export), ONNX Runtime DirectML, and headless OpenCV, which can conflict with `mediapipe` / `opencv-contrib-python` and consume substantial RAM/VRAM.
- **Decision:** Run `framepick/enhancer/worker.py` inside a separate `.venv-enhancer` virtual environment communicating via JSON-lines stdin/stdout (`_PersistentWorkerBridge`).
- **Reasoning:** *(Inferred technical rationale + verified leak checks)* Eliminates dependency conflicts, keeps main GUI lightweight/responsive, and allows full memory/handle cleanup on worker exit.
- **Alternatives Considered:** In-process inference inside `.venv` (higher dependency-conflict and memory-retention risk).
- **Advantages:** Clean isolation, zero handle/worker leaks across repeated sessions (`+0` handles, `0` alive workers).
- **Limitations:** Two virtual environments to maintain; small subprocess startup cost.
- **Status:** Accepted.

### ADR-008 — Retain Manual Final Photograph Selection (No Automatic Culling)
- **Context:** Photographers evaluate emotional nuance, family relationships, and aesthetic moments that heuristic scores cannot replace.
- **Decision:** FramePick AI automates frame extraction, ranking, and enhancement of selected stills, **never** final shortlisting/culling.
- **Reasoning:** *(Explicit user/product directive)* "The photographer must retain complete control over final photograph selection."
- **Alternatives Considered:** Smart auto-culling / rating / favorites (explicitly excluded).
- **Advantages:** Keeps workflow simple, fast, and aligned with professional wedding photography standards.
- **Limitations:** Photographer still reviews extracted candidates before final delivery.
- **Status:** Accepted.

### ADR-009 — Strict Protection of Source Videos & Existing Photographs
- **Context:** Original client photographs were already lost once; protecting remaining footage and exported photos is paramount.
- **Decision:** Source videos are opened strictly read-only. Exports write to temp `.tmp` files, `fsync`, and publish atomically via hard-link/rename **without ever overwriting** existing files. Resolution fixes apply to future exports only.
- **Reasoning:** *(Explicit user/product directive)* Zero risk of accidental overwrite, corruption, or data loss.
- **Alternatives Considered:** Direct in-place overwrites (rejected).
- **Advantages:** Collision-safe `DSCL`/`DSCP` naming, crash-safe partial `.tmp` cleanup.
- **Limitations:** Slightly extra collision check logic during export.
- **Status:** Accepted.

### ADR-010 — Separate Staging Directories from Production
- **Context:** Urgent production batches and manual shortlisting often ran concurrently with ongoing software upgrades.
- **Decision:** Implement and verify every risky change in `.staging/<task>/` with isolated temp DBs and test outputs; deploy only approved files after verifying zero running processes and taking a timestamped `.cache/backup_*` copy.
- **Reasoning:** *(Explicit user directive)* Prevents breaking active production runs or corrupting client history.
- **Alternatives Considered:** Editing production files directly (rejected for upgrades/fixes).
- **Advantages:** Safe rollback, repeatable regression gates, zero `.staging` runtime dependency in production.
- **Limitations:** Requires extra backup/copy step and staging-only `rrdbnet.py` awareness.
- **Status:** Accepted.

### ADR-011 — Incremental, Scoped Development
- **Context:** Avoid feature bloat, unstable rewrites, and untested changes.
- **Decision:** Build and deploy small, focused milestones (`Reliability` → `Refinement & Stability` → `UI Themes` → `Audit Defect Fixes`), pausing development after each verified milestone.
- **Reasoning:** *(Explicit user directive)* Prioritizes stability, photograph quality, and real delivery timelines.
- **Alternatives Considered:** Big-bang redesign/rewrite (rejected).
- **Advantages:** Clear regression proof and safe rollback at every step.
- **Limitations:** Occasional minor cleanup items (e.g., unused `scipy`) stay deferred until approved.
- **Status:** Accepted.

### ADR-012 — Lightweight Tkinter / ttk Desktop UI
- **Context:** Needed a fast, dependency-free Windows desktop interface without web frameworks or Electron bloat.
- **Decision:** Use Python's built-in `tkinter` and `ttk` styled via `framepick/gui/theme.py` (3 studio themes + Windows DWM dark titlebars).
- **Reasoning:** *(Documented stack requirement)* Zero extra GUI install size, low idle RAM (~104 MB), fast startup.
- **Alternatives Considered:** Elaborate web/Electron/Qt dashboards (explicitly avoided).
- **Advantages:** Simple, offline, self-contained, fast to iterate.
- **Limitations:** Platform-dependent widget quirks (e.g., `ttk.Treeview` options, main-thread variable ownership) and native rectangular 1px borders / OS dropdown styling remain inherent to Tkinter.
- **Status:** Accepted.

### ADR-013 — Single-Window Persistent Shell, Pure-Local Canvas Widgets & Throttled Live Preview
- **Context:** The redesigned Obsidian Studio UI needed unified 4-tab navigation across 6 screens without losing queue, preview, filter, or scroll state—and without adding heavyweight GUI frameworks or hurting extraction FPS/RAM.
- **Decision:** Keep all views instantiated inside one `tk.Tk` root and switch via `grid()`/`grid_remove()` (preserving compatible `Toplevel` wrappers); render 2×-supersampled vector icons via Pillow (`gui/icons.py`), custom darkroom controls/scrollbars/slider via Tkinter `Canvas` (`gui/widgets.py`), and thumbnails lazily on one bounded-LRU worker (`LazyThumbLoader`, `max_entries=120`); pass an optional `preview_callback` in `pipeline.py` throttled to `≤ 2 Hz` / `640px` through a drop-stale `queue.Queue(maxsize=2)`.
- **Reasoning:** *(User-approved design & benchmark proof)* Preserves FramePick AI's lightweight offline Tkinter footprint (~`+0.2 MB` peak traced RAM, zero FPS regression on 120fr synthetic fixture) while matching the approved studio UI closely.
- **Alternatives Considered:** Rewriting in Qt/PySide6 or Electron (rejected as unnecessary rewrite/bloat); unthrottled frame pushing (rejected due to GUI lag/RAM risk).
- **Advantages:** Instant tab switching with zero state loss, crisp HiDPI icons/controls, zero external assets or CDN dependencies.
- **Limitations:** Outer cards/buttons retain 1px rectangular Tkinter borders and native `ttk.Combobox`/`ttk.Spinbox` arrows.
- **Status:** Accepted (`bbac287`, `2026-12-31`).
