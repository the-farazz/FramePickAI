# Roadmap — FramePick AI by 6A Solutions

Guiding principles: **keep the app simple, lightweight, offline-first, and photography-quality focused.** Features are added gradually only after explicit approval.

---

## 1. Current Priorities

- **Development Freeze & Stability**: Production `v1.0.0` (commit `bbac287`) is deployed with the Obsidian Studio single-window UI redesign, all 4 prior audit defects fixed, and all **6 regression suites** passing (`0` warnings).
- **Documentation Handover**: Maintain accurate repository docs (`README.md`, `AGENTS.md`, `docs/*`) as the authoritative reference alongside the **public** GitHub repository (`main`).

## 2. Completed Recent Milestones

- **PySide6 (Qt 6) Obsidian Studio Migration (`2026-12-31`)**: All 6 screens, parity dialogs, `DriveWaitController` wiring, real `PhotoEnhancerEngine` UI integration (`RealESRGAN_x4plus` 80% → `2160×3240` + auto saved preview), `run.bat` default (`app_qt.py`), `run_legacy.bat` Tkinter fallback (`app.py`), and `PySide6==6.12.1` in `.venv` deployed and verified.
- **Obsidian Studio Single-Window UI Redesign (`2026-12-31`, Commit `bbac287`)**: Preserved Tkinter single-window shell, custom Canvas widgets, pure-local Pillow icons, lazy thumbnail loading, slim auto-hiding dark scrollbars, `StudioSlider`, and throttled live preview.

## 3. Future Considerations (Unapproved / Needs Evaluation)

- Automated setup script (`setup_enhancer.bat`) and `requirements-enhancer.txt` for reproducible `.venv-enhancer` provisioning.
- Optional cleanup of unused `scipy` dependency in `requirements.txt` after verifying no external tool relies on it.
- Optional lightweight PyAV/OpenCV codec benchmark helpers for newer camera formats.
- Automated installer / shortcut helper for non-technical Windows users.

## 4. Deferred Improvements

- **Real-World `NWV_2270.MOV` Auto Detect Benchmark**: Run read-only before/after scene-count, classification, timestamp, and FPS verification once the external source drive is reconnected.
- **Physical `125%` DPI Monitor Check**: Optional manual check on a `125%`-scaled display (already verified live at `2880×1800 @ 200% DPI` + `1366×768` geometry).
- **Real-World Multi-Clip Evaluation (Phase 14A/14E)**: Optional evaluation across Solo, Couple, and Group wedding clips when external footage is available.

## 5. Explicitly Excluded Functionality

These features are **deliberately out of scope** per product decisions:

- **Automatic Final Photo Culling** — the photographer always retains complete manual control over final deliverables.
- **Automatic Rating / Favorite / New Gallery Systems** replacing manual selection outside the app.
- **Generative Face Reconstruction / Artificial Eye Replacement / Identity Modification** (no GFPGAN/CodeFormer or synthetic face hallucination).
- **Cloud Processing, Paid AI APIs, External Servers, Authentication, or Commercial Dashboards** (OpenAI, Gemini, SaaS backends).
- **Automatic Modification, Renaming, Overwriting, or Deletion of Source Videos or Existing Photographs.**
- **Frame-Level Mid-Video Checkpoint Recovery** (restarting only an interrupted video safely is preferred over complex checkpoint state).
- **Unnecessary Heavyweight Dependencies or Full Architecture Rewrites.**
