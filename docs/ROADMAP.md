# Roadmap — FramePick AI by 6A Solutions

Guiding principles: **keep the app simple, lightweight, offline-first, and photography-quality focused.** Features are added gradually only after explicit approval.

---

## 1. Current Priorities

- **Development Freeze & Stability**: Production `v1.0.0` is deployed with all 4 audit defects fixed and all 5 regression suites passing (`0` warnings).
- **Documentation Handover**: Maintain accurate repository docs (`README.md`, `AGENTS.md`, `docs/*`) as the authoritative reference.
- **Optional Git Repository Setup** *(awaiting user decision)*: Initialize a private Git repository using the prepared `.gitignore` to version-control code and docs safely without committing databases, backups, media, venvs, or model weights.

## 2. Next Phase (Only After Explicit Approval)

- **UI/UX Redesign Pass**: Further visual/layout refinement of the desktop interface based on photographer feedback—while preserving all existing extraction, reliability, tracker, enhancer, and theme features.

## 3. Future Considerations (Unapproved / Needs Evaluation)

- Automated setup script (`setup_enhancer.bat`) and `requirements-enhancer.txt` for reproducible `.venv-enhancer` provisioning.
- Optional cleanup of unused `scipy` dependency in `requirements.txt` after verifying no external tool relies on it.
- Optional lightweight PyAV/OpenCV codec benchmark helpers for newer camera formats.
- Automated installer / shortcut helper for non-technical Windows users.

## 4. Deferred Improvements

- **Real-World `NWV_2270.MOV` Auto Detect Benchmark**: Run read-only before/after scene-count, classification, timestamp, and FPS verification once the external source drive is reconnected.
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
