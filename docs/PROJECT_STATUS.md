# Project Status — FramePick AI by 6A Solutions

## Last Updated
`2026-12-31`

## Current Version
`1.0.0` (`framepick/__init__.py`)

## Current Git Branch
`main` (tracking `origin/main` → **public** repo `https://github.com/the-farazz/FramePickAI.git`)

## Last Verified Implementation Commit
`59093a9` (`feat(ui-qt): deploy complete 6-screen PySide6 Obsidian Studio app with Tkinter fallback`, `2026-12-31`, pushed to `origin/main`; prior Tkinter UI commit `bbac287` preserved via `run_legacy.bat`).

## Current Development Phase
**Production Deployed — PySide6 (Qt 6) Obsidian Studio Default (`run.bat`), Legacy Tkinter Fallback (`run_legacy.bat`).**

---

## Overall Project Summary

FramePick AI is a working, offline Windows desktop and CLI application for extracting sharp, open-eyed, camera-facing, distinct photographs from wedding/event video footage, exporting dual-orientation (`3840×2160` landscape + smart 2:3 `2160×3240` portrait) JPEGs, tracking processing reliability/recovery in SQLite, and optionally enhancing photographer-selected stills with Real-ESRGAN (`x2plus` / `x4plus`) on DirectML GPU or CPU.

On `2026-12-31`, the **Obsidian Studio single-window UI redesign** (all 6 approved screens, custom Canvas widgets, pure-local Pillow icons, `LazyThumbLoader`, slim dark auto-hiding scrollbars, custom `StudioSlider`, and throttled live frame preview) was deployed to production (`bbac287`) and verified by **6 / 6 production regression suites with zero warnings**.

---

## Production Status
- **Deployed & Operational** (idle, clean shutdown verified, zero active extraction or enhancement jobs).
- **Production SQLite DB:** `.cache/processing_history.db` (`888,832` bytes, `PRAGMA integrity_check = ok`, `546` video records, `5` batch records, `0` unresolved failed videos, `0` incomplete batches).
- **Runtime Path Isolation:** Zero dependency on `.staging/`; all extraction/enhancer models and `.venv-enhancer` resolve inside the production project root.

## Staging Status
- Latest staging directory `.staging/obsidian_ui_redesign_20261231/` matches the deployed 11 files (plus staging-only `rrdbnet.py` fallback, intentionally **not** deployed).

---

## Feature Status Table

Allowed statuses: `Planned` | `In Progress` | `Implemented` | `Tested` | `Staged` | `Deployed` | `Verified` | `Blocked` | `Deferred`

| Feature | Status | Notes |
|---|---|---|
| Core Video Frame Extraction (PyAV + OpenCV) | Verified | Full & Fast Scan, exact PTS/frame re-decode, read-only sources |
| Smart Auto Detection & Multi-Scene Stability | Verified | Synthetic 120s/3000f & multi-FPS `24/25/30/50/60` verified; live switches `26 → 6`, micro-scenes `9 → 0`, accuracy `96.10% → 100.00%` |
| Exact `2160×3240` Portrait Resolution | Verified | Odd/even/headroom-tightened cases verified; JPEG Q100 `4:4:4`, circle ratio `1.00000` |
| Dual-Orientation Export & `DSCL`/`DSCP` Naming | Verified | Atomic non-overwriting writes, 40-col CSV, offline HTML contact sheets |
| AI Photo Enhancement (`RealESRGAN_x2plus` / `x4plus`) | Verified | DirectML GPU (`Radeon Pro 560X`) + CPU fallback; `x4plus` 80% portrait `34.05s`, peak `454 MB`, `+0` handle leak |
| Automatic Before/After Preview & Cache | Verified | Zero duplicate AI inference, Up/Down keyboard nav, bounded LRU cache (`max_entries=6`), Fit/100% pan/zoom |
| Reliability, Recovery & Video Tracker Upgrade | Verified | Sleep prevention, drive disconnect pause/resume, crash recovery, Retry Failed Only, accurate active/sleep/wait timing |
| History Window & Batch Details Crash Fix | Verified | `total_best_photos`, `total_alt_photos`, `display_modes` moved to `BatchRecord`; deployed `2026-12-31` |
| Review Gallery Crash Fix | Verified | Removed invalid `width=360` option on `ttk.Treeview`; Review Gallery + Face Zoom / Compare / Manual Crop verified; deployed `2026-12-31` |
| ROI & Weights Dialog Theme Consistency Fix | Verified | Dynamic `get_theme_palette()` + `enable_dark_titlebar()`; deployed `2026-12-31` |
| AI Enhancer Thread-Safety Fix | Verified | Captured `out_dir` on main thread before `_probe` + `_is_destroyed` guards; 5× instant close passed with `0` exceptions; deployed `2026-12-31` |
| 3-Theme Studio UI (`Obsidian Studio`, `Carbon Neutral`, `Midnight Gold`) | Verified | Cohesive styling, dark titlebars, live switching across single-window shell & dialogs |
| PySide6 (Qt 6) Obsidian Studio Migration (All 6 Screens) | Verified | Default via `run.bat` (`app_qt.py`, `framepick/ui_qt/`, `PySide6==6.12.1` in `.venv`); legacy Tkinter preserved via `run_legacy.bat` (`app.py`). Real `PhotoEnhancerEngine` (`x4plus` 80%, `2160×3240` + auto saved preview, `inf_calls=1`), real extraction (`1280×720` / `2160×3240`), and DriveWaitController recovery verified `2026-12-31` |
| Backup Before PySide6 Deployment | Verified | `E:\Me\norai\.cache\backup_before_pyside6_20261231_233952` (code, tests, DB `888,832` bytes, `ui_prefs.json`, `pip_freeze_prod_venv.txt`) |
| Real-World `NWV_2270.MOV` Auto Detect Benchmark | Deferred | Intentionally deferred while external source drive is disconnected |
| Repository Documentation & GitHub Setup | Deployed | Branch `main` pushed to **public** GitHub repo (`https://github.com/the-farazz/FramePickAI.git`) |

---

## Latest Completed Task
- **Obsidian Studio Single-Window UI Redesign Deployment (`2026-12-31`, Commit `bbac287`):** Implemented all 6 approved screens in one persistent `FramePickApp` shell (preserving state via `grid()`/`grid_remove()`), added `gui/icons.py`, `gui/widgets.py` (including `StudioSlider` and slim auto-hiding `_DarkScrollbar`), throttled `preview_callback` in `pipeline.py`, verified all 7 live synthetic screenshots at `2880×1800 @ 200% DPI` + `1366×768`, backed up production (`.cache/backup_before_obsidian_ui_20261231_175249`), deployed 11 verified files (excluding staging-only `rrdbnet.py`), passed **6 / 6 production suites with 0 warnings**, and pushed to public `origin/main`.

## Work in Progress
- None (development is frozen).

## Pending Tasks
1. *(Deferred)* Run the read-only real-world Auto Detect benchmark on `NWV_2270.MOV` when the external drive is reconnected.
2. *(Optional, future)* Remove unused `scipy` entry from `requirements.txt` after explicit approval.

## Known Bugs
- **None active.** All four defects discovered in the `2026-12-31` production audit are **resolved, deployed, and verified** (see `docs/CHANGELOG.md` and `docs/TROUBLESHOOTING.md`).

## Pending Verification
- Real-world footage Auto Detect comparison on `NWV_2270.MOV` (external source drive intentionally disconnected).

---

## Testing Results (`2026-12-31`, Production Code, `-W error::ResourceWarning`)

| Suite | Result | Duration | Warnings |
|---|---|---|---|
| `tests/test_obsidian_ui_redesign.py` | **5 / 5 PASS** | `23.04s` | `0` |
| `tests/test_audit_defect_fixes.py` | **4 / 4 PASS** | `9.47s` | `0` |
| `tests/test_smart_auto_upgrade.py` | **PASS** (Phases 14A, 14B, 14C; `G:` skipped) | ~`10s` | `0` |
| `tests/test_refinement_stability.py` | **9 / 9 PASS** | `19.99s` | `0` |
| `tests/test_reliability_upgrade.py` | **15 / 15 PASS** | `10.10s` | `0` |
| `tests/test_realesrgan_and_distortion.py` | **5 / 5 PASS** | `78.74s` | `0` |

*(Preview hook 120fr synthetic benchmark: Off `4.61s (30.0 FPS), peak=7.4 MB` vs On `3.44s (39.1 FPS), peak=7.6 MB, 5 callbacks`. Path isolation confirmed: zero runtime dependency on `.staging`.)*

## Current Technical Limitations
- Windows 10/11 only (relies on Win32 APIs for power, drive identity, DWM titlebars, and DPI).
- Inherent Tkinter widget styling: crisp 1px rectangular borders on outer cards/buttons and native Windows `ttk.Combobox`/`ttk.Spinbox` dropdown/spinner styling.
- Physical `125%` DPI monitor verification has not been run (verified live at `2880×1800 @ 200% DPI` + `1366×768` small-screen geometry).
- No automated setup `.bat` script yet for the optional `.venv-enhancer` environment.
- `scipy` is listed in `requirements.txt` and installed in `.venv` but currently unused.
- Extraction and enhancement run sequentially (one video / one photo at a time) by design to stay within 16 GB RAM.
- Real-ESRGAN `x4plus` 80% portrait enhancement takes ~34s per `2160×3240` image on AMD Radeon Pro 560X (DirectML).
- `AGENTS.md` auto-loading depends on the AI tool supporting workspace instruction files (Antigravity supports it natively).

## Important Development Decisions
See [DECISIONS.md](DECISIONS.md) (ADR-001 through ADR-013). Key non-negotiables: offline-only, read-only sources, non-overwriting atomic exports, manual final photo selection (no auto-culling), and isolated enhancement worker.

## Backup and Recovery References

| Backup Folder (inside `.cache/`, excluded from Git) | Contents |
|---|---|
| `backup_before_obsidian_ui_20261231_175249` | Latest pre-UI-redesign backup (8 modified files + verified DB copy `546`/`5` + `ui_prefs.json`) |
| `backup_before_audit_fixes_20261231_161147` | Pre-audit-fix backup (5 modified files + verified DB copy `546`/`5`) |
| `backup_before_ui_theme_20261231_143545` | Pre-theme-polish GUI backup (`8` files) |
| `backup_before_refinement_stability_20261231_143403` | Full backup prior to Refinement & Stability deployment (`41` files + verified DB) |
| `backup_before_reliability_20261230_135012` | Full backup prior to Reliability upgrade (`34` files + verified DB) |

## Next Recommended Task
Keep development frozen until the photographer requests either: (a) running the deferred `NWV_2270.MOV` benchmark once the external drive is connected, (b) live `125%` DPI monitor verification, or (c) any further approved maintenance task.

## Last Session Handover
- Production `v1.0.0` deployed and verified `2026-12-31` (commit `bbac287`, **6 / 6 suites**, `0` warnings).
- Public GitHub repository synchronized on `main` (`https://github.com/the-farazz/FramePickAI.git`).

## Instructions for the Next Developer
1. Start with `AGENTS.md` and `README.md`.
2. Read `docs/DEVELOPER_GUIDE.md` (Chapters 01–12 first, then the walkthroughs in Volume 4).
3. Run tests strictly against temporary DB copies (see `docs/TESTING.md`).
4. Do not touch `.cache/processing_history.db`, `Output/`, or original wedding videos.
