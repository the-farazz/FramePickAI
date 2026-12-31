# Project Status — FramePick AI by 6A Solutions

## Last Updated
`2026-12-31`

## Current Version
`1.0.0` (`framepick/__init__.py`)

## Current Git Branch
None — **no Git repository (`.git`) is initialized yet**. A GitHub-ready `.gitignore` is in place at the repository root.

## Last Verified Implementation Commit
N/A (not yet committed to Git). Latest verified production deployment completed **`2026-12-31`**.

## Current Development Phase
**Frozen — Post-Audit Stabilization & Documentation Complete.**

---

## Overall Project Summary

FramePick AI is a working, offline Windows desktop and CLI application for extracting sharp, open-eyed, camera-facing, distinct photographs from wedding/event video footage, exporting dual-orientation (`3840×2160` landscape + smart 2:3 `2160×3240` portrait) JPEGs, tracking processing reliability/recovery in SQLite, and optionally enhancing photographer-selected stills with Real-ESRGAN (`x2plus` / `x4plus`) on DirectML GPU or CPU.

All four defects identified in the final production audit were fixed in isolated staging, deployed cleanly to production on `2026-12-31`, and verified by **5 / 5 production regression suites with zero warnings**.

---

## Production Status
- **Deployed & Operational** (idle, clean shutdown verified, zero active extraction or enhancement jobs).
- **Production SQLite DB:** `.cache/processing_history.db` (`888,832` bytes, `PRAGMA integrity_check = ok`, `546` video records, `5` batch records, `0` unresolved failed videos, `0` incomplete batches).
- **Runtime Path Isolation:** Zero dependency on `.staging/`; all extraction/enhancer models and `.venv-enhancer` resolve inside the production project root.

## Staging Status
- Latest staging directory `.staging/audit_fixes_20261231/` matches the deployed 6 files (plus staging-only `rrdbnet.py` fallback, intentionally **not** deployed).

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
| 3-Theme Studio UI (`Obsidian Studio`, `Carbon Neutral`, `Midnight Gold`) | Verified | Cohesive styling, dark titlebars, live switching across windows |
| Real-World `NWV_2270.MOV` Auto Detect Benchmark | Deferred | Intentionally deferred while external source drive is disconnected |
| Repository Documentation & GitHub Readiness | Implemented | Root `README.md`, `AGENTS.md`, `.gitignore`, `.agents/rules/`, and full `docs/` suite created `2026-12-31` |
| Further UI/UX Redesign | Planned | Frozen pending explicit user approval |

---

## Latest Completed Task
- **Complete Repository Documentation & Knowledge Transfer System (`2026-12-31`):** Verified the deployed production codebase read-only, created `.gitignore`, updated `README.md`, created `AGENTS.md` + `.agents/rules/framepick-workflow.md`, and authored all core docs plus the 50-chapter `docs/DEVELOPER_GUIDE.md` system. Zero application code or database changes.

## Work in Progress
- None (development is frozen).

## Pending Tasks
1. *(Optional, user decision)* Initialize a private Git repository and push clean code/documentation (`.gitignore` already excludes DB, backups, media, venvs, and models).
2. *(Deferred)* Run the read-only real-world Auto Detect benchmark on `NWV_2270.MOV` when the external drive is reconnected.
3. *(Optional, future)* Remove unused `scipy` entry from `requirements.txt` after explicit approval.

## Known Bugs
- **None active.** All four defects discovered in the `2026-12-31` production audit are **resolved, deployed, and verified** (see `docs/CHANGELOG.md` and `docs/TROUBLESHOOTING.md`).

## Pending Verification
- Real-world footage Auto Detect comparison on `NWV_2270.MOV` (external source drive intentionally disconnected).

---

## Testing Results (`2026-12-31`, Production Code, `-W error::ResourceWarning`)

| Suite | Result | Duration | Warnings |
|---|---|---|---|
| `tests/test_audit_defect_fixes.py` | **4 / 4 PASS** | `4.56s` | `0` |
| `tests/test_smart_auto_upgrade.py` | **PASS** (Phases 14A, 14B, 14C; `G:` skipped) | ~`10s` | `0` |
| `tests/test_refinement_stability.py` | **9 / 9 PASS** | `8.17s` | `0` |
| `tests/test_reliability_upgrade.py` | **15 / 15 PASS** | `8.12s` | `0` |
| `tests/test_realesrgan_and_distortion.py` | **5 / 5 PASS** | `80.10s` | `0` |

## Current Technical Limitations
- Windows 10/11 only (relies on Win32 APIs for power, drive identity, DWM titlebars, and DPI).
- No automated setup `.bat` script yet for the optional `.venv-enhancer` environment.
- `scipy` is listed in `requirements.txt` and installed in `.venv` but currently unused.
- Extraction and enhancement run sequentially (one video / one photo at a time) by design to stay within 16 GB RAM.
- Real-ESRGAN `x4plus` 80% portrait enhancement takes ~34s per `2160×3240` image on AMD Radeon Pro 560X (DirectML).
- `AGENTS.md` auto-loading depends on the AI tool supporting workspace instruction files (Antigravity supports it natively).

## Important Development Decisions
See [DECISIONS.md](DECISIONS.md) (ADR-001 through ADR-012). Key non-negotiables: offline-only, read-only sources, non-overwriting atomic exports, manual final photo selection (no auto-culling), and isolated enhancement worker.

## Backup and Recovery References

| Backup Folder (inside `.cache/`, excluded from Git) | Contents |
|---|---|
| `backup_before_audit_fixes_20261231_161147` | Latest pre-deployment backup (5 modified files + verified DB copy `546`/`5`) |
| `backup_before_ui_theme_20261231_143545` | Pre-theme-polish GUI backup (`8` files) |
| `backup_before_refinement_stability_20261231_143403` | Full backup prior to Refinement & Stability deployment (`41` files + verified DB) |
| `backup_before_reliability_20261230_135012` | Full backup prior to Reliability upgrade (`34` files + verified DB) |

## Next Recommended Task
Keep development frozen until the photographer requests either: (a) running the deferred `NWV_2270.MOV` benchmark once the external drive is connected, (b) initializing a private Git repo for backup, or (c) starting an approved UI/UX redesign phase.

## Last Session Handover
- Production deployment verified `2026-12-31`; idle app launched and cleanly closed (`exit 0`).
- Complete documentation system added `2026-12-31` without touching any code, DB, or media files.

## Instructions for the Next Developer
1. Start with `AGENTS.md` and `README.md`.
2. Read `docs/DEVELOPER_GUIDE.md` (Chapters 01–12 first, then the walkthroughs in Volume 4).
3. Run tests strictly against temporary DB copies (see `docs/TESTING.md`).
4. Do not touch `.cache/processing_history.db`, `Output/`, or original wedding videos.
