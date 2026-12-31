# Testing & Quality Assurance — FramePick AI

All tests run strictly offline using **isolated temporary directories, temporary output folders, and copied/synthetic SQLite databases**. Never run tests against `.cache/processing_history.db`, `Output/`, or original wedding videos.

---

## 1b. PySide6 (Qt 6) Test Suites (`tests_qt/`)

Executed directly in production `.venv` (`PySide6==6.12.1`, zero `PYTHONPATH` overrides, isolated temp dirs & DB copy):

| File | Result (`2026-12-31`) | Scope |
|---|---|---|
| `tests_qt/test_phase1_extractor.py` | **5 / 5 PASS** (`2.83s`) | Screen 01 defaults matching `config.py`, progress states `25/50/75/100%`, drawers, themes, `1366×768` non-clipping & geometry |
| `tests_qt/test_phase2_enhancer.py` | **5 / 5 PASS** (`3.27s`) | Screen 02 installed defaults (`Natural 35% provenance ON`), bridal preset (`x4plus 80% OFF`), zero duplicate inference, LRU cache bound, sync zoom/pan, `1366×768` |
| `tests_qt/test_phase3_full_app.py` | **4 / 4 PASS** (`13.34s`) | All 6 screens, populated DB copy, 3 themes, dialogs, real isolated video extraction (`1280×720` / `2160×3240`), real DirectML `x4plus` worker (`7.19s`) |
| `tests_qt/test_phase4_prod_verification.py` | **2 / 2 PASS** (`7.70s`, `-W error::ResourceWarning`) | Full `PhotoEnhancerEngine` through PySide6 `EnhancerScreen` (`x4plus` 80% → `2160×3240`, `Saved output`, `inf_calls=1`) + `DriveWaitController` `retry`/`skip`/`change_source`/`reconnect`/`cancel` |

---

## 2. Test Suites & Benchmarks (`tests/`)

| File | Type | Purpose | Latest Production Result (`2026-12-31`) |
|---|---|---|---|
| `tests/test_obsidian_ui_redesign.py` | Regression (`unittest`) | Single-window 4-tab navigation & state retention, Review Gallery independent checkboxes/offline banner, failed Enhancer item visibility without duplicate inference, 3 live themes + responsive viewports (`1366×768`, `1586×992`, `1920×1080`), throttled preview-hook speed & memory benchmark | **5 / 5 PASS** (`23.04s`, `0` warnings) |
| `tests/test_audit_defect_fixes.py` | Regression (`unittest`) | History/Batch Details on populated DB copy, Recovery dialog, Review Gallery + Face Zoom / Compare / Manual Crop, Enhancer 5× rapid open/close thread safety, ROI & Weights 3-theme sync | **4 / 4 PASS** (`9.47s`, `0` warnings) |
| `tests/test_smart_auto_upgrade.py` | Integration (`script`) | Phase 14A synthetic Auto Detect (10 cases), Phase 14B multi-scene export/CSV/provenance, Phase 14C timing/Batch History/DB migration/GUI dashboard, optional Phase 14E (`G:` skipped if offline) | **PASS** (`EXIT=0`, `0` warnings; `G:` skipped) |
| `tests/test_refinement_stability.py` | Regression (`unittest`) | Multi-FPS `24/25/30/50/60`, before/after Auto Detect benchmark (120s/3000f synthetic), exact `2160×3240` across 9 cases, single/multi auto Before/After preview, Up/Down nav, LRU cache bound & stale guard | **9 / 9 PASS** (`19.99s`, `0` warnings) |
| `tests/test_reliability_upgrade.py` | Regression (`unittest`) | 15 tests: sleep prevention, source/output drive disconnect & reconnect, wrong-volume guard, crash recovery, Retry Failed Only, skip completed, unique remaining counts, accurate timer/ETA, `Completed With Errors`, missing/partial exports, disk space & atomic writes, DB migration, GUI smoke | **15 / 15 PASS** (`10.10s`, `0` warnings) |
| `tests/test_realesrgan_and_distortion.py` | Live GPU/AI (`unittest`) | Extraction & legacy `2160×3238 → 2160×3240` distortion check, real DirectML `x2plus` single/multi auto-preview (`tiled_calls`, `saved_mae`), real `x4plus` Full-Length Portrait `80%`, 3-session handle/RSS/worker leak check, `.staging` path isolation | **5 / 5 PASS** (`78.74s`, `0` warnings) |
| `tests/test_history_and_duplicates.py` | Legacy Suite | Earlier processing history & fingerprint duplicate tests *(not in the 6-suite gate; run when changing duplicate logic)* | Not rerun on `2026-12-31` |
| `tests/test_pipeline.py` | Legacy Suite | Earlier core extraction pipeline smoke & accuracy tests | Not rerun on `2026-12-31` |
| `tests/benchmark_enhancer.py` | Benchmark | Real-ESRGAN performance/mode comparison benchmark | Manual only |
| `tests/benchmark_x4_strengths.py` | Benchmark | Real-ESRGAN `x4plus` strength sweep comparison | Manual only |

---

## 2. Verified Execution Commands (Windows PowerShell)

Always pass `-W error::ResourceWarning` and route `TEMP`/`TMP` to `.tmp` inside the workspace:

```powershell
$prod = 'E:\Projects\FramePick'   # replace with your local project root
Set-Location $prod
$env:PYTHONPATH = $prod
$env:TEMP = "$prod\.tmp"
$env:TMP = "$prod\.tmp"
$py = "$prod\.venv\Scripts\python.exe"

& $py -W error::ResourceWarning "$prod\tests\test_obsidian_ui_redesign.py"
& $py -W error::ResourceWarning "$prod\tests\test_audit_defect_fixes.py"
& $py -W error::ResourceWarning "$prod\tests\test_smart_auto_upgrade.py"
& $py -W error::ResourceWarning "$prod\tests\test_refinement_stability.py"
& $py -W error::ResourceWarning "$prod\tests\test_reliability_upgrade.py"
& $py -W error::ResourceWarning "$prod\tests\test_realesrgan_and_distortion.py"
```

### Special Fixture Requirements
- **`test_reliability_upgrade.py` (`test_07` & `test_14`) and `test_smart_auto_upgrade.py` (Phase 14C DB copy check):** expect a **pre-reliability snapshot DB** at `.tmp\prod_history_snapshot.db` (excluded from Git). Without it, `test_smart_auto_upgrade.py` gracefully prints `[SKIP]`, while `test_reliability_upgrade.py` requires that pre-migration snapshot fixture for exact historical assertions (`24` unresolved failed videos + pre-migration `.bak_*` creation).
- **`test_audit_defect_fixes.py` (`test_01`):** copies `.cache\processing_history.db` strictly into a temporary directory and verifies `ProcessingHistoryWindow` + `_BatchDetailsDialog` without writing to production.
- **UI Theme Safety:** Tests monkey-patch `framepick.gui.theme.save_theme_name = lambda _: None` so `.cache\ui_prefs.json` is never modified.

---

## 3. Verification Coverage Details

### Synthetic vs Real-World Testing
- **Synthetic (Automated):** All 5 production suites generate synthetic OpenCV/PyAV videos, synthetic JPEGs (including circle-aspect-ratio targets), and simulated drive/sleep events.
- **Real-World (Manual / Deferred):** Real wedding footage benchmarking (`NWV_2270.MOV` and Phase 14A/14E clips) is skipped gracefully when external drive `G:` is offline and remains intentionally deferred.

### CPU & GPU Testing
- `test_realesrgan_and_distortion.py` exercises live **DirectML GPU** inference (`AMD Radeon Pro 560X`) via `.venv-enhancer` when available; the worker transparently falls back to CPU (`CPUExecutionProvider`) when no GPU provider is active.

### Image Dimension & Distortion Checks
- `test_refinement_stability.py` verifies exact `2160×3240` output across 9 source cases (`1920×1080`, `1920×1079`, `1919×1079`, `1280×720`, `2560×1440`, `3840×2160`, `1440×1080`, `1920×800`, headroom-tightened `590×885`), landscape `3840×2160`, and JPEG Q100 `4:4:4` (`subsampling=0`).
- `test_realesrgan_and_distortion.py` verifies a drawn circle stays `1.00000` aspect ratio across both extraction (`590×885 → 2160×3240`) and Real-ESRGAN enhancement of legacy `2160×3238 → 2160×3240`.

### Auto Before/After Preview & Zero Extra Inference
- Spy wrapper on `_PersistentWorkerBridge.run_tiled_inference` confirms `tiled_calls=1` for single image, `tiled_calls=2` for 2 images, `cache_hits=1`, `saved_mae=0.0000`, `badge=SAVED OUTPUT`, and LRU cache bound (`~41.04 MB` for 2 preview pairs).

### Memory, Handle & Worker Leak Checks
- `test_realesrgan_and_distortion.py` runs 3 consecutive enhancement sessions and asserts zero process handle drift (`delta_handles=+0`, `delta_rss=-0.0 MB`, `alive_workers=0`).

### Throttled Preview Hook Benchmark (`test_obsidian_ui_redesign.py`)
- 120-frame synthetic `640×360 @ 25 FPS` fixture on production (`2026-12-31`):
  - **Hook OFF:** `4.61s` (`30.0 FPS`), peak traced RAM `7.4 MB`
  - **Hook ON (`≤ 2 Hz`, `640px`):** `3.44s` (`39.1 FPS`), peak traced RAM `7.6 MB`, `5` callbacks (`+0.2 MB` peak RAM, zero FPS regression).

### Production Path Isolation
- `test_realesrgan_and_distortion.py` (`test_05`) verifies zero runtime dependency on `.staging` inside deployed production.

### Production Database Integrity Check (Read-Only)
```powershell
& "$prod\.venv\Scripts\python.exe" -c "import sqlite3; con=sqlite3.connect('file:E:/Projects/FramePick/.cache/processing_history.db?mode=ro', uri=True); print(con.execute('PRAGMA integrity_check').fetchone()[0], con.execute('SELECT COUNT(*) FROM processing_history').fetchone()[0], con.execute('SELECT COUNT(*) FROM batch_history').fetchone()[0]); con.close()"
```

---

## 4. Safe Testing Rules & Staging Workflow

1. **Always test changes in `.staging/<task>/` first** before touching production.
2. **Never run automated extraction/enhancement against `Output/` or real wedding folders.**
3. **Note on staging `rrdbnet.py`:** If running `test_realesrgan_and_distortion.py` inside `.staging/<task>/` without copying 255 MB of models, add the `.staging`-gated fallback only inside the staging copy and **never deploy `rrdbnet.py` to production**.
4. **Deployment Gate:** Before deploying, confirm zero running FramePick AI processes, take a timestamped `.cache/backup_*` copy (including DB), deploy only approved files, verify DB integrity read-only, and rerun all 6 suites against production.

---

## 5. Known Testing Gaps

- Real-world Auto Detect comparison on `NWV_2270.MOV` (deferred while external drive is offline).
- Physical `125%` DPI monitor verification (live screenshots verified on `2880×1800 @ 200% DPI` + `1366×768` geometry).
- Automated multi-hour physical USB unplug/replug and real Windows hibernation tests (verified via deterministic mocks/simulation instead).
- Automated test coverage for NVIDIA CUDA execution path (not present on current AMD reference laptop).
