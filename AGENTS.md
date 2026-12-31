# AGENTS.md — Permanent AI Coding Agent Instructions

This file is the **canonical workflow specification** for all AI coding agents working on **FramePick AI by 6A Solutions**. Never assume prior chat history is available; treat the repository source code, documentation, and verified test output as the source of truth.

---

## Current Baseline Notice

- **Status:** Production `v1.1.0-qt` deployed `2026-12-31` (**PySide6 / Qt 6 Obsidian Studio default via `run.bat` → `app_qt.py`**; legacy Tkinter preserved via `run_legacy.bat` → `app.py`).
- **Git state:** Branch `main`, tracking **public** remote `origin` (`https://github.com/the-farazz/FramePickAI.git`). Do NOT commit or push without explicit approval.
- **Verification:** **4 / 4 PySide6 suites** (`16` tests total, incl. real `PhotoEnhancerEngine` UI `x4plus` 80% + `DriveWaitController` recovery + isolated real video extraction) passing directly in `.venv` (`PySide6==6.12.1`), plus backend regression suites. Latest backup: `.cache/backup_before_pyside6_20261231_233952`.
- **Deferred item:** Real-world `NWV_2270.MOV` Auto Detect benchmark is intentionally deferred while the external drive is offline.

---

## 1. Before Starting Any Development Task

Complete all 10 steps before editing any file:

1. Read `AGENTS.md` (this file).
2. Read `README.md`.
3. Read `docs/PROJECT_STATUS.md`.
4. Read the relevant chapter(s) of `docs/DEVELOPER_GUIDE.md`.
5. Read the relevant section(s) of `docs/ARCHITECTURE.md`.
6. Check relevant entries in `docs/CHANGELOG.md` and `docs/DECISIONS.md`.
7. Inspect the current Git branch and working tree (if `.git` exists; otherwise confirm repository status).
8. Identify any existing uncommitted user changes and preserve them.
9. Verify what has already been implemented directly in the source files.
10. Avoid repeating previously completed work or re-opening resolved bugs documented in `docs/TROUBLESHOOTING.md`.

---

## 2. During Development

- **Preserve existing functionality** — make minimal, targeted changes.
- **Respect approved scope** — do not introduce unrelated features, UI redesigns, or new themes unless asked.
- **Protect client assets** — never modify, rename, move, overwrite, or delete source videos or existing exported photographs.
- **Protect production database** — never run tests against `.cache/processing_history.db`; always copy to an isolated temp directory or use `mode=ro` for audits.
- **Protect UI preferences** — monkey-patch `framepick.gui.theme.save_theme_name` in GUI tests so `.cache/ui_prefs.json` is never written.
- **Staging-first for risky changes** — develop and verify major fixes inside an isolated `.staging/<task>/` copy before deploying to production. Do NOT deploy staging-only `rrdbnet.py` fallback edits to production.
- **Avoid unnecessary dependencies** — keep FramePick AI lightweight, local, and offline.
- **No fabricated results** — never claim a test, benchmark, or deployment succeeded without actual command output.
- **No unsolicited builds / commits / pushes** — never run `git commit`, `git push`, or production builds without explicit user approval.
- **Never terminate active user processes** — verify no FramePick AI window or job is running before production deployment.
- **Keep documentation truthful** — clearly distinguish **Staging** from **Production** and **Implemented** from **Verified**.
- **Privacy** — never write real client names, personal usernames, or private media paths into repository docs or tests.

---

## 3. After Every Completed Development Task

Always provide a concise final report containing:

1. Summary of completed work
2. Exact files changed
3. Testing results (with commands and warning counts)
4. Remaining issues or limitations
5. Deployment status (`Staging only` vs `Deployed to Production`)
6. Recommended next action

Then, unless the user already explicitly authorized documentation updates, ask this **exact** question:

> "Task completed. Would you like me to update PROJECT_STATUS.md, CHANGELOG.md and any other affected project documentation before we close this task?"

### If the User Approves Documentation Updates

1. Update `docs/PROJECT_STATUS.md` (keep it concise and current).
2. Add the relevant entry in `docs/CHANGELOG.md`.
3. Update `docs/TECH_STACK.md` if dependencies, runtimes, or models changed.
4. Update `docs/ARCHITECTURE.md` if module boundaries, IPC, threads, or DB schema changed.
5. Update `docs/DEVELOPER_GUIDE.md` (and affected `docs/developer-guide/*.md`) if developer workflows or code contracts changed.
6. Update `docs/TESTING.md` if test suites, commands, or verification gaps changed.
7. Update `docs/TROUBLESHOOTING.md` if bugs were diagnosed or resolved.
8. Update `docs/DECISIONS.md` if technical/product decisions changed.
9. Update `docs/ROADMAP.md` if approved priorities changed.
10. Verify all internal relative Markdown links resolve cleanly.

After completing approved documentation updates, ask this **exact** question:

> "Documentation has been updated. Would you like me to commit and push the approved changes to GitHub?"

Do **not** commit or push without explicit user authorization.

---

## 4. Interrupted or Incomplete Task Protocol

If a task is paused, blocked, or left incomplete:

- Do NOT leave production in a half-deployed state.
- Report the exact stopping point, files touched, and any active background tasks or staging directories.
- Offer to update `docs/PROJECT_STATUS.md` with the exact stopping point, outstanding work, and safe resume instructions.

---

## 5. Key Repository References

- Core orchestrator: `framepick/pipeline.py`
- Config & mode weights: `framepick/config.py`
- Data structures: `framepick/models_data.py`
- Database & recovery: `framepick/history.py`
- AI enhancer engine & worker: `framepick/enhancer/engine.py`, `framepick/enhancer/worker.py`
- Test suites: `tests/` (see `docs/TESTING.md` for exact `-W error::ResourceWarning` commands)

---

## 6. Antigravity Workspace Rule & Enforcement Notes

- Antigravity automatically discovers and loads this root `AGENTS.md` (always-on for its directory scope) and `.agents/rules/framepick-workflow.md` (which points back here to avoid conflicting duplicates).
- **Platform limits:** Each standalone rule file is capped at **24 KB** (`24,000` bytes), and all always-on/global rules share a **20,000-token** budget. Keep `AGENTS.md` compact so it is never truncated.
- **Enforcement limitation:** Other AI tools or editors (outside Antigravity) may not automatically load `.agents/rules/` or enforce post-task prompts; developers should explicitly instruct those tools to read `AGENTS.md` first.
