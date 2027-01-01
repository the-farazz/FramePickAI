# Deployment & Development Workflow Guide — FramePick AI

This guide explains how **FramePick AI by 6A Solutions** moves changes from an idea to daily production use—covering **production vs. staging, local deployment, backups, rollback vs. UI fallback, GitHub vs. local backups, and when to use a lightweight direct workflow**.

> **Key takeaway:** You do **not** need deployment to run code. In FramePick AI, **execution**, **deployment**, and **GitHub push** are three completely separate actions.

---

## 1. End-to-End Development Workflow

```mermaid
flowchart TD
    A["New Feature or Improvement"] --> B["Development"]
    B --> C["Staging Environment"]
    C --> D["Execute and Test"]
    D --> E{"Everything Working?"}
    E -->|No| B
    E -->|Yes| F["Backup Current Production"]
    F --> G["Deploy Updated Code"]
    G --> H["Production Verification"]
    H --> I{"Successful?"}
    I -->|Yes| J["Update Documentation"]
    J --> K["Commit and Push to GitHub"]
    I -->|No| L["Rollback Using Backup"]
```

---

## 2. What Is Production?

**Production** is the live copy of FramePick AI used for actual photography work:

```text
<project-root>/
├── app_qt.py                  # Default PySide6 (Qt 6) entry point
├── app.py                     # Preserved legacy Tkinter entry point
├── run.bat                    # Launches PySide6 app (default)
├── run_legacy.bat             # Launches Tkinter fallback
├── framepick/                 # Core application code (ui_qt/, gui/, enhancer/, backend)
├── models/                    # Local offline AI models (excluded from Git)
├── Output/                    # Exported photographs & reports (excluded from Git)
├── .venv/                     # Main runtime (includes PySide6==6.12.1)
├── .venv-enhancer/            # Isolated AI enhancement worker runtime
└── .cache/
    └── processing_history.db  # Live SQLite processing & batch history
```

Double-clicking `run.bat` executes the production PySide6 application locally.

---

## 3. What Is Staging?

**Staging** is an isolated working copy used to build and test risky changes without disturbing the production app:

```text
<project-root>/.staging/<task-name>/
```

For example, the PySide6 migration was developed and verified inside `.staging/pyside6_ui_migration/` before touching production.

| Aspect | Production | Staging |
|---|---|---|
| Purpose | Actual daily photography work | Development and testing |
| UI during migration | Previous stable UI (Tkinter) | New UI under development (PySide6) |
| Database | Live `processing_history.db` | Isolated test copy |
| Photographs | Real exported client photos | Synthetic or isolated test photos |
| Risk of bugs | Kept as low as possible | Expected while building |
| Can be executed? | Yes | Yes |

Because both environments are independent, you can keep using production safely while a major upgrade is being built and tested in staging.

---

## 4. What Is Deployment?

**Deployment** means promoting tested code from staging into the production folder so daily work uses the updated version.

```mermaid
flowchart LR
    A["Production<br/>Tkinter UI"]
    B["Staging<br/>PySide6 UI"]
    B -->|Testing Passed| C["Local Deployment"]
    C --> D["Production<br/>PySide6 UI"]
    A -->|Backup| E["Previous Snapshot"]
```

During the PySide6 migration (`v1.1.0-qt`, commit `59093a9`), deployment performed these steps:

1. Confirmed no active production processing or enhancement job was running.
2. Created a timestamped backup of production code, tests, config, database, user preferences, and `pip freeze` versions.
3. Installed `PySide6==6.12.1` into production `.venv`.
4. Copied verified `framepick/ui_qt/`, `app_qt.py`, and `tests_qt/` (excluding staging-only files like `.venv-qt/`, `.tmp/`, and staging-only `rrdbnet.py` edits).
5. Updated `run.bat` (PySide6 default), added `run_legacy.bat` (Tkinter fallback), and updated `requirements.txt` and `setup.bat`.
6. Ran production verification suites using isolated temporary data and confirmed database integrity.
7. Launched one clean idle production instance.

**Deployment in FramePick AI is 100% local.** No internet host, cloud server, or external deployment platform is required.

---

## 5. Why Do We Create a Local Backup?

Even after staging tests pass, an issue can still appear in production (startup error, database error, crash, or missing history). A timestamped backup inside `.cache/` lets you restore the exact working state immediately.

Latest pre-PySide6 snapshot:

```text
<project-root>/.cache/backup_before_pyside6_20261231_233952/
```

| Backup Item | Purpose |
|---|---|
| `app.py` | Previous entry point |
| `framepick/` | Previous application source code |
| `tests/` | Previous test suite snapshot |
| `run.bat`, `setup.bat` | Previous launcher & setup scripts |
| `requirements.txt` | Previous declared dependencies |
| `processing_history.db` | Exact pre-deployment SQLite history copy |
| `ui_prefs.json` | Saved theme/UI preferences |
| `pip_freeze_prod_venv.txt` | Exact installed package versions before upgrade |

---

## 6. Rollback vs. UI Fallback

**Rollback** restores the previous working version if a deployment causes a serious problem:

```mermaid
flowchart TD
    A["Working Software V1"] --> B["Create Backup"]
    B --> C["Deploy V2"]
    C --> D{"Working Correctly?"}
    D -->|Yes| E["Continue Using V2"]
    D -->|No| F["Restore From Backup"]
    F --> G["Working Software V1"]
```

FramePick AI also provides an instant **UI fallback**:

- **`run.bat`** → Launches the new **PySide6 (Qt 6)** application (`app_qt.py`).
- **`run_legacy.bat`** → Launches the preserved **Tkinter** application (`app.py`).

Using `run_legacy.bat` lets you temporarily switch back to the older UI without deleting or overwriting anything. A **full rollback** goes further by restoring files and package versions from the timestamped `.cache/backup_before_*/` folder.

---

## 7. GitHub vs. Local Deployment Backups

GitHub and local deployment backups protect **different things**:

| Data | GitHub (`origin/main`) | Local Deployment Backup (`.cache/backup_before_*/`) |
|---|---|---|
| Source code | Yes | Yes (specific snapshot) |
| Committed version history | Yes | Single snapshot |
| Documentation | Yes | Only if copied into backup |
| Live SQLite database (`processing_history.db`) | **No** (private, ignored) | Yes |
| User preferences (`ui_prefs.json`) | **No** | Yes |
| Installed package snapshot (`pip freeze`) | Not automatically | Yes |
| Original videos | **No** | **No** |
| Exported photographs | **No** | **No** |
| Local AI model files (`models/`) | **No** | **No** |

> **Important physical safety note:** Local deployment backups inside `.cache/` currently sit on the **same physical drive** as production. If that entire drive fails physically, both production and `.cache/` backups are lost. Always keep an independent copy of important databases and exported photographs on a **separate physical drive**.

---

## 8. Direct Development vs. Staging-Based Development

You do **not** need a full staging copy for every small edit. Choose the workflow that matches the risk:

| Approach | Best For | Trade-Offs |
|---|---|---|
| **Direct development** | Minor UI tweaks, copy fixes, small low-risk bug fixes | Faster and simpler, but edits affect the live app immediately |
| **Staging-based development** | Major UI migrations, SQLite schema changes, extraction/AI engine changes | Slightly slower, but keeps the working production app fully protected |

---

## 9. Six Core Terms to Remember

| Term | Simple Meaning |
|---|---|
| **Development** | Writing or improving code |
| **Execution** | Running the application (works in either staging or production) |
| **Staging** | An isolated copy used to build and test safely |
| **Deployment** | Promoting tested code into the live production folder |
| **Backup** | Keeping a snapshot of the previous working state (code + DB + prefs + packages) |
| **Rollback** | Restoring the previous working state if an upgrade fails |

**GitHub Push** is a separate step that uploads committed source code and documentation to the remote repository. Execution, deployment, and GitHub push can each happen independently.

---

## Related Documentation

- [PROJECT_STATUS.md](PROJECT_STATUS.md) — Current deployed version, commit hash, and backup references
- [CHANGELOG.md](CHANGELOG.md) — Detailed history of deployments and fixes
- [ARCHITECTURE.md](ARCHITECTURE.md) — Runtime processes, IPC, and module layout
- [TESTING.md](TESTING.md) — Verified test commands and isolation rules
- [developer-guide/07-testing-operations-and-handover.md](developer-guide/07-testing-operations-and-handover.md) — Chapter 44 operational reference
