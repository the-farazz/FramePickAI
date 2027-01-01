# FramePick AI — Complete Developer Guide (50 Chapters)

### Every Frame Holds a Memory.

Welcome to **FramePick AI by 6A Solutions**! This guide is written for a developer who knows basic Python and wants to understand the entire application from zero—including video processing, computer vision, AI models, databases, reliability, desktop UI, testing, and deployment—without needing access to any prior chat history.

> **Authoritative Baseline:** Verified against the deployed production codebase (`v1.1.0-qt`, `2026-12-31`). **PySide6 (Qt 6) Obsidian Studio** (`run.bat` → `app_qt.py`, `framepick/ui_qt/`) is the default desktop UI; the legacy Tkinter shell (`run_legacy.bat` → `app.py`, `framepick/gui/`) is preserved as a fallback.

---

## How to Use This Guide

Because 50 detailed chapters would be hard to read in a single file, the guide is split into **7 structured volumes** inside `docs/developer-guide/`:

| Volume | Chapters | Focus |
|---|---|---|
| [01 — Foundations & Architecture](developer-guide/01-foundations-and-architecture.md) | 01–12 | Product story, digital image/video basics, stack, architecture, folder structure, startup, config, dataclasses |
| [02 — Video, Computer Vision & AI Analysis](developer-guide/02-video-cv-and-ai-analysis.md) | 13–18 | PyAV decoding, CV fundamentals, quality metrics, YuNet, MediaPipe Face Landmarker, eyes/gaze/expressions |
| [03 — Intelligence, Scoring & Selection](developer-guide/03-intelligence-scoring-and-selection.md) | 19–25 | Photography modes, Auto Detect scenes, two-pass scoring, duplicate filtering, smart 2:3 crop, Lanczos, best/alt selection |
| [04 — Export, AI Enhancement & Walkthroughs](developer-guide/04-export-and-ai-enhancement.md) | 26–32 + 2 Walkthroughs | `DSCL`/`DSCP` export, CSV/HTML, Real-ESRGAN `x2plus`/`x4plus`, DirectML ONNX, provenance, preview cache, **End-to-End Walkthrough #1 (Video → Export → Enhance)** & **#2 (Standalone JPEG → Enhance)** |
| [05 — Database & Reliability](developer-guide/05-database-and-reliability.md) | 33–38 | SQLite history, Video Tracker, crash recovery, external drive monitor, sleep prevention, timing & ETA |
| [06 — GUI, Threading & Performance](developer-guide/06-gui-threading-and-performance.md) | 39–42 | Tkinter UI & 3 themes, threads & isolated worker IPC, CPU/GPU/RAM management, error diagnostics |
| [07 — Testing, Operations & Handover](developer-guide/07-testing-operations-and-handover.md) | 43–50 | QA & tests, staging/deployment, common tasks, reading order, safe feature addition, limitations, onboarding checklist, glossary |

---

## Complete 50-Chapter Index

### Volume 1 — Foundations & Architecture
- [Chapter 01 — Project Introduction](developer-guide/01-foundations-and-architecture.md#chapter-01--project-introduction)
- [Chapter 02 — Original Problem Statement](developer-guide/01-foundations-and-architecture.md#chapter-02--original-problem-statement)
- [Chapter 03 — Project Objectives and Scope](developer-guide/01-foundations-and-architecture.md#chapter-03--project-objectives-and-scope)
- [Chapter 04 — Understanding Digital Images and Pixels](developer-guide/01-foundations-and-architecture.md#chapter-04--understanding-digital-images-and-pixels)
- [Chapter 05 — Understanding Videos, Frames and FPS](developer-guide/01-foundations-and-architecture.md#chapter-05--understanding-videos-frames-and-fps)
- [Chapter 06 — Understanding Image Resolution and Aspect Ratio](developer-guide/01-foundations-and-architecture.md#chapter-06--understanding-image-resolution-and-aspect-ratio)
- [Chapter 07 — Complete Technology Stack](developer-guide/01-foundations-and-architecture.md#chapter-07--complete-technology-stack)
- [Chapter 08 — Software Architecture](developer-guide/01-foundations-and-architecture.md#chapter-08--software-architecture)
- [Chapter 09 — Complete Project Folder Structure](developer-guide/01-foundations-and-architecture.md#chapter-09--complete-project-folder-structure)
- [Chapter 10 — Application Entry Point and Startup Sequence](developer-guide/01-foundations-and-architecture.md#chapter-10--application-entry-point-and-startup-sequence)
- [Chapter 11 — Configuration and Application Settings](developer-guide/01-foundations-and-architecture.md#chapter-11--configuration-and-application-settings)
- [Chapter 12 — Data Structures and Python Dataclasses](developer-guide/01-foundations-and-architecture.md#chapter-12--data-structures-and-python-dataclasses)

### Volume 2 — Video, Computer Vision & AI Analysis
- [Chapter 13 — Video Reading and Decoding](developer-guide/02-video-cv-and-ai-analysis.md#chapter-13--video-reading-and-decoding)
- [Chapter 14 — Computer Vision Fundamentals](developer-guide/02-video-cv-and-ai-analysis.md#chapter-14--computer-vision-fundamentals)
- [Chapter 15 — Image Quality Analysis](developer-guide/02-video-cv-and-ai-analysis.md#chapter-15--image-quality-analysis)
- [Chapter 16 — Face Detection Using YuNet](developer-guide/02-video-cv-and-ai-analysis.md#chapter-16--face-detection-using-yunet)
- [Chapter 17 — Facial Landmark Analysis Using MediaPipe](developer-guide/02-video-cv-and-ai-analysis.md#chapter-17--facial-landmark-analysis-using-mediapipe)
- [Chapter 18 — Eye Openness, Gaze and Expression Analysis](developer-guide/02-video-cv-and-ai-analysis.md#chapter-18--eye-openness-gaze-and-expression-analysis)

### Volume 3 — Intelligence, Scoring & Selection
- [Chapter 19 — Photography Modes](developer-guide/03-intelligence-scoring-and-selection.md#chapter-19--photography-modes)
- [Chapter 20 — Automatic Scene Classification](developer-guide/03-intelligence-scoring-and-selection.md#chapter-20--automatic-scene-classification)
- [Chapter 21 — Frame Scoring and Ranking](developer-guide/03-intelligence-scoring-and-selection.md#chapter-21--frame-scoring-and-ranking)
- [Chapter 22 — Duplicate and Similarity Detection](developer-guide/03-intelligence-scoring-and-selection.md#chapter-22--duplicate-and-similarity-detection)
- [Chapter 23 — Smart Portrait Cropping](developer-guide/03-intelligence-scoring-and-selection.md#chapter-23--smart-portrait-cropping)
- [Chapter 24 — Image Resizing and Upscaling](developer-guide/03-intelligence-scoring-and-selection.md#chapter-24--image-resizing-and-upscaling)
- [Chapter 25 — Best and Alternative Photograph Selection](developer-guide/03-intelligence-scoring-and-selection.md#chapter-25--best-and-alternative-photograph-selection)

### Volume 4 — Export, AI Enhancement & Walkthroughs
- [Chapter 26 — Photograph Export and Naming](developer-guide/04-export-and-ai-enhancement.md#chapter-26--photograph-export-and-naming)
- [Chapter 27 — CSV Reports and HTML Contact Sheets](developer-guide/04-export-and-ai-enhancement.md#chapter-27--csv-reports-and-html-contact-sheets)
- [Chapter 28 — AI Photo Enhancement](developer-guide/04-export-and-ai-enhancement.md#chapter-28--ai-photo-enhancement)
- [Chapter 29 — Real-ESRGAN x2plus and x4plus](developer-guide/04-export-and-ai-enhancement.md#chapter-29--real-esrgan-x2plus-and-x4plus)
- [Chapter 30 — ONNX Runtime and DirectML](developer-guide/04-export-and-ai-enhancement.md#chapter-30--onnx-runtime-and-directml)
- [Chapter 31 — CSV Provenance and Source Frame Reconstruction](developer-guide/04-export-and-ai-enhancement.md#chapter-31--csv-provenance-and-source-frame-reconstruction)
- [Chapter 32 — Before/After Preview and Caching](developer-guide/04-export-and-ai-enhancement.md#chapter-32--beforeafter-preview-and-caching)
- [End-to-End Walkthrough #1: Single Video → Export → Optional AI Enhancement](developer-guide/04-export-and-ai-enhancement.md#end-to-end-walkthrough-1--single-video--export--optional-ai-enhancement)
- [End-to-End Walkthrough #2: Standalone JPEG → AI Enhancement](developer-guide/04-export-and-ai-enhancement.md#end-to-end-walkthrough-2--standalone-jpeg--ai-enhancement)

### Volume 5 — Database & Reliability
- [Chapter 33 — SQLite Database Management](developer-guide/05-database-and-reliability.md#chapter-33--sqlite-database-management)
- [Chapter 34 — Video Tracking and Duplicate Processing Protection](developer-guide/05-database-and-reliability.md#chapter-34--video-tracking-and-duplicate-processing-protection)
- [Chapter 35 — Reliability and Recovery System](developer-guide/05-database-and-reliability.md#chapter-35--reliability-and-recovery-system)
- [Chapter 36 — External Drive Monitoring](developer-guide/05-database-and-reliability.md#chapter-36--external-drive-monitoring)
- [Chapter 37 — Sleep Prevention](developer-guide/05-database-and-reliability.md#chapter-37--sleep-prevention)
- [Chapter 38 — Processing Time and ETA Calculation](developer-guide/05-database-and-reliability.md#chapter-38--processing-time-and-eta-calculation)

### Volume 6 — GUI, Threading & Performance
- [Chapter 39 — Desktop GUI and Theme Management](developer-guide/06-gui-threading-and-performance.md#chapter-39--desktop-gui-and-theme-management)
- [Chapter 40 — Background Threads and Worker Processes](developer-guide/06-gui-threading-and-performance.md#chapter-40--background-threads-and-worker-processes)
- [Chapter 41 — CPU, GPU and RAM Management](developer-guide/06-gui-threading-and-performance.md#chapter-41--cpu-gpu-and-ram-management)
- [Chapter 42 — Error Handling and Diagnostics](developer-guide/06-gui-threading-and-performance.md#chapter-42--error-handling-and-diagnostics)

### Volume 7 — Testing, Operations & Handover
- [Chapter 43 — Testing and Quality Assurance](developer-guide/07-testing-operations-and-handover.md#chapter-43--testing-and-quality-assurance)
- [Chapter 44 — Staging and Production Deployment](developer-guide/07-testing-operations-and-handover.md#chapter-44--staging-and-production-deployment)
- [Chapter 45 — Common Developer Tasks](developer-guide/07-testing-operations-and-handover.md#chapter-45--common-developer-tasks)
- [Chapter 46 — Recommended Code Reading Order](developer-guide/07-testing-operations-and-handover.md#chapter-46--recommended-code-reading-order)
- [Chapter 47 — How to Add New Features Safely](developer-guide/07-testing-operations-and-handover.md#chapter-47--how-to-add-new-features-safely)
- [Chapter 48 — Current Limitations](developer-guide/07-testing-operations-and-handover.md#chapter-48--current-limitations)
- [Chapter 49 — Developer Onboarding Checklist](developer-guide/07-testing-operations-and-handover.md#chapter-49--developer-onboarding-checklist)
- [Chapter 50 — Technical Glossary](developer-guide/07-testing-operations-and-handover.md#chapter-50--technical-glossary)

---

## Companion Docs

- [README.md](../README.md) — Quick start & overview
- [AGENTS.md](../AGENTS.md) — Permanent rules for AI coding agents
- [TECH_STACK.md](TECH_STACK.md) — Exact versions, models & AI vs custom code
- [ARCHITECTURE.md](ARCHITECTURE.md) — Diagrams, IPC & SQLite ER schema
- [DEPLOYMENT_AND_WORKFLOW.md](DEPLOYMENT_AND_WORKFLOW.md) — Production vs. staging, deployment, backup & rollback guide
- [PROJECT_STATUS.md](PROJECT_STATUS.md) — Live status & handover snapshot
- [TESTING.md](TESTING.md) — Exact test commands & safety rules
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — Diagnostics & resolved bugs
