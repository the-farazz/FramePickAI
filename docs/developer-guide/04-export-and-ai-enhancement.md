# Volume 4 — Export, AI Enhancement & Walkthroughs (Chapters 26–32)

[← Back to Developer Guide Index](../DEVELOPER_GUIDE.md) | [← Volume 3](03-intelligence-scoring-and-selection.md)

---

## Chapter 26 — Photograph Export and Naming

- **What it is:** Saves winning Landscape and Smart Portrait frames atomically with clean camera-style filenames, JPEG Quality 100 `4:4:4` (or lossless PNG), zero accidental overwrites.
- **File location:** `framepick/exporter.py` (1,105 lines).
- **Important functions:**
  - `extract_video_number(video_stem)` — extracts digits from video name (e.g. `NWV_2068` → `2068`).
  - `orientation_prefix(width, height)` — `"DSCP"` if `height > width`, else `"DSCL"`.
  - `build_export_filename(...)` — produces `DSCL20681.JPG` or `DSCP20681.JPG` (zero underscores, timestamps, or spaces; uppercase extension).
  - `resolve_paired_sequence(...)` & `resolve_unique_export_path(...)` — guarantees Landscape & Portrait versions of the same frame share the exact same numeric ID, restarting at `1` per video and incrementing automatically if a filename already exists!
  - `_atomic_publish_tmp(tmp_path, dest_path)` — writes to `.<name>.<hex>.tmp`, calls `fsync`, then publishes atomically via `os.link` (non-overwriting!) or `os.rename` fallback so power loss never leaves half-written JPEGs.
  - `save_image_exact(...)` / `save_portrait_image(...)` — encodes JPEG with `quality=98..100` (default `100`), `subsampling=0` (**true 4:4:4 chroma**), `optimize=False`; writes raw lossless PNG buffer when unscaled & unsharpened for bit-exact parity.
  - `reconcile_partial_exports(...)` — cleans **only** orphan `.tmp` staging files before retrying an interrupted video (never touches completed exports).
- **What not to break:** Never replace `_atomic_publish_tmp` with plain `open(dest, "wb")` or `os.replace`, which can overwrite existing client photographs!

---

## Chapter 27 — CSV Reports and HTML Contact Sheets

- **40-column CSV Provenance (`CSV_COLUMNS` in `exporter.py`):**
  - Core columns: `source_file`, `source_video_name`, `exported_filename`, `orientation`, `photo_sequence`, `tier`, `rank_in_video`, `mode`, `frame_number`, `timestamp_sec`, `resolution`, `total_faces`, `foreground_faces`, `expected_foreground_faces`, `sharpness_rank`, `ranking_heuristic_score`, `raw_face_sharpness`, `sharpness_score_norm`, `camera_facing_score`, `head_facing_score`, `gaze_camera_score`, `eyes_open_score`, `eyes_status_summary`, `motion_stability_score`, `natural_expression_score`, `exposure_score`, `focus_miss_penalty`, `missing_face_penalty`, `exported_path`.
  - Scene & crop columns: `selected_mode`, `detected_modes`, `scene_number`, `scene_start_sec`, `scene_end_sec`, `foreground_subject_count`, `classification_confidence`, `applied_scoring_profile`, `crop_coordinates`, `classification_uncertainty`, `portrait_skip_reason`.
- **Offline HTML Contact Sheets (`write_html_contact_sheet`):** Pure static HTML + relative links to `thumbs/` and exported images—opens locally in any browser with zero server or internet required.
- **Outputs:** `Reports/all_extracted_photos.csv`, per-video CSVs, `Review/index.html`, and per-video contact sheets.

---

## Chapter 28 — AI Photo Enhancement

- **What it is:** Optional, independent post-selection enhancer that reduces video compression softness and upscales genuine detail without changing faces or identity.
- **File location:** `framepick/enhancer/engine.py` (804 lines) + `framepick/gui/enhancer_window.py` (1,251 lines).
- **Important classes:** `EnhancementConfig`, `EnhancementProgress`, `EnhancementResult`, `_PersistentWorkerBridge`, `PhotoEnhancerEngine`.
- **4 Verified Enhancement Modes (`MODE_SPECS`):**

| Mode | Model | Pre-Denoise | Chroma Lock | Strength Scale | Max Effective Blend |
|---|---|---|---:|---:|---:|
| `Natural Enhancement` *(code default)* | `RealESRGAN_x2plus` | `minimal` | `0.95` | `1.00` | `0.75` |
| `Full-Length Portrait Enhancement` *(preferred bridal preset)* | `RealESRGAN_x4plus` | `bilateral_mild` | `0.95` | `1.00` | `0.75` |
| `Compression Artifact Reduction` | `RealESRGAN_x2plus` | `compression_mild` | `0.96` | `0.95` | `0.70` |
| `Strong Enhancement` | `RealESRGAN_x4plus` | `bilateral_mild` | `0.90` | `1.25` | `0.85` |

- **Default vs Preferred Preset:** Code default is `Natural Enhancement` (`RealESRGAN_x2plus`, `35%`, `use_source_provenance=True`). The photographer's preferred starting preset for full-length bridal `720×1080 → 2160×3240` portraits is **`Full-Length Portrait Enhancement`, `RealESRGAN_x4plus`, `80%` strength, CSV provenance OFF**.
- **Color Locking & Blending:** Blends the AI output with the original image according to `effective_alpha = min(max_effective_blend, raw_strength * strength_scale)` and locks chroma (`0.90`–`0.96`) so skin tones and dress colors stay faithful to the camera!
- **Strictly NO generative face replacement:** No GFPGAN, no CodeFormer, no synthetic skin smoothing.

---

## Chapter 29 — Real-ESRGAN x2plus and x4plus

- **What it is:** Official pretrained **RRDBNet** (Residual-in-Residual Dense Block Network, 23 blocks, `num_feat=64`, `num_grow_ch=32`) photographic super-resolution models by Tencent/Xintao.
- **File location:** `framepick/enhancer/rrdbnet.py` (201 lines).
- **Two models:**
  - `RealESRGAN_x2plus` (`scale=2`, `63.96 MB` `.pth` → `63.97 MB` `.onnx`): conservative 2× restoration.
  - `RealESRGAN_x4plus` (`scale=4`, `63.94 MB` `.pth` → `63.95 MB` `.onnx`): stronger 4× supersampling (ideal for `~720×1080` portrait crops downscaled cleanly back to `2160×3240`).
- **One-time export command:** `.venv-enhancer\Scripts\python.exe -m framepick.enhancer.rrdbnet` downloads `.pth` weights via `download_weight()` and exports fixed **`256×256` tile** ONNX models via `export_onnx_model()` using CPU PyTorch (`torch==2.16.0+cpu`).

---

## Chapter 30 — ONNX Runtime and DirectML

- **What it is:** Executes the exported `.onnx` models in an isolated worker process (`framepick/enhancer/worker.py`, 407 lines) inside `.venv-enhancer`.
- **Provider priority (`TiledRealESRGANRunner._get_session`):**
  1. `CUDAExecutionProvider` (if NVIDIA CUDA is available)
  2. `DmlExecutionProvider` (**AMD/Intel/NVIDIA Windows DirectML GPU** — active on reference AMD Radeon Pro 560X)
  3. `CPUExecutionProvider` (guaranteed offline fallback)
- **Why fixed `256×256` overlapping tiles?** DirectML handles fixed shapes smoothly with predictable VRAM. Each tile uses `DEFAULT_TILE_SIZE = 256` and `DEFAULT_TILE_OVERLAP = 16` pixels. Adjacent upscaled tiles are combined with **smooth linear feathering weights** so zero tile seams appear!
- **Verified performance (`2026-12-31`, Radeon Pro 560X):**
  - `RealESRGAN_x2plus` single test image: **`~2.7s`**
  - `RealESRGAN_x4plus` `80%` portrait `2160×3240`: **`34.05s`**, peak **`454 MB` RAM**
  - 3-session leak check: **`delta_handles=+0`**, **`delta_rss=-1.0 MB`**, **`alive_workers=0`**

---

## Chapter 31 — CSV Provenance and Source Frame Reconstruction

- **What it is:** Optional feature allowing the enhancer to skip double-JPEG compression by reading the original video's exact frame & crop coordinates from `Reports/*.csv` and re-decoding an uncompressed native frame!
- **File location:** `framepick/enhancer/provenance.py` (354 lines).
- **Important classes / functions:** `PhotoProvenance`, `ReconstructedSource`, `ProvenanceIndex`, `match_native_portrait_crop()`, `read_image_unicode()`, `reconstruct_native_source()`.
- **Graceful fallback:** If CSV reports aren't found, the source drive is disconnected, or `use_source_provenance=False`, `engine.py` enhances the input JPEG directly and notes `"Direct JPEG enhancement (provenance disabled)"`.

---

## Chapter 32 — Before/After Preview and Caching

- **File location:** `framepick/gui/enhancer_window.py` (`PreviewPairCache` + `AIPhotoEnhancerWindow`).
- **How completed previews avoid re-running AI:**
  1. **Single photo:** Immediately after `enhance_photo()` saves the file, the UI automatically loads `(original_input, actual_saved_output)` from disk—**zero extra AI inference** (`tiled_calls=1`, `saved_mae=0.0000`).
  2. **Multiple photos:** After batch completion, the first completed item loads automatically. Clicking any item (or pressing **Up / Down** arrow keys) displays its saved comparison immediately.
  3. **Bounded LRU cache (`PreviewPairCache(max_entries=6)`):** Keeps up to 6 decoded image pairs in RAM (~41 MB for 2 pairs), evicting the oldest entry automatically so memory never explodes during large batches.
  4. **Stale-preview token (`_preview_request_id`):** Every switch increments the ID; slow background disk reads from an earlier selection are discarded.
  5. **Clear badges:** `SAVED OUTPUT` (green) vs `TEMPORARY PREVIEW (Not Saved)` (amber) vs `PREVIEW UNAVAILABLE` (red). Fit and `100%` zoom with synchronized drag/pan are preserved.

---

## End-to-End Walkthrough #1 — Single Video → Export → Optional AI Enhancement

Follow how `D:\Wedding_Footage\NWV_2068.MOV` (`1920×1080`, `25 FPS`, `3,000` frames) travels through the actual code:

1. **User clicks Start Processing (`gui/main_window.py`)**: Main thread reads `ExtractionConfig` from UI variables, checks `DriveMonitor` (source accessible, output disk has ≥250 MB reserve), creates a `BatchRecord` in SQLite (`history.py`), acquires `SleepPreventionManager`, and spawns a background worker thread running `FramePickPipeline`.
2. **Probe (`video_io.py`)**: `probe_video()` reads `1920×1080`, `25 FPS`, `3,000` frames, `120.0s`, rotation `0°`.
3. **Pass 1 frame loop (`pipeline.py`)**: Calls `iter_video_frames()` → for each frame computes `quality_metrics.py` sharpness/noise/exposure/motion/`dHash`/`pHash`/thumb, runs `FaceAnalyzer.analyze()` (MediaPipe + YuNet supplement), feeds `LiveAutoDetector` for provisional UI progress updates pushed to `ui_queue`.
4. **Scene segmentation (`auto_classifier.py`)**: `segment_video_scenes()` detects hard cuts, bridges ≤`1.10s` face dropouts, smooths `±0.28s`, returns `SceneSegment` list (e.g. `Portrait`, `Couple`, `Family Group`).
5. **Pass 2 scoring (`scorer.py`)**: `score_frames_by_scenes()` normalizes sharpness per scene (5th–95th percentile), applies focus-miss/missing-face penalties and group bonuses, writes `total_score`.
6. **Selection (`deduplicator.py`)**: `select_distinct_frames_by_scenes()` picks `5` distinct best + `3` distinct runner-up frames respecting `dHash`, `pHash`, `SSIM`, pose distance, and `min_time_sep_sec=1.5`.
7. **Exact re-decode (`video_io.py`)**: `redecode_exact_frames()` fetches full `1920×1080` BGR pixels for only those ~8 winning frames.
8. **Smart crop & export (`portrait_cropper.py` + `exporter.py`)**:
   - Landscape saved via `save_image_exact()` → Lanczos `3840×2160` → atomic `.tmp → fsync → os.link` → `Best_Photos/Landscape/DSCL20681.JPG` (Q100 `4:4:4`).
   - Smart 2:3 crop (`720×1080` around face + torso/jewellery/dupatta) saved via `save_portrait_image()` → exact Lanczos `2160×3240` → `Best_Photos/Portrait/DSCP20681.JPG` (Q100 `4:4:4`).
   - Runner-ups saved in `Alternative_Frames/`.
9. **Reports & DB (`exporter.py` + `history.py`)**: Writes 40-column CSV report, offline HTML contact sheet + thumbnails, commits video record and batch counts to `.cache/processing_history.db`, releases sleep lock.
10. **Manual selection → Optional enhancement**: Photographer reviews outputs and picks `DSCP20681.JPG`, opens **AI Photo Enhancer**, chooses `Full-Length Portrait Enhancement` (`80%`, provenance OFF), and gets `Output/Enhanced/...` with automatic Before/After `SAVED OUTPUT` preview.

---

## End-to-End Walkthrough #2 — Standalone JPEG → AI Enhancement

Enhancing an existing JPEG (e.g., `D:\Favorites\portrait_01.jpg`) with **no source video and no CSV provenance**:

1. **User opens AI Photo Enhancer (`gui/enhancer_window.py`)**: Main thread captures `out_dir` and spawns `_probe_worker` to detect DirectML GPU & ONNX model readiness safely.
2. **User selects `portrait_01.jpg`**, sets Mode = `Full-Length Portrait Enhancement`, Strength = `80%`, CSV Provenance = **OFF**, clicks **Start Enhancement**.
3. **Config capture (`enhancer_window.py`)**: Main thread builds `EnhancementConfig(mode=MODE_FULL_LENGTH_PORTRAIT, strength_percent=80, use_source_provenance=False, output_dir=...)` and starts worker thread.
4. **Engine (`enhancer/engine.py`)**: `PhotoEnhancerEngine.enhance_photo()` reads `portrait_01.jpg` with `read_image_unicode()`, skips provenance reconstruction, logs `"Direct JPEG enhancement (provenance disabled)"`, runs mild bilateral pre-denoise, writes temp PNG, and invokes `_PersistentWorkerBridge.run_tiled_inference()`.
5. **Isolated Worker (`enhancer/worker.py` in `.venv-enhancer`)**: Loads `RealESRGAN_x4plus_tile256.onnx` on `DmlExecutionProvider` (or CPU fallback), splits image into overlapping `256×256` tiles (`overlap=16`), emits `{"event":"tile","done":k,"total":N}` progress lines, stitches with linear feathering, returns upscaled PNG.
6. **Blend, color-lock & save (`engine.py`)**: Downscales supersampled 4× output cleanly to target `2160×3240` (for 2:3 portrait), locks chroma (`0.95`), blends at `effective_alpha = min(0.75, 0.80 * 1.0) = 0.75`, saves JPEG Q100 `4:4:4` to `Output/Enhanced/`.
7. **Auto Preview (`enhancer_window.py`)**: Worker pushes `("photo_done", res)` to `_ui_queue`. Main thread automatically loads `(portrait_01.jpg, saved_enhanced_output)` into `PreviewPairCache`, displays green `SAVED OUTPUT` badge, and closes worker pipes cleanly (`alive_workers=0`).

[Next: Volume 5 — Database & Reliability →](05-database-and-reliability.md)
