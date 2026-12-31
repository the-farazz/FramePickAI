# Volume 3 — Intelligence, Scoring & Selection (Chapters 19–25)

[← Back to Developer Guide Index](../DEVELOPER_GUIDE.md) | [← Volume 2](02-video-cv-and-ai-analysis.md)

---

## Chapter 19 — Photography Modes

Different moments need different definitions of a "good photo." A smiling candid bride looking at her groom shouldn't lose to a stiff blank stare at the camera!

Verified `MODE_WEIGHTS` in `framepick/config.py` (each row sums to `1.00`):

| Mode | Facial Sharpness | Camera-Facing | Eyes Open | Motion Stability | Natural Expression | Exposure |
|---|---:|---:|---:|---:|---:|---:|
| `Auto Detect (Recommended)` *(fallback base)* | `0.32` | `0.18` | `0.20` | `0.12` | `0.12` | `0.06` |
| `Portrait` | `0.30` | `0.25` | `0.20` | `0.10` | `0.10` | `0.05` |
| `Couple` | `0.28` | `0.22` | `0.24` | `0.10` | `0.11` | `0.05` |
| `Family Group` | `0.25` | `0.22` | `0.28` | `0.10` | `0.10` | `0.05` |
| `Candid` | `0.32` | `0.05` | `0.18` | `0.10` | `0.28` | `0.07` |
| `Movement` | `0.42` | `0.12` | `0.18` | `0.08` | `0.14` | `0.06` |
| `Details` *(rings, dress, decor)* | `0.50` *(central/global)* | `0.10` *(detail density)* | `0.00` | `0.25` | `0.00` | `0.15` |
| `Manual` *(default before sliders)* | `0.30` | `0.25` | `0.20` | `0.10` | `0.10` | `0.05` |

---

## Chapter 20 — Automatic Scene Classification

- **What it is:** Dynamically figures out what kind of shot is happening in each part of a video (`Portrait`, `Couple`, `Family Group`, `Details`, plus modifiers `Candid` / `Movement`, or conservative `Balanced (Uncertain)`).
- **File location:** `framepick/auto_classifier.py` (789 lines).
- **Important classes:** `FrameAutoEvidence`, `LiveAutoDetector` (provisional real-time mode display with hysteresis during scanning).
- **Important functions:**
  - `select_prominent_foreground_faces(...)` — filters out tiny/distant/blurred background guests so a couple shot stays `Couple` even when guests walk behind them!
  - `extract_frame_evidence(...)` — collects lightweight per-frame scene clues.
  - `blend_scoring_weights(primary_mode, modifiers)` — blends base weights when modifiers like `Candid` or `Movement` apply.
  - `segment_video_scenes(frames, ...)` — runs **after** Pass 1:
    1. Detects hard camera cuts (`dHash ≥ 22` AND `pHash ≥ 20`).
    2. Bridges temporary face-detection dropouts (`≤ 1.10s`) inside the same shot (unless `details_evidence ≥ 0.65`).
    3. Applies FPS-invariant temporal majority smoothing (`smooth_half_sec = 0.28s`) inside each shot.
    4. Merges tiny unstable flicker micro-scenes while keeping real rapid cuts intact.
- **Verified improvement (`2026-12-31`):** Synthetic 120s/3000f benchmark dropped live switches `26 → 6`, micro-scenes `<0.6s` `9 → 0`, and raised primary accuracy `96.10% → 100.00%`. Multi-FPS tests (`24/25/30/50/60 FPS`) all output identical 4 scenes.

---

## Chapter 21 — Frame Scoring and Ranking

- **File location:** `framepick/scorer.py` (364 lines).
- **Important functions:** `score_frames(frames, config)` (fixed/manual mode) and `score_frames_by_scenes(frames, scenes, config)` (Auto Detect).
- **Why two passes?** You cannot judge whether sharpness value `140` is great or terrible until you see the sharpest and blurriest frames in that shot!
  - In Pass 2, `scorer.py` computes the **5th and 95th percentile** (`np.percentile(..., 5)` and `95`) within comparable frames (or per scene in Auto Detect), mapping sharpness cleanly onto `0.0–1.0` without single outlier frames wrecking the scale.
- **Actual production scoring logic (not simplified textbook pseudocode):**
  1. Aggregate foreground face signals (`_aggregate_frame_face_signals`):
     - Compute `focus_miss_penalty` (`0.72` severe / `0.85` moderate / `1.0` crisp) if background is sharp while foreground faces are soft.
     - Penalize closed eyes in groups: `eyes_open_score = mean_eye * (1.0 - 0.35 * closed_ratio)`.
  2. Estimate `expected_foreground_faces` from the **80th percentile** of nearby visible foreground faces; penalize missing subjects via `missing_face_penalty = clip(ratio ** 1.5, 0.20, 1.0)`.
  3. Compute weighted base score `base01` from mode weights.
  4. Apply multipliers: `final01 = base01 * focus_miss_penalty * missing_face_penalty * group_bonus`, scaled to `0–100`.
  5. When no faces appear in non-Details modes, apply `missing_face_penalty` (`0.35`, or `0.55` for `Balanced`).

> **Important honesty rule:** Scores (`0–100`) are **ranking heuristics** to order candidates inside a video—not accuracy percentages!

---

## Chapter 22 — Duplicate and Similarity Detection

- **What it is:** Prevents exporting 5 nearly identical frames from the exact same second when the video has multiple distinct poses.
- **File location:** `framepick/deduplicator.py` (245 lines).
- **Important functions:**
  - `are_near_duplicates(candidate, selected, min_time_sep_sec)` — combines:
    - **`dHash` & `pHash` Hamming distance** (how many of 64 bits differ).
    - **Fast `SSIM`** (structural similarity on grayscale thumbnail).
    - **Facial pose distance (`_pose_distance`)** (expression/landmark delta).
    - **Time gap (`dt`)** vs `min_time_sep_sec` (default `1.5s`).
  - **Key thresholds in code:**
    - Reject immediately as near-duplicate if `(ssim >= 0.965 or (dh <= 4 and ph <= 6)) and pose_d < 0.28`.
    - Within `min_time_sep_sec`: reject *unless* a real expression/pose change occurred (`pose_d >= 0.55` or `(ssim < 0.78 and dh >= 12)`).
    - Beyond `min_time_sep_sec`: still reject if visually identical (`ssim >= 0.92 and dh <= 6 and ph <= 8 and pose_d < 0.36`).
  - `select_distinct_frames(...)` and `select_distinct_frames_by_scenes(...)` — select best and runner-up frames while enforcing cross-scene diversity and rejecting junk below `min_suitable_score` (`20.0`).

---

## Chapter 23 — Smart Portrait Cropping

- **What it is:** Automatically produces professional **`2:3` vertical wedding portraits** from horizontal `16:9` video frames—with **zero blind center cropping**, zero stretching, and zero black borders.
- **File location:** `framepick/portrait_cropper.py` (398 lines).
- **Important class:** `PortraitCropDecision` (`suitable`, `crop_box`, `center_x`, `method`).
- **Important functions:**
  - `_exact_ratio_dims(src_w, src_h, aspect_ratio=(2, 3))` — finds the largest integer `(crop_w, crop_h)` matching exact `2:3`.
  - `_estimate_body_center_x(...)` — checks **visual saliency below the face(s)** to center around torso, bridal jewellery, hands, and dupatta (with a gentle prior near `face_cx` so distant guests don't pull the crop).
  - `_saliency_crop_x(...)` — saliency fallback when no faces exist (never blind center!).
  - `_fits_primary_without_slicing(...)` — anti-face-slicing safety guard keeping hair, earrings, and veil inside the frame.
  - Headroom tightening — gently tightens vertical crop when the subject is distant with excessive empty headroom, **still maintaining exact `2:3`**.
  - **Graceful skip:** Wide group photos where no `2:3` window fits without slicing foreground faces are skipped cleanly for Portrait while Landscape still exports!

---

## Chapter 24 — Image Resizing and Upscaling

- **After** best frames are chosen (never before!), `exporter.py` and `config.py` compute exact target dimensions:
  - `Original Resolution`: native frame (`1920×1080`) or native smart crop (`720×1080`).
  - `2x Upscale (Full HD to 4K UHD)` *(default)*: `3840×2160` landscape / exact **`2160×3240`** portrait.
  - `Custom Resolution`: fits inside user max width/height without cropping or stretching.
- **Resampling algorithm:** **Pillow `Image.Resampling.LANCZOS`** (high-quality optical sinc-like kernel).
- **Optional Subtle Sharpening:** Light unsharp mask applied only when `subtle_sharpen=True` (no skin smoothing, no AI hallucination).
- **Exact `2160×3240` guarantee:** `compute_portrait_target_dimensions()` snaps near-exact `2:3` crops (`<= 0.004` ratio tolerance) to exact `(2160, 3240)`, eliminating the old `2160×3238` integer-rounding bug verified across odd, even, ultrawide, and headroom-tightened inputs (`circle ratio = 1.00000`).

---

## Chapter 25 — Best and Alternative Photograph Selection

- **Best Photos (`num_best`, default `5`):** Highest-scoring distinct frames spanning detected scenes (`Best_Photos/Landscape/`, `Best_Photos/Portrait/`).
- **Alternative Frames (`num_alternatives`, default `3`):** Next-best distinct runner-up poses using relaxed separation (`max(0.35, min_time_sep_sec * 0.6)`) so photographers have backup expressions if a winning frame isn't their favorite (`Alternative_Frames/Landscape/`, `Alternative_Frames/Portrait/`).
- **Zero forced junk:** In Auto Detect mode, frames scoring below `min_suitable_score` (`20.0`) are rejected rather than forcing blurry/dark footage into the Best folder.

[Next: Volume 4 — Export, AI Enhancement & Walkthroughs →](04-export-and-ai-enhancement.md)
