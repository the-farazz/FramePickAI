# Volume 2 — Video, Computer Vision & AI Analysis (Chapters 13–18)

[← Back to Developer Guide Index](../DEVELOPER_GUIDE.md) | [← Volume 1](01-foundations-and-architecture.md)

---

## Chapter 13 — Video Reading and Decoding

- **What it is:** Opens video files read-only, inspects metadata, streams frames sequentially, and re-decodes exact shortlisted full-resolution frames for export.
- **Why it exists / Problem solved:** Loading an entire 1080p video into RAM would consume tens of gigabytes and crash a 16 GB laptop. Decoding frame-by-frame keeps memory tiny.
- **Technologies used:** PyAV (`av==19.1.0`, bundled FFmpeg) primary; OpenCV `cv2.VideoCapture` fallback for unusual/corrupt headers.
- **File location:** `framepick/video_io.py` (429 lines).
- **Important classes:** `VideoReadError`, `FrameReaderCache` (LRU `max_items=16` used by Review Gallery frame stepping).
- **Important functions:**
  - `probe_video(video_path)` → `VideoMetadata` (handles rotation metadata via `_detect_rotation_pyav` and `_apply_rotation`).
  - `iter_video_frames(video_path, step=1, ...)` → yields `(frame_index, pts, timestamp_sec, bgr)`.
  - `redecode_exact_frames(video_path, targets)` → fetches full-resolution BGR frames for only the shortlisted `(frame_index, pts)` winners.
- **Input / Output:** Path → `VideoMetadata` or BGR NumPy arrays `(H, W, 3)`.
- **Dependencies:** `av`, `cv2`, `numpy`, `models_data.py`.
- **Common failures:** Missing `moov` atom or disconnected USB drive (raises `VideoReadError` / triggers OpenCV fallback).
- **Where to edit:** Codec quirks, rotation handling, or decoder threading.
- **What not to break:** Never open source files in write mode; preserve exact PTS/frame alignment so `redecode_exact_frames()` matches analyzed frames bit-for-bit.

---

## Chapter 14 — Computer Vision Fundamentals

**Computer Vision (CV)** means writing code that measures useful facts from pixels without a human looking at the screen.

Key concepts used in FramePick AI:
- **Blur vs Sharpness:** Sharp edges change brightness *suddenly* from pixel to pixel. Blurry edges change *gradually*. Math filters like Laplacian and Sobel detect how strong those brightness jumps are.
- **Noise vs Detail:** High-ISO night video has random pixel speckles ("grain"). Naive sharpness scores accidentally reward grainy frames! We estimate noise first (`estimate_noise_sigma`) and subtract/smooth it lightly so real focus wins over grain.
- **Exposure:** Too dark loses shadow detail; too bright ("blown highlights") turns white dresses into flat blank patches.
- **Motion Blur:** When subjects or cameras move during a slow shutter frame, adjacent frames differ sharply and edges smear.

---

## Chapter 15 — Image Quality Analysis

- **What it is:** Pure-math CV measurements for sharpness, noise, exposure, motion stability, perceptual hashes, and fast SSIM.
- **File location:** `framepick/quality_metrics.py` (308 lines).
- **Technologies used:** OpenCV (`Laplacian`, `Sobel`, `GaussianBlur`), NumPy.
- **Important functions:**
  - `estimate_noise_sigma(gray)` — fast Immerkær-style noise estimator.
  - `compute_patch_sharpness(bgr_or_gray, compensate_noise=True)` — combines **Laplacian variance** (fine detail) and **Tenengrad gradient energy** (Sobel edge contrast), with gentle `3×3` Gaussian smoothing when `noise_sigma > 1.8` and noise variance subtraction when `noise_sigma > 0.5`.
  - `compute_face_and_eye_sharpness(...)` — measures sharpness specifically on **original-resolution face & eye crops** so sharp stage flowers never beat a blurry face!
  - `compute_global_and_central_metrics(full_bgr)` — used especially for `Details` mode and background sharpness comparisons.
  - `compute_background_sharpness(...)` — detects "focus miss" (sharp background, soft subject).
  - `compute_exposure_score(...)` — penalizes severe under/over-exposure and clipping.
  - `compute_motion_stability(...)` — compares frame-to-frame difference against neighboring frames.
  - `compute_dhash(...)`, `compute_phash(...)`, `compute_fast_ssim(...)` — used for hard-cut detection and duplicate filtering.
- **Input / Output:** BGR/grayscale patches → float scores / 64-bit integer hashes.
- **What not to break:** Always keep face/eye sharpness computed on the **original-resolution frame**, never a downscaled preview.

---

## Chapter 16 — Face Detection Using YuNet

- **What it is:** Pretrained lightweight ONNX face detector (`models/face_detection_yunet_2023mar.onnx`, `0.22 MB`) from OpenCV Zoo.
- **Why it exists:** Detects **multiple faces quickly** (up to `max_faces=20`) including smaller faces in crowded wedding family groups where a landmark-only model can miss people.
- **File location:** Integrated inside `framepick/face_analyzer.py` (745 lines) via `cv2.FaceDetectorYN`.
- **Important distinction from simplified explanations:** FramePick AI runs **MediaPipe Face Landmarker first** (`source="mediapipe"`) and uses **YuNet as a multi-face detector/supplement** (`source="yunet+mediapipe"`), cropping each extra YuNet-found face to run MediaPipe single-face landmark analysis on it!
- **Common failures:** Missing `.onnx` model (fix via `download_models.py`). Tiny distant background guests may be detected but are filtered later by `select_prominent_foreground_faces()`.

---

## Chapter 17 — Facial Landmark Analysis Using MediaPipe

- **What it is:** Google MediaPipe Tasks Face Landmarker (`models/face_landmarker.task`, `3.58 MB`).
- **Why it exists:** Given a face, it predicts **478 3D landmark points** (eye corners, eyelids, iris centers, nose tip, mouth corners, jawline), **52 facial blendshape scores** (including blink and smile intensities), and an optional **4×4 transformation matrix** for 3D head pose.
- **File location:** `framepick/face_analyzer.py` (`FaceAnalyzer` class).
- **Important methods:** `__init__(...)` loads both `FaceLandmarker` (multi-face and single-face crop runners with `output_face_blendshapes=True`) and YuNet. `_build_face_from_mediapipe(...)` converts raw detections into `FaceMetrics`.
- **Head Pose Estimation:** Uses MediaPipe's transformation matrix when available, falling back to **OpenCV `cv2.solvePnP`** with 6 canonical 3D facial points to compute **yaw** (left/right), **pitch** (up/down), and **roll** (tilt).
- **What not to break:** Never swap or alter landmark index tuples (`LEFT_EYE_EAR`, `RIGHT_EYE_EAR`, `LEFT_EYE_POLY`, `RIGHT_EYE_POLY`) without re-verifying against the MediaPipe 478-point mesh map.

---

## Chapter 18 — Eye Openness, Gaze and Expression Analysis

Inside `framepick/face_analyzer.py`:
- **Eye Openness (combining two signals):**
  1. **MediaPipe blink blendshapes** (`eyeBlinkLeft`, `eyeBlinkRight`).
  2. **Geometric EAR (Eye Aspect Ratio):** ratio of vertical eyelid distance to horizontal eye width using the 6 landmark points in `LEFT_EYE_EAR` / `RIGHT_EYE_EAR`.
  - When faces are very small, angled sharply, wearing **glasses** (`_detect_possible_glasses()` checks specular glare/frame edges), or when blendshape and EAR strongly disagree (`eye_blend_ear_diff`), the face is marked **`uncertain`** with lower `eye_confidence` rather than falsely claiming certainty!
- **Gaze vs Head Direction:**
  - **Head facing** comes from yaw/pitch/roll.
  - **Actual eye gaze** comes from iris landmark deviation between outer and inner eye corners (`iris_score`), blended `0.55 * iris_score + 0.45 * bs_gaze` when gaze blendshapes are present. This catches subjects whose head faces the camera while their eyes glance sideways.
- **Natural Expression:** Combines smile blendshapes and natural mouth/eye geometry without rewarding exaggerated grimaces.
- **Note on privacy & ethics:** Eyes and faces are **never** artificially opened, replaced, or modified—analysis is strictly for *ranking* genuine frames.

[Next: Volume 3 — Intelligence, Scoring & Selection →](03-intelligence-scoring-and-selection.md)
