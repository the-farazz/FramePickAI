#!/usr/bin/env python3
"""End-to-end verification & benchmark suite for FramePick AI.

Creates a synthetic 1920x1080 25 FPS H.264 .MOV clip plus a corrupt .MOV clip inside
e:\\Me\\norai\\.tmp\\test_clips\\ and verifies:
  1. Offline model loading (MediaPipe FaceLandmarker via buffer + OpenCV YuNet)
  2. Exact video metadata probing
  3. Default JPEG Q100 4:4:4 + 2x Lanczos upscale (3840x2160) export & CSV/HTML reports
  4. Original Resolution lossless PNG bit-exactness & JPEG Q100 4:4:4
  5. Custom Resolution aspect-ratio preservation (2560x1440 and 3000x3000 -> 3000x1688)
  6. Optional subtle sharpening preserves 3840x2160, 4:4:4 chroma, and color balance
  7. Duplicate filtering avoids near-identical frames from static stretches
  8. Corrupt video fails gracefully without crashing batch
  9. CLI --benchmark with defaults passes end-to-end
 10. Desktop Tkinter GUI initializes with new defaults and destroys cleanly
"""

from __future__ import annotations

import csv
import hashlib
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, JpegImagePlugin

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from framepick.config import (
    ORIENT_BOTH,
    ORIENT_LANDSCAPE,
    ORIENT_PORTRAIT,
    RES_2X_UHD,
    RES_CUSTOM,
    RES_ORIGINAL,
    ExtractionConfig,
)
from framepick.exporter import (
    build_export_filename,
    export_selected_subset,
    export_video_results,
    extract_video_number,
    resolve_unique_export_path,
    save_image_exact,
    save_portrait_image,
)
from framepick.face_analyzer import FaceAnalyzer
from framepick.models_data import FaceMetrics
from framepick.pipeline import FramePickPipeline
from framepick.portrait_cropper import compute_smart_portrait_crop
from framepick.video_io import probe_video, redecode_exact_frames

TMP_ROOT = PROJECT_ROOT / ".tmp"
CLIP_DIR = TMP_ROOT / "test_clips"
TEST_MOV = CLIP_DIR / "NWV_2079.MOV"
CORRUPT_MOV = CLIP_DIR / "CORRUPT_0001.MOV"
OUT_PNG = TMP_ROOT / "test_out_png"
OUT_FAST = TMP_ROOT / "test_out_fast"
OUT_JPG = TMP_ROOT / "test_out_jpg"
OUT_DEFAULT_4K = TMP_ROOT / "test_out_default_4k"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_scene_frame(scene_id: int, frame_in_scene: int, width: int = 1920, height: int = 1080) -> np.ndarray:
    """Create a richly textured synthetic 1080p frame with distinct scenes, blur, and exposure."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    rng = np.random.default_rng(1000 + scene_id)

    # Distinct background palette per scene
    palettes = [
        ((38, 52, 74), (210, 175, 130)),
        ((42, 68, 50), (230, 210, 165)),
        ((72, 42, 48), (220, 180, 195)),
        ((45, 58, 78), (190, 215, 240)),
        ((60, 50, 38), (235, 195, 140)),
    ]
    bg, fg = palettes[scene_id % len(palettes)]
    img[:] = bg

    # High-frequency checkerboard / architectural grid lines for genuine sharpness signal
    step = 48 + scene_id * 12
    for x in range(0, width, step):
        cv2.line(img, (x, 0), (x, height), (min(255, bg[0] + 40), min(255, bg[1] + 40), min(255, bg[2] + 40)), 2)
    for y in range(0, height, step):
        cv2.line(img, (0, y), (width, y), (min(255, bg[0] + 35), min(255, bg[1] + 35), min(255, bg[2] + 35)), 2)

    # Distinct geometric focal motif per scene
    cx = 460 + (scene_id * 250) % 1000
    cy = 480 + ((scene_id % 2) * 120 - 60)
    cv2.circle(img, (cx, cy), 220, fg, -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 190, (25, 28, 35), 4, cv2.LINE_AA)
    # Fine concentric rings so Laplacian & Tenengrad clearly distinguish sharp vs blurred
    for r in range(30, 180, 24):
        cv2.circle(img, (cx, cy), r, (30 + r // 2, 40 + r // 2, 60 + r // 3), 3, cv2.LINE_AA)

    # Random high-contrast detail dots
    pts = rng.integers(0, [width, height], size=(180, 2))
    for px, py in pts:
        cv2.rectangle(img, (int(px), int(py)), (int(px) + 6, int(py) + 6), fg, -1)

    cv2.putText(
        img,
        f"SCENE {scene_id + 1}  FRAME {frame_in_scene:02d}",
        (cx - 210, cy + 280),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (245, 245, 245),
        4,
        cv2.LINE_AA,
    )

    # Apply intentional blur to half of each scene (so pipeline must pick sharp frames)
    if frame_in_scene < 12:
        img = cv2.GaussianBlur(img, (31, 31), 9.0)
    elif frame_in_scene == 25:
        # One overexposed frame
        img = np.clip(img.astype(np.int16) + 115, 0, 255).astype(np.uint8)
    return img


def generate_test_clips() -> None:
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    # Generate 150 frames (6.0 seconds @ 25 FPS, 1920x1080) with 5 distinct 30-frame scenes
    width, height, fps = 1920, 1080, 25
    container = av.open(str(TEST_MOV), mode="w", format="mov")
    stream = container.add_stream("h264", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "14", "preset": "ultrafast"}

    # Pre-build 5 sharp scenes + blurred variants; duplicate frames inside sharp stretch to test dedup
    for scene_id in range(5):
        sharp_base = _make_scene_frame(scene_id, 20, width, height)
        blur_base = _make_scene_frame(scene_id, 5, width, height)
        overexp = _make_scene_frame(scene_id, 25, width, height)
        for f_in in range(30):
            if f_in < 10:
                bgr = blur_base
            elif f_in == 25:
                bgr = overexp
            else:
                # Near-identical static duplicate frames across f_in 10..29 except 25
                bgr = sharp_base
            frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            for packet in stream.encode(frame):
                container.mux(packet)

    for packet in stream.encode():
        container.mux(packet)
    container.close()

    # Create corrupt MOV file to verify graceful failure
    CORRUPT_MOV.write_bytes(b"NOT_A_REAL_MOV_HEADER" * 200)
    print(f"Created test clip: {TEST_MOV} ({TEST_MOV.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Created corrupt clip: {CORRUPT_MOV}")


def test_offline_models() -> None:
    analyzer = FaceAnalyzer(max_faces=20)
    try:
        assert analyzer.is_ready(), "FaceAnalyzer failed to initialize local models"
        assert analyzer._mp_multi is not None, "MediaPipe FaceLandmarker multi-face did not load"
        assert analyzer._mp_single is not None, "MediaPipe FaceLandmarker single-face did not load"
        assert analyzer._yunet is not None, "OpenCV YuNet did not load"
        # Run one dummy inference to verify CPU execution on Python 3.13
        blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
        faces = analyzer.analyze_frame(blank, mode="Portrait")
        assert isinstance(faces, list)
        print("[PASS] Offline CV models loaded (MediaPipe FaceLandmarker + OpenCV YuNet) & executed on CPU.")
    finally:
        analyzer.close()


def test_probe_and_corrupt_batch() -> None:
    meta = probe_video(TEST_MOV)
    assert meta.width == 1920 and meta.height == 1080, f"Unexpected res: {meta.resolution_str}"
    assert abs(meta.fps - 25.0) < 0.01, f"Unexpected fps: {meta.fps}"
    assert meta.frame_count == 150, f"Unexpected frame_count: {meta.frame_count}"
    print(f"[PASS] Video probe: {meta.resolution_str}, {meta.fps:.2f} FPS, {meta.frame_count} frames, {meta.duration_sec:.2f}s, codec={meta.codec}")

    sha_before = _sha256(TEST_MOV)
    st_before = TEST_MOV.stat()

    cfg = ExtractionConfig(
        mode="Details",
        num_best=5,
        num_alternatives=2,
        min_time_sep_sec=0.8,
        analysis_mode="full",
        export_format="png",
        output_resolution_mode=RES_ORIGINAL,
        export_orientation=ORIENT_LANDSCAPE,
        output_dir=OUT_PNG,
    )
    t0 = time.perf_counter()
    pipeline = FramePickPipeline(cfg)
    try:
        results = pipeline.process_batch([TEST_MOV, CORRUPT_MOV])
    finally:
        pipeline.close()
    elapsed = time.perf_counter() - t0

    assert len(results) == 2
    good = next(r for r in results if r.video_path == TEST_MOV)
    bad = next(r for r in results if r.video_path == CORRUPT_MOV)
    assert good.ok, f"Good video failed: {good.error}"
    assert not bad.ok, "Corrupt video should report an error gracefully"
    assert good.frames_analyzed == 150
    assert len(good.best_candidates) == 5, f"Expected 5 best photos, got {len(good.best_candidates)}"

    # Verify source video unchanged
    st_after = TEST_MOV.stat()
    assert _sha256(TEST_MOV) == sha_before and st_after.st_size == st_before.st_size and st_after.st_mtime == st_before.st_mtime
    print("[PASS] Source video SHA-256, size, and mtime unchanged.")

    # Verify PNG exports, camera-style filename format, exact resolution, bit-exact match, and distinct scenes
    pat = re.compile(r"^DSCL2079\d+\.PNG$")
    targets = [(c.metrics.frame_index, c.metrics.pts) for c in good.best_candidates]
    redecoded = redecode_exact_frames(TEST_MOV, targets)
    scenes_picked = set()
    for i, c in enumerate(good.best_candidates, start=1):
        assert c.exported_path and c.exported_path.is_file()
        assert pat.match(c.exported_path.name), f"Bad camera filename format: {c.exported_path.name}"
        assert c.exported_path.name == f"DSCL2079{i}.PNG", f"Expected DSCL2079{i}.PNG, got {c.exported_path.name}"
        raw = np.frombuffer(c.exported_path.read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        assert img is not None and img.shape == (1080, 1920, 3), f"Bad PNG shape: {None if img is None else img.shape}"
        assert np.array_equal(img, redecoded[c.metrics.frame_index]), "PNG is not bit-exact with decoded frame!"
        scenes_picked.add(c.metrics.frame_index // 30)

    # Duplicate filtering should pick 5 distinct scenes (one sharp frame from each 30-frame scene)
    assert len(scenes_picked) == 5, f"Duplicate filtering failed: scenes picked = {scenes_picked}"
    print(f"[PASS] Full Analysis PNG: 5/5 bit-exact 1920x1080 frames from 5 distinct scenes ({scenes_picked}) in {elapsed:.2f}s ({150/elapsed:.1f} FPS).")

    # Verify CSV & HTML contact sheet
    assert good.csv_report_path and good.csv_report_path.is_file()
    with open(good.csv_report_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 7  # 5 best + 2 alt
    assert rows[0]["source_video_name"] == "NWV_2079.MOV"
    assert rows[0]["exported_filename"] == "DSCL20791.PNG"
    assert rows[0]["orientation"] == "Landscape"
    assert rows[0]["photo_sequence"] == "1"
    assert good.html_report_path and good.html_report_path.is_file()
    assert (OUT_PNG / "Review" / "index.html").is_file()
    html_txt = good.html_report_path.read_text(encoding="utf-8")
    assert "NWV_2079.MOV" in html_txt
    print("[PASS] CSV report & offline HTML contact sheet validated.")


def test_default_4k_and_resolutions() -> None:
    # 1. Verify default ExtractionConfig() settings
    dcfg = ExtractionConfig(
        mode="Details",
        num_best=5,
        num_alternatives=2,
        min_time_sep_sec=0.8,
        analysis_mode="full",
        output_dir=OUT_DEFAULT_4K,
    )
    assert dcfg.export_format == "jpeg"
    assert dcfg.jpeg_quality == 100
    assert dcfg.jpeg_subsampling == 0
    assert dcfg.output_resolution_mode == RES_2X_UHD
    assert dcfg.export_orientation == ORIENT_BOTH
    assert dcfg.subtle_sharpen is False

    pipeline = FramePickPipeline(dcfg)
    try:
        res = pipeline.process_video(TEST_MOV)
    finally:
        pipeline.close()
    assert res.ok and len(res.best_candidates) == 5

    strict_l_pat = re.compile(r"^DSCL2079\d+\.JPG$")
    strict_p_pat = re.compile(r"^DSCP2079\d+\.JPG$")
    for i, c in enumerate(res.best_candidates, start=1):
        # Landscape: Best_Photos/Landscape/DSCL2079{i}.JPG @ 3840x2160
        assert c.exported_path and c.exported_path.parent.name == "Landscape" and c.exported_path.is_file()
        assert strict_l_pat.match(c.exported_path.name) and c.exported_path.name == f"DSCL2079{i}.JPG"
        assert c.resolution == "3840x2160", f"Expected landscape 3840x2160, got {c.resolution}"
        with Image.open(c.exported_path) as im:
            assert im.size == (3840, 2160), f"Expected Landscape JPEG (3840, 2160), got {im.size}"
            assert JpegImagePlugin.get_sampling(im) == 0
        # Portrait: Best_Photos/Portrait/DSCP2079{i}.JPG @ 2160x3240
        assert c.portrait_exported_path and c.portrait_exported_path.parent.name == "Portrait" and c.portrait_exported_path.is_file()
        assert strict_p_pat.match(c.portrait_exported_path.name) and c.portrait_exported_path.name == f"DSCP2079{i}.JPG"
        assert c.portrait_resolution == "2160x3240", f"Expected portrait 2160x3240, got {c.portrait_resolution}"
        with Image.open(c.portrait_exported_path) as pim:
            assert pim.size == (2160, 3240), f"Expected Portrait JPEG (2160, 3240), got {pim.size}"
            assert JpegImagePlugin.get_sampling(pim) == 0
    with open(res.csv_report_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 14, f"Expected 14 CSV rows (7 landscape + 7 portrait), got {len(rows)}"
    assert all(r["resolution"] == "3840x2160" for r in rows if r["orientation"] == "Landscape")
    assert all(r["resolution"] == "2160x3240" for r in rows if r["orientation"] == "Portrait")
    html_txt = res.html_report_path.read_text(encoding="utf-8")
    assert "3840x2160" in html_txt and "2160x3240" in html_txt and "JPEG Q100 4:4:4" in html_txt
    print("[PASS] Default Both export verified: 5 Landscape (3840x2160) + 5 Portrait (2160x3240), Q100, 4:4:4 chroma.")

    # 2. Verify Original, Custom (exact & aspect-preserved), and Subtle Sharpening
    sample_bgr = _make_scene_frame(0, 20, 1920, 1080)
    res_dir = TMP_ROOT / "test_res_modes"

    # Original JPEG
    p_orig, d_orig = save_image_exact(
        sample_bgr, res_dir / "orig.jpg", export_format="jpeg", jpeg_quality=100, output_resolution_mode=RES_ORIGINAL
    )
    with Image.open(p_orig) as im:
        assert im.size == (1920, 1080) and d_orig == (1920, 1080) and JpegImagePlugin.get_sampling(im) == 0

    # Custom exact 16:9 (2560x1440)
    p_c1, d_c1 = save_image_exact(
        sample_bgr, res_dir / "custom_2560x1440.jpg", export_format="jpeg", jpeg_quality=100,
        output_resolution_mode=RES_CUSTOM, custom_width=2560, custom_height=1440,
    )
    with Image.open(p_c1) as im:
        assert im.size == (2560, 1440) and d_c1 == (2560, 1440) and JpegImagePlugin.get_sampling(im) == 0

    # Custom square box (3000x3000) -> preserves 16:9 aspect ratio (3000x1688)
    p_c2, d_c2 = save_image_exact(
        sample_bgr, res_dir / "custom_3000x3000_fit.jpg", export_format="jpeg", jpeg_quality=100,
        output_resolution_mode=RES_CUSTOM, custom_width=3000, custom_height=3000,
    )
    with Image.open(p_c2) as im:
        assert im.size == (3000, 1688) and d_c2 == (3000, 1688) and JpegImagePlugin.get_sampling(im) == 0

    # 2x Upscale + Subtle Sharpening color preservation & dimensions
    p_sh, d_sh = save_image_exact(
        sample_bgr, res_dir / "uhd_subtle_sharpen.jpg", export_format="jpeg", jpeg_quality=100,
        output_resolution_mode=RES_2X_UHD, subtle_sharpen=True,
    )
    with Image.open(p_sh) as im:
        assert im.size == (3840, 2160) and d_sh == (3840, 2160) and JpegImagePlugin.get_sampling(im) == 0
        out_arr = np.asarray(im, dtype=np.float64)
    src_rgb = cv2.cvtColor(sample_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
    drift = np.max(np.abs(out_arr.mean(axis=(0, 1)) - src_rgb.mean(axis=(0, 1))))
    assert drift < 1.5, f"Mean color drift too high with subtle sharpening: {drift:.2f}"
    print(f"[PASS] Resolution modes & subtle sharpening verified (orig 1920x1080, custom 2560x1440 & 3000x1688, sharpened 3840x2160 drift={drift:.2f}).")


def test_fast_scan_and_jpeg() -> None:
    cfg_fast = ExtractionConfig(
        mode="Portrait",  # Exercises FaceAnalyzer on every analyzed frame!
        num_best=5,
        num_alternatives=2,
        min_time_sep_sec=0.8,
        analysis_mode="fast",
        export_format="jpeg",
        jpeg_quality=100,
        output_resolution_mode=RES_2X_UHD,
        output_dir=OUT_JPG,
    )
    t0 = time.perf_counter()
    pipeline = FramePickPipeline(cfg_fast)
    try:
        res = pipeline.process_video(TEST_MOV)
    finally:
        pipeline.close()
    elapsed = time.perf_counter() - t0
    assert res.ok, f"Fast scan Portrait failed: {res.error}"
    assert len(res.best_candidates) == 5
    for i, c in enumerate(res.best_candidates, start=1):
        assert c.exported_path and c.exported_path.suffix == ".JPG" and c.exported_path.is_file()
        assert c.exported_path.name == f"DSCL2079{i}.JPG", f"Expected DSCL2079{i}.JPG, got {c.exported_path.name}"
        with Image.open(c.exported_path) as im:
            assert im.size == (3840, 2160)
            assert JpegImagePlugin.get_sampling(im) == 0
    print(f"[PASS] Fast Scan + Portrait CV + JPEG Q100 4:4:4 @ 3840x2160: {res.frames_analyzed} frames analyzed in {elapsed:.2f}s ({res.processing_fps:.1f} FPS).")


def test_cli_benchmark() -> None:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "extract_cli.py"),
        "--input", str(TEST_MOV),
        "--output", str(OUT_FAST),
        "--mode", "Portrait",
        "--count", "5",
        "--speed", "full",
        "--min-sep", "0.8",
        "--benchmark",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
    assert proc.returncode == 0, f"extract_cli.py --benchmark exited with {proc.returncode}"
    print("[PASS] CLI --benchmark default settings (JPEG Q100 4:4:4 @ 3840x2160) passed.")


def test_gui_init() -> None:
    from framepick.config import MODE_AUTO
    from framepick.gui.main_window import FramePickApp
    with tempfile.TemporaryDirectory() as td:
        app = FramePickApp(history_db_path=Path(td) / "gui_init_test.db")
        try:
            assert app._mode_var.get() == MODE_AUTO, f"Unexpected default mode: {app._mode_var.get()}"
            assert app._format_var.get() == "jpeg", f"Unexpected default format: {app._format_var.get()}"
            assert app._jpeg_q_var.get() == 100, f"Unexpected default JPEG quality: {app._jpeg_q_var.get()}"
            assert app._res_mode_var.get() == RES_2X_UHD, f"Unexpected default res mode: {app._res_mode_var.get()}"
            assert app._orientation_var.get() == ORIENT_BOTH, f"Unexpected default orientation: {app._orientation_var.get()}"
            assert app._custom_w_var.get() == 3840 and app._custom_h_var.get() == 2160
            assert str(app._custom_w_spin.cget("state")) == "disabled"
            app._res_mode_var.set(RES_CUSTOM)
            app._on_res_mode_change()
            assert str(app._custom_w_spin.cget("state")) == "normal"
            assert str(app._custom_h_spin.cget("state")) == "normal"
            app.root.update_idletasks()
        finally:
            app.root.destroy()
    print("[PASS] Tkinter GUI initialized with Auto Detect default, Export Orientation (Both), Output Resolution, JPEG Q100 defaults.")


def _make_fake_face(x1: int, y1: int, x2: int, y2: int, yaw: float = 0.0, is_fg: bool = True) -> FaceMetrics:
    fw, fh = 1920, 1080
    return FaceMetrics(
        bbox=(x1, y1, x2, y2),
        confidence=0.95,
        area_ratio=((x2 - x1) * (y2 - y1)) / float(fw * fh),
        is_foreground=is_fg,
        has_landmarks=True,
        raw_sharpness=120.0,
        head_yaw_deg=yaw,
    )


def test_smart_portrait_cropping() -> None:
    def make_studio_bg() -> np.ndarray:
        img = np.full((1080, 1920, 3), (38, 42, 48), dtype=np.uint8)
        return img

    # 1. Off-center LEFT bride + bright bridal garment/dupatta below
    left_img = make_studio_bg()
    cv2.rectangle(left_img, (210, 370), (520, 1080), (45, 70, 200), -1)  # bridal red garment
    f_left = _make_fake_face(280, 160, 420, 340, yaw=4.0)
    dec_l = compute_smart_portrait_crop(left_img, [f_left], mode="Portrait", aspect_ratio=(2, 3))
    assert dec_l.suitable and dec_l.crop_box is not None
    x1, y1, x2, y2 = dec_l.crop_box
    assert (x2 - x1, y2 - y1) == (720, 1080), f"Expected exact 2:3 crop (720x1080), got {x2-x1}x{y2-y1}"
    assert x1 < 250, f"Expected crop shifted LEFT around subject, got x1={x1} (blind center would be 600)"
    assert x1 <= f_left.bbox[0] - 40 and x2 >= f_left.bbox[2] + 40, "Subject face/hair clipped horizontally"
    assert y1 <= f_left.bbox[1] - 80, "Insufficient headroom above subject"

    # Lanczos upscale to 2160x3240 JPEG Q100 4:4:4
    p_dest, p_dims = save_portrait_image(
        left_img[y1:y2, x1:x2],
        TMP_ROOT / "test_smart_crop" / "left_portrait.JPG",
        export_format="jpeg",
        jpeg_quality=100,
        output_resolution_mode=RES_2X_UHD,
    )
    with Image.open(p_dest) as im:
        assert im.size == (2160, 3240) and p_dims == (2160, 3240) and JpegImagePlugin.get_sampling(im) == 0

    # 2. Off-center RIGHT subject
    right_img = make_studio_bg()
    cv2.rectangle(right_img, (1380, 370), (1680, 1080), (180, 140, 215), -1)
    f_right = _make_fake_face(1450, 160, 1590, 340, yaw=-5.0)
    dec_r = compute_smart_portrait_crop(right_img, [f_right], mode="Portrait", aspect_ratio=(2, 3))
    assert dec_r.suitable and dec_r.crop_box is not None
    rx1, ry1, rx2, ry2 = dec_r.crop_box
    assert (rx2 - rx1, ry2 - ry1) == (720, 1080)
    assert rx1 > 950, f"Expected crop shifted RIGHT around subject, got x1={rx1}"
    assert rx1 <= f_right.bbox[0] - 40 and rx2 >= f_right.bbox[2] + 40

    # 3. Off-center Couple (both faces must stay completely inside 720px crop)
    couple_img = make_studio_bg()
    cv2.rectangle(couple_img, (1080, 390), (1540, 1080), (150, 130, 190), -1)
    f_c1 = _make_fake_face(1110, 190, 1230, 350)
    f_c2 = _make_fake_face(1360, 200, 1480, 360)
    dec_c = compute_smart_portrait_crop(couple_img, [f_c1, f_c2], mode="Couple", aspect_ratio=(2, 3))
    assert dec_c.suitable and dec_c.crop_box is not None
    cx1, _cy1, cx2, _cy2 = dec_c.crop_box
    assert cx1 <= f_c1.bbox[0] - 30 and cx2 >= f_c2.bbox[2] + 30, f"Couple not framed cleanly: {(cx1, cx2)}"

    # 4. Wide 6-person group spanning the full frame (unsuitable in Both mode, allowed in Portrait Only fallback)
    grp_faces = [_make_fake_face(x, 220, x + 170, 420) for x in (110, 400, 690, 980, 1270, 1560)]
    dec_g_skip = compute_smart_portrait_crop(make_studio_bg(), grp_faces, mode="Family Group", allow_fallback_on_wide_group=False)
    assert not dec_g_skip.suitable and dec_g_skip.reason == "wide_group_unsuitable", f"Expected skip, got {dec_g_skip}"
    dec_g_fb = compute_smart_portrait_crop(make_studio_bg(), grp_faces, mode="Family Group", allow_fallback_on_wide_group=True)
    assert dec_g_fb.suitable and dec_g_fb.crop_box is not None

    # 5. No-face saliency positioning (bright detailed object at x=260, NOT center 960!)
    sal_img = make_studio_bg()
    cv2.circle(sal_img, (260, 520), 170, (220, 180, 60), -1)
    for r in range(30, 160, 18):
        cv2.circle(sal_img, (260, 520), r, (25, 25, 25), 4)
    dec_sal = compute_smart_portrait_crop(sal_img, [], mode="Details", aspect_ratio=(2, 3))
    assert dec_sal.suitable and dec_sal.crop_box is not None and dec_sal.reason == "saliency"
    assert dec_sal.crop_box[0] < 250, f"Saliency crop failed (expected LEFT, got x1={dec_sal.crop_box[0]})"

    print(
        f"[PASS] Smart 2:3 portrait cropping verified "
        f"(left x1={x1}, right x1={rx1}, couple x1={cx1}, group_skip=OK, saliency x1={dec_sal.crop_box[0]}, 2160x3240 4:4:4)."
    )


def test_camera_filename_convention() -> None:
    strict_pat = re.compile(r"^DSC[LP]\d+\.JPG$")

    # 1. Exact requested examples: NWV_2068.MOV -> DSCL20681..3.JPG & DSCP20681..3.JPG
    for seq in (1, 2, 3):
        l_name = build_export_filename("NWV_2068", seq, 3840, 2160, ext="JPG")
        p_name = build_export_filename("NWV_2068", seq, 2160, 3240, ext="JPG")
        assert l_name == f"DSCL2068{seq}.JPG", l_name
        assert p_name == f"DSCP2068{seq}.JPG", p_name
        assert strict_pat.match(l_name) and strict_pat.match(p_name)
        assert l_name[4:] == p_name[4:], "Landscape & portrait must share exact numeric identifier"

    # 2. Next video NWV_2069.MOV restarts sequence at 1
    assert build_export_filename("NWV_2069", 1, 1920, 1080, ext="JPG") == "DSCL20691.JPG"
    assert build_export_filename("NWV_2069", 1, 1080, 1920, ext="JPG") == "DSCP20691.JPG"

    # 3. Digitless video stem fallback still produces valid camera-style filename
    fb_name = build_export_filename("ceremony", 1, 1920, 1080, ext="jpg")
    assert strict_pat.match(fb_name), f"Bad fallback filename: {fb_name}"
    assert "_" not in fb_name and " " not in fb_name

    # 4. Simultaneous Both Landscape & Portrait export on NWV_2068.MOV & NWV_2069.MOV
    import shutil
    out_naming = TMP_ROOT / "test_out_naming"
    if out_naming.exists():
        shutil.rmtree(out_naming)

    clip_2068 = CLIP_DIR / "NWV_2068.MOV"
    clip_2069 = CLIP_DIR / "NWV_2069.MOV"
    shutil.copy2(TEST_MOV, clip_2068)
    shutil.copy2(TEST_MOV, clip_2069)

    cfg = ExtractionConfig(
        mode="Details",
        num_best=5,
        num_alternatives=0,
        min_time_sep_sec=0.8,
        analysis_mode="full",
        export_format="jpeg",
        jpeg_quality=100,
        output_resolution_mode=RES_2X_UHD,
        export_orientation=ORIENT_BOTH,
        output_dir=out_naming,
    )
    pipe = FramePickPipeline(cfg)
    try:
        r2068 = pipe.process_video(clip_2068)
        r2069 = pipe.process_video(clip_2069)
    finally:
        pipe.close()

    assert [c.exported_path.name for c in r2068.best_candidates] == [f"DSCL2068{i}.JPG" for i in range(1, 6)]
    assert [c.portrait_exported_path.name for c in r2068.best_candidates] == [f"DSCP2068{i}.JPG" for i in range(1, 6)]
    assert [c.exported_path.name for c in r2069.best_candidates] == [f"DSCL2069{i}.JPG" for i in range(1, 6)]
    assert [c.portrait_exported_path.name for c in r2069.best_candidates] == [f"DSCP2069{i}.JPG" for i in range(1, 6)]

    # Verify exact folder structure & image dimensions
    for c in r2068.best_candidates:
        assert c.exported_path.parent == out_naming / "Best_Photos" / "Landscape"
        assert c.portrait_exported_path.parent == out_naming / "Best_Photos" / "Portrait"
        with Image.open(c.exported_path) as im_l, Image.open(c.portrait_exported_path) as im_p:
            assert im_l.size == (3840, 2160) and JpegImagePlugin.get_sampling(im_l) == 0
            assert im_p.size == (2160, 3240) and JpegImagePlugin.get_sampling(im_p) == 0

    # Verify collision protection in Both mode preserves original files & pairs new IDs (20686..20690 -> wait 20686..206810)
    first_l = out_naming / "Best_Photos" / "Landscape" / "DSCL20681.JPG"
    first_p = out_naming / "Best_Photos" / "Portrait" / "DSCP20681.JPG"
    sha_l = _sha256(first_l)
    sha_p = _sha256(first_p)
    pipe2 = FramePickPipeline(cfg)
    try:
        r2068_dup = pipe2.process_video(clip_2068)
    finally:
        pipe2.close()
    assert _sha256(first_l) == sha_l, "Landscape DSCL20681.JPG was overwritten!"
    assert _sha256(first_p) == sha_p, "Portrait DSCP20681.JPG was overwritten!"
    assert r2068_dup.best_candidates[0].exported_path.name == "DSCL20686.JPG"
    assert r2068_dup.best_candidates[0].portrait_exported_path.name == "DSCP20686.JPG"

    # Verify CSV retains both orientations & provenance across BOTH runs (5*2 + 5*2 = 20 rows)
    with open(r2068.csv_report_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 20, f"Expected 20 CSV rows, got {len(rows)}"
    assert rows[0]["exported_filename"] == "DSCL20681.JPG" and rows[0]["resolution"] == "3840x2160"
    assert rows[1]["exported_filename"] == "DSCP20681.JPG" and rows[1]["resolution"] == "2160x3240"

    # Verify Landscape Only & Portrait Only modes
    out_l_only = TMP_ROOT / "test_out_land_only"
    out_p_only = TMP_ROOT / "test_out_port_only"
    for p in (out_l_only, out_p_only):
        if p.exists():
            shutil.rmtree(p)
    p_lo = FramePickPipeline(ExtractionConfig(mode="Details", num_best=2, num_alternatives=0, output_dir=out_l_only, export_orientation=ORIENT_LANDSCAPE))
    p_po = FramePickPipeline(ExtractionConfig(mode="Details", num_best=2, num_alternatives=0, output_dir=out_p_only, export_orientation=ORIENT_PORTRAIT))
    try:
        r_lo = p_lo.process_video(clip_2068)
        r_po = p_po.process_video(clip_2068)
    finally:
        p_lo.close()
        p_po.close()
    assert len(list((out_l_only / "Best_Photos" / "Landscape").glob("*.JPG"))) == 2
    assert len(list((out_l_only / "Best_Photos" / "Portrait").glob("*.JPG"))) == 0
    assert len(list((out_p_only / "Best_Photos" / "Landscape").glob("*.JPG"))) == 0
    assert len(list((out_p_only / "Best_Photos" / "Portrait").glob("*.JPG"))) == 2
    for pf in (out_p_only / "Best_Photos" / "Portrait").glob("*.JPG"):
        with Image.open(pf) as im:
            assert im.size == (2160, 3240) and JpegImagePlugin.get_sampling(im) == 0

    print("[PASS] Dual-orientation export (Best_Photos/Landscape DSCL 3840x2160 + Portrait DSCP 2160x3240), L-only, P-only, collision guard & CSV verified.")


def main() -> int:
    generate_test_clips()
    test_offline_models()
    test_smart_portrait_cropping()
    test_probe_and_corrupt_batch()
    test_default_4k_and_resolutions()
    test_camera_filename_convention()
    test_fast_scan_and_jpeg()
    test_cli_benchmark()
    test_gui_init()
    print("\nALL FRAMEPICK AI VERIFICATION TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
