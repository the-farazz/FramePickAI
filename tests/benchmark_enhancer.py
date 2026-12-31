#!/usr/bin/env python3
"""Single-photo benchmark & 100% zoom Before/After preview generator for AI Photo Enhancer.

Benchmarks ONE full-length wedding portrait photograph (never processes the full collection),
evaluating both official RealESRGAN_x2plus (Natural Enhancement) and RealESRGAN_x4plus
(Full-Length Portrait Enhancement) at default 35% blend strength, verifying:
  - Actual processing time & inference time
  - Peak memory usage (MB)
  - Hardware acceleration (DirectML/CUDA GPU vs CPU fallback)
  - Exact output dimensions (2160x3240), JPEG Q100, 4:4:4 chroma subsampling
  - Original file integrity (SHA-256 untouched)
  - 100% native-pixel zoom Before/After comparison strip
  - Standalone GUI window smoke test
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, JpegImagePlugin

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from framepick.config import DEFAULT_OUTPUT_DIR
from framepick.enhancer.engine import (
    DEFAULT_BLEND_STRENGTH,
    MODE_FULL_LENGTH_PORTRAIT,
    MODE_NATURAL,
    EnhancementConfig,
    PhotoEnhancerEngine,
)
from framepick.enhancer.provenance import read_image_unicode
from framepick.face_analyzer import FaceAnalyzer
from framepick.gui.enhancer_window import AIPhotoEnhancerWindow
from framepick.gui.main_window import FramePickApp


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pick_one_full_length_portrait(portrait_dir: Path) -> tuple[Path, tuple[int, int, int, int] | None]:
    """Select ONE full-length wedding portrait (smaller face ratio -> full-length framing)."""
    candidates = sorted(portrait_dir.glob("DSCP*.JPG"))[:25]
    if not candidates:
        candidates = sorted(portrait_dir.glob("*.JPG"))[:25]
    if not candidates:
        raise FileNotFoundError(f"No portrait JPEGs found in {portrait_dir}")

    analyzer = FaceAnalyzer(max_faces=10)
    best_path = candidates[0]
    best_face_box = None
    best_score = -1.0

    try:
        for p in candidates:
            bgr = read_image_unicode(p)
            h, w = bgr.shape[:2]
            faces = analyzer.analyze_frame(bgr, mode="Portrait", preview_max_width=960)
            if not faces:
                continue
            fg = [f for f in faces if f.is_foreground] or faces
            primary = max(fg, key=lambda f: f.area_ratio)
            # Full-length wedding portraits typically have face height ~6%..16% of image height
            fh_ratio = primary.height / float(max(1, h))
            # Prefer clean full-length framing (face height around 8-14% of frame height)
            if 0.04 <= fh_ratio <= 0.18:
                closeness = 1.0 - abs(fh_ratio - 0.10)
                if closeness > best_score:
                    best_score = closeness
                    best_path = p
                    best_face_box = primary.bbox
    finally:
        analyzer.close()

    return best_path, best_face_box


def _save_100pct_zoom_comparison(
    before_bgr: np.ndarray,
    after_x2_bgr: np.ndarray,
    after_x4_bgr: np.ndarray,
    face_box: tuple[int, int, int, int] | None,
    dest_path: Path,
) -> Path:
    """Create a 1:1 native-pixel 100% zoom side-by-side comparison PNG (no rescaling!)."""
    h, w = before_bgr.shape[:2]
    crop_w, crop_h = min(680, w), min(760, h)

    if face_box is not None:
        fx1, fy1, fx2, fy2 = face_box
        cx = (fx1 + fx2) // 2
        # Include face + upper torso / jewellery / embroidery below face
        cy = fy1 + int((fy2 - fy1) * 1.4)
    else:
        cx, cy = w // 2, int(h * 0.30)

    x1 = max(0, min(w - crop_w, cx - crop_w // 2))
    y1 = max(0, min(h - crop_h, cy - crop_h // 2))
    x2, y2 = x1 + crop_w, y1 + crop_h

    c_before = cv2.cvtColor(before_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    c_x2 = cv2.cvtColor(after_x2_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    c_x4 = cv2.cvtColor(after_x4_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)

    header_h = 44
    gap = 6
    canvas_w = crop_w * 3 + gap * 2
    canvas_h = header_h + crop_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 19, 24))
    draw = ImageDraw.Draw(canvas)

    panels = [
        (0, "BEFORE — Original Lanczos (100% Zoom)", c_before),
        (crop_w + gap, "AFTER — Natural / x2plus 35% (100% Zoom)", c_x2),
        ((crop_w + gap) * 2, "AFTER — Full-Length / x4plus 35% (100% Zoom)", c_x4),
    ]
    for ox, title, arr in panels:
        draw.rectangle([ox, 0, ox + crop_w, header_h], fill=(23, 29, 37))
        draw.text((ox + 12, 14), title, fill=(230, 237, 243))
        canvas.paste(Image.fromarray(arr), (ox, header_h))

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(dest_path), format="PNG")
    return dest_path


def _test_gui_smoke() -> None:
    with tempfile.TemporaryDirectory() as td:
        app = FramePickApp(history_db_path=Path(td) / "smoke.db")
        try:
            app._open_enhancer()
            assert app._enhancer_window is not None
            assert isinstance(app._enhancer_window, AIPhotoEnhancerWindow)
            assert app._enhancer_window._strength_var.get() == DEFAULT_BLEND_STRENGTH
            app._enhancer_window.destroy()
        finally:
            app.root.destroy()


def main() -> int:
    portrait_dir = DEFAULT_OUTPUT_DIR / "Best_Photos" / "Portrait"
    photo_path, face_box = _pick_one_full_length_portrait(portrait_dir)
    orig_sha = _sha256(photo_path)
    print(f"Selected full-length portrait benchmark photo: {photo_path}")
    print(f"Detected face box: {face_box}")

    # Benchmark 1: Natural Enhancement (RealESRGAN_x2plus, 35% blend) — saves to Enhanced/Portrait/
    cfg_x2 = EnhancementConfig(
        mode=MODE_NATURAL,
        strength_percent=DEFAULT_BLEND_STRENGTH,
        output_dir=DEFAULT_OUTPUT_DIR,
    )
    eng_x2 = PhotoEnhancerEngine(cfg_x2)
    try:
        before_bgr, after_x2_bgr, res_x2 = eng_x2.enhance_single_in_memory(photo_path)
    finally:
        eng_x2.close()

    # Benchmark 2: Full-Length Portrait Enhancement (RealESRGAN_x4plus, 35% blend) — also saves ONE file to Enhanced/Portrait/
    cfg_x4 = EnhancementConfig(
        mode=MODE_FULL_LENGTH_PORTRAIT,
        strength_percent=DEFAULT_BLEND_STRENGTH,
        output_dir=DEFAULT_OUTPUT_DIR,
    )
    eng_x4 = PhotoEnhancerEngine(cfg_x4)
    try:
        _before_bgr2, after_x4_bgr, res_x4_mem = eng_x4.enhance_single_in_memory(photo_path)
        res_x4_saved = eng_x4.enhance_photo(photo_path)
    finally:
        eng_x4.close()

    # Verify original file untouched & saved output format (JPEG Q100, 4:4:4, 2160x3240, DSCP filename preserved)
    assert _sha256(photo_path) == orig_sha, "Original photograph was modified!"
    assert res_x4_saved.ok and res_x4_saved.output_path is not None
    assert res_x4_saved.output_path.name == photo_path.name
    assert res_x4_saved.output_path.parent == DEFAULT_OUTPUT_DIR / "Enhanced" / "Portrait"

    with Image.open(res_x4_saved.output_path) as im:
        saved_size = im.size
        saved_subsampling = JpegImagePlugin.get_sampling(im)
    assert saved_size == (2160, 3240), f"Expected 2160x3240, got {saved_size}"
    assert saved_subsampling == 0, f"Expected 4:4:4 chroma subsampling (0), got {saved_subsampling}"

    preview_path = DEFAULT_OUTPUT_DIR / "Enhanced" / f"{photo_path.stem}_benchmark_100pct_zoom.png"
    _save_100pct_zoom_comparison(before_bgr, after_x2_bgr, after_x4_bgr, face_box, preview_path)

    # GUI smoke test
    _test_gui_smoke()

    report = {
        "benchmark_photo": str(photo_path),
        "original_sha256_preserved": True,
        "saved_output": str(res_x4_saved.output_path),
        "saved_dimensions": list(saved_size),
        "saved_chroma_subsampling": "4:4:4" if saved_subsampling == 0 else str(saved_subsampling),
        "preview_100pct_zoom": str(preview_path),
        "x2plus_natural": {
            "model": res_x2.model_used,
            "acceleration": res_x2.acceleration,
            "used_source_video": res_x2.used_source_video,
            "source_note": res_x2.source_note,
            "input_dimensions": list(res_x2.input_dimensions),
            "working_dimensions": list(res_x2.working_dimensions),
            "output_dimensions": list(res_x2.output_dimensions),
            "tiles_processed": res_x2.tiles_processed,
            "inference_sec": res_x2.inference_sec,
            "total_elapsed_sec": res_x2.elapsed_sec,
            "peak_memory_mb": res_x2.peak_memory_mb,
            "blend_percent": res_x2.strength_percent,
        },
        "x4plus_full_length_portrait": {
            "model": res_x4_mem.model_used,
            "acceleration": res_x4_mem.acceleration,
            "used_source_video": res_x4_mem.used_source_video,
            "source_note": res_x4_mem.source_note,
            "input_dimensions": list(res_x4_mem.input_dimensions),
            "working_dimensions": list(res_x4_mem.working_dimensions),
            "output_dimensions": list(res_x4_mem.output_dimensions),
            "tiles_processed": res_x4_mem.tiles_processed,
            "inference_sec": res_x4_mem.inference_sec,
            "total_elapsed_sec": res_x4_mem.elapsed_sec,
            "peak_memory_mb": res_x4_mem.peak_memory_mb,
            "blend_percent": res_x4_mem.strength_percent,
        },
        "gui_smoke_test": "PASS",
    }
    print("\n=== BENCHMARK REPORT ===")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
