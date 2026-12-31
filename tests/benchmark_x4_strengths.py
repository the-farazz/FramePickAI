#!/usr/bin/env python3
"""Benchmark DSCP20693 with RealESRGAN_x4plus at 35%, 50%, and 65% AI blend strength.

Generates three separate side-by-side comparison PNGs (Original Lanczos | 35% | 50% | 65%):
  1. Complete face including eyes at 100% native-pixel zoom
  2. Jewellery and embroidery at 100% native-pixel zoom
  3. Entire full-length photograph

Preserves original facial identity and colors (95% LAB chroma lock, no GFPGAN/CodeFormer,
no sharpening halos). Does not overwrite any previous outputs or process other photos.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from framepick.config import DEFAULT_OUTPUT_DIR
from framepick.enhancer.engine import (
    MODE_FULL_LENGTH_PORTRAIT,
    MODE_SPECS,
    EnhancementConfig,
    PhotoEnhancerEngine,
    _apply_mild_pre_denoise,
    _blend_preserving_color,
    _prepare_working_input,
    determine_target_dimensions,
)
from framepick.enhancer.provenance import ProvenanceIndex, read_image_unicode, reconstruct_native_source
from framepick.face_analyzer import FaceAnalyzer


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _detect_face_box(bgr: np.ndarray) -> tuple[int, int, int, int]:
    h, w = bgr.shape[:2]
    analyzer = FaceAnalyzer(max_faces=10)
    try:
        faces = analyzer.analyze_frame(bgr, mode="Portrait", preview_max_width=960)
        if faces:
            fg = [f for f in faces if f.is_foreground] or faces
            primary = max(fg, key=lambda f: f.area_ratio)
            return primary.bbox
    finally:
        analyzer.close()
    return (int(w * 0.38), int(h * 0.22), int(w * 0.62), int(h * 0.38))


def _make_4panel_strip(
    panels_bgr: list[tuple[str, np.ndarray]],
    dest_path: Path,
    crop_box: tuple[int, int, int, int] | None = None,
    panel_resize: tuple[int, int] | None = None,
) -> Path:
    prepared: list[tuple[str, np.ndarray]] = []
    for title, bgr in panels_bgr:
        if crop_box is not None:
            x1, y1, x2, y2 = crop_box
            view = bgr[y1:y2, x1:x2]
        else:
            view = bgr
        rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
        if panel_resize is not None:
            pw, ph = panel_resize
            rgb = np.array(Image.fromarray(rgb).resize((pw, ph), resample=Image.Resampling.LANCZOS))
        prepared.append((title, rgb))

    ph, pw = prepared[0][1].shape[:2]
    header_h = 44
    gap = 6
    canvas_w = pw * len(prepared) + gap * (len(prepared) - 1)
    canvas_h = header_h + ph
    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 19, 24))
    draw = ImageDraw.Draw(canvas)

    for idx, (title, rgb) in enumerate(prepared):
        ox = idx * (pw + gap)
        draw.rectangle([ox, 0, ox + pw, header_h], fill=(23, 29, 37))
        draw.text((ox + 12, 14), title, fill=(230, 237, 243))
        canvas.paste(Image.fromarray(rgb), (ox, header_h))

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(dest_path), format="PNG")
    return dest_path


def main() -> int:
    photo_path = DEFAULT_OUTPUT_DIR / "Best_Photos" / "Portrait" / "DSCP20693.JPG"
    if not photo_path.is_file():
        raise FileNotFoundError(f"Benchmark photo not found: {photo_path}")

    orig_sha = _sha256(photo_path)
    orig_bgr = read_image_unicode(photo_path)
    oh, ow = orig_bgr.shape[:2]

    prov_idx = ProvenanceIndex([DEFAULT_OUTPUT_DIR])
    t0 = time.perf_counter()
    recon = reconstruct_native_source(photo_path, orig_bgr, prov_idx)
    target_w, target_h = determine_target_dimensions(photo_path, ow, oh, recon.orientation)

    # Original Lanczos reference (exact exported DSCP20693 aligned to 2160x3240)
    orig_lanczos_bgr = (
        cv2.resize(orig_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        if (ow, oh) != (target_w, target_h)
        else orig_bgr.copy()
    )
    # Clean uncompressed baseline from native reconstructed crop for conservative blending
    base_bgr = (
        cv2.resize(recon.bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        if recon.used_source_video
        else orig_lanczos_bgr
    )

    spec = MODE_SPECS[MODE_FULL_LENGTH_PORTRAIT]
    work_bgr = _prepare_working_input(
        recon.bgr,
        target_w=target_w,
        target_h=target_h,
        model_scale=4,
        used_source_video=recon.used_source_video,
    )
    work_bgr = _apply_mild_pre_denoise(
        work_bgr,
        kind=str(spec["pre_denoise"]),
        from_jpeg=(not recon.used_source_video),
    )
    wh, ww = work_bgr.shape[:2]

    cfg = EnhancementConfig(
        mode=MODE_FULL_LENGTH_PORTRAIT,
        strength_percent=35,
        output_dir=DEFAULT_OUTPUT_DIR,
    )
    eng = PhotoEnhancerEngine(cfg)
    try:
        with tempfile.TemporaryDirectory(prefix="framepick_x4cmp_") as td:
            in_png = Path(td) / "in.png"
            out_png = Path(td) / "out.png"
            ok, buf = cv2.imencode(".png", work_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            assert ok
            in_png.write_bytes(buf.tobytes())
            meta = eng._bridge.run_tiled_inference(
                input_png=in_png,
                output_png=out_png,
                model_key="RealESRGAN_x4plus",
                tile_size=cfg.tile_size,
                tile_overlap=cfg.tile_overlap,
            )
            ai_bgr = read_image_unicode(out_png)
    finally:
        eng.close()

    chroma_lock = float(spec["chroma_lock"])  # 0.95 — strictly preserves original skin tones & colors
    img_35 = _blend_preserving_color(base_bgr, ai_bgr, blend_alpha=0.35, chroma_lock=chroma_lock)
    img_50 = _blend_preserving_color(base_bgr, ai_bgr, blend_alpha=0.50, chroma_lock=chroma_lock)
    img_65 = _blend_preserving_color(base_bgr, ai_bgr, blend_alpha=0.65, chroma_lock=chroma_lock)
    total_elapsed = time.perf_counter() - t0

    # Detect exact face box on target 2160x3240 image so complete face + BOTH eyes are centered cleanly
    fx1, fy1, fx2, fy2 = _detect_face_box(orig_lanczos_bgr)
    fcx = (fx1 + fx2) // 2
    fcy = (fy1 + fy2) // 2
    fh = max(120, fy2 - fy1)

    # 1. Complete face including both eyes, forehead/tikka, and chin at 100% zoom (600x660 native pixels)
    face_w, face_h = 600, 660
    face_x1 = max(0, min(target_w - face_w, fcx - face_w // 2))
    face_y1 = max(0, min(target_h - face_h, fcy - int(face_h * 0.48)))
    face_crop = (face_x1, face_y1, face_x1 + face_w, face_y1 + face_h)

    # 2. Jewellery and embroidery (neckline, dupatta gold work, mehndi hand & bangles) at 100% zoom (620x700)
    jew_w, jew_h = 620, 700
    jew_x1 = max(0, min(target_w - jew_w, fcx - int(jew_w * 0.62)))
    jew_y1 = max(0, min(target_h - jew_h, fy2 + int(fh * 0.12)))
    jew_crop = (jew_x1, jew_y1, jew_x1 + jew_w, jew_y1 + jew_h)

    out_dir = DEFAULT_OUTPUT_DIR / "Enhanced" / "Benchmarks" / "DSCP20693_x4plus_strengths"
    panels = [
        ("1. Original Lanczos", orig_lanczos_bgr),
        ("2. AI Strength 35% (x4plus)", img_35),
        ("3. AI Strength 50% (x4plus)", img_50),
        ("4. AI Strength 65% (x4plus)", img_65),
    ]

    p_face = _make_4panel_strip(panels, out_dir / "DSCP20693_face_eyes_100pct.png", crop_box=face_crop)
    p_jew = _make_4panel_strip(panels, out_dir / "DSCP20693_jewellery_embroidery_100pct.png", crop_box=jew_crop)
    p_full = _make_4panel_strip(panels, out_dir / "DSCP20693_full_length_comparison.png", panel_resize=(540, 810))

    assert _sha256(photo_path) == orig_sha, "Original photograph was modified!"

    report = {
        "photo": str(photo_path),
        "model": "RealESRGAN_x4plus",
        "acceleration": meta.get("acceleration"),
        "used_source_video": recon.used_source_video,
        "source_note": recon.note,
        "working_dimensions": [ww, wh],
        "output_dimensions": [target_w, target_h],
        "tiles_processed": meta.get("tiles_processed"),
        "inference_sec": meta.get("inference_sec"),
        "total_elapsed_sec": round(total_elapsed, 3),
        "peak_memory_mb": meta.get("peak_memory_mb"),
        "chroma_lock": chroma_lock,
        "face_box_detected": [fx1, fy1, fx2, fy2],
        "face_crop_100pct": list(face_crop),
        "jewellery_crop_100pct": list(jew_crop),
        "outputs": {
            "face_100pct": str(p_face),
            "jewellery_100pct": str(p_jew),
            "full_length": str(p_full),
        },
        "original_sha256_preserved": True,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
