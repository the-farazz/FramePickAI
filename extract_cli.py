#!/usr/bin/env python3
"""Command-line automated frame extractor for FramePick AI.

Example:
  python extract_cli.py --input "D:/Wedding_Clips/NWV_2079.MOV" --output "e:/Me/norai/Output" --mode Portrait --count 5 --benchmark
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from PIL import Image, JpegImagePlugin

from framepick.config import (
    DEFAULT_OUTPUT_DIR,
    MODE_AUTO,
    ORIENT_BOTH,
    ORIENT_LANDSCAPE,
    ORIENT_PORTRAIT,
    PHOTOGRAPHY_MODES,
    RES_2X_UHD,
    RES_CUSTOM,
    RES_ORIGINAL,
    ExtractionConfig,
    compute_portrait_target_dimensions,
    compute_target_dimensions,
)
from framepick.models_data import ProgressUpdate
from framepick.pipeline import FramePickPipeline, discover_videos
from framepick.video_io import probe_video, redecode_exact_frames


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_roi(raw: Optional[str]) -> Optional[tuple[float, float, float, float]]:
    if not raw:
        return None
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi must have 4 comma-separated floats: x1,y1,x2,y2 (normalized 0..1)")
    x1, y1, x2, y2 = parts
    return (
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
        max(0.0, min(1.0, x2)),
        max(0.0, min(1.0, y2)),
    )


def _print_progress(u: ProgressUpdate) -> None:
    if u.stage in ("probing", "scoring", "exporting", "done", "error", "cancelled"):
        print(f"[{u.stage.upper():9s}] {u.message}")
    elif u.stage in ("analyzing", "refining"):
        eta_txt = f"ETA {u.eta_sec:.1f}s" if u.eta_sec is not None else "ETA --"
        print(
            f"\r[{u.stage.upper():9s}] {u.overall_fraction*100:5.1f}% | "
            f"{u.processing_fps:5.1f} FPS | {eta_txt} | {u.message}        ",
            end="",
            flush=True,
        )
        if u.frame_in_video and u.total_frames_in_video and u.frame_in_video >= u.total_frames_in_video:
            print()


def _parse_resolution_mode(raw: str) -> str:
    val = (raw or "").strip().lower()
    if val in ("original", "orig", "source", "original resolution"):
        return RES_ORIGINAL
    if val in ("2x", "4k", "uhd", "2x upscale", "2x upscale (full hd to 4k uhd)"):
        return RES_2X_UHD
    if val in ("custom", "custom resolution"):
        return RES_CUSTOM
    raise ValueError(
        f"Invalid --resolution value '{raw}'. Use 'original', '2x' (4K UHD), or 'custom'."
    )


def _parse_orientation_mode(raw: str) -> str:
    val = (raw or "").strip().lower()
    if val in ("landscape", "landscape only", "l"):
        return ORIENT_LANDSCAPE
    if val in ("portrait", "portrait only", "p"):
        return ORIENT_PORTRAIT
    if val in ("both", "both landscape & portrait", "landscape & portrait", "b"):
        return ORIENT_BOTH
    raise ValueError(
        f"Invalid --orientation value '{raw}'. Use 'landscape', 'portrait', or 'both'."
    )


def _read_image_unicode(path: Path) -> np.ndarray:
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read exported image: {path}")
    return img


def main() -> int:
    parser = argparse.ArgumentParser(description="FramePick AI — Automated offline video frame extractor")
    parser.add_argument("--input", "-i", required=True, help="Input video file or folder")
    parser.add_argument("--output", "-o", default=str(DEFAULT_OUTPUT_DIR), help="Output directory")
    parser.add_argument("--mode", "-m", default=MODE_AUTO, choices=PHOTOGRAPHY_MODES, help="Photography scoring mode")
    parser.add_argument("--count", "-c", type=int, default=5, help="Number of best photos per video")
    parser.add_argument("--alternatives", "-a", type=int, default=3, help="Number of alternative frames per video")
    parser.add_argument("--min-sep", type=float, default=1.5, help="Minimum time separation in seconds")
    parser.add_argument("--speed", choices=("full", "fast"), default="full", help="full (every frame) or fast scan")
    parser.add_argument("--format", choices=("jpeg", "png"), default="jpeg", help="Export image format (default: jpeg)")
    parser.add_argument("--jpeg-quality", type=int, default=100, help="JPEG quality 98-100 (default: 100, 4:4:4 chroma)")
    parser.add_argument(
        "--resolution",
        default=RES_2X_UHD,
        help="Output resolution mode: 'Original Resolution' (original), '2x Upscale (Full HD to 4K UHD)' (2x/4k), or 'Custom Resolution' (custom)",
    )
    parser.add_argument(
        "--orientation",
        default=ORIENT_BOTH,
        help="Export orientation: 'Landscape Only' (landscape), 'Portrait Only' (portrait), or 'Both Landscape & Portrait' (both, default)",
    )
    parser.add_argument("--custom-width", type=int, default=3840, help="Target max width for Custom Resolution")
    parser.add_argument("--custom-height", type=int, default=2160, help="Target max height for Custom Resolution")
    parser.add_argument("--subtle-sharpen", action="store_true", help="Apply optional subtle optical sharpening before encoding")
    parser.add_argument("--roi", default=None, help="Manual normalized ROI x1,y1,x2,y2 (e.g. 0.2,0.1,0.8,0.9)")
    parser.add_argument("--benchmark", action="store_true", help="Verify exactness, integrity, RAM, and 8GB ETA")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    videos = discover_videos([args.input])
    if not videos:
        print(f"No supported video files found at: {args.input}", file=sys.stderr)
        return 1

    res_mode = _parse_resolution_mode(args.resolution)
    orient_mode = _parse_orientation_mode(args.orientation)
    print(f"FramePick AI CLI — Found {len(videos)} video(s).")
    print(f"Output : {args.output}")
    print(
        f"Mode   : {args.mode} | Analysis: {args.speed} | Export: {args.format.upper()}"
        + (f" Q{max(98, min(100, args.jpeg_quality))} 4:4:4" if args.format == "jpeg" else "")
        + f" | Resolution: {res_mode} | Orientation: {orient_mode}"
        + (" | Subtle Sharpen: ON" if args.subtle_sharpen else "")
    )

    source_before: dict[Path, tuple[str, int, float]] = {}
    if args.benchmark:
        for vp in videos:
            st = vp.stat()
            source_before[vp] = (_sha256_file(vp), st.st_size, st.st_mtime)
        tracemalloc.start()

    config = ExtractionConfig(
        mode=args.mode,
        num_best=max(1, args.count),
        num_alternatives=max(0, args.alternatives),
        min_time_sep_sec=max(0.0, args.min_sep),
        analysis_mode=args.speed,
        export_format=args.format,
        jpeg_quality=max(98, min(100, args.jpeg_quality)),
        jpeg_subsampling=0,
        output_resolution_mode=res_mode,
        export_orientation=orient_mode,
        custom_width=max(1, int(args.custom_width)),
        custom_height=max(1, int(args.custom_height)),
        subtle_sharpen=bool(args.subtle_sharpen),
        manual_roi=_parse_roi(args.roi),
        output_dir=Path(args.output),
    )

    t0 = time.perf_counter()
    pipeline = FramePickPipeline(config=config, progress_callback=_print_progress)
    try:
        results = pipeline.process_batch(videos)
    finally:
        pipeline.close()
    total_elapsed = time.perf_counter() - t0
    print()

    ok_count = 0
    for res in results:
        if not res.ok:
            print(f"[FAILED] {res.video_path.name}: {res.error}")
            continue
        ok_count += 1
        meta = res.metadata
        print(
            f"[OK] {res.video_path.name} ({meta.resolution_str}, {meta.fps:.2f} FPS, "
            f"{meta.duration_sec:.2f}s, {res.frames_analyzed} frames analyzed in {res.elapsed_sec:.2f}s "
            f"@ {res.processing_fps:.1f} FPS)"
        )
        for c in res.best_candidates:
            m = c.metrics
            out_names = []
            if c.exported_path and c.exported_path != c.portrait_exported_path:
                out_names.append(f"L:{c.exported_path.name} ({c.resolution})")
            if c.portrait_exported_path:
                out_names.append(f"P:{c.portrait_exported_path.name} ({c.portrait_resolution})")
            elif c.portrait_skipped_reason:
                out_names.append(f"P:skipped({c.portrait_skipped_reason})")
            print(
                f"   BEST #{c.rank_in_video}: Frame {m.frame_index:04d} @ {m.timestamp_sec:06.3f}s | "
                f"Score {m.total_score:5.1f} | SharpRank #{m.sharpness_rank} | "
                f"Faces {m.foreground_faces}/{m.total_faces} | Eyes: {m.eyes_summary} | "
                f"-> {', '.join(out_names) if out_names else 'MISSING'}"
            )
        if res.html_report_path:
            print(f"   Contact Sheet: {res.html_report_path}")
        if res.csv_report_path:
            print(f"   CSV Report   : {res.csv_report_path}")

    if args.benchmark:
        curr_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print("\n=== BENCHMARK & INTEGRITY VERIFICATION ===")
        all_verified = True

        # 1. Verify source files unchanged
        for vp, (sha_b, size_b, mtime_b) in source_before.items():
            st = vp.stat()
            sha_a = _sha256_file(vp)
            unchanged = (sha_a == sha_b and st.st_size == size_b and st.st_mtime == mtime_b)
            print(f"Source unchanged [{vp.name}]: {'PASS' if unchanged else 'FAIL'}")
            if not unchanged:
                all_verified = False

        # 2. Verify exported resolution & exact frame match (for PNG)
        total_frames_all = 0
        for res in results:
            if not res.ok or not res.metadata:
                continue
            total_frames_all += res.frames_analyzed
            meta = res.metadata
            exp_w, exp_h = compute_target_dimensions(
                meta.width,
                meta.height,
                config.output_resolution_mode,
                config.custom_width,
                config.custom_height,
            )
            targets = [(c.metrics.frame_index, c.metrics.pts) for c in res.best_candidates]
            decoded = redecode_exact_frames(res.video_path, targets)
            for c in res.best_candidates:
                checks: list[tuple[str, Path, int, int]] = []
                if c.exported_path and c.exported_path != c.portrait_exported_path:
                    checks.append(("L", c.exported_path, exp_w, exp_h))
                if c.portrait_exported_path:
                    if c.portrait_crop_box:
                        cw = c.portrait_crop_box[2] - c.portrait_crop_box[0]
                        ch = c.portrait_crop_box[3] - c.portrait_crop_box[1]
                    else:
                        cw, ch = 720, 1080
                    pew, peh = compute_portrait_target_dimensions(
                        cw, ch, config.output_resolution_mode, config.custom_width, config.custom_height
                    )
                    checks.append(("P", c.portrait_exported_path, pew, peh))
                if not checks:
                    print(f"Export missing [{c.video_stem} frame {c.metrics.frame_index}]: FAIL")
                    all_verified = False
                    continue
                for orient_tag, epath, tw, th in checks:
                    if not epath.is_file():
                        print(f"Export missing [{epath}]: FAIL")
                        all_verified = False
                        continue
                    img = _read_image_unicode(epath)
                    res_ok = (img.shape[1] == tw and img.shape[0] == th)
                    if (
                        orient_tag == "L"
                        and args.format == "png"
                        and config.output_resolution_mode == RES_ORIGINAL
                        and not config.subtle_sharpen
                    ):
                        ref = decoded.get(c.metrics.frame_index)
                        exact_ok = ref is not None and np.array_equal(img, ref)
                        print(
                            f"Export check [{orient_tag}:{epath.name}]: "
                            f"res={'PASS' if res_ok else 'FAIL'} ({img.shape[1]}x{img.shape[0]}), "
                            f"bit-exact={'PASS' if exact_ok else 'FAIL'}"
                        )
                        if not (res_ok and exact_ok):
                            all_verified = False
                    elif args.format == "jpeg":
                        with Image.open(epath) as pim:
                            sampling = JpegImagePlugin.get_sampling(pim)
                        chroma_ok = (sampling == 0)
                        print(
                            f"Export check [{orient_tag}:{epath.name}]: "
                            f"res={'PASS' if res_ok else 'FAIL'} ({img.shape[1]}x{img.shape[0]}, expected {tw}x{th}), "
                            f"chroma_444={'PASS' if chroma_ok else 'FAIL'} (sampling={sampling})"
                        )
                        if not (res_ok and chroma_ok):
                            all_verified = False
                    else:
                        print(
                            f"Export check [{orient_tag}:{epath.name}]: "
                            f"res={'PASS' if res_ok else 'FAIL'} ({img.shape[1]}x{img.shape[0]}, expected {tw}x{th})"
                        )
                        if not res_ok:
                            all_verified = False

        measured_fps = total_frames_all / max(1e-3, total_elapsed)
        # 8 GB of 29 Mbps footage @ 25 FPS:
        total_bytes_8gb = 8.0 * (1024 ** 3)
        duration_8gb_sec = (total_bytes_8gb * 8.0) / 29_000_000.0
        frames_8gb = duration_8gb_sec * 25.0
        est_8gb_sec = frames_8gb / max(0.01, measured_fps)

        print(f"Measured throughput : {measured_fps:.2f} FPS ({total_frames_all} frames in {total_elapsed:.2f}s)")
        print(f"Python traced peak  : {peak_mem / (1024*1024):.1f} MB (current {curr_mem / (1024*1024):.1f} MB)")
        print(
            f"Est. 8 GB @ 29 Mbps : ~{duration_8gb_sec/60:.1f} min footage "
            f"(~{frames_8gb:,.0f} frames @ 25 FPS) -> ~{est_8gb_sec/60:.1f} min processing"
        )
        print(f"Verification result : {'PASS' if all_verified else 'FAIL'}")
        if not all_verified:
            return 2

    return 0 if ok_count > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
