"""Automatic high-quality JPEG (4:4:4) / lossless PNG export, CSV reports, and offline HTML contact sheets.

Supports optional post-selection Lanczos upscaling and subtle optical unsharp masking
before final encoding. Never modifies source videos. Never performs generative facial
reconstruction, skin smoothing, or artificial detail synthesis.
"""

from __future__ import annotations

import csv
import errno
import html
import logging
import os
import re
import uuid
import zlib
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageFilter

from framepick.config import (
    ORIENT_BOTH,
    ORIENT_LANDSCAPE,
    ORIENT_PORTRAIT,
    RES_ORIGINAL,
    ExtractionConfig,
    compute_portrait_target_dimensions,
    compute_target_dimensions,
)
from framepick.drive_monitor import InsufficientDiskSpaceError, OutputDriveUnavailableError, get_drive_root
from framepick.models_data import SelectedCandidate, VideoExtractionResult, VideoMetadata
from framepick.portrait_cropper import compute_smart_portrait_crop
from framepick.video_io import redecode_exact_frames

logger = logging.getLogger(__name__)

CSV_COLUMNS = [
    "source_file",
    "source_video_name",
    "exported_filename",
    "orientation",
    "photo_sequence",
    "tier",
    "rank_in_video",
    "mode",
    "frame_number",
    "timestamp_sec",
    "resolution",
    "total_faces",
    "foreground_faces",
    "expected_foreground_faces",
    "sharpness_rank",
    "ranking_heuristic_score",
    "raw_face_sharpness",
    "sharpness_score_norm",
    "camera_facing_score",
    "head_facing_score",
    "gaze_camera_score",
    "eyes_open_score",
    "eyes_status_summary",
    "motion_stability_score",
    "natural_expression_score",
    "exposure_score",
    "focus_miss_penalty",
    "missing_face_penalty",
    "exported_path",
    # Phase 12 backward-compatible scene-level & crop provenance columns
    "selected_mode",
    "detected_modes",
    "scene_number",
    "scene_start_sec",
    "scene_end_sec",
    "foreground_subject_count",
    "classification_confidence",
    "applied_scoring_profile",
    "crop_coordinates",
    "classification_uncertainty",
    "portrait_skip_reason",
]


def ensure_output_dirs(output_dir: Path) -> dict[str, Path]:
    base = Path(output_dir)
    dirs = {
        "base": base,
        "best": base / "Best_Photos",
        "best_landscape": base / "Best_Photos" / "Landscape",
        "best_portrait": base / "Best_Photos" / "Portrait",
        "alt": base / "Alternative_Frames",
        "alt_landscape": base / "Alternative_Frames" / "Landscape",
        "alt_portrait": base / "Alternative_Frames" / "Portrait",
        "review": base / "Review",
        "thumbs": base / "Review" / "thumbs",
        "reports": base / "Reports",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def extract_video_number(video_stem: str) -> str:
    """Extract numeric portion of source video stem (e.g. 'NWV_2068' -> '2068').

    Falls back to a deterministic 4-digit numeric hash if the stem has no digits.
    """
    digits = "".join(re.findall(r"\d+", video_stem or ""))
    if digits:
        return digits
    return f"{zlib.crc32((video_stem or 'video').encode('utf-8')) % 10000:04d}"


def orientation_prefix(width: int, height: int) -> str:
    """Return 'DSCP' for portrait (height > width) or 'DSCL' for landscape."""
    return "DSCP" if int(height) > int(width) else "DSCL"


def build_export_filename(
    video_stem: str,
    sequence_number: int,
    width: int = 1920,
    height: int = 1080,
    ext: str = "JPG",
    orientation: Optional[str] = None,
) -> str:
    """Build clean camera-style filename: DSCL20681.JPG or DSCP20681.JPG.

    No underscores, timestamps, spaces, or extra text.
    Landscape and portrait versions of the same frame share the exact numeric identifier.
    """
    if orientation:
        prefix = "DSCP" if orientation.lower().startswith("p") else "DSCL"
    else:
        prefix = orientation_prefix(width, height)
    video_num = extract_video_number(video_stem)
    seq = max(1, int(sequence_number))
    clean_ext = ext.lstrip(".").upper()
    return f"{prefix}{video_num}{seq}.{clean_ext}"


def resolve_unique_export_path(
    folder: Path,
    video_stem: str,
    sequence_number: int,
    width: int,
    height: int,
    ext: str = "JPG",
    used_paths: Optional[set[str]] = None,
) -> tuple[Path, int, str]:
    """Return a collision-safe camera-style export path without overwriting existing files.

    Increments sequence number while the target file already exists or was used in this run.
    DSCL and DSCP have distinct prefixes so both orientations share the same numeric ID cleanly.
    """
    prefix = orientation_prefix(width, height)
    orient_label = "Portrait" if prefix == "DSCP" else "Landscape"
    seq = max(1, int(sequence_number))
    while True:
        fname = build_export_filename(video_stem, seq, width, height, ext=ext, orientation=orient_label)
        dest = folder / fname
        key = str(dest.resolve()).lower()
        if (used_paths is None or key not in used_paths) and not dest.exists():
            if used_paths is not None:
                used_paths.add(key)
            return (dest, seq, orient_label)
        seq += 1


def upscale_and_finish_rgb(
    bgr: np.ndarray,
    output_resolution_mode: str = RES_ORIGINAL,
    custom_width: int = 3840,
    custom_height: int = 2160,
    subtle_sharpen: bool = False,
) -> tuple[Image.Image, tuple[int, int]]:
    """Convert BGR frame to RGB PIL Image, optionally Lanczos-upscale and apply subtle sharpening.

    Preserves exact original aspect ratio (no cropping or stretching), original colors,
    and natural expressions. No generative reconstruction or skin smoothing.
    """
    h, w = bgr.shape[:2]
    target_w, target_h = compute_target_dimensions(w, h, output_resolution_mode, custom_width, custom_height)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    if (target_w, target_h) != (w, h):
        pil_img = pil_img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
    if subtle_sharpen:
        pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=35, threshold=4))
    return (pil_img, (target_w, target_h))


def _atomic_publish_tmp(tmp_path: Path, dest_path: Path) -> Path:
    """Atomically publish `tmp_path` to `dest_path` WITHOUT EVER overwriting an existing file.

    Uses NTFS hard-link (`os.link`) + unlink, which fails with FileExistsError if `dest_path`
    already exists. Falls back cleanly if hard-linking isn't supported.
    """
    if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        raise IOError(f"Temporary export file missing or empty: {tmp_path}")

    final_dest = dest_path
    try:
        os.link(str(tmp_path), str(final_dest))
        tmp_path.unlink(missing_ok=True)
        return final_dest
    except FileExistsError:
        tmp_path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        # Fallback for filesystems without hard-link support (never overwrite!)
        if final_dest.exists():
            tmp_path.unlink(missing_ok=True)
            raise FileExistsError(f"Destination already exists: {final_dest}") from exc
        if getattr(exc, "errno", None) == errno.ENOSPC:
            tmp_path.unlink(missing_ok=True)
            raise InsufficientDiskSpaceError(f"Insufficient disk space on {get_drive_root(final_dest)}") from exc
        os.rename(str(tmp_path), str(final_dest))
        return final_dest


def _write_bytes_atomic_no_overwrite(data: bytes, dest_path: Path) -> Path:
    """Write raw bytes to a temp file, fsync, and atomically publish without overwriting."""
    if not os.path.exists(get_drive_root(dest_path)):
        raise OutputDriveUnavailableError(f"Output drive {get_drive_root(dest_path)} disconnected.")
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.ENOSPC:
            raise InsufficientDiskSpaceError(f"Insufficient disk space on {get_drive_root(dest_path)}") from exc
        if not os.path.exists(get_drive_root(dest_path)):
            raise OutputDriveUnavailableError(f"Output drive {get_drive_root(dest_path)} disconnected.") from exc
        raise

    tmp_path = dest_path.with_name(f".{dest_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        return _atomic_publish_tmp(tmp_path, dest_path)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        if getattr(exc, "errno", None) == errno.ENOSPC:
            raise InsufficientDiskSpaceError(f"Insufficient disk space on {get_drive_root(dest_path)}") from exc
        if not os.path.exists(get_drive_root(dest_path)):
            raise OutputDriveUnavailableError(f"Output drive {get_drive_root(dest_path)} disconnected.") from exc
        raise


def reconcile_partial_exports(
    video_path: Path | str,
    output_dir: Path | str,
    history_store=None,
) -> dict[str, object]:
    """Reconcile orphan `.tmp` files and inspect prior exports before retrying an interrupted video.

    - Deletes ONLY incomplete `.tmp` staging files left by a crash/power-loss.
    - NEVER modifies, deletes, or overwrites valid existing exported photographs.
    """
    out = Path(output_dir)
    cleaned_tmp: list[str] = []
    if out.is_dir():
        for folder_name in ("Best_Photos", "Alternative_Frames"):
            sub = out / folder_name
            if not sub.is_dir():
                continue
            for tmp_file in list(sub.rglob("*.tmp")):
                try:
                    tmp_file.unlink(missing_ok=True)
                    cleaned_tmp.append(str(tmp_file))
                except OSError:
                    pass

    existing_exports: list[str] = []
    missing_exports: list[str] = []
    if history_store is not None:
        vp = Path(video_path)
        fsize, fp = 0, ""
        if vp.is_file():
            try:
                fsize, fp = history_store.get_fingerprint(vp)
            except Exception:
                pass
        for rec in history_store.find_matching_records(vp, fsize, fp):
            for efp in rec.exported_files:
                if Path(efp).is_file():
                    if efp not in existing_exports:
                        existing_exports.append(efp)
                else:
                    if efp not in missing_exports:
                        missing_exports.append(efp)

    return {
        "cleaned_tmp_files": cleaned_tmp,
        "existing_exports": existing_exports,
        "missing_exports": missing_exports,
    }


def save_image_exact(
    bgr: np.ndarray,
    dest_path: Path,
    export_format: str = "jpeg",
    jpeg_quality: int = 100,
    jpeg_subsampling: int = 0,
    output_resolution_mode: str = RES_ORIGINAL,
    custom_width: int = 3840,
    custom_height: int = 2160,
    subtle_sharpen: bool = False,
) -> tuple[Path, tuple[int, int]]:
    """Write image atomically (Unicode-path safe, never overwrites) with optional Lanczos upscaling.

    - JPEG: quality 98-100 (default 100) with 4:4:4 chroma subsampling (subsampling=0).
    - PNG: lossless; writes raw OpenCV buffer when unscaled & unsharpened for bit-exact parity.
    Returns (dest_path, (actual_width, actual_height)).
    """
    if not os.path.exists(get_drive_root(dest_path)):
        raise OutputDriveUnavailableError(f"Output drive {get_drive_root(dest_path)} disconnected.")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = bgr.shape[:2]
    target_w, target_h = compute_target_dimensions(w, h, output_resolution_mode, custom_width, custom_height)
    fmt = export_format.lower()
    if fmt in ("jpg", "jpeg"):
        q = max(98, min(100, int(jpeg_quality)))
        subsampling = int(jpeg_subsampling)
        pil_img, dims = upscale_and_finish_rgb(
            bgr,
            output_resolution_mode=output_resolution_mode,
            custom_width=custom_width,
            custom_height=custom_height,
            subtle_sharpen=subtle_sharpen,
        )
        return _save_pil_exact(
            pil_img,
            dest_path,
            export_format="jpeg",
            jpeg_quality=q,
            jpeg_subsampling=subsampling,
            subtle_sharpen=False,
        )

    if (target_w, target_h) == (w, h) and not subtle_sharpen:
        ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise RuntimeError(f"Failed to PNG-encode frame for {dest_path}")
        published = _write_bytes_atomic_no_overwrite(buf.tobytes(), dest_path)
        return (published, (w, h))

    pil_img, dims = upscale_and_finish_rgb(
        bgr,
        output_resolution_mode=output_resolution_mode,
        custom_width=custom_width,
        custom_height=custom_height,
        subtle_sharpen=subtle_sharpen,
    )
    return _save_pil_exact(
        pil_img,
        dest_path,
        export_format="png",
        subtle_sharpen=False,
    )


def save_thumbnail(bgr: np.ndarray, dest_path: Path, max_width: int = 480) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = bgr.shape[:2]
    if w > max_width:
        nh = max(1, int(round(h * (max_width / float(w)))))
        thumb = cv2.resize(bgr, (max_width, nh), interpolation=cv2.INTER_AREA)
    else:
        thumb = bgr
    ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if ok:
        dest_path.write_bytes(buf.tobytes())
    return dest_path


def _apply_manual_crop(
    bgr: np.ndarray,
    crop: Optional[tuple[int, int, int, int]],
) -> np.ndarray:
    if not crop:
        return bgr
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = crop
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(x1 + 1, min(w, int(x2)))
    y2 = max(y1 + 1, min(h, int(y2)))
    return bgr[y1:y2, x1:x2]


def resolve_paired_sequence(
    video_stem: str,
    sequence_number: int,
    ext: str = "JPG",
    landscape_dir: Optional[Path] = None,
    portrait_dir: Optional[Path] = None,
    used_paths: Optional[set[str]] = None,
) -> tuple[int, Optional[Path], Optional[Path]]:
    """Find a collision-free shared sequence number across Landscape & Portrait folders.

    Ensures DSCL20681.JPG and DSCP20681.JPG share the exact same numeric identifier and
    never overwrite existing files.
    """
    seq = max(1, int(sequence_number))
    while True:
        land_dest = (
            landscape_dir / build_export_filename(video_stem, seq, 1920, 1080, ext=ext, orientation="Landscape")
            if landscape_dir is not None
            else None
        )
        port_dest = (
            portrait_dir / build_export_filename(video_stem, seq, 1080, 1920, ext=ext, orientation="Portrait")
            if portrait_dir is not None
            else None
        )
        land_ok = True
        if land_dest is not None:
            lkey = str(land_dest.resolve()).lower()
            land_ok = (not land_dest.exists()) and (used_paths is None or lkey not in used_paths)
        port_ok = True
        if port_dest is not None:
            pkey = str(port_dest.resolve()).lower()
            port_ok = (not port_dest.exists()) and (used_paths is None or pkey not in used_paths)
        if land_ok and port_ok:
            if used_paths is not None:
                if land_dest is not None:
                    used_paths.add(str(land_dest.resolve()).lower())
                if port_dest is not None:
                    used_paths.add(str(port_dest.resolve()).lower())
            return (seq, land_dest, port_dest)
        seq += 1


def _save_pil_exact(
    pil_img: Image.Image,
    dest_path: Path,
    export_format: str = "jpeg",
    jpeg_quality: int = 100,
    jpeg_subsampling: int = 0,
    subtle_sharpen: bool = False,
) -> tuple[Path, tuple[int, int]]:
    """Save PIL image via temp file + fsync + atomic non-overwriting publish."""
    if not os.path.exists(get_drive_root(dest_path)):
        raise OutputDriveUnavailableError(f"Output drive {get_drive_root(dest_path)} disconnected.")
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.ENOSPC:
            raise InsufficientDiskSpaceError(f"Insufficient disk space on {get_drive_root(dest_path)}") from exc
        if not os.path.exists(get_drive_root(dest_path)):
            raise OutputDriveUnavailableError(f"Output drive {get_drive_root(dest_path)} disconnected.") from exc
        raise

    if subtle_sharpen:
        pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=35, threshold=4))

    fmt = export_format.lower()
    tmp_path = dest_path.with_name(f".{dest_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            if fmt in ("jpg", "jpeg"):
                q = max(98, min(100, int(jpeg_quality)))
                pil_img.save(fh, format="JPEG", quality=q, subsampling=int(jpeg_subsampling), optimize=False)
            else:
                pil_img.save(fh, format="PNG", compress_level=3)
            fh.flush()
            os.fsync(fh.fileno())
        published = _atomic_publish_tmp(tmp_path, dest_path)
        return (published, pil_img.size)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        if getattr(exc, "errno", None) == errno.ENOSPC:
            raise InsufficientDiskSpaceError(f"Insufficient disk space on {get_drive_root(dest_path)}") from exc
        if not os.path.exists(get_drive_root(dest_path)):
            raise OutputDriveUnavailableError(f"Output drive {get_drive_root(dest_path)} disconnected.") from exc
        raise


def save_portrait_image(
    crop_bgr: np.ndarray,
    dest_path: Path,
    export_format: str = "jpeg",
    jpeg_quality: int = 100,
    jpeg_subsampling: int = 0,
    output_resolution_mode: str = RES_ORIGINAL,
    custom_width: int = 3840,
    custom_height: int = 2160,
    subtle_sharpen: bool = False,
) -> tuple[Path, tuple[int, int]]:
    """Lanczos-upscale a smart 2:3 portrait crop (default 2160x3240) and encode cleanly."""
    ch, cw = crop_bgr.shape[:2]
    target_w, target_h = compute_portrait_target_dimensions(cw, ch, output_resolution_mode, custom_width, custom_height)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    if (target_w, target_h) != (cw, ch):
        pil_img = pil_img.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
    return _save_pil_exact(
        pil_img,
        dest_path,
        export_format=export_format,
        jpeg_quality=jpeg_quality,
        jpeg_subsampling=jpeg_subsampling,
        subtle_sharpen=subtle_sharpen,
    )


def export_video_results(
    metadata: VideoMetadata,
    best_candidates: list[SelectedCandidate],
    alt_candidates: list[SelectedCandidate],
    config: ExtractionConfig,
) -> tuple[Optional[Path], Optional[Path]]:
    """Re-decode shortlisted frames at full original resolution and export immediately.

    Supports Landscape Only, Portrait Only (smart 2:3 crop), and Both Landscape & Portrait.
    """
    dirs = ensure_output_dirs(config.output_dir)
    ext = config.file_extension()
    all_cands = best_candidates + alt_candidates
    if not all_cands:
        return (None, None)

    export_landscape = config.export_orientation in (ORIENT_LANDSCAPE, ORIENT_BOTH)
    export_portrait = config.export_orientation in (ORIENT_PORTRAIT, ORIENT_BOTH)
    allow_group_fallback = (config.export_orientation == ORIENT_PORTRAIT)

    targets = [(c.metrics.frame_index, c.metrics.pts) for c in all_cands]
    decoded = redecode_exact_frames(metadata.path, targets)
    used_paths: set[str] = set()
    seq_counters: dict[str, int] = {"best": 0, "alternative": 0}

    for cand in all_cands:
        idx = cand.metrics.frame_index
        bgr = decoded.get(idx)
        if bgr is None:
            logger.warning("Could not re-decode frame %d from %s", idx, metadata.filename)
            continue

        out_bgr = _apply_manual_crop(bgr, cand.manual_crop)
        tier_land_dir = dirs["best_landscape"] if cand.tier == "best" else dirs["alt_landscape"]
        tier_port_dir = dirs["best_portrait"] if cand.tier == "best" else dirs["alt_portrait"]

        base_seq = cand.photo_sequence if cand.photo_sequence > 0 else cand.rank_in_video
        if base_seq <= 0:
            seq_counters[cand.tier] = seq_counters.get(cand.tier, 0) + 1
            base_seq = seq_counters[cand.tier]

        # Decide smart portrait crop before locking sequence number
        portrait_decision = None
        if export_portrait:
            ch, cw = out_bgr.shape[:2]
            if cand.manual_crop and ch > cw:
                portrait_crop_box = (0, 0, cw, ch)
                portrait_decision_ok = True
                portrait_reason = "manual_portrait_crop"
            else:
                portrait_decision = compute_smart_portrait_crop(
                    out_bgr,
                    cand.metrics.faces,
                    mode=config.mode,
                    aspect_ratio=config.portrait_aspect_ratio,
                    allow_fallback_on_wide_group=allow_group_fallback,
                )
                portrait_crop_box = portrait_decision.crop_box
                portrait_decision_ok = portrait_decision.suitable and portrait_crop_box is not None
                portrait_reason = portrait_decision.reason
        else:
            portrait_crop_box = None
            portrait_decision_ok = False
            portrait_reason = ""

        want_land_dir = tier_land_dir if export_landscape else None
        want_port_dir = tier_port_dir if (export_portrait and portrait_decision_ok) else None

        assigned_seq, land_dest, port_dest = resolve_paired_sequence(
            video_stem=cand.video_stem,
            sequence_number=base_seq,
            ext=ext,
            landscape_dir=want_land_dir,
            portrait_dir=want_port_dir,
            used_paths=used_paths,
        )
        cand.photo_sequence = assigned_seq

        if land_dest is not None:
            _saved_l, (lw, lh) = save_image_exact(
                out_bgr,
                land_dest,
                export_format=config.export_format,
                jpeg_quality=config.clamped_jpeg_quality(),
                jpeg_subsampling=config.jpeg_subsampling,
                output_resolution_mode=config.output_resolution_mode,
                custom_width=config.custom_width,
                custom_height=config.custom_height,
                subtle_sharpen=config.subtle_sharpen,
            )
            cand.exported_path = land_dest
            cand.resolution = f"{lw}x{lh}"
            cand.orientation = "Landscape"
            if config.save_thumbnails:
                thumb_dest = dirs["thumbs"] / f"{land_dest.stem}_{cand.tier}_thumb.jpg"
                save_thumbnail(out_bgr, thumb_dest, max_width=480)
                cand.thumbnail_path = thumb_dest

        if port_dest is not None and portrait_crop_box is not None:
            px1, py1, px2, py2 = portrait_crop_box
            crop_bgr = out_bgr[py1:py2, px1:px2]
            _saved_p, (pw, ph) = save_portrait_image(
                crop_bgr,
                port_dest,
                export_format=config.export_format,
                jpeg_quality=config.clamped_jpeg_quality(),
                jpeg_subsampling=config.jpeg_subsampling,
                output_resolution_mode=config.output_resolution_mode,
                custom_width=config.custom_width,
                custom_height=config.custom_height,
                subtle_sharpen=config.subtle_sharpen,
            )
            cand.portrait_exported_path = port_dest
            cand.portrait_resolution = f"{pw}x{ph}"
            cand.portrait_crop_box = portrait_crop_box
            cand.portrait_skipped_reason = ""
            if config.save_thumbnails:
                p_thumb = dirs["thumbs"] / f"{port_dest.stem}_{cand.tier}_thumb.jpg"
                save_thumbnail(crop_bgr, p_thumb, max_width=320)
                cand.portrait_thumbnail_path = p_thumb
            if land_dest is None:
                # Portrait Only mode
                cand.exported_path = port_dest
                cand.resolution = cand.portrait_resolution
                cand.orientation = "Portrait"
                cand.thumbnail_path = cand.portrait_thumbnail_path
        elif export_portrait and not portrait_decision_ok:
            cand.portrait_skipped_reason = portrait_reason
            logger.info(
                "Skipped portrait crop for %s frame %d (%s).",
                metadata.filename,
                idx,
                portrait_reason,
            )

    csv_path = None
    if config.generate_csv:
        csv_path = dirs["reports"] / f"{metadata.stem}_report.csv"
        write_csv_report(all_cands, csv_path, append=True)

    html_path = None
    if config.generate_html:
        html_path = dirs["review"] / f"{metadata.stem}_contact_sheet.html"
        fmt_desc = (
            f"JPEG Q{config.clamped_jpeg_quality()} 4:4:4"
            if config.export_format.lower() in ("jpg", "jpeg")
            else "PNG Lossless"
        )
        sharp_desc = " | Subtle Sharpening: ON" if config.subtle_sharpen else ""
        write_html_contact_sheet(
            title=f"FramePick AI — {metadata.filename}",
            candidates=all_cands,
            output_html=html_path,
            subtitle=(
                f"Source: {metadata.resolution_str} | {metadata.fps:.3f} FPS | "
                f"{metadata.duration_sec:.2f}s | Mode: {config.mode} | "
                f"Orientation: {config.export_orientation} | "
                f"Export: {fmt_desc} | Output: {config.output_resolution_mode}{sharp_desc}"
            ),
        )

    return (csv_path, html_path)


def export_selected_subset(
    candidates: list[SelectedCandidate],
    output_dir: Path,
    export_format: str = "jpeg",
    jpeg_quality: int = 100,
    jpeg_subsampling: int = 0,
    output_resolution_mode: str = RES_ORIGINAL,
    custom_width: int = 3840,
    custom_height: int = 2160,
    subtle_sharpen: bool = False,
    export_orientation: str = ORIENT_BOTH,
    portrait_aspect_ratio: tuple[int, int] = (2, 3),
) -> list[Path]:
    """Optional post-export helper (used by Review Gallery Export Selected button)."""
    dirs = ensure_output_dirs(output_dir)
    sel_land_dir = dirs["best"] / "Selected" / "Landscape"
    sel_port_dir = dirs["best"] / "Selected" / "Portrait"
    sel_land_dir.mkdir(parents=True, exist_ok=True)
    sel_port_dir.mkdir(parents=True, exist_ok=True)
    ext = "JPG" if export_format.lower() in ("jpg", "jpeg") else "PNG"

    export_landscape = export_orientation in (ORIENT_LANDSCAPE, ORIENT_BOTH)
    export_portrait = export_orientation in (ORIENT_PORTRAIT, ORIENT_BOTH)

    by_video: dict[Path, list[SelectedCandidate]] = {}
    for c in candidates:
        if c.selected:
            by_video.setdefault(c.video_path, []).append(c)

    exported: list[Path] = []
    used_paths: set[str] = set()
    for vpath, items in by_video.items():
        targets = [(c.metrics.frame_index, c.metrics.pts) for c in items]
        decoded = redecode_exact_frames(vpath, targets)
        for idx_in_video, c in enumerate(items, start=1):
            bgr = decoded.get(c.metrics.frame_index)
            if bgr is None:
                continue
            out_bgr = _apply_manual_crop(bgr, c.manual_crop)
            ch, cw = out_bgr.shape[:2]
            base_seq = c.photo_sequence if c.photo_sequence > 0 else idx_in_video

            if c.manual_crop and ch > cw:
                # User manually cropped to portrait — export directly to Portrait
                dest, assigned_seq, _ol = resolve_unique_export_path(
                    folder=sel_port_dir,
                    video_stem=c.video_stem,
                    sequence_number=base_seq,
                    width=cw,
                    height=ch,
                    ext=ext,
                    used_paths=used_paths,
                )
                _sp, (ow, oh) = save_portrait_image(
                    out_bgr,
                    dest,
                    export_format=export_format,
                    jpeg_quality=jpeg_quality,
                    jpeg_subsampling=jpeg_subsampling,
                    output_resolution_mode=output_resolution_mode,
                    custom_width=custom_width,
                    custom_height=custom_height,
                    subtle_sharpen=subtle_sharpen,
                )
                c.photo_sequence = assigned_seq
                c.orientation = "Portrait"
                c.resolution = f"{ow}x{oh}"
                c.exported_path = dest
                c.portrait_exported_path = dest
                c.portrait_resolution = f"{ow}x{oh}"
                exported.append(dest)
                continue

            p_dec = None
            if export_portrait:
                p_dec = compute_smart_portrait_crop(
                    out_bgr,
                    c.metrics.faces,
                    mode=c.mode,
                    aspect_ratio=portrait_aspect_ratio,
                    allow_fallback_on_wide_group=(export_orientation == ORIENT_PORTRAIT),
                )
            want_l = sel_land_dir if export_landscape else None
            want_p = sel_port_dir if (p_dec and p_dec.suitable and p_dec.crop_box) else None

            assigned_seq, land_dest, port_dest = resolve_paired_sequence(
                video_stem=c.video_stem,
                sequence_number=base_seq,
                ext=ext,
                landscape_dir=want_l,
                portrait_dir=want_p,
                used_paths=used_paths,
            )
            c.photo_sequence = assigned_seq

            if land_dest is not None:
                _sl, (lw, lh) = save_image_exact(
                    out_bgr,
                    land_dest,
                    export_format=export_format,
                    jpeg_quality=jpeg_quality,
                    jpeg_subsampling=jpeg_subsampling,
                    output_resolution_mode=output_resolution_mode,
                    custom_width=custom_width,
                    custom_height=custom_height,
                    subtle_sharpen=subtle_sharpen,
                )
                c.orientation = "Landscape"
                c.resolution = f"{lw}x{lh}"
                c.exported_path = land_dest
                exported.append(land_dest)

            if port_dest is not None and p_dec and p_dec.crop_box:
                px1, py1, px2, py2 = p_dec.crop_box
                crop_bgr = out_bgr[py1:py2, px1:px2]
                _sp, (pw, ph) = save_portrait_image(
                    crop_bgr,
                    port_dest,
                    export_format=export_format,
                    jpeg_quality=jpeg_quality,
                    jpeg_subsampling=jpeg_subsampling,
                    output_resolution_mode=output_resolution_mode,
                    custom_width=custom_width,
                    custom_height=custom_height,
                    subtle_sharpen=subtle_sharpen,
                )
                c.portrait_exported_path = port_dest
                c.portrait_resolution = f"{pw}x{ph}"
                c.portrait_crop_box = p_dec.crop_box
                if land_dest is None:
                    c.orientation = "Portrait"
                    c.resolution = f"{pw}x{ph}"
                    c.exported_path = port_dest
                exported.append(port_dest)

    if exported:
        write_csv_report(
            [c for c in candidates if c.selected],
            dirs["reports"] / "selected_export_report.csv",
            append=True,
        )
    return exported


def _candidate_to_csv_rows(cand: SelectedCandidate) -> list[dict[str, object]]:
    m = cand.metrics
    base = {
        "source_file": str(cand.video_path),
        "source_video_name": cand.video_path.name,
        "photo_sequence": cand.photo_sequence,
        "tier": cand.tier,
        "rank_in_video": cand.rank_in_video,
        "mode": cand.mode,
        "frame_number": m.frame_index,
        "timestamp_sec": f"{m.timestamp_sec:.3f}",
        "total_faces": m.total_faces,
        "foreground_faces": m.foreground_faces,
        "expected_foreground_faces": m.expected_foreground_faces,
        "sharpness_rank": m.sharpness_rank,
        "ranking_heuristic_score": f"{m.total_score:.2f}",
        "raw_face_sharpness": f"{m.raw_face_sharpness:.2f}",
        "sharpness_score_norm": f"{m.sharpness_score:.3f}",
        "camera_facing_score": f"{m.camera_facing_score:.3f}",
        "head_facing_score": f"{m.head_facing_score:.3f}",
        "gaze_camera_score": f"{m.gaze_score:.3f}" if m.gaze_score is not None else "N/A",
        "eyes_open_score": f"{m.eyes_open_score:.3f}",
        "eyes_status_summary": m.eyes_summary,
        "motion_stability_score": f"{m.motion_stability_score:.3f}",
        "natural_expression_score": f"{m.natural_expression_score:.3f}",
        "exposure_score": f"{m.exposure_score:.3f}",
        "focus_miss_penalty": f"{m.focus_miss_penalty:.3f}",
        "missing_face_penalty": f"{m.missing_face_penalty:.3f}",
        "selected_mode": cand.selected_mode or cand.mode,
        "detected_modes": cand.detected_mode or cand.mode,
        "scene_number": cand.scene_number,
        "scene_start_sec": f"{cand.scene_start_sec:.3f}",
        "scene_end_sec": f"{cand.scene_end_sec:.3f}",
        "foreground_subject_count": cand.foreground_subject_count or m.foreground_faces,
        "classification_confidence": cand.classification_confidence or "Manual",
        "applied_scoring_profile": cand.applied_profile or cand.mode,
        "classification_uncertainty": "Yes" if cand.classification_uncertain else "No",
        "portrait_skip_reason": cand.portrait_skipped_reason or "",
    }
    def _fmt_box(box: Optional[tuple[int, int, int, int]]) -> str:
        if not box:
            return ""
        return f"{box[0]},{box[1]},{box[2]},{box[3]}"

    rows: list[dict[str, object]] = []
    # Landscape row (if exported separately or Portrait Only didn't override exported_path)
    if cand.exported_path and cand.exported_path != cand.portrait_exported_path:
        r_land = dict(base)
        r_land["exported_filename"] = cand.exported_path.name
        r_land["orientation"] = "Landscape"
        r_land["resolution"] = cand.resolution
        r_land["exported_path"] = str(cand.exported_path)
        r_land["crop_coordinates"] = _fmt_box(cand.manual_crop)
        rows.append(r_land)
    # Portrait row (if exported)
    if cand.portrait_exported_path:
        r_port = dict(base)
        r_port["exported_filename"] = cand.portrait_exported_path.name
        r_port["orientation"] = "Portrait"
        r_port["resolution"] = cand.portrait_resolution or cand.resolution
        r_port["exported_path"] = str(cand.portrait_exported_path)
        r_port["crop_coordinates"] = _fmt_box(cand.portrait_crop_box or cand.manual_crop)
        rows.append(r_port)
    if not rows:
        r_empty = dict(base)
        r_empty["exported_filename"] = ""
        r_empty["orientation"] = cand.orientation
        r_empty["resolution"] = cand.resolution
        r_empty["crop_coordinates"] = _fmt_box(cand.manual_crop)
        r_empty["exported_path"] = ""
        rows.append(r_empty)
    return rows


def write_csv_report(candidates: list[SelectedCandidate], csv_path: Path, append: bool = False) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = True
    mode = "w"
    migrated_rows: list[dict[str, object]] = []
    if append and csv_path.is_file() and csv_path.stat().st_size > 0:
        with open(csv_path, "r", newline="", encoding="utf-8") as existing:
            first_row = next(csv.reader(existing), None)
        if first_row == CSV_COLUMNS:
            mode = "a"
            write_header = False
        elif first_row and "source_file" in first_row:
            # Preserve legacy rows cleanly when upgrading header to include scene-level columns
            with open(csv_path, "r", newline="", encoding="utf-8") as existing:
                migrated_rows = [dict(r) for r in csv.DictReader(existing)]
    with open(csv_path, mode, newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        for old_row in migrated_rows:
            writer.writerow(old_row)
        for c in candidates:
            for row in _candidate_to_csv_rows(c):
                writer.writerow(row)
    return csv_path


def _rel_uri(from_file: Path, target: Optional[Path]) -> str:
    if not target:
        return ""
    try:
        rel = os.path.relpath(str(target), str(from_file.parent))
        return rel.replace("\\", "/")
    except ValueError:
        return target.as_uri()


def write_html_contact_sheet(
    title: str,
    candidates: list[SelectedCandidate],
    output_html: Path,
    subtitle: str = "",
) -> Path:
    """Write a self-contained dark-themed offline HTML contact sheet."""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    cards_html: list[str] = []

    for c in candidates:
        m = c.metrics
        has_both = bool(c.exported_path and c.portrait_exported_path and c.exported_path != c.portrait_exported_path)
        full_href = html.escape(_rel_uri(output_html, c.exported_path))
        thumb_src = html.escape(_rel_uri(output_html, c.thumbnail_path or c.exported_path))
        badge_cls = "badge-best" if c.tier == "best" else "badge-alt"
        badge_txt = f"BEST #{c.rank_in_video}" if c.tier == "best" else f"ALT #{c.rank_in_video}"
        unc_tag = ' <span class="warn">Uncertain</span>' if m.has_uncertain_eyes else ""
        gaze_txt = f"{m.gaze_score:.2f}" if m.gaze_score is not None else "N/A"
        fname = html.escape(c.exported_path.name if c.exported_path else f"Frame {m.frame_index}")

        if has_both:
            p_href = html.escape(_rel_uri(output_html, c.portrait_exported_path))
            p_thumb = html.escape(_rel_uri(output_html, c.portrait_thumbnail_path or c.portrait_exported_path))
            p_name = html.escape(c.portrait_exported_path.name)
            media_html = f"""
              <div class="dual-media">
                <a class="media-land" href="{full_href}" target="_blank" title="Open Landscape ({html.escape(c.resolution)})">
                  <img src="{thumb_src}" alt="{fname}" loading="lazy">
                </a>
                <a class="media-port" href="{p_href}" target="_blank" title="Open Portrait ({html.escape(c.portrait_resolution)})">
                  <img src="{p_thumb}" alt="{p_name}" loading="lazy">
                </a>
              </div>"""
            fname_html = f'<div class="fname">{fname} ({html.escape(c.resolution)}) &bull; {p_name} ({html.escape(c.portrait_resolution)})</div>'
        else:
            media_html = f"""
              <a href="{full_href}" target="_blank" title="Open full resolution">
                <img src="{thumb_src}" alt="{fname}" loading="lazy">
              </a>"""
            fname_html = f'<div class="fname">{fname}</div>'

        cards_html.append(
            f"""
            <article class="card">
              {media_html}
              <div class="meta">
                <div class="row-top">
                  <span class="badge {badge_cls}">{badge_txt}</span>
                  <span class="score" title="Ranking heuristic index (not an accuracy %)">Score {m.total_score:.1f}</span>
                </div>
                {fname_html}
                <div class="grid">
                  <div><span>Source:</span> {html.escape(c.video_path.name)}</div>
                  <div><span>Frame:</span> #{m.frame_index} ({m.timestamp_sec:.3f}s)</div>
                  <div><span>Res:</span> {html.escape(c.resolution)}{(' / ' + html.escape(c.portrait_resolution)) if has_both else ''}</div>
                  <div><span>Sharp Rank:</span> #{m.sharpness_rank}</div>
                  <div><span>Faces:</span> {m.foreground_faces} fg / {m.total_faces} total</div>
                  <div><span>Eyes:</span> {html.escape(m.eyes_summary)}{unc_tag}</div>
                  <div><span>Head / Gaze:</span> {m.head_facing_score:.2f} / {gaze_txt}</div>
                  <div><span>Expr / Exp:</span> {m.natural_expression_score:.2f} / {m.exposure_score:.2f}</div>
                </div>
              </div>
            </article>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      margin: 0; padding: 24px;
      background: #0f1318; color: #e6edf3;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    }}
    header {{ margin-bottom: 20px; border-bottom: 1px solid #26303c; padding-bottom: 14px; }}
    h1 {{ margin: 0 0 6px 0; font-size: 22px; font-weight: 600; }}
    .sub {{ color: #94a3b8; font-size: 13px; }}
    .note {{ color: #7c8b9e; font-size: 12px; margin-top: 6px; }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
      gap: 16px;
    }}
    .card {{
      background: #171d25; border: 1px solid #26303c;
      border-radius: 10px; overflow: hidden;
    }}
    .card img {{
      display: block; width: 100%; height: 225px;
      object-fit: cover; background: #0a0d11;
    }}
    .dual-media {{
      display: flex; gap: 2px; background: #0a0d11; height: 225px;
    }}
    .dual-media .media-land {{ flex: 1.6; overflow: hidden; }}
    .dual-media .media-port {{ flex: 0.72; overflow: hidden; border-left: 1px solid #26303c; }}
    .dual-media img {{ width: 100%; height: 100%; object-fit: cover; }}
    .meta {{ padding: 12px 14px; }}
    .row-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
    .badge {{
      padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
      letter-spacing: 0.4px;
    }}
    .badge-best {{ background: #1d4ed8; color: #eff6ff; }}
    .badge-alt {{ background: #334155; color: #e2e8f0; }}
    .score {{ font-size: 13px; color: #60a5fa; font-weight: 600; }}
    .fname {{
      font-size: 12px; color: #cbd5e1; margin-bottom: 8px;
      word-break: break-all; font-family: Consolas, monospace;
    }}
    .grid {{
      display: grid; grid-template-columns: 1fr 1fr; gap: 4px 10px;
      font-size: 12px; color: #cbd5e1;
    }}
    .grid span {{ color: #7c8b9e; }}
    .warn {{ color: #fbbf24; font-weight: 600; }}
  </style>
</head>
<body>
  <header>
    <h1>{html.escape(title)}</h1>
    <div class="sub">{html.escape(subtitle)}</div>
    <div class="note">
      100% local offline review sheet. Scores are ranking heuristics (not accuracy percentages).
      Click any photograph to open the full-resolution exported file.
    </div>
  </header>
  <section class="cards">
    {''.join(cards_html)}
  </section>
</body>
</html>
"""
    output_html.write_text(doc, encoding="utf-8")
    return output_html


def write_batch_reports(
    results: list[VideoExtractionResult],
    config: ExtractionConfig,
) -> tuple[Optional[Path], Optional[Path]]:
    """Write combined batch CSV report and master HTML index contact sheet."""
    dirs = ensure_output_dirs(config.output_dir)
    all_cands: list[SelectedCandidate] = []
    for r in results:
        if r.ok:
            all_cands.extend(r.best_candidates)
            all_cands.extend(r.alternative_candidates)
    if not all_cands:
        return (None, None)

    csv_path = write_csv_report(all_cands, dirs["reports"] / "all_extracted_photos.csv") if config.generate_csv else None
    ok_videos = sum(1 for r in results if r.ok)
    err_videos = sum(1 for r in results if not r.ok)
    html_path = (
        write_html_contact_sheet(
            title="FramePick AI — Extracted Photographs Contact Sheet",
            candidates=all_cands,
            output_html=dirs["review"] / "index.html",
            subtitle=(
                f"{ok_videos} video(s) processed"
                + (f", {err_videos} skipped/error" if err_videos else "")
                + f" | {len(all_cands)} photographs exported | Mode: {config.mode}"
            ),
        )
        if config.generate_html
        else None
    )
    return (csv_path, html_path)
