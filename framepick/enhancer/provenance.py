"""CSV provenance lookup and native source-frame / crop reconstruction.

Given an exported FramePick photograph (e.g. DSCL20671.JPG or DSCP20671.JPG),
uses existing FramePick CSV reports to locate the exact source video file and
frame number, re-decodes ONLY that single frame (no full video re-analysis),
and for Portrait exports recovers the exact native 2:3 crop box via fast
multi-scale template matching against the exported JPEG.

Never modifies source videos or existing exported photographs.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from framepick.video_io import redecode_exact_frames

logger = logging.getLogger(__name__)


@dataclass
class PhotoProvenance:
    """Metadata linking an exported FramePick photograph back to its exact video frame."""

    exported_filename: str
    exported_path: str
    source_file: Path
    source_video_name: str
    frame_number: int
    orientation: str  # "Landscape" or "Portrait"
    mode: str
    timestamp_sec: float = 0.0
    report_csv: Optional[Path] = None


@dataclass
class ReconstructedSource:
    """Uncompressed native source image reconstructed from original video frame."""

    bgr: np.ndarray
    orientation: str
    used_source_video: bool
    provenance: Optional[PhotoProvenance] = None
    crop_box: Optional[tuple[int, int, int, int]] = None  # (x1, y1, x2, y2) in native frame
    match_confidence: float = 1.0
    note: str = ""


class ProvenanceIndex:
    """Lazy, cached index of FramePick CSV reports for fast provenance lookups."""

    def __init__(self, search_roots: Optional[list[Path]] = None) -> None:
        self._roots: list[Path] = [Path(r) for r in (search_roots or [])]
        self._by_path: dict[str, PhotoProvenance] = {}
        self._by_filename: dict[str, PhotoProvenance] = {}
        self._scanned_csvs: set[str] = set()

    def add_search_root(self, root: Path) -> None:
        p = Path(root)
        if p not in self._roots:
            self._roots.append(p)

    def _discover_report_csvs(self, photo_path: Path) -> list[Path]:
        candidates: list[Path] = []
        # Walk up from photo_path (e.g. Output/Best_Photos/Portrait/DSCP20671.JPG -> Output/Reports)
        search_dirs: list[Path] = list(self._roots)
        cur = photo_path.parent
        for _ in range(4):
            if (cur / "Reports").is_dir():
                search_dirs.append(cur / "Reports")
            if cur.parent == cur:
                break
            cur = cur.parent

        seen: set[str] = set()
        for d in search_dirs:
            rep = d / "Reports" if (d / "Reports").is_dir() else d
            if not rep.is_dir():
                continue
            # Prefer per-video reports + all_extracted_photos.csv
            for pattern in ("all_extracted_photos.csv", "*_report.csv"):
                for f in sorted(rep.glob(pattern)):
                    if f.name.lower() == "selected_export_report.csv":
                        continue
                    key = str(f.resolve()).lower()
                    if key not in seen:
                        seen.add(key)
                        candidates.append(f)
        return candidates

    def _load_csv(self, csv_path: Path) -> None:
        key = str(csv_path.resolve()).lower()
        if key in self._scanned_csvs:
            return
        self._scanned_csvs.add(key)

        try:
            with open(csv_path, encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames or "source_file" not in reader.fieldnames:
                    return
                for row in reader:
                    exp_name = (row.get("exported_filename") or "").strip()
                    exp_path = (row.get("exported_path") or "").strip()
                    src_file = (row.get("source_file") or "").strip()
                    frame_raw = (row.get("frame_number") or "").strip()
                    if not src_file or not frame_raw:
                        continue
                    try:
                        frame_num = int(frame_raw)
                    except ValueError:
                        continue
                    ts_raw = (row.get("timestamp_sec") or "0").strip()
                    try:
                        ts = float(ts_raw)
                    except ValueError:
                        ts = 0.0
                    orient = (row.get("orientation") or "").strip()
                    if not orient:
                        orient = "Portrait" if exp_name.upper().startswith("DSCP") else "Landscape"
                    prov = PhotoProvenance(
                        exported_filename=exp_name or Path(exp_path).name,
                        exported_path=exp_path,
                        source_file=Path(src_file),
                        source_video_name=(row.get("source_video_name") or Path(src_file).name).strip(),
                        frame_number=frame_num,
                        orientation=orient,
                        mode=(row.get("mode") or "Portrait").strip(),
                        timestamp_sec=ts,
                        report_csv=csv_path,
                    )
                    if exp_path:
                        self._by_path[exp_path.lower()] = prov
                    if prov.exported_filename:
                        self._by_filename[prov.exported_filename.lower()] = prov
        except Exception as exc:
            logger.warning("Failed to parse provenance CSV %s: %s", csv_path, exc)

    def lookup(self, photo_path: Path) -> Optional[PhotoProvenance]:
        p = Path(photo_path)
        for csv_path in self._discover_report_csvs(p):
            self._load_csv(csv_path)

        try:
            resolved_key = str(p.resolve()).lower()
            if resolved_key in self._by_path:
                return self._by_path[resolved_key]
        except Exception:
            pass
        return self._by_filename.get(p.name.lower())


def match_native_portrait_crop(
    source_frame_bgr: np.ndarray,
    exported_portrait_bgr: np.ndarray,
) -> tuple[Optional[tuple[int, int, int, int]], float]:
    """Locate the exact native portrait crop box inside the original 1920x1080 video frame.

    Uses fast downscaled normalized cross-correlation (TM_CCOEFF_NORMED) across exact
    and zoomed 2:3 crop heights, then refines to exact source pixel coordinates.
    Returns ((x1, y1, x2, y2), confidence) or (None, 0.0) if confidence < 0.85.
    """
    sh, sw = source_frame_bgr.shape[:2]
    eh, ew = exported_portrait_bgr.shape[:2]
    if sh < 64 or sw < 64 or eh < 64 or ew < 64:
        return (None, 0.0)

    aspect = ew / float(eh)  # typically ~0.667 (2:3)
    work_scale = 0.25  # 1920x1080 -> 480x270 (~2 ms per template match)
    src_gray = cv2.cvtColor(
        cv2.resize(source_frame_bgr, (int(round(sw * work_scale)), int(round(sh * work_scale))), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )
    exp_gray_full = cv2.cvtColor(exported_portrait_bgr, cv2.COLOR_BGR2GRAY)

    best_score = -1.0
    best_box: Optional[tuple[int, int, int, int]] = None

    # Sweep crop heights from 100% down to 40% in 2.5% increments, then refine +/-2.5% in 0.5% steps
    candidate_h_ratios = [1.0 - 0.025 * i for i in range(25)]  # 1.00 .. 0.40
    s_h, s_w = src_gray.shape[:2]
    best_hr = 1.0

    def _eval_hr(hr: float) -> tuple[float, Optional[tuple[int, int, int, int]]]:
        ch = max(32, int(round(sh * hr)))
        cw = max(24, int(round(ch * aspect)))
        if cw > sw:
            cw = sw
            ch = max(32, int(round(cw / aspect)))
        th = max(16, int(round(ch * work_scale)))
        tw = max(12, int(round(cw * work_scale)))
        if th > s_h or tw > s_w:
            return (-1.0, None)
        tmpl = cv2.resize(exp_gray_full, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(src_gray, tmpl, cv2.TM_CCOEFF_NORMED)
        _min_v, max_v, _min_loc, max_loc = cv2.minMaxLoc(res)
        x1 = max(0, min(sw - cw, int(round(max_loc[0] / work_scale))))
        y1 = max(0, min(sh - ch, int(round(max_loc[1] / work_scale))))
        return (float(max_v), (x1, y1, x1 + cw, y1 + ch))

    for hr in candidate_h_ratios:
        score, box = _eval_hr(hr)
        if score > best_score and box is not None:
            best_score = score
            best_box = box
            best_hr = hr
            if best_score >= 0.992 and hr == 1.0:
                break

    # Fine scale refinement around best_hr (+/- 0.03 in 0.005 steps)
    if best_box is not None and best_score < 0.992:
        for delta in (-0.025, -0.020, -0.015, -0.010, -0.005, 0.005, 0.010, 0.015, 0.020, 0.025):
            hr = max(0.35, min(1.0, best_hr + delta))
            score, box = _eval_hr(hr)
            if score > best_score and box is not None:
                best_score = score
                best_box = box
                best_hr = hr

    if best_box is None or best_score < 0.85:
        return (None, max(0.0, best_score))

    # Fine 1-pixel refinement in a small +/-10 px window at full source resolution
    x1, y1, x2, y2 = best_box
    cw, ch = x2 - x1, y2 - y1
    pad = 10
    rx1 = max(0, x1 - pad)
    ry1 = max(0, y1 - pad)
    rx2 = min(sw, x2 + pad)
    ry2 = min(sh, y2 + pad)

    if (rx2 - rx1) >= cw and (ry2 - ry1) >= ch:
        roi_gray = cv2.cvtColor(source_frame_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY)
        tmpl_exact = cv2.resize(exp_gray_full, (cw, ch), interpolation=cv2.INTER_AREA)
        res_fine = cv2.matchTemplate(roi_gray, tmpl_exact, cv2.TM_CCOEFF_NORMED)
        _min_v, fine_score, _min_loc, fine_loc = cv2.minMaxLoc(res_fine)
        if fine_score >= best_score - 0.02:
            fx1 = rx1 + int(fine_loc[0])
            fy1 = ry1 + int(fine_loc[1])
            best_box = (fx1, fy1, fx1 + cw, fy1 + ch)
            best_score = float(fine_score)

    return (best_box, best_score)


def read_image_unicode(path: Path) -> np.ndarray:
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not decode image: {path}")
    return img


def reconstruct_native_source(
    photo_path: Path,
    exported_bgr: np.ndarray,
    provenance_index: Optional[ProvenanceIndex] = None,
) -> ReconstructedSource:
    """Attempt to recover uncompressed native source frame (+ portrait crop) via CSV provenance.

    If the CSV report or original source video is unavailable, cleanly falls back to
    using the existing exported photograph (used_source_video=False).
    """
    eh, ew = exported_bgr.shape[:2]
    inferred_orient = "Portrait" if eh > ew else "Landscape"

    if provenance_index is None:
        return ReconstructedSource(
            bgr=exported_bgr,
            orientation=inferred_orient,
            used_source_video=False,
            note="Standalone JPEG enhancement (no provenance index)",
        )

    prov = provenance_index.lookup(photo_path)
    if prov is None:
        return ReconstructedSource(
            bgr=exported_bgr,
            orientation=inferred_orient,
            used_source_video=False,
            note="Standalone JPEG enhancement (no matching CSV provenance)",
        )

    if not prov.source_file.is_file():
        return ReconstructedSource(
            bgr=exported_bgr,
            orientation=prov.orientation or inferred_orient,
            used_source_video=False,
            provenance=prov,
            note=f"Source video offline ({prov.source_file.name}); enhancing exported JPEG",
        )

    try:
        decoded = redecode_exact_frames(prov.source_file, [(prov.frame_number, None)])
        frame_bgr = decoded.get(prov.frame_number)
    except Exception as exc:
        logger.warning("Single-frame re-decode failed for %s #%d: %s", prov.source_file, prov.frame_number, exc)
        frame_bgr = None

    if frame_bgr is None:
        return ReconstructedSource(
            bgr=exported_bgr,
            orientation=prov.orientation or inferred_orient,
            used_source_video=False,
            provenance=prov,
            note="Could not decode source frame; enhancing exported JPEG",
        )

    orient = prov.orientation or inferred_orient
    if orient.lower().startswith("p") or eh > ew:
        crop_box, conf = match_native_portrait_crop(frame_bgr, exported_bgr)
        if crop_box is not None and conf >= 0.85:
            x1, y1, x2, y2 = crop_box
            crop = frame_bgr[y1:y2, x1:x2].copy()
            return ReconstructedSource(
                bgr=crop,
                orientation="Portrait",
                used_source_video=True,
                provenance=prov,
                crop_box=crop_box,
                match_confidence=conf,
                note=(
                    f"Reconstructed native {crop.shape[1]}x{crop.shape[0]} crop from "
                    f"{prov.source_video_name} frame #{prov.frame_number} (match {conf*100:.1f}%)"
                ),
            )
        return ReconstructedSource(
            bgr=exported_bgr,
            orientation="Portrait",
            used_source_video=False,
            provenance=prov,
            match_confidence=conf,
            note="Portrait crop match uncertain; enhancing exported JPEG conservatively",
        )

    return ReconstructedSource(
        bgr=frame_bgr,
        orientation="Landscape",
        used_source_video=True,
        provenance=prov,
        crop_box=(0, 0, frame_bgr.shape[1], frame_bgr.shape[0]),
        match_confidence=1.0,
        note=(
            f"Reconstructed native {frame_bgr.shape[1]}x{frame_bgr.shape[0]} frame from "
            f"{prov.source_video_name} frame #{prov.frame_number}"
        ),
    )
