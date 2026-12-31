"""Automatic subject-aware smart portrait cropping (2:3 default) for wedding photography.

100% local OpenCV + NumPy. Zero generative reconstruction, zero stretching, zero black borders.
Uses detected face positions, head pose gaze lead room, torso/bridal-jewellery/hands/dupatta
saliency below the face, anti-face-slicing guards, and subject-aware saliency fallback when
no faces are detected (never blind center cropping).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from framepick.models_data import FaceMetrics


@dataclass
class PortraitCropDecision:
    """Result of smart portrait composition analysis for a single frame."""

    suitable: bool
    crop_box: Optional[tuple[int, int, int, int]]  # (x1, y1, x2, y2) in original pixels
    subject_center_x: float
    reason: str


def _exact_ratio_dims(
    src_w: int,
    src_h: int,
    aspect_ratio: tuple[int, int] = (2, 3),
) -> tuple[int, int]:
    """Return the largest integer (crop_w, crop_h) inside (src_w, src_h) matching exact aspect_ratio.

    Uses GCD-reduced integer multiples so crop_w * rh == crop_h * rw exactly for both
    even and odd source dimensions (never produces 1-2 px rounding drift such as 591x886 -> 2160x3238).
    """
    rw, rh = max(1, int(aspect_ratio[0])), max(1, int(aspect_ratio[1]))
    g = math.gcd(rw, rh)
    rw //= g
    rh //= g
    sw = max(1, int(src_w))
    sh = max(1, int(src_h))
    k = min(sw // rw, sh // rh)
    if k >= 1:
        return (k * rw, k * rh)
    # Fallback only for degenerate tiny frames smaller than (rw, rh)
    crop_h = sh
    crop_w = int(round(crop_h * (rw / float(rh))))
    if crop_w > sw:
        crop_w = sw
        crop_h = min(sh, max(1, int(round(crop_w * (rh / float(rw))))))
    return (max(1, crop_w), max(1, crop_h))


def _estimate_body_center_x(
    bgr: np.ndarray,
    face_cx: float,
    target_y2: int,
    search_half_w: float,
) -> Optional[float]:
    """Estimate horizontal center of torso, bridal jewellery, hands & dupatta below face(s)."""
    h, w = bgr.shape[:2]
    if target_y2 >= h - 24:
        return None

    scale = min(1.0, 480.0 / float(max(1, w)))
    if scale < 1.0:
        small = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = bgr
    sh, sw = small.shape[:2]

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Background color reference from outer left & right border strips
    strip = max(4, int(round(sw * 0.06)))
    border_pixels = np.concatenate(
        [lab[:, :strip, :].reshape(-1, 3), lab[:, sw - strip:, :].reshape(-1, 3)],
        axis=0,
    )
    bg_lab = np.median(border_pixels, axis=0)

    y_top = max(0, min(sh - 1, int(round(target_y2 * scale))))
    x_lo = max(0, int(round((face_cx - search_half_w) * scale)))
    x_hi = min(sw, int(round((face_cx + search_half_w) * scale)))
    if x_hi - x_lo < 12 or sh - y_top < 12:
        return None

    roi_lab = lab[y_top:sh, x_lo:x_hi, :]
    roi_gray = gray[y_top:sh, x_lo:x_hi]

    color_diff = np.linalg.norm(roi_lab - bg_lab.reshape(1, 1, 3), axis=2)
    gx = cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    # Normalize each map robustly
    c_max = float(np.percentile(color_diff, 98)) if color_diff.size else 1.0
    g_max = float(np.percentile(grad, 98)) if grad.size else 1.0
    if c_max < 8.0 and g_max < 15.0:
        return None

    c_norm = np.clip(color_diff / max(1.0, c_max), 0.0, 1.0)
    g_norm = np.clip(grad / max(1.0, g_max), 0.0, 1.0)

    # Combine color contrast (garments/dupatta/skin) + texture/edge energy (jewellery/embroidery/hands)
    sal = 0.58 * c_norm + 0.42 * g_norm

    # Gentle prior closer to face_cx so distant background guests don't pull the torso estimate
    xs_local = np.arange(x_lo, x_hi, dtype=np.float32)
    dist = np.abs(xs_local - face_cx * scale) / max(1.0, search_half_w * scale)
    prior = np.exp(-1.1 * (dist ** 2))
    col_weights = np.mean(sal, axis=0) * prior

    total_w = float(np.sum(col_weights))
    if total_w <= 1e-4:
        return None
    # Require meaningful body contrast vs background
    if float(np.max(col_weights)) < 0.08:
        return None

    body_cx_small = float(np.sum(xs_local * col_weights) / total_w)
    return body_cx_small / scale


def _saliency_crop_x(bgr: np.ndarray, crop_w: int) -> tuple[int, float]:
    """Find best horizontal crop window maximizing visual subject saliency (never blind center)."""
    h, w = bgr.shape[:2]
    scale = min(1.0, 320.0 / float(max(1, w)))
    if scale < 1.0:
        small = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = bgr
    sh, sw = small.shape[:2]

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    strip = max(4, int(round(sw * 0.05)))
    bg_pixels = np.concatenate(
        [lab[:, :strip, :].reshape(-1, 3), lab[:, sw - strip:, :].reshape(-1, 3)],
        axis=0,
    )
    bg_lab = np.median(bg_pixels, axis=0)
    color_dist = np.linalg.norm(lab - bg_lab.reshape(1, 1, 3), axis=2)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    edge_energy = 0.6 * grad + 0.4 * lap

    c_norm = np.clip(color_dist / max(1.0, float(np.percentile(color_dist, 99))), 0.0, 1.0)
    e_norm = np.clip(edge_energy / max(1.0, float(np.percentile(edge_energy, 99))), 0.0, 1.0)

    # Slight vertical band preference for primary subjects in wedding frames (0.12H .. 0.88H)
    yy = np.linspace(0.0, 1.0, sh, dtype=np.float32)
    v_weight = np.where((yy >= 0.12) & (yy <= 0.88), 1.0, 0.55).reshape(-1, 1)

    sal = (0.45 * c_norm + 0.45 * e_norm + 0.10 * v_weight) * v_weight
    col_energy = np.sum(sal, axis=0)

    win_w = max(1, min(sw, int(round(crop_w * scale))))
    if win_w >= sw:
        return (0, w * 0.5)

    # Sliding window sum via prefix integral
    csum = np.concatenate(([0.0], np.cumsum(col_energy, dtype=np.float64)))
    win_sums = csum[win_w:] - csum[:-win_w]
    best_x_small = int(np.argmax(win_sums))
    best_x = max(0, min(w - crop_w, int(round(best_x_small / scale))))
    return (best_x, best_x + crop_w * 0.5)


def _select_primary_face(faces: list[FaceMetrics], fw: int, fh: int) -> FaceMetrics:
    """Rank dominant subject by face area, sharpness, and mild centrality."""
    max_area = max(max(1.0, float(f.width * f.height)) for f in faces)
    max_sharp = max(1.0, max(f.raw_sharpness for f in faces))

    def key(f: FaceMetrics) -> float:
        cx, cy = f.center
        area_n = float(f.width * f.height) / max_area
        sharp_n = f.raw_sharpness / max_sharp
        dist = np.hypot((cx / max(1, fw)) - 0.5, (cy / max(1, fh)) - 0.45)
        cent_n = float(np.clip(1.0 - dist * 0.8, 0.3, 1.0))
        return 0.55 * area_n + 0.25 * sharp_n + 0.20 * cent_n

    return max(faces, key=key)


def _slices_face(face: FaceMetrics, x1: int, x2: int) -> bool:
    """Return True if a crop boundary cuts through the face horizontally."""
    fx1, _fy1, fx2, _fy2 = face.bbox
    if fx2 <= x1 or fx1 >= x2:
        return False  # completely outside crop
    if fx1 >= x1 and fx2 <= x2:
        return False  # completely inside crop
    return True


def _fits_primary_without_slicing(
    primary: FaceMetrics,
    other_fg: list[FaceMetrics],
    crop_w: int,
    img_w: int,
) -> Optional[int]:
    """Check if any clean placement keeps primary face safe without slicing any other fg face."""
    px1, _py1, px2, _py2 = primary.bbox
    pw = max(1, px2 - px1)
    side_pad = min(int(round(0.45 * pw)), max(0, (crop_w - pw) // 2))
    lo = max(0, px2 + side_pad - crop_w)
    hi = min(img_w - crop_w, px1 - side_pad)
    if lo > hi:
        return None
    ideal = int(round((px1 + px2) * 0.5 - crop_w * 0.5))
    candidates = [max(lo, min(hi, ideal))]
    # Also test slight shifts hugging each boundary away from nearby faces
    for step in np.linspace(lo, hi, num=17):
        candidates.append(int(round(step)))
    candidates.sort(key=lambda x: abs(x - ideal))
    for cx1 in candidates:
        cx2 = cx1 + crop_w
        if all(not _slices_face(of, cx1, cx2) for of in other_fg):
            return cx1
    return None


def compute_smart_portrait_crop(
    bgr: np.ndarray,
    faces: list[FaceMetrics],
    mode: str = "Portrait",
    aspect_ratio: tuple[int, int] = (2, 3),
    allow_fallback_on_wide_group: bool = False,
) -> PortraitCropDecision:
    """Compute an intelligent, aspect-exact portrait crop around the main wedding subject(s).

    Preserves complete head, hair/veil, bridal jewellery, hands, dupatta, and body wherever possible.
    Returns `suitable=False` when a wide group shot cannot be cropped cleanly without slicing faces
    (unless `allow_fallback_on_wide_group=True`).
    """
    h, w = bgr.shape[:2]
    if h <= 0 or w <= 0:
        return PortraitCropDecision(False, None, 0.0, "invalid_frame")

    # Already portrait frame: preserve full vertical subject with exact aspect ratio crop if needed
    if h > w:
        crop_w, crop_h = _exact_ratio_dims(w, h, aspect_ratio)
        if faces:
            fg = [f for f in faces if f.is_foreground] or faces
            cx = float(np.mean([f.center[0] for f in fg]))
            cy = float(np.mean([f.center[1] for f in fg]))
        else:
            cx, cy = w * 0.5, h * 0.5
        x1 = max(0, min(w - crop_w, int(round(cx - crop_w * 0.5))))
        y1 = max(0, min(h - crop_h, int(round(cy - crop_h * 0.5))))
        return PortraitCropDecision(True, (x1, y1, x1 + crop_w, y1 + crop_h), cx, "already_portrait")

    crop_w, crop_h = _exact_ratio_dims(w, h, aspect_ratio)
    fg_faces = [f for f in faces if f.is_foreground] if faces else []
    active_faces = fg_faces if fg_faces else list(faces or [])

    # No faces detected: subject-aware saliency horizontal positioning (never blind center!)
    if not active_faces:
        x1, cx = _saliency_crop_x(bgr, crop_w)
        return PortraitCropDecision(True, (x1, 0, x1 + crop_w, crop_h), cx, "saliency")

    # Compute union of active foreground faces
    ux1 = min(f.bbox[0] for f in active_faces)
    uy1 = min(f.bbox[1] for f in active_faces)
    ux2 = max(f.bbox[2] for f in active_faces)
    uy2 = max(f.bbox[3] for f in active_faces)
    union_w = max(1, ux2 - ux1)
    avg_fw = float(np.mean([max(1, f.width) for f in active_faces]))

    # Wide group suitability guard: avoid slicing people in half during Both-mode auto export
    if len(active_faces) >= 3 and union_w > crop_w * 0.92 and not allow_fallback_on_wide_group:
        primary = _select_primary_face(active_faces, w, h)
        others = [f for f in active_faces if f is not primary]
        clean_x1 = _fits_primary_without_slicing(primary, others, crop_w, w)
        if clean_x1 is None:
            return PortraitCropDecision(
                suitable=False,
                crop_box=None,
                subject_center_x=float(np.mean([f.center[0] for f in active_faces])),
                reason="wide_group_unsuitable",
            )
        target_faces = [primary]
    elif union_w + 0.90 * avg_fw <= crop_w:
        # Solo subject or close couple fits cleanly with shoulder/earring breathing room
        target_faces = active_faces
    else:
        # Focus on dominant primary subject + any neighbor face that fits comfortably inside crop_w
        primary = _select_primary_face(active_faces, w, h)
        target_faces = [primary]
        t_x1, t_x2 = primary.bbox[0], primary.bbox[2]
        others_sorted = sorted(
            [f for f in active_faces if f is not primary],
            key=lambda f: abs(f.center[0] - primary.center[0]),
        )
        for nf in others_sorted:
            nx1 = min(t_x1, nf.bbox[0])
            nx2 = max(t_x2, nf.bbox[2])
            nf_pad = 0.45 * max(avg_fw, float(nf.width))
            if (nx2 - nx1) + nf_pad * 2.0 <= crop_w:
                target_faces.append(nf)
                t_x1, t_x2 = nx1, nx2

    # Compute target cluster bounds
    tx1 = min(f.bbox[0] for f in target_faces)
    ty1 = min(f.bbox[1] for f in target_faces)
    tx2 = max(f.bbox[2] for f in target_faces)
    ty2 = max(f.bbox[3] for f in target_faces)
    target_span_w = max(1, tx2 - tx1)
    target_fw = float(np.mean([max(1, f.width) for f in target_faces]))
    target_fh = float(np.mean([max(1, f.height) for f in target_faces]))
    face_cx = (tx1 + tx2) * 0.5

    # Estimate torso / bridal jewellery / hands / dupatta horizontal center below face(s)
    search_half_w = max(target_span_w * 2.2, target_fw * 3.0)
    body_cx = _estimate_body_center_x(bgr, face_cx, ty2, search_half_w)

    # Subtle gaze / head-yaw lead room so facing direction feels balanced like a wedding portrait
    yaws = [f.head_yaw_deg for f in target_faces if f.head_yaw_deg is not None]
    gaze_lead = 0.0
    if yaws:
        mean_yaw = float(np.mean(yaws))
        if abs(mean_yaw) > 8.0:
            # Clamp lead room to +/- 0.15 * face_w
            gaze_lead = float(np.clip((mean_yaw / 45.0) * 0.18, -0.15, 0.15)) * target_fw

    if body_cx is not None:
        anchor_x = 0.68 * face_cx + 0.24 * body_cx + 0.08 * (face_cx + gaze_lead)
        reason_base = "couple+body" if len(target_faces) >= 2 else "face+body"
    else:
        anchor_x = face_cx + gaze_lead
        reason_base = "couple" if len(target_faces) >= 2 else "face"

    x1 = max(0, min(w - crop_w, int(round(anchor_x - crop_w * 0.5))))

    # Hard safety guard: keep complete target face(s) + side margins (hair/earrings/veil) inside crop
    side_pad = min(0.55 * target_fw, max(0.0, (crop_w - target_span_w) * 0.45))
    min_allowed_x1 = max(0, int(round(tx2 + side_pad - crop_w)))
    max_allowed_x1 = min(w - crop_w, int(round(tx1 - side_pad)))
    if min_allowed_x1 <= max_allowed_x1:
        x1 = max(min_allowed_x1, min(max_allowed_x1, x1))
    else:
        x1 = max(0, min(w - crop_w, int(round(face_cx - crop_w * 0.5))))

    # Anti-face-slice nudge for any non-target foreground face clipped on left/right crop border
    non_targets = [f for f in active_faces if f not in target_faces]
    for nt in non_targets:
        if not _slices_face(nt, x1, x1 + crop_w):
            continue
        nfx1, _nfy1, nfx2, _nfy2 = nt.bbox
        # Try nudging right to exclude left-edge clipped face
        cand_right = nfx2 + 4
        if cand_right <= max_allowed_x1 and not any(_slices_face(o, cand_right, cand_right + crop_w) for o in target_faces):
            x1 = cand_right
            continue
        # Try nudging left to exclude right-edge clipped face
        cand_left = nfx1 - crop_w - 4
        if cand_left >= min_allowed_x1 and not any(_slices_face(o, cand_left, cand_left + crop_w) for o in target_faces):
            x1 = cand_left

    x1 = max(0, min(w - crop_w, int(x1)))

    # Vertical framing: preserve complete head, jewellery, hands, dupatta, and body
    y1 = 0
    y2 = crop_h
    if target_fh < 0.13 * h and ty1 > 2.2 * target_fh and (ty1 + 5.5 * target_fh) < h:
        # Subject is distant with excessive empty headroom: gently tighten vertical crop (still exact 2:3)
        tight_h = max(int(round(h * 0.82)), int(round(target_fh * 6.5)))
        tight_h = min(h, tight_h)
        tight_w, tight_h = _exact_ratio_dims(w, tight_h, aspect_ratio)
        ideal_y1 = max(0, int(round(ty1 - 1.1 * target_fh)))
        max_y1 = max(0, min(h - tight_h, int(round(ty1 - 0.85 * target_fh))))
        y1 = min(ideal_y1, max_y1)
        y2 = y1 + tight_h
        # Recenter horizontally around anchor_x with tightened width
        new_x1 = max(0, min(w - tight_w, int(round(anchor_x - tight_w * 0.5))))
        new_min = max(0, int(round(tx2 + side_pad - tight_w)))
        new_max = min(w - tight_w, int(round(tx1 - side_pad)))
        if new_min <= new_max:
            new_x1 = max(new_min, min(new_max, new_x1))
        x1 = new_x1
        crop_w = tight_w

    return PortraitCropDecision(
        suitable=True,
        crop_box=(int(x1), int(y1), int(x1 + crop_w), int(y2)),
        subject_center_x=float(anchor_x),
        reason=reason_base,
    )
