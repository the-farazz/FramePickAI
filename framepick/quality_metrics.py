"""Original-resolution sharpness, noise compensation, motion stability, and exposure metrics."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Fast Immerkaer noise standard deviation estimator on a grayscale patch."""
    h, w = gray.shape[:2]
    if h < 12 or w < 12:
        return 0.0
    kernel = np.array(
        [[1, -2, 1], [-2, 4, -2], [1, -2, 1]],
        dtype=np.float32,
    )
    conv = cv2.filter2D(gray.astype(np.float32), -1, kernel)
    sigma = float(np.sum(np.abs(conv))) * np.sqrt(0.5 * np.pi) / (6.0 * max(1, (w - 2) * (h - 2)))
    return max(0.0, sigma)


def compute_patch_sharpness(
    bgr_or_gray: np.ndarray,
    compensate_noise: bool = True,
) -> tuple[float, float, float, float]:
    """Compute Laplacian variance, Tenengrad gradient energy, noise sigma, and combined sharpness.

    Always call on original-resolution crops for facial sharpness.
    """
    gray = _to_gray(bgr_or_gray)
    h, w = gray.shape[:2]
    if h < 10 or w < 10:
        return (0.0, 0.0, 0.0, 0.0)

    noise_sigma = estimate_noise_sigma(gray) if compensate_noise else 0.0
    # Mild Gaussian guard prevents sensor grain from inflating sharpness without losing focus detail
    if noise_sigma > 3.5:
        work = cv2.GaussianBlur(gray, (3, 3), 0.7)
    else:
        work = cv2.GaussianBlur(gray, (3, 3), 0.4) if noise_sigma > 1.8 else gray

    lap = cv2.Laplacian(work, cv2.CV_32F, ksize=3)
    lap_var = float(np.var(lap))

    gx = cv2.Sobel(work, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(work, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag2 = gx * gx + gy * gy
    tenengrad = float(np.mean(grad_mag2))

    if compensate_noise and noise_sigma > 0.5:
        # Subtract approximate noise variance contribution so noisy shadows don't outrank clean focus
        noise_var_est = (noise_sigma ** 2) * 4.5
        lap_var = max(0.0, lap_var - noise_var_est)
        tenengrad = max(0.0, tenengrad - noise_var_est * 3.0)

    # Combine Laplacian variance (fine detail) + scaled Tenengrad (edge contrast)
    # Use log-stable compression only later in normalization; here keep linear-ish physical metric
    combined = 0.55 * lap_var + 0.45 * (tenengrad * 0.20)
    return (lap_var, tenengrad, noise_sigma, max(0.0, combined))


def compute_face_and_eye_sharpness(
    full_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    left_eye_box: Optional[tuple[int, int, int, int]] = None,
    right_eye_box: Optional[tuple[int, int, int, int]] = None,
) -> tuple[float, float, float, float, float]:
    """Compute original-resolution facial sharpness and eye-region sharpness.

    Returns (face_lap, face_tenengrad, eye_sharpness, noise_sigma, combined_raw_sharpness).
    """
    fh, fw = full_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(fw - 1, int(x1)))
    y1 = max(0, min(fh - 1, int(y1)))
    x2 = max(x1 + 1, min(fw, int(x2)))
    y2 = max(y1 + 1, min(fh, int(y2)))

    face_crop = full_bgr[y1:y2, x1:x2]
    if face_crop.size == 0 or face_crop.shape[0] < 16 or face_crop.shape[1] < 16:
        return (0.0, 0.0, 0.0, 0.0, 0.0)

    # Slight inset to focus on facial features rather than hair/background corners
    ch, cw = face_crop.shape[:2]
    ix = int(cw * 0.08)
    iy = int(ch * 0.08)
    inner = face_crop[iy:ch - iy, ix:cw - ix] if (cw > 32 and ch > 32) else face_crop
    lap_var, tenengrad, noise_sigma, face_sharp = compute_patch_sharpness(inner, compensate_noise=True)

    # Mild face-size normalization: very tiny faces naturally have slightly different variance density
    face_dim = float(min(cw, ch))
    size_factor = float(np.clip((face_dim / 140.0) ** 0.15, 0.78, 1.18))
    face_sharp *= size_factor

    eye_scores: list[float] = []
    for ebox in (left_eye_box, right_eye_box):
        if not ebox:
            continue
        ex1, ey1, ex2, ey2 = ebox
        ex1 = max(0, min(fw - 1, int(ex1)))
        ey1 = max(0, min(fh - 1, int(ey1)))
        ex2 = max(ex1 + 1, min(fw, int(ex2)))
        ey2 = max(ey1 + 1, min(fh, int(ey2)))
        ecrop = full_bgr[ey1:ey2, ex1:ex2]
        if ecrop.shape[0] >= 10 and ecrop.shape[1] >= 14:
            _, _, _, es = compute_patch_sharpness(ecrop, compensate_noise=True)
            eye_scores.append(es)

    if eye_scores:
        # Favor the sharper eye slightly so a slight 3/4 turn doesn't overly penalize the far eye
        eye_scores.sort(reverse=True)
        eye_sharp = float(0.65 * eye_scores[0] + 0.35 * eye_scores[-1]) if len(eye_scores) == 2 else eye_scores[0]
        combined = 0.55 * face_sharp + 0.45 * eye_sharp
    else:
        eye_sharp = face_sharp
        combined = face_sharp

    return (lap_var, tenengrad, eye_sharp, noise_sigma, max(0.0, combined))


def compute_global_and_central_metrics(full_bgr: np.ndarray) -> tuple[float, float, float]:
    """Compute global sharpness, central-region sharpness, and texture/detail density.

    Used for Details mode and as fallback when no faces exist in frame.
    """
    gray = _to_gray(full_bgr)
    h, w = gray.shape[:2]
    # Downscale mildly only for speed on 4K+; keep 1080p full resolution for central crop
    scale = 1.0 if w <= 1920 else (1920.0 / w)
    if scale < 1.0:
        small = cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = gray

    _, _, _, global_sharp = compute_patch_sharpness(small, compensate_noise=True)

    sh, sw = small.shape[:2]
    cx1, cx2 = int(sw * 0.2), int(sw * 0.8)
    cy1, cy2 = int(sh * 0.2), int(sh * 0.8)
    central = small[cy1:cy2, cx1:cx2]
    _, _, _, central_sharp = compute_patch_sharpness(central, compensate_noise=True)

    # Texture/detail density via Canny edge ratio on central region
    edges = cv2.Canny(central, 60, 150)
    edge_ratio = float(np.mean(edges > 0))
    detail_density = float(np.clip(edge_ratio / 0.14, 0.0, 1.0))

    return (global_sharp, central_sharp, detail_density)


def compute_background_sharpness(
    full_bgr: np.ndarray,
    foreground_boxes: list[tuple[int, int, int, int]],
) -> float:
    """Estimate sharpness of the background outside foreground face boxes (decoration guard)."""
    gray = _to_gray(full_bgr)
    h, w = gray.shape[:2]
    scale = min(1.0, 960.0 / max(1, w))
    if scale < 1.0:
        g = cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        g = gray

    gh, gw = g.shape[:2]
    mask = np.ones((gh, gw), dtype=np.uint8)
    for x1, y1, x2, y2 in foreground_boxes:
        pad_x = int((x2 - x1) * 0.5)
        pad_y = int((y2 - y1) * 0.5)
        mx1 = max(0, int((x1 - pad_x) * scale))
        my1 = max(0, int((y1 - pad_y) * scale))
        mx2 = min(gw, int((x2 + pad_x) * scale))
        my2 = min(gh, int((y2 + pad_y) * scale))
        mask[my1:my2, mx1:mx2] = 0

    bg_pixels = int(np.sum(mask))
    if bg_pixels < 1000:
        return 0.0

    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    bg_vals = lap[mask == 1]
    return float(np.var(bg_vals))


def compute_exposure_score(
    bgr: np.ndarray,
    bbox: Optional[tuple[int, int, int, int]] = None,
) -> tuple[float, float]:
    """Evaluate exposure quality (0..1) and mean luminance (0..255).

    Penalizes blown highlights (>250) and crushed shadows (<12).
    """
    if bbox is not None:
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(x1 + 1, min(w, int(x2)))
        y2 = max(y1 + 1, min(h, int(y2)))
        patch = bgr[y1:y2, x1:x2]
    else:
        h, w = bgr.shape[:2]
        scale = min(1.0, 640.0 / max(1, w))
        patch = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale)))) if scale < 1.0 else bgr

    if patch.size == 0:
        return (0.5, 128.0)

    gray = _to_gray(patch)
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))
    clip_high = float(np.mean(gray >= 250))
    clip_low = float(np.mean(gray <= 12))

    # Ideal face/skin-tone luminance tends toward ~105-175; scene slightly lower (~95-155)
    target = 138.0 if bbox is not None else 125.0
    dist = abs(mean_luma - target) / 120.0
    luma_score = float(np.clip(1.0 - dist * 0.85, 0.0, 1.0))

    # Mild contrast bonus
    contrast_score = float(np.clip(std_luma / 52.0, 0.2, 1.0))
    clip_penalty = float(np.clip(1.0 - (clip_high * 2.5 + clip_low * 1.4), 0.15, 1.0))

    score = (0.55 * luma_score + 0.20 * contrast_score + 0.25) * clip_penalty
    return (float(np.clip(score, 0.0, 1.0)), mean_luma)


def compute_motion_stability(
    prev_thumb_gray: Optional[np.ndarray],
    curr_thumb_gray: np.ndarray,
    prev_fg_boxes: list[tuple[int, int, int, int]],
    curr_fg_boxes: list[tuple[int, int, int, int]],
    frame_width: int,
) -> tuple[float, float]:
    """Estimate frame-to-frame motion stability (0..1, 1=still) and raw mean pixel diff."""
    if prev_thumb_gray is None or prev_thumb_gray.shape != curr_thumb_gray.shape:
        return (0.75, 0.0)

    diff = float(np.mean(cv2.absdiff(prev_thumb_gray, curr_thumb_gray)))
    global_stability = float(np.clip(1.0 - diff / 28.0, 0.0, 1.0))

    # If foreground subjects exist in both frames, also track nearest-center displacement
    if prev_fg_boxes and curr_fg_boxes and frame_width > 0:
        displacements = []
        prev_centers = [((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5) for b in prev_fg_boxes]
        for b in curr_fg_boxes:
            cx, cy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
            dists = [np.hypot(cx - px, cy - py) for px, py in prev_centers]
            displacements.append(min(dists) / float(frame_width))
        med_disp = float(np.median(displacements))
        subject_stability = float(np.clip(1.0 - med_disp / 0.035, 0.0, 1.0))
        return (0.45 * global_stability + 0.55 * subject_stability, diff)

    return (global_stability, diff)


def compute_dhash(gray_img: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash)."""
    resized = cv2.resize(gray_img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def compute_phash(gray_img: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit perceptual DCT hash (pHash)."""
    resized = cv2.resize(gray_img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    block = dct[:hash_size, :hash_size]
    med = float(np.median(block[1:, 1:])) if block.size > 4 else float(np.median(block))
    bits = (block > med).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def compute_fast_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Fast grayscale SSIM between two same-size uint8 thumbnails."""
    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_AREA)
    a = img_a.astype(np.float32)
    b = img_b.astype(np.float32)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_a = cv2.GaussianBlur(a, (7, 7), 1.5)
    mu_b = cv2.GaussianBlur(b, (7, 7), 1.5)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu_a2
    sig_b2 = cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu_b2
    sig_ab = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu_ab
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.clip(np.mean(num / (den + 1e-6)), 0.0, 1.0))

