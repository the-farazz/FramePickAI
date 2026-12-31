"""Intelligent offline Smart Auto photography mode classifier and dynamic scene segmenter.

Reuses existing YuNet + MediaPipe FaceMetrics, sharpness, motion, detail_density,
exposure, and perceptual hashes — zero extra AI models and zero redundant decoding.

Never uses filenames or folder names as classification inputs.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from framepick.config import MODE_AUTO, MODE_WEIGHTS, normalize_weights
from framepick.models_data import FaceMetrics, FrameMetrics, SceneSegment


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def select_prominent_foreground_faces(
    faces: list[FaceMetrics],
    frame_width: int,
    frame_height: int,
    manual_roi: Optional[tuple[float, float, float, float]] = None,
) -> list[FaceMetrics]:
    """Identify primary foreground subjects while rejecting background guests & edge fragments.

    Evaluates:
      - Relative face size vs dominant subject
      - Facial sharpness (in shallow DoF wedding lenses, background guests are markedly softer)
      - Subject positioning / centrality
      - Boundary clipping (partial faces cut off at frame edges)
      - Detection confidence & landmark presence
    """
    if not faces:
        return []

    fw = max(1, int(frame_width))
    fh = max(1, int(frame_height))

    if manual_roi is not None:
        rx1, ry1, rx2, ry2 = manual_roi[0] * fw, manual_roi[1] * fh, manual_roi[2] * fw, manual_roi[3] * fh
        chosen = [f for f in faces if (rx1 <= f.center[0] <= rx2 and ry1 <= f.center[1] <= ry2)]
        return chosen

    # Step 1: Drop very weak phantom detections & tiny clipped border fragments
    valid: list[FaceMetrics] = []
    for f in faces:
        if f.width <= 0 or f.height <= 0:
            continue
        # Low-confidence YuNet-only false detections
        if not f.has_landmarks and f.confidence < 0.60:
            continue
        # Extremely tiny distant faces (< 0.16% of frame area) are almost always background guests
        if f.area_ratio < 0.0016:
            continue
        x1, y1, x2, y2 = f.bbox
        on_edge = (x1 <= fw * 0.012) or (x2 >= fw * 0.988) or (y1 <= fh * 0.010) or (y2 >= fh * 0.990)
        # Reject small/partial faces clipped at the boundary
        if on_edge and f.area_ratio < 0.015:
            continue
        valid.append(f)

    if not valid:
        return []

    max_dim = max(max(f.width, f.height) for f in valid)
    max_sharp = max((f.raw_sharpness for f in valid), default=0.0)
    if max_dim <= 0:
        return []

    scored: list[tuple[FaceMetrics, float, float, float, float]] = []
    for f in valid:
        cx, cy = f.center
        nx = cx / float(fw)
        ny = cy / float(fh)
        dx = abs(nx - 0.5)
        dy = abs(ny - 0.44)
        centrality = float(np.clip(1.0 - math.hypot(dx, dy) * 0.85, 0.20, 1.0))

        rel_size = max(f.width, f.height) / float(max_dim)
        rel_sharp = (f.raw_sharpness / max_sharp) if max_sharp >= 25.0 else 1.0

        # Penalize edge-clipped faces slightly in prominence
        x1, y1, x2, y2 = f.bbox
        edge_mult = 0.78 if (x1 <= fw * 0.025 or x2 >= fw * 0.975 or y1 <= fh * 0.02) else 1.0

        prominence = rel_size * (0.62 + 0.22 * centrality + 0.16 * min(1.0, rel_sharp)) * edge_mult
        scored.append((f, rel_size, rel_sharp, centrality, prominence))

    scored.sort(key=lambda item: item[4], reverse=True)

    dom_face = scored[0][0]
    dom_area = dom_face.area_ratio
    selected: list[FaceMetrics] = [dom_face]

    for f, rel_size, rel_sharp, centrality, prominence in scored[1:]:
        # Background guest rejection:
        # 1. Require stronger relative scale so guests behind the main subject(s) do not
        #    flip Portrait into Couple or Couple into Family Group.
        size_thresh = 0.60 if dom_area >= 0.04 else 0.55
        if rel_size < size_thresh:
            continue

        # 2. Sharpness depth-of-field check: softer bokeh background heads are ignored.
        if max_sharp >= 75.0 and rel_sharp < 0.35 and rel_size < 0.80:
            continue

        # 3. Transient landmark-less background detections must be large and confident.
        if not f.has_landmarks and (rel_size < 0.72 or f.confidence < 0.72):
            continue

        # 4. Very peripheral low-prominence faces
        if centrality < 0.35 and rel_size < 0.68:
            continue

        if prominence >= 0.42:
            selected.append(f)

    # Sort left-to-right for stable positional analysis
    selected.sort(key=lambda f: f.center[0])
    return selected


def apply_prominent_foreground_flags(
    frame: FrameMetrics,
    frame_width: int,
    frame_height: int,
    manual_roi: Optional[tuple[float, float, float, float]] = None,
) -> list[FaceMetrics]:
    """Update `is_foreground` flags on frame.faces using intelligent foreground selection."""
    fg = select_prominent_foreground_faces(frame.faces, frame_width, frame_height, manual_roi=manual_roi)
    fg_ids = {id(f) for f in fg}
    for f in frame.faces:
        f.is_foreground = id(f) in fg_ids
    frame.foreground_faces = len(fg)
    frame.total_faces = len(frame.faces)
    return fg


@dataclass
class FrameAutoEvidence:
    """Lightweight per-frame visual signals for Auto Detect scene classification."""

    fg_count: int
    primary_candidate: str       # "Portrait", "Couple", "Family Group", "Details", "NoFace"
    details_evidence: float      # 0..1 visual evidence that this is an intentional Details shot
    candid_evidence: float       # 0..1 evidence of candid laughter / mutual interaction
    movement_evidence: float     # 0..1 evidence of active subject movement / walking / twirling
    quality_signal: float        # 0..1 whether frame has clear visual signal
    avg_face_center_x: float = 0.5
    avg_face_center_y: float = 0.5


def extract_frame_evidence(
    frame: FrameMetrics,
    frame_width: int,
    frame_height: int,
    prev_fg_center: Optional[tuple[float, float]] = None,
    manual_roi: Optional[tuple[float, float, float, float]] = None,
) -> FrameAutoEvidence:
    """Compute lightweight visual classification evidence directly from existing FrameMetrics."""
    fw = max(1, int(frame_width or frame.frame_width or 1920))
    fh = max(1, int(frame_height or frame.frame_height or 1080))
    fg = apply_prominent_foreground_flags(frame, fw, fh, manual_roi=manual_roi)
    n_fg = len(fg)

    # 1. Details visual evidence (ONLY when supported by actual sharp, textured, exposed close-up content)
    # A missing face alone NEVER triggers Details mode.
    sharp_ok = float(np.clip((frame.central_sharpness - 25.0) / 140.0, 0.0, 1.0))
    detail_ok = float(np.clip((frame.detail_density - 0.10) / 0.25, 0.0, 1.0))
    exp_ok = float(np.clip((frame.exposure_score - 0.25) / 0.45, 0.0, 1.0))
    stab_ok = float(np.clip((frame.motion_stability_score - 0.35) / 0.45, 0.0, 1.0))
    details_ev = 0.0
    if n_fg == 0 and frame.central_sharpness >= 32.0 and frame.detail_density >= 0.12 and frame.exposure_score >= 0.25:
        details_ev = float(np.clip(0.38 * sharp_ok + 0.37 * detail_ok + 0.15 * exp_ok + 0.10 * stab_ok, 0.0, 1.0))

    if n_fg == 1:
        primary = "Portrait"
    elif n_fg == 2:
        primary = "Couple"
    elif n_fg >= 3:
        primary = "Family Group"
    elif details_ev >= 0.42:
        primary = "Details"
    else:
        primary = "NoFace"

    # 2. Candid evidence (natural smiles/laughter, emotional interaction, subjects looking at each other)
    candid_ev = 0.0
    avg_cx, avg_cy = 0.5, 0.5
    if fg:
        avg_cx = float(np.mean([f.center[0] / float(fw) for f in fg]))
        avg_cy = float(np.mean([f.center[1] / float(fh) for f in fg]))

        mean_smile = float(np.mean([f.smile_score for f in fg]))
        mean_expr = float(np.mean([f.natural_expression_score for f in fg]))
        mean_cam = float(np.mean([f.camera_facing_score for f in fg]))

        # Mutual gaze / looking toward each other (e.g. left subject facing right, right subject facing left)
        mutual_interaction = 0.0
        if len(fg) >= 2:
            yaws = [f.head_yaw_deg for f in fg if f.head_yaw_deg is not None]
            if len(yaws) >= 2:
                # Leftmost face turned toward right or rightmost face turned toward left, or strong opposing yaws
                left_yaw, right_yaw = yaws[0], yaws[-1]
                if (left_yaw * right_yaw < 0 and abs(left_yaw - right_yaw) >= 24.0) or (
                    abs(left_yaw) >= 18.0 and abs(right_yaw) >= 18.0 and mean_cam < 0.72
                ):
                    mutual_interaction = 0.55

        # Strong natural smile/laughter or unposed expressive look away from camera
        smile_sig = float(np.clip((mean_smile - 0.30) / 0.45, 0.0, 1.0))
        expr_sig = float(np.clip((mean_expr - 0.52) / 0.35, 0.0, 1.0))
        off_cam_natural = 0.35 if (mean_cam < 0.72 and (mean_smile >= 0.25 or mean_expr >= 0.52)) else 0.0

        candid_ev = float(np.clip(0.50 * smile_sig + 0.30 * expr_sig + mutual_interaction + off_cam_natural, 0.0, 1.0))

    # 3. Movement evidence (walking, bridal entrance, twirling, significant subject displacement)
    motion_instab = float(np.clip((0.76 - frame.motion_stability_score) / 0.42, 0.0, 1.0))
    diff_sig = float(np.clip((frame.frame_diff_mean - 10.0) / 22.0, 0.0, 1.0))
    center_shift = 0.0
    if prev_fg_center is not None and fg:
        disp = math.hypot(avg_cx - prev_fg_center[0], avg_cy - prev_fg_center[1])
        center_shift = float(np.clip((disp - 0.015) / 0.06, 0.0, 1.0))
    movement_ev = float(np.clip(0.45 * motion_instab + 0.35 * diff_sig + 0.20 * center_shift, 0.0, 1.0))

    quality_sig = 0.9 if n_fg > 0 else (0.75 if details_ev >= 0.42 else 0.20)
    return FrameAutoEvidence(
        fg_count=n_fg,
        primary_candidate=primary,
        details_evidence=details_ev,
        candid_evidence=candid_ev,
        movement_evidence=movement_ev,
        quality_signal=quality_sig,
        avg_face_center_x=avg_cx,
        avg_face_center_y=avg_cy,
    )


def blend_scoring_weights(primary_mode: str, modifiers: list[str]) -> dict[str, float]:
    """Combine existing proven scoring profiles for a segment's primary mode + modifiers."""
    if primary_mode in MODE_WEIGHTS and primary_mode != MODE_AUTO:
        base = dict(MODE_WEIGHTS[primary_mode])
    else:
        base = dict(MODE_WEIGHTS[MODE_AUTO])

    if primary_mode == "Details" or not modifiers:
        return normalize_weights(base)

    active_mods = [m for m in modifiers if m in ("Candid", "Movement")]
    if not active_mods:
        return normalize_weights(base)

    if len(active_mods) == 1:
        mod_w = MODE_WEIGHTS[active_mods[0]]
        blended = {k: 0.65 * base[k] + 0.35 * mod_w[k] for k in base}
    else:
        c_w = MODE_WEIGHTS["Candid"]
        m_w = MODE_WEIGHTS["Movement"]
        blended = {k: 0.55 * base[k] + 0.225 * c_w[k] + 0.225 * m_w[k] for k in base}

    return normalize_weights(blended)


def _format_profile_name(primary: str, modifiers: list[str], uncertain: bool = False) -> str:
    label = f"{primary} + {' + '.join(modifiers)}" if modifiers else primary
    if uncertain and "(Uncertain)" not in label:
        return f"{label} (Uncertain)"
    return label


class LiveAutoDetector:
    """Lightweight O(1) online scene tracker for real-time GUI Auto Detect display.

    Uses time-based rolling window, hysteresis, and minimum hold duration so behavior
    is consistent across 24/25/30/50/60 FPS while reacting promptly to hard visual cuts.
    Exposes `is_provisional` and `pending_mode` while a transition awaits confirmation.
    """

    def __init__(
        self,
        window_size: Optional[int] = None,
        switch_confirm: Optional[int] = None,
        *,
        window_sec: float = 0.80,
        switch_confirm_sec: float = 0.90,
        min_hold_sec: float = 1.10,
        fps: Optional[float] = None,
    ) -> None:
        self._explicit_window_size = max(3, int(window_size)) if window_size is not None else None
        self._explicit_switch_confirm = max(2, int(switch_confirm)) if switch_confirm is not None else None
        self._window_sec = max(0.25, float(window_sec))
        self._switch_confirm_sec = max(0.20, float(switch_confirm_sec))
        self._min_hold_sec = max(0.0, float(min_hold_sec))
        self._fps = float(fps) if (fps is not None and fps > 0) else None
        self._window: deque[tuple[float, FrameAutoEvidence]] = deque(
            maxlen=self._explicit_window_size
        )
        self._prev_center: Optional[tuple[float, float]] = None
        self._prev_dhash: Optional[int] = None
        self._prev_phash: Optional[int] = None

        self.current_primary: str = ""
        self.current_modifiers: list[str] = []
        self.current_subjects: int = 0
        self.current_confidence: str = "Low"
        self.current_uncertain: bool = False
        self.current_scene_number: int = 1
        self.is_provisional: bool = False
        self.pending_mode: str = ""

        self._last_switch_ts: Optional[float] = None
        self._pending_primary: Optional[str] = None
        self._pending_start_ts: Optional[float] = None
        self._pending_streak: int = 0
        self._last_ts: Optional[float] = None

    @property
    def display_mode(self) -> str:
        if not self.current_primary:
            return "Analyzing..."
        return _format_profile_name(self.current_primary, self.current_modifiers, self.current_uncertain)

    def update(
        self,
        frame: FrameMetrics,
        frame_width: int,
        frame_height: int,
        manual_roi: Optional[tuple[float, float, float, float]] = None,
    ) -> None:
        ev = extract_frame_evidence(
            frame,
            frame_width=frame_width,
            frame_height=frame_height,
            prev_fg_center=self._prev_center,
            manual_roi=manual_roi,
        )
        if ev.fg_count > 0:
            self._prev_center = (ev.avg_face_center_x, ev.avg_face_center_y)

        ts = float(frame.timestamp_sec)
        has_advancing_ts = (self._last_ts is None) or (ts > self._last_ts + 1e-6)
        self._last_ts = ts

        hard_cut = False
        if self._prev_dhash is not None and self._prev_phash is not None:
            hard_cut = (
                _hamming(frame.dhash, self._prev_dhash) >= 22
                and _hamming(frame.phash, self._prev_phash) >= 20
            )
        self._prev_dhash = frame.dhash
        self._prev_phash = frame.phash

        if hard_cut:
            # Start fresh shot context immediately on real camera cuts
            self._window.clear()
        self._window.append((ts, ev))

        # Prune rolling window strictly by time duration (FPS-invariant)
        if self._explicit_window_size is None and len(self._window) > 3:
            cutoff = ts - self._window_sec
            while len(self._window) > 3 and self._window[0][0] < cutoff:
                self._window.popleft()

        win = [item[1] for item in self._window]
        face_evs = [w for w in win if w.fg_count > 0]
        if face_evs and len(face_evs) >= max(1, int(len(win) * 0.35)):
            counts = Counter(w.primary_candidate for w in face_evs)
            candidate_primary, top_hits = counts.most_common(1)[0]
            consistency = top_hits / float(len(win))
            fg_med = int(round(float(np.median([w.fg_count for w in face_evs]))))
        else:
            det_evs = [w for w in win if w.primary_candidate == "Details"]
            if len(det_evs) >= max(2, int(len(win) * 0.55)):
                candidate_primary = "Details"
                consistency = len(det_evs) / float(len(win))
                fg_med = 0
            else:
                candidate_primary = self.current_primary or "Balanced"
                consistency = 0.30
                fg_med = 0

        # Time-based hysteresis + minimum hold duration (relaxed on hard visual cuts)
        if not self.current_primary or self.current_primary == "Balanced":
            self.current_primary = candidate_primary
            self._last_switch_ts = ts
            self._pending_primary = None
            self._pending_start_ts = None
            self._pending_streak = 0
            self.is_provisional = False
            self.pending_mode = ""
        elif candidate_primary != self.current_primary:
            if candidate_primary == self._pending_primary:
                self._pending_streak += 1
            else:
                self._pending_primary = candidate_primary
                self._pending_start_ts = ts
                self._pending_streak = 1

            pending_dur = (ts - self._pending_start_ts) if self._pending_start_ts is not None else 0.0
            held_dur = (ts - self._last_switch_ts) if self._last_switch_ts is not None else self._min_hold_sec

            if hard_cut:
                req_dur = min(0.35, self._switch_confirm_sec * 0.40)
                hold_ok = True
                self._window_cut_active = True
            else:
                req_dur = self._switch_confirm_sec
                hold_ok = held_dur >= self._min_hold_sec
                if self._pending_streak == 1:
                    self._window_cut_active = False
                elif getattr(self, "_window_cut_active", False):
                    req_dur = min(0.35, self._switch_confirm_sec * 0.40)
                    hold_ok = True

            frame_ok = (
                self._pending_streak >= self._explicit_switch_confirm
                if self._explicit_switch_confirm is not None
                else (self._pending_streak >= 2 if not has_advancing_ts else True)
            )
            dur_ok = (pending_dur >= req_dur) if (self._explicit_switch_confirm is None) else (pending_dur >= req_dur or not has_advancing_ts)

            if dur_ok and frame_ok and hold_ok:
                self.current_primary = candidate_primary
                self.current_scene_number += 1
                self._last_switch_ts = ts
                self._pending_primary = None
                self._pending_start_ts = None
                self._pending_streak = 0
                self._window_cut_active = False
                self.is_provisional = False
                self.pending_mode = ""
            else:
                self.is_provisional = True
                self.pending_mode = candidate_primary
        else:
            self._pending_primary = None
            self._pending_start_ts = None
            self._pending_streak = 0
            self._window_cut_active = False
            self.is_provisional = False
            self.pending_mode = ""

        # Contextual modifiers over rolling window
        mods: list[str] = []
        if self.current_primary in ("Portrait", "Couple", "Family Group"):
            avg_candid = float(np.mean([w.candid_evidence for w in face_evs])) if face_evs else 0.0
            avg_move = float(np.mean([w.movement_evidence for w in win]))
            if avg_candid >= 0.42:
                mods.append("Candid")
            if avg_move >= 0.46:
                mods.append("Movement")

        self.current_modifiers = mods
        self.current_subjects = fg_med

        if self.current_primary == "Balanced" or consistency < 0.45:
            self.current_confidence = "Low"
            self.current_uncertain = True
        elif consistency >= 0.72 and len(win) >= 4:
            self.current_confidence = "High"
            self.current_uncertain = False
        else:
            self.current_confidence = "Medium"
            self.current_uncertain = False


def segment_video_scenes(
    frames: list[FrameMetrics],
    frame_width: int = 1920,
    frame_height: int = 1080,
    manual_roi: Optional[tuple[float, float, float, float]] = None,
) -> list[SceneSegment]:
    """Segment an analyzed video into sustained visual scenes with dynamic photography modes.

    Handles:
      - Multi-scene wedding clips (e.g. Portrait -> Couple -> Family Group -> Couple + Candid)
      - Temporary face-detection dropouts / occlusions (bridged without spurious switches)
      - Background guests (filtered by prominence & sharpness)
      - Short clips (< 4 seconds) gracefully without over-fragmentation
      - Uncertain footage (applies balanced conservative profile & flags uncertainty honestly)
    """
    if not frames:
        return []

    n = len(frames)
    fw = frame_width or frames[0].frame_width or 1920
    fh = frame_height or frames[0].frame_height or 1080

    # Step 1: Collect lightweight evidence for every analyzed frame
    evidences: list[FrameAutoEvidence] = []
    prev_center: Optional[tuple[float, float]] = None
    for fr in frames:
        ev = extract_frame_evidence(
            fr,
            frame_width=fw,
            frame_height=fh,
            prev_fg_center=prev_center,
            manual_roi=manual_roi,
        )
        if ev.fg_count > 0:
            prev_center = (ev.avg_face_center_x, ev.avg_face_center_y)
        evidences.append(ev)

    timestamps = [float(fr.timestamp_sec) for fr in frames]
    total_dur = max(0.0, timestamps[-1] - timestamps[0])
    pos_dts = [timestamps[k] - timestamps[k - 1] for k in range(1, n) if timestamps[k] > timestamps[k - 1]]
    frame_dt = float(np.median(pos_dts)) if pos_dts else 0.0

    # Detect hard visual camera cuts once via perceptual hash jumps
    hard_cuts: set[int] = set()
    shot_id: list[int] = [0] * n
    cur_shot = 0
    for idx in range(1, n):
        is_cut = (
            _hamming(frames[idx].dhash, frames[idx - 1].dhash) >= 22
            and _hamming(frames[idx].phash, frames[idx - 1].phash) >= 20
        )
        if is_cut:
            hard_cuts.add(idx)
            cur_shot += 1
        shot_id[idx] = cur_shot

    # Step 2: Time-based bridging of temporary face-detection dropouts (<= 1.10s) inside same shot
    raw_labels = [ev.primary_candidate for ev in evidences]
    bridged = list(raw_labels)
    i = 0
    while i < n:
        if bridged[i] in ("NoFace", "Details"):
            j = i
            while j < n and bridged[j] in ("NoFace", "Details"):
                j += 1
            crosses_cut = any(k in hard_cuts for k in range(max(1, i), min(n, j + 1)))
            gap_dur = (timestamps[min(j, n - 1)] - timestamps[max(0, i - 1)]) if n > 1 else 0.0
            left_lbl = bridged[i - 1] if i > 0 else None
            right_lbl = bridged[j] if j < n else None
            mean_det = float(np.mean([evidences[k].details_evidence for k in range(i, j)]))
            if (
                not crosses_cut
                and left_lbl in ("Portrait", "Couple", "Family Group")
                and right_lbl in ("Portrait", "Couple", "Family Group")
                and gap_dur <= 1.10
                and mean_det < 0.65
            ):
                fill = left_lbl if left_lbl == right_lbl else right_lbl
                for k in range(i, j):
                    bridged[k] = fill
            i = j
        else:
            i += 1

    # Step 3: Time-based temporal majority smoothing within the same hard-cut shot (FPS-invariant)
    smooth_half_sec = 0.28
    smoothed: list[str] = []
    lo_ptr = 0
    hi_ptr = 0
    for idx in range(n):
        t_cur = timestamps[idx]
        s_cur = shot_id[idx]
        while lo_ptr < idx and timestamps[lo_ptr] < t_cur - smooth_half_sec:
            lo_ptr += 1
        if hi_ptr < idx:
            hi_ptr = idx
        while hi_ptr + 1 < n and timestamps[hi_ptr + 1] <= t_cur + smooth_half_sec:
            hi_ptr += 1
        win_lbls = [
            bridged[k]
            for k in range(lo_ptr, hi_ptr + 1)
            if shot_id[k] == s_cur and bridged[k] != "NoFace"
        ]
        if win_lbls:
            smoothed.append(Counter(win_lbls).most_common(1)[0][0])
        else:
            smoothed.append(bridged[idx])

    # Step 4: Time-based contextual Schmitt-trigger hysteresis (reset cleanly on hard cuts)
    ctx_half_sec = 0.40
    candid_smooth: list[bool] = []
    move_smooth: list[bool] = []
    cand_state = False
    move_state = False
    c_lo = 0
    c_hi = 0
    for idx in range(n):
        if idx in hard_cuts:
            cand_state = False
            move_state = False
        t_cur = timestamps[idx]
        s_cur = shot_id[idx]
        while c_lo < idx and timestamps[c_lo] < t_cur - ctx_half_sec:
            c_lo += 1
        if c_hi < idx:
            c_hi = idx
        while c_hi + 1 < n and timestamps[c_hi + 1] <= t_cur + ctx_half_sec:
            c_hi += 1
        c_vals = [evidences[k].candid_evidence for k in range(c_lo, c_hi + 1) if shot_id[k] == s_cur]
        m_vals = [evidences[k].movement_evidence for k in range(c_lo, c_hi + 1) if shot_id[k] == s_cur]
        c_mean = float(np.mean(c_vals)) if c_vals else 0.0
        m_mean = float(np.mean(m_vals)) if m_vals else 0.0
        if not cand_state and c_mean >= 0.50:
            cand_state = True
        elif cand_state and c_mean <= 0.34:
            cand_state = False
        if not move_state and m_mean >= 0.52:
            move_state = True
        elif move_state and m_mean <= 0.36:
            move_state = False
        candid_smooth.append(cand_state)
        move_smooth.append(move_state)

    # Initial runs where (primary, candid_smooth) is constant and no hard cut occurs
    runs: list[list[int]] = [[0]]
    for idx in range(1, n):
        same_primary = smoothed[idx] == smoothed[idx - 1]
        same_candid = candid_smooth[idx] == candid_smooth[idx - 1]
        hard_cut = idx in hard_cuts
        if same_primary and same_candid and not hard_cut:
            runs[-1].append(idx)
        else:
            runs.append([idx])

    # Step 5: Shortest-first time-based hysteresis merge (removes legacy `len(indices) < 8` bug)
    min_soft_seg_sec = min(1.50, max(0.65, total_dur * 0.12)) if total_dur > 0 else 0.0
    min_cut_seg_sec = min(0.55, max(0.35, total_dur * 0.08)) if total_dur > 0 else 0.0
    min_seg_frames = 2 if n >= 6 else 1

    def _run_dur(indices: list[int]) -> float:
        if not indices:
            return 0.0
        if len(indices) == 1:
            return frame_dt
        return max(frame_dt, (timestamps[indices[-1]] - timestamps[indices[0]]) + frame_dt)

    def _is_cut_bounded(r_i: int) -> bool:
        start_cut = runs[r_i][0] in hard_cuts
        end_cut = (r_i + 1 < len(runs)) and (runs[r_i + 1][0] in hard_cuts)
        return start_cut or end_cut

    while len(runs) > 1:
        # Find the shortest run that violates its time/frame threshold
        merge_idx: Optional[int] = None
        merge_dur = float("inf")
        for r_i, indices in enumerate(runs):
            dur = _run_dur(indices)
            thresh = min_cut_seg_sec if _is_cut_bounded(r_i) else min_soft_seg_sec
            if (len(indices) < min_seg_frames) or (dur < thresh):
                if dur < merge_dur:
                    merge_dur = dur
                    merge_idx = r_i
        if merge_idx is None:
            break

        r_i = merge_idx
        indices = runs[r_i]
        cur_prim = smoothed[indices[0]]
        cur_shot_val = shot_id[indices[0]]
        neighbors: list[tuple[tuple[int, int, int], int]] = []
        for cand_i in (r_i - 1, r_i + 1):
            if 0 <= cand_i < len(runs):
                same_shot = 1 if shot_id[runs[cand_i][0]] == cur_shot_val else 0
                same_prim = 1 if smoothed[runs[cand_i][0]] == cur_prim else 0
                neighbors.append(((same_shot, same_prim, len(runs[cand_i])), cand_i))
        neighbors.sort(key=lambda item: item[0], reverse=True)
        target = neighbors[0][1]

        if target < r_i:
            runs[target].extend(indices)
        else:
            runs[target] = indices + runs[target]
        runs.pop(r_i)

    # Step 6: Build final SceneSegment objects & stamp metadata onto each frame
    segments: list[SceneSegment] = []
    for seg_num, indices in enumerate(runs, start=1):
        seg_evs = [evidences[k] for k in indices]
        seg_frames = [frames[k] for k in indices]

        face_evs = [e for e in seg_evs if e.fg_count > 0]
        face_ratio = len(face_evs) / float(len(seg_evs))
        det_evs = [e for e in seg_evs if e.primary_candidate == "Details"]
        det_ratio = len(det_evs) / float(len(seg_evs))

        uncertain = False
        reason = ""

        if face_ratio >= 0.35 and face_evs:
            prim_counts = Counter(e.primary_candidate for e in face_evs)
            primary, prim_hits = prim_counts.most_common(1)[0]
            consistency = prim_hits / float(len(seg_evs))
            fg_subj = int(round(float(np.median([e.fg_count for e in face_evs]))))
            # Enforce exact alignment between primary label and subject count
            if primary == "Portrait":
                fg_subj = max(1, min(1, fg_subj))
            elif primary == "Couple":
                fg_subj = max(2, fg_subj)
            elif primary == "Family Group":
                fg_subj = max(3, fg_subj)
        elif det_ratio >= 0.50:
            primary = "Details"
            consistency = det_ratio
            fg_subj = 0
        else:
            # Missing face alone must NOT force Details — use balanced conservative profile & flag uncertainty
            primary = "Balanced"
            consistency = 0.30
            fg_subj = 0
            uncertain = True
            reason = "No consistent foreground subjects or strong close-up detail evidence detected"

        modifiers: list[str] = []
        if primary in ("Portrait", "Couple", "Family Group") and face_evs:
            mean_candid = float(np.mean([e.candid_evidence for e in face_evs]))
            peak_candid = float(np.percentile([e.candid_evidence for e in face_evs], 80))
            mean_move = float(np.mean([e.movement_evidence for e in seg_evs]))
            if mean_candid >= 0.40 or peak_candid >= 0.58:
                modifiers.append("Candid")
            if mean_move >= 0.45:
                modifiers.append("Movement")

        if uncertain or consistency < 0.45:
            confidence = "Low"
            uncertain = True
            if not reason:
                reason = f"Mixed/inconsistent subject detection ({consistency*100:.0f}% frame agreement)"
        elif consistency >= 0.72 and len(seg_evs) >= 3:
            confidence = "High"
        else:
            confidence = "Medium"

        applied_profile = _format_profile_name(primary, modifiers, uncertain)
        seg = SceneSegment(
            scene_number=seg_num,
            start_frame=seg_frames[0].frame_index,
            end_frame=seg_frames[-1].frame_index,
            start_sec=seg_frames[0].timestamp_sec,
            end_sec=seg_frames[-1].timestamp_sec,
            primary_mode=primary,
            modifiers=modifiers,
            foreground_subject_count=fg_subj,
            confidence=confidence,
            uncertain=uncertain,
            uncertainty_reason=reason,
            applied_profile=applied_profile,
        )
        segments.append(seg)

        for fr in seg_frames:
            fr.scene_number = seg_num
            fr.detected_mode = seg.display_mode
            fr.applied_profile = applied_profile
            fr.classification_confidence = confidence
            fr.classification_uncertain = uncertain
            fr.scene_start_sec = seg.start_sec
            fr.scene_end_sec = seg.end_sec

    # Merge adjacent final segments that resolved to identical (primary, modifiers, uncertain)
    merged_segs: list[SceneSegment] = []
    for seg in segments:
        if (
            merged_segs
            and merged_segs[-1].primary_mode == seg.primary_mode
            and merged_segs[-1].modifiers == seg.modifiers
            and merged_segs[-1].uncertain == seg.uncertain
        ):
            prev = merged_segs[-1]
            prev.end_frame = seg.end_frame
            prev.end_sec = seg.end_sec
            prev.foreground_subject_count = max(prev.foreground_subject_count, seg.foreground_subject_count)
            # Re-stamp merged frames
            for fr in frames:
                if prev.start_frame <= fr.frame_index <= prev.end_frame:
                    fr.scene_number = prev.scene_number
                    fr.scene_start_sec = prev.start_sec
                    fr.scene_end_sec = prev.end_sec
        else:
            seg.scene_number = len(merged_segs) + 1
            for fr in frames:
                if seg.start_frame <= fr.frame_index <= seg.end_frame:
                    fr.scene_number = seg.scene_number
            merged_segs.append(seg)

    return merged_segs
