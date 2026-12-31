"""Two-pass heuristic frame scoring with shot normalization and group face-count protection.

Note: Scores are honest 0-100 ranking heuristics used to order frames within a video —
they are NOT calibrated accuracy percentages.
"""

from __future__ import annotations

import numpy as np

from framepick.auto_classifier import blend_scoring_weights
from framepick.config import MODE_AUTO, ExtractionConfig
from framepick.models_data import FrameMetrics, SceneSegment


def _aggregate_frame_face_signals(frame: FrameMetrics, mode: str) -> None:
    """Populate per-frame foreground face aggregates before cross-frame normalization."""
    frame.total_faces = len(frame.faces)
    fg = [f for f in frame.faces if f.is_foreground]
    frame.foreground_faces = len(fg)

    if not fg:
        frame.raw_face_sharpness = 0.0
        frame.camera_facing_score = 0.0
        frame.head_facing_score = 0.0
        frame.gaze_score = None
        frame.eyes_open_score = 0.0
        frame.eyes_open_count = 0
        frame.eyes_partial_count = 0
        frame.eyes_closed_count = 0
        frame.eyes_uncertain_count = 0
        frame.natural_expression_score = 0.0
        frame.focus_miss_penalty = 1.0
        return

    # Weight by sqrt(area) so main closer subjects count more than slightly farther ones
    # while still keeping everyone important in Couple / Family Group modes.
    weights = np.array([max(0.01, float(np.sqrt(max(1e-6, f.area_ratio)))) for f in fg], dtype=np.float32)
    weights /= float(np.sum(weights))

    # Sharpness: blend weighted mean and weakest foreground subject for groups
    sharp_vals = np.array([f.raw_sharpness for f in fg], dtype=np.float32)
    w_sharp = float(np.sum(sharp_vals * weights))
    if mode in ("Couple", "Family Group") and len(fg) >= 2:
        min_sharp = float(np.min(sharp_vals))
        frame.raw_face_sharpness = 0.72 * w_sharp + 0.28 * min_sharp
    else:
        frame.raw_face_sharpness = w_sharp

    # Background decoration focus-miss guard:
    # If background is markedly sharper than foreground faces (and faces aren't sharp), apply penalty
    if frame.background_sharpness > 0 and frame.raw_face_sharpness > 0:
        # Compare Laplacian variance ratios roughly
        fg_lap = float(np.sum([f.face_laplacian * float(w) for f, w in zip(fg, weights)]))
        if fg_lap < 35.0 and frame.background_sharpness > max(65.0, fg_lap * 3.0):
            frame.focus_miss_penalty = 0.72
        elif fg_lap < 60.0 and frame.background_sharpness > fg_lap * 4.0:
            frame.focus_miss_penalty = 0.85
        else:
            frame.focus_miss_penalty = 1.0
    else:
        frame.focus_miss_penalty = 1.0

    # Eyes status counts & score
    open_c = partial_c = closed_c = unc_c = 0
    eye_scores = []
    for f in fg:
        if f.eye_status == "open":
            open_c += 1
        elif f.eye_status == "partial":
            partial_c += 1
        elif f.eye_status == "closed":
            closed_c += 1
        else:
            unc_c += 1
        # Dampen uncertain eye predictions slightly toward neutral 0.50 rather than extreme 0/1
        adj = f.eye_open_score * f.eye_confidence + 0.50 * (1.0 - f.eye_confidence)
        eye_scores.append(adj)

    frame.eyes_open_count = open_c
    frame.eyes_partial_count = partial_c
    frame.eyes_closed_count = closed_c
    frame.eyes_uncertain_count = unc_c
    mean_eye = float(np.sum(np.array(eye_scores) * weights))
    # Extra group penalty if any foreground subject clearly has closed eyes
    if mode in ("Couple", "Family Group"):
        closed_ratio = closed_c / float(len(fg))
        frame.eyes_open_score = float(np.clip(mean_eye * (1.0 - 0.35 * closed_ratio), 0.0, 1.0))
    else:
        frame.eyes_open_score = float(np.clip(mean_eye, 0.0, 1.0))

    # Head direction & gaze
    frame.head_facing_score = float(np.sum([f.head_facing_score * float(w) for f, w in zip(fg, weights)]))
    frame.camera_facing_score = float(np.sum([f.camera_facing_score * float(w) for f, w in zip(fg, weights)]))
    gaze_vals = [(f.gaze_camera_score, float(w)) for f, w in zip(fg, weights) if f.gaze_camera_score is not None]
    if gaze_vals:
        gsum_w = sum(w for _, w in gaze_vals)
        frame.gaze_score = sum(g * w for g, w in gaze_vals) / max(1e-6, gsum_w)
    else:
        frame.gaze_score = None

    # Expression
    frame.natural_expression_score = float(
        np.sum([f.natural_expression_score * float(w) for f, w in zip(fg, weights)])
    )

    # Exposure blend (favor face exposure over background exposure)
    face_exp = float(np.sum([f.face_exposure_score * float(w) for f, w in zip(fg, weights)]))
    frame.exposure_score = 0.70 * face_exp + 0.30 * frame.exposure_score


def score_frames(frames: list[FrameMetrics], config: ExtractionConfig) -> None:
    """Normalize sharpness within video/shots, enforce group face-count protection, and rank."""
    if not frames:
        return

    mode = config.mode
    weights = config.effective_weights()

    for fr in frames:
        _aggregate_frame_face_signals(fr, mode)

    # Robust 5th–95th percentile sharpness normalization within comparable frames
    if mode == "Details":
        raw_vals = np.array([fr.central_sharpness * 0.65 + fr.global_sharpness * 0.35 for fr in frames], dtype=np.float32)
    else:
        face_raw = np.array([fr.raw_face_sharpness for fr in frames if fr.foreground_faces > 0], dtype=np.float32)
        if face_raw.size >= 3:
            p_low = float(np.percentile(face_raw, 5))
            p_high = float(np.percentile(face_raw, 95))
            raw_vals = None
        else:
            raw_vals = np.array([fr.central_sharpness * 0.65 + fr.global_sharpness * 0.35 for fr in frames], dtype=np.float32)
            p_low = float(np.percentile(raw_vals, 5)) if raw_vals.size else 0.0
            p_high = float(np.percentile(raw_vals, 95)) if raw_vals.size else 1.0

    if raw_vals is not None:
        p_low = float(np.percentile(raw_vals, 5)) if raw_vals.size else 0.0
        p_high = float(np.percentile(raw_vals, 95)) if raw_vals.size else 1.0

    span = max(1e-3, p_high - p_low)

    # Global fallback normalization range
    glob_vals = np.array([fr.central_sharpness * 0.65 + fr.global_sharpness * 0.35 for fr in frames], dtype=np.float32)
    gp_low = float(np.percentile(glob_vals, 5)) if glob_vals.size else 0.0
    gp_high = float(np.percentile(glob_vals, 95)) if glob_vals.size else 1.0
    g_span = max(1e-3, gp_high - gp_low)

    # Temporal expected foreground face count (for Family Group / Couple)
    timestamps = np.array([fr.timestamp_sec for fr in frames], dtype=np.float32)
    fg_counts = np.array([fr.foreground_faces for fr in frames], dtype=np.float32)
    half_win = 2.5  # seconds

    for i, fr in enumerate(frames):
        if mode == "Details":
            s_raw = fr.central_sharpness * 0.65 + fr.global_sharpness * 0.35
            fr.sharpness_score = float(np.clip((s_raw - gp_low) / g_span, 0.0, 1.0))
            fr.expected_foreground_faces = 0
            fr.missing_face_penalty = 1.0
            score01 = (
                weights["facial_sharpness"] * fr.sharpness_score
                + weights["camera_facing"] * fr.detail_density
                + weights["motion_stability"] * fr.motion_stability_score
                + weights["exposure_quality"] * fr.exposure_score
            )
            fr.total_score = float(np.clip(score01 * 100.0, 0.0, 100.0))
            continue

        # Face-based modes
        if fr.foreground_faces > 0:
            if face_raw.size >= 3:
                fr.sharpness_score = float(np.clip((fr.raw_face_sharpness - p_low) / span, 0.0, 1.0))
            else:
                g_s = float(np.clip((fr.central_sharpness * 0.65 + fr.global_sharpness * 0.35 - gp_low) / g_span, 0.0, 1.0))
                fr.sharpness_score = g_s

            # Sliding-window expected face count
            t = timestamps[i]
            in_win = (timestamps >= t - half_win) & (timestamps <= t + half_win)
            win_counts = fg_counts[in_win]
            win_pos = win_counts[win_counts > 0]
            if win_pos.size > 0:
                n_exp = int(round(float(np.percentile(win_pos, 80))))
            else:
                n_exp = fr.foreground_faces
            if mode == "Couple":
                n_exp = max(n_exp, min(2, int(np.max(win_counts)) if win_counts.size else 1))
            fr.expected_foreground_faces = max(1, n_exp)

            if mode in ("Family Group", "Couple") and fr.foreground_faces < fr.expected_foreground_faces:
                ratio = fr.foreground_faces / float(fr.expected_foreground_faces)
                fr.missing_face_penalty = float(np.clip(ratio ** 1.5, 0.20, 1.0))
            else:
                fr.missing_face_penalty = 1.0

            base01 = (
                weights["facial_sharpness"] * fr.sharpness_score
                + weights["camera_facing"] * fr.camera_facing_score
                + weights["eyes_open"] * fr.eyes_open_score
                + weights["motion_stability"] * fr.motion_stability_score
                + weights["natural_expression"] * fr.natural_expression_score
                + weights["exposure_quality"] * fr.exposure_score
            )
            # Mild bonus for capturing the full expected group in Family Group mode
            group_bonus = 1.0
            if mode == "Family Group" and fr.foreground_faces >= fr.expected_foreground_faces and fr.expected_foreground_faces >= 3:
                group_bonus = 1.04

            final01 = base01 * fr.focus_miss_penalty * fr.missing_face_penalty * group_bonus
            fr.total_score = float(np.clip(final01 * 100.0, 0.0, 100.0))
        else:
            # No foreground face detected in a face-oriented mode: keep much lower than real face shots
            # so empty transitions never outrank actual photographs of people.
            g_s = float(np.clip((fr.central_sharpness * 0.65 + fr.global_sharpness * 0.35 - gp_low) / g_span, 0.0, 1.0))
            fr.sharpness_score = g_s
            fr.expected_foreground_faces = 0
            fr.missing_face_penalty = 0.35
            fallback01 = 0.55 * g_s + 0.25 * fr.motion_stability_score + 0.20 * fr.exposure_score
            fr.total_score = float(np.clip(fallback01 * 35.0, 0.0, 35.0))

    # Assign 1-based sharpness rank across analyzed frames
    order = sorted(
        range(len(frames)),
        key=lambda k: (
            1 if (mode != "Details" and frames[k].foreground_faces > 0) else 0,
            frames[k].raw_face_sharpness if (mode != "Details" and frames[k].foreground_faces > 0) else frames[k].central_sharpness,
        ),
        reverse=True,
    )
    for rank, idx in enumerate(order, start=1):
        frames[idx].sharpness_rank = rank


def score_frames_by_scenes(
    frames: list[FrameMetrics],
    scenes: list[SceneSegment],
    config: ExtractionConfig,
) -> None:
    """Score frames dynamically per detected scene segment in Auto Detect mode.

    Applies each segment's primary mode + contextual modifiers (Candid, Movement),
    normalizes sharpness within each scene so distinct scenes compete fairly,
    and uses conservative balanced scoring for uncertain segments.
    """
    if not frames:
        return
    if not scenes:
        score_frames(frames, config)
        return

    by_scene: dict[int, list[FrameMetrics]] = {}
    for fr in frames:
        by_scene.setdefault(fr.scene_number, []).append(fr)

    for seg in scenes:
        seg_frames = by_scene.get(seg.scene_number, [])
        if not seg_frames:
            continue

        prim = seg.primary_mode
        weights = blend_scoring_weights(prim, seg.modifiers)
        is_details = prim == "Details"
        is_balanced = prim == "Balanced"

        for fr in seg_frames:
            _aggregate_frame_face_signals(fr, prim)

        glob_vals = np.array(
            [fr.central_sharpness * 0.65 + fr.global_sharpness * 0.35 for fr in seg_frames],
            dtype=np.float32,
        )
        gp_low = float(np.percentile(glob_vals, 5)) if glob_vals.size else 0.0
        gp_high = float(np.percentile(glob_vals, 95)) if glob_vals.size else 1.0
        g_span = max(1e-3, gp_high - gp_low)

        face_raw = np.array([fr.raw_face_sharpness for fr in seg_frames if fr.foreground_faces > 0], dtype=np.float32)
        if not is_details and face_raw.size >= 2:
            p_low = float(np.percentile(face_raw, 5))
            p_high = float(np.percentile(face_raw, 95))
            span = max(1e-3, p_high - p_low)
        else:
            p_low, p_high, span = gp_low, gp_high, g_span

        timestamps = np.array([fr.timestamp_sec for fr in seg_frames], dtype=np.float32)
        fg_counts = np.array([fr.foreground_faces for fr in seg_frames], dtype=np.float32)
        half_win = 2.0

        for i, fr in enumerate(seg_frames):
            g_s = float(np.clip((fr.central_sharpness * 0.65 + fr.global_sharpness * 0.35 - gp_low) / g_span, 0.0, 1.0))

            if is_details:
                fr.sharpness_score = g_s
                fr.expected_foreground_faces = 0
                fr.missing_face_penalty = 1.0
                score01 = (
                    weights["facial_sharpness"] * fr.sharpness_score
                    + weights["camera_facing"] * fr.detail_density
                    + weights["motion_stability"] * fr.motion_stability_score
                    + weights["exposure_quality"] * fr.exposure_score
                )
                fr.total_score = float(np.clip(score01 * 100.0, 0.0, 100.0))
                continue

            if fr.foreground_faces > 0:
                if face_raw.size >= 2:
                    fr.sharpness_score = float(np.clip((fr.raw_face_sharpness - p_low) / span, 0.0, 1.0))
                else:
                    fr.sharpness_score = g_s

                t = timestamps[i]
                in_win = (timestamps >= t - half_win) & (timestamps <= t + half_win)
                win_pos = fg_counts[in_win]
                win_pos = win_pos[win_pos > 0]
                if win_pos.size > 0:
                    n_exp = int(round(float(np.percentile(win_pos, 80))))
                else:
                    n_exp = max(1, seg.foreground_subject_count)
                if prim == "Couple":
                    n_exp = max(n_exp, 2)
                elif prim == "Family Group":
                    n_exp = max(n_exp, seg.foreground_subject_count)
                fr.expected_foreground_faces = max(1, n_exp)

                if prim in ("Couple", "Family Group") and fr.foreground_faces < fr.expected_foreground_faces:
                    ratio = fr.foreground_faces / float(fr.expected_foreground_faces)
                    fr.missing_face_penalty = float(np.clip(ratio ** 1.5, 0.20, 1.0))
                else:
                    fr.missing_face_penalty = 1.0

                base01 = (
                    weights["facial_sharpness"] * fr.sharpness_score
                    + weights["camera_facing"] * fr.camera_facing_score
                    + weights["eyes_open"] * fr.eyes_open_score
                    + weights["motion_stability"] * fr.motion_stability_score
                    + weights["natural_expression"] * fr.natural_expression_score
                    + weights["exposure_quality"] * fr.exposure_score
                )
                group_bonus = 1.0
                if prim == "Family Group" and fr.foreground_faces >= fr.expected_foreground_faces and fr.expected_foreground_faces >= 3:
                    group_bonus = 1.04

                final01 = base01 * fr.focus_miss_penalty * fr.missing_face_penalty * group_bonus
                fr.total_score = float(np.clip(final01 * 100.0, 0.0, 100.0))
            else:
                # No face in a face or uncertain balanced scene: keep conservative & lower than face shots
                fr.sharpness_score = g_s
                fr.expected_foreground_faces = 0
                fr.missing_face_penalty = 0.55 if is_balanced else 0.35
                cap = 55.0 if is_balanced else 35.0
                fallback01 = 0.50 * g_s + 0.25 * fr.motion_stability_score + 0.25 * fr.exposure_score
                fr.total_score = float(np.clip(fallback01 * cap, 0.0, cap))

    # Global 1-based sharpness rank across all analyzed frames
    order = sorted(
        range(len(frames)),
        key=lambda k: (
            1 if frames[k].foreground_faces > 0 else 0,
            frames[k].raw_face_sharpness if frames[k].foreground_faces > 0 else frames[k].central_sharpness,
        ),
        reverse=True,
    )
    for rank, idx in enumerate(order, start=1):
        frames[idx].sharpness_rank = rank

