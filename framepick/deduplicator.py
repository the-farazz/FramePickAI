"""Duplicate and near-identical pose filtering using dHash, pHash, SSIM, landmarks & time."""

from __future__ import annotations

import numpy as np

from framepick.models_data import FrameMetrics, SceneSegment
from framepick.quality_metrics import compute_fast_ssim


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _pose_distance(a: FrameMetrics, b: FrameMetrics) -> float:
    """Measure meaningful pose/expression difference between foreground faces (0=same, 1+=distinct)."""
    fa = [f for f in a.faces if f.is_foreground and f.pose_feature is not None]
    fb = [f for f in b.faces if f.is_foreground and f.pose_feature is not None]
    if not fa or not fb:
        return 0.0

    # Compare dominant subject(s)
    k = min(len(fa), len(fb), 3)
    dists = []
    for i in range(k):
        pf_diff = float(np.linalg.norm(fa[i].pose_feature - fb[i].pose_feature))
        lm_diff = 0.0
        if fa[i].key_landmarks_norm is not None and fb[i].key_landmarks_norm is not None:
            if fa[i].key_landmarks_norm.shape == fb[i].key_landmarks_norm.shape:
                lm_diff = float(np.mean(np.linalg.norm(fa[i].key_landmarks_norm - fb[i].key_landmarks_norm, axis=1)))
        # Combine pose/expression vector delta + landmark displacement delta
        dists.append(pf_diff * 0.8 + lm_diff * 2.5)
    return float(np.mean(dists))


def are_near_duplicates(
    candidate: FrameMetrics,
    selected: FrameMetrics,
    min_time_sep_sec: float,
) -> bool:
    """Return True if candidate is visually too similar to an already selected photograph."""
    dt = abs(candidate.timestamp_sec - selected.timestamp_sec)

    dh = _hamming_distance(candidate.dhash, selected.dhash)
    ph = _hamming_distance(candidate.phash, selected.phash)
    pose_d = _pose_distance(candidate, selected)

    ssim = 0.0
    if candidate.thumb_gray is not None and selected.thumb_gray is not None:
        ssim = compute_fast_ssim(candidate.thumb_gray, selected.thumb_gray)

    # Hard near-identical visual duplicate regardless of elapsed time (e.g. frozen camera/tripod)
    if (ssim >= 0.965 or (dh <= 4 and ph <= 6)) and pose_d < 0.28:
        return True

    # Within configured minimum time separation: reject unless a meaningful pose/expression change occurred
    if dt < min_time_sep_sec:
        # Preserve genuine distinct expressions/poses even on a static tripod
        if pose_d >= 0.55 or (ssim < 0.78 and dh >= 12):
            return False
        return True

    # Beyond minimum separation, still reject clearly redundant identical frames
    if ssim >= 0.92 and dh <= 6 and ph <= 8 and pose_d < 0.36:
        return True

    return False


def select_distinct_frames(
    frames: list[FrameMetrics],
    num_best: int = 5,
    num_alternatives: int = 3,
    min_time_sep_sec: float = 1.5,
) -> tuple[list[FrameMetrics], list[FrameMetrics]]:
    """Greedy diversity selector returning (best_frames, alternative_frames).

    1. Ranks all frames by heuristic total_score descending.
    2. Selects up to `num_best` genuinely distinct frames honoring hashes, SSIM, pose & time spacing.
    3. Selects up to `num_alternatives` additional runner-up distinct frames.
    4. If a short clip cannot fill `num_best` under strict time separation, performs a gentle
       relaxed pass (halved separation, still blocking near-identical duplicates).
    """
    if not frames:
        return ([], [])

    ranked = sorted(frames, key=lambda f: f.total_score, reverse=True)
    selected_best: list[FrameMetrics] = []
    selected_ids: set[int] = set()

    # Pass 1: strict diversity filtering for Best Photos
    for fr in ranked:
        if len(selected_best) >= num_best:
            break
        if all(not are_near_duplicates(fr, s, min_time_sep_sec) for s in selected_best):
            selected_best.append(fr)
            selected_ids.add(fr.frame_index)

    # Pass 2: if very short clip didn't reach num_best, relax time spacing but keep visual duplicate guard
    if len(selected_best) < num_best:
        relaxed_sep = min_time_sep_sec * 0.4
        for fr in ranked:
            if len(selected_best) >= num_best:
                break
            if fr.frame_index in selected_ids:
                continue
            if all(not are_near_duplicates(fr, s, relaxed_sep) for s in selected_best):
                selected_best.append(fr)
                selected_ids.add(fr.frame_index)

    # Pass 3: Alternative frames (distinct from best & each other, slightly relaxed separation)
    selected_alts: list[FrameMetrics] = []
    alt_sep = max(0.35, min_time_sep_sec * 0.6)
    all_chosen = list(selected_best)
    for fr in ranked:
        if len(selected_alts) >= num_alternatives:
            break
        if fr.frame_index in selected_ids:
            continue
        if all(not are_near_duplicates(fr, s, alt_sep) for s in all_chosen):
            selected_alts.append(fr)
            all_chosen.append(fr)
            selected_ids.add(fr.frame_index)

    return (selected_best, selected_alts)


def select_distinct_frames_by_scenes(
    frames: list[FrameMetrics],
    scenes: list[SceneSegment],
    num_best: int = 5,
    num_alternatives: int = 3,
    min_time_sep_sec: float = 1.5,
    min_suitable_score: float = 20.0,
) -> tuple[list[FrameMetrics], list[FrameMetrics]]:
    """Scene-aware diversity selector for Auto Detect mode.

    - Strictly respects `num_best` across the entire video (never multiplies by scene count).
    - Prioritizes representing each meaningful distinct scene (Portrait, Couple, Family Group,
      Candid, Details, etc.) with its sharpest distinct photograph.
    - Prevents cross-scene duplicates and enforces `min_time_sep_sec`.
    - Never forces unsuitable frames below `min_suitable_score`; returns fewer photographs
      when insufficient suitable candidates exist.
    """
    if not frames or num_best <= 0:
        return ([], [])

    if not scenes or len(scenes) == 1:
        suitable = [f for f in frames if f.total_score >= min_suitable_score]
        if not suitable:
            return ([], [])
        return select_distinct_frames(
            suitable,
            num_best=num_best,
            num_alternatives=num_alternatives,
            min_time_sep_sec=min_time_sep_sec,
        )

    suitable_frames = [f for f in frames if f.total_score >= min_suitable_score]
    if not suitable_frames:
        return ([], [])

    by_scene: dict[int, list[FrameMetrics]] = {}
    for fr in suitable_frames:
        by_scene.setdefault(fr.scene_number, []).append(fr)
    for lst in by_scene.values():
        lst.sort(key=lambda f: f.total_score, reverse=True)

    # Order scenes: prioritize non-uncertain meaningful scenes with highest peak quality first
    ordered_scenes = [s for s in scenes if s.scene_number in by_scene]
    ordered_scenes.sort(
        key=lambda s: (
            0 if s.uncertain else 1,
            by_scene[s.scene_number][0].total_score,
        ),
        reverse=True,
    )

    selected_best: list[FrameMetrics] = []
    selected_ids: set[int] = set()

    # Round 1: Represent distinct detected mode categories first, then remaining meaningful scenes
    seen_modes: set[str] = set()
    primary_pass = []
    secondary_pass = []
    for s in ordered_scenes:
        mkey = s.display_mode.lower()
        if mkey not in seen_modes:
            seen_modes.add(mkey)
            primary_pass.append(s)
        else:
            secondary_pass.append(s)

    for seg in primary_pass + secondary_pass:
        if len(selected_best) >= num_best:
            break
        for fr in by_scene[seg.scene_number]:
            if fr.frame_index in selected_ids:
                continue
            if all(not are_near_duplicates(fr, s, min_time_sep_sec) for s in selected_best):
                selected_best.append(fr)
                selected_ids.add(fr.frame_index)
                break

    # Round 2: Fill remaining slots up to num_best with highest-quality globally distinct frames
    global_ranked = sorted(suitable_frames, key=lambda f: f.total_score, reverse=True)
    for fr in global_ranked:
        if len(selected_best) >= num_best:
            break
        if fr.frame_index in selected_ids:
            continue
        if all(not are_near_duplicates(fr, s, min_time_sep_sec) for s in selected_best):
            selected_best.append(fr)
            selected_ids.add(fr.frame_index)

    # Gentle relaxed-time fill if clip is very short (still blocks visual duplicates & unsuitable frames)
    if len(selected_best) < num_best:
        relaxed_sep = min_time_sep_sec * 0.4
        for fr in global_ranked:
            if len(selected_best) >= num_best:
                break
            if fr.frame_index in selected_ids:
                continue
            if all(not are_near_duplicates(fr, s, relaxed_sep) for s in selected_best):
                selected_best.append(fr)
                selected_ids.add(fr.frame_index)

    # Keep final best frames ordered by quality descending
    selected_best.sort(key=lambda f: f.total_score, reverse=True)

    # Alternatives: up to num_alternatives distinct runner-ups across scenes
    selected_alts: list[FrameMetrics] = []
    alt_sep = max(0.35, min_time_sep_sec * 0.6)
    all_chosen = list(selected_best)
    for fr in global_ranked:
        if len(selected_alts) >= num_alternatives:
            break
        if fr.frame_index in selected_ids:
            continue
        if all(not are_near_duplicates(fr, s, alt_sep) for s in all_chosen):
            selected_alts.append(fr)
            all_chosen.append(fr)
            selected_ids.add(fr.frame_index)

    return (selected_best, selected_alts)
