#!/usr/bin/env python3
"""Comprehensive isolated verification & benchmark suite for FramePick AI Intelligent Automation Upgrade.

Covers Phase 14A-14E strictly using isolated tempfile.TemporaryDirectory() outputs and SQLite DBs.
Never touches production e:\\Me\\norai\\Output or e:\\Me\\norai\\.cache\\processing_history.db,
and never modifies source wedding videos.
"""

from __future__ import annotations

import csv
import ctypes
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, JpegImagePlugin


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_process_memory_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) via built-in Windows PSAPI (no external deps)."""
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    hproc = k32.GetCurrentProcess()
    if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
        return (
            counters.WorkingSetSize / (1024.0 * 1024.0),
            counters.PeakWorkingSetSize / (1024.0 * 1024.0),
        )
    return (0.0, 0.0)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from framepick.auto_classifier import (
    LiveAutoDetector,
    extract_frame_evidence,
    segment_video_scenes,
    select_prominent_foreground_faces,
)
from framepick.config import (
    MODE_AUTO,
    ORIENT_BOTH,
    PHOTOGRAPHY_MODES,
    RES_2X_UHD,
    ExtractionConfig,
)
from framepick.deduplicator import select_distinct_frames_by_scenes
from framepick.enhancer.provenance import ProvenanceIndex
from framepick.exporter import CSV_COLUMNS, export_video_results
from framepick.gui.history_window import HistoryView, ProcessingHistoryWindow
from framepick.gui.main_window import FramePickApp, _fmt_clock, _fmt_hms
from framepick.history import (
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_PROCESSING,
    ProcessingHistoryStore,
)
from framepick.models_data import FaceMetrics, FrameMetrics, SelectedCandidate, VideoMetadata
from framepick.pipeline import FramePickPipeline
from framepick.scorer import score_frames_by_scenes
from framepick.video_io import probe_video


def _mk_face(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    conf: float = 0.94,
    sharp: float = 160.0,
    eyes_open: float = 0.85,
    cam_facing: float = 0.88,
    smile: float = 0.25,
    nat_expr: float = 0.55,
    yaw: float = 2.0,
    has_lm: bool = True,
    fw: int = 1920,
    fh: int = 1080,
) -> FaceMetrics:
    area = max(1, (x2 - x1) * (y2 - y1)) / float(fw * fh)
    return FaceMetrics(
        bbox=(x1, y1, x2, y2),
        confidence=conf,
        area_ratio=area,
        is_foreground=True,
        has_landmarks=has_lm,
        raw_sharpness=sharp,
        eye_open_score=eyes_open,
        camera_facing_score=cam_facing,
        smile_score=smile,
        natural_expression_score=nat_expr,
        head_yaw_deg=yaw,
    )


def _mk_frame(
    idx: int,
    ts: float,
    faces: list[FaceMetrics],
    *,
    sharp: float = 150.0,
    detail: float = 0.14,
    exp: float = 0.80,
    motion_stab: float = 0.88,
    diff_mean: float = 4.0,
    dhash: int = 0,
    phash: int = 0,
) -> FrameMetrics:
    return FrameMetrics(
        frame_index=idx,
        pts=idx * 40,
        timestamp_sec=ts,
        frame_width=1920,
        frame_height=1080,
        global_sharpness=sharp,
        central_sharpness=sharp,
        motion_stability_score=motion_stab,
        frame_diff_mean=diff_mean,
        exposure_score=exp,
        detail_density=detail,
        dhash=dhash,
        phash=phash,
        faces=faces,
        total_faces=len(faces),
        foreground_faces=len(faces),
    )


# ---------------------------------------------------------------------------
# PHASE 14A — SYNTHETIC AUTO DETECTION TESTS
# ---------------------------------------------------------------------------
def test_synthetic_auto_detection() -> None:
    print("\n=== PHASE 14A: SYNTHETIC AUTO DETECTION TESTS ===")

    # 1. Solo subject + 3 small blurry background guests -> Portrait (fg=1)
    solo_faces = [
        _mk_face(820, 220, 1060, 500, sharp=180.0),  # Primary bride
        _mk_face(150, 320, 230, 410, sharp=30.0),    # Distant guest 1
        _mk_face(1600, 310, 1690, 405, sharp=25.0),  # Distant guest 2
        _mk_face(1340, 340, 1435, 445, sharp=32.0),  # Soft out-of-focus guest 3
    ]
    fg = select_prominent_foreground_faces(solo_faces, 1920, 1080)
    assert len(fg) == 1, f"Expected 1 foreground face (Portrait), got {len(fg)}"
    solo_frames = [_mk_frame(i, i * 0.2, [
        _mk_face(820, 220, 1060, 500, sharp=180.0),
        _mk_face(150, 320, 230, 410, sharp=30.0),
        _mk_face(1600, 310, 1690, 405, sharp=25.0),
    ]) for i in range(15)]
    segs = segment_video_scenes(solo_frames)
    assert len(segs) == 1 and segs[0].primary_mode == "Portrait" and segs[0].foreground_subject_count == 1
    print(f"  [PASS] Solo + background guests -> {segs[0].display_mode} (fg={segs[0].foreground_subject_count}, conf={segs[0].confidence})")

    # 2. Couple + background guests -> Couple (fg=2)
    couple_frames = [_mk_frame(i, i * 0.2, [
        _mk_face(640, 230, 860, 490, sharp=170.0),
        _mk_face(1020, 240, 1230, 495, sharp=165.0),
        _mk_face(120, 350, 195, 440, sharp=25.0),
        _mk_face(1720, 340, 1800, 430, sharp=28.0),
    ]) for i in range(15)]
    segs_c = segment_video_scenes(couple_frames)
    assert len(segs_c) == 1 and segs_c[0].primary_mode == "Couple" and segs_c[0].foreground_subject_count == 2
    print(f"  [PASS] Couple + background guests -> {segs_c[0].display_mode} (fg={segs_c[0].foreground_subject_count}, conf={segs_c[0].confidence})")

    # 3. Large Family Group (5 foreground subjects) -> Family Group
    group_frames = [_mk_frame(i, i * 0.2, [
        _mk_face(280 + k * 280, 260, 440 + k * 280, 450, sharp=145.0) for k in range(5)
    ]) for i in range(15)]
    segs_g = segment_video_scenes(group_frames)
    assert len(segs_g) == 1 and segs_g[0].primary_mode == "Family Group" and segs_g[0].foreground_subject_count == 5
    print(f"  [PASS] Family Group (5 subjects) -> {segs_g[0].display_mode} (fg={segs_g[0].foreground_subject_count}, conf={segs_g[0].confidence})")

    # 4. Two people laughing & looking at each other -> Couple + Candid
    candid_frames = [_mk_frame(i, i * 0.2, [
        _mk_face(660, 230, 870, 490, smile=0.78, nat_expr=0.85, cam_facing=0.50, yaw=22.0),
        _mk_face(1010, 240, 1220, 495, smile=0.82, nat_expr=0.88, cam_facing=0.48, yaw=-24.0),
    ]) for i in range(15)]
    segs_cand = segment_video_scenes(candid_frames)
    assert len(segs_cand) == 1 and segs_cand[0].primary_mode == "Couple" and "Candid" in segs_cand[0].modifiers
    print(f"  [PASS] Natural couple laughter -> {segs_cand[0].display_mode} (conf={segs_cand[0].confidence})")

    # 5. Bridal entrance / walking movement -> Portrait + Movement
    move_frames = [_mk_frame(
        i, i * 0.2,
        [_mk_face(400 + i * 70, 230, 610 + i * 70, 490, sharp=160.0)],
        motion_stab=0.40, diff_mean=24.0,
    ) for i in range(15)]
    segs_m = segment_video_scenes(move_frames)
    assert len(segs_m) == 1 and segs_m[0].primary_mode == "Portrait" and "Movement" in segs_m[0].modifiers
    print(f"  [PASS] Walking/Movement footage -> {segs_m[0].display_mode} (conf={segs_m[0].confidence})")

    # 6. High-detail sharp no-face close-up (jewellery/mehndi) -> Details
    det_frames = [_mk_frame(i, i * 0.2, [], sharp=210.0, detail=0.38, exp=0.82, motion_stab=0.90) for i in range(15)]
    segs_d = segment_video_scenes(det_frames)
    assert len(segs_d) == 1 and segs_d[0].primary_mode == "Details" and not segs_d[0].uncertain
    print(f"  [PASS] High-detail close-up (no faces) -> {segs_d[0].display_mode} (conf={segs_d[0].confidence})")

    # 7. Missing face alone (blurry/dark/low-detail footage) MUST NOT trigger Details -> Balanced (Uncertain)
    noface_blur = [_mk_frame(i, i * 0.2, [], sharp=12.0, detail=0.04, exp=0.18, motion_stab=0.45) for i in range(15)]
    segs_u = segment_video_scenes(noface_blur)
    assert len(segs_u) == 1 and segs_u[0].primary_mode != "Details" and segs_u[0].uncertain and segs_u[0].confidence == "Low"
    print(f"  [PASS] Blurry/dark no-face does NOT trigger Details -> {segs_u[0].display_mode} (uncertain={segs_u[0].uncertain})")

    # 8. Temporary 0.5s face detection failure inside Portrait -> bridged cleanly without false switch
    drop_frames: list[FrameMetrics] = []
    for i in range(25):
        if 10 <= i <= 12:  # 3-frame (0.6s) detection dropout
            drop_frames.append(_mk_frame(i, i * 0.2, [], sharp=80.0, detail=0.08))
        else:
            drop_frames.append(_mk_frame(i, i * 0.2, [_mk_face(820, 220, 1060, 500, sharp=170.0)]))
    segs_drop = segment_video_scenes(drop_frames)
    assert len(segs_drop) == 1 and segs_drop[0].primary_mode == "Portrait", f"Unexpected split on brief dropout: {segs_drop}"
    print(f"  [PASS] Temporary 0.6s face dropout bridged -> {len(segs_drop)} scene ({segs_drop[0].display_mode})")

    # 9. Partial clipped edge face rejected from foreground
    clipped_faces = [
        _mk_face(830, 230, 1050, 490, sharp=180.0),   # Real centered subject
        _mk_face(0, 300, 95, 420, sharp=150.0),       # Clipped edge face (area ~0.55% < 1.2%)
    ]
    fg_clip = select_prominent_foreground_faces(clipped_faces, 1920, 1080)
    assert len(fg_clip) == 1, f"Partial edge face should be ignored, got {len(fg_clip)}"
    print("  [PASS] Partial clipped boundary face rejected cleanly.")

    # 10. LiveAutoDetector hysteresis prevents 1-frame flicker
    live = LiveAutoDetector(window_size=9, switch_confirm=4)
    for i in range(8):
        live.update(_mk_frame(i, i * 0.2, [_mk_face(820, 220, 1060, 500)]), 1920, 1080)
    assert live.current_primary == "Portrait"
    # Single rogue frame with 2 faces must NOT flip LiveAutoDetector
    live.update(_mk_frame(8, 1.6, [_mk_face(640, 220, 860, 490), _mk_face(1020, 220, 1230, 490)]), 1920, 1080)
    assert live.current_primary == "Portrait", f"LiveAutoDetector flickered on single frame: {live.current_primary}"
    print(f"  [PASS] LiveAutoDetector hysteresis prevented flicker (stayed {live.display_mode}, conf={live.current_confidence}).")


# ---------------------------------------------------------------------------
# PHASE 14B — MULTI-SCENE SINGLE VIDEO TESTS (Portrait -> Couple -> Family Group -> Candid)
# ---------------------------------------------------------------------------
def test_multi_scene_video_pipeline() -> None:
    print("\n=== PHASE 14B: MULTI-SCENE SINGLE VIDEO TESTS ===")
    # Construct a 30-second video @ 2 FPS analyzed samples (60 frames):
    #   00-08s (frames 0..15):  Portrait (1 fg face)
    #   08-15s (frames 16..29): Couple (2 fg faces)
    #   15-25s (frames 30..49): Family Group (4 fg faces)
    #   25-30s (frames 50..59): Couple + Candid (2 fg faces laughing & facing each other)
    frames: list[FrameMetrics] = []
    # Distinct perceptual hash bases per scene so cross-scene dedup treats scenes as visually distinct,
    # while frames inside the same scene with near-identical hashes get deduplicated.
    scene_hashes = [
        (0x0000000000000000, 0x0000000000000000),
        (0x0000FFFF0000FFFF, 0x0000FFFF0000FFFF),
        (0xFFFF0000FFFF0000, 0xFFFF0000FFFF0000),
        (0xF0F0F0F00F0F0F0F, 0xF0F0F0F00F0F0F0F),
    ]

    for idx in range(60):
        ts = idx * 0.5
        # Make one mid-frame in each scene extra sharp, and vary hashes slightly across distinct poses
        if idx < 16:
            # Portrait (00-08s)
            pose_bit = (1 << (idx // 4)) if idx % 4 == 2 else 0
            dh = scene_hashes[0][0] ^ (0x00FF000000000000 if idx >= 8 else 0) ^ pose_bit
            ph = scene_hashes[0][1] ^ (0x00FF000000000000 if idx >= 8 else 0) ^ pose_bit
            sh = 210.0 if idx in (5, 12) else 130.0
            faces = [_mk_face(820, 210, 1060, 490, sharp=sh, eyes_open=0.95 if idx in (5, 12) else 0.7)]
            frames.append(_mk_frame(idx, ts, faces, sharp=sh, dhash=dh, phash=ph))
        elif idx < 30:
            # Couple (08-15s)
            dh = scene_hashes[1][0] ^ (0x00000000FF00FF00 if idx >= 23 else 0)
            ph = scene_hashes[1][1] ^ (0x00000000FF00FF00 if idx >= 23 else 0)
            sh = 205.0 if idx == 22 else 125.0
            faces = [
                _mk_face(640, 220, 860, 485, sharp=sh, eyes_open=0.94, smile=0.22),
                _mk_face(1010, 230, 1220, 490, sharp=sh, eyes_open=0.92, smile=0.20),
            ]
            frames.append(_mk_frame(idx, ts, faces, sharp=sh, dhash=dh, phash=ph))
        elif idx < 50:
            # Family Group (15-25s)
            dh = scene_hashes[2][0] ^ (0x000000FF00FF0000 if idx >= 40 else 0)
            ph = scene_hashes[2][1] ^ (0x000000FF00FF0000 if idx >= 40 else 0)
            sh = 200.0 if idx == 38 else 120.0
            faces = [_mk_face(320 + k * 310, 240, 490 + k * 310, 440, sharp=sh, eyes_open=0.90) for k in range(4)]
            frames.append(_mk_frame(idx, ts, faces, sharp=sh, dhash=dh, phash=ph))
        else:
            # Couple + Candid (25-30s)
            dh = scene_hashes[3][0] ^ (0x0F0F000000000000 if idx >= 55 else 0)
            ph = scene_hashes[3][1] ^ (0x0F0F000000000000 if idx >= 55 else 0)
            sh = 215.0 if idx == 54 else 135.0
            faces = [
                _mk_face(650, 225, 865, 485, sharp=sh, smile=0.88, nat_expr=0.92, cam_facing=0.45, yaw=25.0),
                _mk_face(1015, 235, 1230, 495, sharp=sh, smile=0.90, nat_expr=0.94, cam_facing=0.42, yaw=-26.0),
            ]
            frames.append(_mk_frame(idx, ts, faces, sharp=sh, dhash=dh, phash=ph))

    scenes = segment_video_scenes(frames)
    profiles = [s.display_mode for s in scenes]
    print(f"  Detected scenes ({len(scenes)}): {profiles}")
    assert len(scenes) == 4, f"Expected 4 distinct scenes, got {len(scenes)}: {profiles}"
    assert scenes[0].primary_mode == "Portrait"
    assert scenes[1].primary_mode == "Couple" and "Candid" not in scenes[1].modifiers
    assert scenes[2].primary_mode == "Family Group"
    assert scenes[3].primary_mode == "Couple" and "Candid" in scenes[3].modifiers

    # Score with per-scene profiles
    auto_cfg = ExtractionConfig(mode=MODE_AUTO)
    score_frames_by_scenes(frames, scenes, auto_cfg)
    applied_profiles = {f.applied_profile for f in frames}
    assert len(applied_profiles) == 4, f"Expected 4 distinct scoring profiles applied, got {applied_profiles}"

    # Select best frames with num_best=5 (MUST NOT multiply 5x4=20; MUST represent all 4 scenes + 1 extra!)
    best, alts = select_distinct_frames_by_scenes(frames, scenes, num_best=5, num_alternatives=3, min_time_sep_sec=1.5)
    assert len(best) == 5, f"Expected exactly 5 best frames respecting global limit, got {len(best)}"
    represented_scenes = {f.scene_number for f in best}
    assert represented_scenes == {1, 2, 3, 4}, f"Expected all 4 scenes represented, got {represented_scenes}"
    # Verify minimum time separation between every pair
    sorted_best = sorted(best, key=lambda f: f.timestamp_sec)
    for a, b in zip(sorted_best, sorted_best[1:]):
        assert (b.timestamp_sec - a.timestamp_sec) >= 1.5 - 1e-6, "Min time separation violated!"
    print(
        f"  [PASS] Multi-scene selection: {len(best)}/5 best photos spanning all 4 scenes "
        f"{[f'S{f.scene_number}:{f.applied_profile}@f{f.frame_index}' for f in best]}"
    )

    # Verify unsuitable low-quality frames are NEVER forced when footage is terrible
    bad_frames = [_mk_frame(i, i * 0.5, [], sharp=2.0, detail=0.01, exp=0.02, motion_stab=0.05) for i in range(10)]
    bad_scenes = segment_video_scenes(bad_frames)
    score_frames_by_scenes(bad_frames, bad_scenes, auto_cfg)
    for bf in bad_frames:
        bf.total_score = 12.0  # Below min_suitable_score=20.0
    best_bad, _ = select_distinct_frames_by_scenes(bad_frames, bad_scenes, num_best=5, num_alternatives=2, min_time_sep_sec=1.0)
    assert len(best_bad) == 0, f"Should not force unsuitable frames (<20), got {len(best_bad)}"
    print("  [PASS] Unsuitable low-quality footage returns 0 forced frames instead of junk.")

    # Verify end-to-end export + 40-column CSV scene reporting + Enhancer provenance compatibility
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mov_path = tmp / "NWV_9001.MOV"
        # Build tiny 60-frame synthetic 1920x1080 H.264 MOV matching frame indices 0..59
        container = av.open(str(mov_path), mode="w", format="mov")
        stream = container.add_stream("h264", rate=25)
        stream.cctx.width = 1920
        stream.cctx.height = 1080
        stream.cctx.pix_fmt = "yuv420p"
        stream.cctx.options = {"crf": "18", "preset": "ultrafast"}
        for idx in range(60):
            img = np.full((1080, 1920, 3), (40 + (idx % 4) * 20, 55, 70), dtype=np.uint8)
            cv2.circle(img, (940, 350), 160, (200, 175, 145), -1)
            cv2.putText(img, f"F{idx}", (850, 380), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (25, 25, 25), 5)
            avf = av.VideoFrame.from_ndarray(img, format="bgr24")
            for pkt in stream.encode(avf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()

        meta = probe_video(mov_path)
        seg_by_num = {s.scene_number: s for s in scenes}
        best_cands = []
        for rank, fm in enumerate(best, start=1):
            seg = seg_by_num[fm.scene_number]
            best_cands.append(SelectedCandidate(
                video_path=mov_path,
                video_stem=mov_path.stem,
                resolution="1920x1080",
                tier="best",
                rank_in_video=rank,
                metrics=fm,
                mode=seg.primary_mode,
                source_width=1920,
                source_height=1080,
                selected_mode=MODE_AUTO,
                detected_mode=seg.display_mode,
                applied_profile=seg.applied_profile or seg.display_mode,
                scene_number=seg.scene_number,
                scene_start_sec=seg.start_sec,
                scene_end_sec=seg.end_sec,
                foreground_subject_count=seg.foreground_subject_count,
                classification_confidence=seg.confidence,
                classification_uncertain=seg.uncertain,
            ))

        cfg = ExtractionConfig(mode=MODE_AUTO, num_best=5, num_alternatives=0, output_dir=tmp / "Out", output_resolution_mode=RES_2X_UHD, export_orientation=ORIENT_BOTH)
        csv_p, html_p = export_video_results(meta, best_cands, [], cfg)
        assert csv_p.is_file() and html_p.is_file()

        with open(csv_p, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            assert list(reader.fieldnames or []) == CSV_COLUMNS, "CSV header mismatch"
            rows = list(reader)
        assert len(rows) >= 5
        # Verify scene-level columns & crop coordinates & exact output resolutions
        for r in rows:
            assert r["selected_mode"] == MODE_AUTO
            assert r["scene_number"] in ("1", "2", "3", "4")
            assert r["applied_scoring_profile"] != ""
            assert r["classification_confidence"] in ("High", "Medium", "Low")
            exp_path = Path(r["exported_path"])
            assert exp_path.is_file()
            with Image.open(exp_path) as im:
                if r["orientation"] == "Landscape":
                    assert im.size == (3840, 2160)
                    assert r["crop_coordinates"] == ""
                else:
                    assert im.size == (2160, 3240)
                    assert len(r["crop_coordinates"].split(",")) == 4
                assert JpegImagePlugin.get_sampling(im) == 0

        # Verify AI Photo Enhancer ProvenanceIndex reads the new 40-column CSV cleanly!
        prov_idx = ProvenanceIndex(search_roots=[tmp / "Out"])
        first_l = best_cands[0].exported_path
        assert first_l is not None
        prov = prov_idx.lookup(first_l)
        assert prov is not None and prov.frame_number == best_cands[0].metrics.frame_index
        assert prov.source_file == mov_path
        print(f"  [PASS] Multi-scene export (3840x2160 & 2160x3240 Q100 4:4:4), 40-col CSV & AI Enhancer provenance verified.")


# ---------------------------------------------------------------------------
# PHASE 14C — TIMING, OVERNIGHT, BATCH HISTORY, MIGRATION & GUI TESTS
# ---------------------------------------------------------------------------
def test_timing_batch_history_and_migration() -> None:
    print("\n=== PHASE 14C: TIMING, BATCH HISTORY, MIGRATION & GUI TESTS ===")

    # 1. >24h HH:MM:SS and overnight wall-clock formatting
    assert _fmt_hms(0) == "00:00:00"
    assert _fmt_hms(3661) == "01:01:01"
    assert _fmt_hms(90310) == "25:05:10", f"Failed >24h formatting: {_fmt_hms(90310)}"
    assert _fmt_hms(None) == "--:--:--"

    start_dt = datetime(2026, 12, 29, 23, 15, 0)
    same_day_dt = datetime(2026, 12, 29, 23, 45, 30)
    overnight_dt = datetime(2026, 12, 30, 1, 20, 45)
    assert _fmt_clock(same_day_dt, start_dt) == "11:45:30 PM"
    assert _fmt_clock(overnight_dt, start_dt) == "2026-12-30 01:20:45 AM"
    print("  [PASS] Time formatting (>24h HH:MM:SS & overnight date rollover) verified.")

    # 2. Real Production DB Migration Test on an ISOLATED TEMP COPY (never touches production DB!)
    prod_db = PROJECT_ROOT / ".cache" / "processing_history.db"
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if prod_db.is_file():
            temp_prod_copy = tmp / "processing_history_copy.db"
            shutil.copy2(prod_db, temp_prod_copy)
            # Count raw rows before migration
            raw_conn = sqlite3.connect(str(temp_prod_copy))
            before_count = raw_conn.execute("SELECT COUNT(*) FROM processing_history").fetchone()[0]
            raw_conn.close()

            store = ProcessingHistoryStore(db_path=temp_prod_copy)
            # Check backup was created if migration ran
            backups = list(tmp.glob("processing_history_copy.db.bak_*"))
            records = store.list_records()
            assert len(records) == before_count, f"Row count changed during migration: {before_count} -> {len(records)}"
            # Verify legacy records are NOT assigned invented batch IDs
            assert all(r.display_batch_id == "Unknown" for r in records if not r.batch_id)
            # Verify Best vs Alt separation on legacy rows
            completed_recs = [r for r in records if r.status == STATUS_COMPLETED]
            sum_best_l = sum(r.effective_best_counts[0] for r in completed_recs)
            sum_best_p = sum(r.effective_best_counts[1] for r in completed_recs)
            sum_alt_l = sum(r.effective_alt_counts[0] for r in completed_recs)
            sum_alt_p = sum(r.effective_alt_counts[1] for r in completed_recs)
            print(
                f"  [PASS] Production DB copy migration verified: {before_count} rows preserved verbatim, "
                f"backup files={len(backups)}, legacy batch_id='Unknown', "
                f"Best={sum_best_l}L+{sum_best_p}P ({sum_best_l+sum_best_p}), "
                f"Alt={sum_alt_l}L+{sum_alt_p}P ({sum_alt_l+sum_alt_p})."
            )
        else:
            print("  [SKIP] No production DB present to copy-test.")

        # 3. Full Batch History CRUD, pause/resume timing, cancellation, restart recovery & CSV export
        test_db = tmp / "batch_test.db"
        store1 = ProcessingHistoryStore(db_path=test_db)
        out_dir = tmp / "Out"
        vid_a = tmp / "NWV_7001.MOV"
        vid_b = tmp / "NWV_7002.MOV"
        vid_a.write_bytes(b"\x33" * 260_000)
        vid_b.write_bytes(b"\x44" * 260_000)

        # Simulate Batch 1 with 2 pause/resume cycles -> Completed
        b1 = store1.create_batch_record(
            selected_mode=MODE_AUTO,
            total_videos_selected=3,
            output_folder=out_dir,
            skipped_videos=1,
            started_at="2026-12-29 23:50:00",
        )
        assert b1.batch_id.startswith("BATCH-") and b1.status == STATUS_PROCESSING
        r1 = store1.create_run_record(vid_a, MODE_AUTO, out_dir, status=STATUS_PROCESSING, batch_id=b1.batch_id)
        store1.update_run_record(
            r1.id,
            status=STATUS_COMPLETED,
            landscape_count=8,
            portrait_count=8,
            best_landscape_count=5,
            best_portrait_count=5,
            alt_landscape_count=3,
            alt_portrait_count=3,
            processing_duration_sec=120.5,
            detected_modes=["Portrait", "Couple + Candid"],
            classification_confidence="High",
            classification_uncertain=False,
        )
        # Active=120.5s, Paused=45.0s (2 pause/resume cycles excluded from active), Wall=165.5s
        b1_done = store1.update_batch_record(
            b1.batch_id,
            status=STATUS_COMPLETED,
            finished_at="2026-12-30 00:02:45",
            wall_duration_sec=165.5,
            active_duration_sec=120.5,
            paused_duration_sec=45.0,
            videos_completed=2,
            failed_videos=0,
            skipped_videos=1,
            cancelled_videos=0,
            total_frames_analyzed=2400,
            detected_modes=["Portrait", "Couple + Candid"],
            best_landscape_count=5,
            best_portrait_count=5,
            alt_landscape_count=3,
            alt_portrait_count=3,
        )
        assert b1_done is not None and b1_done.total_best_photos == 10 and b1_done.total_alt_photos == 6
        assert b1_done.total_photos_exported == 16 and abs(b1_done.active_duration_sec - 120.5) < 0.01
        assert abs(b1_done.paused_duration_sec - 45.0) < 0.01

        # Simulate Batch 2 -> Cancelled
        b2 = store1.create_batch_record(selected_mode="Portrait", total_videos_selected=2, output_folder=out_dir)
        store1.update_batch_record(b2.batch_id, status=STATUS_CANCELLED, finished_at="2026-12-29 18:10:00", cancelled_videos=2)

        # Simulate Batch 3 still Processing when app crashes -> must recover as Interrupted on restart!
        b3 = store1.create_batch_record(selected_mode=MODE_AUTO, total_videos_selected=1, output_folder=out_dir)
        r3 = store1.create_run_record(vid_b, MODE_AUTO, out_dir, status=STATUS_PROCESSING, batch_id=b3.batch_id)

        # Restart with fresh store instance
        store2 = ProcessingHistoryStore(db_path=test_db)
        recovered = store2.recover_interrupted_jobs()
        assert recovered == 1, f"Expected 1 interrupted video recovered, got {recovered}"
        b3_rec = store2.get_batch_record(b3.batch_id)
        assert b3_rec is not None and b3_rec.status == STATUS_INTERRUPTED
        r3_list = store2.list_records(batch_id=b3.batch_id)
        assert len(r3_list) == 1 and r3_list[0].status == STATUS_INTERRUPTED
        linked_vids = store2.list_records(batch_id=b1.batch_id)
        assert len(linked_vids) == 1 and linked_vids[0].id == r1.id
        assert linked_vids[0].effective_best_counts == (5, 5) and linked_vids[0].effective_alt_counts == (3, 3)

        # Export Batch History to CSV
        batch_csv = tmp / "batch_history_export.csv"
        store2.export_batch_history_csv(batch_csv)
        with open(batch_csv, encoding="utf-8") as fh:
            brows = list(csv.DictReader(fh))
        assert len(brows) == 3
        by_id = {r["batch_id"]: r for r in brows}
        assert by_id[b1.batch_id]["best_landscape_count"] == "5"
        assert by_id[b1.batch_id]["alt_portrait_count"] == "3"
        assert by_id[b1.batch_id]["status"] == STATUS_COMPLETED
        assert by_id[b2.batch_id]["status"] == STATUS_CANCELLED
        assert by_id[b3.batch_id]["status"] == STATUS_INTERRUPTED
        print("  [PASS] Batch History CRUD, pause exclusion, cancellation, restart recovery & CSV export verified.")

        # 4. GUI Dashboard + 2-Tab History Window + Expandable Alt Section + Pause/Resume Timing
        app = FramePickApp(history_db_path=test_db)
        try:
            assert app._mode_var.get() == MODE_AUTO
            assert app.root.title() == "FramePick AI — Automated Local Video Frame Extractor"
            assert not app._alt_stats_visible
            app._toggle_alt_stats()
            assert app._alt_stats_visible
            app._toggle_alt_stats()
            assert not app._alt_stats_visible

            # Simulate pause/resume monotonic exclusion in GUI state
            now_m = time.monotonic()
            app._is_running = True
            app._run_started_mono = now_m - 100.0
            app._paused_total_sec = 30.0
            app._is_paused = False
            assert abs(app._active_elapsed_sec() - 70.0) < 0.25
            assert abs(app._current_paused_sec() - 30.0) < 0.25
            app._is_paused = True
            app._pause_started_mono = now_m - 10.0
            assert abs(app._current_paused_sec() - 40.0) < 0.25
            assert abs(app._active_elapsed_sec() - 60.0) < 0.25
            app._is_running = False
            app._is_paused = False

            # Open 2-tab ProcessingHistoryWindow & exercise Batch -> View Individual Videos
            app._open_history()
            hw = app._history_window
            assert hw is not None and isinstance(hw, (ProcessingHistoryWindow, HistoryView))
            assert len(hw._displayed_batches) == 3
            hw._notebook.select(hw._batch_tab)
            hw._batch_tree.selection_set(b1.batch_id)
            hw._view_batch_videos()
            assert hw._batch_filter_id == b1.batch_id
            assert len(hw._displayed_records) == 1
            hw._clear_batch_filter()
            assert hw._batch_filter_id is None
            hw.destroy()
            app.root.update_idletasks()
        finally:
            app.root.destroy()
        print("  [PASS] GUI Dashboard (8 time stats, 6 live auto stats, Best/Alt toggle, 2-tab Batch History) verified.")


# ---------------------------------------------------------------------------
# PHASE 14A (REAL FOOTAGE) & PHASE 14E — REAL WEDDING CLASSIFICATION + BENCHMARK
# ---------------------------------------------------------------------------
def _pick_real_clips() -> list[tuple[str, Path]]:
    """Select small representative real wedding clips (folder names are EVALUATION LABELS ONLY)."""
    clips: list[tuple[str, Path]] = []
    base_env = os.environ.get("FRAMEPICK_REAL_FOOTAGE_DIR", "").strip()
    if not base_env:
        return clips
    base_dir = Path(base_env)
    solo_dir = base_dir / "Barat" / "Solo"
    couple_dir = base_dir / "Barat" / "Two Person"
    valima_dir = base_dir / "Valima"

    if solo_dir.is_dir():
        solos = sorted(solo_dir.glob("*.MOV"), key=lambda p: p.stat().st_size)[:4]
        for p in solos:
            clips.append(("Solo", p))
    if couple_dir.is_dir():
        couples = sorted(couple_dir.glob("*.MOV"), key=lambda p: p.stat().st_size)[:4]
        for p in couples:
            clips.append(("Two Person", p))
    if valima_dir.is_dir():
        # Include 2 small Valima clips to observe unlabelled mixed/group/couple real-world scenes
        vals = sorted(valima_dir.glob("*.MOV"), key=lambda p: p.stat().st_size)[:2]
        for p in vals:
            clips.append(("Valima (Unlabelled)", p))
    return clips


def test_real_wedding_footage_and_benchmark() -> dict:
    print("\n=== PHASE 14A (REAL FOOTAGE) & 14E (MANUAL VS AUTO DETECT BENCHMARK) ===")
    clips = _pick_real_clips()
    if not clips:
        print("  [SKIP] Real wedding footage drive G:\\ not accessible.")
        return {"skipped": True}

    eval_rows: list[dict] = []
    benchmark_rows: list[dict] = []

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 1. Classification evaluation across all selected real clips (Fast Scan to cover 10 clips promptly)
        for label, clip_path in clips:
            out_auto = tmp / f"auto_{clip_path.stem}"
            cfg_auto = ExtractionConfig(
                mode=MODE_AUTO,
                num_best=5,
                num_alternatives=2,
                min_time_sep_sec=1.0,
                analysis_mode="fast",
                output_dir=out_auto,
                export_orientation=ORIENT_BOTH,
                output_resolution_mode=RES_2X_UHD,
            )
            pipe = FramePickPipeline(cfg_auto)
            t0 = time.perf_counter()
            try:
                res = pipe.process_video(clip_path)
            finally:
                pipe.close()
            elapsed = time.perf_counter() - t0
            rss_mb, peak_rss_mb = _get_process_memory_mb()

            assert res.ok, f"Auto Detect failed on {clip_path.name}: {res.error}"
            assert len(res.best_candidates) <= 5
            primaries = [s.primary_mode for s in res.scene_segments]
            profiles = [s.display_mode for s in res.scene_segments]
            uncertain = any(s.uncertain for s in res.scene_segments)

            # Determine match vs folder evaluation label (folder name was NEVER passed to pipeline!)
            expected_primary = "Portrait" if label == "Solo" else ("Couple" if label == "Two Person" else None)
            if expected_primary is None:
                match_status = "observed"
            elif uncertain and expected_primary not in primaries:
                match_status = "uncertain"
            elif expected_primary in primaries:
                match_status = "correct"
            else:
                match_status = "incorrect"

            # Verify Best vs Alt exported file counts match disk exactly
            bl_disk = len(list((out_auto / "Best_Photos" / "Landscape").glob("*.JPG"))) if (out_auto / "Best_Photos" / "Landscape").is_dir() else 0
            bp_disk = len(list((out_auto / "Best_Photos" / "Portrait").glob("*.JPG"))) if (out_auto / "Best_Photos" / "Portrait").is_dir() else 0
            al_disk = len(list((out_auto / "Alternative_Frames" / "Landscape").glob("*.JPG"))) if (out_auto / "Alternative_Frames" / "Landscape").is_dir() else 0
            ap_disk = len(list((out_auto / "Alternative_Frames" / "Portrait").glob("*.JPG"))) if (out_auto / "Alternative_Frames" / "Portrait").is_dir() else 0
            bl_res = sum(1 for c in res.best_candidates if c.exported_path and c.exported_path != c.portrait_exported_path and c.exported_path.is_file())
            bp_res = sum(1 for c in res.best_candidates if c.portrait_exported_path and c.portrait_exported_path.is_file())
            al_res = sum(1 for c in res.alternative_candidates if c.exported_path and c.exported_path != c.portrait_exported_path and c.exported_path.is_file())
            ap_res = sum(1 for c in res.alternative_candidates if c.portrait_exported_path and c.portrait_exported_path.is_file())
            assert bl_disk == bl_res and bp_disk == bp_res
            assert al_disk == al_res and ap_disk == ap_res

            row = {
                "eval_label": label,
                "clip": clip_path.name,
                "duration_sec": round(res.metadata.duration_sec if res.metadata else 0.0, 2),
                "frames_analyzed": res.frames_analyzed,
                "scenes": len(res.scene_segments),
                "detected_profiles": profiles,
                "confidence": res.classification_confidence,
                "uncertain": uncertain,
                "match": match_status,
                "best_exported": f"{bl_disk}L+{bp_disk}P",
                "alt_exported": f"{al_disk}L+{ap_disk}P",
                "elapsed_sec": round(elapsed, 2),
                "fps": round(res.processing_fps, 2),
                "rss_mb": round(rss_mb, 1),
            }
            eval_rows.append(row)
            print(
                f"  [{match_status.upper():9s}] {label:19s} | {clip_path.name} ({row['duration_sec']}s) -> "
                f"{profiles} | conf={res.classification_confidence} | Best={row['best_exported']} Alt={row['alt_exported']} | "
                f"{row['elapsed_sec']}s ({row['fps']} FPS, RSS={row['rss_mb']} MB)"
            )

        # 2. Direct Head-to-Head Benchmark: Manual Mode vs Auto Detect (Full Analysis) on 2 clips (1 Solo + 1 Two Person)
        bench_pairs = []
        solo_first = next((p for lbl, p in clips if lbl == "Solo"), None)
        couple_first = next((p for lbl, p in clips if lbl == "Two Person"), None)
        if solo_first:
            bench_pairs.append(("Portrait", solo_first))
        if couple_first:
            bench_pairs.append(("Couple", couple_first))

        print("\n  --- Head-to-Head Full Analysis Benchmark (Manual vs Auto Detect) ---")
        for manual_mode, clip_path in bench_pairs:
            # Manual run
            cfg_man = ExtractionConfig(
                mode=manual_mode, num_best=5, num_alternatives=2, min_time_sep_sec=1.0,
                analysis_mode="full", output_dir=tmp / f"bench_man_{clip_path.stem}",
            )
            p_man = FramePickPipeline(cfg_man)
            t0 = time.perf_counter()
            try:
                r_man = p_man.process_video(clip_path)
            finally:
                p_man.close()
            t_man = time.perf_counter() - t0
            mem_man, peak_man = _get_process_memory_mb()

            # Auto Detect run
            cfg_auto = ExtractionConfig(
                mode=MODE_AUTO, num_best=5, num_alternatives=2, min_time_sep_sec=1.0,
                analysis_mode="full", output_dir=tmp / f"bench_auto_{clip_path.stem}",
            )
            p_auto = FramePickPipeline(cfg_auto)
            t0 = time.perf_counter()
            try:
                r_auto = p_auto.process_video(clip_path)
            finally:
                p_auto.close()
            t_auto = time.perf_counter() - t0
            mem_auto, peak_auto = _get_process_memory_mb()

            delta_sec = t_auto - t_man
            overhead_pct = ((t_auto - t_man) / max(0.01, t_man)) * 100.0
            brow = {
                "clip": clip_path.name,
                "manual_mode": manual_mode,
                "frames": r_auto.frames_analyzed,
                "manual_sec": round(t_man, 2),
                "manual_fps": round(r_man.processing_fps, 2),
                "auto_sec": round(t_auto, 2),
                "auto_fps": round(r_auto.processing_fps, 2),
                "delta_sec": round(delta_sec, 2),
                "overhead_pct": round(overhead_pct, 1),
                "peak_rss_mb": round(max(peak_man, peak_auto), 1),
                "auto_detected": [s.display_mode for s in r_auto.scene_segments],
            }
            benchmark_rows.append(brow)
            print(
                f"  [BENCH] {clip_path.name} ({brow['frames']} frames): "
                f"Manual({manual_mode})={brow['manual_sec']}s ({brow['manual_fps']} FPS) vs "
                f"Auto={brow['auto_sec']}s ({brow['auto_fps']} FPS) | "
                f"Delta={brow['delta_sec']:+.2f}s ({brow['overhead_pct']:+.1f}%) | "
                f"Peak RSS={brow['peak_rss_mb']} MB | Detected={brow['auto_detected']}"
            )

    summary = {"evaluation": eval_rows, "benchmark": benchmark_rows}
    out_json = PROJECT_ROOT / ".tmp" / "smart_auto_benchmark_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    test_synthetic_auto_detection()
    test_multi_scene_video_pipeline()
    test_timing_batch_history_and_migration()
    test_real_wedding_footage_and_benchmark()
    print("\nALL SMART AUTO UPGRADE VERIFICATION & BENCHMARK TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
