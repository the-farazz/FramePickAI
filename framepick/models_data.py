"""Structured data models for FramePick AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class VideoMetadata:
    """Detected properties of a source video file (read-only)."""

    path: Path
    filename: str
    stem: str
    width: int
    height: int
    fps: float
    duration_sec: float
    frame_count: int
    bitrate_bps: int
    codec: str
    file_size_bytes: int
    rotation_deg: int = 0
    time_base_num: int = 1
    time_base_den: int = 1
    probe_backend: str = "pyav"

    @property
    def resolution_str(self) -> str:
        return f"{self.width}x{self.height}"

    @property
    def bitrate_mbps(self) -> float:
        return self.bitrate_bps / 1_000_000.0 if self.bitrate_bps > 0 else 0.0

    @property
    def file_size_mb(self) -> float:
        return self.file_size_bytes / (1024.0 * 1024.0)


@dataclass
class FaceMetrics:
    """Per-face measurements computed from original-resolution crops and landmarks."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original resolution
    confidence: float
    area_ratio: float
    is_foreground: bool = False
    has_landmarks: bool = False
    source: str = "hybrid"  # "mediapipe", "yunet+mediapipe", "yunet"

    # Sharpness (computed on original-resolution crop)
    face_laplacian: float = 0.0
    face_tenengrad: float = 0.0
    eye_sharpness: float = 0.0
    raw_sharpness: float = 0.0
    noise_sigma: float = 0.0

    # Eye openness
    left_eye_open: Optional[float] = None   # 0=closed, 1=open
    right_eye_open: Optional[float] = None
    eye_open_score: float = 0.5             # 0..1 heuristic
    eye_status: str = "uncertain"           # "open", "partial", "closed", "uncertain"
    eye_confidence: float = 0.0             # 0..1 reliability estimate
    possible_glasses: bool = False
    eye_blend_ear_diff: float = 0.0

    # Head pose (degrees) & camera-facing / gaze
    head_yaw_deg: Optional[float] = None
    head_pitch_deg: Optional[float] = None
    head_roll_deg: Optional[float] = None
    head_facing_score: float = 0.5          # 0..1
    gaze_camera_score: Optional[float] = None  # 0..1 when iris/gaze reliable
    camera_facing_score: float = 0.5        # combined head + gaze heuristic

    # Expression
    smile_score: float = 0.0
    natural_expression_score: float = 0.5   # 0..1 heuristic

    # Exposure on face region
    face_luma_mean: float = 128.0
    face_exposure_score: float = 0.5

    # Compact pose/expression feature vector for duplicate/pose diversity checks
    pose_feature: Optional[np.ndarray] = None
    # Key landmark coordinates (normalized to face bbox) for pose-change sensitivity
    key_landmarks_norm: Optional[np.ndarray] = None
    # Eye crop boxes in original resolution (for 100% zoom & debugging)
    left_eye_box: Optional[tuple[int, int, int, int]] = None
    right_eye_box: Optional[tuple[int, int, int, int]] = None

    @property
    def width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) * 0.5, (self.bbox[1] + self.bbox[3]) * 0.5)


@dataclass
class SceneSegment:
    """One detected homogeneous visual scene within a video (Auto Detect mode)."""

    scene_number: int
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    primary_mode: str              # "Portrait", "Couple", "Family Group", "Details", or "Balanced"
    modifiers: list[str] = field(default_factory=list)  # e.g. ["Candid"], ["Movement"]
    foreground_subject_count: int = 0
    confidence: str = "Medium"     # Honest categorical indicator: "High", "Medium", "Low"
    uncertain: bool = False
    uncertainty_reason: str = ""
    applied_profile: str = ""

    @property
    def display_mode(self) -> str:
        base = self.primary_mode or "Balanced"
        if self.modifiers:
            label = f"{base} + {' + '.join(self.modifiers)}"
        else:
            label = base
        if self.uncertain and "(Uncertain)" not in label:
            return f"{label} (Uncertain)"
        return label

    def to_dict(self) -> dict[str, object]:
        return {
            "scene_number": self.scene_number,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "primary_mode": self.primary_mode,
            "modifiers": list(self.modifiers),
            "display_mode": self.display_mode,
            "foreground_subject_count": self.foreground_subject_count,
            "confidence": self.confidence,
            "uncertain": self.uncertain,
            "uncertainty_reason": self.uncertainty_reason,
            "applied_profile": self.applied_profile or self.display_mode,
        }


@dataclass
class FrameMetrics:
    """Analysis result for a single video frame."""

    frame_index: int
    pts: Optional[int]
    timestamp_sec: float

    # Global metrics
    global_sharpness: float = 0.0
    central_sharpness: float = 0.0
    background_sharpness: float = 0.0
    detail_density: float = 0.0
    motion_stability_score: float = 0.75  # 0..1 (1=very stable)
    exposure_score: float = 0.5           # 0..1
    frame_diff_mean: float = 0.0

    # Faces
    faces: list[FaceMetrics] = field(default_factory=list)
    total_faces: int = 0
    foreground_faces: int = 0
    expected_foreground_faces: int = 0

    # Aggregated raw scores (0..1 before weighting)
    raw_face_sharpness: float = 0.0
    sharpness_score: float = 0.0          # 0..1 normalized within shot/video
    camera_facing_score: float = 0.0      # 0..1
    head_facing_score: float = 0.0        # 0..1
    gaze_score: Optional[float] = None
    eyes_open_score: float = 0.0          # 0..1
    eyes_open_count: int = 0
    eyes_partial_count: int = 0
    eyes_closed_count: int = 0
    eyes_uncertain_count: int = 0
    natural_expression_score: float = 0.0 # 0..1
    focus_miss_penalty: float = 1.0       # multiplier <= 1.0
    missing_face_penalty: float = 1.0     # multiplier <= 1.0

    # Final heuristic ranking (0..100 index — NOT an accuracy percentage)
    total_score: float = 0.0
    sharpness_rank: int = 0

    # Compact duplicate-detection fingerprints (very small memory footprint)
    dhash: int = 0
    phash: int = 0
    thumb_gray: Optional[np.ndarray] = None  # 128x72 uint8 grayscale for SSIM

    # Scene-level Auto Detect metadata (populated when Auto Detect runs)
    scene_number: int = 1
    detected_mode: str = ""
    applied_profile: str = ""
    classification_confidence: str = ""
    classification_uncertain: bool = False
    # Reliability & diagnostics additive fields
    error_category: str = ""
    last_analyzed_frame: int = -1
    source_drive_available: str = ""
    output_drive_available: str = ""
    skipped_by_user: bool = False
    scene_start_sec: float = 0.0
    scene_end_sec: float = 0.0
    frame_width: int = 0
    frame_height: int = 0

    @property
    def eyes_summary(self) -> str:
        if self.foreground_faces == 0:
            return "N/A (no fg face)"
        parts = []
        if self.eyes_open_count:
            parts.append(f"{self.eyes_open_count} open")
        if self.eyes_partial_count:
            parts.append(f"{self.eyes_partial_count} partial")
        if self.eyes_closed_count:
            parts.append(f"{self.eyes_closed_count} closed")
        if self.eyes_uncertain_count:
            parts.append(f"{self.eyes_uncertain_count} uncertain")
        return ", ".join(parts) if parts else "uncertain"

    @property
    def has_uncertain_eyes(self) -> bool:
        return self.eyes_uncertain_count > 0

    def dominant_face_boxes(self) -> list[tuple[int, int, int, int]]:
        fg = [f.bbox for f in self.faces if f.is_foreground]
        return fg if fg else [f.bbox for f in self.faces]


@dataclass
class SelectedCandidate:
    """A shortlisted photograph chosen for export (Best or Alternative)."""

    video_path: Path
    video_stem: str
    resolution: str
    tier: str                 # "best" or "alternative"
    rank_in_video: int
    metrics: FrameMetrics
    mode: str
    exported_path: Optional[Path] = None
    thumbnail_path: Optional[Path] = None
    selected: bool = True
    manual_crop: Optional[tuple[int, int, int, int]] = None  # original-res (x1, y1, x2, y2)
    source_width: int = 0
    source_height: int = 0
    photo_sequence: int = 0
    orientation: str = ""
    portrait_exported_path: Optional[Path] = None
    portrait_thumbnail_path: Optional[Path] = None
    portrait_resolution: str = ""
    portrait_crop_box: Optional[tuple[int, int, int, int]] = None
    portrait_skipped_reason: str = ""
    # Scene-level provenance (Phase 12)
    selected_mode: str = ""
    detected_mode: str = ""
    applied_profile: str = ""
    scene_number: int = 1
    scene_start_sec: float = 0.0
    scene_end_sec: float = 0.0
    foreground_subject_count: int = 0
    classification_confidence: str = ""
    classification_uncertain: bool = False
    # Reliability & diagnostics additive fields
    error_category: str = ""
    last_analyzed_frame: int = -1
    source_drive_available: str = ""
    output_drive_available: str = ""
    skipped_by_user: bool = False


@dataclass
class VideoExtractionResult:
    """Complete result of processing one source video."""

    video_path: Path
    metadata: Optional[VideoMetadata]
    mode: str
    analysis_mode: str
    frames_analyzed: int
    best_candidates: list[SelectedCandidate] = field(default_factory=list)
    alternative_candidates: list[SelectedCandidate] = field(default_factory=list)
    csv_report_path: Optional[Path] = None
    html_report_path: Optional[Path] = None
    elapsed_sec: float = 0.0
    processing_fps: float = 0.0
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    selected_mode: str = ""
    detected_modes: list[str] = field(default_factory=list)
    scene_segments: list[SceneSegment] = field(default_factory=list)
    classification_confidence: str = ""
    classification_uncertain: bool = False
    # Reliability & diagnostics additive fields
    error_category: str = ""
    last_analyzed_frame: int = -1
    sleep_duration_sec: float = 0.0
    drive_wait_duration_sec: float = 0.0
    paused_duration_sec: float = 0.0
    source_drive_available: str = ""
    output_drive_available: str = ""
    skipped_by_user: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def all_candidates(self) -> list[SelectedCandidate]:
        return self.best_candidates + self.alternative_candidates


@dataclass
class ProgressUpdate:
    """Live progress snapshot sent to CLI or GUI."""

    stage: str                    # "probing", "analyzing", "refining", "scoring", "exporting", "done", "error", "cancelled"
    video_index: int              # 1-based
    total_videos: int
    current_video_name: str
    frame_in_video: int
    total_frames_in_video: int
    total_frames_analyzed: int
    total_photos_selected: int
    processing_fps: float
    eta_sec: Optional[float]
    overall_fraction: float       # 0..1
    message: str = ""
    videos_completed: int = 0
    total_landscape_exported: int = 0
    total_portrait_exported: int = 0
    # Phase 8 & 10 live Auto Detect + Best vs Alternative counters
    selected_mode: str = ""
    detected_mode: str = ""
    primary_subjects: int = 0
    classification_confidence: str = ""
    classification_uncertain: bool = False
    # Reliability & diagnostics additive fields
    error_category: str = ""
    last_analyzed_frame: int = -1
    source_drive_available: str = ""
    output_drive_available: str = ""
    skipped_by_user: bool = False
    current_scene_number: int = 0
    video_fraction: float = 0.0
    best_landscape_exported: int = 0
    best_portrait_exported: int = 0
    alt_landscape_exported: int = 0
    alt_portrait_exported: int = 0
    failed_videos: int = 0
    skipped_videos: int = 0
    # Reliability & accurate timing additive fields
    batch_status: str = ""
    active_duration_sec: float = 0.0
    paused_duration_sec: float = 0.0
    sleep_duration_sec: float = 0.0
    drive_wait_duration_sec: float = 0.0
    wall_duration_sec: float = 0.0
    queue_progress_pct: float = 0.0
    success_rate_pct: float = 0.0
    attempted_videos: int = 0
    drive_wait_message: str = ""
    drive_wait_kind: str = ""
    drive_wait_root: str = ""
