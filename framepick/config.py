"""Configuration, photography mode profiles, and local paths for FramePick AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
if (
    not MODELS_DIR.is_dir()
    and PROJECT_ROOT.parent.name == ".staging"
    and (PROJECT_ROOT.parent.parent / "models").is_dir()
):
    MODELS_DIR = PROJECT_ROOT.parent.parent / "models"
FACE_LANDMARKER_MODEL = MODELS_DIR / "face_landmarker.task"
YUNET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "Output"
TEMP_DIR = PROJECT_ROOT / ".tmp"

SUPPORTED_VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".mkv", ".avi", ".mts", ".m2ts"}

RES_ORIGINAL = "Original Resolution"
RES_2X_UHD = "2x Upscale (Full HD to 4K UHD)"
RES_CUSTOM = "Custom Resolution"
OUTPUT_RESOLUTION_MODES = (RES_ORIGINAL, RES_2X_UHD, RES_CUSTOM)

ORIENT_LANDSCAPE = "Landscape Only"
ORIENT_PORTRAIT = "Portrait Only"
ORIENT_BOTH = "Both Landscape & Portrait"
EXPORT_ORIENTATION_MODES = (ORIENT_LANDSCAPE, ORIENT_PORTRAIT, ORIENT_BOTH)
DEFAULT_PORTRAIT_RATIO = (2, 3)       # width : height = 2:3
DEFAULT_PORTRAIT_UHD = (2160, 3240)   # 2160 x 3240 portrait output

WEIGHT_KEYS = (
    "facial_sharpness",
    "camera_facing",
    "eyes_open",
    "motion_stability",
    "natural_expression",
    "exposure_quality",
)

MODE_AUTO = "Auto Detect (Recommended)"

PHOTOGRAPHY_MODES = (
    MODE_AUTO,
    "Portrait",
    "Couple",
    "Family Group",
    "Candid",
    "Movement",
    "Details",
    "Manual",
)

# Ranking heuristic weights per photography mode (sum to 1.0).
# For "Details", facial_sharpness maps to central/global detail sharpness,
# camera_facing maps to detail/edge density, and eyes_open is unused (0.0).
MODE_WEIGHTS: dict[str, dict[str, float]] = {
    MODE_AUTO: {
        "facial_sharpness": 0.32,
        "camera_facing": 0.18,
        "eyes_open": 0.20,
        "motion_stability": 0.12,
        "natural_expression": 0.12,
        "exposure_quality": 0.06,
    },
    "Portrait": {
        "facial_sharpness": 0.30,
        "camera_facing": 0.25,
        "eyes_open": 0.20,
        "motion_stability": 0.10,
        "natural_expression": 0.10,
        "exposure_quality": 0.05,
    },
    "Couple": {
        "facial_sharpness": 0.28,
        "camera_facing": 0.22,
        "eyes_open": 0.24,
        "motion_stability": 0.10,
        "natural_expression": 0.11,
        "exposure_quality": 0.05,
    },
    "Family Group": {
        "facial_sharpness": 0.25,
        "camera_facing": 0.22,
        "eyes_open": 0.28,
        "motion_stability": 0.10,
        "natural_expression": 0.10,
        "exposure_quality": 0.05,
    },
    "Candid": {
        "facial_sharpness": 0.32,
        "camera_facing": 0.05,
        "eyes_open": 0.18,
        "motion_stability": 0.10,
        "natural_expression": 0.28,
        "exposure_quality": 0.07,
    },
    "Movement": {
        "facial_sharpness": 0.42,
        "camera_facing": 0.12,
        "eyes_open": 0.18,
        "motion_stability": 0.08,
        "natural_expression": 0.14,
        "exposure_quality": 0.06,
    },
    "Details": {
        "facial_sharpness": 0.50,     # global/central sharpness
        "camera_facing": 0.10,        # detail/texture density
        "eyes_open": 0.00,
        "motion_stability": 0.25,
        "natural_expression": 0.00,
        "exposure_quality": 0.15,
    },
    "Manual": {
        "facial_sharpness": 0.30,
        "camera_facing": 0.25,
        "eyes_open": 0.20,
        "motion_stability": 0.10,
        "natural_expression": 0.10,
        "exposure_quality": 0.05,
    },
}

MODE_DESCRIPTIONS: dict[str, str] = {
    MODE_AUTO: (
        "Automatic scene-aware mode detection — identifies Portrait, Couple, Family Group, "
        "Candid, Movement & Details dynamically across scenes within each video."
    ),
    "Portrait": "Single subject posed portrait — prioritizes sharp eyes, camera-facing gaze & open eyes.",
    "Couple": "Bride & groom / two subjects — balances sharpness, open eyes & camera direction for both.",
    "Family Group": "Group photo — rewards maximum visible foreground faces, open eyes & no missing subjects.",
    "Candid": "Natural unposed moments — preserves authentic emotion even when looking away from camera.",
    "Movement": "Walking, dancing, bouquet toss — heavily prioritizes freeze-frame sharpness over stillness.",
    "Details": "Rings, dress, venue, decor — ranks central sharpness, texture density, stability & exposure.",
    "Manual": "Custom heuristic weights and/or optional manual foreground region selection.",
}


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    cleaned = {k: max(0.0, float(weights.get(k, 0.0))) for k in WEIGHT_KEYS}
    total = sum(cleaned.values())
    if total <= 1e-9:
        return dict(MODE_WEIGHTS["Portrait"])
    return {k: v / total for k, v in cleaned.items()}


def compute_target_dimensions(
    src_w: int,
    src_h: int,
    mode: str,
    custom_w: int = 3840,
    custom_h: int = 2160,
) -> tuple[int, int]:
    """Compute output (width, height) while strictly preserving original aspect ratio.

    - Original Resolution: (src_w, src_h)
    - 2x Upscale (Full HD to 4K UHD): (src_w * 2, src_h * 2) -> 1920x1080 becomes 3840x2160
    - Custom Resolution: fits inside (custom_w, custom_h) without cropping or stretching
    """
    src_w = max(1, int(src_w))
    src_h = max(1, int(src_h))
    if mode == RES_2X_UHD:
        return (src_w * 2, src_h * 2)
    if mode == RES_CUSTOM:
        cw = max(1, int(custom_w))
        ch = max(1, int(custom_h))
        scale = min(cw / float(src_w), ch / float(src_h))
        return (max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale))))
    return (src_w, src_h)


def compute_portrait_target_dimensions(
    crop_w: int,
    crop_h: int,
    mode: str,
    custom_w: int = 3840,
    custom_h: int = 2160,
) -> tuple[int, int]:
    """Compute portrait output (width, height) preserving exact crop aspect ratio.

    - 2x Upscale (Full HD to 4K UHD): scales exact 2:3 smart crop to (2160, 3240) with no stretch.
    - Original Resolution: keeps native smart-crop resolution (e.g. 720x1080 from 1080p).
    - Custom Resolution: fits portrait crop inside portrait box (min(W,H), max(W,H)) if landscape
      custom dimensions were given, or exact (W, H) if portrait custom dimensions were given.
    """
    crop_w = max(1, int(crop_w))
    crop_h = max(1, int(crop_h))
    if mode == RES_2X_UHD:
        max_w, max_h = DEFAULT_PORTRAIT_UHD
        if abs((crop_w / float(crop_h)) - (max_w / float(max_h))) <= 0.004:
            return (max_w, max_h)
        scale = min(max_w / float(crop_w), max_h / float(crop_h))
        return (max(1, int(round(crop_w * scale))), max(1, int(round(crop_h * scale))))
    if mode == RES_CUSTOM:
        cw = max(1, int(custom_w))
        ch = max(1, int(custom_h))
        if cw > ch:
            box_w, box_h = ch, cw
        else:
            box_w, box_h = cw, ch
        if abs((crop_w / float(crop_h)) - (box_w / float(box_h))) <= 0.002:
            return (box_w, box_h)
        scale = min(box_w / float(crop_w), box_h / float(crop_h))
        return (max(1, int(round(crop_w * scale))), max(1, int(round(crop_h * scale))))
    return (crop_w, crop_h)


@dataclass
class ExtractionConfig:
    """User-configurable extraction settings."""

    mode: str = MODE_AUTO
    num_best: int = 5
    num_alternatives: int = 3
    min_time_sep_sec: float = 1.5
    analysis_mode: str = "full"  # "full" (every frame) or "fast" (strided + local peak refinement)
    export_format: str = "jpeg"  # "jpeg" (quality 98-100, 4:4:4) or "png" (lossless)
    jpeg_quality: int = 100
    jpeg_subsampling: int = 0    # 0 = 4:4:4 chroma subsampling
    output_resolution_mode: str = RES_2X_UHD
    export_orientation: str = ORIENT_BOTH
    portrait_aspect_ratio: tuple[int, int] = DEFAULT_PORTRAIT_RATIO
    custom_width: int = 3840
    custom_height: int = 2160
    subtle_sharpen: bool = False
    max_faces: int = 20
    manual_roi: Optional[tuple[float, float, float, float]] = None  # normalized (x1, y1, x2, y2)
    custom_weights: Optional[dict[str, float]] = None
    output_dir: Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR)
    fast_scan_stride: int = 4
    fast_scan_refine_radius: int = 12
    full_preview_max_width: int = 1280
    fast_preview_max_width: int = 960
    max_candidate_pool: int = 300
    generate_html: bool = True
    generate_csv: bool = True
    save_thumbnails: bool = True

    def effective_weights(self) -> dict[str, float]:
        if self.mode == "Manual" and self.custom_weights:
            return normalize_weights(self.custom_weights)
        if self.custom_weights:
            return normalize_weights(self.custom_weights)
        return dict(MODE_WEIGHTS.get(self.mode, MODE_WEIGHTS["Portrait"]))

    def file_extension(self) -> str:
        return "JPG" if self.export_format.lower() in ("jpg", "jpeg") else "PNG"

    def clamped_jpeg_quality(self) -> int:
        return max(98, min(100, int(self.jpeg_quality)))

