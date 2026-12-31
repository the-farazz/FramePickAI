"""Offline AI Photo Enhancer module for FramePick AI.

Standalone, conservative photographic enhancement built on official Real-ESRGAN
weights (RealESRGAN_x2plus and RealESRGAN_x4plus) with GPU DirectML acceleration
and automatic CPU fallback. Does not modify any existing FramePick video extraction,
scoring, cropping, naming, history, or export algorithms.
"""

from __future__ import annotations

from framepick.enhancer.engine import (
    DEFAULT_BLEND_STRENGTH,
    ENHANCEMENT_MODES,
    MODE_COMPRESSION_REDUCTION,
    MODE_FULL_LENGTH_PORTRAIT,
    MODE_NATURAL,
    MODE_STRONG,
    EnhancementConfig,
    EnhancementProgress,
    EnhancementResult,
    PhotoEnhancerEngine,
)

__all__ = [
    "DEFAULT_BLEND_STRENGTH",
    "ENHANCEMENT_MODES",
    "MODE_NATURAL",
    "MODE_FULL_LENGTH_PORTRAIT",
    "MODE_COMPRESSION_REDUCTION",
    "MODE_STRONG",
    "EnhancementConfig",
    "EnhancementProgress",
    "EnhancementResult",
    "PhotoEnhancerEngine",
]
