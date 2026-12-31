"""Conservative offline AI Photo Enhancer engine for FramePick AI.

Preserves original identities, skin tones, wedding lighting, jewellery, embroidery,
and facial geometry:
  - Uses official Real-ESRGAN photographic weights (RealESRGAN_x2plus / RealESRGAN_x4plus)
    via isolated `.venv-enhancer` (DirectML/CUDA GPU with automatic CPU fallback).
  - Reconstructs uncompressed native source frames & portrait crops from CSV provenance
    whenever the source video is available (no double-upscaling, no full video re-analysis).
  - Falls back cleanly to controlled-resolution JPEG enhancement when source video is unavailable.
  - Locks LAB chroma (a/b color channels) to preserve original skin tones & lighting.
  - Adjustable AI blend strength (default 35%).
  - Zero GFPGAN, zero CodeFormer, zero generative face restoration, zero skin smoothing,
    zero halo sharpening.
  - Outputs JPEG Q100 4:4:4 inside Enhanced/Landscape/ and Enhanced/Portrait/ while
    preserving original DSCL / DSCP filenames and never overwriting original photographs.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image

from framepick.config import DEFAULT_OUTPUT_DIR, PROJECT_ROOT
from framepick.power_manager import SleepPreventionManager, get_sleep_manager
from framepick.enhancer.provenance import (
    ProvenanceIndex,
    ReconstructedSource,
    read_image_unicode,
    reconstruct_native_source,
)
from framepick.enhancer.rrdbnet import (
    DEFAULT_TILE_OVERLAP,
    DEFAULT_TILE_SIZE,
    OFFICIAL_REALESRGAN_MODELS,
    REALESRGAN_MODELS_DIR,
)

logger = logging.getLogger(__name__)

SUPPORTED_PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}

MODE_NATURAL = "Natural Enhancement"
MODE_FULL_LENGTH_PORTRAIT = "Full-Length Portrait Enhancement"
MODE_COMPRESSION_REDUCTION = "Compression Artifact Reduction"
MODE_STRONG = "Strong Enhancement"

ENHANCEMENT_MODES = (
    MODE_NATURAL,
    MODE_FULL_LENGTH_PORTRAIT,
    MODE_COMPRESSION_REDUCTION,
    MODE_STRONG,
)

MODE_SPECS: dict[str, dict[str, object]] = {
    MODE_NATURAL: {
        "model": "RealESRGAN_x2plus",
        "pre_denoise": "minimal",
        "chroma_lock": 0.95,
        "strength_scale": 1.0,
        "max_effective_blend": 0.75,
        "description": (
            "Default — Official RealESRGAN_x2plus. Conservatively reduces pixelation & artifacts "
            "while strictly preserving original faces, skin tones, lighting, and wedding details."
        ),
    },
    MODE_FULL_LENGTH_PORTRAIT: {
        "model": "RealESRGAN_x4plus",
        "pre_denoise": "bilateral_mild",
        "chroma_lock": 0.95,
        "strength_scale": 1.0,
        "max_effective_blend": 0.75,
        "description": (
            "Official RealESRGAN_x4plus (supersampled 4x → 3x downscale to 2160×3240) with mild "
            "edge-preserving denoise. Ideal for full-length ~720×1080 portrait crops."
        ),
    },
    MODE_COMPRESSION_REDUCTION: {
        "model": "RealESRGAN_x2plus",
        "pre_denoise": "compression_mild",
        "chroma_lock": 0.96,
        "strength_scale": 0.95,
        "max_effective_blend": 0.70,
        "description": (
            "Official RealESRGAN_x2plus with light chroma/luma deblocking for heavily compressed "
            "clips while avoiding artificial smoothing or sharpening halos."
        ),
    },
    MODE_STRONG: {
        "model": "RealESRGAN_x4plus",
        "pre_denoise": "bilateral_mild",
        "chroma_lock": 0.90,
        "strength_scale": 1.25,
        "max_effective_blend": 0.85,
        "description": (
            "Optional stronger RealESRGAN_x4plus detail recovery. Still identity-preserving — "
            "no GFPGAN/CodeFormer, no face replacement, no synthetic skin smoothing."
        ),
    },
}

DEFAULT_BLEND_STRENGTH = 35  # 35% default AI blend strength

TARGET_LANDSCAPE = (3840, 2160)
TARGET_PORTRAIT = (2160, 3240)

ENHANCER_VENV_PYTHON = PROJECT_ROOT / ".venv-enhancer" / "Scripts" / "python.exe"
if (
    not ENHANCER_VENV_PYTHON.is_file()
    and PROJECT_ROOT.parent.name == ".staging"
    and (PROJECT_ROOT.parent.parent / ".venv-enhancer" / "Scripts" / "python.exe").is_file()
):
    ENHANCER_VENV_PYTHON = PROJECT_ROOT.parent.parent / ".venv-enhancer" / "Scripts" / "python.exe"
ENHANCER_WORKER_SCRIPT = Path(__file__).resolve().parent / "worker.py"


def resolve_worker_python() -> Path:
    """Return the isolated .venv-enhancer Python if available, else current interpreter."""
    if ENHANCER_VENV_PYTHON.is_file():
        return ENHANCER_VENV_PYTHON
    return Path(sys.executable)


def discover_photos(paths: list[str | Path]) -> list[Path]:
    """Expand files and folders into a sorted unique list of supported photograph paths."""
    found: list[Path] = []
    seen: set[str] = set()
    for p in paths:
        path = Path(p)
        if path.is_file() and path.suffix.lower() in SUPPORTED_PHOTO_EXTS:
            key = str(path.resolve()).lower()
            if key not in seen:
                seen.add(key)
                found.append(path)
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_PHOTO_EXTS:
                    # Skip already-enhanced outputs if user selects the parent Output folder
                    parts_lower = [pt.lower() for pt in child.parts]
                    if "enhanced" in parts_lower or "thumbs" in parts_lower:
                        continue
                    key = str(child.resolve()).lower()
                    if key not in seen:
                        seen.add(key)
                        found.append(child)
    return found


def determine_target_dimensions(photo_path: Path, width: int, height: int, orientation: str) -> tuple[int, int]:
    """Preserve exact final dimensions (Landscape 3840x2160, Portrait 2160x3240)."""
    name_upper = photo_path.name.upper()
    is_portrait = orientation.lower().startswith("p") or height > width or name_upper.startswith("DSCP")

    if is_portrait:
        # Preserve standard 2:3 FramePick portrait target (including 2160x3238 -> 2160x3240)
        aspect = width / float(max(1, height))
        if abs(aspect - (2.0 / 3.0)) <= 0.04 or name_upper.startswith("DSCP"):
            return TARGET_PORTRAIT
        return (width, height)

    # Landscape
    aspect = width / float(max(1, height))
    if abs(aspect - (16.0 / 9.0)) <= 0.04 or name_upper.startswith("DSCL"):
        return TARGET_LANDSCAPE
    return (width, height)


def _apply_mild_pre_denoise(bgr: np.ndarray, kind: str, from_jpeg: bool) -> np.ndarray:
    """Apply conservative, edge-preserving denoising without plastic skin smoothing."""
    if kind == "minimal":
        if from_jpeg:
            # Tiny edge-preserving pass only on compressed JPEG inputs
            return cv2.bilateralFilter(bgr, d=3, sigmaColor=8, sigmaSpace=8)
        return bgr
    if kind == "bilateral_mild":
        return cv2.bilateralFilter(bgr, d=5, sigmaColor=12, sigmaSpace=12)
    if kind == "compression_mild":
        # Light YCbCr chroma + luma artifact suppression — preserves micro-texture & hair
        return cv2.fastNlMeansDenoisingColored(bgr, None, h=3, hColor=5, templateWindowSize=7, searchWindowSize=15)
    return bgr


def _prepare_working_input(
    source_bgr: np.ndarray,
    target_w: int,
    target_h: int,
    model_scale: int,
    used_source_video: bool,
) -> np.ndarray:
    """Compute controlled-resolution working input for Real-ESRGAN (never double-upscale 4K by 4x)."""
    sh, sw = source_bgr.shape[:2]

    if used_source_video:
        # Native uncompressed frame/crop from video:
        # - For x2plus: keep 100% native 1920x1080 or ~720x1080 directly.
        # - For x4plus: keep native ~720x1080 portrait at 100% native resolution (-> 2880x4320 -> 2160x3240);
        #   for native 1920x1080 landscape cap input at 1280x720 (-> 5120x2880 -> 3840x2160) so 4GB VRAM stays fast.
        if model_scale == 4 and max(sw, sh) > 1280:
            ratio = 1280.0 / float(max(sw, sh))
            nw = max(64, int(round(sw * ratio / 2.0)) * 2)
            nh = max(64, int(round(sh * ratio / 2.0)) * 2)
            return cv2.resize(source_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        return source_bgr

    # Standalone exported JPEG (already 3840x2160 or 2160x3240):
    # Scale down cleanly to native detail scale before running Real-ESRGAN so we never
    # upscale an already-upscaled 4K photo another 4x.
    if model_scale == 2:
        nw = max(64, int(round(target_w / 2.0)))
        nh = max(64, int(round(target_h / 2.0)))
    else:
        # 4x model: run at 1/3 target (1280x720 landscape, 720x1080 portrait) -> 4x -> supersampled downscale to exact target
        nw = max(64, int(round(target_w / 3.0)))
        nh = max(64, int(round(target_h / 3.0)))

    if sw > nw or sh > nh:
        return cv2.resize(source_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    return source_bgr


def _blend_preserving_color(
    base_bgr: np.ndarray,
    ai_bgr: np.ndarray,
    blend_alpha: float,
    chroma_lock: float = 0.95,
) -> np.ndarray:
    """Conservatively blend AI detail with original while locking LAB skin tones & lighting."""
    alpha = max(0.0, min(1.0, float(blend_alpha)))
    if alpha <= 1e-4:
        return base_bgr.copy()

    if ai_bgr.shape[:2] != base_bgr.shape[:2]:
        h, w = base_bgr.shape[:2]
        interp = cv2.INTER_AREA if (ai_bgr.shape[1] > w or ai_bgr.shape[0] > h) else cv2.INTER_LANCZOS4
        ai_bgr = cv2.resize(ai_bgr, (w, h), interpolation=interp)

    # Lock LAB color channels (a, b) close to original to preserve authentic skin tones & wedding lighting
    base_lab = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ai_lab = cv2.cvtColor(ai_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    lock = max(0.0, min(1.0, float(chroma_lock)))
    ai_lab[:, :, 1] = base_lab[:, :, 1] * lock + ai_lab[:, :, 1] * (1.0 - lock)
    ai_lab[:, :, 2] = base_lab[:, :, 2] * lock + ai_lab[:, :, 2] * (1.0 - lock)
    ai_color_locked = cv2.cvtColor(np.clip(ai_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    blended = cv2.addWeighted(base_bgr, 1.0 - alpha, ai_color_locked, alpha, 0.0)
    return blended


def _save_jpeg_q100_444(bgr: np.ndarray, dest_path: Path) -> Path:
    """Save enhanced photograph as JPEG Quality 100 with 4:4:4 chroma subsampling."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    pil_img.save(str(dest_path), format="JPEG", quality=100, subsampling=0, optimize=False)
    return dest_path


def _resolve_safe_output_path(input_path: Path, output_root: Path, orientation: str) -> Path:
    """Save inside Enhanced/Landscape/ or Enhanced/Portrait/, preserving original DSCL/DSCP name.

    Never overwrites the original source photograph.
    """
    sub = "Portrait" if orientation.lower().startswith("p") else "Landscape"
    folder = Path(output_root) / "Enhanced" / sub
    folder.mkdir(parents=True, exist_ok=True)

    stem = input_path.stem
    ext = ".JPG" if input_path.suffix.lower() in (".jpg", ".jpeg", "") else ".JPG"
    dest = folder / f"{stem}{ext}"

    # Safety guard: never overwrite original input file
    try:
        if dest.resolve() == input_path.resolve():
            dest = folder / f"{stem}_enhanced{ext}"
    except Exception:
        pass
    return dest


@dataclass
class EnhancementConfig:
    mode: str = MODE_NATURAL
    strength_percent: int = DEFAULT_BLEND_STRENGTH  # 0..100, default 35%
    output_dir: Path = DEFAULT_OUTPUT_DIR
    tile_size: int = DEFAULT_TILE_SIZE
    tile_overlap: int = DEFAULT_TILE_OVERLAP
    force_cpu: bool = False
    use_source_provenance: bool = True
    model_override: Optional[str] = None


@dataclass
class EnhancementProgress:
    stage: str  # "starting", "reconstructing", "enhancing", "blending", "saving", "done", "cancelled", "error"
    photo_index: int
    total_photos: int
    current_photo_name: str
    tile_done: int
    tile_total: int
    overall_fraction: float
    message: str
    acceleration: str = ""
    model_used: str = ""


@dataclass
class EnhancementResult:
    input_path: Path
    output_path: Optional[Path]
    orientation: str
    mode: str
    model_used: str
    strength_percent: int
    effective_blend: float
    used_source_video: bool
    source_note: str
    input_dimensions: tuple[int, int]
    working_dimensions: tuple[int, int]
    output_dimensions: tuple[int, int]
    acceleration: str
    elapsed_sec: float
    inference_sec: float
    peak_memory_mb: float
    tiles_processed: int
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.output_path is not None


ProgressCallback = Callable[[EnhancementProgress], None]


class _PersistentWorkerBridge:
    """Keeps the isolated `.venv-enhancer` Real-ESRGAN worker alive across sequential photos."""

    def __init__(self, force_cpu: bool = False) -> None:
        self.force_cpu = force_cpu
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.RLock()

    def _ensure_started(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        py = resolve_worker_python()
        cmd = [str(py), str(ENHANCER_WORKER_SCRIPT), "--server"]
        if self.force_cpu:
            cmd.append("--cpu")

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            creationflags=creation_flags,
        )
        return self._proc

    def probe(self) -> dict[str, object]:
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"cmd": "probe"}) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"Enhancer worker exited during probe: {err}")
            return json.loads(line)

    def run_tiled_inference(
        self,
        input_png: Path,
        output_png: Path,
        model_key: str,
        tile_size: int,
        tile_overlap: int,
        on_tile: Optional[Callable[[int, int], None]] = None,
    ) -> dict[str, object]:
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            payload = {
                "cmd": "enhance",
                "input_path": str(input_png),
                "output_path": str(output_png),
                "model": model_key,
                "tile_size": int(tile_size),
                "tile_overlap": int(tile_overlap),
            }
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()

            while True:
                line = proc.stdout.readline()
                if not line:
                    err = proc.stderr.read() if proc.stderr else ""
                    self.close()
                    raise RuntimeError(f"Enhancer worker terminated unexpectedly: {err.strip()}")
                msg = json.loads(line)
                ev = msg.get("event")
                if ev == "tile":
                    if on_tile is not None:
                        on_tile(int(msg.get("done", 0)), int(msg.get("total", 1)))
                    continue
                if ev == "done" and msg.get("ok"):
                    return dict(msg.get("meta") or {})
                raise RuntimeError(str(msg.get("error") or "Unknown enhancer worker error"))

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is None:
                return
            try:
                if proc.poll() is None:
                    if proc.stdin is not None and not proc.stdin.closed:
                        try:
                            proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                            proc.stdin.flush()
                        except Exception:
                            pass
                    try:
                        proc.wait(timeout=3)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=3)
                        except Exception:
                            pass
            finally:
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass


class PhotoEnhancerEngine:
    """Sequential offline AI Photo Enhancer with pause/cancel & provenance reconstruction."""

    def __init__(
        self,
        config: EnhancementConfig,
        pause_event: Optional[threading.Event] = None,
        cancel_event: Optional[threading.Event] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> None:
        self.config = config
        self.pause_event = pause_event
        self.cancel_event = cancel_event
        self.progress_callback = progress_callback
        self._bridge = _PersistentWorkerBridge(force_cpu=config.force_cpu)
        self._provenance = ProvenanceIndex([config.output_dir, DEFAULT_OUTPUT_DIR])
        self._paused_sec_accum: float = 0.0

    def probe_environment(self) -> dict[str, object]:
        return self._bridge.probe()

    def close(self) -> None:
        self._bridge.close()

    def _wait_if_paused(self) -> bool:
        if self.pause_event is not None and self.pause_event.is_set():
            t0 = time.perf_counter()
            while self.pause_event.is_set():
                if self.cancel_event is not None and self.cancel_event.is_set():
                    self._paused_sec_accum += time.perf_counter() - t0
                    return True
                time.sleep(0.1)
            self._paused_sec_accum += time.perf_counter() - t0
        return self.cancel_event is not None and self.cancel_event.is_set()

    def _emit(self, upd: EnhancementProgress) -> None:
        if self.progress_callback is not None:
            try:
                self.progress_callback(upd)
            except Exception:
                pass

    def _resolve_model_and_spec(self) -> tuple[str, dict[str, object]]:
        spec = MODE_SPECS.get(self.config.mode, MODE_SPECS[MODE_NATURAL])
        model_key = self.config.model_override or str(spec["model"])
        if model_key not in OFFICIAL_REALESRGAN_MODELS:
            model_key = "RealESRGAN_x2plus"
        return model_key, spec

    def enhance_single_in_memory(
        self,
        photo_path: str | Path,
        photo_index: int = 1,
        total_photos: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, EnhancementResult]:
        """Run enhancement and return (before_bgr_at_target, after_bgr_at_target, result_meta).

        Does NOT write to disk — ideal for Before/After 100% zoom preview and testing.
        """
        p = Path(photo_path)
        t0 = time.perf_counter()
        paused_start = self._paused_sec_accum
        model_key, spec = self._resolve_model_and_spec()
        scale = int(OFFICIAL_REALESRGAN_MODELS[model_key]["scale"])  # type: ignore[arg-type]

        def _active_elapsed() -> float:
            return max(1e-3, (time.perf_counter() - t0) - (self._paused_sec_accum - paused_start))

        self._emit(
            EnhancementProgress(
                stage="reconstructing",
                photo_index=photo_index,
                total_photos=total_photos,
                current_photo_name=p.name,
                tile_done=0,
                tile_total=0,
                overall_fraction=(photo_index - 1) / max(1, total_photos),
                message=f"Loading & checking provenance for {p.name}...",
                model_used=model_key,
            )
        )

        orig_bgr = read_image_unicode(p)
        oh, ow = orig_bgr.shape[:2]

        if self.config.use_source_provenance:
            recon: ReconstructedSource = reconstruct_native_source(p, orig_bgr, self._provenance)
        else:
            orient_guess = "Portrait" if oh > ow else "Landscape"
            recon = ReconstructedSource(
                bgr=orig_bgr,
                orientation=orient_guess,
                used_source_video=False,
                note="Direct JPEG enhancement (provenance disabled)",
            )

        target_w, target_h = determine_target_dimensions(p, ow, oh, recon.orientation)

        # Build clean baseline image at exact target dimensions for conservative blending
        if recon.used_source_video:
            base_bgr = cv2.resize(recon.bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        elif (ow, oh) != (target_w, target_h):
            base_bgr = cv2.resize(orig_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            base_bgr = orig_bgr

        # Prepare controlled-resolution working input (never blindly upscale 4K another 4x)
        work_bgr = _prepare_working_input(
            recon.bgr,
            target_w=target_w,
            target_h=target_h,
            model_scale=scale,
            used_source_video=recon.used_source_video,
        )
        work_bgr = _apply_mild_pre_denoise(
            work_bgr,
            kind=str(spec["pre_denoise"]),
            from_jpeg=(not recon.used_source_video),
        )
        wh, ww = work_bgr.shape[:2]

        with tempfile.TemporaryDirectory(prefix="framepick_enh_") as td:
            in_png = Path(td) / "in.png"
            out_png = Path(td) / "out.png"
            ok, buf = cv2.imencode(".png", work_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise RuntimeError("Failed to encode temporary PNG for worker")
            in_png.write_bytes(buf.tobytes())

            def _on_tile(done_t: int, total_t: int) -> None:
                frac = ((photo_index - 1) + 0.08 + 0.84 * (done_t / max(1, total_t))) / max(1, total_photos)
                self._emit(
                    EnhancementProgress(
                        stage="enhancing",
                        photo_index=photo_index,
                        total_photos=total_photos,
                        current_photo_name=p.name,
                        tile_done=done_t,
                        tile_total=total_t,
                        overall_fraction=frac,
                        message=f"Enhancing {p.name} ({model_key}): tile {done_t}/{total_t}",
                        model_used=model_key,
                    )
                )

            meta = self._bridge.run_tiled_inference(
                input_png=in_png,
                output_png=out_png,
                model_key=model_key,
                tile_size=self.config.tile_size,
                tile_overlap=self.config.tile_overlap,
                on_tile=_on_tile,
            )
            ai_bgr = read_image_unicode(out_png)

        self._emit(
            EnhancementProgress(
                stage="blending",
                photo_index=photo_index,
                total_photos=total_photos,
                current_photo_name=p.name,
                tile_done=int(meta.get("tiles_processed", 0)),
                tile_total=int(meta.get("tiles_processed", 0)),
                overall_fraction=((photo_index - 1) + 0.94) / max(1, total_photos),
                message=f"Blending & color-locking {p.name} ({self.config.strength_percent}%)...",
                acceleration=str(meta.get("acceleration", "")),
                model_used=model_key,
            )
        )

        # Effective conservative blend strength
        raw_strength = max(0.0, min(1.0, float(self.config.strength_percent) / 100.0))
        scaled = raw_strength * float(spec["strength_scale"])
        effective_alpha = min(float(spec["max_effective_blend"]), scaled) if raw_strength > 0 else 0.0

        enhanced_bgr = _blend_preserving_color(
            base_bgr=base_bgr,
            ai_bgr=ai_bgr,
            blend_alpha=effective_alpha,
            chroma_lock=float(spec["chroma_lock"]),
        )

        # Before reference for UI preview is always the original exported photo at target size
        before_bgr = (
            cv2.resize(orig_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            if (ow, oh) != (target_w, target_h)
            else orig_bgr
        )

        elapsed = _active_elapsed()
        res = EnhancementResult(
            input_path=p,
            output_path=None,
            orientation=recon.orientation,
            mode=self.config.mode,
            model_used=model_key,
            strength_percent=int(self.config.strength_percent),
            effective_blend=round(effective_alpha, 3),
            used_source_video=recon.used_source_video,
            source_note=recon.note,
            input_dimensions=(ow, oh),
            working_dimensions=(ww, wh),
            output_dimensions=(target_w, target_h),
            acceleration=str(meta.get("acceleration", "CPU")),
            elapsed_sec=round(elapsed, 3),
            inference_sec=float(meta.get("inference_sec", 0.0)),
            peak_memory_mb=float(meta.get("peak_memory_mb", 0.0)),
            tiles_processed=int(meta.get("tiles_processed", 0)),
        )
        return before_bgr, enhanced_bgr, res

    def enhance_photo(
        self,
        photo_path: str | Path,
        photo_index: int = 1,
        total_photos: int = 1,
    ) -> EnhancementResult:
        p = Path(photo_path)
        try:
            _before, enhanced_bgr, res = self.enhance_single_in_memory(
                p,
                photo_index=photo_index,
                total_photos=total_photos,
            )
            dest = _resolve_safe_output_path(p, self.config.output_dir, res.orientation)
            self._emit(
                EnhancementProgress(
                    stage="saving",
                    photo_index=photo_index,
                    total_photos=total_photos,
                    current_photo_name=p.name,
                    tile_done=res.tiles_processed,
                    tile_total=res.tiles_processed,
                    overall_fraction=((photo_index - 1) + 0.98) / max(1, total_photos),
                    message=f"Saving JPEG Q100 4:4:4 → {dest.name}",
                    acceleration=res.acceleration,
                    model_used=res.model_used,
                )
            )
            _save_jpeg_q100_444(enhanced_bgr, dest)
            res.output_path = dest
            return res
        except Exception as exc:
            logger.exception("Enhancement failed for %s: %s", p, exc)
            return EnhancementResult(
                input_path=p,
                output_path=None,
                orientation="Landscape",
                mode=self.config.mode,
                model_used=self.config.model_override or "",
                strength_percent=int(self.config.strength_percent),
                effective_blend=0.0,
                used_source_video=False,
                source_note="",
                input_dimensions=(0, 0),
                working_dimensions=(0, 0),
                output_dimensions=(0, 0),
                acceleration="",
                elapsed_sec=0.0,
                inference_sec=0.0,
                peak_memory_mb=0.0,
                tiles_processed=0,
                error=str(exc),
            )

    def enhance_batch(
        self,
        photo_paths: list[str | Path],
        sleep_manager: Optional[SleepPreventionManager] = None,
        on_photo_complete: Optional[Callable[[EnhancementResult], None]] = None,
    ) -> list[EnhancementResult]:
        photos = discover_photos(photo_paths)
        results: list[EnhancementResult] = []
        self._paused_sec_accum = 0.0
        sm = sleep_manager or get_sleep_manager()
        sm.acquire("ai_enhancer")
        try:
            for idx, p in enumerate(photos, start=1):
                if self.pause_event is not None and self.pause_event.is_set():
                    sm.release("ai_enhancer")
                    cancelled = self._wait_if_paused()
                    if not cancelled:
                        sm.acquire("ai_enhancer")
                    else:
                        self._emit(
                            EnhancementProgress(
                                stage="cancelled",
                                photo_index=idx,
                                total_photos=len(photos),
                                current_photo_name=p.name,
                                tile_done=0,
                                tile_total=0,
                                overall_fraction=(idx - 1) / max(1, len(photos)),
                                message="Enhancement cancelled by user.",
                            )
                        )
                        break
                elif self._wait_if_paused():
                    self._emit(
                        EnhancementProgress(
                            stage="cancelled",
                            photo_index=idx,
                            total_photos=len(photos),
                            current_photo_name=p.name,
                            tile_done=0,
                            tile_total=0,
                            overall_fraction=(idx - 1) / max(1, len(photos)),
                            message="Enhancement cancelled by user.",
                        )
                    )
                    break

                res = self.enhance_photo(p, photo_index=idx, total_photos=len(photos))
                results.append(res)
                if on_photo_complete is not None:
                    try:
                        on_photo_complete(res)
                    except Exception as exc:
                        logger.debug("on_photo_complete callback failed for %s: %s", p.name, exc)

                self._emit(
                    EnhancementProgress(
                        stage="done" if idx == len(photos) else "enhancing",
                        photo_index=idx,
                        total_photos=len(photos),
                        current_photo_name=p.name,
                        tile_done=res.tiles_processed,
                        tile_total=res.tiles_processed,
                        overall_fraction=idx / max(1, len(photos)),
                        message=(
                            f"Enhanced {idx}/{len(photos)}: {p.name} ({res.elapsed_sec:.1f}s, {res.acceleration})"
                            if res.ok
                            else f"Failed {p.name}: {res.error}"
                        ),
                        acceleration=res.acceleration,
                        model_used=res.model_used,
                    )
                )
        finally:
            sm.release("ai_enhancer")

        return results
