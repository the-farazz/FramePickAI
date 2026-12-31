"""Comprehensive regression & Before/After benchmark suite for FramePick AI
Refinement & Stability Upgrade (runs strictly inside staging .tmp\\).

Covers:
  1. Automatic Before/After Preview (single, multi, Up/Down keyboard nav, cache/RAM, stale guard, errors, zoom/pan)
  2. Exact Portrait Output Resolution (even/odd dims, headroom tightening, Best/Alt JPEG Q100 4:4:4, Enhancer, Landscape)
  3. Auto Detect Scene Stability (all 8 scenarios, 24/25/30/50/60 FPS invariance, Before/After speed/quality/RAM benchmark)
"""

from __future__ import annotations

import ctypes
import importlib.util
import shutil
import sys
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import cv2
import numpy as np
from PIL import Image, JpegImagePlugin

STAGING_ROOT = Path(__file__).resolve().parent.parent
PROD_ROOT = STAGING_ROOT.parent.parent
if str(STAGING_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGING_ROOT))

from framepick.auto_classifier import (
    LiveAutoDetector,
    segment_video_scenes,
    select_prominent_foreground_faces,
)
from framepick.config import (
    ORIENT_BOTH,
    RES_2X_UHD,
    RES_CUSTOM,
    RES_ORIGINAL,
    ExtractionConfig,
    compute_portrait_target_dimensions,
    compute_target_dimensions,
)
from framepick.deduplicator import select_distinct_frames_by_scenes
from framepick.enhancer.engine import (
    EnhancementConfig,
    EnhancementResult,
    PhotoEnhancerEngine,
    determine_target_dimensions,
)
from framepick.exporter import export_video_results, save_image_exact, save_portrait_image
from framepick.gui.enhancer_window import (
    AIPhotoEnhancerWindow,
    PreviewPairCache,
    load_saved_preview_pair,
)
from framepick.gui.theme import apply_dark_theme
from framepick.models_data import FaceMetrics, FrameMetrics, SelectedCandidate, VideoMetadata
from framepick.portrait_cropper import compute_smart_portrait_crop
from framepick.scorer import score_frames_by_scenes

TMP_BASE = STAGING_ROOT / ".tmp"
TMP_BASE.mkdir(parents=True, exist_ok=True)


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


def _get_rss_mb() -> tuple[float, float]:
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return (counters.WorkingSetSize / (1024**2), counters.PeakWorkingSetSize / (1024**2))
    return (0.0, 0.0)


def _load_baseline_auto_classifier():
    """Load pre-refinement baseline auto_classifier.py strictly read-only for Before/After benchmark."""
    if STAGING_ROOT.parent.name == ".staging":
        path = STAGING_ROOT.parent.parent / "framepick" / "auto_classifier.py"
    else:
        baks = sorted((STAGING_ROOT / ".cache").glob("backup_before_refinement_stability_*/framepick/auto_classifier.py"))
        path = baks[-1] if baks else (STAGING_ROOT / "framepick" / "auto_classifier.py")
    spec = importlib.util.spec_from_file_location("_baseline_auto_classifier", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_baseline_auto_classifier"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _mk_face(
    x1: int, y1: int, x2: int, y2: int,
    *,
    conf: float = 0.94, sharp: float = 160.0, eyes_open: float = 0.88,
    cam_facing: float = 0.88, smile: float = 0.22, nat_expr: float = 0.56,
    yaw: float = 2.0, has_lm: bool = True, fw: int = 1920, fh: int = 1080,
) -> FaceMetrics:
    area = max(1, (x2 - x1) * (y2 - y1)) / float(fw * fh)
    return FaceMetrics(
        bbox=(x1, y1, x2, y2), confidence=conf, area_ratio=area,
        is_foreground=True, has_landmarks=has_lm, raw_sharpness=sharp,
        eye_open_score=eyes_open, camera_facing_score=cam_facing,
        smile_score=smile, natural_expression_score=nat_expr, head_yaw_deg=yaw,
    )


def _mk_frame(
    idx: int, ts: float, faces: list[FaceMetrics],
    *,
    sharp: float = 155.0, detail: float = 0.14, exp: float = 0.80,
    motion_stab: float = 0.88, diff_mean: float = 4.0,
    dhash: int = 0, phash: int = 0, fw: int = 1920, fh: int = 1080,
) -> FrameMetrics:
    return FrameMetrics(
        frame_index=idx, pts=int(round(ts * 1000)), timestamp_sec=ts,
        frame_width=fw, frame_height=fh,
        global_sharpness=sharp, central_sharpness=sharp,
        motion_stability_score=motion_stab, frame_diff_mean=diff_mean,
        exposure_score=exp, detail_density=detail,
        dhash=dhash, phash=phash, faces=faces,
        total_faces=len(faces), foreground_faces=len(faces),
    )


def _write_jpeg(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (240, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), rgb, dtype=np.uint8)
    Image.fromarray(arr).save(str(path), format="JPEG", quality=100, subsampling=0)
    return path


def _make_enh_result(inp: Path, out: Path | None, dims=(240, 160), strength=35, error=None) -> EnhancementResult:
    return EnhancementResult(
        input_path=inp, output_path=out, orientation="Landscape",
        mode="Natural Enhancement", model_used="RealESRGAN_x2plus",
        strength_percent=strength, effective_blend=strength / 100.0,
        used_source_video=False, source_note="Synthetic",
        input_dimensions=dims, working_dimensions=dims, output_dimensions=dims,
        acceleration="CPU", elapsed_sec=0.15, inference_sec=0.12,
        peak_memory_mb=120.0, tiles_processed=1, error=error,
    )


def _drain(root: tk.Tk, win: AIPhotoEnhancerWindow, pred, timeout_sec: float = 3.0) -> None:
    end = time.monotonic() + timeout_sec
    while time.monotonic() < end:
        try:
            win._poll_queue()
        except tk.TclError:
            pass
        root.update()
        if pred():
            return
        time.sleep(0.02)


class PreviewWorkflowTests(unittest.TestCase):
    """Improvement 1: Automatic Before/After Preview + Keyboard Up/Down + Cache Bounds."""

    def setUp(self) -> None:
        self.work_dir = Path(tempfile.mkdtemp(prefix="ref_prev_", dir=str(TMP_BASE)))
        self.src_dir = self.work_dir / "src"
        self.out_dir = self.work_dir / "out"
        self.src_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.root = tk.Tk()
        self.root.withdraw()
        apply_dark_theme(self.root)
        self.win = AIPhotoEnhancerWindow(self.root, default_output_dir=self.out_dir, probe_hardware=False)
        self.win.geometry("1220x860+0+0")
        self.root.update_idletasks()

    def tearDown(self) -> None:
        for obj in (self.win, self.root):
            try:
                obj.destroy()
            except Exception:
                pass
        shutil.rmtree(self.work_dir, ignore_errors=True)

    def test_01_single_photo_auto_preview_no_extra_ai(self) -> None:
        inp = _write_jpeg(self.src_dir / "DSCL20681.JPG", (20, 40, 200))
        sav = _write_jpeg(self.out_dir / "Enhanced" / "Landscape" / "DSCL20681.JPG", (210, 50, 30))
        self.win._append_photos([inp])

        def fake_batch(self_eng, photos, sleep_manager=None, on_photo_complete=None):
            res = _make_enh_result(inp, sav)
            if on_photo_complete:
                on_photo_complete(res)
            return [res]

        with patch.object(PhotoEnhancerEngine, "enhance_batch", fake_batch), \
             patch.object(PhotoEnhancerEngine, "enhance_single_in_memory", side_effect=AssertionError("No AI rerun!")):
            self.win._start()
            _drain(self.root, self.win, lambda: (not self.win._is_running) and self.win._preview_mode == "saved")

        self.assertEqual(self.win._preview_mode, "saved")
        self.assertEqual(self.win._preview_badge_var.get(), "SAVED OUTPUT")
        self.assertGreater(float(self.win._preview_before_rgb[:, :, 2].mean()), 150.0)
        self.assertGreater(float(self.win._preview_after_rgb[:, :, 0].mean()), 150.0)

    def test_02_multi_photo_click_and_keyboard_up_down_and_cache(self) -> None:
        inps = [_write_jpeg(self.src_dir / f"DSCL2070{i}.JPG", (30 * i, 40, 180)) for i in range(1, 5)]
        savs = [
            _write_jpeg(self.out_dir / "Enhanced" / "Landscape" / f"DSCL2070{i}.JPG", (200 if i == 1 else 40, 200 if i == 2 else 40, 200 if i == 3 else 40))
            for i in range(1, 5)
        ]
        self.win._append_photos(inps)

        def fake_batch(self_eng, photos, sleep_manager=None, on_photo_complete=None):
            out = [_make_enh_result(inps[0], savs[0]), _make_enh_result(inps[1], savs[1]), _make_enh_result(inps[2], savs[2]), _make_enh_result(inps[3], None, error="fail")]
            for r in out:
                if on_photo_complete:
                    on_photo_complete(r)
            return out

        with patch.object(PhotoEnhancerEngine, "enhance_batch", fake_batch), \
             patch.object(PhotoEnhancerEngine, "enhance_single_in_memory", side_effect=AssertionError("No AI rerun!")):
            self.win._start()
            _drain(self.root, self.win, lambda: (not self.win._is_running) and self.win._preview_mode == "saved")

            self.assertEqual(self.win._completed_listbox.size(), 3)
            self.assertEqual(self.win._completed_summary_var.get(), "3 enhanced • 1 failed")
            self.assertEqual(self.win._active_preview_result.input_path, inps[0])

            # Keyboard Down -> index 1
            self.win._step_completed_selection(1)
            _drain(self.root, self.win, lambda: self.win._preview_mode == "saved" and self.win._active_preview_result.input_path == inps[1])
            self.assertEqual(int(self.win._completed_listbox.curselection()[0]), 1)

            # Keyboard Down -> index 2
            self.win._step_completed_selection(1)
            _drain(self.root, self.win, lambda: self.win._preview_mode == "saved" and self.win._active_preview_result.input_path == inps[2])
            self.assertEqual(int(self.win._completed_listbox.curselection()[0]), 2)

            # Keyboard Down at end stays clamped at index 2
            self.win._step_completed_selection(1)
            self.assertEqual(int(self.win._completed_listbox.curselection()[0]), 2)

            # Keyboard Up -> index 1 (MUST be LRU cache hit!)
            hits_before = self.win._preview_cache.hits
            self.win._step_completed_selection(-1)
            self.assertEqual(int(self.win._completed_listbox.curselection()[0]), 1)
            self.assertEqual(self.win._preview_cache.hits, hits_before + 1)
            self.assertGreater(self.win._preview_cache.estimated_bytes(), 0)
            self.assertIn("Cached", self.win._preview_info_var.get())

            # Rapid Up -> index 0 (cache hit)
            self.win._step_completed_selection(-1)
            self.assertEqual(int(self.win._completed_listbox.curselection()[0]), 0)
            self.assertEqual(self.win._preview_cache.hits, hits_before + 2)

    def test_03_stale_guard_zoom_pan_temp_vs_saved_and_errors(self) -> None:
        inp1 = _write_jpeg(self.src_dir / "DSCL20801.JPG", (30, 50, 90), size=(600, 400))
        sav1 = _write_jpeg(self.out_dir / "Enhanced" / "Landscape" / "DSCL20801.JPG", (50, 210, 80), size=(600, 400))
        inp2 = _write_jpeg(self.src_dir / "DSCL20802.JPG", (30, 50, 90), size=(600, 400))
        sav2 = _write_jpeg(self.out_dir / "Enhanced" / "Landscape" / "DSCL20802.JPG", (210, 50, 80), size=(600, 400))
        self.win._append_photos([inp1, inp2])
        r1 = _make_enh_result(inp1, sav1, dims=(600, 400))
        r2 = _make_enh_result(inp2, sav2, dims=(600, 400))
        self.win._register_result(r1, auto_display_first=True)
        self.win._register_result(r2, auto_display_first=False)
        _drain(self.root, self.win, lambda: self.win._preview_mode == "saved")

        # Stale async completion ignored
        cur_req = self.win._preview_request_id
        stale = np.full((400, 600, 3), (0, 0, 255), dtype=np.uint8)
        self.win._ui_queue.put(("saved_preview_ready", (cur_req - 1, r2, stale, stale)))
        self.win._poll_queue()
        self.assertEqual(self.win._active_preview_result.input_path, inp1)

        # Manual temporary preview clearly distinguished from saved
        def fake_temp(self_eng, target, photo_index=1, total_photos=1):
            return stale, stale, _make_enh_result(inp1, None, dims=(600, 400), strength=60)

        with patch.object(PhotoEnhancerEngine, "enhance_single_in_memory", fake_temp):
            self.win._run_preview()
            _drain(self.root, self.win, lambda: self.win._preview_mode == "temporary")
        self.assertEqual(self.win._preview_badge_var.get(), "TEMPORARY PREVIEW (Not Saved)")

        # Fit <-> 100% zoom & synchronized pan drag
        self.win._toggle_zoom()
        self.assertTrue(self.win._preview_zoom_100)
        cx0, cy0 = self.win._pan_cx, self.win._pan_cy
        self.win._on_pan_start(type("E", (), {"x": 200, "y": 150})())
        self.win._on_pan_drag(type("E", (), {"x": 150, "y": 120})())
        self.assertNotEqual((self.win._pan_cx, self.win._pan_cy), (cx0, cy0))
        self.win._toggle_zoom()

        # Missing file clears stale canvas cleanly
        sav1.unlink()
        self.win._preview_cache.clear()
        self.win._display_saved_result(r1)
        self.assertEqual(self.win._preview_mode, "error")
        self.assertEqual(self.win._preview_badge_var.get(), "PREVIEW UNAVAILABLE")
        self.assertIsNone(self.win._preview_after_rgb)

    def test_04_cache_eviction_ram_bound_and_re_enhancement_invalidation(self) -> None:
        cache = PreviewPairCache(max_entries=2)
        inp = _write_jpeg(self.src_dir / "A.JPG", (10, 10, 10))
        out1 = _write_jpeg(self.out_dir / "A.JPG", (100, 10, 10))
        out2 = _write_jpeg(self.out_dir / "B.JPG", (10, 100, 10))
        out3 = _write_jpeg(self.out_dir / "C.JPG", (10, 10, 100))
        b, a = load_saved_preview_pair(inp, out1)
        pair_bytes = int(b.nbytes + a.nbytes)
        cache.put(inp, out1, b, a)
        cache.put(inp, out2, b, a)
        cache.put(inp, out3, b, a)
        self.assertEqual(len(cache), 2)
        self.assertEqual(cache.estimated_bytes(), pair_bytes * 2)
        self.assertIsNone(cache.get(inp, out1))

        # Re-enhance out3 with different size/mtime -> automatic miss
        time.sleep(0.02)
        _write_jpeg(out3, (220, 220, 10), size=(260, 170))
        self.assertIsNone(cache.get(inp, out3))


class PortraitResolutionTests(unittest.TestCase):
    """Improvement 2: Exact 2160x3240 Portrait Output Resolution Across All Paths."""

    def setUp(self) -> None:
        self.work_dir = Path(tempfile.mkdtemp(prefix="ref_port_", dir=str(TMP_BASE)))

    def tearDown(self) -> None:
        shutil.rmtree(self.work_dir, ignore_errors=True)

    def test_01_even_odd_and_headroom_tightening_exact_2160x3240(self) -> None:
        cases = [
            (1920, 1080, "standard 1080p even"),
            (1920, 1079, "odd height"),
            (1919, 1079, "odd width & height"),
            (1280, 720, "720p"),
            (2560, 1440, "1440p"),
            (3840, 2160, "4K"),
            (1440, 1080, "4:3"),
            (1920, 800, "ultrawide"),
        ]
        results_summary = []
        for w, h, label in cases:
            bgr = np.full((h, w, 3), (60, 80, 110), dtype=np.uint8)
            fx1, fy1 = int(w * 0.42), int(h * 0.18)
            fx2, fy2 = int(w * 0.56), int(h * 0.44)
            face = _mk_face(fx1, fy1, fx2, fy2, fw=w, fh=h)
            dec = compute_smart_portrait_crop(bgr, [face], mode="Portrait", aspect_ratio=(2, 3))
            self.assertTrue(dec.suitable and dec.crop_box is not None, f"Failed on {label}")
            x1, y1, x2, y2 = dec.crop_box
            cw, ch = x2 - x1, y2 - y1
            self.assertEqual(cw * 3, ch * 2, f"Not exact integer 2:3 on {label}: {cw}x{ch}")
            tw, th = compute_portrait_target_dimensions(cw, ch, RES_2X_UHD)
            self.assertEqual((tw, th), (2160, 3240), f"Wrong target on {label}: {tw}x{th}")
            # Subject face preserved inside crop
            self.assertLessEqual(x1, fx1)
            self.assertGreaterEqual(x2, fx2)
            self.assertLessEqual(y1, fy1)
            self.assertGreaterEqual(y2, fy2)
            results_summary.append((f"{w}x{h} ({label})", f"{cw}x{ch}", f"{tw}x{th}"))

        # Exact distant-subject headroom-tightening case that previously produced 591x886 -> 2160x3238!
        bgr_1080 = np.full((1080, 1920, 3), (60, 80, 110), dtype=np.uint8)
        distant_face = _mk_face(900, 310, 990, 405, fw=1920, fh=1080)  # height = 95px (< 0.13*1080)
        dec_d = compute_smart_portrait_crop(bgr_1080, [distant_face], mode="Portrait", aspect_ratio=(2, 3))
        self.assertTrue(dec_d.suitable and dec_d.crop_box is not None)
        dx1, dy1, dx2, dy2 = dec_d.crop_box
        dcw, dch = dx2 - dx1, dy2 - dy1
        self.assertEqual(dcw * 3, dch * 2, f"Distant headroom tighten not exact 2:3: {dcw}x{dch}")
        dtw, dth = compute_portrait_target_dimensions(dcw, dch, RES_2X_UHD)
        self.assertEqual((dtw, dth), (2160, 3240))
        results_summary.append(("1920x1080 (headroom tighten)", f"{dcw}x{dch}", f"{dtw}x{dth}"))

        # Print exact verification table
        print("\n=== PORTRAIT RESOLUTION VERIFICATION ===")
        for src, crop, out in results_summary:
            print(f"  {src:<32} -> crop {crop:<10} -> export {out}")

    def test_02_real_jpeg_best_alt_landscape_and_enhancer_dimensions(self) -> None:
        # Real synthetic 1920x1080 MOV (2 frames) to exercise export_video_results for Best + Alt
        vid_path = self.work_dir / "NWV_9901.MOV"
        container = av.open(str(vid_path), mode="w")
        stream = container.add_stream("h264", rate=25)
        stream.cctx.width = 1920
        stream.cctx.height = 1080
        stream.cctx.pix_fmt = "yuv420p"
        pts_list = []
        for i in range(4):
            arr = np.full((1080, 1920, 3), (40 + i * 20, 80, 140), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
            pts_list.append(i)
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()

        meta = VideoMetadata(
            path=vid_path, filename=vid_path.name, stem=vid_path.stem,
            width=1920, height=1080, fps=25.0, duration_sec=0.16,
            frame_count=4, bitrate_bps=1_000_000, codec="h264",
            file_size_bytes=vid_path.stat().st_size,
        )
        # Distant subject triggers the exact headroom-tightening path that previously caused 2160x3238
        dist_face = _mk_face(900, 310, 990, 405, fw=1920, fh=1080)
        best_c = SelectedCandidate(
            video_path=vid_path, video_stem=vid_path.stem, resolution="1920x1080",
            tier="best", rank_in_video=1,
            metrics=_mk_frame(0, 0.0, [dist_face]), mode="Portrait",
        )
        alt_c = SelectedCandidate(
            video_path=vid_path, video_stem=vid_path.stem, resolution="1920x1080",
            tier="alternative", rank_in_video=1,
            metrics=_mk_frame(2, 0.08, [dist_face]), mode="Portrait",
        )
        out_dir = self.work_dir / "Output"
        cfg = ExtractionConfig(
            mode="Portrait", output_resolution_mode=RES_2X_UHD,
            export_orientation=ORIENT_BOTH, export_format="jpeg",
            jpeg_quality=100, jpeg_subsampling=0, output_dir=out_dir,
            generate_html=False, generate_csv=False, save_thumbnails=False,
        )
        export_video_results(meta, [best_c], [alt_c], cfg)

        for label, lp, pp in [
            ("Best", best_c.exported_path, best_c.portrait_exported_path),
            ("Alternative", alt_c.exported_path, alt_c.portrait_exported_path),
        ]:
            self.assertIsNotNone(lp)
            self.assertIsNotNone(pp)
            with Image.open(lp) as im:
                self.assertEqual(im.size, (3840, 2160), f"{label} Landscape wrong size: {im.size}")
                self.assertEqual(JpegImagePlugin.get_sampling(im), 0, f"{label} Landscape not 4:4:4")
            with Image.open(pp) as im:
                self.assertEqual(im.size, (2160, 3240), f"{label} Portrait wrong size: {im.size}")
                self.assertEqual(JpegImagePlugin.get_sampling(im), 0, f"{label} Portrait not 4:4:4")

        # AI Photo Enhancer target dimension parity
        self.assertEqual(determine_target_dimensions(Path("DSCP99011.JPG"), 2160, 3238, "Portrait"), (2160, 3240))
        self.assertEqual(determine_target_dimensions(Path("DSCP99011.JPG"), 590, 885, "Portrait"), (2160, 3240))
        self.assertEqual(determine_target_dimensions(Path("DSCL99011.JPG"), 1920, 1080, "Landscape"), (3840, 2160))

        # Landscape aspect preservation regression
        self.assertEqual(compute_target_dimensions(1920, 1080, RES_2X_UHD), (3840, 2160))


class AutoDetectStabilityTests(unittest.TestCase):
    """Improvement 3: Auto Detect Scene Stability + Multi-FPS + Before/After Benchmark."""

    def _build_timeline_frames(self, fps: float, duration_sec: float = 20.0) -> tuple[list[FrameMetrics], list[str]]:
        """Identical 20s wedding timeline with:
        0-5s: Portrait (with 0.6s dropout at 2.0-2.6s & brief 0.35s soft bg guest at 3.8-4.15s)
        5-10s: Hard cut -> Couple (with soft bokeh guest at 7.0-7.5s)
        10-15s: Hard cut -> Family Group (4 subjects)
        15-20s: Hard cut -> Couple + Candid (laughing)
        """
        n = int(round(duration_sec * fps))
        frames: list[FrameMetrics] = []
        gt: list[str] = []
        shot_hashes = [
            (0x0000000000000000, 0x0000000000000000),
            (0x0000FFFF0000FFFF, 0x0000FFFF0000FFFF),
            (0xFFFF0000FFFF0000, 0xFFFF0000FFFF0000),
            (0xF0F0F0F00F0F0F0F, 0xF0F0F0F00F0F0F0F),
        ]
        for i in range(n):
            ts = i / fps
            if ts < 5.0:
                dh, ph = shot_hashes[0]
                if 2.0 <= ts < 2.6:
                    faces = []  # temporary face dropout
                elif 3.8 <= ts < 4.15:
                    # soft background guest (52% scale, bokeh sharp 40 vs 180)
                    faces = [_mk_face(820, 220, 1060, 500, sharp=180.0), _mk_face(1320, 300, 1445, 445, sharp=40.0)]
                else:
                    faces = [_mk_face(820, 220, 1060, 500, sharp=180.0)]
                gt.append("Portrait")
            elif ts < 10.0:
                dh, ph = shot_hashes[1]
                faces = [_mk_face(640, 230, 860, 490, sharp=170.0), _mk_face(1020, 240, 1230, 495, sharp=165.0)]
                if 7.0 <= ts < 7.5:
                    faces.append(_mk_face(1450, 310, 1560, 440, sharp=38.0))
                gt.append("Couple")
            elif ts < 15.0:
                dh, ph = shot_hashes[2]
                faces = [_mk_face(280 + k * 310, 240, 450 + k * 310, 445, sharp=155.0) for k in range(4)]
                gt.append("Family Group")
            else:
                dh, ph = shot_hashes[3]
                faces = [
                    _mk_face(650, 225, 865, 485, sharp=175.0, smile=0.86, nat_expr=0.90, cam_facing=0.45, yaw=24.0),
                    _mk_face(1015, 235, 1230, 495, sharp=172.0, smile=0.88, nat_expr=0.92, cam_facing=0.42, yaw=-25.0),
                ]
                gt.append("Couple")
            frames.append(_mk_frame(i, ts, faces, sharp=165.0, dhash=dh, phash=ph))
        return frames, gt

    def test_01_multi_fps_consistency_24_25_30_50_60(self) -> None:
        results = {}
        print("\n=== MULTI-FPS CONSISTENCY (24 / 25 / 30 / 50 / 60 FPS) ===")
        for fps in (24, 25, 30, 50, 60):
            frames, _gt = self._build_timeline_frames(float(fps), duration_sec=20.0)
            segs = segment_video_scenes(frames)
            modes = [s.display_mode for s in segs]
            results[fps] = modes
            print(f"  {fps:>2} FPS ({len(frames):>4} fr): {len(segs)} scenes -> {modes}")
            self.assertEqual(len(segs), 4, f"{fps} FPS expected 4 scenes, got {len(segs)}: {modes}")
            self.assertEqual(segs[0].primary_mode, "Portrait")
            self.assertEqual(segs[1].primary_mode, "Couple")
            self.assertEqual(segs[2].primary_mode, "Family Group")
            self.assertEqual(segs[3].primary_mode, "Couple")
            self.assertIn("Candid", segs[3].modifiers)
        # Identical primary + modifier sequence across ALL 5 frame rates
        ref = results[25]
        for fps in (24, 30, 50, 60):
            self.assertEqual(results[fps], ref, f"Mismatch between {fps} FPS and 25 FPS")

    def test_02_scenarios_cutaways_bg_guests_and_transitions(self) -> None:
        # Background guest (~56% scale, bokeh soft 45 vs 185) rejected -> stays Portrait
        bg_faces = [
            _mk_face(820, 220, 1060, 500, sharp=185.0),
            _mk_face(1300, 290, 1434, 446, sharp=45.0),  # 56% scale, soft bokeh
        ]
        self.assertEqual(len(select_prominent_foreground_faces(bg_faces, 1920, 1080)), 1)

        # Genuine rapid hard-cut cutaway (0.8s Details shot inside Portrait) preserved!
        cut_frames: list[FrameMetrics] = []
        for i in range(125):  # 5s @ 25 FPS
            ts = i / 25.0
            if 2.0 <= ts < 2.8:
                cut_frames.append(_mk_frame(i, ts, [], sharp=210.0, detail=0.38, exp=0.82, dhash=0xFFFFFFFF00000000, phash=0xFFFFFFFF00000000))
            else:
                cut_frames.append(_mk_frame(i, ts, [_mk_face(820, 220, 1060, 500, sharp=180.0)], dhash=0x0, phash=0x0))
        cut_segs = segment_video_scenes(cut_frames)
        self.assertEqual(len(cut_segs), 3, f"Expected 0.8s cutaway preserved (3 scenes), got {len(cut_segs)}: {[s.display_mode for s in cut_segs]}")
        self.assertEqual([s.primary_mode for s in cut_segs], ["Portrait", "Details", "Portrait"])

        # Soft in-shot Portrait -> Couple transition (3s each, same hash)
        soft_frames = [
            _mk_frame(
                i, i / 25.0,
                [_mk_face(820, 220, 1060, 500)] if i < 75 else [_mk_face(640, 220, 860, 490), _mk_face(1020, 220, 1230, 490)],
                dhash=0x0, phash=0x0,
            )
            for i in range(150)
        ]
        soft_segs = segment_video_scenes(soft_frames)
        self.assertEqual([s.primary_mode for s in soft_segs], ["Portrait", "Couple"])

        # Moving subject (walking/entrance) -> Portrait + Movement
        move_frames = [
            _mk_frame(i, i / 25.0, [_mk_face(300 + i * 10, 220, 520 + i * 10, 490, sharp=160.0)], motion_stab=0.38, diff_mean=25.0)
            for i in range(75)
        ]
        move_segs = segment_video_scenes(move_frames)
        self.assertEqual(move_segs[0].primary_mode, "Portrait")
        self.assertIn("Movement", move_segs[0].modifiers)

    def test_03_before_after_nwv2270_pattern_benchmark(self) -> None:
        """Direct Before vs After benchmark modeled on NWV_2270.MOV (120s @ 25 FPS = 3000 frames)."""
        base_mod = _load_baseline_auto_classifier()
        fps = 25.0
        n = 3000
        frames_base: list[FrameMetrics] = []
        frames_new: list[FrameMetrics] = []
        gt: list[str] = []

        # Ground truth: 6 clean real scenes across 120s, WITH realistic wedding flicker:
        #   0-20s:  Portrait (with brief 0.36s edge/bg guest bursts every 3.5s)
        #   20-45s: Hard cut -> Couple + Candid (with 0.40s partner occlusion drops to 1 face)
        #   45-65s: Hard cut -> Portrait (with 0.56s landmark-less bg head & 0.72s dropout)
        #   65-85s: Hard cut -> Family Group (4 subjects, occasional 0.44s drop to 3/2)
        #   85-105s: Hard cut -> Couple (with 0.32s smile flicker)
        #   105-120s: Hard cut -> Portrait + Movement
        hashes = [
            (0x0000000000000000, 0x0000000000000000),
            (0x0000FFFF0000FFFF, 0x0000FFFF0000FFFF),
            (0xFFFF0000FFFF0000, 0xFFFF0000FFFF0000),
            (0x0F0F0F0F0F0F0F0F, 0x0F0F0F0F0F0F0F0F),
            (0xF0F00000F0F00000, 0xF0F00000F0F00000),
            (0xAAAA5555AAAA5555, 0xAAAA5555AAAA5555),
        ]

        def _gen_faces(i: int, ts: float):
            if ts < 20.0:
                dh, ph = hashes[0]
                faces = [_mk_face(820, 220, 1060, 500, sharp=185.0)]
                # 0.36s passing background guest (borderline 56% scale, soft bokeh)
                if (ts % 4.0) >= 3.0 and (ts % 4.0) < 3.36:
                    faces.append(_mk_face(1320, 300, 1455, 456, sharp=50.0, has_lm=False, conf=0.68))
                return faces, dh, ph, 170.0, 0.88, 4.0, "Portrait"
            elif ts < 45.0:
                dh, ph = hashes[1]
                # 0.44s partner briefly looks away / occludes -> only 1 face detected
                if (ts % 5.0) >= 2.5 and (ts % 5.0) < 2.94:
                    faces = [_mk_face(640, 230, 860, 490, sharp=170.0, smile=0.78, nat_expr=0.84, cam_facing=0.50, yaw=20.0)]
                else:
                    faces = [
                        _mk_face(640, 230, 860, 490, sharp=170.0, smile=0.82, nat_expr=0.86, cam_facing=0.48, yaw=22.0),
                        _mk_face(1010, 235, 1225, 495, sharp=168.0, smile=0.80, nat_expr=0.85, cam_facing=0.46, yaw=-23.0),
                    ]
                return faces, dh, ph, 165.0, 0.86, 5.0, "Couple"
            elif ts < 65.0:
                dh, ph = hashes[2]
                if 54.0 <= ts < 54.72:
                    faces = []  # 0.72s dropout
                elif (ts % 4.5) >= 1.5 and (ts % 4.5) < 2.06:
                    faces = [_mk_face(830, 215, 1070, 495, sharp=180.0), _mk_face(1310, 290, 1455, 455, sharp=48.0, has_lm=False, conf=0.66)]
                else:
                    faces = [_mk_face(830, 215, 1070, 495, sharp=180.0)]
                return faces, dh, ph, 175.0, 0.88, 4.0, "Portrait"
            elif ts < 85.0:
                dh, ph = hashes[3]
                faces = [_mk_face(280 + k * 310, 240, 450 + k * 310, 445, sharp=155.0) for k in range(4)]
                if (ts % 5.0) >= 3.2 and (ts % 5.0) < 3.64:
                    faces = faces[:2]
                return faces, dh, ph, 155.0, 0.84, 5.0, "Family Group"
            elif ts < 105.0:
                dh, ph = hashes[4]
                sm = 0.60 if ((ts % 4.0) >= 2.0 and (ts % 4.0) < 2.32) else 0.18
                faces = [
                    _mk_face(640, 230, 860, 490, sharp=170.0, smile=sm),
                    _mk_face(1010, 235, 1225, 495, sharp=168.0, smile=sm),
                ]
                return faces, dh, ph, 170.0, 0.88, 4.0, "Couple"
            else:
                dh, ph = hashes[5]
                shift = int((i - 2625) * 0.4)
                faces = [_mk_face(700 + shift, 220, 920 + shift, 490, sharp=165.0)]
                return faces, dh, ph, 160.0, 0.42, 23.0, "Portrait"

        for i in range(n):
            ts = i / fps
            f_b, dh, ph, sh, ms, dm, lbl = _gen_faces(i, ts)
            f_n, *_ = _gen_faces(i, ts)
            frames_base.append(_mk_frame(i, ts, f_b, sharp=sh, motion_stab=ms, diff_mean=dm, dhash=dh ^ (i // 30), phash=ph ^ (i // 30)))
            frames_new.append(_mk_frame(i, ts, f_n, sharp=sh, motion_stab=ms, diff_mean=dm, dhash=dh ^ (i // 30), phash=ph ^ (i // 30)))
            gt.append(lbl)

        # Measure LiveAutoDetector (Before vs After)
        live_b = base_mod.LiveAutoDetector()
        t0 = time.perf_counter()
        for fr in frames_base:
            live_b.update(fr, 1920, 1080)
        live_b_ms = (time.perf_counter() - t0) * 1000.0

        live_n = LiveAutoDetector(fps=fps)
        t0 = time.perf_counter()
        for fr in frames_new:
            live_n.update(fr, 1920, 1080)
        live_n_ms = (time.perf_counter() - t0) * 1000.0

        # Measure segment_video_scenes + RAM + accuracy + frame selection quality
        rss_before, _ = _get_rss_mb()
        t0 = time.perf_counter()
        segs_b = base_mod.segment_video_scenes(frames_base)
        seg_b_ms = (time.perf_counter() - t0) * 1000.0
        rss_after_b, peak_b = _get_rss_mb()

        t0 = time.perf_counter()
        segs_n = segment_video_scenes(frames_new)
        seg_n_ms = (time.perf_counter() - t0) * 1000.0
        rss_after_n, peak_n = _get_rss_mb()

        def _metrics(segs, frs):
            acc = sum(1 for k, f in enumerate(frs) if f.detected_mode.split(" + ")[0].replace(" (Uncertain)", "") == gt[k]) / float(len(frs))
            micro = sum(1 for s in segs if (s.end_sec - s.start_sec) < 0.60)
            cfg = ExtractionConfig(mode="Auto Detect (Recommended)", num_best=5, num_alternatives=3, min_time_sep_sec=1.5)
            score_frames_by_scenes(frs, segs, cfg)
            best, _alt = select_distinct_frames_by_scenes(frs, segs, num_best=5, num_alternatives=3, min_time_sep_sec=1.5)
            avg_top5 = float(np.mean([f.total_score for f in best])) if best else 0.0
            return acc, micro, avg_top5

        acc_b, micro_b, q_b = _metrics(segs_b, frames_base)
        acc_n, micro_n, q_n = _metrics(segs_n, frames_new)

        print("\n=== BEFORE vs AFTER AUTO DETECT BENCHMARK (120s / 3000 fr @ 25 FPS) ===")
        print(f"  Live switches:     Before={live_b.current_scene_number:<3}  After={live_n.current_scene_number:<3}  (Live ms: {live_b_ms:.1f} vs {live_n_ms:.1f})")
        print(f"  Final scenes:      Before={len(segs_b):<3}  After={len(segs_n):<3}  (Ground truth: 6)")
        print(f"  Micro (<0.6s):     Before={micro_b:<3}  After={micro_n:<3}")
        print(f"  Primary accuracy:  Before={acc_b*100:.2f}%  After={acc_n*100:.2f}%")
        print(f"  Top-5 score avg:   Before={q_b:.2f}  After={q_n:.2f}")
        print(f"  Segment time (ms): Before={seg_b_ms:.1f}  After={seg_n_ms:.1f}  ({n/max(1e-6, seg_n_ms/1000):.0f} fr/s)")
        print(f"  RSS / Peak (MB):   Before={rss_after_b:.1f}/{peak_b:.1f}  After={rss_after_n:.1f}/{peak_n:.1f}")

        # Must dramatically reduce spurious switches & match all 6 ground-truth scenes cleanly!
        self.assertLessEqual(live_n.current_scene_number, live_b.current_scene_number)
        self.assertEqual(len(segs_n), 6, f"Expected 6 clean scenes, got {len(segs_n)}: {[(s.start_sec, s.end_sec, s.display_mode) for s in segs_n]}")
        self.assertEqual(micro_n, 0)
        self.assertGreaterEqual(acc_n, acc_b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
