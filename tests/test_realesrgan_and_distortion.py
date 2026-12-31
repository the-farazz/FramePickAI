"""Isolated real Real-ESRGAN end-to-end & portrait geometric distortion verification.

Strictly operates inside e:\\Me\\norai\\.staging\\refinement_stability_upgrade\\.tmp\\.
Never reads/scans/modifies production photographs, source videos, or production DB.
"""

from __future__ import annotations

import ctypes
import gc
import shutil
import subprocess
import sys
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin

STAGING_ROOT = Path(__file__).resolve().parent.parent
if str(STAGING_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGING_ROOT))

from framepick.config import RES_2X_UHD
from framepick.enhancer.engine import (
    MODE_FULL_LENGTH_PORTRAIT,
    MODE_NATURAL,
    EnhancementConfig,
    PhotoEnhancerEngine,
    _PersistentWorkerBridge,
)
from framepick.exporter import save_portrait_image
from framepick.gui.enhancer_window import AIPhotoEnhancerWindow
from framepick.gui.theme import apply_dark_theme
from framepick.models_data import FaceMetrics
from framepick.portrait_cropper import compute_smart_portrait_crop

TMP_BASE = STAGING_ROOT / ".tmp"
TMP_BASE.mkdir(parents=True, exist_ok=True)


def _draw_circle_target(bgr: np.ndarray, cx: int, cy: int, radius: int) -> np.ndarray:
    """Draw a high-contrast perfect circle + symmetric facial marker dots for stretch measurement."""
    out = bgr.copy()
    cv2.circle(out, (cx, cy), radius, (240, 240, 240), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(out, (cx, cy), radius, (20, 20, 20), thickness=3, lineType=cv2.LINE_AA)
    # Symmetric eye/mouth dots
    eo = max(4, radius // 3)
    cv2.circle(out, (cx - eo, cy - eo // 2), max(2, radius // 12), (25, 25, 25), -1, lineType=cv2.LINE_AA)
    cv2.circle(out, (cx + eo, cy - eo // 2), max(2, radius // 12), (25, 25, 25), -1, lineType=cv2.LINE_AA)
    cv2.line(out, (cx - eo, cy + eo // 2), (cx + eo, cy + eo // 2), (25, 25, 25), max(2, radius // 20), lineType=cv2.LINE_AA)
    return out


def _measure_circle_aspect(jpeg_path: Path, roi: tuple[int, int, int, int] | None = None) -> tuple[float, float, float]:
    """Measure bright target circle (width_px, height_px, aspect_w_over_h) from saved JPEG."""
    with Image.open(jpeg_path) as im:
        rgb = np.array(im.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if roi is not None:
        x1, y1, x2, y2 = roi
        gray = gray[y1:y2, x1:x2]
    mask = (gray > 180).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    assert len(xs) > 50, "Target circle not detected in exported image!"
    w_px = float(xs.max() - xs.min() + 1)
    h_px = float(ys.max() - ys.min() + 1)
    return (w_px, h_px, w_px / h_px)


def _make_rich_test_photo(path: Path, w: int, h: int, bg_rgb: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((h, w, 3), bg_rgb, dtype=np.uint8)
    # Add diagonal texture + crisp geometric target so Real-ESRGAN produces visible real detail
    for y in range(0, h, 24):
        arr[y : y + 4, :, :] = np.clip(np.array(bg_rgb) + 35, 0, 255)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    bgr = _draw_circle_target(bgr, w // 2, h // 2, min(w, h) // 4)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(str(path), format="JPEG", quality=98, subsampling=0)
    return path


def _drain_tk(root: tk.Tk, win: AIPhotoEnhancerWindow, pred, timeout_sec: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            win._poll_queue()
        except tk.TclError:
            pass
        root.update()
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError(f"Timed out after {timeout_sec}s waiting for Real-ESRGAN UI workflow.")


class RealESRGANAndDistortionTests(unittest.TestCase):
    """Real Real-ESRGAN inference & geometric no-distortion verification in staging."""

    def setUp(self) -> None:
        self.work_dir = Path(tempfile.mkdtemp(prefix="realesrgan_ver_", dir=str(TMP_BASE)))
        self.src_dir = self.work_dir / "src"
        self.out_dir = self.work_dir / "out"
        self.src_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.work_dir, ignore_errors=True)

    def test_01_extraction_and_legacy_2160x3238_no_distortion(self) -> None:
        # Part A: Extraction headroom-tightening path (1920x1080 distant subject -> exact 590x885 -> 2160x3240)
        bgr = np.full((1080, 1920, 3), (45, 55, 70), dtype=np.uint8)
        bgr = _draw_circle_target(bgr, 945, 358, 40)
        face = FaceMetrics(bbox=(900, 310, 990, 405), confidence=0.95, area_ratio=0.0041, is_foreground=True)
        dec = compute_smart_portrait_crop(bgr, [face], mode="Portrait", aspect_ratio=(2, 3))
        self.assertTrue(dec.suitable and dec.crop_box is not None)
        x1, y1, x2, y2 = dec.crop_box
        cw, ch = x2 - x1, y2 - y1
        self.assertEqual((cw, ch), (590, 885))
        crop_bgr = bgr[y1:y2, x1:x2]
        ext_dest = self.out_dir / "Best_Photos" / "Portrait" / "DSCP99981.JPG"
        _saved, dims = save_portrait_image(
            crop_bgr, ext_dest, export_format="jpeg", jpeg_quality=100, jpeg_subsampling=0, output_resolution_mode=RES_2X_UHD
        )
        self.assertEqual(dims, (2160, 3240))
        with Image.open(ext_dest) as im:
            self.assertEqual(im.size, (2160, 3240))
            self.assertEqual(JpegImagePlugin.get_sampling(im), 0)
        wx, wy, aspect_ext = _measure_circle_aspect(ext_dest)
        self.assertTrue(0.995 <= aspect_ext <= 1.005, f"Extraction circle stretched: {wx}x{wy} ({aspect_ext:.5f})")
        print(f"\n[DISTORTION A - EXTRACTION] 590x885 -> 2160x3240 | circle={wx:.1f}x{wy:.1f}px | ratio={aspect_ext:.5f}")

        # Part B: Real Real-ESRGAN enhancement of an existing synthetic 2160x3238 portrait JPEG
        legacy_inp = self.src_dir / "DSCP99991.JPG"
        leg_bgr = np.full((3238, 2160, 3), (40, 50, 65), dtype=np.uint8)
        leg_bgr = _draw_circle_target(leg_bgr, 1080, 1200, 150)
        Image.fromarray(cv2.cvtColor(leg_bgr, cv2.COLOR_BGR2RGB)).save(
            str(legacy_inp), format="JPEG", quality=100, subsampling=0
        )

        eng = PhotoEnhancerEngine(
            EnhancementConfig(
                mode=MODE_NATURAL, strength_percent=35, output_dir=self.out_dir, use_source_provenance=False
            )
        )
        try:
            res = eng.enhance_photo(legacy_inp, photo_index=1, total_photos=1)
        finally:
            eng.close()

        self.assertTrue(res.ok, f"Real-ESRGAN failed on 2160x3238: {res.error}")
        self.assertIsNotNone(res.output_path)
        with Image.open(res.output_path) as im:
            self.assertEqual(im.size, (2160, 3240))
            self.assertEqual(JpegImagePlugin.get_sampling(im), 0)
        ew, eh, aspect_enh = _measure_circle_aspect(res.output_path, roi=(800, 920, 1360, 1480))
        self.assertTrue(0.992 <= aspect_enh <= 1.008, f"Enhanced circle stretched: {ew}x{eh} ({aspect_enh:.5f})")
        print(
            f"[DISTORTION B - REAL-ESRGAN 2160x3238->2160x3240] model={res.model_used} accel={res.acceleration} "
            f"time={res.elapsed_sec:.2f}s peakRAM={res.peak_memory_mb:.0f}MB | circle={ew:.1f}x{eh:.1f}px | ratio={aspect_enh:.5f}"
        )

    def test_02_real_realesrgan_single_and_multi_preview_no_extra_inference(self) -> None:
        # Spy on REAL _PersistentWorkerBridge.run_tiled_inference (no mocking out AI!)
        tiled_calls = {"count": 0}
        orig_run_tiled = _PersistentWorkerBridge.run_tiled_inference

        def spy_run_tiled(self_bridge, *args, **kwargs):
            tiled_calls["count"] += 1
            return orig_run_tiled(self_bridge, *args, **kwargs)

        orig_run_tiled_patch = spy_run_tiled
        _PersistentWorkerBridge.run_tiled_inference = orig_run_tiled_patch  # type: ignore[method-assign]
        try:
            root = tk.Tk()
            root.withdraw()
            apply_dark_theme(root)
            win = AIPhotoEnhancerWindow(root, default_output_dir=self.out_dir, probe_hardware=False)
            win.geometry("1220x860+0+0")
            win._use_provenance_var.set(False)
            root.update_idletasks()
            try:
                # --- Single photo real Real-ESRGAN workflow ---
                single_inp = _make_rich_test_photo(self.src_dir / "TEST_SINGLE.JPG", 512, 340, (40, 60, 150))
                win._append_photos([single_inp])
                win._start()
                _drain_tk(root, win, lambda: (not win._is_running) and win._preview_mode == "saved", timeout_sec=90.0)

                self.assertEqual(tiled_calls["count"], 1, f"Expected 1 real AI inference, got {tiled_calls['count']}")
                self.assertEqual(win._preview_badge_var.get(), "SAVED OUTPUT")
                res_s = win._active_preview_result
                self.assertIsNotNone(res_s and res_s.output_path and res_s.output_path.is_file())
                with Image.open(res_s.output_path) as im:
                    disk_arr = np.array(im.convert("RGB"), dtype=np.float32)
                diff = float(np.mean(np.abs(win._preview_after_rgb.astype(np.float32) - disk_arr)))
                self.assertLess(diff, 0.5, f"Preview does not match saved JPEG on disk (MAE={diff:.3f})")

                # Zoom, pan, and re-selecting saved item must cause ZERO extra AI inference
                win._toggle_zoom()
                win._on_pan_start(type("E", (), {"x": 200, "y": 150})())
                win._on_pan_drag(type("E", (), {"x": 160, "y": 120})())
                win._toggle_zoom()
                win._on_completed_select()
                self.assertEqual(tiled_calls["count"], 1)
                print(
                    f"\n[REAL-ESRGAN SINGLE] tiled_calls={tiled_calls['count']} | badge={win._preview_badge_var.get()} "
                    f"| saved_mae={diff:.4f} | accel={res_s.acceleration} | time={res_s.elapsed_sec:.2f}s"
                )

                # --- Multi-photo (2 isolated photos) real Real-ESRGAN workflow ---
                m1 = _make_rich_test_photo(self.src_dir / "TEST_MULTI_1.JPG", 512, 340, (150, 50, 50))
                m2 = _make_rich_test_photo(self.src_dir / "TEST_MULTI_2.JPG", 340, 510, (40, 140, 60))
                win._clear_photos()
                win._append_photos([m1, m2])
                tiled_calls["count"] = 0
                win._start()
                _drain_tk(root, win, lambda: (not win._is_running) and win._preview_mode == "saved", timeout_sec=120.0)

                self.assertEqual(tiled_calls["count"], 2, f"Expected 2 real AI inferences, got {tiled_calls['count']}")
                self.assertEqual(win._completed_listbox.size(), 2)
                self.assertEqual(win._completed_summary_var.get(), "2 enhanced")
                self.assertEqual(win._active_preview_result.input_path, m1)

                # Press Down -> #2 loads from saved JPEG on disk with ZERO AI inference
                win._step_completed_selection(1)
                _drain_tk(
                    root,
                    win,
                    lambda: win._preview_mode == "saved" and win._active_preview_result.input_path == m2,
                    timeout_sec=10.0,
                )
                with Image.open(win._active_preview_result.output_path) as im:
                    disk2 = np.array(im.convert("RGB"), dtype=np.float32)
                diff2 = float(np.mean(np.abs(win._preview_after_rgb.astype(np.float32) - disk2)))
                self.assertLess(diff2, 0.5)
                self.assertEqual(tiled_calls["count"], 2)

                # Press Up -> #1 hits LRU cache instantly with ZERO AI inference
                hits_before = win._preview_cache.hits
                win._step_completed_selection(-1)
                self.assertEqual(win._active_preview_result.input_path, m1)
                self.assertEqual(win._preview_cache.hits, hits_before + 1)
                self.assertIn("Cached", win._preview_info_var.get())
                self.assertEqual(tiled_calls["count"], 2)
                print(
                    f"[REAL-ESRGAN MULTI] tiled_calls={tiled_calls['count']} | items=2 | cache_hits={win._preview_cache.hits} "
                    f"| saved2_mae={diff2:.4f} | cache_mb={win._preview_cache.estimated_bytes()/(1024**2):.2f}MB"
                )
            finally:
                win.destroy()
                root.destroy()
        finally:
            _PersistentWorkerBridge.run_tiled_inference = orig_run_tiled  # type: ignore[method-assign]

    def test_03_realesrgan_x4plus_full_length_portrait_80_no_provenance(self) -> None:
        tiled_calls = {"count": 0}
        orig_run_tiled = _PersistentWorkerBridge.run_tiled_inference

        def spy_run_tiled(self_bridge, *args, **kwargs):
            tiled_calls["count"] += 1
            return orig_run_tiled(self_bridge, *args, **kwargs)

        _PersistentWorkerBridge.run_tiled_inference = spy_run_tiled  # type: ignore[method-assign]
        try:
            inp = self.src_dir / "DSCP99971.JPG"
            bgr = np.full((3240, 2160, 3), (45, 55, 72), dtype=np.uint8)
            for y in range(0, 3240, 64):
                bgr[y : y + 6, :, :] = (70, 82, 100)
            bgr = _draw_circle_target(bgr, 1080, 1200, 150)
            Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(
                str(inp), format="JPEG", quality=100, subsampling=0
            )

            root = tk.Tk()
            root.withdraw()
            apply_dark_theme(root)
            win = AIPhotoEnhancerWindow(root, default_output_dir=self.out_dir, probe_hardware=False)
            win.geometry("1220x860+0+0")
            win._mode_var.set(MODE_FULL_LENGTH_PORTRAIT)
            win._strength_var.set(80)
            win._use_provenance_var.set(False)
            root.update_idletasks()
            try:
                win._append_photos([inp])
                win._start()
                _drain_tk(root, win, lambda: (not win._is_running) and win._preview_mode == "saved", timeout_sec=120.0)

                res = win._active_preview_result
                self.assertIsNotNone(res)
                self.assertTrue(res.ok, f"x4plus failed: {res.error}")
                self.assertEqual(res.model_used, "RealESRGAN_x4plus")
                self.assertEqual(res.mode, MODE_FULL_LENGTH_PORTRAIT)
                self.assertEqual(res.strength_percent, 80)
                self.assertFalse(res.used_source_video)
                self.assertEqual(tiled_calls["count"], 1)
                self.assertEqual(win._preview_mode, "saved")
                self.assertEqual(win._preview_badge_var.get(), "SAVED OUTPUT")
                self.assertIsNotNone(res.output_path and res.output_path.is_file())

                with Image.open(res.output_path) as im:
                    self.assertEqual(im.size, (2160, 3240))
                    self.assertEqual(JpegImagePlugin.get_sampling(im), 0)
                    disk_arr = np.array(im.convert("RGB"), dtype=np.float32)

                mae = float(np.mean(np.abs(win._preview_after_rgb.astype(np.float32) - disk_arr)))
                self.assertLess(mae, 0.5, f"Preview mismatch vs saved x4plus output: MAE={mae:.4f}")

                wx, wy, ratio = _measure_circle_aspect(res.output_path, roi=(800, 920, 1360, 1480))
                self.assertTrue(0.992 <= ratio <= 1.008, f"x4plus circle stretched: {wx}x{wy} ({ratio:.5f})")

                # Zoom, pan, re-select MUST trigger zero additional AI inference
                win._toggle_zoom()
                win._on_pan_start(type("E", (), {"x": 200, "y": 150})())
                win._on_pan_drag(type("E", (), {"x": 160, "y": 120})())
                win._toggle_zoom()
                win._on_completed_select()
                self.assertEqual(tiled_calls["count"], 1)
                print(
                    f"\n[REAL-ESRGAN X4PLUS 80% PORTRAIT] model={res.model_used} accel={res.acceleration} "
                    f"size=2160x3240 subsampling=0 circle={wx:.1f}x{wy:.1f}px ratio={ratio:.5f} "
                    f"saved_mae={mae:.4f} tiled_calls={tiled_calls['count']} time={res.elapsed_sec:.2f}s peakRAM={res.peak_memory_mb:.0f}MB"
                )
            finally:
                win.destroy()
                root.destroy()
        finally:
            _PersistentWorkerBridge.run_tiled_inference = orig_run_tiled  # type: ignore[method-assign]

    def test_04_repeated_sessions_no_handle_process_or_memory_leak(self) -> None:
        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        def _proc_stats() -> tuple[int, float]:
            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.GetProcessHandleCount.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            hproc = k32.GetCurrentProcess()
            handles = ctypes.c_uint32(0)
            k32.GetProcessHandleCount(hproc, ctypes.byref(handles))
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
            rss = 0.0
            if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                rss = pmc.WorkingSetSize / (1024**2)
            return int(handles.value), rss

        def _count_worker_procs(pids: list[int]) -> int:
            alive = 0
            for pid in pids:
                out = subprocess.check_output(
                    ["powershell", "-NoProfile", "-Command", f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ 'ALIVE' }}"],
                    text=True,
                )
                if "ALIVE" in out:
                    alive += 1
            return alive

        inp = _make_rich_test_photo(self.src_dir / "LEAK_TEST.JPG", 512, 340, (60, 80, 120))
        stats: list[tuple[int, float]] = []
        spawned_pids: list[int] = []

        for s_idx in range(1, 4):
            eng = PhotoEnhancerEngine(
                EnhancementConfig(
                    mode=MODE_NATURAL, strength_percent=35, output_dir=self.out_dir / f"s{s_idx}", use_source_provenance=False
                )
            )
            try:
                res = eng.enhance_photo(inp, photo_index=1, total_photos=1)
                self.assertTrue(res.ok, f"Session {s_idx} failed: {res.error}")
                if eng._bridge._proc is not None:
                    spawned_pids.append(int(eng._bridge._proc.pid))
            finally:
                eng.close()
                self.assertIsNone(eng._bridge._proc)
            gc.collect()
            stats.append(_proc_stats())

        alive_workers = _count_worker_procs(spawned_pids)
        handle_growth = stats[-1][0] - stats[0][0]
        rss_growth_mb = stats[-1][1] - stats[0][1]
        print(
            f"\n[LEAK CHECK 3 SESSIONS] "
            + " | ".join(f"S{i+1}:handles={h},rss={r:.1f}MB" for i, (h, r) in enumerate(stats))
            + f" | delta_handles={handle_growth:+d} | delta_rss={rss_growth_mb:+.1f}MB | alive_workers={alive_workers}"
        )
        self.assertEqual(alive_workers, 0, f"Leaked {alive_workers} worker process(es)!")
        self.assertLessEqual(handle_growth, 25, f"Handle leak suspected: +{handle_growth} handles across 3 sessions")
        self.assertLessEqual(rss_growth_mb, 80.0, f"Memory leak suspected: +{rss_growth_mb:.1f} MB across 3 sessions")

    def test_05_staging_path_fallback_isolation(self) -> None:
        import framepick.config as cfg_mod
        import framepick.enhancer.engine as eng_mod
        import framepick.enhancer.rrdbnet as rrdb_mod

        self.assertTrue(cfg_mod.MODELS_DIR.is_dir())
        self.assertTrue(rrdb_mod.REALESRGAN_MODELS_DIR.is_dir())
        self.assertTrue(eng_mod.ENHANCER_VENV_PYTHON.is_file())

        is_staging = cfg_mod.PROJECT_ROOT.parent.name == ".staging"
        if is_staging:
            for mod_path in (Path(cfg_mod.__file__), Path(eng_mod.__file__), Path(rrdb_mod.__file__)):
                txt = mod_path.read_text(encoding="utf-8")
                self.assertIn('PROJECT_ROOT.parent.name == ".staging"', txt, f"Unguarded fallback in {mod_path.name}")
                self.assertNotIn("e:\\me\\norai\\.staging", txt.lower())
            print("\n[PATH ISOLATION - STAGING] All 3 fallbacks strictly gated on PROJECT_ROOT.parent.name == '.staging'.")
        else:
            root_str = str(cfg_mod.PROJECT_ROOT.resolve()).lower()
            for label, val in (
                ("MODELS_DIR", cfg_mod.MODELS_DIR),
                ("REALESRGAN_MODELS_DIR", rrdb_mod.REALESRGAN_MODELS_DIR),
                ("ENHANCER_VENV_PYTHON", eng_mod.ENHANCER_VENV_PYTHON),
            ):
                resolved = str(Path(val).resolve()).lower()
                self.assertNotIn(".staging", resolved, f"{label} points into .staging: {val}")
                self.assertTrue(resolved.startswith(root_str), f"{label} escaped production root: {val}")
            for mod_path in (Path(cfg_mod.__file__), Path(eng_mod.__file__), Path(rrdb_mod.__file__)):
                txt = mod_path.read_text(encoding="utf-8")
                if "parent.parent" in txt and "MODELS_DIR" in txt or "ENHANCER_VENV_PYTHON" in txt:
                    if ".staging" in txt:
                        self.assertIn('PROJECT_ROOT.parent.name == ".staging"', txt, f"Unguarded fallback in {mod_path.name}")
            print("\n[PATH ISOLATION - PRODUCTION] Zero runtime dependency on .staging; all assets resolve inside production root.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
