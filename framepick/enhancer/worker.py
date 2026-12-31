#!/usr/bin/env python3
"""Isolated Real-ESRGAN tiled inference worker (DirectML / CUDA GPU + CPU fallback).

Designed to run inside the isolated `.venv-enhancer` environment so FramePick AI's
main `.venv` dependencies remain 100% untouched.

Supports two modes:
  1. Persistent JSON-lines server (`python worker.py --server`) — keeps the ONNX
     session loaded on GPU/CPU across multiple images.
  2. One-shot CLI (`python worker.py --model RealESRGAN_x2plus --input in.png --output out.png`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from framepick.enhancer.rrdbnet import (
    DEFAULT_TILE_OVERLAP,
    DEFAULT_TILE_SIZE,
    OFFICIAL_REALESRGAN_MODELS,
    REALESRGAN_MODELS_DIR,
)


def _get_memory_mb() -> float:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _detect_gpu_name_windows() -> str:
    if sys.platform != "win32":
        return ""
    try:
        import subprocess

        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join ', '",
            ],
            text=True,
            timeout=5,
        ).strip()
        return out
    except Exception:
        return ""


def _read_bgr(path: Path) -> np.ndarray:
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot decode input image: {path}")
    return img


def _write_png_fast(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError(f"Cannot encode output PNG: {path}")
    path.write_bytes(buf.tobytes())


class TiledRealESRGANRunner:
    """Runs official Real-ESRGAN ONNX models with fixed-tile overlapped blending."""

    def __init__(self, models_dir: Path = REALESRGAN_MODELS_DIR, force_cpu: bool = False) -> None:
        self.models_dir = Path(models_dir)
        self.force_cpu = force_cpu
        self._sessions: dict[str, tuple[object, str, int]] = {}
        self._gpu_name = _detect_gpu_name_windows()

    def detect_hardware(self) -> dict[str, object]:
        import onnxruntime as ort

        avail = list(ort.get_available_providers())
        if not self.force_cpu and "CUDAExecutionProvider" in avail:
            active = "CUDAExecutionProvider"
            accel = f"NVIDIA CUDA GPU ({self._gpu_name or 'CUDA'})"
        elif not self.force_cpu and "DmlExecutionProvider" in avail:
            active = "DmlExecutionProvider"
            accel = f"DirectML GPU ({self._gpu_name or 'DirectML'})"
        else:
            active = "CPUExecutionProvider"
            accel = "CPU (ONNX Runtime)"
        return {
            "available_providers": avail,
            "preferred_provider": active,
            "acceleration_label": accel,
            "gpu_name": self._gpu_name,
        }

    def _get_session(self, model_key: str):
        import onnxruntime as ort

        if model_key in self._sessions:
            return self._sessions[model_key]

        if model_key not in OFFICIAL_REALESRGAN_MODELS:
            raise ValueError(f"Unknown model: {model_key}")

        meta = OFFICIAL_REALESRGAN_MODELS[model_key]
        scale = int(meta["scale"])  # type: ignore[arg-type]
        onnx_path = self.models_dir / str(meta["onnx_name"])
        if not onnx_path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {onnx_path}. Run model setup once before offline enhancement."
            )

        avail = list(ort.get_available_providers())
        cpu_count = os.cpu_count() or 4

        provider_attempts: list[tuple[list[str], str]] = []
        if not self.force_cpu:
            if "CUDAExecutionProvider" in avail:
                provider_attempts.append((["CUDAExecutionProvider", "CPUExecutionProvider"], f"CUDA GPU ({self._gpu_name or 'CUDA'})"))
            if "DmlExecutionProvider" in avail:
                provider_attempts.append((["DmlExecutionProvider", "CPUExecutionProvider"], f"DirectML GPU ({self._gpu_name or 'DirectML'})"))
        provider_attempts.append((["CPUExecutionProvider"], "CPU (ONNX Runtime)"))

        last_err: Optional[Exception] = None
        for providers, label in provider_attempts:
            try:
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                if providers[0] == "DmlExecutionProvider":
                    # Required by ONNX Runtime DirectML for stable GPU execution & bounded VRAM
                    opts.enable_mem_pattern = False
                    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                else:
                    opts.intra_op_num_threads = max(1, min(8, cpu_count))
                    opts.inter_op_num_threads = 1

                sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
                active_providers = sess.get_providers()
                used_label = label if providers[0] in active_providers else "CPU (ONNX Runtime)"
                self._sessions[model_key] = (sess, used_label, scale)
                return self._sessions[model_key]
            except Exception as exc:
                last_err = exc
                continue

        raise RuntimeError(f"Failed to initialize ONNX Runtime session for {model_key}: {last_err}")

    def enhance_bgr(
        self,
        bgr: np.ndarray,
        model_key: str,
        tile_size: int = DEFAULT_TILE_SIZE,
        tile_overlap: int = DEFAULT_TILE_OVERLAP,
        progress_cb=None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        t0 = time.perf_counter()
        sess, accel_label, scale = self._get_session(model_key)
        input_name = sess.get_inputs()[0].name  # type: ignore[attr-defined]
        output_name = sess.get_outputs()[0].name  # type: ignore[attr-defined]

        # Inspect fixed spatial input shape from ONNX model if static
        in_shape = sess.get_inputs()[0].shape  # type: ignore[attr-defined]
        if isinstance(in_shape[2], int) and in_shape[2] > 0:
            tile_size = int(in_shape[2])

        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Ensure overlap is strictly smaller than half tile_size
        ov = max(8, min(int(tile_overlap), tile_size // 4))
        step = max(1, tile_size - 2 * ov)

        xs = list(range(0, w, step))
        ys = list(range(0, h, step))
        total_tiles = len(xs) * len(ys)

        out_h, out_w = h * scale, w * scale
        out_acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
        weight_acc = np.zeros((out_h, out_w, 1), dtype=np.float32)

        peak_mem_mb = _get_memory_mb()
        tile_idx = 0

        for y0 in ys:
            for x0 in xs:
                tile_idx += 1
                # Input region with overlap margin
                ix1 = x0 - ov
                iy1 = y0 - ov
                ix2 = ix1 + tile_size
                iy2 = iy1 + tile_size

                # Valid clamped bounds inside source image
                vx1 = max(0, ix1)
                vy1 = max(0, iy1)
                vx2 = min(w, ix2)
                vy2 = min(h, iy2)

                patch = rgb[vy1:vy2, vx1:vx2, :]
                pad_left = vx1 - ix1
                pad_top = vy1 - iy1
                pad_right = ix2 - vx2
                pad_bottom = iy2 - vy2

                if pad_left or pad_top or pad_right or pad_bottom:
                    patch = cv2.copyMakeBorder(
                        patch,
                        pad_top,
                        pad_bottom,
                        pad_left,
                        pad_right,
                        borderType=cv2.BORDER_REFLECT_101,
                    )

                # NCHW float32 input
                inp = np.ascontiguousarray(np.transpose(patch, (2, 0, 1))[None, :, :, :], dtype=np.float32)

                try:
                    pred = sess.run([output_name], {input_name: inp})[0]  # type: ignore[attr-defined]
                except Exception as exc:
                    # Automatic fallback to CPU if DirectML GPU hits a driver/OOM error mid-run
                    if not self.force_cpu and "CPU" not in accel_label:
                        self.force_cpu = True
                        self._sessions.pop(model_key, None)
                        sess, accel_label, scale = self._get_session(model_key)
                        pred = sess.run([output_name], {input_name: inp})[0]  # type: ignore[attr-defined]
                    else:
                        raise RuntimeError(f"ONNX inference error on tile {tile_idx}/{total_tiles}: {exc}") from exc

                pred_hwc = np.clip(np.transpose(pred[0], (1, 2, 0)), 0.0, 1.0)

                # Trim padding from upscaled tile
                ox1 = pad_left * scale
                oy1 = pad_top * scale
                ox2 = (tile_size - pad_right) * scale
                oy2 = (tile_size - pad_bottom) * scale
                valid_tile = pred_hwc[oy1:oy2, ox1:ox2, :]

                # Build smooth linear feathering weights along interior overlap borders
                th, tw = valid_tile.shape[:2]
                wy = np.ones((th, 1), dtype=np.float32)
                wx = np.ones((1, tw), dtype=np.float32)
                ov_s = ov * scale
                if vy1 > 0 and ov_s > 0:
                    n = min(ov_s, th)
                    wy[:n, 0] = np.linspace(0.05, 1.0, n, dtype=np.float32)
                if vy2 < h and ov_s > 0:
                    n = min(ov_s, th)
                    wy[th - n :, 0] *= np.linspace(1.0, 0.05, n, dtype=np.float32)
                if vx1 > 0 and ov_s > 0:
                    n = min(ov_s, tw)
                    wx[0, :n] = np.linspace(0.05, 1.0, n, dtype=np.float32)
                if vx2 < w and ov_s > 0:
                    n = min(ov_s, tw)
                    wx[0, tw - n :] *= np.linspace(1.0, 0.05, n, dtype=np.float32)

                wmask = (wy * wx)[:, :, None]

                dy1, dy2 = vy1 * scale, vy2 * scale
                dx1, dx2 = vx1 * scale, vx2 * scale
                out_acc[dy1:dy2, dx1:dx2, :] += valid_tile * wmask
                weight_acc[dy1:dy2, dx1:dx2, :] += wmask

                cur_mem = _get_memory_mb()
                if cur_mem > peak_mem_mb:
                    peak_mem_mb = cur_mem

                if progress_cb is not None:
                    progress_cb(tile_idx, total_tiles)

        out_rgb = np.clip(out_acc / np.maximum(weight_acc, 1e-6), 0.0, 1.0)
        out_u8 = np.round(out_rgb * 255.0).astype(np.uint8)
        out_bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
        elapsed = time.perf_counter() - t0

        info: dict[str, object] = {
            "model": model_key,
            "scale": scale,
            "acceleration": accel_label,
            "tile_size": tile_size,
            "tile_overlap": ov,
            "tiles_processed": total_tiles,
            "input_size": [w, h],
            "output_size": [out_w, out_h],
            "inference_sec": round(elapsed, 3),
            "peak_memory_mb": round(peak_mem_mb, 1),
        }
        return out_bgr, info


def _serve_stdio(runner: TiledRealESRGANRunner) -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": f"Invalid JSON: {exc}"}) + "\n")
            sys.stdout.flush()
            continue

        cmd = req.get("cmd")
        if cmd == "quit":
            sys.stdout.write(json.dumps({"ok": True, "cmd": "quit"}) + "\n")
            sys.stdout.flush()
            return 0

        if cmd == "probe":
            info = runner.detect_hardware()
            available_models = {
                k: (runner.models_dir / str(m["onnx_name"])).is_file()
                for k, m in OFFICIAL_REALESRGAN_MODELS.items()
            }
            sys.stdout.write(json.dumps({"ok": True, "hardware": info, "models": available_models}) + "\n")
            sys.stdout.flush()
            continue

        if cmd == "enhance":
            try:
                in_path = Path(req["input_path"])
                out_path = Path(req["output_path"])
                model_key = str(req.get("model", "RealESRGAN_x2plus"))
                tile_size = int(req.get("tile_size", DEFAULT_TILE_SIZE))
                tile_overlap = int(req.get("tile_overlap", DEFAULT_TILE_OVERLAP))

                bgr = _read_bgr(in_path)

                def _emit_tile(done_t: int, total_t: int) -> None:
                    sys.stdout.write(
                        json.dumps({"event": "tile", "done": done_t, "total": total_t}) + "\n"
                    )
                    sys.stdout.flush()

                out_bgr, meta = runner.enhance_bgr(
                    bgr,
                    model_key=model_key,
                    tile_size=tile_size,
                    tile_overlap=tile_overlap,
                    progress_cb=_emit_tile,
                )
                _write_png_fast(out_path, out_bgr)
                sys.stdout.write(json.dumps({"ok": True, "event": "done", "meta": meta}) + "\n")
                sys.stdout.flush()
            except Exception as exc:
                sys.stdout.write(json.dumps({"ok": False, "event": "error", "error": str(exc)}) + "\n")
                sys.stdout.flush()
            continue

        sys.stdout.write(json.dumps({"ok": False, "error": f"Unknown command: {cmd}"}) + "\n")
        sys.stdout.flush()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="FramePick AI Real-ESRGAN offline worker")
    parser.add_argument("--server", action="store_true", help="Run persistent JSON-lines stdio server")
    parser.add_argument("--probe", action="store_true", help="Print detected GPU/CPU hardware info as JSON")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--model", default="RealESRGAN_x2plus", choices=tuple(OFFICIAL_REALESRGAN_MODELS.keys()))
    parser.add_argument("--input", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--tile-overlap", type=int, default=DEFAULT_TILE_OVERLAP)
    args = parser.parse_args()

    runner = TiledRealESRGANRunner(force_cpu=bool(args.cpu))
    if args.probe:
        print(json.dumps({"ok": True, "hardware": runner.detect_hardware()}))
        return 0
    if args.server:
        return _serve_stdio(runner)
    if not args.input or not args.output:
        print("Provide --input and --output (or use --server / --probe)", file=sys.stderr)
        return 2
    bgr = _read_bgr(Path(args.input))
    out_bgr, meta = runner.enhance_bgr(
        bgr,
        model_key=args.model,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
    )
    _write_png_fast(Path(args.output), out_bgr)
    print(json.dumps({"ok": True, "meta": meta}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
