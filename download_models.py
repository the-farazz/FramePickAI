#!/usr/bin/env python3
"""One-time downloader for FramePick AI official local CV model assets.

After this completes once, FramePick AI runs 100% offline with zero network calls.
All assets are stored locally inside <project_root>/models/.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"

MODELS: dict[str, dict[str, object]] = {
    "face_landmarker.task": {
        "url": (
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        ),
        "min_bytes": 1_000_000,
        "description": "MediaPipe Tasks Face Landmarker (478 landmarks + blendshapes + pose)",
    },
    "face_detection_yunet_2023mar.onnx": {
        "url": (
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        "min_bytes": 100_000,
        "description": "OpenCV Zoo YuNet Multi-Face Detector (ONNX)",
    },
}


def is_valid_model(path: Path, min_bytes: int) -> bool:
    return path.is_file() and path.stat().st_size >= min_bytes


def download_file(url: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {label}...")
    print(f"  URL : {url}")
    print(f"  Dest: {dest}")

    req = urllib.request.Request(url, headers={"User-Agent": "FramePickAI/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        chunk_size = 64 * 1024
        with open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100.0 / total
                    mb = downloaded / (1024 * 1024)
                    total_mb = total / (1024 * 1024)
                    print(f"\r  Progress: {mb:5.2f} / {total_mb:5.2f} MB ({pct:5.1f}%)", end="", flush=True)
                else:
                    mb = downloaded / (1024 * 1024)
                    print(f"\r  Progress: {mb:5.2f} MB", end="", flush=True)
        print()

    os.replace(tmp_path, dest)


def verify_or_download(verify_only: bool = False) -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []

    for filename, meta in MODELS.items():
        dest = MODELS_DIR / filename
        min_bytes = int(meta["min_bytes"])  # type: ignore[arg-type]
        desc = str(meta["description"])
        url = str(meta["url"])

        if is_valid_model(dest, min_bytes):
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[OK] {filename} ({size_mb:.2f} MB) - {desc}")
            continue

        if verify_only:
            print(f"[MISSING] {filename} - {desc}")
            missing.append(filename)
            continue

        try:
            download_file(url, dest, desc)
        except Exception as exc:
            print(f"[ERROR] Failed to download {filename}: {exc}", file=sys.stderr)
            missing.append(filename)
            continue

        if not is_valid_model(dest, min_bytes):
            print(
                f"[ERROR] Downloaded {filename} is unexpectedly small "
                f"({dest.stat().st_size if dest.exists() else 0} bytes).",
                file=sys.stderr,
            )
            missing.append(filename)
        else:
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[DONE] {filename} ({size_mb:.2f} MB)")

    if missing:
        print(f"\nMissing/invalid models: {', '.join(missing)}", file=sys.stderr)
        return 1

    print("\nAll local model assets are ready. Offline processing is enabled.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download or verify local FramePick AI model files.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check local model files without making any network requests.",
    )
    args = parser.parse_args()
    return verify_or_download(verify_only=args.verify_only)


if __name__ == "__main__":
    raise SystemExit(main())
