"""Read-only video probing, sequential streaming decode, and exact frame re-decoding.

Uses PyAV (FFmpeg bindings) as primary backend with OpenCV fallback.
Source video files are ALWAYS opened read-only and never modified.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from framepick.models_data import VideoMetadata

logger = logging.getLogger(__name__)

try:
    import av  # type: ignore
    HAS_PYAV = True
except Exception:
    av = None
    HAS_PYAV = False


class VideoReadError(RuntimeError):
    """Raised when a video file cannot be opened or decoded."""


def _detect_rotation_pyav(stream) -> int:
    """Extract display rotation degrees (0, 90, 180, 270) from a PyAV video stream."""
    rot = 0
    try:
        if getattr(stream, "metadata", None):
            raw = stream.metadata.get("rotate")
            if raw is not None:
                rot = int(round(float(raw))) % 360
    except Exception:
        pass

    if rot == 0:
        try:
            for sd in getattr(stream, "side_data", None) or []:
                if hasattr(sd, "rotation") and sd.rotation:
                    rot = int(round(float(sd.rotation))) % 360
                    break
        except Exception:
            pass
    return rot


def _apply_rotation(img: np.ndarray, rotation_deg: int) -> np.ndarray:
    r = rotation_deg % 360
    if r == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if r == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if r == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def probe_video(video_path: str | Path) -> VideoMetadata:
    """Detect actual properties of a video file without modifying it."""
    path = Path(video_path)
    if not path.is_file():
        raise VideoReadError(f"Video file not found: {path}")

    file_size = path.stat().st_size
    if file_size == 0:
        raise VideoReadError(f"Video file is empty (0 bytes): {path}")

    if HAS_PYAV:
        try:
            with av.open(str(path), mode="r") as container:
                if not container.streams.video:
                    raise VideoReadError(f"No video stream found in: {path}")
                stream = container.streams.video[0]
                codec_ctx = stream.codec_context
                width = int(codec_ctx.width or 0)
                height = int(codec_ctx.height or 0)
                rotation = _detect_rotation_pyav(stream)
                if rotation in (90, 270):
                    width, height = height, width

                fps = 0.0
                if stream.average_rate is not None and float(stream.average_rate) > 0:
                    fps = float(stream.average_rate)
                elif stream.base_rate is not None and float(stream.base_rate) > 0:
                    fps = float(stream.base_rate)
                if fps <= 0:
                    fps = 25.0

                tb = stream.time_base
                tb_num = int(tb.numerator) if tb is not None else 1
                tb_den = int(tb.denominator) if tb is not None else 1000

                duration_sec = 0.0
                if stream.duration is not None and tb is not None:
                    duration_sec = float(stream.duration * tb)
                elif container.duration is not None:
                    duration_sec = float(container.duration) / float(av.time_base)

                frame_count = int(stream.frames or 0)
                if frame_count <= 0 and duration_sec > 0 and fps > 0:
                    frame_count = int(round(duration_sec * fps))

                bitrate = int(container.bit_rate or getattr(codec_ctx, "bit_rate", 0) or 0)
                if bitrate <= 0 and duration_sec > 0:
                    bitrate = int(round((file_size * 8.0) / duration_sec))

                codec_name = str(getattr(codec_ctx, "name", "unknown") or "unknown")
                if width <= 0 or height <= 0:
                    raise VideoReadError(f"Invalid video dimensions ({width}x{height}): {path}")

                return VideoMetadata(
                    path=path,
                    filename=path.name,
                    stem=path.stem,
                    width=width,
                    height=height,
                    fps=fps,
                    duration_sec=duration_sec,
                    frame_count=frame_count,
                    bitrate_bps=bitrate,
                    codec=codec_name,
                    file_size_bytes=file_size,
                    rotation_deg=rotation,
                    time_base_num=tb_num,
                    time_base_den=tb_den,
                    probe_backend="pyav",
                )
        except VideoReadError:
            raise
        except Exception as exc:
            logger.warning("PyAV probe failed for %s (%s); trying OpenCV fallback.", path.name, exc)

    # OpenCV fallback
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoReadError(f"Unable to open video file: {path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width <= 0 or height <= 0:
            raise VideoReadError(f"Invalid video dimensions ({width}x{height}) via OpenCV: {path}")
        if fps <= 0:
            fps = 25.0
        duration_sec = (frame_count / fps) if frame_count > 0 else 0.0
        bitrate = int(round((file_size * 8.0) / duration_sec)) if duration_sec > 0 else 0
        return VideoMetadata(
            path=path,
            filename=path.name,
            stem=path.stem,
            width=width,
            height=height,
            fps=fps,
            duration_sec=duration_sec,
            frame_count=frame_count,
            bitrate_bps=bitrate,
            codec="unknown",
            file_size_bytes=file_size,
            rotation_deg=0,
            time_base_num=1,
            time_base_den=1000,
            probe_backend="opencv",
        )
    finally:
        cap.release()


def iter_video_frames(
    video_path: str | Path,
    step: int = 1,
    start_index: int = 0,
    end_index: Optional[int] = None,
    warnings_out: Optional[list[str]] = None,
) -> Iterator[tuple[int, Optional[int], float, np.ndarray]]:
    """Sequentially decode frames without loading the video into RAM.

    Yields (frame_index, pts, timestamp_sec, bgr_image).
    Skips corrupt packets gracefully when possible.
    """
    path = Path(video_path)
    step = max(1, int(step))
    start_index = max(0, int(start_index))

    if HAS_PYAV:
        try:
            with av.open(str(path), mode="r") as container:
                if not container.streams.video:
                    raise VideoReadError(f"No video stream in {path}")
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                rotation = _detect_rotation_pyav(stream)
                tb = stream.time_base
                fps = float(stream.average_rate) if stream.average_rate and float(stream.average_rate) > 0 else 25.0
                start_pts = stream.start_time or 0

                frame_index = 0
                corrupt_count = 0

                for packet in container.demux(stream):
                    if packet.dts is None and packet.size == 0:
                        # flush packet
                        pass
                    try:
                        decoded_frames = packet.decode()
                    except Exception as exc:
                        corrupt_count += 1
                        if corrupt_count <= 5:
                            msg = f"Skipped corrupt packet in {path.name} near frame {frame_index}: {exc}"
                            logger.warning(msg)
                            if warnings_out is not None:
                                warnings_out.append(msg)
                        if corrupt_count > 50:
                            raise VideoReadError(f"Too many corrupt packets in {path.name}") from exc
                        continue

                    for frame in decoded_frames:
                        if end_index is not None and frame_index >= end_index:
                            return

                        if frame_index >= start_index and ((frame_index - start_index) % step == 0):
                            pts = int(frame.pts) if frame.pts is not None else None
                            if pts is not None and tb is not None:
                                ts = float((pts - start_pts) * tb)
                                if ts < 0:
                                    ts = float(pts * tb)
                            else:
                                ts = frame_index / fps

                            bgr = frame.to_ndarray(format="bgr24")
                            if rotation:
                                bgr = _apply_rotation(bgr, rotation)
                            yield (frame_index, pts, max(0.0, ts), bgr)

                        frame_index += 1
                return
        except VideoReadError:
            raise
        except Exception as exc:
            msg = f"PyAV decode error on {path.name} ({exc}); falling back to OpenCV."
            logger.warning(msg)
            if warnings_out is not None:
                warnings_out.append(msg)

    # OpenCV fallback
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoReadError(f"Unable to open video for decode: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0
        frame_index = 0
        while True:
            if end_index is not None and frame_index >= end_index:
                break
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if frame_index >= start_index and ((frame_index - start_index) % step == 0):
                ts = frame_index / fps
                yield (frame_index, None, ts, bgr)
            frame_index += 1
    finally:
        cap.release()


def redecode_exact_frames(
    video_path: str | Path,
    targets: list[tuple[int, Optional[int]]],
) -> dict[int, np.ndarray]:
    """Re-decode shortlisted original-resolution frames with exact alignment.

    Strategy:
    1. Try fast PTS-based seek for each target that has a valid PTS, verifying exact
       `frame.pts == target_pts`.
    2. For any target missed (or without PTS), run a clean single sequential decode pass
       matching exact `frame_index`. This guarantees 100% bit-exact alignment with Pass 1.
    """
    if not targets:
        return {}

    path = Path(video_path)
    results: dict[int, np.ndarray] = {}
    unique_targets: dict[int, Optional[int]] = {}
    for idx, pts in targets:
        if idx not in unique_targets or unique_targets[idx] is None:
            unique_targets[idx] = pts

    # Step 1: Fast PTS seek for targets that have PTS (only worthwhile for long videos / few targets)
    if HAS_PYAV and len(unique_targets) <= 30:
        try:
            with av.open(str(path), mode="r") as container:
                if container.streams.video:
                    stream = container.streams.video[0]
                    stream.thread_type = "AUTO"
                    rotation = _detect_rotation_pyav(stream)
                    tb = stream.time_base
                    if tb is not None and float(tb) > 0:
                        pre_roll_pts = int(round(2.0 / float(tb)))
                        for idx, target_pts in sorted(unique_targets.items()):
                            if target_pts is None:
                                continue
                            seek_pts = max(int(stream.start_time or 0), target_pts - pre_roll_pts)
                            try:
                                container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
                                for frame in container.decode(stream):
                                    if frame.pts is None:
                                        continue
                                    if int(frame.pts) == target_pts:
                                        bgr = frame.to_ndarray(format="bgr24")
                                        if rotation:
                                            bgr = _apply_rotation(bgr, rotation)
                                        results[idx] = bgr
                                        break
                                    if int(frame.pts) > target_pts:
                                        break
                            except Exception:
                                continue
        except Exception as exc:
            logger.debug("PTS seek skipped for %s: %s", path.name, exc)

    missing = {idx for idx in unique_targets if idx not in results}
    if not missing:
        return results

    # Step 2: Clean sequential pass for exact frame_index match
    max_needed = max(missing) + 1
    for idx, _pts, _ts, bgr in iter_video_frames(path, step=1, start_index=0, end_index=max_needed):
        if idx in missing:
            results[idx] = bgr
            missing.discard(idx)
            if not missing:
                break

    return results


class FrameReaderCache:
    """Bounded LRU cache for interactive Prev/Next frame browsing in Review Gallery."""

    def __init__(self, max_items: int = 16) -> None:
        self.max_items = max(2, int(max_items))
        self._cache: OrderedDict[tuple[str, int], tuple[Optional[int], float, np.ndarray]] = OrderedDict()

    def get(
        self,
        video_path: str | Path,
        target_index: int,
        target_pts: Optional[int] = None,
    ) -> Optional[tuple[int, Optional[int], float, np.ndarray]]:
        if target_index < 0:
            return None
        path_str = str(Path(video_path).resolve())
        key = (path_str, int(target_index))
        if key in self._cache:
            self._cache.move_to_end(key)
            pts, ts, bgr = self._cache[key]
            return (target_index, pts, ts, bgr)

        # Decode a small window around target_index so Prev/Next stepping feels instant
        meta = probe_video(video_path)
        if meta.frame_count > 0 and target_index >= meta.frame_count:
            return None

        start_idx = max(0, target_index - 2)
        end_idx = target_index + 3
        found = None

        if HAS_PYAV and target_index > 40:
            # Try PTS seek near target_index
            est_ts = target_index / max(1.0, meta.fps)
            try:
                with av.open(path_str, mode="r") as container:
                    stream = container.streams.video[0]
                    stream.thread_type = "AUTO"
                    rotation = _detect_rotation_pyav(stream)
                    tb = stream.time_base
                    start_pts = stream.start_time or 0
                    if tb is not None and float(tb) > 0:
                        if target_pts is not None:
                            seek_pts = max(start_pts, target_pts - int(round(2.0 / float(tb))))
                        else:
                            seek_pts = max(start_pts, start_pts + int(round(max(0.0, est_ts - 2.0) / float(tb))))
                        container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
                        for frame in container.decode(stream):
                            if frame.pts is None:
                                continue
                            f_ts = float((int(frame.pts) - start_pts) * tb)
                            f_idx = int(round(f_ts * meta.fps))
                            if target_pts is not None and int(frame.pts) == target_pts:
                                f_idx = target_index
                            if start_idx <= f_idx < end_idx:
                                bgr = frame.to_ndarray(format="bgr24")
                                if rotation:
                                    bgr = _apply_rotation(bgr, rotation)
                                self._put((path_str, f_idx), int(frame.pts), max(0.0, f_ts), bgr)
                                if f_idx == target_index:
                                    found = (target_index, int(frame.pts), max(0.0, f_ts), bgr)
                            if f_idx >= end_idx and found is not None:
                                break
            except Exception:
                found = None

        if found is None:
            for idx, pts, ts, bgr in iter_video_frames(path_str, step=1, start_index=start_idx, end_index=end_idx):
                self._put((path_str, idx), pts, ts, bgr)
                if idx == target_index:
                    found = (idx, pts, ts, bgr)

        return found

    def _put(self, key: tuple[str, int], pts: Optional[int], ts: float, bgr: np.ndarray) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = (pts, ts, bgr)
        while len(self._cache) > self.max_items:
            self._cache.popitem(last=False)

    def clear(self) -> None:
        self._cache.clear()
