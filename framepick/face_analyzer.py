"""Offline hybrid face detection, 478-point landmarking, eye openness, pose, gaze & expression.

Uses:
  - OpenCV YuNet (ONNX) for robust multi-face detection up to 20 faces (including group shots).
  - MediaPipe Tasks Face Landmarker (loaded from in-memory bytes via model_asset_buffer to avoid
    Windows C++ path encoding bugs) for 478 landmarks, iris positions, blink/expression blendshapes,
    and facial transformation matrix head pose.
  - OpenCV solvePnP fallback when transformation matrix is unavailable.

No network access, no paid APIs, no generative face modification.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from framepick.config import FACE_LANDMARKER_MODEL, YUNET_MODEL
from framepick.models_data import FaceMetrics
from framepick.quality_metrics import compute_exposure_score, compute_face_and_eye_sharpness

logger = logging.getLogger(__name__)

# MediaPipe FaceMesh eye & iris landmark indices
LEFT_EYE_EAR = (33, 160, 158, 133, 153, 144)    # outer, top1, top2, inner, bot2, bot1
RIGHT_EYE_EAR = (362, 385, 387, 263, 373, 380)
LEFT_EYE_POLY = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
RIGHT_EYE_POLY = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)
LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473

# 6 canonical 3D facial points for OpenCV solvePnP fallback (approximate mm)
PNP_INDICES = (1, 152, 33, 263, 61, 291)  # nose tip, chin, L eye outer, R eye outer, L mouth, R mouth
PNP_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -63.0, -12.0),      # Chin
        (-43.0, 32.0, -26.0),     # Left eye outer corner
        (43.0, 32.0, -26.0),      # Right eye outer corner
        (-28.0, -28.0, -24.0),    # Left mouth corner
        (28.0, -28.0, -24.0),     # Right mouth corner
    ],
    dtype=np.float64,
)

# Subset of landmarks for normalized pose-change comparison during deduplication
KEY_POSE_INDICES = (1, 10, 33, 133, 152, 159, 145, 263, 362, 386, 374, 61, 291, 13, 14)


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _eye_aspect_ratio(pts: np.ndarray, idx: tuple[int, int, int, int, int, int]) -> float:
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    horiz = float(np.linalg.norm(p1 - p4))
    if horiz < 1e-4:
        return 0.0
    vert = float(np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5))
    return vert / (2.0 * horiz)


def _eye_box_from_landmarks(
    pts: np.ndarray,
    indices: tuple[int, ...],
    fw: int,
    fh: int,
    pad_frac: float = 0.45,
) -> tuple[int, int, int, int]:
    xs = pts[list(indices), 0]
    ys = pts[list(indices), 1]
    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())
    bw = max(8.0, x2 - x1)
    bh = max(6.0, y2 - y1)
    px = bw * pad_frac
    py = max(bh * 0.9, bw * 0.25)
    return (
        max(0, int(round(x1 - px))),
        max(0, int(round(y1 - py))),
        min(fw, int(round(x2 + px))),
        min(fh, int(round(y2 + py))),
    )


def _rotation_matrix_to_euler_deg(rot: np.ndarray) -> tuple[float, float, float]:
    """Convert 3x3 rotation matrix to (yaw, pitch, roll) in degrees."""
    sy = math.sqrt(rot[0, 0] * rot[0, 0] + rot[1, 0] * rot[1, 0])
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(rot[2, 1], rot[2, 2])
        yaw = math.atan2(-rot[2, 0], sy)
        roll = math.atan2(rot[1, 0], rot[0, 0])
    else:
        pitch = math.atan2(-rot[1, 2], rot[1, 1])
        yaw = math.atan2(-rot[2, 0], sy)
        roll = 0.0
    return (math.degrees(yaw), math.degrees(pitch), math.degrees(roll))


def _estimate_head_pose_pnp(pts: np.ndarray, fw: int, fh: int) -> tuple[Optional[float], Optional[float], Optional[float]]:
    if pts.shape[0] < 300:
        return (None, None, None)
    img_pts = np.array([pts[i, :2] for i in PNP_INDICES], dtype=np.float64)
    focal = float(max(fw, fh))
    cam_mtx = np.array(
        [[focal, 0.0, fw * 0.5], [0.0, focal, fh * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.zeros((4, 1), dtype=np.float64)
    try:
        ok, rvec, _tvec = cv2.solvePnP(
            PNP_MODEL_POINTS, img_pts, cam_mtx, dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return (None, None, None)
        rmat, _ = cv2.Rodrigues(rvec)
        yaw, pitch, roll = _rotation_matrix_to_euler_deg(rmat)
        return (
            float(np.clip(yaw, -90.0, 90.0)),
            float(np.clip(pitch, -90.0, 90.0)),
            float(np.clip(roll, -90.0, 90.0)),
        )
    except Exception:
        return (None, None, None)


def _detect_possible_glasses(
    full_bgr: np.ndarray,
    left_eye_box: Optional[tuple[int, int, int, int]],
    right_eye_box: Optional[tuple[int, int, int, int]],
    face_box: tuple[int, int, int, int],
) -> bool:
    """Heuristic check for eyeglass frames / glare across the eye and nose-bridge region."""
    if not left_eye_box or not right_eye_box:
        return False
    fh, fw = full_bgr.shape[:2]
    x1 = max(0, min(left_eye_box[0], right_eye_box[0]))
    y1 = max(0, min(left_eye_box[1], right_eye_box[1]))
    x2 = min(fw, max(left_eye_box[2], right_eye_box[2]))
    y2 = min(fh, max(left_eye_box[3], right_eye_box[3]))
    if x2 - x1 < 30 or y2 - y1 < 12:
        return False
    roi = full_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Specular reflection highlights + strong horizontal/vertical frame edges
    glare_ratio = float(np.mean(gray > 242))
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.mean(edges > 0))
    # Also check nose bridge sharpness/edges between the two eyes
    bx1 = min(left_eye_box[2], right_eye_box[2])
    bx2 = max(left_eye_box[0], right_eye_box[0])
    bridge_edge = 0.0
    if bx2 - bx1 > 4:
        b_edges = edges[:, max(0, bx1 - x1):min(edges.shape[1], bx2 - x1)]
        if b_edges.size > 0:
            bridge_edge = float(np.mean(b_edges > 0))
    return (glare_ratio > 0.035) or (edge_density > 0.19 and bridge_edge > 0.12)


class FaceAnalyzer:
    """Local CPU-compatible multi-face analyzer combining YuNet + MediaPipe FaceLandmarker."""

    def __init__(
        self,
        max_faces: int = 20,
        landmarker_model_path: Path = FACE_LANDMARKER_MODEL,
        yunet_model_path: Path = YUNET_MODEL,
        yunet_score_threshold: float = 0.62,
    ) -> None:
        self.max_faces = max(1, min(20, int(max_faces)))
        self.landmarker_model_path = Path(landmarker_model_path)
        self.yunet_model_path = Path(yunet_model_path)
        self.yunet_score_threshold = float(yunet_score_threshold)

        self._mp_multi: Optional[mp_vision.FaceLandmarker] = None
        self._mp_single: Optional[mp_vision.FaceLandmarker] = None
        self._yunet = None
        self._yunet_size: tuple[int, int] = (0, 0)
        self._init_models()

    def _init_models(self) -> None:
        if self.landmarker_model_path.is_file():
            model_bytes = self.landmarker_model_path.read_bytes()
            base_multi = mp_python.BaseOptions(model_asset_buffer=model_bytes)
            opts_multi = mp_vision.FaceLandmarkerOptions(
                base_options=base_multi,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=self.max_faces,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            self._mp_multi = mp_vision.FaceLandmarker.create_from_options(opts_multi)

            base_single = mp_python.BaseOptions(model_asset_buffer=model_bytes)
            opts_single = mp_vision.FaceLandmarkerOptions(
                base_options=base_single,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.35,
                min_face_presence_confidence=0.35,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            self._mp_single = mp_vision.FaceLandmarker.create_from_options(opts_single)
            logger.info("Loaded MediaPipe FaceLandmarker offline (%s)", self.landmarker_model_path.name)
        else:
            logger.warning("MediaPipe model missing: %s", self.landmarker_model_path)

        if self.yunet_model_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(self.yunet_model_path),
                    "",
                    (640, 360),
                    score_threshold=self.yunet_score_threshold,
                    nms_threshold=0.35,
                    top_k=max(50, self.max_faces * 3),
                )
                self._yunet_size = (640, 360)
                logger.info("Loaded OpenCV YuNet face detector offline (%s)", self.yunet_model_path.name)
            except Exception as exc:
                logger.warning("YuNet failed to load (%s); using MediaPipe detector only.", exc)
                self._yunet = None
        else:
            logger.warning("YuNet model missing or unavailable: %s", self.yunet_model_path)

    def is_ready(self) -> bool:
        return self._mp_multi is not None or self._yunet is not None

    def close(self) -> None:
        if self._mp_multi is not None:
            try:
                self._mp_multi.close()
            except Exception:
                pass
            self._mp_multi = None
        if self._mp_single is not None:
            try:
                self._mp_single.close()
            except Exception:
                pass
            self._mp_single = None

    def __del__(self) -> None:
        self.close()

    def _detect_yunet(self, preview_bgr: np.ndarray, scale_back: float) -> list[tuple[tuple[int, int, int, int], float]]:
        if self._yunet is None:
            return []
        ph, pw = preview_bgr.shape[:2]
        if self._yunet_size != (pw, ph):
            self._yunet.setInputSize((pw, ph))
            self._yunet_size = (pw, ph)
        try:
            _, faces = self._yunet.detect(preview_bgr)
        except Exception as exc:
            logger.debug("YuNet detect error: %s", exc)
            return []
        if faces is None or len(faces) == 0:
            return []
        out: list[tuple[tuple[int, int, int, int], float]] = []
        for det in faces:
            x, y, w, h = float(det[0]), float(det[1]), float(det[2]), float(det[3])
            conf = float(det[14])
            if w < 10 or h < 10:
                continue
            x1 = int(round(x * scale_back))
            y1 = int(round(y * scale_back))
            x2 = int(round((x + w) * scale_back))
            y2 = int(round((y + h) * scale_back))
            out.append(((x1, y1, x2, y2), conf))
        out.sort(key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]), reverse=True)
        return out[: self.max_faces]

    def _build_face_from_mediapipe(
        self,
        full_bgr: np.ndarray,
        landmarks,
        blendshapes,
        trans_matrix,
        offset_xy: tuple[int, int],
        region_wh: tuple[int, int],
        source: str,
        det_conf: float = 0.85,
        mode: str = "Portrait",
    ) -> FaceMetrics:
        fh, fw = full_bgr.shape[:2]
        ox, oy = offset_xy
        rw, rh = region_wh

        pts = np.array(
            [[ox + lm.x * rw, oy + lm.y * rh, lm.z * rw] for lm in landmarks],
            dtype=np.float32,
        )
        x1 = max(0, int(round(float(pts[:, 0].min()))))
        y1 = max(0, int(round(float(pts[:, 1].min()))))
        x2 = min(fw, int(round(float(pts[:, 0].max()))))
        y2 = min(fh, int(round(float(pts[:, 1].max()))))
        bbox = (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))
        face_w = bbox[2] - bbox[0]
        face_h = bbox[3] - bbox[1]
        area_ratio = float(face_w * face_h) / float(max(1, fw * fh))

        # Blendshapes dictionary
        bs: dict[str, float] = {}
        if blendshapes:
            for c in blendshapes:
                if getattr(c, "category_name", None):
                    bs[c.category_name] = float(c.score)

        # Head pose from MediaPipe transformation matrix or OpenCV solvePnP fallback
        yaw = pitch = roll = None
        if trans_matrix is not None:
            try:
                m = np.asarray(trans_matrix, dtype=np.float64)
                if m.shape == (4, 4):
                    yaw, pitch, roll = _rotation_matrix_to_euler_deg(m[:3, :3])
            except Exception:
                yaw = pitch = roll = None
        if yaw is None:
            yaw, pitch, roll = _estimate_head_pose_pnp(pts, fw, fh)

        if yaw is not None and pitch is not None and roll is not None:
            head_facing = (
                0.55 * float(np.clip(1.0 - abs(yaw) / 48.0, 0.0, 1.0))
                + 0.30 * float(np.clip(1.0 - abs(pitch) / 38.0, 0.0, 1.0))
                + 0.15 * float(np.clip(1.0 - abs(roll) / 40.0, 0.0, 1.0))
            )
        else:
            head_facing = 0.5

        # Eye boxes (original resolution)
        left_eye_box = _eye_box_from_landmarks(pts, LEFT_EYE_POLY, fw, fh)
        right_eye_box = _eye_box_from_landmarks(pts, RIGHT_EYE_POLY, fw, fh)

        # Glasses / glare heuristic
        possible_glasses = _detect_possible_glasses(full_bgr, left_eye_box, right_eye_box, bbox)

        # Eye openness: combine blink blendshapes + geometric EAR
        ear_l = _eye_aspect_ratio(pts, LEFT_EYE_EAR)
        ear_r = _eye_aspect_ratio(pts, RIGHT_EYE_EAR)
        ear_open_l = float(np.clip((ear_l - 0.12) / (0.30 - 0.12), 0.0, 1.0))
        ear_open_r = float(np.clip((ear_r - 0.12) / (0.30 - 0.12), 0.0, 1.0))

        has_blink_bs = ("eyeBlinkLeft" in bs) and ("eyeBlinkRight" in bs)
        if has_blink_bs:
            bs_open_l = float(np.clip(1.0 - bs["eyeBlinkLeft"], 0.0, 1.0))
            bs_open_r = float(np.clip(1.0 - bs["eyeBlinkRight"], 0.0, 1.0))
            open_l = 0.65 * bs_open_l + 0.35 * ear_open_l
            open_r = 0.65 * bs_open_r + 0.35 * ear_open_r
            blend_ear_diff = max(abs(bs_open_l - ear_open_l), abs(bs_open_r - ear_open_r))
        else:
            open_l = ear_open_l
            open_r = ear_open_r
            blend_ear_diff = 0.0

        # Account for perspective during slight head turn (weight slightly more toward visible eye)
        if yaw is not None and abs(yaw) > 22.0:
            eye_open_raw = 0.7 * max(open_l, open_r) + 0.3 * min(open_l, open_r)
        else:
            eye_open_raw = 0.6 * min(open_l, open_r) + 0.4 * ((open_l + open_r) * 0.5)

        # Reliability / uncertainty calculation (never claim false certainty)
        conf = 0.90
        if min(face_w, face_h) < 55:
            conf -= 0.35
        elif min(face_w, face_h) < 85:
            conf -= 0.15
        if yaw is not None and abs(yaw) > 35.0:
            conf -= 0.28
        elif yaw is not None and abs(yaw) > 25.0:
            conf -= 0.10
        if possible_glasses:
            conf -= 0.22
        if blend_ear_diff > 0.35:
            conf -= 0.32
        elif blend_ear_diff > 0.22:
            conf -= 0.12
        eye_confidence = float(np.clip(conf, 0.1, 1.0))

        if eye_confidence < 0.45:
            eye_status = "uncertain"
        elif min(open_l, open_r) < 0.32 or eye_open_raw < 0.35:
            eye_status = "closed"
        elif eye_open_raw < 0.62:
            eye_status = "partial"
        else:
            eye_status = "open"

        # Iris-based gaze estimation (distinguish eye gaze from head orientation)
        gaze_score: Optional[float] = None
        if pts.shape[0] > RIGHT_IRIS_CENTER and (yaw is None or abs(yaw) < 40.0) and min(face_w, face_h) >= 55:
            deviations = []
            for iris_i, outer_i, inner_i in (
                (LEFT_IRIS_CENTER, 33, 133),
                (RIGHT_IRIS_CENTER, 263, 362),
            ):
                p_iris = pts[iris_i, :2]
                p_a = pts[outer_i, :2]
                p_b = pts[inner_i, :2]
                mid = (p_a + p_b) * 0.5
                span = float(np.linalg.norm(p_b - p_a))
                if span > 4.0:
                    deviations.append(float(np.linalg.norm(p_iris - mid)) / span)
            if deviations:
                iris_dev = float(np.mean(deviations))
                iris_score = float(np.clip(1.0 - max(0.0, iris_dev - 0.06) / 0.22, 0.0, 1.0))
                if "eyeLookInLeft" in bs:
                    look_mag = max(
                        bs.get("eyeLookInLeft", 0.0),
                        bs.get("eyeLookOutLeft", 0.0),
                        bs.get("eyeLookInRight", 0.0),
                        bs.get("eyeLookOutRight", 0.0),
                        bs.get("eyeLookUpLeft", 0.0),
                        bs.get("eyeLookDownLeft", 0.0),
                    )
                    bs_gaze = float(np.clip(1.0 - look_mag * 1.15, 0.0, 1.0))
                    gaze_score = 0.55 * iris_score + 0.45 * bs_gaze
                else:
                    gaze_score = iris_score

        if gaze_score is not None:
            camera_facing = 0.60 * head_facing + 0.40 * gaze_score
        else:
            camera_facing = head_facing

        # Natural expression heuristic
        smile = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
        cheek_squint = 0.5 * (bs.get("cheekSquintLeft", 0.0) + bs.get("cheekSquintRight", 0.0))
        jaw_open = bs.get("jawOpen", 0.0)
        mouth_funnel = max(bs.get("mouthFunnel", 0.0), bs.get("mouthPucker", 0.0))
        brow_down = 0.5 * (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0))

        # Genuine composed portrait = 0.58; warm smile raises toward 1.0
        expr = 0.58 + 0.36 * smile + 0.14 * cheek_squint
        if mode == "Candid":
            # In Candid mode, laughter / open-mouth joy is preserved rather than penalized
            if jaw_open > 0.35 and smile < 0.20:
                expr -= (jaw_open - 0.35) * 0.45
            expr -= mouth_funnel * 0.15
        else:
            if jaw_open > 0.25 and smile < 0.30:
                expr -= (jaw_open - 0.25) * 0.70
            elif jaw_open > 0.55:
                expr -= (jaw_open - 0.55) * 0.40
            expr -= mouth_funnel * 0.35
            expr -= brow_down * 0.25
        natural_expr = float(np.clip(expr, 0.0, 1.0))

        # Original-resolution sharpness (face + eye regions)
        face_lap, face_ten, eye_sharp, noise_sigma, raw_sharp = compute_face_and_eye_sharpness(
            full_bgr, bbox, left_eye_box, right_eye_box
        )
        face_exp, face_luma = compute_exposure_score(full_bgr, bbox)

        # Compact pose/expression vector for duplicate/pose diversity checks
        pose_feature = np.array(
            [
                (yaw or 0.0) / 45.0,
                (pitch or 0.0) / 35.0,
                (roll or 0.0) / 35.0,
                smile,
                jaw_open,
                eye_open_raw,
                (bbox[0] + bbox[2]) * 0.5 / max(1, fw),
                (bbox[1] + bbox[3]) * 0.5 / max(1, fh),
            ],
            dtype=np.float32,
        )
        key_pts = np.array(
            [
                [(pts[i, 0] - bbox[0]) / max(1.0, float(face_w)), (pts[i, 1] - bbox[1]) / max(1.0, float(face_h))]
                for i in KEY_POSE_INDICES
                if i < pts.shape[0]
            ],
            dtype=np.float32,
        )

        return FaceMetrics(
            bbox=bbox,
            confidence=det_conf,
            area_ratio=area_ratio,
            has_landmarks=True,
            source=source,
            face_laplacian=face_lap,
            face_tenengrad=face_ten,
            eye_sharpness=eye_sharp,
            raw_sharpness=raw_sharp,
            noise_sigma=noise_sigma,
            left_eye_open=open_l,
            right_eye_open=open_r,
            eye_open_score=eye_open_raw,
            eye_status=eye_status,
            eye_confidence=eye_confidence,
            possible_glasses=possible_glasses,
            eye_blend_ear_diff=blend_ear_diff,
            head_yaw_deg=yaw,
            head_pitch_deg=pitch,
            head_roll_deg=roll,
            head_facing_score=head_facing,
            gaze_camera_score=gaze_score,
            camera_facing_score=camera_facing,
            smile_score=smile,
            natural_expression_score=natural_expr,
            face_luma_mean=face_luma,
            face_exposure_score=face_exp,
            pose_feature=pose_feature,
            key_landmarks_norm=key_pts,
            left_eye_box=left_eye_box,
            right_eye_box=right_eye_box,
        )

    def _build_face_yunet_only(
        self,
        full_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        conf: float,
    ) -> FaceMetrics:
        fh, fw = full_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(fw - 1, x1))
        y1 = max(0, min(fh - 1, y1))
        x2 = max(x1 + 1, min(fw, x2))
        y2 = max(y1 + 1, min(fh, y2))
        clamped = (x1, y1, x2, y2)
        area_ratio = float((x2 - x1) * (y2 - y1)) / float(max(1, fw * fh))
        face_lap, face_ten, eye_sharp, noise_sigma, raw_sharp = compute_face_and_eye_sharpness(
            full_bgr, clamped, None, None
        )
        face_exp, face_luma = compute_exposure_score(full_bgr, clamped)
        pose_feature = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, (x1 + x2) * 0.5 / max(1, fw), (y1 + y2) * 0.5 / max(1, fh)],
            dtype=np.float32,
        )
        return FaceMetrics(
            bbox=clamped,
            confidence=conf,
            area_ratio=area_ratio,
            has_landmarks=False,
            source="yunet",
            face_laplacian=face_lap,
            face_tenengrad=face_ten,
            eye_sharpness=eye_sharp,
            raw_sharpness=raw_sharp,
            noise_sigma=noise_sigma,
            eye_open_score=0.5,
            eye_status="uncertain",
            eye_confidence=0.1,
            head_facing_score=0.5,
            gaze_camera_score=None,
            camera_facing_score=0.5,
            natural_expression_score=0.55,
            face_luma_mean=face_luma,
            face_exposure_score=face_exp,
            pose_feature=pose_feature,
        )

    def _classify_foreground(
        self,
        faces: list[FaceMetrics],
        fw: int,
        fh: int,
        mode: str,
        manual_roi: Optional[tuple[float, float, float, float]] = None,
    ) -> None:
        if not faces:
            return

        if manual_roi is not None:
            rx1 = manual_roi[0] * fw
            ry1 = manual_roi[1] * fh
            rx2 = manual_roi[2] * fw
            ry2 = manual_roi[3] * fh
            for f in faces:
                cx, cy = f.center
                f.is_foreground = (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2)
            # If user ROI misses all faces, leave none marked foreground so score reflects it
            return

        max_dim = max(max(f.width, f.height) for f in faces)
        if max_dim <= 0:
            return

        # Centrality + size priority ranking so background guests don't dominate
        scored = []
        for f in faces:
            cx, cy = f.center
            dx = abs(cx / max(1, fw) - 0.5)
            dy = abs(cy / max(1, fh) - 0.45)
            centrality = float(np.clip(1.0 - math.hypot(dx, dy) * 0.9, 0.2, 1.0))
            rel_size = max(f.width, f.height) / float(max_dim)
            scored.append((f, rel_size, centrality, rel_size * (0.75 + 0.25 * centrality)))

        scored.sort(key=lambda item: item[3], reverse=True)

        if mode == "Portrait":
            for i, (f, rel, _cent, _p) in enumerate(scored):
                f.is_foreground = (i == 0) or (rel >= 0.78 and f.area_ratio >= 0.015)
        elif mode == "Couple":
            for i, (f, rel, _cent, _p) in enumerate(scored):
                f.is_foreground = (i < 2 and rel >= 0.45) or (rel >= 0.65 and i < 3)
        elif mode == "Family Group":
            for f, rel, _cent, _p in scored:
                f.is_foreground = (rel >= 0.42 and f.area_ratio >= 0.0025)
        else:  # Candid, Movement, Manual, Details
            for i, (f, rel, _cent, _p) in enumerate(scored):
                f.is_foreground = (i == 0) or (rel >= 0.50 and f.area_ratio >= 0.006)

        if not any(f.is_foreground for f in faces):
            scored[0][0].is_foreground = True

    def analyze_frame(
        self,
        full_bgr: np.ndarray,
        mode: str = "Portrait",
        preview_max_width: int = 1280,
        manual_roi: Optional[tuple[float, float, float, float]] = None,
        refine_small_faces: bool = True,
    ) -> list[FaceMetrics]:
        """Detect and analyze faces in one frame.

        Detection runs on a downscaled preview for speed; final sharpness and small-face
        landmark refinement run on exact original-resolution crops.
        """
        if mode == "Details":
            return []

        fh, fw = full_bgr.shape[:2]
        scale = min(1.0, float(preview_max_width) / float(max(1, fw)))
        if scale < 1.0:
            pw = int(round(fw * scale))
            ph = int(round(fh * scale))
            preview_bgr = cv2.resize(full_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
            scale_back = float(fw) / float(pw)
        else:
            preview_bgr = full_bgr
            pw, ph = fw, fh
            scale_back = 1.0

        # 1. YuNet multi-face detection (reliable for wide groups up to 20 faces)
        yunet_dets = self._detect_yunet(preview_bgr, scale_back)

        # 2. MediaPipe full-frame FaceLandmarker
        results: list[FaceMetrics] = []
        if self._mp_multi is not None:
            rgb_preview = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_preview)
            try:
                det = self._mp_multi.detect(mp_img)
            except Exception as exc:
                logger.debug("MediaPipe multi detect error: %s", exc)
                det = None

            if det and det.face_landmarks:
                bs_list = det.face_blendshapes or []
                mat_list = det.facial_transformation_matrixes or []
                for idx, lm_list in enumerate(det.face_landmarks[: self.max_faces]):
                    bs = bs_list[idx] if idx < len(bs_list) else None
                    mat = mat_list[idx] if idx < len(mat_list) else None
                    fm = self._build_face_from_mediapipe(
                        full_bgr=full_bgr,
                        landmarks=lm_list,
                        blendshapes=bs,
                        trans_matrix=mat,
                        offset_xy=(0, 0),
                        region_wh=(fw, fh),
                        source="mediapipe",
                        det_conf=0.88,
                        mode=mode,
                    )
                    results.append(fm)

        # 3. Match YuNet detections not covered by MediaPipe; refine on original-resolution crop
        for ybox, yconf in yunet_dets:
            if len(results) >= self.max_faces:
                break
            matched = any(_iou(ybox, existing.bbox) >= 0.25 for existing in results)
            if matched:
                continue

            refined = False
            if refine_small_faces and self._mp_single is not None:
                x1, y1, x2, y2 = ybox
                bw, bh = x2 - x1, y2 - y1
                if bw >= 24 and bh >= 24:
                    pad_x = int(bw * 0.45)
                    pad_y = int(bh * 0.45)
                    cx1 = max(0, x1 - pad_x)
                    cy1 = max(0, y1 - pad_y)
                    cx2 = min(fw, x2 + pad_x)
                    cy2 = min(fh, y2 + pad_y)
                    crop_bgr = full_bgr[cy1:cy2, cx1:cx2]
                    if crop_bgr.size > 0:
                        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                        crop_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
                        try:
                            sdet = self._mp_single.detect(crop_mp)
                            if sdet and sdet.face_landmarks:
                                bs = sdet.face_blendshapes[0] if sdet.face_blendshapes else None
                                mat = sdet.facial_transformation_matrixes[0] if sdet.facial_transformation_matrixes else None
                                fm = self._build_face_from_mediapipe(
                                    full_bgr=full_bgr,
                                    landmarks=sdet.face_landmarks[0],
                                    blendshapes=bs,
                                    trans_matrix=mat,
                                    offset_xy=(cx1, cy1),
                                    region_wh=(cx2 - cx1, cy2 - cy1),
                                    source="yunet+mediapipe",
                                    det_conf=yconf,
                                    mode=mode,
                                )
                                results.append(fm)
                                refined = True
                        except Exception:
                            refined = False

            if not refined:
                results.append(self._build_face_yunet_only(full_bgr, ybox, yconf))

        # Sort largest first & classify foreground subjects
        results.sort(key=lambda f: f.area_ratio, reverse=True)
        self._classify_foreground(results, fw, fh, mode=mode, manual_roi=manual_roi)
        return results
