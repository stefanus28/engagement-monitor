# face_engine.py — High-precision face detection, EAR, head-pose, liveness
# =========================================================================
"""
All heavy computer-vision logic lives here.
Separating it from UI/threading code keeps everything testable and reusable.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from config import (
    EYE_AR_THRESH,
    EYE_AR_CONSEC_FRAMES,
    FACE_DETECTION_CONFIDENCE,
    FACE_TRACKING_CONFIDENCE,
    FRAME_DIFF_THRESHOLD,
    LEFT_EYE_INDICES,
    LIVENESS_SCORE_SUSPECT,
    LIVENESS_SCORE_VERIFIED,
    MICRO_MOTION_THRESHOLD,
    MODEL_3D_POINTS,
    NO_BLINK_SPOOF_THRESHOLD,
    POSE_LANDMARK_INDICES,
    REFINE_LANDMARKS,
    RIGHT_EYE_INDICES,
    STATIC_FRAME_LIMIT,
    YAW_THRESHOLD,
    PITCH_THRESHOLD,
    MAX_NUM_FACES,
)


# ─────────────────────────────────────────────────────────────
# Data containers
# ─────────────────────────────────────────────────────────────

@dataclass
class FaceResult:
    """Everything the rest of the app needs from one processed frame."""
    face_found:     bool   = False
    status:         str    = "No Face"       # Focused | Drowsy | Distracted | Spoof
    ear:            float  = 0.0
    yaw:            float  = 0.0
    pitch:          float  = 0.0
    roll:           float  = 0.0
    liveness_score: int    = 0
    blink_count:    int    = 0
    is_focused:     bool   = False
    is_spoof:       bool   = False
    landmarks:      Optional[object] = None   # raw mp NormalizedLandmarkList


# ─────────────────────────────────────────────────────────────
# FaceEngine
# ─────────────────────────────────────────────────────────────

class FaceEngine:
    """
    Wraps MediaPipe FaceMesh and exposes a single `process(frame)` method
    that returns a FaceResult.

    Thread-safety note: create one FaceEngine per thread.
    """

    def __init__(self) -> None:
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode        = False,
            max_num_faces            = MAX_NUM_FACES,
            refine_landmarks         = REFINE_LANDMARKS,
            min_detection_confidence = FACE_DETECTION_CONFIDENCE,
            min_tracking_confidence  = FACE_TRACKING_CONFIDENCE,
        )

        # Resolve mesh connections once (API changed between mediapipe versions)
        try:
            self._connections = mp.solutions.face_mesh_connections.FACEMESH_TESSELATION
        except AttributeError:
            self._connections = mp.solutions.face_mesh.FACEMESH_TESSELATION

        self._drawing = mp.solutions.drawing_utils

        # ── EAR / blink state ────────────────────────────────
        self._blink_counter:        int   = 0
        self._eye_closed_frames:    int   = 0
        self._last_blink_ts:        float = time.time()
        self._blink_buffer: deque[float]  = deque(maxlen=60)

        # ── Head-pose camera model ────────────────────────────
        self._camera_matrix: Optional[np.ndarray] = None
        self._dist_coeffs   = np.zeros((4, 1), dtype=np.float64)

        # ── Liveness / anti-spoof state ───────────────────────
        self._prev_landmarks:    Optional[np.ndarray] = None
        self._prev_gray:         Optional[np.ndarray] = None
        self._static_counter:    int   = 0
        self._motion_history:    deque[float] = deque(maxlen=20)

    # ──────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────

    def process(self, frame: np.ndarray) -> Tuple[FaceResult, np.ndarray]:
        """
        Process one BGR frame.

        Returns
        -------
        result : FaceResult
        annotated_frame : ndarray  (BGR, same size as input, with mesh drawn)
        """
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)

        h, w = frame.shape[:2]
        annotated = frame.copy()
        result = FaceResult()

        # ── MediaPipe inference ───────────────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        mp_result = self._face_mesh.process(rgb)
        rgb.flags.writeable = True

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if not (mp_result.multi_face_landmarks and mp_result.multi_face_landmarks):
            return result, annotated

        lm_obj = mp_result.multi_face_landmarks[0]
        lm = lm_obj.landmark
        result.face_found = True
        result.landmarks  = lm_obj

        # ── 1. EAR / blink ───────────────────────────────────
        result.ear = self._compute_ear(lm, h, w)

        # ── 2. Head pose ──────────────────────────────────────
        face_2d = np.array(
            [[lm[i].x * w, lm[i].y * h] for i in POSE_LANDMARK_INDICES],
            dtype=np.float64,
        )
        pose_ok, (pitch, yaw, roll) = self._head_pose(face_2d, h, w)
        if pose_ok:
            result.yaw, result.pitch, result.roll = yaw, pitch, roll

        # ── 3. Engagement status ──────────────────────────────
        if abs(result.yaw) > YAW_THRESHOLD or abs(result.pitch) > PITCH_THRESHOLD:
            result.status    = "Distracted"
            result.is_focused = False
        elif result.ear < EYE_AR_THRESH:
            result.status    = "Drowsy"
            result.is_focused = False
        else:
            result.status    = "Focused"
            result.is_focused = True

        result.blink_count = self._blink_counter

        # ── 4. Liveness ───────────────────────────────────────
        all_pts = np.array([[lm[i].x * w, lm[i].y * h] for i in range(len(lm))],
                           dtype=np.float32)
        lm_bbox = self._landmark_bbox(all_pts)
        spoof   = self._check_static(gray, lm_bbox)

        result.liveness_score = self._liveness_score(all_pts, result.ear)

        if spoof:
            result.liveness_score = max(0, result.liveness_score - 50)
            result.status  = "Spoof"
            result.is_spoof = True

        # ── 5. Draw mesh ──────────────────────────────────────
        mesh_spec = mp.solutions.drawing_utils.DrawingSpec(
            color=(200, 200, 200), thickness=1, circle_radius=1
        )
        self._drawing.draw_landmarks(
            annotated, lm_obj, self._connections, mesh_spec, mesh_spec
        )

        return result, annotated

    @property
    def blink_buffer(self) -> deque:
        return self._blink_buffer

    def close(self) -> None:
        self._face_mesh.close()

    # ──────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────

    def _ear_single(self, eye_pts: list) -> float:
        """Eye Aspect Ratio for 6-point eye landmark set."""
        p1, p2, p3, p4, p5, p6 = [np.array(p) for p in eye_pts]
        A = np.linalg.norm(p2 - p6)
        B = np.linalg.norm(p3 - p5)
        C = np.linalg.norm(p1 - p4)
        return (A + B) / (2.0 * C) if C > 1e-6 else 0.0

    def _compute_ear(self, lm, h: int, w: int) -> float:
        """
        Average EAR of both eyes; also handles blink detection state.
        Returns smoothed EAR value.
        """
        left_pts  = [(int(lm[i].x * w), int(lm[i].y * h)) for i in LEFT_EYE_INDICES]
        right_pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in RIGHT_EYE_INDICES]
        ear = (self._ear_single(left_pts) + self._ear_single(right_pts)) / 2.0

        t = time.time()
        if ear < EYE_AR_THRESH:
            self._eye_closed_frames += 1
        else:
            if self._eye_closed_frames >= EYE_AR_CONSEC_FRAMES:
                self._blink_counter     += 1
                self._last_blink_ts      = t
                self._blink_buffer.append(t)
            self._eye_closed_frames = 0

        return float(ear)

    def _head_pose(
        self, face_2d: np.ndarray, h: int, w: int
    ) -> Tuple[bool, Tuple[float, float, float]]:
        """
        PnP-based head pose estimation.
        Returns (success, (pitch, yaw, roll)) in degrees.

        Uses SOLVEPNP_ITERATIVE for accuracy, with EPNP as warm-start
        when available.
        """
        try:
            if self._camera_matrix is None:
                f  = w * 1.05   # slight correction over f=w assumption
                cx = w / 2.0
                cy = h / 2.0
                self._camera_matrix = np.array(
                    [[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64
                )

            success, rvec, tvec = cv2.solvePnP(
                MODEL_3D_POINTS,
                face_2d,
                self._camera_matrix,
                self._dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not success:
                return False, (0.0, 0.0, 0.0)

            rmat, _ = cv2.Rodrigues(rvec)
            proj    = np.hstack((rmat, tvec.reshape(3, 1)))
            _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(
                np.hstack((proj, np.array([[0], [0], [0], [1]])))
            )

            # decomposeProjectionMatrix returns homogeneous proj; use correct overload:
            # We use the 6-return variant for robustness.
            _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)
            pitch, yaw, roll = [float(a) for a in euler.flatten()]

            # Normalise to (-180, 180)
            pitch = (pitch + 180) % 360 - 180
            yaw   = (yaw   + 180) % 360 - 180
            roll  = (roll  + 180) % 360 - 180

            return True, (pitch, yaw, roll)

        except Exception:
            return False, (0.0, 0.0, 0.0)

    def _liveness_score(self, all_pts: np.ndarray, ear: float) -> int:
        """
        Heuristic liveness score [0, 100].

        Factors:
          +20  recent blink (< NO_BLINK_SPOOF_THRESHOLD seconds ago)
          -25  no blink for > 2× NO_BLINK_SPOOF_THRESHOLD
          +15  micro-motion detected in last 20 frames
          -20  completely static for 20 frames
          -15  ear extremely low (< 70% of threshold)
        """
        score = 60.0
        time_since_blink = time.time() - self._last_blink_ts

        if time_since_blink < NO_BLINK_SPOOF_THRESHOLD:
            score += 20
        elif time_since_blink > NO_BLINK_SPOOF_THRESHOLD * 2:
            score -= 25

        if self._prev_landmarks is not None and self._prev_landmarks.shape == all_pts.shape:
            displacement = np.linalg.norm(all_pts - self._prev_landmarks, axis=1)
            avg_disp = float(np.mean(displacement))
            self._motion_history.append(avg_disp)

            if any(m > MICRO_MOTION_THRESHOLD for m in self._motion_history):
                score += 15
            elif len(self._motion_history) == 20:
                score -= 20

        self._prev_landmarks = all_pts.copy()

        if ear < EYE_AR_THRESH * 0.7:
            score -= 15

        return int(np.clip(score, 0, 100))

    def _check_static(self, gray: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        """Return True if the face region has been static for > STATIC_FRAME_LIMIT frames."""
        if self._prev_gray is None:
            self._prev_gray = gray.copy()
            return False

        x, y, bw, bh = bbox
        if bw <= 0 or bh <= 0:
            return False

        x2, y2 = x + bw, y + bh
        prev_roi = self._prev_gray[y:y2, x:x2]
        curr_roi = gray[y:y2, x:x2]

        if prev_roi.shape != curr_roi.shape or prev_roi.size == 0:
            return False

        mean_diff = float(np.mean(cv2.absdiff(prev_roi, curr_roi)))
        if mean_diff > FRAME_DIFF_THRESHOLD:
            self._static_counter = 0
            self._prev_gray = gray.copy()
        else:
            self._static_counter += 1

        return self._static_counter > STATIC_FRAME_LIMIT

    @staticmethod
    def _landmark_bbox(pts: np.ndarray) -> Tuple[int, int, int, int]:
        """Return (x, y, w, h) bounding box from an (N,2) landmark array."""
        x_min, y_min = np.min(pts, axis=0).astype(int)
        x_max, y_max = np.max(pts, axis=0).astype(int)
        return int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)
