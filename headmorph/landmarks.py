"""Face landmark detection (MediaPipe, 478 points)."""
from __future__ import annotations

import atexit
import threading

import numpy as np

from . import paths

MODEL = paths.DATA / "face_landmarker.task"
_lock = threading.Lock()
_detector = None


def detect(rgb: np.ndarray):
    """rgb uint8 HxWx3 -> (478,3) pixel x, y and relative depth in pixel units, or None."""
    global _detector
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    with _lock:  # the landmarker is not re-entrant
        if _detector is None:
            _detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_buffer=MODEL.read_bytes()), num_faces=2,
                min_face_detection_confidence=0.3, min_face_presence_confidence=0.3))
            atexit.register(_detector.close)
        h, w = rgb.shape[:2]
        # Tightly cropped portraits defeat the detector, so retry with a margin.
        for pad in (0, 0.35, 0.8):
            p = int(max(h, w) * pad)
            img = np.pad(rgb, ((p, p), (p, p), (0, 0)), mode="edge") if p else rgb
            res = _detector.detect(mp.Image(mp.ImageFormat.SRGB, np.ascontiguousarray(img)))
            if res.face_landmarks:
                H, W = img.shape[:2]
                faces = [np.array([[q.x * W - p, q.y * H - p, q.z * W] for q in f]) for f in res.face_landmarks]
                return max(faces, key=lambda f: np.ptp(f[:, 0]) * np.ptp(f[:, 1]))
    return None
