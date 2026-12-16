"""Computer-vision front end: hand detection + landmark feature extraction.

Uses the MediaPipe Tasks HandLandmarker to find up to two hands per frame and
turns their 21 3-D landmarks into a fixed-length, position/scale-normalised
feature vector that the deep-learning model consumes.
"""
from __future__ import annotations

import time
import urllib.request

import cv2
import numpy as np

from . import config

# Standard 21-point hand skeleton.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (9, 10), (10, 11), (11, 12),               # middle
    (13, 14), (14, 15), (15, 16),              # ring
    (0, 17), (17, 18), (18, 19), (19, 20),     # pinky
    (5, 9), (9, 13), (13, 17),                 # palm
]
HAND_COLORS = {"Left": (255, 140, 0), "Right": (0, 200, 255)}


def ensure_hand_model() -> str:
    """Download the MediaPipe hand landmarker model if it is not cached yet."""
    path = config.HAND_MODEL_PATH
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand landmarker model to {path} ...")
        urllib.request.urlretrieve(config.HAND_MODEL_URL, path)
    return str(path)


def normalize_hand(points: np.ndarray) -> np.ndarray:
    """(21, 3) landmarks -> 65-dim feature.

    Shape features are translation- and scale-invariant (relative to the wrist,
    divided by hand size); the wrist's image position is appended so signs that
    differ by *where* they are made remain distinguishable.
    """
    wrist = points[0].copy()
    rel = points - wrist
    scale = np.max(np.linalg.norm(rel[:, :2], axis=1))
    if scale > 1e-6:
        rel = rel / scale
    return np.concatenate([rel.flatten(), wrist[:2]]).astype(np.float32)


def features_from_result(result) -> tuple[np.ndarray, bool]:
    """Convert a HandLandmarkerResult to a FEATURE_DIM vector.

    Slot 0 = left hand, slot 1 = right hand; a missing hand is all zeros.
    """
    feats = np.zeros((config.NUM_HANDS, config.PER_HAND_DIM), dtype=np.float32)
    found = False
    for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        side = handedness[0].category_name  # "Left" / "Right"
        slot = 0 if side == "Left" else 1
        pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
        feats[slot] = normalize_hand(pts)
        found = True
    return feats.flatten(), found


def draw_hands(frame: np.ndarray, result) -> None:
    """Draw landmark skeletons onto a BGR frame in place."""
    h, w = frame.shape[:2]
    for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        color = HAND_COLORS.get(handedness[0].category_name, (0, 255, 0))
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, p, 4, color, 1, cv2.LINE_AA)


class HandTracker:
    """Thin wrapper around MediaPipe HandLandmarker in VIDEO mode."""

    def __init__(self, num_hands: int = 2, min_conf: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_hand_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray):
        """Run detection on a BGR frame. Returns (result, features, hand_found)."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int(time.monotonic() * 1000)
        ts = max(ts, self._last_ts + 1)  # VIDEO mode needs strictly increasing timestamps
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        feats, found = features_from_result(result)
        return result, feats, found

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_camera(index: int = 0, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    # CAP_DSHOW opens much faster than the default backend on Windows.
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def put_text(frame, text, org, scale=0.8, color=(255, 255, 255), thickness=2, bg=(0, 0, 0)):
    """Text with a dark backing box for readability."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = org
    cv2.rectangle(frame, (x - 4, y - th - 6), (x + tw + 4, y + base + 2), bg, -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
