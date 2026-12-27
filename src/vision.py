"""Shared face / eye cropping, landmark measurements and CLAHE."""
import math
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

ROOT = Path(__file__).resolve().parent.parent
LANDMARKER = ROOT / "models" / "face_landmarker.task"
SIZE = 224
R_EYE = [33, 160, 158, 133, 153, 144]
L_EYE = [362, 385, 387, 263, 373, 380]
FEATURES = ["ear", "mar", "blink", "squint", "jaw", "look_down", "brow_down", "brow_up",
            "pitch", "yaw", "roll"]


def make_landmarker(video=False):
    mode = mp_vision.RunningMode.VIDEO if video else mp_vision.RunningMode.IMAGE
    # Passing bytes avoids MediaPipe problems with non-ASCII Windows paths.
    return mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=LANDMARKER.read_bytes()),
        running_mode=mode, num_faces=1, output_face_blendshapes=True,
        output_facial_transformation_matrixes=True))


def detect(landmarker, rgb, timestamp_ms=None):
    """Return (points in pixels, feature dict) or None when there is no face."""
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = (landmarker.detect(image) if timestamp_ms is None
           else landmarker.detect_for_video(image, timestamp_ms))
    if not res.face_landmarks:
        return None
    h, w = rgb.shape[:2]
    pts = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], np.float32)
    bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
    pair = lambda name: (bs[name + "Left"] + bs[name + "Right"]) / 2
    m = np.array(res.facial_transformation_matrixes[0])[:3, :3]
    m = m / np.linalg.norm(m, axis=0)
    feats = dict(
        ear=(eye_ratio(pts, R_EYE) + eye_ratio(pts, L_EYE)) / 2,
        mar=dist(pts[13], pts[14]) / (dist(pts[78], pts[308]) + 1e-6),
        blink=pair("eyeBlink"), squint=pair("eyeSquint"), jaw=bs["jawOpen"],
        look_down=pair("eyeLookDown"), brow_down=pair("browDown"), brow_up=bs["browInnerUp"],
        pitch=math.degrees(math.atan2(m[2, 1], m[2, 2])),
        yaw=math.degrees(math.asin(float(np.clip(-m[2, 0], -1, 1)))),
        roll=math.degrees(math.atan2(m[1, 0], m[0, 0])))
    return pts, {k: float(v) for k, v in feats.items()}


def dist(a, b):
    return float(np.linalg.norm(a - b))


def eye_ratio(p, i):
    return (dist(p[i[1]], p[i[5]]) + dist(p[i[2]], p[i[4]])) / (2 * dist(p[i[0]], p[i[3]]) + 1e-6)


def _crop(rgb, x0, y0, x1, y1):
    h, w = rgb.shape[:2]
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return cv2.resize(rgb[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def crops(rgb, pts):
    """Face box plus 10% margin, and an eye band located from the eye landmarks."""
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    fw, fh = x1 - x0, y1 - y0
    face = _crop(rgb, x0 - .1 * fw, y0 - .1 * fh, x1 + .1 * fw, y1 + .1 * fh)
    cy = pts[R_EYE + L_EYE][:, 1].mean()
    eyes = _crop(rgb, x0, cy - .16 * fh, x1, cy + .16 * fh)
    return None if face is None or eyes is None else (face, eyes)


def clahe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
