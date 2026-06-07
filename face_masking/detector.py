"""Face detection using MediaPipe Tasks FaceLandmarker.

Provides per-face:
  * pixel-space bounding box (derived from the mesh extent)
  * 6 coarse keypoints (eyes/nose/mouth/ears-approximated) for legacy
    image masks that only need anchor points
  * full 478 landmarks in pixel space (np.ndarray, shape (N, 2))
  * blendshape scores (e.g. ``eyeBlinkLeft``, ``jawOpen``) for masks
    that want to react to the user's expression

The model file is auto-downloaded on first use.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
_DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
)

# Landmark indices (subject-perspective naming: subject's right eye sits
# on the image's left side; this matches the blendshape category names).
LM = {
    "right_eye_outer": 33,
    "right_eye_inner": 133,
    "right_eye_top": 159,
    "right_eye_bottom": 145,
    "left_eye_outer": 263,
    "left_eye_inner": 362,
    "left_eye_top": 386,
    "left_eye_bottom": 374,
    "nose_tip": 1,
    "nose_bridge": 168,
    "mouth_corner_right": 61,
    "mouth_corner_left": 291,
    "mouth_upper_inner": 13,
    "mouth_lower_inner": 14,
    "mouth_upper_outer": 0,
    "mouth_lower_outer": 17,
    "forehead": 10,
    "chin": 152,
    "right_ear": 234,
    "left_ear": 454,
}


@dataclass
class Face:
    bbox: tuple[int, int, int, int]  # x, y, w, h in pixels
    keypoints: dict[str, tuple[float, float]]
    landmarks: np.ndarray  # shape (N, 2), float32, pixel space
    blendshapes: dict[str, float] = field(default_factory=dict)
    score: float = 0.0

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w / 2, y + h / 2)

    def lm(self, idx: int) -> np.ndarray:
        """Return landmark ``idx`` as a length-2 float32 array (x, y)."""
        return self.landmarks[idx]


def _ensure_model(path: Path) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"Downloading FaceLandmarker model -> {path} ...")
    urllib.request.urlretrieve(_MODEL_URL, tmp)
    os.replace(tmp, path)
    return path


class FaceDetector:
    """Thin wrapper around mediapipe.tasks.vision.FaceLandmarker.

    Emits :class:`Face` records with landmarks + blendshapes so downstream
    masks can be expression-aware.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        max_faces: int = 4,
        model_path: str | Path | None = None,
    ) -> None:
        path = Path(model_path) if model_path else _DEFAULT_MODEL_PATH
        _ensure_model(path)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(path)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=max_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
            min_face_presence_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self._lm = mp_vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr) -> list[Face]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._lm.detect(mp_image)
        H, W = frame_bgr.shape[:2]
        faces: list[Face] = []
        face_landmarks_list = result.face_landmarks or []
        blendshapes_list = result.face_blendshapes or []
        for i, landmarks in enumerate(face_landmarks_list):
            pts = np.array(
                [(lm.x * W, lm.y * H) for lm in landmarks],
                dtype=np.float32,
            )
            xs = pts[:, 0]
            ys = pts[:, 1]
            x_min = int(np.clip(xs.min(), 0, W - 1))
            y_min = int(np.clip(ys.min(), 0, H - 1))
            x_max = int(np.clip(xs.max(), 0, W - 1))
            y_max = int(np.clip(ys.max(), 0, H - 1))
            bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

            kps = {
                "right_eye": tuple(
                    ((pts[LM["right_eye_outer"]] + pts[LM["right_eye_inner"]])
                     / 2).tolist()
                ),
                "left_eye": tuple(
                    ((pts[LM["left_eye_outer"]] + pts[LM["left_eye_inner"]])
                     / 2).tolist()
                ),
                "nose": tuple(pts[LM["nose_tip"]].tolist()),
                "mouth": tuple(
                    ((pts[LM["mouth_upper_inner"]] + pts[LM["mouth_lower_inner"]])
                     / 2).tolist()
                ),
                "right_ear": tuple(pts[LM["right_ear"]].tolist()),
                "left_ear": tuple(pts[LM["left_ear"]].tolist()),
            }

            blendshapes: dict[str, float] = {}
            if i < len(blendshapes_list):
                for bs in blendshapes_list[i]:
                    name = getattr(bs, "category_name", None) or bs.display_name
                    if name:
                        blendshapes[name] = float(bs.score)

            faces.append(Face(
                bbox=bbox,
                keypoints=kps,
                landmarks=pts,
                blendshapes=blendshapes,
                score=1.0,
            ))
        return faces

    def close(self) -> None:
        try:
            self._lm.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()
