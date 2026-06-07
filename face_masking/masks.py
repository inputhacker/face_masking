"""Mask catalog and rendering strategies.

Three concrete mask kinds are provided:

  * :class:`ImageMask`         - composites a transparent PNG aligned to
                                  the detected face bbox (santa, bunny, ...).
  * :class:`BlurMask`          - soft elliptical Gaussian blur over the face
                                  for a privacy/foggy look.
  * :class:`AnimatedCatMask`   - draws a cat face programmatically using
                                  the user's landmarks, with eyes and mouth
                                  that react to ``eyeBlinkLeft/Right`` and
                                  ``jawOpen`` blendshapes.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .detector import Face

from .detector import LM


DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "masks"

# MediaPipe Face Mesh "face oval" landmark indices, as a closed polygon
# (clockwise around the visible face boundary). Source: mediapipe
# FACEMESH_FACE_OVAL connections.
FACE_OVAL_IDS = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class Mask(ABC):
    """Abstract mask. Concrete subclasses implement ``apply``."""

    name: str

    @abstractmethod
    def apply(self, frame_bgr: np.ndarray, face: "Face",
              enable_rotation: bool = True) -> None:
        """Render this mask onto ``frame_bgr`` in place for ``face``."""

    def make_thumbnail(self, size: int) -> np.ndarray:
        """Return a (size, size, 3) BGR thumbnail for UI listings.

        Default: a flat color with the mask name. Subclasses override.
        """
        thumb = np.full((size, size, 3), 45, dtype=np.uint8)
        cv2.putText(thumb, self.name, (8, size // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2,
                    cv2.LINE_AA)
        return thumb


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _eye_angle_degrees(face: "Face") -> float:
    """Angle (deg) of the line from right_eye to left_eye in image space."""
    kps = face.keypoints
    if "left_eye" not in kps or "right_eye" not in kps:
        return 0.0
    lx, ly = kps["left_eye"]
    rx, ry = kps["right_eye"]
    return math.degrees(math.atan2(ly - ry, lx - rx))


def _alpha_blend(dst_bgr: np.ndarray, src_bgra: np.ndarray,
                 x: int, y: int) -> None:
    H, W = dst_bgr.shape[:2]
    sh, sw = src_bgra.shape[:2]
    x0 = max(x, 0); y0 = max(y, 0)
    x1 = min(x + sw, W); y1 = min(y + sh, H)
    if x0 >= x1 or y0 >= y1:
        return
    sx0 = x0 - x; sy0 = y0 - y
    sx1 = sx0 + (x1 - x0); sy1 = sy0 + (y1 - y0)
    src_region = src_bgra[sy0:sy1, sx0:sx1]
    dst_region = dst_bgr[y0:y1, x0:x1]
    alpha = (src_region[:, :, 3:4].astype(np.float32)) / 255.0
    src_rgb = src_region[:, :, :3].astype(np.float32)
    dst_f = dst_region.astype(np.float32)
    blended = src_rgb * alpha + dst_f * (1.0 - alpha)
    dst_bgr[y0:y1, x0:x1] = blended.astype(np.uint8)


def _thumb_from_bgra(image_bgra: np.ndarray, size: int,
                     bg=(50, 50, 55)) -> np.ndarray:
    """Center-fit ``image_bgra`` into a (size, size, 3) BGR canvas."""
    h, w = image_bgra.shape[:2]
    s = min(size / w, size / h)
    nw = max(1, int(w * s))
    nh = max(1, int(h * s))
    resized = cv2.resize(image_bgra, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), bg, dtype=np.uint8)
    x0 = (size - nw) // 2
    y0 = (size - nh) // 2
    _alpha_blend(canvas, resized, x0, y0)
    return canvas


def _rotation_axes(angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (right, up) unit vectors for a face tilted by ``angle_deg``.

    ``right`` points along the eye axis (right_eye -> left_eye); ``up``
    points from chin toward forehead. Image-space y-axis is downward.
    """
    a = math.radians(angle_deg)
    cos_t = math.cos(a)
    sin_t = math.sin(a)
    right = np.array([cos_t, sin_t], dtype=np.float32)
    up = np.array([sin_t, -cos_t], dtype=np.float32)
    return right, up


# ---------------------------------------------------------------------------
# ImageMask
# ---------------------------------------------------------------------------

@dataclass
class ImageMask(Mask):
    name: str
    image_bgra: np.ndarray  # HxWx4 BGRA, uint8
    face_anchor: tuple[float, float, float, float]  # (x, y, w, h) in [0,1]
    scale: float = 1.0

    @property
    def size_wh(self) -> tuple[int, int]:
        h, w = self.image_bgra.shape[:2]
        return (w, h)

    def apply(self, frame_bgr: np.ndarray, face: "Face",
              enable_rotation: bool = True) -> None:
        fx, fy, fw, fh = face.bbox
        if fw <= 0 or fh <= 0:
            return
        ax, ay, aw, ah = self.face_anchor
        mw, mh = self.size_wh
        if aw <= 0 or ah <= 0:
            return

        scale = (fw / (aw * mw)) * self.scale
        new_w = max(1, int(round(mw * scale)))
        new_h = max(1, int(round(mh * scale)))
        resized = cv2.resize(self.image_bgra, (new_w, new_h),
                             interpolation=cv2.INTER_AREA)
        anchor_cx = (ax + aw / 2.0) * new_w
        anchor_cy = (ay + ah / 2.0) * new_h
        face_cx = fx + fw / 2.0
        face_cy = fy + fh / 2.0

        if enable_rotation:
            angle = _eye_angle_degrees(face)
            M = cv2.getRotationMatrix2D((anchor_cx, anchor_cy), -angle, 1.0)
            resized = cv2.warpAffine(
                resized, M, (new_w, new_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )

        top_left_x = int(round(face_cx - anchor_cx))
        top_left_y = int(round(face_cy - anchor_cy))
        _alpha_blend(frame_bgr, resized, top_left_x, top_left_y)

    def make_thumbnail(self, size: int) -> np.ndarray:
        return _thumb_from_bgra(self.image_bgra, size)


# ---------------------------------------------------------------------------
# BlurMask
# ---------------------------------------------------------------------------

@dataclass
class BlurMask(Mask):
    name: str = "Blur"
    radius_scale: tuple[float, float] = (1.05, 1.20)
    kernel_ratio: float = 0.22
    feather: float = 0.30
    falloff: float = 1.6
    rotate_with_head: bool = True
    wash_strength: float = 0.10

    def apply(self, frame_bgr: np.ndarray, face: "Face",
              enable_rotation: bool = True) -> None:
        fx, fy, fw, fh = face.bbox
        if fw <= 0 or fh <= 0:
            return
        H, W = frame_bgr.shape[:2]

        cx = fx + fw / 2.0
        cy = fy + fh / 2.0
        rx = (fw / 2.0) * self.radius_scale[0]
        ry = (fh / 2.0) * self.radius_scale[1]

        pad = int(max(rx, ry) * 0.1) + 4
        x0 = max(0, int(math.floor(cx - rx - pad)))
        y0 = max(0, int(math.floor(cy - ry - pad)))
        x1 = min(W, int(math.ceil(cx + rx + pad)))
        y1 = min(H, int(math.ceil(cy + ry + pad)))
        if x0 >= x1 or y0 >= y1:
            return

        roi = frame_bgr[y0:y1, x0:x1]
        rh, rw = roi.shape[:2]

        k = max(7, int(self.kernel_ratio * fw) | 1)
        blurred = cv2.GaussianBlur(roi, (k, k), 0)

        if self.wash_strength > 0:
            wash = np.full_like(blurred, 235)
            blurred = cv2.addWeighted(
                blurred, 1.0 - self.wash_strength, wash, self.wash_strength, 0
            )

        rcx = cx - x0
        rcy = cy - y0
        if enable_rotation and self.rotate_with_head:
            theta = math.radians(_eye_angle_degrees(face))
        else:
            theta = 0.0
        cos_t = math.cos(theta); sin_t = math.sin(theta)

        yy, xx = np.indices((rh, rw), dtype=np.float32)
        dx = xx - rcx; dy = yy - rcy
        rdx = dx * cos_t + dy * sin_t
        rdy = -dx * sin_t + dy * cos_t
        d = np.sqrt((rdx / rx) ** 2 + (rdy / ry) ** 2)

        feather = max(1e-3, self.feather)
        alpha = np.clip((1.0 - d) / feather, 0.0, 1.0) ** self.falloff
        alpha = alpha[..., None]

        out = blurred.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
        frame_bgr[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)

    def make_thumbnail(self, size: int) -> np.ndarray:
        canvas = np.full((size, size, 3), 60, dtype=np.uint8)
        # Stylized "face" silhouette
        cv2.ellipse(canvas, (size // 2, size // 2),
                    (int(size * 0.30), int(size * 0.36)),
                    0, 0, 360, (180, 180, 190), -1, cv2.LINE_AA)
        # Eyes / mouth as dots that will be blurred away
        cv2.circle(canvas, (int(size * 0.42), int(size * 0.45)),
                   max(2, size // 26), (60, 60, 70), -1, cv2.LINE_AA)
        cv2.circle(canvas, (int(size * 0.58), int(size * 0.45)),
                   max(2, size // 26), (60, 60, 70), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (size // 2, int(size * 0.62)),
                    (size // 10, size // 28), 0, 0, 180,
                    (60, 60, 70), 2, cv2.LINE_AA)
        # Heavy blur to convey effect
        k = max(7, (size // 6) | 1)
        canvas = cv2.GaussianBlur(canvas, (k, k), 0)
        cv2.putText(canvas, "Blur", (6, size - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (240, 240, 240), 1, cv2.LINE_AA)
        return canvas


# ---------------------------------------------------------------------------
# AnimatedCatMask - drawn from landmarks; reacts to blendshapes
# ---------------------------------------------------------------------------

@dataclass
class AnimatedCatMask(Mask):
    name: str = "Cat"
    fur_color: tuple[int, int, int] = (185, 220, 250)         # cream BGR
    stripe_color: tuple[int, int, int] = (130, 170, 220)
    ear_inner_color: tuple[int, int, int] = (200, 150, 255)   # pink
    nose_color: tuple[int, int, int] = (160, 110, 235)
    mouth_color: tuple[int, int, int] = (60, 40, 80)
    eye_color: tuple[int, int, int] = (60, 200, 230)          # yellow-green
    pupil_color: tuple[int, int, int] = (10, 10, 10)
    whisker_color: tuple[int, int, int] = (90, 80, 80)
    expand_face: float = 1.06
    # Thumbnail uses a static asset PNG when available, otherwise draws a
    # simple icon. We don't render a live cat for the thumbnail; the cat.png
    # already in assets/masks/ is a good neutral preview.
    thumbnail_asset: str = "cat.png"

    def apply(self, frame_bgr: np.ndarray, face: "Face",
              enable_rotation: bool = True) -> None:
        if face.landmarks is None or len(face.landmarks) < max(FACE_OVAL_IDS) + 1:
            return
        pts = face.landmarks
        H, W = frame_bgr.shape[:2]

        right_eye = (pts[LM["right_eye_outer"]] + pts[LM["right_eye_inner"]]) / 2
        left_eye = (pts[LM["left_eye_outer"]] + pts[LM["left_eye_inner"]]) / 2
        eye_vec = left_eye - right_eye
        eye_dist = float(np.linalg.norm(eye_vec) + 1e-6)
        if enable_rotation:
            angle = math.degrees(math.atan2(eye_vec[1], eye_vec[0]))
        else:
            angle = 0.0
        right_v, up_v = _rotation_axes(angle)

        forehead = pts[LM["forehead"]]
        chin = pts[LM["chin"]]
        face_height = float(np.linalg.norm(chin - forehead)) + 1e-6

        # 1. Fill face fur using the face oval polygon (expanded slightly).
        face_oval = pts[list(FACE_OVAL_IDS)]
        centroid = face_oval.mean(axis=0)
        expanded = centroid + (face_oval - centroid) * self.expand_face
        cv2.fillPoly(frame_bgr, [expanded.astype(np.int32)],
                     self.fur_color, cv2.LINE_AA)

        # 2. Subtle tabby stripes on the forehead.
        eye_mid = (right_eye + left_eye) / 2
        for i, off in enumerate((0.18, 0.32, 0.46)):
            cx = eye_mid + up_v * (face_height * off)
            axes = (int(eye_dist * (0.6 - i * 0.1)),
                    max(3, int(eye_dist * 0.07)))
            cv2.ellipse(frame_bgr,
                        (int(cx[0]), int(cx[1])), axes,
                        angle, 200, 340,
                        self.stripe_color,
                        max(2, int(eye_dist * 0.04)),
                        cv2.LINE_AA)

        # 3. Two pointy ears above the forehead.
        ear_h = eye_dist * 1.3
        ear_w = eye_dist * 0.95
        ear_sep = eye_dist * 0.62
        for sign in (-1.0, +1.0):  # subject-right then subject-left
            base_center = forehead + right_v * (sign * ear_sep) + up_v * (eye_dist * 0.15)
            apex = base_center + up_v * ear_h
            corner_a = base_center + up_v * (eye_dist * 0.05) - right_v * (sign * ear_w * 0.55)
            corner_b = base_center + up_v * (eye_dist * 0.05) + right_v * (sign * ear_w * 0.45)
            tri = np.array([apex, corner_a, corner_b], dtype=np.int32)
            cv2.fillPoly(frame_bgr, [tri], self.fur_color, cv2.LINE_AA)
            cv2.polylines(frame_bgr, [tri], True,
                          (140, 175, 210), 2, cv2.LINE_AA)
            # Inner pink
            in_apex = base_center + up_v * (ear_h * 0.65)
            in_a = base_center - right_v * (sign * ear_w * 0.30)
            in_b = base_center + right_v * (sign * ear_w * 0.22)
            tri_in = np.array([in_apex, in_a, in_b], dtype=np.int32)
            cv2.fillPoly(frame_bgr, [tri_in], self.ear_inner_color, cv2.LINE_AA)

        # 4. Animated cat eyes at the user's eye centers.
        blink_right = float(face.blendshapes.get("eyeBlinkRight", 0.0))
        blink_left = float(face.blendshapes.get("eyeBlinkLeft", 0.0))
        eye_w = eye_dist * 0.42
        eye_h = eye_dist * 0.55
        self._draw_cat_eye(frame_bgr, right_eye, eye_w, eye_h, angle, blink_right)
        self._draw_cat_eye(frame_bgr, left_eye, eye_w, eye_h, angle, blink_left)

        # 5. Nose
        nose_anchor = (right_eye + left_eye) / 2 + (-up_v) * (eye_dist * 0.55)
        self._draw_cat_nose(frame_bgr, nose_anchor, eye_dist * 0.20, angle)

        # 6. Mouth (reacts to jaw_open).
        jaw_open = float(face.blendshapes.get("jawOpen", 0.0))
        mouth_user = (pts[LM["mouth_upper_inner"]] + pts[LM["mouth_lower_inner"]]) / 2
        # Anchor cat mouth slightly above user's mouth so the philtrum reads correctly
        mouth_anchor = mouth_user + up_v * (eye_dist * 0.05)
        self._draw_cat_mouth(frame_bgr, mouth_anchor, nose_anchor, eye_dist,
                              jaw_open, angle, up_v, right_v)

        # 7. Whiskers
        self._draw_whiskers(frame_bgr, nose_anchor, right_v, up_v, eye_dist)

    # -- detail renderers -------------------------------------------------

    def _draw_cat_eye(self, frame, center, base_w, base_h, angle, blink):
        cx, cy = int(center[0]), int(center[1])
        # Map blink (0=open, 1=closed) to a height factor.
        h_factor = max(0.0, 1.0 - blink * 1.35)

        if h_factor < 0.18:
            # Closed: draw a happy-cat arc
            r = max(4, int(base_w * 0.45))
            cv2.ellipse(frame, (cx, cy), (r, max(2, int(r * 0.5))),
                        angle, 200, 340, (50, 40, 50),
                        max(2, int(base_w * 0.08)),
                        cv2.LINE_AA)
            return

        eye_w = max(6, int(base_w))
        eye_h = max(4, int(base_h * h_factor))

        # Almond sclera
        cv2.ellipse(frame, (cx, cy), (eye_w // 2, eye_h // 2),
                    angle, 0, 360, self.eye_color, -1, cv2.LINE_AA)
        # Outline
        cv2.ellipse(frame, (cx, cy), (eye_w // 2, eye_h // 2),
                    angle, 0, 360, (60, 50, 50),
                    max(2, int(base_w * 0.06)), cv2.LINE_AA)
        # Vertical slit pupil (perpendicular to the eye axis).
        pupil_w = max(2, int(eye_w * 0.13))
        pupil_h = max(3, int(eye_h * 0.85))
        cv2.ellipse(frame, (cx, cy), (pupil_w, pupil_h),
                    angle, 0, 360, self.pupil_color, -1, cv2.LINE_AA)
        # Highlight
        hl_off = np.array([-math.sin(math.radians(angle)),
                            math.cos(math.radians(angle))],
                           dtype=np.float32) * (eye_h * 0.25)
        hl = (int(cx + hl_off[0]), int(cy - eye_h * 0.20 + hl_off[1] * 0.0))
        cv2.circle(frame, (cx, cy - max(2, eye_h // 5)),
                   max(2, int(base_w * 0.06)),
                   (255, 255, 255), -1, cv2.LINE_AA)

    def _draw_cat_nose(self, frame, pos, size, angle):
        cos_t = math.cos(math.radians(angle))
        sin_t = math.sin(math.radians(angle))
        right_d = np.array([cos_t, sin_t], dtype=np.float32)
        down = np.array([-sin_t, cos_t], dtype=np.float32)
        apex = pos + down * size
        top_l = pos + (-right_d) * size * 0.95 + (-down) * size * 0.40
        top_r = pos + right_d * size * 0.95 + (-down) * size * 0.40
        tri = np.array([apex, top_l, top_r], dtype=np.int32)
        cv2.fillPoly(frame, [tri], self.nose_color, cv2.LINE_AA)
        cv2.polylines(frame, [tri], True, (90, 50, 130), 2, cv2.LINE_AA)

    def _draw_cat_mouth(self, frame, mouth_anchor, nose_anchor,
                        eye_dist, jaw_open, angle, up_v, right_v):
        down_v = -up_v
        line_w = max(2, int(eye_dist * 0.025))

        # Philtrum: short line from below nose down to mouth top
        phil_top = nose_anchor + down_v * (eye_dist * 0.10)
        phil_bot = mouth_anchor
        cv2.line(frame, (int(phil_top[0]), int(phil_top[1])),
                 (int(phil_bot[0]), int(phil_bot[1])),
                 self.mouth_color, line_w, cv2.LINE_AA)

        # Smooth jaw_open into a mouth opening; small dead zone for noise.
        jaw = max(0.0, jaw_open - 0.05) / 0.95

        if jaw > 0.10:
            # Open mouth: dark oval with pink tongue
            opening_h = eye_dist * (0.16 + jaw * 0.45)
            opening_w = eye_dist * (0.34 + jaw * 0.10)
            center = phil_bot + down_v * (opening_h * 0.45)
            cv2.ellipse(frame, (int(center[0]), int(center[1])),
                        (int(opening_w / 2), int(opening_h / 2)),
                        angle, 0, 360, (60, 35, 75), -1, cv2.LINE_AA)
            cv2.ellipse(frame, (int(center[0]), int(center[1])),
                        (int(opening_w / 2), int(opening_h / 2)),
                        angle, 0, 360, self.mouth_color, line_w, cv2.LINE_AA)
            # Tongue
            tongue_c = center + down_v * (opening_h * 0.25)
            cv2.ellipse(frame, (int(tongue_c[0]), int(tongue_c[1])),
                        (int(opening_w * 0.26), int(opening_h * 0.30)),
                        angle, 0, 360, (130, 130, 240), -1, cv2.LINE_AA)
            # Top fang hints
            fang_l = phil_bot + right_v * (-eye_dist * 0.08) + down_v * (eye_dist * 0.04)
            fang_r = phil_bot + right_v * (eye_dist * 0.08) + down_v * (eye_dist * 0.04)
            for fang in (fang_l, fang_r):
                cv2.circle(frame, (int(fang[0]), int(fang[1])),
                           max(2, int(eye_dist * 0.025)),
                           (240, 240, 240), -1, cv2.LINE_AA)
        else:
            # Closed: omega/ω shape -- two small smile arcs side-by-side
            bump_r = eye_dist * 0.13
            l_c = phil_bot + (-right_v) * (bump_r)
            r_c = phil_bot + right_v * (bump_r)
            arc_axes = (int(bump_r), int(bump_r))
            cv2.ellipse(frame, (int(l_c[0]), int(l_c[1])), arc_axes,
                        angle, 0, 180, self.mouth_color, line_w, cv2.LINE_AA)
            cv2.ellipse(frame, (int(r_c[0]), int(r_c[1])), arc_axes,
                        angle, 0, 180, self.mouth_color, line_w, cv2.LINE_AA)

    def _draw_whiskers(self, frame, nose_pos, right_v, up_v, eye_dist):
        line_w = max(1, int(eye_dist * 0.020))
        base_offsets = (-0.10, 0.0, 0.10)   # vertical variation, relative to eye_dist
        for sign in (-1.0, +1.0):
            for dy in base_offsets:
                base = nose_pos + (-up_v) * (eye_dist * (0.05 + dy)) \
                                + right_v * (sign * eye_dist * 0.28)
                tip = nose_pos + (-up_v) * (eye_dist * (0.05 + dy * 1.5)) \
                                + right_v * (sign * eye_dist * 0.95)
                cv2.line(frame, (int(base[0]), int(base[1])),
                         (int(tip[0]), int(tip[1])),
                         self.whisker_color, line_w, cv2.LINE_AA)

    def make_thumbnail(self, size: int) -> np.ndarray:
        path = DEFAULT_ASSETS_DIR / self.thumbnail_asset
        if path.exists():
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if img is not None:
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
                elif img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
                return _thumb_from_bgra(img, size)
        return super().make_thumbnail(size)


# ---------------------------------------------------------------------------
# Default catalog
# ---------------------------------------------------------------------------

_IMAGE_MASK_SPECS = (
    {
        "name": "Santa",
        "file": "santa.png",
        "face_anchor": (0.154, 0.306, 0.692, 0.50),
        "scale": 1.10,
    },
    {
        "name": "Bunny",
        "file": "bunny.png",
        "face_anchor": (0.154, 0.368, 0.692, 0.474),
        "scale": 1.05,
    },
    {
        "name": "Party",
        "file": "party.png",
        "face_anchor": (0.154, 0.306, 0.692, 0.50),
        "scale": 1.05,
    },
)


def _load_bgra(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"mask image not found: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def load_default_masks(assets_dir: Path | str | None = None) -> list[Mask]:
    base = Path(assets_dir) if assets_dir else DEFAULT_ASSETS_DIR
    masks: list[Mask] = [AnimatedCatMask()]
    for spec in _IMAGE_MASK_SPECS:
        path = base / spec["file"]
        masks.append(ImageMask(
            name=spec["name"],
            image_bgra=_load_bgra(path),
            face_anchor=spec["face_anchor"],
            scale=spec.get("scale", 1.0),
        ))
    masks.append(BlurMask(
        name="Blur",
        radius_scale=(1.05, 1.20),
        kernel_ratio=0.22,
        feather=0.30,
        falloff=1.6,
        rotate_with_head=True,
        wash_strength=0.10,
    ))
    return masks
