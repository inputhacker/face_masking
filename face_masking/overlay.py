"""Thin dispatcher: ``render_mask_on_frame`` defers to ``Mask.apply``.

Kept as a stable convenience for callers that prefer a function-style API
(camera_app, future video file processor).
"""

from __future__ import annotations

import numpy as np

from .detector import Face
from .masks import Mask


def render_mask_on_frame(
    frame_bgr: np.ndarray,
    face: Face,
    mask: Mask,
    enable_rotation: bool = True,
) -> None:
    mask.apply(frame_bgr, face, enable_rotation=enable_rotation)
