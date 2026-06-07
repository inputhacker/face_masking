"""Real-time face masking from a webcam.

Usage:
    .venv/bin/python camera_app.py [--camera 0] [--width 1280] [--height 720]

Mouse:
    Click a thumbnail in the bottom strip to switch masks.

Keys while running:
    1..9  Select mask by index
    n     Next mask
    p     Previous mask
    m     Toggle mirror (selfie view)
    r     Toggle rotation tracking
    h     Toggle on-screen help
    q / Esc  Quit
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from face_masking import FaceDetector, load_default_masks
from face_masking.masks import Mask

PANEL_HEIGHT = 132
THUMB_PAD = 12
LABEL_HEIGHT = 22
PANEL_BG = (30, 32, 38)
PANEL_BORDER = (70, 72, 80)
SELECTED_COLOR = (80, 200, 255)
UNSELECTED_COLOR = (110, 110, 120)


class MaskPanel:
    """Bottom-of-window thumbnail strip with click-to-select."""

    def __init__(self, masks: list[Mask], panel_height: int = PANEL_HEIGHT):
        self.masks = masks
        self.panel_height = panel_height
        self._thumbs: list[np.ndarray] = []
        self._rects: list[tuple[int, int, int, int]] = []
        self._thumb_size = 0

    def layout(self, canvas_w: int, video_h: int) -> None:
        n = len(self.masks)
        thumb_h = self.panel_height - LABEL_HEIGHT - 2 * THUMB_PAD
        thumb_w = thumb_h  # square
        # If too many masks to fit, shrink.
        max_total_w = canvas_w - THUMB_PAD
        per_cell = thumb_w + THUMB_PAD
        if per_cell * n + THUMB_PAD > max_total_w:
            thumb_w = max(40, (max_total_w - (n + 1) * THUMB_PAD) // n)
            thumb_h = thumb_w
        total_strip_w = n * thumb_w + (n + 1) * THUMB_PAD
        x_start = (canvas_w - total_strip_w) // 2 + THUMB_PAD
        y_start = video_h + THUMB_PAD
        self._rects = [
            (x_start + i * (thumb_w + THUMB_PAD), y_start,
             x_start + i * (thumb_w + THUMB_PAD) + thumb_w, y_start + thumb_h)
            for i in range(n)
        ]
        self._thumb_size = thumb_w
        # Refresh thumbnail cache at the new size.
        self._thumbs = [m.make_thumbnail(thumb_w) for m in self.masks]

    def draw(self, canvas: np.ndarray, current_idx: int, video_h: int) -> None:
        H, W = canvas.shape[:2]
        cv2.rectangle(canvas, (0, video_h), (W, H), PANEL_BG, -1)
        cv2.line(canvas, (0, video_h), (W, video_h), PANEL_BORDER, 1)
        for i, (x0, y0, x1, y1) in enumerate(self._rects):
            thumb = self._thumbs[i]
            canvas[y0:y1, x0:x1] = thumb
            selected = (i == current_idx)
            color = SELECTED_COLOR if selected else UNSELECTED_COLOR
            thickness = 3 if selected else 1
            cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x1, y1),
                          color, thickness, cv2.LINE_AA)
            # Number badge top-left
            badge_text = str(i + 1)
            (tw, th), _ = cv2.getTextSize(badge_text,
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(canvas, (x0, y0),
                          (x0 + tw + 8, y0 + th + 8),
                          (0, 0, 0), -1)
            cv2.putText(canvas, badge_text, (x0 + 4, y0 + th + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (240, 240, 240), 1, cv2.LINE_AA)
            # Label below
            label = self.masks[i].name
            (lw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            lx = x0 + (x1 - x0 - lw) // 2
            ly = y1 + LABEL_HEIGHT - 6
            label_color = SELECTED_COLOR if selected else (220, 220, 220)
            cv2.putText(canvas, label, (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        label_color, 1, cv2.LINE_AA)

    def hit_test(self, x: int, y: int) -> int | None:
        for i, (x0, y0, x1, y1) in enumerate(self._rects):
            # Generous click area: include the label below.
            if x0 <= x < x1 and y0 <= y < y1 + LABEL_HEIGHT:
                return i
        return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time face masking (webcam)")
    p.add_argument("--camera", type=int, default=0,
                   help="Camera index for cv2.VideoCapture (default 0)")
    p.add_argument("--width", type=int, default=1280,
                   help="Requested capture width")
    p.add_argument("--height", type=int, default=720,
                   help="Requested capture height")
    p.add_argument("--no-mirror", action="store_true",
                   help="Disable mirror (selfie) view")
    p.add_argument("--confidence", type=float, default=0.5,
                   help="Min detection confidence")
    p.add_argument("--max-faces", type=int, default=2,
                   help="Maximum number of faces to detect")
    return p.parse_args()


def draw_hud(canvas: np.ndarray, video_h: int, mask_name: str,
             fps: float, mirrored: bool, rotation: bool,
             show_help: bool, n_faces: int) -> None:
    W = canvas.shape[1]
    overlay = canvas[:60].copy()
    cv2.rectangle(overlay, (0, 0), (W, 60), (20, 20, 25), -1)
    cv2.addWeighted(overlay, 0.55, canvas[:60], 0.45, 0, canvas[:60])

    status = (
        f"Mask: {mask_name}   FPS: {fps:5.1f}   Faces: {n_faces}   "
        f"Mirror: {'on' if mirrored else 'off'}   "
        f"Rotation: {'on' if rotation else 'off'}"
    )
    cv2.putText(canvas, status, (16, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Click a thumbnail below, or press 1-9 / n / p / h / q",
                (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (180, 220, 255), 1, cv2.LINE_AA)

    if show_help:
        lines = [
            "Keys:",
            "  1..9  pick mask        n / p  next / prev",
            "  m     toggle mirror    r      toggle rotation",
            "  h     toggle help      q/Esc  quit",
            "Mouse: click a thumbnail in the bottom strip",
        ]
        box_w = 470
        box_h = 22 * len(lines) + 16
        x0 = W - box_w - 16
        y0 = 70
        ov = canvas.copy()
        cv2.rectangle(ov, (x0, y0), (x0 + box_w, y0 + box_h),
                      (20, 20, 25), -1)
        cv2.addWeighted(ov, 0.6, canvas, 0.4, 0, canvas)
        for i, line in enumerate(lines):
            cv2.putText(canvas, line, (x0 + 14, y0 + 24 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (230, 230, 230), 1, cv2.LINE_AA)


def main() -> int:
    args = parse_args()

    masks = load_default_masks()
    if not masks:
        print("No masks found. Did you run generate_masks.py?", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}.", file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ok, frame = cap.read()
    if not ok or frame is None:
        print("Failed to read first frame.", file=sys.stderr)
        return 1
    video_h, video_w = frame.shape[:2]
    print(f"Camera opened: {video_w}x{video_h}", flush=True)

    canvas_h = video_h + PANEL_HEIGHT
    canvas_w = video_w
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    panel = MaskPanel(masks, panel_height=PANEL_HEIGHT)
    panel.layout(canvas_w, video_h)

    mirror = not args.no_mirror
    rotation = True
    show_help = True

    state = {"mask_idx": 0}

    window = "Face Masking (click thumbnails - q to quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, canvas_w, canvas_h)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            idx = panel.hit_test(x, y)
            if idx is not None and idx != state["mask_idx"]:
                state["mask_idx"] = idx
                print(f"Mask -> {masks[idx].name}", flush=True)

    cv2.setMouseCallback(window, on_mouse)

    fps_ema = 0.0
    last_t = time.perf_counter()

    with FaceDetector(min_detection_confidence=args.confidence,
                      max_faces=args.max_faces) as detector:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Failed to read frame; exiting.", file=sys.stderr)
                break
            if mirror:
                frame = cv2.flip(frame, 1)

            faces = detector.detect(frame)
            mask = masks[state["mask_idx"]]
            for face in faces:
                mask.apply(frame, face, enable_rotation=rotation)

            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            if dt > 0:
                inst = 1.0 / dt
                fps_ema = inst if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * inst

            # Compose final canvas: video on top, thumbnail strip below.
            canvas[:video_h, :video_w] = frame
            panel.draw(canvas, state["mask_idx"], video_h)
            draw_hud(canvas, video_h, mask.name, fps_ema, mirror, rotation,
                     show_help, len(faces))
            cv2.imshow(window, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("n"):
                state["mask_idx"] = (state["mask_idx"] + 1) % len(masks)
            elif key == ord("p"):
                state["mask_idx"] = (state["mask_idx"] - 1) % len(masks)
            elif key == ord("m"):
                mirror = not mirror
            elif key == ord("r"):
                rotation = not rotation
            elif key == ord("h"):
                show_help = not show_help
            elif ord("1") <= key <= ord("9"):
                idx = key - ord("1")
                if idx < len(masks):
                    state["mask_idx"] = idx

            try:
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
