"""Generate cute mask PNG assets (cat, santa+sunglasses, bunny, party).

Each mask is drawn on a transparent RGBA canvas. The face's bounding box
is meant to be aligned to a specific anchor rectangle inside the canvas
(see face_masking/masks.py for the anchor values).
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

ASSETS_DIR = Path(__file__).parent / "assets" / "masks"


def _new_canvas(size: tuple[int, int]) -> Image.Image:
    return Image.new("RGBA", size, (0, 0, 0, 0))


def _draw_ellipse_outline(draw: ImageDraw.ImageDraw, bbox, fill, outline, width):
    draw.ellipse(bbox, fill=fill, outline=outline, width=width)


def make_cat() -> Image.Image:
    W, H = 512, 600
    img = _new_canvas((W, H))
    d = ImageDraw.Draw(img)

    face_top = 180
    face_h = 360
    face_w = 360
    face_left = (W - face_w) // 2
    cx = W // 2
    cy = face_top + face_h // 2

    # Cat ears (triangles)
    ear_outer = (255, 183, 197, 255)
    ear_inner = (255, 120, 150, 255)
    # left ear
    left_ear = [(face_left + 20, face_top + 80),
                (face_left + 80, face_top - 100),
                (face_left + 160, face_top + 40)]
    d.polygon(left_ear, fill=ear_outer)
    left_ear_in = [(face_left + 55, face_top + 50),
                   (face_left + 85, face_top - 50),
                   (face_left + 130, face_top + 30)]
    d.polygon(left_ear_in, fill=ear_inner)
    # right ear (mirror)
    right_ear = [(face_left + face_w - 20, face_top + 80),
                 (face_left + face_w - 80, face_top - 100),
                 (face_left + face_w - 160, face_top + 40)]
    d.polygon(right_ear, fill=ear_outer)
    right_ear_in = [(face_left + face_w - 55, face_top + 50),
                    (face_left + face_w - 85, face_top - 50),
                    (face_left + face_w - 130, face_top + 30)]
    d.polygon(right_ear_in, fill=ear_inner)

    # Furry face base (soft yellow/orange tabby), translucent so original face shows
    base_color = (255, 220, 170, 180)
    d.ellipse((face_left, face_top, face_left + face_w, face_top + face_h),
              fill=base_color)

    # Stripes on forehead (tabby pattern)
    stripe = (210, 140, 80, 200)
    for off in (-60, -20, 20):
        d.arc((cx - 90, face_top + 30 + off, cx + 90, face_top + 110 + off),
              start=200, end=340, fill=stripe, width=8)

    # Cheeks - rounded cheek puffs (white fluff)
    fluff = (255, 255, 255, 220)
    d.ellipse((face_left + 20, cy + 40, face_left + 180, cy + 200), fill=fluff)
    d.ellipse((face_left + face_w - 180, cy + 40, face_left + face_w - 20, cy + 200),
              fill=fluff)

    # Nose (pink triangle)
    nose_y = cy + 30
    nose = [(cx - 22, nose_y), (cx + 22, nose_y), (cx, nose_y + 26)]
    d.polygon(nose, fill=(255, 105, 130, 255))
    # Mouth (Y shape under nose)
    d.line([(cx, nose_y + 26), (cx, nose_y + 50)], fill=(70, 40, 50, 255), width=4)
    d.arc((cx - 35, nose_y + 35, cx, nose_y + 75), start=0, end=90,
          fill=(70, 40, 50, 255), width=4)
    d.arc((cx, nose_y + 35, cx + 35, nose_y + 75), start=90, end=180,
          fill=(70, 40, 50, 255), width=4)

    # Whiskers
    whisker = (90, 60, 70, 220)
    for dy in (-10, 10, 30):
        d.line([(cx - 30, nose_y + 10 + dy), (face_left - 10, nose_y + dy)],
               fill=whisker, width=3)
        d.line([(cx + 30, nose_y + 10 + dy), (face_left + face_w + 10, nose_y + dy)],
               fill=whisker, width=3)

    return img


def make_santa() -> Image.Image:
    W, H = 520, 720
    img = _new_canvas((W, H))
    d = ImageDraw.Draw(img)

    face_top = 220
    face_h = 360
    face_w = 360
    face_left = (W - face_w) // 2
    cx = W // 2

    # Santa hat (red triangle drooping to the right) with white trim and pom
    red = (200, 30, 35, 255)
    white = (250, 250, 250, 255)
    # main triangle body
    hat = [(face_left - 10, face_top + 10),
           (face_left + face_w + 10, face_top + 10),
           (face_left + face_w + 60, face_top - 230),
           (face_left + face_w - 80, face_top - 60)]
    d.polygon(hat, fill=red)
    # White trim (band) at the brim
    d.rectangle((face_left - 20, face_top - 20, face_left + face_w + 20, face_top + 30),
                fill=white)
    # Pom-pom on top
    d.ellipse((face_left + face_w + 10, face_top - 290,
               face_left + face_w + 110, face_top - 190), fill=white)

    # Big white fluffy beard (covers chin and below)
    beard_top = face_top + int(face_h * 0.45)
    beard_left = face_left - 30
    beard_right = face_left + face_w + 30
    beard_bottom = face_top + face_h + 100
    # Beard main shape (ellipse + extension)
    d.ellipse((beard_left, beard_top, beard_right, beard_bottom), fill=white)
    # Mustache (two curls above beard)
    mus_y = beard_top - 10
    d.ellipse((cx - 130, mus_y - 30, cx - 10, mus_y + 30), fill=white)
    d.ellipse((cx + 10, mus_y - 30, cx + 130, mus_y + 30), fill=white)
    # Subtle curls on beard (light gray arcs)
    curl = (215, 215, 215, 255)
    for i in range(6):
        ax = beard_left + 30 + i * 50
        d.arc((ax, beard_top + 40, ax + 70, beard_top + 100),
              start=0, end=180, fill=curl, width=4)
    for i in range(5):
        ax = beard_left + 50 + i * 60
        d.arc((ax, beard_top + 130, ax + 70, beard_top + 190),
              start=0, end=180, fill=curl, width=4)

    # Sunglasses across eyes
    eye_y = face_top + int(face_h * 0.32)
    lens_w = 110
    lens_h = 80
    gap = 30
    left_lens = (cx - lens_w - gap // 2, eye_y - lens_h // 2,
                 cx - gap // 2, eye_y + lens_h // 2)
    right_lens = (cx + gap // 2, eye_y - lens_h // 2,
                  cx + lens_w + gap // 2, eye_y + lens_h // 2)
    black = (15, 15, 20, 240)
    d.rounded_rectangle(left_lens, radius=28, fill=black,
                        outline=(40, 40, 50, 255), width=4)
    d.rounded_rectangle(right_lens, radius=28, fill=black,
                        outline=(40, 40, 50, 255), width=4)
    # Bridge
    d.line([(cx - gap // 2, eye_y), (cx + gap // 2, eye_y)],
           fill=(40, 40, 50, 255), width=6)
    # Lens highlights
    hl = (255, 255, 255, 110)
    d.ellipse((left_lens[0] + 15, left_lens[1] + 10,
               left_lens[0] + 55, left_lens[1] + 35), fill=hl)
    d.ellipse((right_lens[0] + 15, right_lens[1] + 10,
               right_lens[0] + 55, right_lens[1] + 35), fill=hl)

    return img


def make_bunny() -> Image.Image:
    W, H = 520, 760
    img = _new_canvas((W, H))
    d = ImageDraw.Draw(img)

    face_top = 280
    face_h = 360
    face_w = 360
    face_left = (W - face_w) // 2
    cx = W // 2
    cy = face_top + face_h // 2

    # Long bunny ears
    white = (252, 252, 252, 255)
    pink = (255, 175, 195, 255)
    # left ear
    left_ear = [(face_left + 70, face_top + 60),
                (face_left + 30, face_top - 230),
                (face_left + 130, face_top - 240),
                (face_left + 160, face_top + 30)]
    d.polygon(left_ear, fill=white)
    li = [(face_left + 78, face_top + 30),
          (face_left + 60, face_top - 180),
          (face_left + 115, face_top - 190),
          (face_left + 140, face_top + 10)]
    d.polygon(li, fill=pink)
    # right ear
    right_ear = [(face_left + face_w - 70, face_top + 60),
                 (face_left + face_w - 30, face_top - 230),
                 (face_left + face_w - 130, face_top - 240),
                 (face_left + face_w - 160, face_top + 30)]
    d.polygon(right_ear, fill=white)
    ri = [(face_left + face_w - 78, face_top + 30),
          (face_left + face_w - 60, face_top - 180),
          (face_left + face_w - 115, face_top - 190),
          (face_left + face_w - 140, face_top + 10)]
    d.polygon(ri, fill=pink)

    # Cheeks (rosy)
    rose = (255, 170, 180, 180)
    d.ellipse((face_left + 30, cy + 40, face_left + 140, cy + 130), fill=rose)
    d.ellipse((face_left + face_w - 140, cy + 40,
               face_left + face_w - 30, cy + 130), fill=rose)

    # Bunny nose (pink heart-ish)
    nose_y = cy + 20
    nose = [(cx - 22, nose_y), (cx + 22, nose_y), (cx, nose_y + 24)]
    d.polygon(nose, fill=(255, 110, 140, 255))

    # Mouth (small)
    d.line([(cx, nose_y + 24), (cx, nose_y + 50)], fill=(90, 50, 60, 255), width=4)
    d.arc((cx - 28, nose_y + 30, cx, nose_y + 65), start=0, end=90,
          fill=(90, 50, 60, 255), width=4)
    d.arc((cx, nose_y + 30, cx + 28, nose_y + 65), start=90, end=180,
          fill=(90, 50, 60, 255), width=4)

    # Two front teeth
    tooth = (255, 252, 240, 255)
    d.rectangle((cx - 14, nose_y + 50, cx - 2, nose_y + 80), fill=tooth,
                outline=(180, 170, 160, 255), width=2)
    d.rectangle((cx + 2, nose_y + 50, cx + 14, nose_y + 80), fill=tooth,
                outline=(180, 170, 160, 255), width=2)

    # Whiskers
    whisker = (120, 90, 100, 220)
    for dy in (-5, 10, 25):
        d.line([(cx - 30, nose_y + 5 + dy), (face_left + 20, nose_y - 5 + dy)],
               fill=whisker, width=3)
        d.line([(cx + 30, nose_y + 5 + dy),
                (face_left + face_w - 20, nose_y - 5 + dy)],
               fill=whisker, width=3)

    return img


def make_party() -> Image.Image:
    """Party look: party hat + heart sunglasses + rosy cheeks."""
    W, H = 520, 720
    img = _new_canvas((W, H))
    d = ImageDraw.Draw(img)

    face_top = 220
    face_h = 360
    face_w = 360
    face_left = (W - face_w) // 2
    cx = W // 2

    # Party hat (cone) above forehead
    hat_top = (cx + 30, face_top - 230)
    hat_base_left = (face_left + 60, face_top + 30)
    hat_base_right = (face_left + face_w - 60, face_top + 30)
    d.polygon([hat_top, hat_base_left, hat_base_right], fill=(70, 200, 230, 255))
    # Stripes / dots on hat
    dot_color = (255, 220, 50, 255)
    for (px, py) in [(cx - 60, face_top - 60), (cx + 30, face_top - 120),
                     (cx - 20, face_top - 20), (cx + 70, face_top - 30),
                     (cx, face_top - 180)]:
        d.ellipse((px - 10, py - 10, px + 10, py + 10), fill=dot_color)
    # Pom-poms on top
    d.ellipse((hat_top[0] - 25, hat_top[1] - 35,
               hat_top[0] + 25, hat_top[1] + 15), fill=(255, 90, 140, 255))
    d.ellipse((hat_top[0] - 10, hat_top[1] - 60,
               hat_top[0] + 30, hat_top[1] - 20), fill=(255, 180, 60, 255))

    # Rosy cheeks
    rose = (255, 130, 150, 170)
    cheek_y = face_top + int(face_h * 0.55)
    d.ellipse((face_left + 30, cheek_y, face_left + 140, cheek_y + 90), fill=rose)
    d.ellipse((face_left + face_w - 140, cheek_y,
               face_left + face_w - 30, cheek_y + 90), fill=rose)

    # Heart sunglasses across eyes
    eye_y = face_top + int(face_h * 0.32)
    heart_color = (235, 30, 80, 235)
    rim_color = (180, 0, 60, 255)

    def heart(cx_, cy_, w):
        """Draw a heart lens centered at (cx_, cy_) with bounding width w."""
        h = int(w * 0.9)
        left_top = (cx_ - w // 2, cy_ - h // 2)
        right_top = (cx_ + w // 2, cy_ - h // 2)
        # two top bumps
        d.ellipse((left_top[0], left_top[1],
                   left_top[0] + w // 2 + 6, left_top[1] + h // 2 + 6),
                  fill=heart_color, outline=rim_color, width=4)
        d.ellipse((cx_ - 3, right_top[1],
                   right_top[0] + 3, right_top[1] + h // 2 + 6),
                  fill=heart_color, outline=rim_color, width=4)
        # bottom triangle
        d.polygon([(cx_ - w // 2 + 4, cy_ - 4),
                   (cx_ + w // 2 - 4, cy_ - 4),
                   (cx_, cy_ + h // 2 + 6)], fill=heart_color)
        # rim outline on bottom triangle
        d.line([(cx_ - w // 2 + 4, cy_ - 4), (cx_, cy_ + h // 2 + 6)],
               fill=rim_color, width=4)
        d.line([(cx_ + w // 2 - 4, cy_ - 4), (cx_, cy_ + h // 2 + 6)],
               fill=rim_color, width=4)
        # highlight
        d.ellipse((cx_ - w // 2 + 12, cy_ - h // 2 + 6,
                   cx_ - w // 2 + 38, cy_ - h // 2 + 22),
                  fill=(255, 255, 255, 160))

    heart(cx - 90, eye_y, 110)
    heart(cx + 90, eye_y, 110)
    # Bridge
    d.line([(cx - 35, eye_y), (cx + 35, eye_y)], fill=rim_color, width=6)

    return img


def main():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    masks = {
        "cat.png": make_cat(),
        "santa.png": make_santa(),
        "bunny.png": make_bunny(),
        "party.png": make_party(),
    }
    for name, im in masks.items():
        out = ASSETS_DIR / name
        im.save(out)
        print(f"wrote {out} ({im.size[0]}x{im.size[1]})")


if __name__ == "__main__":
    main()
