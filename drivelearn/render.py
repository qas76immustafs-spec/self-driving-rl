"""Fast frame rendering with Pillow, for the README GIF and demo video."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .env import RAY_ANGLES, V_MAX

BG = (14, 17, 23)
ROAD = (44, 49, 60)
KERB = (230, 232, 238)
TEXT = (235, 237, 242)
MUTED = (140, 148, 163)
AGENT = (255, 184, 28)
BASELINE = (86, 156, 255)
FONT_DIR = "/usr/share/fonts/opentype/inter/"


def font(size: int, bold: bool = False):
    name = "Inter-Bold.otf" if bold else "Inter-Regular.otf"
    try:
        return ImageFont.truetype(FONT_DIR + name, size)
    except OSError:  # pragma: no cover
        return ImageFont.load_default()


class View:
    """Maps world coordinates into a box on the canvas, keeping aspect ratio."""

    def __init__(self, track, box, pad=14):
        x0, y0, x1, y1 = box
        pts = np.vstack([track.left, track.right])
        mn, mx = pts.min(0), pts.max(0)
        self.scale = min((x1 - x0 - 2 * pad) / (mx[0] - mn[0]), (y1 - y0 - 2 * pad) / (mx[1] - mn[1]))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        self.off = np.array([cx, cy]) - self.scale * np.array([(mn[0] + mx[0]) / 2, -(mn[1] + mx[1]) / 2])

    def __call__(self, p):
        p = np.asarray(p, dtype=float)
        return self.scale * np.stack([p[..., 0], -p[..., 1]], axis=-1) + self.off


def _area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def draw_track(d: ImageDraw.ImageDraw, track, view: View):
    outer, inner = (track.left, track.right) if _area(track.left) > _area(track.right) else (track.right, track.left)
    d.polygon([tuple(p) for p in view(outer)], fill=ROAD)
    d.polygon([tuple(p) for p in view(inner)], fill=BG)
    for wall in (outer, inner):
        pts = [tuple(p) for p in view(wall)]
        d.line(pts + [pts[0]], fill=KERB, width=2)
    # start / finish line
    a, b = view(track.left[0]), view(track.right[0])
    d.line([tuple(a), tuple(b)], fill=(255, 255, 255), width=4)


def _speed_colour(v, base):
    f = 0.35 + 0.65 * min(v / V_MAX, 1.0)
    return tuple(int(c * f) for c in base)


def draw_car(d, view, x, y, heading, colour, trail=None, rays=None, size=1.0):
    if trail is not None and len(trail) > 1:
        pts = view(np.asarray(trail)[:, :2])
        sp = np.asarray(trail)[:, 2]
        for i in range(1, len(pts)):
            d.line([tuple(pts[i - 1]), tuple(pts[i])], fill=_speed_colour(sp[i], colour), width=3)
    if rays is not None:
        for ang, dist in zip(RAY_ANGLES, rays):
            a = heading + ang
            end = view([x + dist * math.cos(a), y + dist * math.sin(a)])
            d.line([tuple(view([x, y])), tuple(end)], fill=(120, 255, 170), width=1)
            r = 3
            d.ellipse([end[0] - r, end[1] - r, end[0] + r, end[1] + r], fill=(120, 255, 170))
    L, W = 4.2 * size, 2.2 * size
    c, s = math.cos(heading), math.sin(heading)
    corners = [(L, W), (L, -W), (-L, -W), (-L, W)]
    pts = [tuple(view([x + cx * c - cy * s, y + cx * s + cy * c])) for cx, cy in corners]
    d.polygon(pts, fill=colour, outline=(255, 255, 255))


def text(d, xy, s, size=24, bold=False, fill=TEXT, anchor="la"):
    d.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)


def new_canvas(w, h):
    img = Image.new("RGB", (w, h), BG)
    return img, ImageDraw.Draw(img)
