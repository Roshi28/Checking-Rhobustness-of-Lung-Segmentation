"""Procedural foreign-body shapes (binary patches). Sizes are given in pixels by the caller
(the generator derives them from lung dimensions, never from fixed pixel sizes)."""
from __future__ import annotations

import cv2
import numpy as np


def _crop(canvas: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(canvas)
    return canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(bool)


def make_shape_mask(shape: str, scale_px: float, angle_deg: float, rng: np.random.Generator) -> np.ndarray:
    """Return a tight boolean patch. `scale_px` is the reference length; `angle_deg` rotates the object
    (0 = horizontal, 90 = vertical, 45 = diagonal; a circle is rotation invariant)."""
    scale_px = max(float(scale_px), 3.0)
    S = int(np.ceil(scale_px * 3.2)) | 1
    c = (S // 2, S // 2)
    canvas = np.zeros((S, S), np.uint8)
    if shape == "circle":
        cv2.circle(canvas, c, max(1, int(round(scale_px / 2))), 1, -1)
    elif shape == "ellipse":
        axes = (max(2, int(round(scale_px * 0.6))), max(1, int(round(scale_px * 0.35))))
        cv2.ellipse(canvas, c, axes, angle_deg, 0, 360, 1, -1)
    elif shape == "rectangle":
        box = cv2.boxPoints(((c[0], c[1]), (scale_px, scale_px * 0.6), angle_deg))
        cv2.fillPoly(canvas, [np.round(box).astype(np.int32)], 1)
    elif shape == "polygon":
        n = int(rng.integers(6, 10))
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        rad = rng.uniform(0.55, 1.0, n) * scale_px / 2
        pts = np.stack([rad * np.cos(ang) * 1.4, rad * np.sin(ang) * 0.8], 1)
        t = np.deg2rad(angle_deg)
        rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        pts = pts @ rot.T + np.array(c)
        cv2.fillPoly(canvas, [np.round(pts).astype(np.int32)], 1)
    elif shape == "elongated":
        box = cv2.boxPoints(((c[0], c[1]), (scale_px * 2.2, max(2.0, scale_px * 0.28)), angle_deg))
        cv2.fillPoly(canvas, [np.round(box).astype(np.int32)], 1)
    else:
        raise ValueError(f"Unknown shape '{shape}'")
    if canvas.sum() == 0:
        canvas[c[1], c[0]] = 1
    return _crop(canvas)
