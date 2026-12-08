"""Low-level image I/O helpers (Windows/unicode-path safe) and small array utilities."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np


def imread_gray(path) -> np.ndarray:
    """Read any supported image as a uint8 grayscale array. 16-bit images are rescaled to 8-bit."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[:, :, :3]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = img.astype(np.float64)
        lo, hi = float(img.min()), float(img.max())
        img = ((img - lo) / (hi - lo + 1e-12) * 255.0).round().astype(np.uint8)
    return img


def imread_mask(path, size_hw=None, allow_resize=True):
    """Read a mask as a boolean array. Returns (mask_bool, resized_flag)."""
    m = imread_gray(path)
    resized = False
    if size_hw is not None and m.shape != tuple(size_hw):
        if not allow_resize:
            raise ValueError(f"Mask {path} has shape {m.shape}, expected {tuple(size_hw)}")
        m = cv2.resize(m, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_NEAREST)
        resized = True
    return m > 127, resized


def imwrite(path, img: np.ndarray) -> None:
    """Write an image (png/jpg/tif by extension) - works with non-ASCII Windows paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"Could not encode {path}")
    buf.tofile(str(path))


def mask_to_uint8(mask: np.ndarray) -> np.ndarray:
    return (np.asarray(mask) > 0).astype(np.uint8) * 255


def array_sha1(arr: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(arr).tobytes()).hexdigest()


def overlay_masks(gray: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """RGB overlay: green = true positive, red = false negative (missed), blue = false positive."""
    base = np.stack([gray] * 3, axis=-1).astype(np.float32)
    gt, pred = gt.astype(bool), pred.astype(bool)
    colour = np.zeros_like(base)
    colour[gt & pred] = (0, 255, 0)
    colour[gt & ~pred] = (255, 0, 0)
    colour[~gt & pred] = (0, 90, 255)
    sel = (gt | pred)[..., None]
    out = np.where(sel, 0.55 * base + 0.45 * colour, base)
    return out.clip(0, 255).astype(np.uint8)
