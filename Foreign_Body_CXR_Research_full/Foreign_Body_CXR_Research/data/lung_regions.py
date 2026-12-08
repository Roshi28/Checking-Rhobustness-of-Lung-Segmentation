"""Anatomical region logic: separate left/right lungs and split each into upper/lower.

CONVENTION (documented, configurable, and verified visually by the laterality panels):
* Standard radiograph display -> patient's RIGHT lung is on the IMAGE LEFT (config.PATIENT_RIGHT_ON_IMAGE_LEFT).
  In your sample CXRs the printed 'R' marker sits on the image-left side, which agrees with this.
* Lungs are separated with connected components (8-connectivity). If the two lungs touch (one component),
  the mask is split at the column of minimum vertical thickness in the middle of its bounding box.
* Each lung is split into upper / lower halves at the vertical middle of ITS OWN bounding box.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

import config

QUADRANT_TO_INDEX = {q: i for i, q in enumerate(config.QUADRANTS)}


def _components(mask: np.ndarray):
    lab, n = ndi.label(mask, structure=np.ones((3, 3), int))
    if n == 0:
        raise ValueError("Lung mask is empty.")
    areas = ndi.sum(mask, lab, index=range(1, n + 1))
    keep = [i + 1 for i, a in enumerate(areas) if a >= config.MIN_LUNG_COMPONENT_FRACTION * areas.sum()]
    keep = sorted(keep, key=lambda i: -areas[i - 1])[:2]
    return lab, keep


def split_lungs(lung_mask: np.ndarray) -> dict:
    """Return {'left': bool mask, 'right': bool mask, 'merged': bool} using the configured laterality convention."""
    mask = np.asarray(lung_mask) > 0
    lab, keep = _components(mask)
    merged = False
    if len(keep) >= 2:
        comps = [lab == k for k in keep]
        comps.sort(key=lambda c: np.nonzero(c)[1].mean())      # by centroid x: image-left first
        img_left, img_right = comps[0], comps[1]
    else:
        merged = True
        m = lab == keep[0]
        cols = np.nonzero(m.any(axis=0))[0]
        c0, c1 = cols.min(), cols.max()
        lo, hi = int(c0 + 0.35 * (c1 - c0)), int(c0 + 0.65 * (c1 - c0))
        thickness = m[:, lo:hi + 1].sum(axis=0)
        cut = lo + int(np.argmin(thickness))
        img_left, img_right = m.copy(), m.copy()
        img_left[:, cut:] = False
        img_right[:, :cut] = False
    if config.PATIENT_RIGHT_ON_IMAGE_LEFT:
        right, left = img_left, img_right
    else:
        left, right = img_left, img_right
    return {"left": left, "right": right, "merged": merged}


def quadrant_label_map(lung_mask: np.ndarray) -> np.ndarray:
    """int8 map: 0 = background, 1..4 = index+1 of config.QUADRANTS."""
    lungs = split_lungs(lung_mask)
    out = np.zeros(lung_mask.shape, np.int8)
    for side in ("left", "right"):
        m = lungs[side]
        rows = np.nonzero(m.any(axis=1))[0]
        mid = (rows.min() + rows.max() + 1) / 2.0
        yy = np.arange(m.shape[0])[:, None]
        upper = m & (yy < mid)
        lower = m & (yy >= mid)
        out[upper] = QUADRANT_TO_INDEX[f"{side}_upper"] + 1
        out[lower] = QUADRANT_TO_INDEX[f"{side}_lower"] + 1
    return out


def quadrant_masks(lung_mask: np.ndarray) -> dict:
    lm = quadrant_label_map(lung_mask)
    return {q: lm == (i + 1) for q, i in QUADRANT_TO_INDEX.items()}


def lung_bbox_height(lung_mask: np.ndarray, quadrant: str) -> int:
    """Bounding-box height (px) of the lung that contains the quadrant (used for relative object size)."""
    side = quadrant.split("_")[0]
    m = split_lungs(lung_mask)[side]
    rows = np.nonzero(m.any(axis=1))[0]
    return int(rows.max() - rows.min() + 1)


def quadrant_of_point(label_map: np.ndarray, y: float, x: float) -> str | None:
    """Quadrant name containing (y, x); if the point is not on lung tissue, the nearest lung pixel decides."""
    yi = int(np.clip(round(y), 0, label_map.shape[0] - 1))
    xi = int(np.clip(round(x), 0, label_map.shape[1] - 1))
    v = int(label_map[yi, xi])
    if v == 0:
        if not (label_map > 0).any():
            return None
        _, (iy, ix) = ndi.distance_transform_edt(label_map == 0, return_indices=True)
        v = int(label_map[iy[yi, xi], ix[yi, xi]])
    return config.QUADRANTS[v - 1]
