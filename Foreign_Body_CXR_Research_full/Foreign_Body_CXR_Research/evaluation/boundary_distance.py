"""Experiment C - distance of a foreign body from the EXTERNAL lung boundary.

Method: internal holes of the lung mask are filled (they are not the external boundary), then the Euclidean
distance transform of the filled mask gives, for every lung pixel, the distance (px) to the nearest
NON-lung pixel centre, i.e. to the external contour. min distance = minimum over foreign-body pixels;
centroid distance = value at the foreign-body centroid. Normalised distances divide by the INSCRIBED RADIUS
(largest distance value) of the lung that contains the object, so 0 = on the boundary, 1 = deepest point.
Pixel spacing is unknown -> only pixels and normalised units are reported (no millimetres).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

import config


def categorize(norm_dist: float, thresholds=None) -> str:
    t = thresholds or config.DISTANCE_CATEGORY_THRESHOLDS
    if norm_dist is None or not np.isfinite(norm_dist):
        return "unknown"
    return "peripheral" if norm_dist <= t[0] else ("intermediate" if norm_dist <= t[1] else "central")


def measure_boundary_distance(lung_mask: np.ndarray, fb_mask: np.ndarray, thresholds=None) -> dict:
    lung = ndi.binary_fill_holes(np.asarray(lung_mask) > 0)
    fb = np.asarray(fb_mask) > 0
    if not fb.any():
        raise ValueError("Empty foreign-body mask")
    edt, (iy, ix) = ndi.distance_transform_edt(lung, return_indices=True)
    vals = np.where(fb, edt, np.inf)
    k = np.unravel_index(np.argmin(vals), vals.shape)          # fb pixel closest to the boundary
    min_d = float(edt[k])
    ys, xs = np.nonzero(fb)
    cy, cx = float(ys.mean()), float(xs.mean())
    cyi, cxi = int(round(cy)), int(round(cx))
    # distance at the centroid (exact, from the centroid position, not rounded pixel value)
    by, bx = iy[cyi, cxi], ix[cyi, cxi]
    centroid_d = float(np.hypot(cy - by, cx - bx)) if lung[cyi, cxi] else 0.0
    # component of the lung containing the object -> inscribed radius
    lab, _ = ndi.label(lung, structure=np.ones((3, 3), int))
    comp = lab[k] if lab[k] > 0 else lab[cyi, cxi]
    r_in = float(edt[lab == comp].max()) if comp > 0 else float("nan")
    rows = np.nonzero((lab == comp).any(axis=1))[0] if comp > 0 else np.array([0, 1])
    lung_h = float(rows.max() - rows.min() + 1)
    norm_min = min_d / r_in if r_in > 0 else float("nan")
    norm_cen = centroid_d / r_in if r_in > 0 else float("nan")
    basis = norm_cen if config.DISTANCE_CATEGORY_BASIS == "centroid" else norm_min
    return {
        "min_dist_px": min_d,
        "centroid_dist_px": centroid_d,
        "lung_inscribed_radius_px": r_in,
        "norm_min_dist": norm_min,
        "norm_centroid_dist": norm_cen,
        "centroid_dist_over_lung_height": centroid_d / lung_h,
        "distance_category": categorize(basis, thresholds),
        "min_dist_fb_x": int(k[1]), "min_dist_fb_y": int(k[0]),
        "nearest_boundary_x": int(ix[k]), "nearest_boundary_y": int(iy[k]),
        "centroid_nearest_boundary_x": int(bx), "centroid_nearest_boundary_y": int(by),
        "pixel_spacing_mm": config.PIXEL_SPACING_MM,
    }
