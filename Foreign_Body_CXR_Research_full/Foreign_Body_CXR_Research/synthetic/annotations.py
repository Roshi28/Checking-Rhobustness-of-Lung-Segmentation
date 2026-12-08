"""Per-insertion annotations (bounding box, centroid, area ...) and the metadata schema."""
from __future__ import annotations

import numpy as np

METADATA_COLUMNS = [
    "synthetic_id", "original_id", "split", "category", "status", "failure_reason",
    "shape", "size", "opacity", "orientation", "quadrant",
    "alpha", "scale_px", "size_fraction_of_lung_height", "angle_deg",
    "bbox_x_min", "bbox_y_min", "bbox_x_max", "bbox_y_max", "bbox_width_px", "bbox_height_px",
    "centroid_x", "centroid_y", "area_px",
    "min_dist_to_lung_boundary_px", "centroid_dist_to_lung_boundary_px",
    "qc_inside_lung", "qc_inside_quadrant", "qc_changed_pixels_within_object", "qc_lung_mask_unchanged", "qc_pass",
    "lung_mask_sha1", "image_path", "fb_mask_path", "seed_material", "composite_note",
]


def describe_mask(fb_mask: np.ndarray) -> dict:
    ys, xs = np.nonzero(fb_mask)
    if len(ys) == 0:
        raise ValueError("Empty foreign-body mask")
    return {
        "bbox_x_min": int(xs.min()), "bbox_y_min": int(ys.min()),
        "bbox_x_max": int(xs.max()), "bbox_y_max": int(ys.max()),
        "bbox_width_px": int(xs.max() - xs.min() + 1), "bbox_height_px": int(ys.max() - ys.min() + 1),
        "centroid_x": float(xs.mean()), "centroid_y": float(ys.mean()),
        "area_px": int(len(ys)),
    }
