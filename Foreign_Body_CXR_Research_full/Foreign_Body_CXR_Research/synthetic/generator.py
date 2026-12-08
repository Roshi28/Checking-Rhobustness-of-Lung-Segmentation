"""Synthetic foreign-body insertion into lung regions.

IMPORTANT: `alpha` is a synthetic COMPOSITING opacity (out = (1-a)*CXR + a*object_intensity), not a physically
calibrated radiographic attenuation. The foreign-body mask and lung mask are always separate arrays, and the
original ground-truth lung mask is never modified (a SHA-1 check is stored with every insertion).
"""
from __future__ import annotations

import itertools
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import config
from data.lung_regions import quadrant_label_map, lung_bbox_height, quadrant_of_point, QUADRANT_TO_INDEX
from evaluation.boundary_distance import measure_boundary_distance
from synthetic.annotations import describe_mask
from synthetic.shapes import make_shape_mask
from utils.image_utils import array_sha1, imwrite, mask_to_uint8


def build_design(n: int, mode: str, rng: np.random.Generator, fixed: dict | None = None) -> list[dict]:
    """List of n attribute dicts. 'controlled' = factorial combinations sampled WITHOUT replacement
    (cycling if n exceeds the design size) for balanced coverage; 'random' = independent random draws."""
    levels = {"shape": list(config.SHAPES), "size": list(config.SIZES), "opacity": list(config.OPACITIES),
              "orientation": list(config.ORIENTATIONS), "quadrant": list(config.QUADRANTS)}
    for k, v in (fixed or {}).items():
        levels[k] = [v] if isinstance(v, str) else list(v)
    keys = list(levels)
    if mode == "random":
        return [{k: levels[k][int(rng.integers(len(levels[k])))] for k in keys} for _ in range(n)]
    if mode != "controlled":
        raise ValueError("GENERATION_MODE must be 'controlled' or 'random'")
    full = [dict(zip(keys, c)) for c in itertools.product(*[levels[k] for k in keys])]
    out = []
    while len(out) < n:
        order = rng.permutation(len(full))
        # round-robin over quadrants first so small n is still quadrant-balanced
        by_q = {q: [full[i] for i in order if full[i]["quadrant"] == q] for q in levels["quadrant"]}
        for j in range(max(len(v) for v in by_q.values())):
            for q in levels["quadrant"]:
                if j < len(by_q[q]):
                    out.append(by_q[q][j])
    return out[:n]


def _valid_positions(allowed: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """Top-left (y, x) positions where the patch lies fully inside `allowed` (vectorised cross-correlation)."""
    h, w = patch.shape
    if h > allowed.shape[0] or w > allowed.shape[1]:
        return np.empty((0, 2), int)
    viol = cv2.matchTemplate((~allowed).astype(np.float32), patch.astype(np.float32), cv2.TM_CCORR)
    return np.argwhere(viol < 0.5)


def blend_object(gray: np.ndarray, fb: np.ndarray, alpha: float) -> np.ndarray:
    """Alpha-composite a bright object (soft edge) into the CXR: out = (1 - a*s)*CXR + a*s*intensity."""
    soft = cv2.GaussianBlur(fb.astype(np.float32), (0, 0), config.EDGE_SOFTNESS_SIGMA)
    soft = np.clip(soft, 0, 1)
    soft[fb] = np.maximum(soft[fb], 0.5)
    mod = (1 - alpha * soft) * gray.astype(np.float32) + alpha * soft * float(config.FOREIGN_BODY_INTENSITY)
    return np.clip(np.round(mod), 0, 255).astype(np.uint8)


def insert_foreign_body(gray: np.ndarray, lung: np.ndarray, attrs: dict, rng: np.random.Generator):
    """Try to insert one object. Returns (modified_uint8, fb_mask_bool, info_dict) or (None, None, {'failure_reason':..})."""
    qmap = quadrant_label_map(lung)
    qmask = qmap == (QUADRANT_TO_INDEX[attrs["quadrant"]] + 1)
    lung_h = lung_bbox_height(lung, attrs["quadrant"])
    frac = config.SIZES[attrs["size"]]
    scale = max(4.0, frac * lung_h)
    m = max(1, int(config.PLACEMENT_MARGIN_PX))
    allowed = ndi.binary_erosion(qmask & (lung > 0), structure=np.ones((3, 3), bool), iterations=m)
    for attempt in range(config.PLACEMENT_ATTEMPTS):
        base = config.ORIENTATIONS[attrs["orientation"]]
        sign = -1.0 if (attrs["orientation"] == "diagonal" and rng.random() < 0.5) else 1.0
        angle = sign * base + float(rng.uniform(-1, 1) * config.ORIENTATION_JITTER_DEG)
        patch = make_shape_mask(attrs["shape"], scale, angle, rng)
        pos = _valid_positions(allowed, patch)
        if len(pos) == 0:
            continue
        y0, x0 = pos[int(rng.integers(len(pos)))]
        h, w = patch.shape
        fb = np.zeros(gray.shape, bool)
        fb[y0:y0 + h, x0:x0 + w] = patch
        alpha = config.OPACITIES[attrs["opacity"]]
        mod = blend_object(gray, fb, alpha)
        return mod, fb, {"alpha": alpha, "scale_px": float(scale), "size_fraction_of_lung_height": frac,
                         "angle_deg": float(angle)}
    return None, None, {"failure_reason": f"object does not fit inside {attrs['quadrant']} "
                                          f"(shape={attrs['shape']}, size={attrs['size']}, orientation={attrs['orientation']})"}


def quality_checks(orig, mod, lung, lung_before_sha, fb, quadrant) -> dict:
    qmask = quadrant_label_map(lung) == (QUADRANT_TO_INDEX[quadrant] + 1)
    changed = orig != mod
    halo = ndi.binary_dilation(fb, structure=np.ones((3, 3), bool), iterations=int(np.ceil(4 * config.EDGE_SOFTNESS_SIGMA)) + 1)
    qc = {
        "qc_inside_lung": bool((fb & ~(lung > 0)).sum() == 0),
        "qc_inside_quadrant": bool((fb & ~qmask).sum() == 0),
        "qc_changed_pixels_within_object": bool((changed & ~halo).sum() == 0),
        "qc_lung_mask_unchanged": bool(array_sha1(lung.astype(np.uint8)) == lung_before_sha),
    }
    # label check: centroid lies in the intended quadrant
    ys, xs = np.nonzero(fb)
    qc["qc_centroid_quadrant_matches"] = quadrant_of_point(quadrant_label_map(lung), ys.mean(), xs.mean()) == quadrant
    qc["qc_pass"] = all(qc.values())
    return qc


def generate_for_image(original_id: str, split: str, category: str, gray: np.ndarray, lung: np.ndarray,
                       n_variants: int, mode: str, seed_material: list, out_img_dir: Path, out_mask_dir: Path):
    """Generate all variants for ONE original image. Returns (metadata_rows, saved_items[(mod, fb, row)])."""
    rng = np.random.default_rng(seed_material)
    lung_copy = lung.copy()
    sha = array_sha1(lung_copy.astype(np.uint8))
    design = build_design(n_variants, mode, rng, config.CONTROLLED_FIXED)
    rows = []
    for k, attrs in enumerate(design):
        sid = f"{original_id}__syn{k:03d}"
        row = {c: None for c in __import__("synthetic.annotations", fromlist=["METADATA_COLUMNS"]).METADATA_COLUMNS}
        row.update(synthetic_id=sid, original_id=original_id, split=split, category=category, lung_mask_sha1=sha,
                   seed_material=str(seed_material), **attrs,
                   composite_note="alpha = synthetic compositing opacity, not calibrated radiographic attenuation")
        mod, fb, info = insert_foreign_body(gray, lung, attrs, rng)
        if mod is None:
            row.update(status="failed_placement", failure_reason=info["failure_reason"], qc_pass=False)
            rows.append(row)
            continue
        qc = quality_checks(gray, mod, lung, sha, fb, attrs["quadrant"])
        dist = measure_boundary_distance(lung, fb)
        img_path = Path(out_img_dir) / split / f"{sid}.png"
        fb_path = Path(out_mask_dir) / split / f"{sid}_fbmask.png"
        imwrite(img_path, mod)
        imwrite(fb_path, mask_to_uint8(fb))
        row.update(**info, **describe_mask(fb),
                   min_dist_to_lung_boundary_px=dist["min_dist_px"], centroid_dist_to_lung_boundary_px=dist["centroid_dist_px"],
                   **{k2: v for k2, v in qc.items() if k2 in row},
                   status="ok" if qc["qc_pass"] else "failed_qc",
                   failure_reason="" if qc["qc_pass"] else "quality check failed: " + ", ".join(k2 for k2, v in qc.items() if not v and k2 != "qc_pass"),
                   image_path=str(img_path), fb_mask_path=str(fb_path))
        rows.append(row)
    assert np.array_equal(lung, lung_copy), "original lung mask was modified!"
    return rows
