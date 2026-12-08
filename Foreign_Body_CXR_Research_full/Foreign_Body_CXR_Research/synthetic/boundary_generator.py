"""Foreign bodies that CROSS the external lung boundary (boundary-overlap experiment).

For every original image, `n_combos` attribute combinations (shape, size, opacity, orientation, quadrant) are drawn.
EACH combination is rendered once per overlap level (default 25 %, 50 %, 75 %) using the IDENTICAL object patch, so the
only thing that differs between the three images is how far the object overlaps the lung.

Overlap definition (config.BOUNDARY_FRACTION_MEANS):
  "inside"  (default): fraction = share of the object's AREA lying inside the lung (25 % -> mostly outside the lung).
  "outside":           fraction = share of the object's AREA sticking out of the lung.
Rules enforced and verified for every image: the inside part lies entirely in ONE lung quadrant (so the quadrant label is
unambiguous); the outside part never overlaps the OTHER lung; the original ground-truth lung mask is never modified.
The achieved fraction is measured exactly from the masks and must be within +/- config.BOUNDARY_FRACTION_TOLERANCE.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

import config
from data.lung_regions import QUADRANT_TO_INDEX, quadrant_label_map, split_lungs, lung_bbox_height
from synthetic.annotations import describe_mask
from synthetic.generator import blend_object, build_design
from synthetic.shapes import make_shape_mask
from utils.image_utils import array_sha1, imwrite, mask_to_uint8

COLUMNS = [
    "synthetic_id", "original_id", "split", "category", "combo_id", "status", "failure_reason",
    "overlap_pct", "inside_fraction_target", "inside_fraction_actual", "outside_fraction_actual", "boundary_side",
    "shape", "size", "opacity", "orientation", "quadrant", "alpha", "scale_px", "angle_deg",
    "bbox_x_min", "bbox_y_min", "bbox_x_max", "bbox_y_max", "bbox_width_px", "bbox_height_px",
    "centroid_x", "centroid_y", "area_px", "area_inside_lung_px", "area_outside_lung_px",
    "centroid_signed_dist_to_boundary_px", "centroid_signed_dist_norm",
    "qc_fraction_within_tolerance", "qc_no_overlap_with_other_lung", "qc_inside_part_in_one_quadrant",
    "qc_changes_confined_to_object", "qc_lung_mask_unchanged", "qc_pass",
    "lung_mask_sha1", "image_path", "fb_mask_path", "seed_material", "composite_note"]


def _corr(img: np.ndarray, templ: np.ndarray) -> np.ndarray:
    return cv2.matchTemplate(img.astype(np.float32), templ, cv2.TM_CCORR)


def target_inside_fraction(overlap: float) -> float:
    return float(overlap) if config.BOUNDARY_FRACTION_MEANS == "inside" else 1.0 - float(overlap)


def find_position(patch, target, other, quad, inside_target, rng, tol, max_checks=60):
    """Top-left (y, x) where the patch has the requested inside-fraction, avoids the other lung and keeps its inside part
    in one quadrant. Candidates come from a vectorised cross-correlation; the final choice is verified exactly."""
    h, w = patch.shape
    H, W = target.shape
    if h > H or w > W:
        return None
    pf = patch.astype(np.float32)
    area = float(pf.sum())
    ins, qin, oth = _corr(target, pf), _corr(quad, pf), _corr(other, pf)
    ok = (np.abs(ins / area - inside_target) <= tol + 0.02) & (oth < 0.5) & (np.abs(ins - qin) < 0.5)
    pos = np.argwhere(ok)
    if len(pos) == 0:
        return None
    for i in rng.permutation(len(pos))[:max_checks]:
        y0, x0 = pos[i]
        sub = (slice(y0, y0 + h), slice(x0, x0 + w))
        inside = int((patch & target[sub]).sum())
        if abs(inside / area - inside_target) > tol:
            continue
        if (patch & other[sub]).any():
            continue
        if int((patch & quad[sub]).sum()) != inside:
            continue
        return int(y0), int(x0)
    return None


def _boundary_side(fb, target, other, lung_all):
    out = fb & ~lung_all
    if not out.any():
        return "none"
    oy, ox = [a.mean() for a in np.nonzero(out)]
    ly, lx = [a.mean() for a in np.nonzero(target)]
    cx_other = np.nonzero(other)[1].mean()
    dy, dx = oy - ly, ox - lx
    if abs(dy) > abs(dx):
        return "apical" if dy < 0 else "basal"
    return "medial" if abs(ox - cx_other) < abs(lx - cx_other) else "lateral"


def generate_boundary_for_image(original_id, split, category, gray, lung, n_combos, fractions, seed_material,
                                out_img_dir: Path, out_mask_dir: Path):
    """All boundary-overlap variants for ONE original image -> list of metadata rows (failures are kept, never dropped)."""
    rng = np.random.default_rng(seed_material)
    lung = np.asarray(lung) > 0
    lung_copy = lung.copy()
    sha = array_sha1(lung.astype(np.uint8))
    lungs = split_lungs(lung)
    qmap = quadrant_label_map(lung)
    filled = ndi.binary_fill_holes(lung)
    edt_in, edt_out = ndi.distance_transform_edt(filled), ndi.distance_transform_edt(~filled)
    design = build_design(n_combos, "controlled", rng, config.CONTROLLED_FIXED)
    rows = []
    tol = config.BOUNDARY_FRACTION_TOLERANCE
    for k, attrs in enumerate(design):
        side = attrs["quadrant"].split("_")[0]
        target, other = lungs[side], lungs["right" if side == "left" else "left"]
        quad = qmap == (QUADRANT_TO_INDEX[attrs["quadrant"]] + 1)
        scale = max(4.0, config.SIZES[attrs["size"]] * lung_bbox_height(lung, attrs["quadrant"]))
        krng = np.random.default_rng(int(rng.integers(2 ** 31)))
        sign = -1.0 if (attrs["orientation"] == "diagonal" and krng.random() < 0.5) else 1.0
        angle = sign * config.ORIENTATIONS[attrs["orientation"]] + float(krng.uniform(-1, 1) * config.ORIENTATION_JITTER_DEG)
        patch = make_shape_mask(attrs["shape"], scale, angle, krng)       # SAME patch for every overlap level
        alpha = config.OPACITIES[attrs["opacity"]]
        r_in = float(edt_in[target].max())
        for frac in fractions:
            pct = int(round(frac * 100))
            sid = f"{original_id}__bnd{k:02d}_p{pct:02d}"
            row = {c: None for c in COLUMNS}
            row.update(synthetic_id=sid, original_id=original_id, split=split, category=category, combo_id=k, overlap_pct=pct,
                       inside_fraction_target=target_inside_fraction(frac), lung_mask_sha1=sha, seed_material=str(seed_material),
                       composite_note="alpha = synthetic compositing opacity, not calibrated radiographic attenuation",
                       scale_px=float(scale), angle_deg=float(angle), alpha=alpha, **attrs)
            pos = find_position(patch, target, other, quad, row["inside_fraction_target"],
                                np.random.default_rng([int(rng.integers(2 ** 31)), pct]), tol)
            if pos is None:
                row.update(status="failed_placement", qc_pass=False,
                           failure_reason=f"no position gives {pct}% overlap for {attrs['shape']}/{attrs['size']} in {attrs['quadrant']}")
                rows.append(row)
                continue
            y0, x0 = pos
            h, w = patch.shape
            fb = np.zeros(gray.shape, bool)
            fb[y0:y0 + h, x0:x0 + w] = patch
            mod = blend_object(gray, fb, alpha)
            area = int(fb.sum())
            inside = int((fb & target).sum())
            cy, cx = [a.mean() for a in np.nonzero(fb)]
            cyi, cxi = int(round(cy)), int(round(cx))
            signed = float(edt_in[cyi, cxi] - edt_out[cyi, cxi])
            diff = mod != gray
            halo = ndi.binary_dilation(fb, structure=np.ones((3, 3), bool), iterations=int(np.ceil(4 * config.EDGE_SOFTNESS_SIGMA)) + 1)
            qc = {
                "qc_fraction_within_tolerance": bool(abs(inside / area - row["inside_fraction_target"]) <= tol + 1e-9),
                "qc_no_overlap_with_other_lung": bool(not (fb & other).any()),
                "qc_inside_part_in_one_quadrant": bool(not ((fb & target) & ~quad).any()),
                "qc_changes_confined_to_object": bool(not (diff & ~halo).any()),
                "qc_lung_mask_unchanged": bool(array_sha1(lung.astype(np.uint8)) == sha),
            }
            qc["qc_pass"] = all(qc.values()) and 0 < inside < area
            img_path = Path(out_img_dir) / split / f"{sid}.png"
            fb_path = Path(out_mask_dir) / split / f"{sid}_fbmask.png"
            imwrite(img_path, mod)
            imwrite(fb_path, mask_to_uint8(fb))
            row.update(describe_mask(fb), inside_fraction_actual=inside / area, outside_fraction_actual=1 - inside / area,
                       boundary_side=_boundary_side(fb, target, other, lung), area_inside_lung_px=inside, area_outside_lung_px=area - inside,
                       centroid_signed_dist_to_boundary_px=signed, centroid_signed_dist_norm=signed / r_in if r_in > 0 else np.nan,
                       status="ok" if qc["qc_pass"] else "failed_qc",
                       failure_reason="" if qc["qc_pass"] else "quality check failed: " + ", ".join(c for c, v in qc.items() if not v and c != "qc_pass"),
                       image_path=str(img_path), fb_mask_path=str(fb_path), **qc)
            rows.append(row)
    assert np.array_equal(lung, lung_copy), "original lung mask was modified!"
    return rows
