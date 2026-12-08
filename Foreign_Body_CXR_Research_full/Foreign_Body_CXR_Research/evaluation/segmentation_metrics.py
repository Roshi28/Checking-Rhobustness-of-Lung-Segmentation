"""Segmentation metrics: Dice, IoU, symmetric HD95 and Normalised Surface Dice (NSD).

Conventions (all in PIXELS - pixel spacing is unknown):
* Surface = pixels of the mask that touch background (mask minus its 3x3 erosion).
* HD95 = max( 95th percentile of d(GT surface -> pred surface), 95th percentile of d(pred -> GT) ) (symmetric).
* NSD  = (#GT-surface px within tol of pred surface + #pred-surface px within tol of GT surface)
         / (#GT-surface px + #pred-surface px).   tol = config.NSD_TOLERANCE_PX (configurable, NOT clinically validated).
Empty masks: both empty -> Dice=IoU=NSD=1, HD95=0 (perfect agreement);
exactly one empty -> Dice=IoU=NSD=0 and HD95=NaN (undefined); flagged by `empty_mask_case`.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

import config

_SQ = np.ones((3, 3), bool)


def _b(x):
    return np.asarray(x).squeeze() > 0


def dice(gt, pred) -> float:
    gt, pred = _b(gt), _b(pred)
    s = gt.sum() + pred.sum()
    if s == 0:
        return 1.0
    return float(2.0 * (gt & pred).sum() / s)


def iou(gt, pred) -> float:
    gt, pred = _b(gt), _b(pred)
    u = (gt | pred).sum()
    if u == 0:
        return 1.0
    return float((gt & pred).sum() / u)


def surface(mask) -> np.ndarray:
    m = _b(mask)
    return m & ~ndi.binary_erosion(m, structure=_SQ, border_value=0)


def surface_distances(gt, pred):
    """Directed distances (px): GT-surface -> pred-surface and pred-surface -> GT-surface."""
    sg, sp = surface(gt), surface(pred)
    d_gp = ndi.distance_transform_edt(~sp)[sg]
    d_pg = ndi.distance_transform_edt(~sg)[sp]
    return d_gp, d_pg


def hd95(gt, pred) -> float:
    g, p = _b(gt), _b(pred)
    if not g.any() and not p.any():
        return 0.0
    if not g.any() or not p.any():
        return float("nan")
    d_gp, d_pg = surface_distances(g, p)
    return float(max(np.percentile(d_gp, 95), np.percentile(d_pg, 95)))


def nsd(gt, pred, tolerance_px=None) -> float:
    tol = config.NSD_TOLERANCE_PX if tolerance_px is None else tolerance_px
    g, p = _b(gt), _b(pred)
    if not g.any() and not p.any():
        return 1.0
    if not g.any() or not p.any():
        return 0.0
    d_gp, d_pg = surface_distances(g, p)
    return float(((d_gp <= tol).sum() + (d_pg <= tol).sum()) / (len(d_gp) + len(d_pg)))


def compute_all(gt, pred, tolerance_px=None) -> dict:
    g, p = _b(gt), _b(pred)
    case = ""
    if not g.any() and not p.any():
        case = "both_empty"
    elif not g.any() or not p.any():
        case = "one_empty"
    return {"Dice": dice(g, p), "IoU": iou(g, p), "HD95": hd95(g, p), "NSD": nsd(g, p, tolerance_px),
            "empty_mask_case": case}
