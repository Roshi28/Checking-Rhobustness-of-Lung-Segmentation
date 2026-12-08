"""Image panels: insertion previews, laterality check, and the 8-panel segmentation comparison."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from data.lung_regions import quadrant_label_map, split_lungs
from utils.image_utils import overlay_masks


def _save(fig, name, out_dir=None):
    d = Path(out_dir or config.GRAPH_DIR); d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    return d / f"{name}.png"


def _show(ax, img, title, cmap="gray"):
    ax.imshow(img, cmap=cmap, vmin=0 if img.ndim == 2 else None, vmax=255 if img.ndim == 2 and img.dtype == np.uint8 else None)
    ax.set_title(title, fontsize=9); ax.axis("off")


def insertion_panel(orig, fb, lung, mod, title, name, out_dir):
    """Original | inserted object (outlined) | object mask | lung mask | modified."""
    fig, ax = plt.subplots(1, 5, figsize=(18, 3.9))
    _show(ax[0], orig, "Original CXR")
    rgb = np.stack([mod] * 3, -1).copy()
    from scipy import ndimage as ndi
    edge = fb & ~ndi.binary_erosion(fb)
    rgb[edge] = (255, 0, 0)
    _show(ax[1], rgb, "Inserted object (red outline)")
    _show(ax[2], fb.astype(np.uint8) * 255, "Foreign-body mask")
    _show(ax[3], lung.astype(np.uint8) * 255, "Original lung GT mask (unchanged)")
    _show(ax[4], mod, "Modified CXR")
    fig.suptitle(title, fontsize=11)
    return _save(fig, name, out_dir)


def laterality_panel(gray, lung, name, out_dir=None):
    """Visual validation of the left/right + upper/lower convention. Check that the printed 'R' marker (if any)
    lies on the lung labelled 'right (patient)'."""
    qmap = quadrant_label_map(lung)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
    _show(ax[0], gray, "CXR (look for the 'R' / 'L' marker)")
    cols = np.array([[0, 0, 0], [255, 140, 0], [255, 215, 0], [30, 144, 255], [0, 191, 255]], np.uint8)
    # index order follows config.QUADRANTS: left_upper, left_lower, right_upper, right_lower
    rgb = cols[qmap]
    base = np.stack([gray] * 3, -1).astype(float)
    ax[1].imshow(np.where((qmap > 0)[..., None], 0.45 * base + 0.55 * rgb, base).astype(np.uint8)); ax[1].axis("off")
    ax[1].set_title("Quadrant map: orange/yellow = patient LEFT, blue = patient RIGHT", fontsize=9)
    lungs = split_lungs(lung)
    for side in ("left", "right"):
        ys, xs = np.nonzero(lungs[side])
        ax[1].text(xs.mean(), ys.mean(), f"{side} (patient)", color="white", ha="center", fontsize=9, weight="bold")
    return _save(fig, name, out_dir)


def segmentation_comparison_panel(orig, gt, pred_orig, fb, mod, pred_mod, centroid_xy, nearest_xy, title, name, out_dir=None):
    fig, ax = plt.subplots(2, 4, figsize=(18, 9.3))
    a = ax.ravel()
    _show(a[0], orig, "1. Original CXR")
    _show(a[1], gt.astype(np.uint8) * 255, "2. Original ground-truth lung mask")
    _show(a[2], pred_orig.astype(np.uint8) * 255, "3. Original predicted lung mask")
    _show(a[3], fb.astype(np.uint8) * 255, "4. Synthetic foreign-body mask")
    _show(a[4], mod, "5. Modified CXR")
    _show(a[5], pred_mod.astype(np.uint8) * 255, "6. Modified predicted lung mask")
    _show(a[6], overlay_masks(mod, gt, pred_mod), "7. Pred vs GT (green TP, red missed, blue extra)")
    _show(a[7], np.stack([mod] * 3, -1), "8. Centroid (yellow), nearest boundary (cyan)")
    a[7].plot(*centroid_xy, "o", color="yellow", ms=9, mec="k"); a[7].plot(*nearest_xy, "o", color="cyan", ms=9, mec="k")
    a[7].plot([centroid_xy[0], nearest_xy[0]], [centroid_xy[1], nearest_xy[1]], "-", color="cyan", lw=1.5)
    fig.suptitle(title, fontsize=13)
    return _save(fig, name, out_dir)
