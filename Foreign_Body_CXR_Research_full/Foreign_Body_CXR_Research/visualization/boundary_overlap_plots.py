"""Graphs and image panels for the boundary-overlap experiment (PNG 300 dpi + PDF)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from evaluation.segmentation_evaluation import group_summary
from evaluation.statistical_analysis import cluster_bootstrap_ci, METRICS
from utils.image_utils import overlay_masks

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "axes.grid": True, "grid.alpha": 0.25})
UNITS = {"Dice": "(0-1)", "IoU": "(0-1)", "NSD": "(0-1)", "HD95": "(pixels)"}
ORIG, MOD = "#4C78A8", "#E45756"


def _save(fig, name):
    d = Path(config.BOUNDARY_GRAPH_DIR); d.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _levels(p):
    return sorted(p["overlap_pct"].unique())


def metrics_by_overlap(paired, baseline, name="B1_metrics_by_overlap"):
    lv = _levels(paired)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    for ax, m in zip(axes.ravel(), METRICS):
        data = [paired.loc[paired.overlap_pct == l, f"{m}_modified"].dropna() for l in lv]
        bp = ax.boxplot(data, patch_artist=True, showmeans=True, tick_labels=[f"{l}%\n(n={len(d)})" for l, d in zip(lv, data)])
        for b in bp["boxes"]:
            b.set_facecolor(MOD); b.set_alpha(0.45)
        bm = baseline[baseline.status == "ok"][m].mean()
        ax.axhline(bm, color=ORIG, ls="--", lw=2, label=f"original mean = {bm:.3f}")
        ax.set_xlabel("Overlap of object with lung (% of object area inside the lung)" if config.BOUNDARY_FRACTION_MEANS == "inside" else "Share of object outside the lung (%)")
        ax.set_ylabel(f"{m} on modified CXR {UNITS[m]}"); ax.set_title(f"{m} by boundary overlap"); ax.legend(loc="best", fontsize=9)
    _save(fig, name)


def change_by_overlap(paired, name="B2_change_by_overlap"):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
    for ax, m in zip(axes, METRICS):
        gs = group_summary(paired, "overlap_pct"); gs = gs[gs.metric == m].sort_values("overlap_pct")
        err = np.nan_to_num(np.array([gs.mean_diff - gs.ci95_low_diff, gs.ci95_high_diff - gs.mean_diff], float))
        ax.bar([f"{int(l)}%" for l in gs.overlap_pct], gs.mean_diff, yerr=err, capsize=5, color=MOD, alpha=0.75)
        ax.axhline(0, color="k", lw=1); ax.set_xlabel("Overlap with lung"); ax.set_ylabel(f"Mean change in {m} {UNITS[m]}")
        ax.set_title(f"{m}: modified - original")
    fig.suptitle("Change in segmentation metrics vs boundary overlap (bars = mean, whiskers = 95% CI clustered by original image)", fontsize=13)
    _save(fig, name)


def heatmaps(paired, metric="Dice", name="B3_dice_change_overlap_x_characteristic"):
    facs = ["size", "opacity", "shape", "boundary_side"]
    fig, axes = plt.subplots(1, len(facs), figsize=(5 * len(facs), 4.6))
    for ax, f in zip(axes, facs):
        t = paired.pivot_table(index=f, columns="overlap_pct", values=f"{metric}_diff", aggfunc="mean")
        im = ax.imshow(t.to_numpy(), cmap="RdBu", aspect="auto", vmin=-np.nanmax(np.abs(t.to_numpy())), vmax=np.nanmax(np.abs(t.to_numpy())))
        ax.grid(False); ax.set_xticks(range(t.shape[1])); ax.set_xticklabels([f"{int(c)}%" for c in t.columns]); ax.set_yticks(range(t.shape[0])); ax.set_yticklabels(t.index)
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                ax.text(j, i, f"{t.iat[i, j]:+.4f}", ha="center", va="center", fontsize=9)
        ax.set_title(f"{f}"); ax.set_xlabel("Overlap with lung"); fig.colorbar(im, ax=ax, label=f"mean {metric} change")
    fig.suptitle(f"Mean {metric} change (modified - original): overlap x characteristic", fontsize=13)
    _save(fig, name)


def metric_vs_overlap_lines(paired, name="B4_metric_trend_by_size_opacity"):
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.5))
    for r, f in enumerate(("size", "opacity")):
        for c, m in enumerate(METRICS):
            ax = axes[r, c]
            for lev, g in paired.groupby(f):
                s = g.groupby("overlap_pct")[f"{m}_diff"].mean()
                ax.plot([int(x) for x in s.index], s.values, "o-", label=str(lev))
            ax.axhline(0, color="gray", ls=":"); ax.set_xticks(_levels(paired)); ax.set_xlabel("Overlap with lung (%)")
            ax.set_ylabel(f"Mean {m} change {UNITS[m]}"); ax.set_title(f"{m} by {f}"); ax.legend(fontsize=8, title=f)
    _save(fig, name)


def achieved_fraction(meta, name="B5_achieved_overlap_check"):
    ok = meta[meta.status == "ok"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for l, g in ok.groupby("overlap_pct"):
        ax.hist(g.inside_fraction_actual * 100, bins=25, alpha=0.7, label=f"target {int(l)}%")
    ax.set_xlabel("Achieved share of object area inside the lung (%)"); ax.set_ylabel("Number of images"); ax.set_title("Quality check: achieved overlap vs target"); ax.legend()
    _save(fig, name)


def overall(paired, baseline, name="B6_overall_original_vs_overlaps"):
    lv = _levels(paired)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [3, 1.4]})
    ms = ["Dice", "IoU", "NSD"]; w = 0.8 / (len(lv) + 1); x = np.arange(len(ms))
    ax[0].bar(x - 0.4 + w / 2, [baseline[baseline.status == "ok"][m].mean() for m in ms], w, color=ORIG, label="Original")
    for i, l in enumerate(lv):
        ax[0].bar(x - 0.4 + w * (i + 1.5), [paired.loc[paired.overlap_pct == l, f"{m}_modified"].mean() for m in ms], w, label=f"{int(l)}% overlap")
    ax[0].set_xticks(x); ax[0].set_xticklabels(ms); ax[0].set_ylim(0, 1.05); ax[0].set_ylabel("Mean score (0-1)"); ax[0].set_title("Overlap / surface metrics"); ax[0].legend(loc="lower right")
    labels = ["Original"] + [f"{int(l)}%" for l in lv]
    vals = [baseline[baseline.status == "ok"]["HD95"].mean()] + [paired.loc[paired.overlap_pct == l, "HD95_modified"].mean() for l in lv]
    ax[1].bar(labels, vals, color=[ORIG] + [MOD] * len(lv)); ax[1].set_ylabel("Mean HD95 (pixels)"); ax[1].set_title("Boundary error (lower is better)")
    _save(fig, name)


def triplet_panel(items, title, name):
    """items: list of dicts(label, gray, fb, mod, pred, gt, centroid, text). One row per overlap level, zoomed on the object."""
    n = len(items)
    fig, ax = plt.subplots(n, 4, figsize=(17, 4.4 * n))
    ax = np.atleast_2d(ax)
    from scipy import ndimage as ndi
    for r, it in enumerate(items):
        ys, xs = np.nonzero(it["fb"]); pad = int(max(40, 2.2 * max(np.ptp(ys), np.ptp(xs))))
        y0, y1 = max(0, ys.min() - pad), min(it["fb"].shape[0], ys.max() + pad); x0, x1 = max(0, xs.min() - pad), min(it["fb"].shape[1], xs.max() + pad)
        gt_edge = it["gt"] & ~ndi.binary_erosion(it["gt"], iterations=2)
        rgb = np.stack([it["mod"]] * 3, -1).copy(); rgb[gt_edge] = (0, 255, 0)
        fb_edge = it["fb"] & ~ndi.binary_erosion(it["fb"]); rgb[fb_edge] = (255, 0, 0)
        ax[r, 0].imshow(rgb); ax[r, 0].set_title(f"{it['label']}: modified CXR\n(green = GT lung edge, red = object)", fontsize=10)
        ax[r, 1].imshow(rgb[y0:y1, x0:x1]); ax[r, 1].set_title("Zoom on the object", fontsize=10)
        ov = overlay_masks(it["mod"], it["gt"], it["pred"])
        ax[r, 2].imshow(ov); ax[r, 2].set_title("Predicted vs GT lung (green TP, red missed, blue extra)", fontsize=10)
        ax[r, 3].imshow(ov[y0:y1, x0:x1]); ax[r, 3].set_title(it["text"], fontsize=10)
        for a in ax[r]:
            a.axis("off")
    fig.suptitle(title, fontsize=13)
    _save(fig, name)
