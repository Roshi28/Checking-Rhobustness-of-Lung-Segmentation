"""Presentation-quality graphs (PNG @300 dpi + PDF). Pure matplotlib, CPU only, headless backend."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from evaluation.segmentation_evaluation import group_summary
from evaluation.statistical_analysis import cluster_bootstrap_ci

plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "legend.fontsize": 11,
                     "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.25})
UNITS = {"Dice": "(unitless, 0-1)", "IoU": "(unitless, 0-1)", "NSD": f"(unitless, 0-1; tol = {config.NSD_TOLERANCE_PX:g} px)", "HD95": "(pixels)"}
ORDERS = {"shape": config.SHAPES, "size": list(config.SIZES), "opacity": list(config.OPACITIES),
          "orientation": list(config.ORIENTATIONS), "quadrant": config.QUADRANTS,
          "distance_category": ["peripheral", "intermediate", "central"]}
LABELS = {"shape": "Foreign-body shape", "size": "Foreign-body size (fraction of lung height)", "opacity": "Compositing opacity",
          "orientation": "Orientation", "quadrant": "Lung quadrant", "distance_category": "Distance from lung boundary (category)"}
COL = {"orig": "#4C78A8", "mod": "#E45756", "neutral": "#7F7F7F"}
CAPTION = ""


def _save(fig, name: str) -> Path:
    d = Path(config.GRAPH_DIR); d.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    return d / f"{name}.png"


def pending_figure(name: str, title: str, msg: str) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axis("off"); ax.set_title(title)
    ax.text(0.5, 0.5, "PENDING\n" + msg, ha="center", va="center", fontsize=14, color="#B22222")
    return _save(fig, name)


def _levels(df, factor):
    present = [l for l in ORDERS[factor] if l in set(df[factor].astype(str))]
    return present or sorted(df[factor].dropna().astype(str).unique())


def paired_comparison(paired: pd.DataFrame, baseline: pd.DataFrame, metric: str, name: str) -> Path:
    o, m = f"{metric}_original", f"{metric}_modified"
    b = baseline[baseline["status"] == "ok"][metric].dropna()
    mod = paired[m].dropna()
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    bp = ax[0].boxplot([b, mod], widths=0.5, patch_artist=True, showmeans=True,
                       tick_labels=[f"Original\n(n={len(b)})", f"Modified\n(n={len(mod)})"])
    for patch, c in zip(bp["boxes"], (COL["orig"], COL["mod"])):
        patch.set_facecolor(c); patch.set_alpha(0.5)
    rng = np.random.default_rng(0)
    for i, v in enumerate((b, mod), 1):
        ax[0].scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color="k", alpha=0.4, zorder=3)
    ax[0].set_ylabel(f"{metric} {UNITS[metric]}")
    ax[0].set_title(f"{metric}: original vs modified CXRs")
    sub = paired.dropna(subset=[o, m])
    ax[1].scatter(sub[o], sub[m], s=22, alpha=0.6, color=COL["mod"])
    lim = [min(sub[o].min(), sub[m].min()), max(sub[o].max(), sub[m].max())]
    ax[1].plot(lim, lim, "k--", lw=1, label="no change (y = x)")
    ax[1].set_xlabel(f"Original {metric} {UNITS[metric]}"); ax[1].set_ylabel(f"Modified {metric} {UNITS[metric]}")
    d = sub[f"{metric}_diff"]
    lo, hi = cluster_bootstrap_ci(d, sub["original_id"], seed=5)
    ax[1].set_title(f"Paired per image: mean diff {d.mean():+.4f}\n(95% CI {lo:+.4f} to {hi:+.4f}; clustered by original)")
    ax[1].legend(loc="best")
    return _save(fig, name)


def factor_box(paired: pd.DataFrame, baseline: pd.DataFrame, metric: str, factor: str, name: str) -> Path:
    col = f"{metric}_modified"
    lv = _levels(paired, factor)
    data = [paired.loc[paired[factor].astype(str) == l, col].dropna() for l in lv]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bp = ax.boxplot(data, patch_artist=True, showmeans=True, tick_labels=[f"{l}\n(n={len(d)})" for l, d in zip(lv, data)])
    for patch in bp["boxes"]:
        patch.set_facecolor(COL["mod"]); patch.set_alpha(0.45)
    for i, d in enumerate(data, 1):                                   # mean +/- cluster-bootstrap 95% CI
        sub = paired[paired[factor].astype(str) == lv[i - 1]].dropna(subset=[col])
        lo, hi = cluster_bootstrap_ci(sub[col], sub["original_id"], seed=2)
        if np.isfinite(lo):
            ax.errorbar(i + 0.28, d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]], fmt="D", color="navy", capsize=4,
                        label="mean, 95% CI (clustered)" if i == 1 else None)
    bmean = baseline[baseline["status"] == "ok"][metric].mean()
    ax.axhline(bmean, color=COL["orig"], ls="--", lw=2, label=f"original mean = {bmean:.3f}")
    ax.set_xlabel(LABELS[factor]); ax.set_ylabel(f"{metric} on modified CXR {UNITS[metric]}")
    ax.set_title(f"{metric} vs {LABELS[factor].split(' (')[0].lower()}")
    ax.legend(loc="best")
    return _save(fig, name)


def factor_grid(paired: pd.DataFrame, metric: str, name: str) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, factor in zip(axes.ravel(), ORDERS):
        gs = group_summary(paired, factor)
        gs = gs[gs["metric"] == metric]
        gs = gs.set_index(factor).reindex([l for l in ORDERS[factor] if l in gs[factor].astype(str).tolist()])
        if gs.empty:
            ax.axis("off"); ax.set_title(f"{factor}: no data"); continue
        err = [gs["mean_diff"] - gs["ci95_low_diff"], gs["ci95_high_diff"] - gs["mean_diff"]]
        err = np.nan_to_num(np.array(err, float))
        ax.bar(range(len(gs)), gs["mean_diff"], yerr=err, capsize=4, color=COL["mod"], alpha=0.7)
        ax.axhline(0, color="k", lw=1)
        ax.set_xticks(range(len(gs))); ax.set_xticklabels([f"{i}\n(n={int(n)})" for i, n in zip(gs.index, gs["n_variants"])], fontsize=9, rotation=0)
        ax.set_title(LABELS[factor].split(" (")[0]); ax.set_ylabel(f"Mean change in {metric}\n{UNITS[metric]}")
    fig.suptitle(f"Change in {metric} (modified - original) by foreign-body characteristic; bars = mean, whiskers = 95% CI",
                 fontsize=15)
    return _save(fig, name)


def confusion_matrix_plot(cm: pd.DataFrame, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    v = cm.to_numpy()
    im = ax.imshow(v, cmap="Blues"); ax.grid(False)
    labs = [c.replace("pred_", "").replace("_", "\n") for c in cm.columns]
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs); ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, int(v[i, j]), ha="center", va="center", color="white" if v[i, j] > v.max() / 2 else "black", fontsize=14)
    ax.set_xlabel("Predicted quadrant"); ax.set_ylabel("True quadrant"); ax.set_title("Quadrant classification - confusion matrix (test split)")
    fig.colorbar(im, ax=ax, label="number of images")
    return _save(fig, name)


def training_curves(hist: pd.DataFrame, name: str) -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    ax[0].plot(hist["epoch"], hist["loss"], "o-", label="training"); ax[0].plot(hist["epoch"], hist["val_loss"], "s-", label="validation")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Cross-entropy loss"); ax[0].set_title("Classifier loss"); ax[0].legend()
    ax[1].plot(hist["epoch"], hist["accuracy"], "o-", label="training"); ax[1].plot(hist["epoch"], hist["val_accuracy"], "s-", label="validation")
    ax[1].axhline(0.25, color="gray", ls=":", label="chance (4 classes)")
    ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy (fraction)"); ax[1].set_ylim(0, 1.02); ax[1].set_title("Classifier accuracy"); ax[1].legend()
    return _save(fig, name)


def quadrant_distribution(meta: pd.DataFrame, name: str) -> Path:
    m = meta[meta["status"] == "ok"]
    c = m["quadrant"].value_counts().reindex(config.QUADRANTS, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([q.replace("_", " ") for q in c.index], c.values, color="#59A14F", alpha=0.8)
    ax.bar_label(bars)
    ax.set_xlabel("Quadrant of inserted foreign body"); ax.set_ylabel("Number of synthetic images")
    ax.set_title("Foreign-body quadrant distribution")
    return _save(fig, name)


def distance_distribution(bd: pd.DataFrame, name: str) -> Path:
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ax[0].hist(bd["min_dist_px"], bins=20, color="#4C78A8", alpha=0.8); ax[0].set_xlabel("Minimum distance to external lung boundary (px)")
    ax[0].set_ylabel("Number of images"); ax[0].set_title("Minimum distance")
    ax[1].hist(bd["norm_centroid_dist"].dropna(), bins=20, color="#F58518", alpha=0.8)
    for t in config.DISTANCE_CATEGORY_THRESHOLDS:
        ax[1].axvline(t, color="k", ls="--")
    ax[1].set_xlabel("Centroid distance / lung inscribed radius (0 = boundary, 1 = deepest)"); ax[1].set_ylabel("Number of images"); ax[1].set_title("Normalised centroid distance")
    c = bd["distance_category"].value_counts().reindex(["peripheral", "intermediate", "central"], fill_value=0)
    b = ax[2].bar(c.index, c.values, color="#B279A2"); ax[2].bar_label(b)
    ax[2].set_xlabel("Distance category"); ax[2].set_ylabel("Number of images"); ax[2].set_title("Distance categories")
    return _save(fig, name)


def distance_vs_change(paired: pd.DataFrame, name: str) -> Path:
    from scipy import stats
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for a, metric in zip(ax, ("Dice", "HD95")):
        s = paired.dropna(subset=["norm_centroid_dist", f"{metric}_diff"])
        a.scatter(s["norm_centroid_dist"], s[f"{metric}_diff"], s=22, alpha=0.6, color=COL["mod"])
        if len(s) > 4 and s["norm_centroid_dist"].nunique() > 2:
            k, b0 = np.polyfit(s["norm_centroid_dist"], s[f"{metric}_diff"], 1)
            xs = np.linspace(s["norm_centroid_dist"].min(), s["norm_centroid_dist"].max(), 50)
            a.plot(xs, k * xs + b0, "k-", lw=1.5, label="linear trend")
            rho = stats.spearmanr(s["norm_centroid_dist"], s[f"{metric}_diff"])[0]
            a.set_title(f"Change in {metric} vs boundary distance (Spearman rho = {rho:+.2f})"); a.legend()
        a.axhline(0, color="gray", ls=":")
        a.set_xlabel("Normalised centroid distance from lung boundary (0 = boundary, 1 = deepest)")
        a.set_ylabel(f"Change in {metric} (modified - original) {UNITS[metric]}")
    return _save(fig, name)


def overall_comparison(overall: pd.DataFrame, clf_overall: pd.DataFrame | None, name: str) -> Path:
    fig, ax = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [3, 1.3, 1.6]})
    ov = overall.set_index("metric")
    ms = ["Dice", "IoU", "NSD"]
    x = np.arange(len(ms)); w = 0.38
    ax[0].bar(x - w / 2, [ov.loc[m, "original_mean"] for m in ms], w, yerr=[ov.loc[m, "original_sd"] for m in ms], capsize=4, label="Original CXR", color=COL["orig"])
    ax[0].bar(x + w / 2, [ov.loc[m, "modified_mean"] for m in ms], w, yerr=[ov.loc[m, "modified_sd"] for m in ms], capsize=4, label="Modified CXR", color=COL["mod"])
    ax[0].set_xticks(x); ax[0].set_xticklabels(ms); ax[0].set_ylabel("Score (unitless, 0-1); error bars = SD"); ax[0].set_ylim(0, 1.08)
    ax[0].set_title("Segmentation overlap / surface agreement"); ax[0].legend(loc="lower right")
    ax[1].bar([0, 1], [ov.loc["HD95", "original_mean"], ov.loc["HD95", "modified_mean"]], yerr=[ov.loc["HD95", "original_sd"], ov.loc["HD95", "modified_sd"]], capsize=4, color=[COL["orig"], COL["mod"]])
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["Original", "Modified"]); ax[1].set_ylabel("HD95 (pixels, lower is better)"); ax[1].set_title("Boundary error")
    if clf_overall is not None and len(clf_overall):
        r = clf_overall.iloc[0]
        vals = [r["accuracy"], r["macro_f1"], r["weighted_f1"], r["chance_level_accuracy"]]
        b = ax[2].bar(["Accuracy", "Macro F1", "Weighted F1", "Chance"], vals, color=["#59A14F"] * 3 + ["#BBBBBB"]); ax[2].bar_label(b, fmt="%.2f")
        ax[2].set_ylim(0, 1.08); ax[2].set_ylabel("Score (0-1)"); ax[2].set_title("Quadrant classifier (test split)")
    else:
        ax[2].axis("off"); ax[2].text(0.5, 0.5, "PENDING\nclassifier not run", ha="center", va="center", fontsize=14, color="#B22222")
    fig.suptitle("Overall comparison of experimental conditions", fontsize=15)
    return _save(fig, name)
