"""Paired comparison + statistics for the boundary-overlap experiment (Dice, IoU, HD95, NSD).
Difference = modified - original (HD95: positive = worse). Variants of one original image are clustered, so all tests
aggregate per original image / use within-image permutation / cluster bootstrap (see statistical_analysis.py)."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

import config
from evaluation import statistical_analysis as sa
from evaluation.statistical_analysis import METRICS

KEEP = ["synthetic_id", "combo_id", "overlap_pct", "shape", "size", "opacity", "orientation", "quadrant", "boundary_side",
        "inside_fraction_actual", "centroid_signed_dist_norm", "area_px", "alpha"]
FACTORS = ["overlap_pct", "shape", "size", "opacity", "orientation", "quadrant", "boundary_side"]


def build_paired(baseline: pd.DataFrame, modified: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    base = baseline[baseline["status"] == "ok"].set_index("image_id")
    t = modified[modified["status"] == "ok"].merge(meta[KEEP], on="synthetic_id", how="left")
    out = t[["synthetic_id", "original_id", "split"] + KEEP[1:]].copy()
    for m in METRICS:
        out[f"{m}_original"] = t["original_id"].map(base[m]).values
        out[f"{m}_modified"] = t[m].values
        out[f"{m}_diff"] = out[f"{m}_modified"] - out[f"{m}_original"]
    out["empty_mask_case_modified"] = t["empty_mask_case"].values
    return out


def per_level_vs_original(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pct, g in paired.groupby("overlap_pct"):
        for m in METRICS:
            r = sa.paired_tests(g, m)
            r["overlap_pct"] = pct
            rows.append(r)
    df = pd.DataFrame(rows)
    for col in ("wilcoxon_p", "paired_t_p"):
        if col in df.columns:
            df[col + "_holm"] = sa.holm(df[col].to_numpy())
    return df


def factor_effects(paired: pd.DataFrame) -> pd.DataFrame:
    ft = pd.DataFrame([sa.factor_tests(paired, m, f) for m in METRICS for f in FACTORS])
    ft["p_holm"] = sa.holm(ft["p_value"].to_numpy())
    ft["p_fdr_bh"] = sa.fdr_bh(ft["p_value"].to_numpy())
    ft["interpretation"] = ft.apply(lambda r: (
        f"Does the {r['metric']} change differ between levels of {r['factor']}? " + ("Not testable." if r["status"] != "ok" else
        f"p = {r['p_value']:.3g} (Holm {r['p_holm']:.3g}): " + ("yes, levels differ." if r["p_holm"] < config.ALPHA else "no reliable difference."))), axis=1)
    return ft


def trends(paired: pd.DataFrame) -> pd.DataFrame:
    rows = [sa.correlation_tests(paired, m, x) for m in METRICS for x in ("inside_fraction_actual", "centroid_signed_dist_norm")]
    df = pd.DataFrame(rows)
    for i, r in df.iterrows():
        if r.get("status") == "ok":
            rho = r["spearman_rho"]
            what = "share of the object inside the lung" if r["x"] == "inside_fraction_actual" else "signed centroid depth (positive = inside the lung)"
            df.loc[i, "interpretation"] = (f"Spearman rho = {rho:+.2f} between {what} and the {r['metric']} change: " +
                                           ("larger values go with a larger increase of the metric." if rho > 0.1 else
                                            "larger values go with a smaller (more negative) change." if rho < -0.1 else "no clear monotonic link.") +
                                           " Plain p-values ignore clustering; use the cluster CI.")
    if "mixed_slope_p" in df.columns:
        df["mixed_slope_p_holm"] = sa.holm(df["mixed_slope_p"].to_numpy())
    return df


def pairwise_levels(paired: pd.DataFrame) -> pd.DataFrame:
    """Wilcoxon between overlap levels on per-original means of the change (same objects, different overlap)."""
    rows = []
    levels = sorted(paired["overlap_pct"].unique())
    for m in METRICS:
        d = paired.groupby(["original_id", "overlap_pct"])[f"{m}_diff"].mean().unstack()
        for a, b in combinations(levels, 2):
            x = d[[a, b]].dropna()
            r = {"metric": m, "level_a_pct": a, "level_b_pct": b, "n_originals": len(x)}
            if len(x) >= 3:
                delta = x[b] - x[a]
                r.update(mean_change_a=float(x[a].mean()), mean_change_b=float(x[b].mean()), mean_b_minus_a=float(delta.mean()),
                         cohens_dz=float(delta.mean() / delta.std(ddof=1)) if delta.std(ddof=1) > 0 else np.nan)
                try:
                    r["wilcoxon_p"] = float(stats.wilcoxon(x[b], x[a]).pvalue)
                except ValueError:
                    r["wilcoxon_p"] = np.nan
            rows.append(r)
    df = pd.DataFrame(rows)
    if "wilcoxon_p" in df.columns:
        df["wilcoxon_p_holm"] = sa.holm(df["wilcoxon_p"].to_numpy())
    return df


def run_all(paired: pd.DataFrame) -> dict:
    return {"vs_original": per_level_vs_original(paired), "factor_effects": factor_effects(paired),
            "trends": trends(paired), "pairwise_levels": pairwise_levels(paired)}
