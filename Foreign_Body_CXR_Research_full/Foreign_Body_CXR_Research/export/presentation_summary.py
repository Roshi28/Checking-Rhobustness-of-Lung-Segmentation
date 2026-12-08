"""Key_Findings.txt - concise, ACTUAL numbers (never fabricated); stages that were not run are labelled PENDING."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config
from evaluation.segmentation_evaluation import group_summary, overall_summary
from export.results_loader import run_banner

FACTORS = [("shape", "Shape"), ("size", "Size"), ("opacity", "Opacity"), ("orientation", "Orientation"),
           ("quadrant", "Quadrant"), ("distance_category", "Boundary distance")]


def _f(x, d=4):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def key_findings_lines(R: dict) -> list[str]:
    L = ["KEY FINDINGS - Synthetic foreign-body insertion & lung-segmentation robustness", "=" * 78, run_banner(R), ""]
    base, meta, paired = R["baseline"], R["metadata"], R["paired"]
    L.append("1. DATA")
    if base is None:
        L.append("   PENDING: baseline stage not run.")
    else:
        L.append(f"   Original CXRs evaluated: {int((base['status'] == 'ok').sum())}")
    if meta is None:
        L.append("   PENDING: synthetic images not generated.")
    else:
        L.append(f"   Synthetic images requested: {len(meta)} | inserted OK: {int((meta['status'] == 'ok').sum())} | "
                 f"failed placement/QC (recorded, not hidden): {int((meta['status'] != 'ok').sum())}")
    L += ["", "2. SEGMENTATION ROBUSTNESS (existing lung_model.h5; same preprocessing & threshold for both conditions)"]
    if base is None or paired is None:
        L.append("   PENDING: needs baseline + modified_segmentation + statistical_analysis stages.")
    else:
        ov = overall_summary(base, paired)
        for _, r in ov.iterrows():
            unit = " px" if r["metric"] == "HD95" else ""
            L.append(f"   {r['metric']:<5} original {_f(r['original_mean'])}{unit} -> modified {_f(r['modified_mean'])}{unit} | "
                     f"mean change {_f(r['mean_diff_modified_minus_original'])}{unit} (95% CI {_f(r['ci95_low_diff'])} to {_f(r['ci95_high_diff'])})")
        L.append("   Difference = modified - original. HD95: positive = worse boundary error; Dice/IoU/NSD: negative = worse.")
        L.append(f"   NSD surface tolerance used: {config.NSD_TOLERANCE_PX:g} px (configurable; not a clinically validated threshold).")
        L += ["", "3. BY FOREIGN-BODY CHARACTERISTIC (mean Dice change, modified - original)"]
        for f, nm in FACTORS:
            if f not in paired.columns:
                continue
            gs = group_summary(paired, f)
            gs = gs[gs["metric"] == "Dice"]
            parts = [f"{r[f]}: {_f(r['mean_diff'])} (n={int(r['n_variants'])})" for _, r in gs.iterrows()]
            L.append(f"   {nm:<18} " + " | ".join(parts))
    L += ["", "4. STATISTICS (variants clustered within original images)"]
    so, sf, sc = R["stats_overall"], R["stats_factor"], R["stats_corr"]
    if so is None:
        L.append("   PENDING: run statistical_analysis stage.")
    else:
        for _, r in so.iterrows():
            L.append(f"   {r['metric']}: Wilcoxon p = {_f(r.get('wilcoxon_p'), 4)}, paired t p = {_f(r.get('paired_t_p'), 4)}, "
                     f"Cohen's dz = {_f(r.get('cohens_dz'), 2)}, n originals = {int(r['n_originals'])}")
        if sf is not None and "p_holm" in sf.columns:
            sig = sf[sf["p_holm"] < config.ALPHA]
            L.append(f"   Characteristic effects significant after Holm correction: {len(sig)} of {int(sf['p_holm'].notna().sum())} tests"
                     + ("" if sig.empty else " -> " + "; ".join(f"{r.metric}~{r.factor}" for r in sig.itertuples())))
        if sc is not None and len(sc):
            r = sc[sc["metric"] == "Dice"].head(1)
            if len(r):
                r = r.iloc[0]
                L.append(f"   Dice change vs normalised centroid depth: Spearman rho = {_f(r.get('spearman_rho'), 2)} "
                         f"(cluster CI {_f(r.get('spearman_ci_low'), 2)} to {_f(r.get('spearman_ci_high'), 2)})")
    L += ["", "5. BOUNDARY DISTANCE (Experiment C; pixels / normalised units only, no millimetres)"]
    bd = R["boundary"]
    if bd is None:
        L.append("   PENDING: run boundary_distance stage.")
    else:
        L.append(f"   Min distance: mean {_f(bd['min_dist_px'].mean(), 1)} px (median {_f(bd['min_dist_px'].median(), 1)}); "
                 f"centroid distance: mean {_f(bd['centroid_dist_px'].mean(), 1)} px; normalised centroid depth mean {_f(bd['norm_centroid_dist'].mean(), 2)}")
        c = bd["distance_category"].value_counts()
        L.append("   Categories: " + ", ".join(f"{k} {v}" for k, v in c.items()))
    L += ["", "6. QUADRANT CLASSIFICATION (Experiment B; image-only input)"]
    co = R["clf_overall"]
    if co is None:
        L.append("   PENDING: classifier not trained/evaluated.")
    else:
        r = co.iloc[0]
        L.append(f"   Test images {int(r['n_test_images'])}: accuracy {_f(r['accuracy'], 3)}, macro F1 {_f(r['macro_f1'], 3)}, weighted F1 {_f(r['weighted_f1'], 3)} (chance = 0.25)")
        if config.DEMO_MODE:
            L.append("   NOTE: demo smoke test on a handful of images - NOT a valid performance estimate.")
        info = R["clf_info"] or {}
        L.append(f"   Backbone initial weights: {info.get('weights_used', 'unknown')}")
    L += ["", "7. LIMITATIONS",
          "   - Synthetic objects are composited with a configurable alpha: NOT physically calibrated attenuation.",
          "   - Objects are inserted only inside lung quadrants using ground-truth masks (no tubes/lines/overlap with ribs or heart).",
          "   - Left/right uses the standard display convention (patient right = image left); verify with the laterality panels.",
          "   - Quadrant = lung bounding-box halves, an image-based convention, not an anatomical lobe segmentation.",
          "   - Pixel spacing unknown: all distances in pixels / normalised units."]
    return L


def write_key_findings(R: dict, path: Path) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(key_findings_lines(R)), encoding="utf-8")
    return path
