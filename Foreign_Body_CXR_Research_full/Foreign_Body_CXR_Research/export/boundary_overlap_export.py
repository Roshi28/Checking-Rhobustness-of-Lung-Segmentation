"""Excel workbook + Key_Findings text for the boundary-overlap experiment."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font

import config
from evaluation.segmentation_evaluation import group_summary, overall_summary
from evaluation.statistical_analysis import METRICS
from export.excel_export import add_bar_chart, write_df

README_ROWS = [
    ("Experiment", "Synthetic foreign bodies that CROSS the external lung boundary, at 25%, 50% and 75% overlap with the lung."),
    ("Overlap definition", f"BOUNDARY_FRACTION_MEANS = '{config.BOUNDARY_FRACTION_MEANS}': " +
     ("overlap % = share of the object's area lying INSIDE the lung (25% = mostly outside, 75% = mostly inside)." if config.BOUNDARY_FRACTION_MEANS == "inside"
      else "overlap % = share of the object's area sticking OUT of the lung.")),
    ("Paired design", "Each object (shape/size/opacity/orientation/quadrant) is rendered at every overlap level with the identical patch; only the overlap differs."),
    ("Ground truth", "Metrics compare the model's mask on the modified CXR with the ORIGINAL ground-truth lung mask (never modified)."),
    ("Difference", "Modified - Original. HD95 (pixels): positive = worse. Dice/IoU/NSD: negative = worse."),
    ("NSD tolerance", f"{config.NSD_TOLERANCE_PX:g} px (configurable, not clinically validated). All distances are in pixels (pixel spacing unknown)."),
    ("Opacity", "Synthetic compositing alpha, not calibrated radiographic attenuation."),
    ("Statistics", "Variants of one original image are not independent: per-original aggregation, within-image permutation tests, cluster bootstrap CIs, Holm / BH correction."),
    ("Run mode", "DEMONSTRATION on sample images - not reportable" if config.DEMO_MODE else "Full dataset run"),
]


def _wide(paired, m):
    cols = ["synthetic_id", "original_id", "combo_id", "overlap_pct", "shape", "size", "opacity", "orientation", "quadrant", "boundary_side",
            f"{m}_original", f"{m}_modified", f"{m}_diff"]
    return paired[cols]


def export_workbook(R: dict, path: Path) -> Path:
    wb = Workbook(); wb.remove(wb.active)
    ws = wb.create_sheet("1_Overview")
    for i, (k, v) in enumerate(README_ROWS, 1):
        ws.cell(i, 1, k).font = Font(bold=True); ws.cell(i, 2, v)
    ws.column_dimensions["A"].width = 22; ws.column_dimensions["B"].width = 150
    base, mod, meta, paired, S = R["baseline"], R["modified"], R["meta"], R["paired"], R["stats"]
    write_df(wb, "2_Boundary_Metadata", meta, "PENDING: run boundary_generate", note="Failed placements / QC failures are kept (status column).")
    write_df(wb, "3_Original_Metrics", base, "PENDING: run baseline")
    write_df(wb, "4_Modified_Metrics", mod, "PENDING: run boundary_segmentation")
    write_df(wb, "5_Paired_Comparison", paired, "PENDING: run boundary_statistics", note="Difference = Modified - Original.")
    for k, m in enumerate(METRICS, 6):
        write_df(wb, f"{k}_{m}", None if paired is None else _wide(paired, m), "PENDING")
    def grp(sheet, f):
        if paired is None:
            return write_df(wb, sheet, None, "PENDING")
        gs = group_summary(paired, f)
        w = write_df(wb, sheet, gs, note="CI = 95% cluster bootstrap over original images.")
        d = gs[gs.metric == "Dice"]
        if len(d):
            r = len(gs) + 6
            w.cell(r - 1, 1, "Chart data: Dice").font = Font(bold=True)
            for j, h in enumerate([f, "mean_original", "mean_modified"], 1):
                w.cell(r, j, h).font = Font(bold=True)
            for i, row in enumerate(d.itertuples(index=False), r + 1):
                w.cell(i, 1, str(getattr(row, f))); w.cell(i, 2, float(row.mean_original)); w.cell(i, 3, float(row.mean_modified))
            add_bar_chart(w, f"Dice by {f}", f, "Dice", 1, [2, 3], r + 1, r + len(d), "N4", header_row=r)
    grp("10_By_Overlap", "overlap_pct")
    for k, f in enumerate(["shape", "size", "opacity", "orientation", "quadrant", "boundary_side"], 11):
        grp(f"{k}_By_{f.title()}", f)
    write_df(wb, "17_Stats_vs_Original", None if S is None else S["vs_original"], "PENDING: run boundary_statistics",
             note="Original vs modified, separately for each overlap level (one mean per ORIGINAL image; Holm across levels x metrics).")
    ws = write_df(wb, "18_Stats_Overlap_Effects", None if S is None else S["factor_effects"], "PENDING",
                  note="Within-image permutation tests: does the metric change differ between levels? (Holm and BH corrected)")
    if S is not None:
        r = len(S["factor_effects"]) + 6
        ws.cell(r, 1, "Trends: Spearman (cluster bootstrap CI) between overlap / depth and metric change").font = Font(bold=True)
        for j, c in enumerate(S["trends"].columns, 1):
            ws.cell(r + 1, j, c).font = Font(bold=True)
        for i, row in enumerate(S["trends"].itertuples(index=False), r + 2):
            for j, v in enumerate(row, 1):
                ws.cell(i, j, None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v))
    write_df(wb, "19_Stats_Pairwise_Levels", None if S is None else S["pairwise_levels"], "PENDING", note="Same objects at different overlap: 25 vs 50 vs 75 (Wilcoxon on per-original means, Holm corrected).")
    ov = None
    if base is not None and paired is not None:
        ov = overall_summary(base, paired)
    write_df(wb, "20_Overall_Summary", ov, "PENDING", note="Pooled over all overlap levels.")
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); wb.save(path)
    return path


def _f(x, d=4):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def key_findings(R: dict, path: Path) -> Path:
    base, meta, paired, S = R["baseline"], R["meta"], R["paired"], R["stats"]
    L = ["KEY FINDINGS - foreign bodies CROSSING the lung boundary (25% / 50% / 75% overlap)", "=" * 80,
         ("DEMONSTRATION RUN on sample images - not reportable." if config.DEMO_MODE else "Full-dataset run."),
         f"Overlap meaning: '{config.BOUNDARY_FRACTION_MEANS}' (" + ("% of object area INSIDE the lung" if config.BOUNDARY_FRACTION_MEANS == "inside" else "% of object area OUTSIDE the lung") + ")", ""]
    if meta is None or paired is None or base is None:
        L.append("PENDING: run baseline, boundary_generate, boundary_segmentation, boundary_statistics.")
    else:
        L.append(f"1. DATA: {int((base.status == 'ok').sum())} original CXRs; {len(meta)} images requested; {int((meta.status == 'ok').sum())} inserted OK; "
                 f"{int((meta.status != 'ok').sum())} failed (kept in metadata). Achieved overlap within +/-{config.BOUNDARY_FRACTION_TOLERANCE:.2f} of target.")
        L += ["", "2. METRICS BY OVERLAP LEVEL (mean original -> mean modified; change = modified - original; 95% cluster CI)"]
        for pct, g in paired.groupby("overlap_pct"):
            L.append(f"   Overlap {int(pct)}% (n={len(g)}):")
            for m in METRICS:
                d = g[f"{m}_diff"]
                from evaluation.statistical_analysis import cluster_bootstrap_ci
                lo, hi = cluster_bootstrap_ci(d, g["original_id"], seed=3)
                u = " px" if m == "HD95" else ""
                L.append(f"     {m:<5} {_f(g[f'{m}_original'].mean())} -> {_f(g[f'{m}_modified'].mean())}{u} | change {_f(d.mean())}{u} (CI {_f(lo)} to {_f(hi)}) | median change {_f(d.median())}")
        if S is not None:
            L += ["", "3. STATISTICS"]
            v = S["vs_original"]
            for _, r in v.iterrows():
                L.append(f"   {int(r['overlap_pct'])}% {r['metric']}: Wilcoxon p = {_f(r.get('wilcoxon_p'), 4)} (Holm {_f(r.get('wilcoxon_p_holm'), 4)}), dz = {_f(r.get('cohens_dz'), 2)}")
            fe = S["factor_effects"]; o = fe[fe.factor == "overlap_pct"]
            for _, r in o.iterrows():
                L.append(f"   Overlap-level effect on {r['metric']}: p = {_f(r.get('p_value'), 4)} (Holm {_f(r.get('p_holm'), 4)})")
            tr = S["trends"]; t = tr[(tr.x == "inside_fraction_actual") & (tr.metric == "Dice")]
            if len(t) and "spearman_rho" in t:
                r = t.iloc[0]; L.append(f"   Dice change vs share inside lung: Spearman rho = {_f(r['spearman_rho'], 2)} (cluster CI {_f(r.get('spearman_ci_low'), 2)} to {_f(r.get('spearman_ci_high'), 2)})")
    L += ["", "LIMITATIONS: synthetic compositing (not real attenuation); objects only in lung-adjacent positions defined by the lung mask; quadrant = bounding-box halves;",
          "left/right by standard display convention; pixel spacing unknown (all distances in pixels); significance with many images does not imply a large effect."]
    path = Path(path); path.write_text("\n".join(L), encoding="utf-8")
    return path
