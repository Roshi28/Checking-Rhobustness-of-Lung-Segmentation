"""Presentation_Results_Summary.docx (python-docx): objective, data, results, graphs, statistics, limitations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor

import config
from evaluation.segmentation_evaluation import group_summary, overall_summary
from export.results_loader import run_banner

FACTORS = [("shape", "Shape"), ("size", "Size"), ("opacity", "Opacity"), ("orientation", "Orientation"),
           ("quadrant", "Quadrant / location"), ("distance_category", "Distance from lung boundary")]
FIGS = [("01_dice_original_vs_modified", "Dice: original vs modified"), ("04_nsd_original_vs_modified", "NSD: original vs modified"),
        ("03_hd95_original_vs_modified", "HD95: original vs modified"), ("05_dice_vs_shape", "Dice vs shape"),
        ("09_dice_vs_quadrant", "Dice vs quadrant"), ("10_dice_vs_boundary_distance", "Dice vs boundary distance"),
        ("17_boundary_distance_vs_performance_change", "Boundary distance vs performance change"),
        ("13_classification_confusion_matrix", "Confusion matrix"), ("18_overall_comparison", "Overall comparison")]


def _table(doc, df: pd.DataFrame, digits=4, max_rows=40):
    df = df.head(max_rows)
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
    for j, c in enumerate(df.columns):
        t.rows[0].cells[j].text = str(c)
    for row in df.itertuples(index=False):
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = (f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else ("" if (isinstance(v, float) and not np.isfinite(v)) else str(v)))
    for r in t.rows:
        for c in r.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
    return t


def _pending(doc, msg):
    p = doc.add_paragraph(); r = p.add_run("PENDING: " + msg); r.bold = True; r.font.color.rgb = RGBColor(0xB2, 0x22, 0x22)


def write_report(R: dict, path: Path) -> Path:
    doc = Document()
    doc.add_heading("Synthetic Foreign-Body Insertion and Lung-Segmentation Robustness in Pediatric Chest X-Rays", 0)
    p = doc.add_paragraph(); r = p.add_run(run_banner(R)); r.bold = True; r.font.color.rgb = RGBColor(0xB2, 0x22, 0x22) if config.DEMO_MODE else RGBColor(0, 0, 0)
    base, meta, paired = R["baseline"], R["metadata"], R["paired"]

    doc.add_heading("1. Research objective", 1)
    doc.add_paragraph("To quantify how synthetic foreign bodies inserted into lung fields change the output of an existing MobileNetV2-based lung-segmentation "
                      "model (lung_model.h5), to test whether the quadrant of an inserted object can be classified from the image alone, and to relate "
                      "object distance from the lung boundary to segmentation change.")

    doc.add_heading("2. Dataset and synthetic images", 1)
    n_o = 0 if base is None else int((base["status"] == "ok").sum())
    doc.add_paragraph(f"Dataset root: {config.EFFECTIVE_DATASET_ROOT}. Original images evaluated: {n_o}.")
    if meta is None:
        _pending(doc, "synthetic generation not run.")
    else:
        doc.add_paragraph(f"Synthetic images requested: {len(meta)}; inserted successfully: {int((meta['status'] == 'ok').sum())}; "
                          f"failed (recorded in the metadata workbook): {int((meta['status'] != 'ok').sum())}.")
        doc.add_paragraph("Experimental configuration: shapes " + ", ".join(config.SHAPES) + "; sizes (fraction of lung height) " +
                          ", ".join(f"{k}={v}" for k, v in config.SIZES.items()) + "; compositing opacity " +
                          ", ".join(f"{k}={v}" for k, v in config.OPACITIES.items()) + "; orientations " + ", ".join(config.ORIENTATIONS) +
                          f"; quadrants {', '.join(config.QUADRANTS)}; generation mode '{config.GENERATION_MODE}', seed {config.RANDOM_SEED}, "
                          f"{config.N_VARIANTS_PER_IMAGE} variants per original. Opacity is a synthetic compositing alpha, not calibrated radiographic attenuation.")
    doc.add_paragraph(f"Segmentation settings: CLAHE={config.USE_CLAHE} (clip {config.CLAHE_CLIP}, grid {config.CLAHE_GRID}), input {config.MODEL_INPUT_SIZE}x{config.MODEL_INPUT_SIZE}, "
                      f"threshold {config.SEG_THRESHOLD}, post-processing {config.POSTPROCESS}; identical for original and modified CXRs. "
                      f"NSD tolerance {config.NSD_TOLERANCE_PX:g} px (configurable, not clinically validated).")

    doc.add_heading("3. Segmentation robustness (Experiment A)", 1)
    if base is None or paired is None:
        _pending(doc, "baseline / modified segmentation / statistical stages.")
    else:
        ov = overall_summary(base, paired)
        _table(doc, ov[["metric", "n_original_images", "n_modified_images", "original_mean", "original_sd", "modified_mean", "modified_sd",
                        "mean_diff_modified_minus_original", "ci95_low_diff", "ci95_high_diff"]])
        doc.add_paragraph("Difference = modified - original. For HD95 (pixels) a positive difference means worse boundary error; for Dice, IoU and NSD a negative difference means worse agreement. CIs are cluster bootstrap over original images.")
        doc.add_heading("Results by foreign-body characteristic", 2)
        for f, nm in FACTORS:
            if f in paired.columns:
                doc.add_paragraph(nm, style="Heading 3")
                gs = group_summary(paired, f)
                _table(doc, gs[gs["metric"].isin(["Dice", "HD95"])][[f, "metric", "n_variants", "mean_original", "mean_modified", "mean_diff", "ci95_low_diff", "ci95_high_diff"]])

    doc.add_heading("4. Foreign-body quadrant classification (Experiment B)", 1)
    if R["clf_overall"] is None:
        _pending(doc, "classifier not trained/evaluated.")
    else:
        if config.DEMO_MODE:
            doc.add_paragraph("Smoke test on the sample images only - NOT a valid performance estimate.")
        _table(doc, R["clf_overall"]); _table(doc, R["clf_perclass"]) if R["clf_perclass"] is not None else None
        if R["clf_confusion"] is not None:
            _table(doc, R["clf_confusion"], digits=0)

    doc.add_heading("5. Boundary-distance findings (Experiment C)", 1)
    bd = R["boundary"]
    if bd is None:
        _pending(doc, "boundary_distance stage not run.")
    else:
        doc.add_paragraph(f"Minimum distance to the external lung boundary: mean {bd['min_dist_px'].mean():.1f} px, median {bd['min_dist_px'].median():.1f} px. "
                          f"Centroid distance: mean {bd['centroid_dist_px'].mean():.1f} px. Distances are in pixels / normalised units because pixel spacing is unknown.")
        c = bd["distance_category"].value_counts().rename_axis("category").reset_index(name="count"); _table(doc, c)

    doc.add_heading("6. Statistical significance", 1)
    if R["stats_overall"] is None:
        _pending(doc, "statistical_analysis stage not run.")
    else:
        cols = [c for c in ("metric", "n_originals", "mean_diff", "ci_low_cluster_bootstrap", "ci_high_cluster_bootstrap", "paired_t_p", "wilcoxon_p", "cohens_dz", "rank_biserial_r", "mixed_p") if c in R["stats_overall"].columns]
        _table(doc, R["stats_overall"][cols])
        for t in R["stats_overall"].get("interpretation", []):
            doc.add_paragraph(str(t), style="List Bullet")
        if R["stats_factor"] is not None:
            doc.add_paragraph("Characteristic effects (within-image permutation tests, Holm and Benjamini-Hochberg corrected):")
            cols = [c for c in ("metric", "factor", "n_originals", "test_statistic", "p_value", "p_holm", "p_fdr_bh", "status") if c in R["stats_factor"].columns]
            _table(doc, R["stats_factor"][cols])

    doc.add_heading("7. Figures", 1)
    shown = 0
    for stem, cap in FIGS:
        f = Path(config.GRAPH_DIR) / f"{stem}.png"
        if f.exists():
            doc.add_picture(str(f), width=Inches(6.2)); doc.add_paragraph(cap).italic = True; shown += 1
    if not shown:
        _pending(doc, "graphs not generated (run --stage export_results).")
    for f in sorted(Path(config.GRAPH_DIR).glob("panel_compare_*.png"))[:2]:
        doc.add_picture(str(f), width=Inches(6.4)); doc.add_paragraph("Visual comparison panel")

    doc.add_heading("8. Important observations", 1)
    if paired is not None and base is not None:
        ov = overall_summary(base, paired).set_index("metric")
        doc.add_paragraph(f"Mean Dice changed from {ov.loc['Dice','original_mean']:.4f} to {ov.loc['Dice','modified_mean']:.4f}; mean HD95 from {ov.loc['HD95','original_mean']:.2f} px to {ov.loc['HD95','modified_mean']:.2f} px.", style="List Bullet")
        gs = group_summary(paired, "opacity"); gs = gs[gs["metric"] == "Dice"].sort_values("mean_diff")
        if len(gs):
            doc.add_paragraph(f"Largest mean Dice change by opacity level: {gs.iloc[0]['opacity']} ({gs.iloc[0]['mean_diff']:+.4f}).", style="List Bullet")
    else:
        _pending(doc, "observations need completed experiments.")

    doc.add_heading("9. Limitations", 1)
    for t in ["Synthetic composites are not physically calibrated attenuation and do not model real foreign-body appearance (tubes, coins, buttons, overlap with ribs/heart).",
              "Objects are placed only inside ground-truth lung quadrants; clinically common mediastinal/airway locations are not covered.",
              "Quadrant = bounding-box halves of each lung, using the standard display convention (patient right = image left).",
              "Variants derived from one original image are correlated; analyses are clustered by original image.",
              "Pixel spacing is unknown, so distances and HD95 are in pixels.",
              "Results depend on the existing model's training data; evaluation should use held-out images only."]:
        doc.add_paragraph(t, style="List Bullet")
    if config.DEMO_MODE:
        doc.add_paragraph("This document was produced from a demonstration run on a few sample images; run the full dataset for reportable results.")
    doc.add_heading("10. Conclusions", 1)
    _pending(doc, "conclusions must be drawn from the full-dataset run." ) if config.DEMO_MODE else doc.add_paragraph("See Section 3-6; conclusions follow the reported statistics only.")
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); doc.save(path)
    return path
