"""Professionally formatted Excel workbooks (openpyxl): frozen header, filters, widths, number formats, charts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import config
from evaluation.segmentation_evaluation import group_summary, overall_summary
from evaluation.statistical_analysis import METRICS

HEAD_FILL = PatternFill("solid", fgColor="1F4E78")
HEAD_FONT = Font(bold=True, color="FFFFFF")
THIN = Side(style="thin", color="BFBFBF")


def _fmt(col: str, series: pd.Series) -> str | None:
    if not pd.api.types.is_float_dtype(series):
        return None
    c = col.lower()
    if any(k in c for k in ("_px", "dist", "hd95", "centroid", "scale", "radius")):
        return "0.00"
    return "0.0000"


def write_df(wb: Workbook, name: str, df: pd.DataFrame | None, pending_msg: str = "PENDING: this stage has not been run.",
             note: str | None = None, units: dict | None = None):
    """One sheet from a DataFrame. None / empty -> a clearly labelled PENDING sheet (never silently omitted)."""
    ws = wb.create_sheet(name[:31])
    r0 = 1
    if note:
        ws.cell(1, 1, note).font = Font(italic=True, color="7F7F7F")
        r0 = 3
    if df is None or len(df) == 0:
        ws.cell(r0, 1, pending_msg).font = Font(bold=True, color="B22222", size=12)
        ws.column_dimensions["A"].width = 90
        return ws
    df = df.copy()
    cols = list(df.columns)
    for j, c in enumerate(cols, 1):
        label = f"{c} [{units[c]}]" if units and c in units else str(c)
        cell = ws.cell(r0, j, label)
        cell.fill, cell.font = HEAD_FILL, HEAD_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, row in enumerate(df.itertuples(index=False), r0 + 1):
        for j, v in enumerate(row, 1):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                v = None
            elif isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.floating,)):
                v = float(v)
            elif isinstance(v, (np.bool_,)):
                v = bool(v)
            ws.cell(i, j, v)
    for j, c in enumerate(cols, 1):
        f = _fmt(c, df[c])
        if f:
            for i in range(r0 + 1, r0 + 1 + len(df)):
                ws.cell(i, j).number_format = f
        longest = max([len(str(c))] + [len(str(x)) for x in df[c].head(200).tolist()])
        ws.column_dimensions[get_column_letter(j)].width = min(max(11, longest + 2), 48)
    ws.row_dimensions[r0].height = 32
    ws.freeze_panes = ws.cell(r0 + 1, 1)
    ws.auto_filter.ref = f"A{r0}:{get_column_letter(len(cols))}{r0 + len(df)}"
    return ws


def add_bar_chart(ws, title, x_title, y_title, cat_col, val_cols, first_row, last_row, anchor, header_row=None):
    ch = BarChart()
    ch.type, ch.title, ch.height, ch.width = "col", title, 8.5, 16
    ch.x_axis.title, ch.y_axis.title = x_title, y_title
    hr = header_row or first_row - 1
    for vc in val_cols:
        ch.add_data(Reference(ws, min_col=vc, min_row=hr, max_row=last_row), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=cat_col, min_row=first_row, max_row=last_row))
    ch.x_axis.delete = False; ch.y_axis.delete = False
    ws.add_chart(ch, anchor)


def _wide_metric(paired: pd.DataFrame | None, metric: str):
    if paired is None:
        return None
    cols = ["synthetic_id", "original_id", "split", "shape", "size", "opacity", "orientation", "quadrant", "distance_category",
            f"{metric}_original", f"{metric}_modified", f"{metric}_diff"]
    return paired[[c for c in cols if c in paired.columns]]


def export_segmentation_workbook(R: dict, path: Path) -> Path:
    wb = Workbook(); wb.remove(wb.active)
    base, mod, paired = R["baseline"], R["modified"], R["paired"]
    write_df(wb, "1_Original_Metrics", base, "PENDING: run --stage baseline")
    write_df(wb, "2_Modified_Metrics", mod, "PENDING: run --stage modified_segmentation",
             note="Metrics of the modified images vs the ORIGINAL ground-truth lung mask. HD95 in pixels.")
    write_df(wb, "3_Paired_Comparison", paired, "PENDING: needs baseline + modified_segmentation (+ statistical_analysis stage builds this table)",
             note="Difference = Modified - Original. HD95: positive = worse. Dice/IoU/NSD: negative = worse.")
    for k, m in enumerate(METRICS, 4):
        write_df(wb, f"{k}_{m}", _wide_metric(paired, m), "PENDING", units={f"{m}_original": "px" if m == "HD95" else "0-1",
                 f"{m}_modified": "px" if m == "HD95" else "0-1", f"{m}_diff": "px" if m == "HD95" else "0-1"})
    factors = [("8_By_Shape", "shape"), ("9_By_Size", "size"), ("10_By_Opacity", "opacity"), ("11_By_Orientation", "orientation"),
               ("12_By_Quadrant", "quadrant"), ("13_By_Boundary_Distance", "distance_category")]
    for sheet, f in factors:
        if paired is None or f not in paired.columns:
            write_df(wb, sheet, None, "PENDING"); continue
        gs = group_summary(paired, f)
        ws = write_df(wb, sheet, gs, note="CI = 95% cluster bootstrap over ORIGINAL images (variants from one image are not independent).")
        dice = gs[gs["metric"] == "Dice"]
        if len(dice):  # small helper table + chart for Dice
            r = len(gs) + 6
            ws.cell(r - 1, 1, "Chart data: Dice (mean original vs mean modified)").font = Font(bold=True)
            for j, h in enumerate([f, "mean_original", "mean_modified"], 1):
                ws.cell(r, j, h).font = Font(bold=True)
            for i, row in enumerate(dice.itertuples(index=False), r + 1):
                d = row._asdict() if hasattr(row, "_asdict") else {}
                ws.cell(i, 1, str(getattr(row, f))); ws.cell(i, 2, float(row.mean_original)); ws.cell(i, 3, float(row.mean_modified))
            add_bar_chart(ws, f"Dice by {f}", f, "Dice", 1, [2, 3], r + 1, r + len(dice), "N4", header_row=r)
    sf, so, sc = R["stats_factor"], R["stats_overall"], R["stats_corr"]
    ws = write_df(wb, "14_Statistical_Analysis", so, "PENDING: run --stage statistical_analysis",
                  note="Part 1: original vs modified (paired, one mean per ORIGINAL image; mixed model with random intercept per image).")
    if so is not None:
        r = len(so) + 6
        for title, df in (("Part 2: does the change differ between levels of each characteristic? (within-image permutation test, Holm & BH corrected)", sf),
                          ("Part 3: boundary depth vs change (Spearman + cluster CI + mixed-model slope)", sc)):
            if df is None:
                continue
            ws.cell(r, 1, title).font = Font(bold=True, size=12)
            for j, c in enumerate(df.columns, 1):
                cell = ws.cell(r + 1, j, c); cell.fill, cell.font = HEAD_FILL, HEAD_FONT
            for i, row in enumerate(df.itertuples(index=False), r + 2):
                for j, v in enumerate(row, 1):
                    ws.cell(i, j, None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v))
            r += len(df) + 4
    ov = overall_summary(base, paired) if (base is not None and paired is not None) else None
    ws = write_df(wb, "15_Overall_Summary", ov, "PENDING", note=("DEMO RUN - not full-dataset results. " if config.DEMO_MODE else "") + "Mean/SD/median across images; CI clustered by original image.")
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); wb.save(path)
    return path


def _dist(df, col, order=None):
    c = df[col].value_counts()
    if order:
        c = c.reindex(order, fill_value=0)
    out = c.rename_axis(col).reset_index(name="count")
    out["percent"] = out["count"] / out["count"].sum() * 100
    return out


def export_foreign_body_workbook(R: dict, path: Path) -> Path:
    wb = Workbook(); wb.remove(wb.active)
    meta, bd = R["metadata"], R["boundary"]
    write_df(wb, "1_Synthetic_Metadata", meta, "PENDING: run --stage generate_synthetic",
             note="Includes failed placements/QC failures (status column) - nothing silently dropped.")
    ann = None
    if meta is not None:
        ann = meta[["synthetic_id", "original_id", "status", "shape", "size", "opacity", "orientation", "quadrant", "bbox_x_min", "bbox_y_min",
                    "bbox_x_max", "bbox_y_max", "bbox_width_px", "bbox_height_px", "centroid_x", "centroid_y", "area_px", "fb_mask_path"]]
    write_df(wb, "2_Foreign_Body_Annotations", ann, "PENDING", units={"area_px": "px", "centroid_x": "px", "centroid_y": "px"})
    ok = meta[meta["status"] == "ok"] if meta is not None else None
    specs = [("3_Shape_Distribution", "shape", config.SHAPES), ("4_Size_Distribution", "size", list(config.SIZES)),
             ("5_Opacity_Distribution", "opacity", list(config.OPACITIES)), ("6_Orientation_Distribution", "orientation", list(config.ORIENTATIONS)),
             ("7_Quadrant_Distribution", "quadrant", config.QUADRANTS)]
    for sheet, col, order in specs:
        if ok is None:
            write_df(wb, sheet, None, "PENDING"); continue
        d = _dist(ok, col, order)
        ws = write_df(wb, sheet, d)
        add_bar_chart(ws, f"{col} distribution", col, "count", 1, [2], 2, 1 + len(d), "E3")
    write_df(wb, "8_Boundary_Distances", None if bd is None else bd[["synthetic_id", "original_id", "quadrant", "min_dist_px", "centroid_dist_px", "pixel_spacing_mm"] if "quadrant" in bd.columns else ["synthetic_id", "original_id", "min_dist_px", "centroid_dist_px"]],
             "PENDING: run --stage boundary_distance", note="Distances in PIXELS (pixel spacing unknown; no millimetres are reported).",
             units={"min_dist_px": "px", "centroid_dist_px": "px"})
    write_df(wb, "9_Normalised_Distances", None if bd is None else bd[["synthetic_id", "original_id", "lung_inscribed_radius_px", "norm_min_dist", "norm_centroid_dist", "centroid_dist_over_lung_height"]],
             "PENDING", note="Normalised by the inscribed radius of the containing lung (0 = on boundary, 1 = deepest point) or by lung height.")
    cat = None
    if bd is not None:
        c = _dist(bd, "distance_category", ["peripheral", "intermediate", "central", "unknown"])
        cat = c
    ws = write_df(wb, "10_Distance_Categories", cat, "PENDING",
                  note=f"Thresholds on normalised {config.DISTANCE_CATEGORY_BASIS} distance: peripheral <= {config.DISTANCE_CATEGORY_THRESHOLDS[0]}, intermediate <= {config.DISTANCE_CATEGORY_THRESHOLDS[1]}, else central (configurable, not clinically validated).")
    if cat is not None:
        add_bar_chart(ws, "Distance categories", "category", "count", 1, [2], 4, 3 + len(cat), "E3", header_row=3)
        if meta is not None and "quadrant" in meta.columns:
            x = bd.merge(meta[["synthetic_id", "quadrant"]], on="synthetic_id") if "quadrant" not in bd.columns else bd
            ct = pd.crosstab(x["quadrant"], x["distance_category"]).reset_index()
            r = len(cat) + 8
            ws.cell(r - 1, 1, "Quadrant x distance category (counts)").font = Font(bold=True)
            for j, h in enumerate(ct.columns, 1):
                ws.cell(r, j, str(h)).font = Font(bold=True)
            for i, row in enumerate(ct.itertuples(index=False), r + 1):
                for j, v in enumerate(row, 1):
                    ws.cell(i, j, v.item() if hasattr(v, "item") else v)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); wb.save(path)
    return path


def export_classification_workbook(R: dict, path: Path) -> Path:
    wb = Workbook(); wb.remove(wb.active)
    h = R["history"]
    pend = "PENDING: classifier not trained/evaluated yet (python main.py --stage train_classifier / evaluate_classifier)"
    write_df(wb, "1_Training_History", None if h is None else h[[c for c in h.columns if not c.startswith("val_")]], pend)
    write_df(wb, "2_Validation_History", None if h is None else h[[c for c in h.columns if c in ("epoch", "phase") or c.startswith("val_")]], pend)
    write_df(wb, "3_Test_Predictions", R["clf_pred"], pend)
    write_df(wb, "4_Classification_Report", R["clf_report"], pend)
    pc = R["clf_perclass"]
    ws = write_df(wb, "5_Per_Class_PRF", pc, pend)
    if pc is not None:
        add_bar_chart(ws, "Per-class precision / recall / F1", "class", "score", 1, [2, 3, 4], 2, 1 + len(pc), "G3")
    write_df(wb, "6_Confusion_Matrix", R["clf_confusion"], pend)
    write_df(wb, "7_Overall_Metrics", R["clf_overall"], pend,
             note=("SMOKE TEST on sample images - not a valid performance estimate. " if config.DEMO_MODE else ""))
    write_df(wb, "8_Class_Distribution", R["clf_dist"], pend)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); wb.save(path)
    return path
