"""Stages of the boundary-overlap experiment:
boundary_generate -> boundary_segmentation -> boundary_statistics -> boundary_export   (boundary_all runs baseline + all four)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config
import pipeline
from data.dataset_loader import load_pair, stable_seed
from evaluation import boundary_overlap_evaluation as bo
from evaluation import segmentation_evaluation as se
from synthetic.boundary_generator import generate_boundary_for_image
from utils.image_utils import imread_gray, imread_mask
from utils.io_utils import append_rows, read_csv_if_exists
from utils.logging_utils import get_logger, progress

log = get_logger("boundary")
A = pipeline.A
META, MODM, PAIRED = "boundary_synthetic_metadata.csv", "boundary_modified_metrics.csv", "boundary_paired_results.csv"


def stage_boundary_generate(args):
    pairs = pipeline.get_pairs(config.generate_splits(), args.max_images)
    combos = args.n_variants or config.BOUNDARY_COMBOS_PER_IMAGE
    fr = config.BOUNDARY_OVERLAP_FRACTIONS
    per_image = combos * len(fr)
    done = read_csv_if_exists(A(META))
    counts = done.groupby("original_id").size().to_dict() if done is not None else {}
    for p in progress(pairs, "boundary generation"):
        if counts.get(p.image_id, 0) >= per_image:
            continue
        gray, lung = load_pair(p)
        rows = generate_boundary_for_image(p.image_id, p.split, p.category, gray, lung, combos, fr, stable_seed(p.image_id, "boundary", combos),
                                           config.BOUNDARY_IMG_DIR, config.BOUNDARY_MASK_DIR)
        append_rows(A(META), rows)
    meta = pd.read_csv(A(META))
    log.info("boundary metadata rows: %d | status %s | per overlap %s", len(meta), meta.status.value_counts().to_dict(),
             meta[meta.status == "ok"].groupby("overlap_pct").size().to_dict())
    if (meta.status != "ok").any():
        log.warning("failures (kept, with reason): %s", meta.loc[meta.status != "ok", "failure_reason"].value_counts().head(5).to_dict())


def stage_boundary_segmentation(args):
    from models.lung_segmentation import LungSegmenter
    pipeline.require("boundary_segmentation", A(META))
    meta = pd.read_csv(A(META)); meta = meta[meta["split"].isin(config.eval_splits())]
    pairs = {p.image_id: p for p in pipeline.get_pairs(config.eval_splits(), None)}
    meta = meta[meta["original_id"].isin(pairs)]
    se.run_modified(LungSegmenter(), meta, pairs, A(MODM), config.BOUNDARY_PRED_DIR)


def stage_boundary_statistics(args):
    pipeline.require("boundary_statistics", A("baseline_metrics.csv"), A(MODM), A(META))
    base, mod, meta = (pd.read_csv(A(f)) for f in ("baseline_metrics.csv", MODM, META))
    paired = bo.build_paired(base, mod, meta)
    paired.to_csv(A(PAIRED), index=False)
    res = bo.run_all(paired)
    for k, df in res.items():
        df.to_csv(A(f"boundary_stats_{k}.csv"), index=False)
    log.info("paired rows: %d from %d originals", len(paired), paired.original_id.nunique())
    log.info("mean metric change by overlap:\n%s", paired.groupby("overlap_pct")[[f"{m}_diff" for m in bo.METRICS]].mean().round(4).to_string())


def _load():
    R = {"baseline": read_csv_if_exists(A("baseline_metrics.csv")), "modified": read_csv_if_exists(A(MODM)),
         "meta": read_csv_if_exists(A(META)), "paired": read_csv_if_exists(A(PAIRED))}
    stats = {k: read_csv_if_exists(A(f"boundary_stats_{k}.csv")) for k in ("vs_original", "factor_effects", "trends", "pairwise_levels")}
    R["stats"] = stats if all(v is not None for v in stats.values()) else None
    return R


def _panels(R, n_each=3):
    P, M = R["paired"], R["meta"].set_index("synthetic_id")
    pairs = {p.image_id: p for p in pipeline.get_pairs(None, None)}
    from visualization import boundary_overlap_plots as bp
    d = P.pivot_table(index=["original_id", "combo_id"], columns="overlap_pct", values="Dice_diff")
    d = d.dropna()
    if d.empty:
        return
    worst = d.min(axis=1).nsmallest(n_each).index.tolist()
    rnd = d.sample(min(n_each, len(d)), random_state=config.RANDOM_SEED).index.tolist()
    for oid, k in dict.fromkeys(worst + rnd):
        gray, gt = load_pair(pairs[oid]); items = []
        for pct in sorted(P.overlap_pct.unique()):
            sid = P[(P.original_id == oid) & (P.combo_id == k) & (P.overlap_pct == pct)].synthetic_id.iloc[0]
            r = M.loc[sid]; pr = P.set_index("synthetic_id").loc[sid]
            mod = imread_gray(r["image_path"]); fb, _ = imread_mask(r["fb_mask_path"], gt.shape)
            pred = imread_gray(Path(config.BOUNDARY_PRED_DIR) / "modified" / r["split"] / f"{sid}_pred.png") > 127
            items.append(dict(label=f"{int(pct)}% overlap ({sid})", mod=mod, fb=fb, gt=gt, pred=pred,
                              text=f"{r['shape']}, {r['size']}, {r['opacity']}, side: {r['boundary_side']}\nDice {pr['Dice_original']:.3f} -> {pr['Dice_modified']:.3f} | HD95 {pr['HD95_original']:.1f} -> {pr['HD95_modified']:.1f} px"))
        bp.triplet_panel(items, f"{oid}, object #{k}: same object at 25% / 50% / 75% overlap with the lung", f"panel_{oid}_obj{k:02d}")


def stage_boundary_export(args):
    from export import boundary_overlap_export as ex
    from visualization import boundary_overlap_plots as bp
    R = _load()
    if R["paired"] is None and all(R[k] is not None for k in ("baseline", "modified", "meta")):
        stage_boundary_statistics(args); R = _load()
    if R["paired"] is not None:
        bp.metrics_by_overlap(R["paired"], R["baseline"]); bp.change_by_overlap(R["paired"]); bp.heatmaps(R["paired"])
        bp.metric_vs_overlap_lines(R["paired"]); bp.overall(R["paired"], R["baseline"]); _panels(R)
    if R["meta"] is not None:
        bp.achieved_fraction(R["meta"])
    out = Path(config.EXCEL_DIR)
    if (out / "Boundary_Overlap_Results.xlsx").exists():
        log.warning("overwriting existing Boundary_Overlap_Results.xlsx")
    log.info("wrote %s", ex.export_workbook(R, out / "Boundary_Overlap_Results.xlsx"))
    log.info("wrote %s", ex.key_findings(R, Path(config.REPORT_DIR) / "Boundary_Overlap_Key_Findings.txt"))


BOUNDARY_STAGES = {"boundary_generate": stage_boundary_generate, "boundary_segmentation": stage_boundary_segmentation,
                   "boundary_statistics": stage_boundary_statistics, "boundary_export": stage_boundary_export}
BOUNDARY_ORDER = ["baseline"] + list(BOUNDARY_STAGES)
pipeline.STAGES.update(BOUNDARY_STAGES)
pipeline.NEEDS_TF.add("boundary_segmentation")
pipeline.OUTPUTS.update({"boundary_generate": [META], "boundary_segmentation": [MODM], "boundary_statistics": [PAIRED] +
                         [f"boundary_stats_{k}.csv" for k in ("vs_original", "factor_effects", "trends", "pairwise_levels")]})
