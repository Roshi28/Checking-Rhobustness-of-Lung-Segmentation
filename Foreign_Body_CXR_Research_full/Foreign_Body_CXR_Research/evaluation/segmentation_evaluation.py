"""Experiment A - lung-segmentation robustness. Runs the SAME model/preprocessing/threshold on original and
modified CXRs and compares both with the ORIGINAL ground-truth lung mask. Resumable (appends CSV rows per batch)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config
from data.dataset_loader import Pair, load_pair
from evaluation import segmentation_metrics as sm
from evaluation.statistical_analysis import cluster_bootstrap_ci, METRICS, FACTORS
from utils.image_utils import imread_gray, imwrite, mask_to_uint8, imread_mask
from utils.io_utils import append_rows, read_csv_if_exists
from utils.logging_utils import get_logger, progress

log = get_logger("seg_eval")


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def run_baseline(segmenter, pairs: list[Pair], csv_path: Path, pred_dir: Path) -> pd.DataFrame:
    done = read_csv_if_exists(csv_path)
    done_ids = set(done["image_id"]) if done is not None else set()
    todo = [p for p in pairs if p.image_id not in done_ids]
    log.info("baseline: %d originals (%d already done)", len(pairs), len(done_ids))
    for batch in progress(list(_chunks(todo, config.SEG_BATCH_SIZE)), "baseline batches"):
        data = []
        for p in batch:
            try:
                data.append((p,) + load_pair(p))
            except Exception as e:
                append_rows(csv_path, [dict(image_id=p.image_id, split=p.split, category=p.category, status=f"failed: {e}")])
        if not data:
            continue
        preds = segmenter.segment_images([d[1] for d in data])
        rows = []
        for (p, g, gt), pred in zip(data, preds):
            imwrite(Path(pred_dir) / "original" / p.split / f"{p.image_id}_pred.png", mask_to_uint8(pred))
            rows.append(dict(image_id=p.image_id, split=p.split, category=p.category, status="ok",
                             pred_foreground_px=int(pred.sum()), gt_foreground_px=int(gt.sum()), **sm.compute_all(gt, pred)))
        append_rows(csv_path, rows)
    return pd.read_csv(csv_path)


def run_modified(segmenter, meta: pd.DataFrame, pairs_by_id: dict, csv_path: Path, pred_dir: Path) -> pd.DataFrame:
    done = read_csv_if_exists(csv_path)
    done_ids = set(done["synthetic_id"]) if done is not None else set()
    meta = meta[meta["status"] == "ok"]
    meta = meta[~meta["synthetic_id"].isin(done_ids)]
    log.info("modified: %d synthetic images to segment (%d already done)", len(meta), len(done_ids))
    recs = meta.to_dict("records")
    gt_cache = {}
    for batch in progress(list(_chunks(recs, config.SEG_BATCH_SIZE)), "modified batches"):
        imgs, gts = [], []
        for r in batch:
            img = imread_gray(r["image_path"])
            oid = r["original_id"]
            if oid not in gt_cache:                         # tiny cache: only the current originals
                if len(gt_cache) > 64:
                    gt_cache.clear()
                gt_cache[oid] = load_pair(pairs_by_id[oid])[1]
            imgs.append(img); gts.append(gt_cache[oid])
        preds = segmenter.segment_images(imgs)
        rows = []
        for r, gt, pred in zip(batch, gts, preds):
            imwrite(Path(pred_dir) / "modified" / r["split"] / f"{r['synthetic_id']}_pred.png", mask_to_uint8(pred))
            rows.append(dict(synthetic_id=r["synthetic_id"], original_id=r["original_id"], split=r["split"], status="ok",
                             pred_foreground_px=int(pred.sum()), **sm.compute_all(gt, pred)))
        append_rows(csv_path, rows)
    return pd.read_csv(csv_path)


def build_paired_table(baseline: pd.DataFrame, modified: pd.DataFrame, meta: pd.DataFrame, bd: pd.DataFrame | None) -> pd.DataFrame:
    """One row per modified image: attributes + original/modified/difference for every metric.
    Difference = Modified - Original. (HD95: positive = worse boundary error.)"""
    base = baseline[baseline["status"] == "ok"].set_index("image_id")
    t = modified[modified["status"] == "ok"].copy()
    keep = ["synthetic_id", "shape", "size", "opacity", "orientation", "quadrant", "min_dist_to_lung_boundary_px",
            "centroid_dist_to_lung_boundary_px", "area_px", "alpha"]
    t = t.merge(meta[keep], on="synthetic_id", how="left")
    if bd is not None:
        bcols = ["synthetic_id", "norm_min_dist", "norm_centroid_dist", "distance_category", "centroid_dist_over_lung_height"]
        t = t.merge(bd[bcols], on="synthetic_id", how="left")
    else:
        t["norm_min_dist"] = np.nan; t["norm_centroid_dist"] = np.nan; t["distance_category"] = "unknown"
    out = t[["synthetic_id", "original_id", "split"] + keep[1:] + ["norm_min_dist", "norm_centroid_dist", "distance_category"]].copy()
    for m in METRICS:
        out[f"{m}_original"] = t["original_id"].map(base[m])
        out[f"{m}_modified"] = t[m].values
        out[f"{m}_diff"] = out[f"{m}_modified"] - out[f"{m}_original"]
    out["empty_mask_case_modified"] = t["empty_mask_case"].values
    return out


def group_summary(paired: pd.DataFrame, factor: str) -> pd.DataFrame:
    """Per level of `factor` and metric: n, mean/SD/median of original, modified, difference + cluster-bootstrap CI of the mean difference."""
    rows = []
    for level, g in paired.groupby(factor, dropna=False, sort=True):
        for m in METRICS:
            sub = g.dropna(subset=[f"{m}_original", f"{m}_modified"])
            d = sub[f"{m}_diff"]
            lo, hi = cluster_bootstrap_ci(d, sub["original_id"], seed=7) if len(sub) else (np.nan, np.nan)
            rows.append({factor: level, "metric": m, "n_variants": len(sub), "n_original_images": sub["original_id"].nunique(),
                         "mean_original": sub[f"{m}_original"].mean(), "mean_modified": sub[f"{m}_modified"].mean(),
                         "sd_modified": sub[f"{m}_modified"].std(ddof=1), "median_modified": sub[f"{m}_modified"].median(),
                         "mean_diff": d.mean(), "sd_diff": d.std(ddof=1), "median_diff": d.median(),
                         "ci95_low_diff": lo, "ci95_high_diff": hi})
    return pd.DataFrame(rows)


def overall_summary(baseline: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    b = baseline[baseline["status"] == "ok"]
    for m in METRICS:
        d = paired[f"{m}_diff"]
        lo, hi = cluster_bootstrap_ci(d, paired["original_id"], seed=11)
        rows.append({"metric": m, "n_original_images": len(b), "n_modified_images": int(paired[f"{m}_modified"].notna().sum()),
                     "original_mean": b[m].mean(), "original_sd": b[m].std(ddof=1), "original_median": b[m].median(),
                     "modified_mean": paired[f"{m}_modified"].mean(), "modified_sd": paired[f"{m}_modified"].std(ddof=1),
                     "modified_median": paired[f"{m}_modified"].median(),
                     "mean_diff_modified_minus_original": d.mean(), "ci95_low_diff": lo, "ci95_high_diff": hi,
                     "note": "HD95 in pixels (positive diff = worse)" if m == "HD95" else "higher is better"})
    return pd.DataFrame(rows)
