"""Stage implementations. main.py only parses the command line and calls run_stage()."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config
from data.dataset_loader import scan_dataset, validate_pairs, load_pair, assign_group_splits, stable_seed
from data.lung_regions import split_lungs
from evaluation import segmentation_evaluation as se
from evaluation import statistical_analysis as sa
from evaluation.boundary_distance import measure_boundary_distance
from synthetic.generator import generate_for_image
from utils.image_utils import imread_gray, imread_mask
from utils.io_utils import append_rows, read_csv_if_exists, write_json
from utils.logging_utils import get_logger, progress
from utils.stage_state import is_complete, mark

log = get_logger("pipeline")
A = lambda name: Path(config.ANNOT_DIR) / name   # noqa: E731


class StageInputError(RuntimeError):
    pass


def require(stage: str, *paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise StageInputError(f"Stage '{stage}' needs these inputs first (run the earlier stage): " + ", ".join(missing))


def get_pairs(splits=None, max_images=None):
    pairs, issues = scan_dataset()
    errs = issues[issues["severity"] == "ERROR"] if len(issues) else issues
    if len(errs):
        log.warning("%d dataset ERRORS (see validate_dataset). Examples:\n%s", len(errs), errs.head(5).to_string())
    if splits:
        pairs = [p for p in pairs if p.split in splits]
    limit = max_images or (config.DEMO_MAX_IMAGES if config.DEMO_MODE else None)
    if limit:
        pairs = pairs[:limit]
    if not pairs:
        raise StageInputError(f"No image/mask pairs found under {config.EFFECTIVE_DATASET_ROOT} for splits {splits}. "
                              "Edit DATASET_ROOT in config.py (or set FBX_DATASET_ROOT) and run --stage validate_dataset.")
    return pairs


# ------------------------------------------------------------------ stages
def stage_inspect_model(args):
    from models.lung_segmentation import inspect_model, recover_preprocessing_from_script, load_lung_model
    from data.preprocessing import preprocess_for_segmentation, postprocess_prediction
    from evaluation.segmentation_metrics import dice
    info = inspect_model()
    info["preprocessing_evidence_from_training_script"] = recover_preprocessing_from_script()
    # empirical check on available labelled pairs: which preprocessing reproduces good Dice?
    try:
        pairs = get_pairs(config.eval_splits() if not config.DEMO_MODE else None, 10)
        model = load_lung_model()
        res = {}
        for name, clahe in (("with_CLAHE (as in training script)", True), ("without_CLAHE", False)):
            ds = []
            for p in pairs:
                g, gt = load_pair(p)
                prob = model.predict(preprocess_for_segmentation(g, use_clahe=clahe)[None], verbose=0)[0, ..., 0]
                ds.append(dice(gt, postprocess_prediction(prob, out_hw=g.shape)))
            res[name] = {"n_images": len(ds), "mean_dice": float(np.mean(ds))}
        info["empirical_preprocessing_check"] = res
    except Exception as e:
        info["empirical_preprocessing_check"] = f"skipped: {e}"
    write_json(Path(config.REPORT_DIR) / "model_inspection.json", info)
    log.info("MODEL INSPECTION\n%s", pd.Series({k: v for k, v in info.items() if k not in ("layer_type_counts", "checks", "preprocessing_evidence_from_training_script", "empirical_preprocessing_check")}).to_string())
    log.info("checks: %s", info["checks"])
    log.info("preprocessing evidence: %s", info["preprocessing_evidence_from_training_script"])
    log.info("empirical preprocessing check: %s", info["empirical_preprocessing_check"])
    if not all(info["checks"].values()):
        log.warning("Some expected model properties did NOT match the brief - see model_inspection.json")


def stage_validate_dataset(args):
    pairs, issues = scan_dataset()
    log.info("found %d pairs; %d scan issues", len(pairs), len(issues))
    val = validate_pairs(pairs if not config.DEMO_MODE else pairs[:config.DEMO_MAX_IMAGES])
    val.to_csv(A("dataset_validation.csv"), index=False)
    issues.to_csv(A("dataset_scan_issues.csv"), index=False)
    if len(val):
        log.info("validation status counts: %s", val["status"].value_counts().to_dict())
        log.info("pairs per split: %s", val.groupby("split").size().to_dict())
    if len(issues):
        log.warning("issues:\n%s", issues.head(20).to_string())
    if not pairs:
        raise StageInputError("No pairs found - fix config.py paths.")


def stage_baseline(args):
    from models.lung_segmentation import LungSegmenter
    pairs = get_pairs(config.eval_splits(), args.max_images)
    se.run_baseline(LungSegmenter(), pairs, A("baseline_metrics.csv"), config.PRED_DIR)


def stage_generate_synthetic(args):
    from visualization.image_visualization import insertion_panel, laterality_panel
    pairs = get_pairs(config.generate_splits(), args.max_images)
    n = args.n_variants or config.N_VARIANTS_PER_IMAGE
    mode = args.gen_mode or config.GENERATION_MODE
    done = read_csv_if_exists(A("synthetic_metadata.csv"))
    counts = done.groupby("original_id").size().to_dict() if done is not None else {}
    panel_dir = Path(config.GRAPH_DIR) / "insertion_panels"
    n_panels = len(list(panel_dir.glob("*.png"))) if panel_dir.exists() else 0
    for p in progress(pairs, "generating synthetic"):
        if counts.get(p.image_id, 0) >= n:
            continue
        gray, lung = load_pair(p)
        if p.image_id in {q.image_id for q in pairs[:3]}:
            laterality_panel(gray, lung, f"laterality_check_{p.image_id}", Path(config.GRAPH_DIR) / "laterality_checks")
        rows = generate_for_image(p.image_id, p.split, p.category, gray, lung, n, mode, stable_seed(p.image_id, mode, n),
                                  config.SYNTH_IMG_DIR, config.SYNTH_MASK_DIR)
        append_rows(A("synthetic_metadata.csv"), rows)
        for r in [r for r in rows if r["status"] == "ok"][: max(0, min(2, config.SAVE_INSERTION_PANELS - n_panels))]:
            mod = imread_gray(r["image_path"]); fb, _ = imread_mask(r["fb_mask_path"])
            insertion_panel(gray, fb, lung, mod, f"{r['synthetic_id']}: {r['shape']}, {r['size']}, {r['opacity']} opacity, {r['orientation']}, {r['quadrant']}",
                            f"insertion_{r['synthetic_id']}", panel_dir)
            n_panels += 1
    meta = pd.read_csv(A("synthetic_metadata.csv"))
    log.info("metadata rows: %d | status: %s", len(meta), meta["status"].value_counts().to_dict())
    if (meta["status"] != "ok").any():
        log.warning("Some insertions failed (kept in metadata with a failure_reason): %s", meta.loc[meta['status'] != 'ok', 'failure_reason'].value_counts().head(5).to_dict())


def stage_modified_segmentation(args):
    from models.lung_segmentation import LungSegmenter
    require("modified_segmentation", A("synthetic_metadata.csv"))
    meta = pd.read_csv(A("synthetic_metadata.csv"))
    meta = meta[meta["split"].isin(config.eval_splits())]
    pairs = {p.image_id: p for p in get_pairs(config.eval_splits(), None)}
    meta = meta[meta["original_id"].isin(pairs)]
    se.run_modified(LungSegmenter(), meta, pairs, A("modified_metrics.csv"), config.PRED_DIR)


def stage_boundary_distance(args):
    require("boundary_distance", A("synthetic_metadata.csv"))
    meta = pd.read_csv(A("synthetic_metadata.csv")); meta = meta[meta["status"] == "ok"]
    done = read_csv_if_exists(A("boundary_distances.csv"))
    done_ids = set(done["synthetic_id"]) if done is not None else set()
    pairs = {p.image_id: p for p in get_pairs(config.generate_splits(), None)}
    cache = {}
    for r in progress(meta[~meta["synthetic_id"].isin(done_ids)].to_dict("records"), "boundary distance"):
        if r["original_id"] not in pairs:
            continue
        if r["original_id"] not in cache:
            if len(cache) > 32:
                cache.clear()
            cache[r["original_id"]] = load_pair(pairs[r["original_id"]])[1]
        fb, _ = imread_mask(r["fb_mask_path"], cache[r["original_id"]].shape)
        m = measure_boundary_distance(cache[r["original_id"]], fb)
        append_rows(A("boundary_distances.csv"), [dict(synthetic_id=r["synthetic_id"], original_id=r["original_id"], split=r["split"],
                                                       quadrant=r["quadrant"], **m,
                                                       consistent_with_generation_metadata=bool(abs(m["min_dist_px"] - r["min_dist_to_lung_boundary_px"]) < 1e-6))])
    bd = pd.read_csv(A("boundary_distances.csv"))
    log.info("boundary distances: %d rows, categories %s", len(bd), bd["distance_category"].value_counts().to_dict())


def stage_train_classifier(args):
    """Independent stage: needs only the synthetic images + classifier_manifest.csv (so it can run on Colab)."""
    from models import quadrant_classifier as qc
    mpath = A("classifier_manifest.csv")
    if mpath.exists() and not args.force:
        manifest = pd.read_csv(mpath)
        log.info("using existing classifier manifest (%d rows)", len(manifest))
    else:
        require("train_classifier", A("synthetic_metadata.csv"))
        meta = pd.read_csv(A("synthetic_metadata.csv"))
        ok = meta[meta["status"] == "ok"]
        if config.DEMO_MODE or ok["split"].nunique() < 3:
            # no train/val/test folders -> leakage-safe split BY ORIGINAL IMAGE / patient group
            pair_groups = {p.image_id: p.group_id for p in get_pairs(None, None)}
            groups = ok["original_id"].map(lambda o: pair_groups.get(o, o))
            gmap = assign_group_splits(sorted(set(groups)), config.CLASSIFIER_SPLIT_RATIOS)
            smap = {o: gmap[pair_groups.get(o, o)] for o in ok["original_id"].unique()}
            manifest = qc.build_manifest(meta, smap)
        else:
            manifest = qc.build_manifest(meta)
        manifest.to_csv(mpath, index=False)
    qc.check_no_group_leakage(manifest)
    log.info("classifier manifest split sizes: %s", manifest["split"].value_counts().to_dict())
    if args.manifest_only:
        log.info("--manifest-only: manifest written, training postponed (run later on CPU or Colab).")
        return "postponed"
    qc.train(manifest, config.OUTPUT_ROOT, config.CLF_DIR, epochs=args.epochs, batch=args.batch_size, weights=args.classifier_weights)


def stage_evaluate_classifier(args):
    from models import quadrant_classifier as qc
    from evaluation import classification_evaluation as ce
    require("evaluate_classifier", A("classifier_manifest.csv"), Path(config.CLF_DIR) / "quadrant_classifier.keras")
    manifest = pd.read_csv(A("classifier_manifest.csv"))
    model = qc.load_trained(config.CLF_DIR)
    pred = ce.predict_split(model, manifest, "test", config.OUTPUT_ROOT, args.batch_size or config.CLASSIFIER_BATCH_SIZE)
    if pred.empty:
        raise StageInputError("Test split of the classifier manifest is empty.")
    res = ce.compute_metrics(pred)
    pred.to_csv(A("classifier_predictions.csv"), index=False)
    res["report"].to_csv(A("classification_report.csv"), index=False)
    res["per_class"].to_csv(A("classifier_per_class.csv"), index=False)
    res["confusion"].reset_index().rename(columns={"index": "true \\ predicted"}).to_csv(A("classifier_confusion_matrix.csv"), index=False)
    res["overall"].to_csv(A("classifier_overall.csv"), index=False)
    ce.class_distribution(manifest).to_csv(A("classifier_class_distribution.csv"), index=False)
    log.info("classifier test metrics:\n%s", res["overall"].round(4).to_string())


def stage_statistical_analysis(args):
    require("statistical_analysis", A("baseline_metrics.csv"), A("modified_metrics.csv"), A("synthetic_metadata.csv"))
    base, mod, meta = (pd.read_csv(A(f)) for f in ("baseline_metrics.csv", "modified_metrics.csv", "synthetic_metadata.csv"))
    bd = read_csv_if_exists(A("boundary_distances.csv"))
    if bd is None:
        log.warning("boundary_distances.csv missing: distance analyses will be empty (run --stage boundary_distance).")
    paired = se.build_paired_table(base, mod, meta, bd)
    paired.to_csv(A("paired_results.csv"), index=False)
    res = sa.run_all(paired)
    for k, df in res.items():
        df.to_csv(A(f"stats_{k}.csv"), index=False)
    log.info("paired results: %d rows from %d originals", len(paired), paired["original_id"].nunique())
    log.info("overall paired tests:\n%s", res["overall_paired"][["metric", "n_originals", "mean_diff", "wilcoxon_p", "paired_t_p"]].round(4).to_string())


def stage_export_results(args):
    from export.results_loader import load_results
    from export import excel_export as ex
    from export.report_export import write_report
    from export.presentation_summary import write_key_findings
    from visualization import plots as pl
    from visualization.image_visualization import segmentation_comparison_panel
    R = load_results()
    if R["paired"] is None and all(R[k] is not None for k in ("baseline", "modified", "metadata")):
        log.info("building paired table / statistics first")
        stage_statistical_analysis(args); R = load_results()
    G = Path(config.GRAPH_DIR)
    if (R["paired"] is not None) and R["baseline"] is not None:
        P, B = R["paired"], R["baseline"]
        for i, m in enumerate(["Dice", "IoU", "HD95", "NSD"], 1):
            pl.paired_comparison(P, B, m, f"{i:02d}_{m.lower()}_original_vs_modified")
        for i, (f, nm) in enumerate([("shape", "shape"), ("size", "size"), ("opacity", "opacity"), ("orientation", "orientation"),
                                     ("quadrant", "quadrant"), ("distance_category", "boundary_distance")], 5):
            if f in P.columns and P[f].notna().any():
                pl.factor_box(P, B, "Dice", f, f"{i:02d}_dice_vs_{nm}")
        pl.factor_grid(P, "HD95", "11_hd95_vs_characteristics"); pl.factor_grid(P, "NSD", "12_nsd_vs_characteristics")
        pl.distance_vs_change(P, "17_boundary_distance_vs_performance_change")
        pl.overall_comparison(se.overall_summary(B, P), R["clf_overall"], "18_overall_comparison")
    else:
        pl.pending_figure("01_dice_original_vs_modified", "Segmentation comparisons", "run baseline, modified_segmentation, statistical_analysis")
    if R["clf_confusion"] is not None:
        pl.confusion_matrix_plot(R["clf_confusion"].set_index(R["clf_confusion"].columns[0]), "13_classification_confusion_matrix")
    else:
        pl.pending_figure("13_classification_confusion_matrix", "Confusion matrix", "classifier not evaluated")
    if R["history"] is not None:
        pl.training_curves(R["history"], "14_classifier_training_validation_curves")
    else:
        pl.pending_figure("14_classifier_training_validation_curves", "Classifier curves", "classifier not trained")
    if R["metadata"] is not None:
        pl.quadrant_distribution(R["metadata"], "15_foreign_body_quadrant_distribution")
    if R["boundary"] is not None:
        pl.distance_distribution(R["boundary"], "16_foreign_body_distance_distribution")
    _comparison_panels(R, segmentation_comparison_panel)
    out = Path(config.EXCEL_DIR)
    for f in ("Segmentation_Results.xlsx", "Foreign_Body_Analysis.xlsx", "Classification_Results.xlsx"):
        if (out / f).exists():
            log.warning("overwriting existing workbook %s (previous export replaced)", f)
    log.info("wrote %s", ex.export_segmentation_workbook(R, out / "Segmentation_Results.xlsx"))
    log.info("wrote %s", ex.export_foreign_body_workbook(R, out / "Foreign_Body_Analysis.xlsx"))
    log.info("wrote %s", ex.export_classification_workbook(R, out / "Classification_Results.xlsx"))
    log.info("wrote %s", write_report(R, Path(config.REPORT_DIR) / "Presentation_Results_Summary.docx"))
    log.info("wrote %s", write_key_findings(R, Path(config.REPORT_DIR) / "Key_Findings.txt"))


def _comparison_panels(R, panel_fn, n_each=3):
    if R["paired"] is None or R["boundary"] is None:
        return
    P = R["paired"].dropna(subset=["Dice_diff"])
    if P.empty:
        return
    pick = list(P.nsmallest(n_each, "Dice_diff")["synthetic_id"]) + list(P.sample(min(n_each, len(P)), random_state=config.RANDOM_SEED)["synthetic_id"])
    pairs = {p.image_id: p for p in get_pairs(None, None)}
    meta = R["metadata"].set_index("synthetic_id"); bd = R["boundary"].set_index("synthetic_id")
    for sid in dict.fromkeys(pick):
        r = meta.loc[sid]
        if r["original_id"] not in pairs:
            continue
        gray, gt = load_pair(pairs[r["original_id"]])
        sp = r["split"]
        po = imread_gray(Path(config.PRED_DIR) / "original" / sp / f"{r['original_id']}_pred.png") > 127
        pm = imread_gray(Path(config.PRED_DIR) / "modified" / sp / f"{sid}_pred.png") > 127
        mod = imread_gray(r["image_path"]); fb, _ = imread_mask(r["fb_mask_path"])
        d = P.set_index("synthetic_id").loc[sid]
        panel_fn(gray, gt, po, fb, mod, pm, (r["centroid_x"], r["centroid_y"]),
                 (bd.loc[sid, "centroid_nearest_boundary_x"], bd.loc[sid, "centroid_nearest_boundary_y"]),
                 f"{sid} | {r['shape']}, {r['size']}, {r['opacity']}, {r['orientation']}, {r['quadrant']} | Dice {d['Dice_original']:.3f} -> {d['Dice_modified']:.3f}",
                 f"panel_compare_{sid}", Path(config.GRAPH_DIR))


STAGES = {
    "inspect_model": stage_inspect_model, "validate_dataset": stage_validate_dataset, "baseline": stage_baseline,
    "generate_synthetic": stage_generate_synthetic, "modified_segmentation": stage_modified_segmentation,
    "boundary_distance": stage_boundary_distance, "train_classifier": stage_train_classifier,
    "evaluate_classifier": stage_evaluate_classifier, "statistical_analysis": stage_statistical_analysis,
    "export_results": stage_export_results,
}
ORDER = list(STAGES)
NEEDS_TF = {"inspect_model", "baseline", "modified_segmentation", "train_classifier", "evaluate_classifier"}
OUTPUTS = {  # files removed by --force so the stage restarts cleanly
    "baseline": ["baseline_metrics.csv"], "generate_synthetic": ["synthetic_metadata.csv"], "modified_segmentation": ["modified_metrics.csv"],
    "boundary_distance": ["boundary_distances.csv"], "train_classifier": ["classifier_manifest.csv", "training_history.csv"],
    "evaluate_classifier": ["classifier_predictions.csv", "classification_report.csv", "classifier_per_class.csv", "classifier_confusion_matrix.csv", "classifier_overall.csv", "classifier_class_distribution.csv"],
    "statistical_analysis": ["paired_results.csv", "stats_overall_paired.csv", "stats_factor_tests.csv", "stats_correlations.csv"],
}


def run_stage(stage: str, args) -> bool:
    """Run one stage. Completed stages are skipped with a warning unless --force. Returns True if executed."""
    if stage in ("inspect_model", "validate_dataset", "export_results"):
        pass                                           # cheap / idempotent: always re-run (export warns before overwriting)
    elif is_complete(stage) and not args.force:
        log.warning("Stage '%s' is already complete - skipping (use --force to recompute and overwrite).", stage)
        return False
    if args.force:
        for f in OUTPUTS.get(stage, []):
            if A(f).exists():
                log.warning("--force: deleting previous output %s", f); A(f).unlink()
    if stage in NEEDS_TF:
        from utils.device_utils import configure_device
        info = configure_device(config.DEVICE_PREFERENCE, config.CPU_THREADS)
        log.info("device: %s (TF %s, Keras %s)", info["device_used"], info["tensorflow"], info["keras"])
    mark(stage, "running")
    log.info("=== stage: %s ===", stage)
    try:
        result = STAGES[stage](args)
    except Exception:
        mark(stage, "failed")
        raise
    mark(stage, "postponed" if result == "postponed" else "complete")
    return True
