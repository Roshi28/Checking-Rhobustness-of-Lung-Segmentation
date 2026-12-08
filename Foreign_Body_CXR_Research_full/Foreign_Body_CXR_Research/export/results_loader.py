"""Load every stage's CSV output. Missing files -> None (the exporters then label that part PENDING)."""
from __future__ import annotations

import config
from utils.io_utils import read_csv_if_exists, read_json


def load_results() -> dict:
    a = config.ANNOT_DIR
    r = {
        "baseline": read_csv_if_exists(a / "baseline_metrics.csv"),
        "metadata": read_csv_if_exists(a / "synthetic_metadata.csv"),
        "modified": read_csv_if_exists(a / "modified_metrics.csv"),
        "boundary": read_csv_if_exists(a / "boundary_distances.csv"),
        "paired": read_csv_if_exists(a / "paired_results.csv"),
        "stats_overall": read_csv_if_exists(a / "stats_overall_paired.csv"),
        "stats_factor": read_csv_if_exists(a / "stats_factor_tests.csv"),
        "stats_corr": read_csv_if_exists(a / "stats_correlations.csv"),
        "manifest": read_csv_if_exists(a / "classifier_manifest.csv"),
        "history": read_csv_if_exists(a / "training_history.csv"),
        "clf_pred": read_csv_if_exists(a / "classifier_predictions.csv"),
        "clf_report": read_csv_if_exists(a / "classification_report.csv"),
        "clf_perclass": read_csv_if_exists(a / "classifier_per_class.csv"),
        "clf_confusion": read_csv_if_exists(a / "classifier_confusion_matrix.csv"),
        "clf_overall": read_csv_if_exists(a / "classifier_overall.csv"),
        "clf_dist": read_csv_if_exists(a / "classifier_class_distribution.csv"),
        "clf_info": read_json(config.CLF_DIR / "classifier_info.json"),
        "model_info": read_json(config.REPORT_DIR / "model_inspection.json"),
        "validation": read_csv_if_exists(a / "dataset_validation.csv"),
        "state": read_json(config.STATE_FILE, {}),
    }
    return r


def run_banner(r: dict) -> str:
    n = 0 if r["baseline"] is None else int((r["baseline"]["status"] == "ok").sum())
    if config.DEMO_MODE:
        return (f"DEMONSTRATION RUN on {n} sample images - a software/pipeline test, NOT full-dataset results. "
                "Statistics are underpowered and must not be quoted as findings.")
    return f"Full-dataset run on {n} original images (evaluation splits: {', '.join(config.eval_splits())})."
