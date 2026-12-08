"""Evaluate the quadrant classifier on a held-out split (default: test)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

import config
from models import quadrant_classifier as qc


def predict_split(model, manifest: pd.DataFrame, split: str, root: Path, batch: int) -> pd.DataFrame:
    ds, n = qc.make_dataset(manifest, split, root, batch, False)
    if n == 0:
        return pd.DataFrame()
    probs = model.predict(ds.map(lambda x, y: x), verbose=0)
    sub = manifest[manifest["split"] == split].reset_index(drop=True)
    out = sub[["synthetic_id", "original_id", "split", "label", "label_name"]].rename(columns={"label": "true_label", "label_name": "true_quadrant"}).copy()
    out["pred_label"] = probs.argmax(1)
    out["pred_quadrant"] = [config.QUADRANTS[i] for i in out["pred_label"]]
    for i, q in enumerate(config.QUADRANTS):
        out[f"prob_{q}"] = probs[:, i]
    out["correct"] = out["true_label"] == out["pred_label"]
    return out


def compute_metrics(pred: pd.DataFrame) -> dict:
    labels = list(range(len(config.QUADRANTS)))
    y, p = pred["true_label"].to_numpy(), pred["pred_label"].to_numpy()
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    per_class = pd.DataFrame({"class": config.QUADRANTS, "precision": prec, "recall": rec, "f1": f1, "support": sup})
    cm = pd.DataFrame(confusion_matrix(y, p, labels=labels), index=[f"true_{q}" for q in config.QUADRANTS],
                      columns=[f"pred_{q}" for q in config.QUADRANTS])
    rep = pd.DataFrame(classification_report(y, p, labels=labels, target_names=config.QUADRANTS, output_dict=True, zero_division=0)).T
    overall = pd.DataFrame([{"n_test_images": len(y), "accuracy": accuracy_score(y, p),
                             "macro_precision": prec.mean(), "macro_recall": rec.mean(),
                             "macro_f1": f1_score(y, p, labels=labels, average="macro", zero_division=0),
                             "weighted_f1": f1_score(y, p, labels=labels, average="weighted", zero_division=0),
                             "chance_level_accuracy": 1 / len(labels)}])
    return {"per_class": per_class, "confusion": cm, "report": rep.reset_index().rename(columns={"index": "class"}), "overall": overall}


def class_distribution(manifest: pd.DataFrame) -> pd.DataFrame:
    t = manifest.groupby(["split", "label_name"]).size().unstack(fill_value=0)
    t = t.reindex(columns=config.QUADRANTS, fill_value=0)
    t["total"] = t.sum(axis=1)
    return t.reset_index()
