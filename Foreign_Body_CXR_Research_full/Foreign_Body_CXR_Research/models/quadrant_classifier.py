"""Experiment B - four-class foreign-body QUADRANT classifier (separate from the segmentation model).

INPUT = the (modified) CXR image ONLY. The tf.data pipeline yields (image, label) and nothing else: no lung mask,
foreign-body mask, bounding box, centroid or metadata ever reaches the network. Labels come from the manifest
(derived automatically from the object centroid + lung-region map). MobileNetV2 transfer learning (frozen
ImageNet backbone + small head) is used because it is light enough for CPU.
No horizontal-flip augmentation is used (flipping would swap left/right labels).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from utils.logging_utils import get_logger

log = get_logger("classifier")
N_CLASSES = len(config.QUADRANTS)


def build_manifest(meta: pd.DataFrame, split_map: dict | None = None) -> pd.DataFrame:
    """manifest columns: synthetic_id, original_id, image_path (relative to outputs root), label, label_name, split."""
    m = meta[meta["status"] == "ok"].copy()
    if split_map is not None:                                   # leakage-safe grouping by original image / patient
        m["split"] = m["original_id"].map(split_map)
    out = pd.DataFrame({
        "synthetic_id": m["synthetic_id"], "original_id": m["original_id"],
        "image_path": [_rel(p) for p in m["image_path"]],
        "label": m["quadrant"].map({q: i for i, q in enumerate(config.QUADRANTS)}).astype(int),
        "label_name": m["quadrant"], "split": m["split"]})
    return out.reset_index(drop=True)


def _rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(Path(config.OUTPUT_ROOT).resolve())).replace("\\", "/")
    except ValueError:
        return str(p)


def check_no_group_leakage(manifest: pd.DataFrame) -> None:
    n = manifest.groupby("original_id")["split"].nunique()
    bad = n[n > 1]
    if len(bad):
        raise ValueError(f"Data leakage: originals present in several splits: {list(bad.index)[:5]}")


def build_model(weights: str | None = None):
    import tensorflow as tf
    from tensorflow.keras import layers, models
    s = config.CLASSIFIER_INPUT_SIZE
    weights = config.CLASSIFIER_WEIGHTS if weights is None else weights
    used = "none"
    try:
        base = tf.keras.applications.MobileNetV2(input_shape=(s, s, 3), include_top=False,
                                                 weights=None if str(weights).lower() == "none" else "imagenet")
        used = "none" if str(weights).lower() == "none" else "imagenet"
    except Exception as e:
        log.warning("ImageNet weights unavailable (%s). Using RANDOM initialisation - expect lower accuracy.", type(e).__name__)
        base = tf.keras.applications.MobileNetV2(input_shape=(s, s, 3), include_top=False, weights=None)
    base.trainable = False
    inp = layers.Input((s, s, 3), name="cxr_image")                 # the ONLY input
    x = layers.Rescaling(1 / 127.5, offset=-1)(inp)                 # MobileNetV2 expects [-1, 1]
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(N_CLASSES, activation="softmax", name="quadrant")(x)
    model = models.Model(inp, out, name="quadrant_classifier")
    model.compile(tf.keras.optimizers.Adam(config.CLASSIFIER_LR), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model._fbx_weights_used = used
    return model, base


def make_dataset(manifest: pd.DataFrame, split: str, root: Path, batch: int, shuffle: bool):
    """tf.data pipeline yielding (image, label) ONLY; images are read lazily from disk."""
    import tensorflow as tf
    sub = manifest[manifest["split"] == split]
    paths = [str(Path(root) / p) if not Path(p).is_absolute() else p for p in sub["image_path"]]
    labels = sub["label"].to_numpy().astype("int32")
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=config.RANDOM_SEED, reshuffle_each_iteration=True)
    s = config.CLASSIFIER_INPUT_SIZE

    def load(path, y):
        img = tf.io.decode_png(tf.io.read_file(path), channels=3)
        img = tf.image.resize(img, (s, s))
        return tf.cast(img, tf.float32), y
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE), len(paths)


def train(manifest: pd.DataFrame, root: Path, out_dir: Path, epochs=None, batch=None, weights=None) -> pd.DataFrame:
    import tensorflow as tf
    check_no_group_leakage(manifest)
    epochs = epochs or config.CLASSIFIER_EPOCHS
    batch = batch or config.CLASSIFIER_BATCH_SIZE
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(config.RANDOM_SEED)
    model, base = build_model(weights)
    train_ds, n_tr = make_dataset(manifest, "train", root, batch, True)
    val_ds, n_va = make_dataset(manifest, "val", root, batch, False)
    if n_tr == 0 or n_va == 0:
        raise ValueError("Classifier needs non-empty train and val splits.")
    counts = manifest[manifest["split"] == "train"]["label"].value_counts()
    cw = {int(c): float(len(manifest[manifest["split"] == "train"]) / (N_CLASSES * counts.get(c, 1))) for c in range(N_CLASSES)}
    cbs = [tf.keras.callbacks.EarlyStopping(patience=config.CLASSIFIER_PATIENCE, restore_best_weights=True, monitor="val_loss"),
           tf.keras.callbacks.ModelCheckpoint(str(out_dir / "best.weights.h5"), save_best_only=True, save_weights_only=True, monitor="val_loss")]
    log.info("training classifier: %d train / %d val images, %d epochs, batch %d (CPU-friendly)", n_tr, n_va, epochs, batch)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=cbs, class_weight=cw, verbose=2, shuffle=False)
    hist = pd.DataFrame(h1.history); hist.insert(0, "phase", "frozen_backbone")
    if config.CLASSIFIER_FINE_TUNE_EPOCHS > 0:
        base.trainable = True
        for l in base.layers[:-30]:
            l.trainable = False
        model.compile(tf.keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=config.CLASSIFIER_FINE_TUNE_EPOCHS, callbacks=cbs, class_weight=cw, verbose=2, shuffle=False)
        h2 = pd.DataFrame(h2.history); h2.insert(0, "phase", "fine_tune")
        hist = pd.concat([hist, h2], ignore_index=True)
    hist.insert(0, "epoch", range(1, len(hist) + 1))
    hist.to_csv(out_dir.parent / "annotations" / "training_history.csv", index=False)
    model.save(str(out_dir / "quadrant_classifier.keras"))
    (out_dir / "classifier_info.json").write_text(json.dumps({
        "weights_used": getattr(model, "_fbx_weights_used", "?"), "epochs_run": len(hist), "n_train": n_tr, "n_val": n_va,
        "input_names": [i.name for i in model.inputs], "input_shape": list(model.input_shape),
        "classes": config.QUADRANTS, "inputs_are_image_only": True}, indent=2))
    return hist


def load_trained(out_dir: Path):
    import tensorflow as tf
    return tf.keras.models.load_model(str(Path(out_dir) / "quadrant_classifier.keras"), compile=False)
