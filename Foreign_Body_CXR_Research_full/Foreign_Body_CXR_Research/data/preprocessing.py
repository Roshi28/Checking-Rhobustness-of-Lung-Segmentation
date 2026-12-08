"""Pre-/post-processing for the lung-segmentation model.

The settings below mirror reference/MobileNetV2_training_script.py (the script that produced lung_model.h5):
grayscale -> CLAHE(2.0, 8x8) -> resize to 160x160 -> /255 -> replicate to 3 channels;
prediction -> threshold 0.5 -> morphological close then open (5x5).
They are all configurable in config.py so the SAME settings are applied to original and modified CXRs.
"""
from __future__ import annotations

import cv2
import numpy as np

import config


def preprocess_for_segmentation(gray: np.ndarray, use_clahe=None, size=None) -> np.ndarray:
    """uint8 grayscale (H, W) -> float32 (size, size, 3) in [0, 1]."""
    use_clahe = config.USE_CLAHE if use_clahe is None else use_clahe
    size = config.MODEL_INPUT_SIZE if size is None else size
    img = gray
    if use_clahe:
        clahe = cv2.createCLAHE(config.CLAHE_CLIP, tuple(config.CLAHE_GRID))
        img = clahe.apply(img)
    img = cv2.resize(img, (size, size))
    img = img.astype(np.float32) / 255.0
    return np.stack([img, img, img], axis=-1)


def postprocess_prediction(prob: np.ndarray, out_hw=None, threshold=None) -> np.ndarray:
    """Probability map (160, 160) -> binary uint8 mask {0, 1}, optionally resized (nearest) to out_hw=(H, W)."""
    thr = config.SEG_THRESHOLD if threshold is None else threshold
    pred = (prob > thr).astype(np.uint8)
    if config.POSTPROCESS:
        k = np.ones((config.POSTPROCESS_KERNEL, config.POSTPROCESS_KERNEL), np.uint8)
        pred = cv2.morphologyEx(pred, cv2.MORPH_CLOSE, k)
        pred = cv2.morphologyEx(pred, cv2.MORPH_OPEN, k)
    if out_hw is not None and tuple(pred.shape) != tuple(out_hw):
        pred = cv2.resize(pred, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_NEAREST)
    return pred.astype(np.uint8)
