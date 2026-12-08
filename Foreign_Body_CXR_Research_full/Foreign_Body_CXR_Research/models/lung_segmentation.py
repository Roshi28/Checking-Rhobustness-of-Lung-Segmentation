"""Wrapper around the EXISTING trained lung_model.h5 (never retrained or replaced).

Loads with compile=False (custom `combined_loss` is only needed for training), runs on CPU, and applies identical
preprocessing / threshold / post-processing to original and modified CXRs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

import config
from data.preprocessing import preprocess_for_segmentation, postprocess_prediction
from utils.logging_utils import get_logger

log = get_logger("segmentation")


def _h5_info(path) -> dict:
    info = {}
    try:
        import h5py
        with h5py.File(path, "r") as f:
            info["keras_version_in_file"] = str(f.attrs.get("keras_version", "?"))
            info["backend_in_file"] = str(f.attrs.get("backend", "?"))
            tc = f.attrs.get("training_config")
            if tc is not None:
                tc = tc if isinstance(tc, str) else tc.decode()
                info["training_loss"] = json.loads(tc).get("loss")
    except Exception as e:  # pragma: no cover
        info["h5_read_error"] = str(e)
    return info


def load_lung_model(path=None):
    """Load the H5 model; on failure raise a RuntimeError describing the exact compatibility problem."""
    path = Path(path or config.MODEL_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}. Copy lung_model.h5 into weights/ or edit config.MODEL_PATH.")
    import tensorflow as tf
    try:
        return tf.keras.models.load_model(str(path), compile=False)
    except Exception as e:
        info = _h5_info(path)
        raise RuntimeError(
            "Could not load lung_model.h5.\n"
            f"  Installed: tensorflow {tf.__version__}, keras {getattr(tf.keras, '__version__', '?')}\n"
            f"  File was saved with: keras {info.get('keras_version_in_file')} (backend {info.get('backend_in_file')})\n"
            f"  Original error: {type(e).__name__}: {e}\n"
            "  Typical fix: install a TensorFlow/Keras version >= the one that saved the file "
            "(pip install -U \"tensorflow>=2.18\" \"keras>=3.8\") on Python 3.10-3.12.") from e


def inspect_model(path=None) -> dict:
    """Verify architecture details claimed in the brief and report them."""
    path = Path(path or config.MODEL_PATH)
    model = load_lung_model(path)
    from collections import Counter
    counts = Counter(type(l).__name__ for l in model.layers)
    last = model.layers[-1]
    info = {
        "file": str(path), "file_size_mb": round(path.stat().st_size / 1e6, 1),
        **_h5_info(path),
        "input_shape": list(model.input_shape), "output_shape": list(model.output_shape),
        "n_layers": len(model.layers), "n_parameters": int(model.count_params()),
        "output_layer": type(last).__name__,
        "output_activation": getattr(getattr(last, "activation", None), "__name__", str(getattr(last, "activation", None))),
        "output_channels": int(model.output_shape[-1]),
        "layer_type_counts": dict(counts),
        "has_depthwise_conv_mobilenet_blocks": counts.get("DepthwiseConv2D", 0) > 0,
        "has_conv2d_transpose_decoder": counts.get("Conv2DTranspose", 0) > 0,
        "has_skip_concatenations": counts.get("Concatenate", 0) > 0,
        "mobilenetv2_block_names_present": any(l.name.startswith("block_16") for l in model.layers),
    }
    info["checks"] = {
        "input_160x160x3": list(model.input_shape[1:]) == [config.MODEL_INPUT_SIZE, config.MODEL_INPUT_SIZE, 3],
        "single_channel_output": info["output_channels"] == 1,
        "sigmoid_output": info["output_activation"] == "sigmoid",
        "saved_loss_is_combined_loss": info.get("training_loss") == "combined_loss",
        "mobilenetv2_encoder_decoder": info["mobilenetv2_block_names_present"] and info["has_conv2d_transpose_decoder"],
    }
    return info


def recover_preprocessing_from_script(script_path=None) -> dict:
    """Parse the original training script (if supplied) for preprocessing evidence - nothing is assumed."""
    p = Path(script_path or config.TRAINING_SCRIPT_PATH)
    if not p.exists():
        return {"script_found": False}
    t = p.read_text(encoding="utf-8", errors="ignore")
    return {
        "script_found": True, "script": str(p),
        "clahe_found": bool(re.search(r"createCLAHE\(", t)),
        "clahe_args": (re.search(r"createCLAHE\(([^)]*)\)", t) or [None, None])[1],
        "img_size": (re.search(r"IMG_SIZE\s*=\s*(\d+)", t) or [None, None])[1],
        "divide_by_255": "/ 255" in t or "/255" in t,
        "channels_replicated": "np.stack([img, img, img]" in t,
        "threshold_0_5": "> 0.5" in t,
        "morph_close_open": "MORPH_CLOSE" in t and "MORPH_OPEN" in t,
        "morph_kernel": (re.search(r"np\.ones\(\((\d),\s*(\d)\)", t) or [None, None])[0],
        "nsd_delta_in_script": (re.search(r"delta\s*=\s*([\d.]+)", t) or [None, None])[1],
    }


class LungSegmenter:
    """Run the trained model. `segment_images` takes uint8 grayscale images and returns binary masks at the
    ORIGINAL image size (so metrics are computed on the same grid as the ground truth)."""

    def __init__(self, path=None):
        self.model = load_lung_model(path)

    def predict_probs(self, gray_images: list[np.ndarray], batch_size=None, use_clahe=None) -> np.ndarray:
        bs = batch_size or config.SEG_BATCH_SIZE
        x = np.stack([preprocess_for_segmentation(g, use_clahe=use_clahe) for g in gray_images]).astype(np.float32)
        return self.model.predict(x, batch_size=bs, verbose=0)[..., 0]

    def segment_images(self, gray_images: list[np.ndarray], batch_size=None) -> list[np.ndarray]:
        probs = self.predict_probs(gray_images, batch_size)
        return [postprocess_prediction(p, out_hw=g.shape) for p, g in zip(probs, gray_images)]
