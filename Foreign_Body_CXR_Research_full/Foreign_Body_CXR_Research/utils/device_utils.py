"""Hardware detection. The whole project runs on CPU; a GPU is used only if one is visible and allowed."""
from __future__ import annotations

import os


def configure_device(preference: str = "auto", cpu_threads: int = 0) -> dict:
    """Configure TensorFlow BEFORE any model is built. Returns a dict describing the device in use."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if preference == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if preference == "cpu" and gpus:
        try:
            tf.config.set_visible_devices([], "GPU")
        except RuntimeError:
            pass
        gpus = []
    if cpu_threads and cpu_threads > 0:
        try:
            tf.config.threading.set_intra_op_parallelism_threads(cpu_threads)
            tf.config.threading.set_inter_op_parallelism_threads(max(1, cpu_threads // 2))
        except RuntimeError:
            pass
    info = {
        "tensorflow": tf.__version__,
        "keras": getattr(tf.keras, "__version__", "?"),
        "gpus_visible": [g.name for g in gpus],
        "device_used": "GPU" if gpus else "CPU",
        "cpu_count": os.cpu_count(),
    }
    return info
