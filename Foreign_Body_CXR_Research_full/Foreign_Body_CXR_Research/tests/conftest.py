import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402


@pytest.fixture(scope="session")
def lung():
    """Two elliptical 'lungs' (image-left / image-right) on a 256x256 canvas."""
    import cv2
    m = np.zeros((256, 256), np.uint8)
    cv2.ellipse(m, (80, 120), (40, 80), 0, 0, 360, 1, -1)
    cv2.ellipse(m, (176, 120), (40, 80), 0, 0, 360, 1, -1)
    return m.astype(bool)


@pytest.fixture(scope="session")
def gray():
    rng = np.random.default_rng(0)
    return (rng.normal(110, 20, (256, 256))).clip(0, 255).astype(np.uint8)


@pytest.fixture()
def tmp_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_ROOT", tmp_path)
    for k in ("GRAPH_DIR", "EXCEL_DIR", "REPORT_DIR", "ANNOT_DIR", "CLF_DIR", "PRED_DIR"):
        monkeypatch.setattr(config, k, tmp_path / k.lower())
        (tmp_path / k.lower()).mkdir()
    return tmp_path
