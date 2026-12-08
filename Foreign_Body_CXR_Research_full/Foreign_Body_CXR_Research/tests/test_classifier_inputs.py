import numpy as np
import pandas as pd
import pytest
from models import quadrant_classifier as qc
from utils.image_utils import imwrite


def test_manifest_has_only_image_path_and_label_no_leakage(tmp_outputs):
    meta = pd.DataFrame({"synthetic_id": ["a__0", "a__1", "b__0"], "original_id": ["a", "a", "b"], "status": "ok",
                         "quadrant": ["left_upper", "right_lower", "left_lower"], "split": ["train", "train", "test"],
                         "image_path": [str(tmp_outputs / f"{i}.png") for i in range(3)]})
    man = qc.build_manifest(meta)
    qc.check_no_group_leakage(man)
    bad = man.copy(); bad.loc[1, "split"] = "val"
    with pytest.raises(ValueError):
        qc.check_no_group_leakage(bad)


def test_model_and_dataset_receive_image_only(tmp_outputs):
    from utils.device_utils import configure_device
    configure_device("cpu")
    model, _ = qc.build_model("none")
    assert len(model.inputs) == 1 and tuple(model.input_shape[1:]) == (160, 160, 3)
    for i in range(2):
        imwrite(tmp_outputs / f"{i}.png", np.random.default_rng(i).integers(0, 255, (64, 64), dtype=np.uint8))
    man = pd.DataFrame({"synthetic_id": ["a", "b"], "original_id": ["a", "b"], "image_path": ["0.png", "1.png"],
                        "label": [0, 3], "label_name": ["left_upper", "right_lower"], "split": ["train", "train"]})
    ds, n = qc.make_dataset(man, "train", tmp_outputs, 2, False)
    assert len(ds.element_spec) == 2                                        # (image, label) only
    x, y = next(iter(ds))
    assert x.shape == (2, 160, 160, 3) and y.shape == (2,)
