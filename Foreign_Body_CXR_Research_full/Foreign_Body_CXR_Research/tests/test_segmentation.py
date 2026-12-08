import numpy as np
import pytest
import config
from data.preprocessing import preprocess_for_segmentation, postprocess_prediction

HAS_MODEL = config.MODEL_PATH.exists()


def test_preprocessing_shape_range_and_same_for_original_and_modified(gray):
    x = preprocess_for_segmentation(gray)
    assert x.shape == (160, 160, 3) and x.dtype == np.float32 and 0 <= x.min() and x.max() <= 1
    assert np.array_equal(x[..., 0], x[..., 1])
    assert np.array_equal(preprocess_for_segmentation(gray), x)            # deterministic


def test_postprocess_returns_original_size():
    p = postprocess_prediction(np.random.default_rng(0).random((160, 160)), out_hw=(256, 256))
    assert p.shape == (256, 256) and set(np.unique(p)) <= {0, 1}


@pytest.mark.skipif(not HAS_MODEL, reason="weights/lung_model.h5 not present")
def test_h5_model_loads_on_cpu_with_expected_shapes(gray):
    from utils.device_utils import configure_device
    configure_device("cpu")
    from models.lung_segmentation import LungSegmenter, inspect_model
    info = inspect_model()
    assert info["checks"]["input_160x160x3"] and info["checks"]["sigmoid_output"] and info["checks"]["single_channel_output"]
    seg = LungSegmenter()
    probs = seg.predict_probs([gray, gray])
    assert probs.shape == (2, 160, 160) and probs.min() >= 0 and probs.max() <= 1
    masks = seg.segment_images([gray])
    assert masks[0].shape == gray.shape
