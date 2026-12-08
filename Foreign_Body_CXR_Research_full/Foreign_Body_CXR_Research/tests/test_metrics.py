import numpy as np
from evaluation import segmentation_metrics as sm


def sq(y, x, s=20):
    m = np.zeros((60, 60), bool); m[y:y + s, x:x + s] = True; return m


def test_dice_iou_known_values():
    a, b = sq(10, 10), sq(12, 10)           # 20x20 squares shifted by 2 rows -> overlap 18x20
    inter = 18 * 20
    assert np.isclose(sm.dice(a, b), 2 * inter / 800)
    assert np.isclose(sm.iou(a, b), inter / (800 - inter))
    assert sm.dice(a, a) == 1.0 and sm.iou(a, a) == 1.0


def test_hd95_nsd_identical_and_shifted():
    a, b = sq(10, 10), sq(10, 10)
    assert sm.hd95(a, b) == 0.0 and sm.nsd(a, b) == 1.0
    c = sq(10, 13)                           # shifted 3 px
    assert 2.5 <= sm.hd95(a, c) <= 3.5
    assert sm.nsd(a, c, tolerance_px=0.5) < 1.0
    assert sm.nsd(a, c, tolerance_px=10) == 1.0


def test_hd95_is_symmetric():
    a, b = sq(5, 5, 10), sq(8, 12, 25)
    assert np.isclose(sm.hd95(a, b), sm.hd95(b, a))


def test_empty_mask_handling():
    e, a = np.zeros((60, 60), bool), sq(10, 10)
    assert sm.dice(e, e) == 1 and sm.hd95(e, e) == 0 and sm.nsd(e, e) == 1
    assert sm.dice(e, a) == 0 and sm.iou(e, a) == 0 and np.isnan(sm.hd95(e, a)) and sm.nsd(e, a) == 0
    assert sm.compute_all(e, a)["empty_mask_case"] == "one_empty"
