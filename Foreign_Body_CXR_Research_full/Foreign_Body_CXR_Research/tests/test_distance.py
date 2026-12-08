import numpy as np
from evaluation.boundary_distance import measure_boundary_distance, categorize


def test_square_lung_known_distance():
    lung = np.zeros((100, 100), bool); lung[10:90, 10:90] = True
    fb = np.zeros_like(lung); fb[48:52, 48:52] = True       # centred
    r = measure_boundary_distance(lung, fb)
    assert abs(r["centroid_dist_px"] - 40.5) < 1.5
    assert r["norm_centroid_dist"] > 0.9 and r["distance_category"] == "central"


def test_peripheral_object():
    lung = np.zeros((100, 100), bool); lung[10:90, 10:90] = True
    fb = np.zeros_like(lung); fb[40:44, 12:16] = True
    r = measure_boundary_distance(lung, fb)
    assert r["min_dist_px"] <= 3.0 and r["distance_category"] == "peripheral"


def test_internal_hole_is_not_external_boundary():
    lung = np.zeros((100, 100), bool); lung[10:90, 10:90] = True
    lung[45:55, 45:55] = False                               # hole (e.g. segmentation gap)
    fb = np.zeros_like(lung); fb[40:44, 40:44] = True        # next to the hole
    with_hole = measure_boundary_distance(lung, fb)["min_dist_px"]
    filled = lung.copy(); filled[45:55, 45:55] = True
    assert np.isclose(with_hole, measure_boundary_distance(filled, fb)["min_dist_px"])
    assert with_hole > 25


def test_categories():
    assert categorize(0.1) == "peripheral" and categorize(0.5) == "intermediate" and categorize(0.9) == "central"
