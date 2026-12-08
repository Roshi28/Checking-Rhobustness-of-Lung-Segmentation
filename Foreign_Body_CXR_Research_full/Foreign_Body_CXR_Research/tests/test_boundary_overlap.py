import numpy as np
import pytest
import config
from synthetic.boundary_generator import generate_boundary_for_image, find_position, target_inside_fraction
from utils.image_utils import array_sha1


def test_levels_hit_target_overlap_cross_boundary_and_keep_lung_unchanged(gray, lung, tmp_path):
    before = lung.copy()
    rows = generate_boundary_for_image("t", "demo", "all", gray, lung, 6, [0.25, 0.5, 0.75], [3, 4], tmp_path / "i", tmp_path / "m")
    assert np.array_equal(before, lung) and len(rows) == 18
    ok = [r for r in rows if r["status"] == "ok"]
    assert len(ok) >= 15
    for r in ok:
        assert abs(r["inside_fraction_actual"] - r["overlap_pct"] / 100) <= config.BOUNDARY_FRACTION_TOLERANCE + 1e-9
        assert 0 < r["area_inside_lung_px"] < r["area_px"]             # really crosses the boundary
        assert r["qc_no_overlap_with_other_lung"] and r["qc_inside_part_in_one_quadrant"] and r["qc_lung_mask_unchanged"]
        assert r["lung_mask_sha1"] == array_sha1(lung.astype(np.uint8))


def test_same_object_patch_at_every_level(gray, lung, tmp_path):
    rows = generate_boundary_for_image("t", "demo", "all", gray, lung, 3, [0.25, 0.5, 0.75], [9], tmp_path / "i", tmp_path / "m")
    for k in range(3):
        g = [r for r in rows if r["combo_id"] == k and r["status"] == "ok"]
        assert len({(r["shape"], r["size"], r["opacity"], r["quadrant"], r["area_px"], r["angle_deg"]) for r in g}) == 1


def test_outside_definition_flips_target(monkeypatch):
    monkeypatch.setattr(config, "BOUNDARY_FRACTION_MEANS", "outside")
    assert abs(target_inside_fraction(0.25) - 0.75) < 1e-12
    monkeypatch.setattr(config, "BOUNDARY_FRACTION_MEANS", "inside")
    assert target_inside_fraction(0.25) == 0.25
