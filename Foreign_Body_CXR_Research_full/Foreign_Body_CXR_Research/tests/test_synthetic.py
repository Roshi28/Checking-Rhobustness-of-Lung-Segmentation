import numpy as np
import pytest
from data.lung_regions import quadrant_label_map, quadrant_of_point, split_lungs
from synthetic.generator import build_design, insert_foreign_body, generate_for_image, quality_checks
from synthetic.shapes import make_shape_mask
from utils.image_utils import array_sha1
import config


@pytest.mark.parametrize("shape", config.SHAPES)
@pytest.mark.parametrize("angle", [0, 45, 90])
def test_shapes_nonempty_and_scale(shape, angle):
    m = make_shape_mask(shape, 20, angle, np.random.default_rng(1))
    assert m.dtype == bool and m.sum() > 10 and max(m.shape) <= 90


def test_elongated_is_elongated():
    m = make_shape_mask("elongated", 20, 0, np.random.default_rng(0))
    assert m.shape[1] > 3 * m.shape[0]


def test_laterality_and_quadrants(lung):
    lungs = split_lungs(lung)
    assert np.nonzero(lungs["right"])[1].mean() < np.nonzero(lungs["left"])[1].mean()   # patient right = image left
    qm = quadrant_label_map(lung)
    assert quadrant_of_point(qm, 60, 80) == "right_upper" and quadrant_of_point(qm, 180, 80) == "right_lower"
    assert quadrant_of_point(qm, 60, 176) == "left_upper" and quadrant_of_point(qm, 180, 176) == "left_lower"


@pytest.mark.parametrize("quadrant", config.QUADRANTS)
def test_insertion_inside_intended_quadrant_and_aligned(gray, lung, quadrant):
    attrs = dict(shape="ellipse", size="medium", opacity="high", orientation="diagonal", quadrant=quadrant)
    sha = array_sha1(lung.astype(np.uint8))
    mod, fb, info = insert_foreign_body(gray, lung, attrs, np.random.default_rng(5))
    assert mod is not None
    qc = quality_checks(gray, mod, lung, sha, fb, quadrant)
    assert qc["qc_pass"], qc
    assert fb.sum() > 0 and (fb & ~lung).sum() == 0
    assert (mod[fb] >= gray[fb]).all()                      # bright object blended in
    assert (mod[~fb & ~np.isin(np.arange(256), [])[:, None]].size > 0)


def test_original_lung_mask_unchanged_and_fb_separate(gray, lung, tmp_path):
    before = lung.copy()
    rows = generate_for_image("t", "demo", "all", gray, lung, 12, "controlled", [1, 2], tmp_path / "i", tmp_path / "m")
    assert np.array_equal(before, lung)
    ok = [r for r in rows if r["status"] == "ok"]
    assert len(ok) >= 10 and all(r["qc_lung_mask_unchanged"] for r in ok)
    for r in ok:
        assert r["fb_mask_path"] != r["image_path"] and r["area_px"] > 0 and r["min_dist_to_lung_boundary_px"] > 0


def test_reproducible_with_seed(gray, lung, tmp_path):
    a = generate_for_image("t", "demo", "all", gray, lung, 6, "random", [9], tmp_path / "a", tmp_path / "am")
    b = generate_for_image("t", "demo", "all", gray, lung, 6, "random", [9], tmp_path / "b", tmp_path / "bm")
    assert [(r["shape"], r["centroid_x"], r["centroid_y"]) for r in a] == [(r["shape"], r["centroid_x"], r["centroid_y"]) for r in b]


def test_controlled_design_is_balanced():
    d = build_design(40, "controlled", np.random.default_rng(0))
    counts = [sum(x["quadrant"] == q for x in d) for q in config.QUADRANTS]
    assert max(counts) - min(counts) <= 1
