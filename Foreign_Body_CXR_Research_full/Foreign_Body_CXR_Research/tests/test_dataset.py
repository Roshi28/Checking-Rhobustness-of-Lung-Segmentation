import numpy as np
import config
from data import dataset_loader as dl
from utils.image_utils import imwrite


def _w(p, v=255, shape=(32, 32)):
    imwrite(p, np.full(shape, v, np.uint8))


def test_structured_layout_pairing_missing_and_duplicates(tmp_path, monkeypatch):
    for split in ("train", "val", "test"):
        for cat in ("covid", "normal"):
            (tmp_path / split / cat / "cxr").mkdir(parents=True); (tmp_path / split / cat / "masks").mkdir(parents=True)
    _w(tmp_path / "train/covid/cxr/CXR_Images_1.png"); _w(tmp_path / "train/covid/masks/CXR_Mask_1.png")
    _w(tmp_path / "train/covid/cxr/CXR_Images_2.jpg")                      # missing mask
    _w(tmp_path / "train/normal/cxr/a.png"); _w(tmp_path / "train/normal/masks/a.png")
    _w(tmp_path / "test/normal/cxr/b.tif"); _w(tmp_path / "test/normal/masks/b.tif", shape=(16, 16))   # size mismatch
    monkeypatch.setattr(config, "DEMO_MODE", False); monkeypatch.setattr(config, "DATASET_LAYOUT", "split_folders")
    monkeypatch.setattr(config, "EFFECTIVE_DATASET_ROOT", tmp_path)
    pairs, issues = dl.scan_dataset()
    ids = {(p.split, p.image_id) for p in pairs}
    assert ("train", "covid_CXR_Images_1") in ids and ("train", "normal_a") in ids and ("test", "normal_b") in ids
    assert "missing_mask" in set(issues["issue"])
    val = dl.validate_pairs(pairs)
    assert "dimension_mismatch" in " ".join(val["notes"])


def test_flat_layout_suffix_masks(tmp_path, monkeypatch):
    _w(tmp_path / "x_1.png"); _w(tmp_path / "x.png"); _w(tmp_path / "y.png")
    monkeypatch.setattr(config, "DEMO_MODE", True); monkeypatch.setattr(config, "EFFECTIVE_DATASET_ROOT", tmp_path)
    pairs, issues = dl.scan_dataset()
    assert [p.image_id for p in pairs] == ["x"] and "missing_mask" in set(issues["issue"])


def test_group_split_has_no_leakage():
    ids = [f"img{i}" for i in range(20)]
    m = dl.assign_group_splits(ids)
    assert set(m.values()) == {"train", "val", "test"} and len(m) == 20
    m5 = dl.assign_group_splits(ids[:5])
    assert set(m5.values()) == {"train", "val", "test"}


def test_single_folder_layout_like_user_dataset(tmp_path, monkeypatch):
    for n in (17, 19):
        _w(tmp_path / f"IM-00{n}-0001.png"); _w(tmp_path / f"IM-00{n}-0001_mask.png")
    monkeypatch.setattr(config, "DEMO_MODE", False); monkeypatch.setattr(config, "DATASET_LAYOUT", "single_folder")
    monkeypatch.setattr(config, "EFFECTIVE_DATASET_ROOT", tmp_path)
    pairs, issues = dl.scan_dataset()
    assert sorted(p.image_id for p in pairs) == ["IM-0017-0001", "IM-0019-0001"] and issues.empty
    assert {p.split for p in pairs} == {"all"} and pairs[0].group_id == "0017"
