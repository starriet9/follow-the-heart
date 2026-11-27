import os

import numpy as np
import pytest

from fth.boxes import iou, tight_box
from fth.io import SealedSplitError, check_patient, iter_frames, load_frame, load_split
from fth.prior import apply_prior, fit_prior
from fth.warp import chamber_warp, expected_scaled_box


def disc(H=200, W=240, r=40, cx=120, cy=100):
    yy, xx = np.mgrid[0:H, 0:W]
    m = np.zeros((H, W), np.uint8)
    m[(xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r * r] = 1
    return m


@pytest.mark.parametrize("scale", [1.10, 0.90])
def test_warp_area_ratio_and_box(scale):
    m = disc()
    img = (np.arange(m.size).reshape(m.shape) % 251).astype(np.uint8)
    iw, mw, info = chamber_warp(img, m, 1, scale=scale)
    assert iw.shape == m.shape and iw.dtype == np.uint8
    ratio = (mw == 1).sum() / (m == 1).sum()
    assert ratio == pytest.approx(scale ** 2, rel=0.02)
    be = expected_scaled_box(tight_box(m == 1), info["centroid"], scale)
    assert iou(tight_box(mw == 1), be) > 0.97


def test_warp_identity_far_away():
    m = disc(H=400, W=400, r=20, cx=200, cy=200)
    m[5:10, 5:10] = 2  # a far-away structure must not move
    _, mw, _ = chamber_warp(None, m, 1, scale=0.90)
    assert np.array_equal(mw[0:20, 0:20], m[0:20, 0:20])


def test_warp_rejects_non_monotone():
    with pytest.raises(AssertionError):
        chamber_warp(None, disc(), 1, scale=3.0)


def test_prior_fit_and_apply():
    recs = [{"view": "2CH", "W": 100, "H": 50, "box_px": {"lv": [10, 5, 50, 25]}},
            {"view": "2CH", "W": 200, "H": 100, "box_px": {"lv": [40, 10, 100, 60]}},
            {"view": "2CH", "W": 100, "H": 100, "box_px": {"lv": [30, 30, 60, 70]}},
            {"view": "2CH", "W": 100, "H": 100, "box_px": {"lv": None}},
            {"view": "4CH", "W": 100, "H": 100, "box_px": {"lv": [0, 0, 100, 100]}}]
    prior, n = fit_prior(recs, ["lv"])
    # normalized: [.1,.1,.5,.5], [.2,.1,.5,.6], [.3,.3,.6,.7] -> per-coordinate median
    assert prior["2CH/lv"] == pytest.approx([0.2, 0.1, 0.5, 0.6])
    assert n["2CH/lv"] == 3 and n["4CH/lv"] == 1
    assert apply_prior(prior, "2CH", "lv", 300, 200) == pytest.approx([60, 20, 150, 120])


@pytest.fixture
def fake_root(tmp_path):
    sp = tmp_path / "database_split"
    sp.mkdir()
    (sp / "subgroup_training.txt").write_text("patient9001\npatient9002\n")
    (sp / "subgroup_validation.txt").write_text("patient9003\n")
    (sp / "subgroup_testing.txt").write_text("patient9004\n")
    return str(tmp_path)


def test_split_seal(fake_root, monkeypatch):
    monkeypatch.delenv("FTH_UNSEAL_TEST", raising=False)
    sp = load_split(fake_root)
    assert set(sp) == {"train", "val"}
    assert sp["train"] == ["patient9001", "patient9002"] and sp["val"] == ["patient9003"]
    with pytest.raises(SealedSplitError):
        load_split(fake_root, include_test=True)
    with pytest.raises(SealedSplitError):
        list(iter_frames(fake_root, splits=("test",)))
    assert len(list(iter_frames(fake_root))) == 3 * 2 * 2


def test_loaders_refuse_non_trainval_patient(fake_root, monkeypatch):
    monkeypatch.delenv("FTH_UNSEAL_TEST", raising=False)
    check_patient(fake_root, "patient9001")
    with pytest.raises(SealedSplitError):
        check_patient(fake_root, "patient9004")
    # refused before any file is touched (the patient folder does not even exist)
    with pytest.raises(SealedSplitError):
        load_frame(fake_root, "patient9004", "2CH", "ED")


def test_unseal_env(fake_root, monkeypatch):
    monkeypatch.setenv("FTH_UNSEAL_TEST", "1")
    assert load_split(fake_root, include_test=True)["test"] == ["patient9004"]


REAL_ROOT = "data/camus"


@pytest.mark.skipif(not os.path.isdir(os.path.join(REAL_ROOT, "database_split")),
                    reason="CAMUS not available")
def test_real_split_sizes(monkeypatch):
    monkeypatch.delenv("FTH_UNSEAL_TEST", raising=False)
    sp = load_split(REAL_ROOT)
    assert len(sp["train"]) == 400 and len(sp["val"]) == 50
    assert not set(sp["train"]) & set(sp["val"])
