"""Cross-validation analysis: fold assignment, stratified bootstrap, per-fold centering."""
import json

import numpy as np
import pytest

from fth import metrics as M
from fth import stats as S
from fth.cvanalysis import r_sys_X
from fth.folds import StratifiedBootstrap, fold_of_position
from fth.share import share_iou, share_ratio


def test_fold_rule():
    assert [fold_of_position(i) for i in range(7)] == [0, 1, 2, 3, 4, 0, 1]


def test_stratified_resamples_stay_in_fold():
    pats = [f"p{i}" for i in range(20)]
    strata = [i % 2 for i in range(20)]
    B = StratifiedBootstrap(pats, strata, n_resamples=50)
    st = np.array(strata)
    for row in B.idx:
        assert (st[row] == st).all()          # position j always draws from j's fold
    assert (B.counts[:, st == 0].sum(1) == 10).all() and (B.counts[:, st == 1].sum(1) == 10).all()


def make_pairs(rng, n, offset=0.0):
    dt = rng.normal(0, 1, (n, 4))
    dp = 0.6 * dt + rng.normal(0, 0.3, (n, 4)) + offset
    return dp, dt


def test_single_fold_equals_existing_r_sys():
    rng = np.random.default_rng(0)
    n = 30
    dp, dt = make_pairs(rng, 2 * n)
    view = np.repeat([0, 1], n)
    pi = np.tile(np.arange(n), 2)
    B = S.Bootstrap([f"p{i}" for i in range(n)], n_resamples=20)
    X = r_sys_X(B, pi, view, dp, dt, n_groups=2)            # one fold: groups = view
    assert float(M.make_f_r(True)(X.sum(0)[None])[0]) == pytest.approx(
        M.r_centered(dp, dt, view))
    assert float(M.make_f_r(False)(X.sum(0)[None])[0]) == pytest.approx(M.r_uncentered(dp, dt))


def test_two_folds_offset_removed_only_by_fold_centering():
    """Fold 1 = fold 0 shifted: mean true change +1.0, mean predicted change +0.2 (the fold
    models differ in their mean predicted change). Per-fold centering gives the single-fold value;
    view-edge-only centering lets the between-fold offsets into the slope."""
    rng = np.random.default_rng(1)
    n = 40
    dp0, dt0 = make_pairs(rng, n)
    dp = np.vstack([dp0, dp0 + 0.2])
    dt = np.vstack([dt0, dt0 + 1.0])
    fold = np.repeat([0, 1], n)
    view = np.zeros(2 * n, int)
    pi = np.arange(2 * n)
    B = S.Bootstrap([f"p{i}" for i in range(2 * n)], n_resamples=10)
    f = M.make_f_r(True)
    per_fold = float(f(r_sys_X(B, pi, fold * 2 + view, dp, dt, 4).sum(0)[None])[0])
    view_only = float(f(r_sys_X(B, pi, view, dp, dt, 2).sum(0)[None])[0])
    single = M.r_centered(dp0, dt0, np.zeros(n, int))
    assert per_fold == pytest.approx(single)
    assert abs(view_only - single) > 0.05


def test_share_of_distance_hand_computed():
    # two patients; mean IoU sums [sum, n]: arm 0.8, prior 0.5, U-Net 0.9 -> (0.8-0.5)/(0.9-0.5)
    B = S.Bootstrap(["a", "b"], n_resamples=30)
    Xa = np.array([[0.8, 1.0], [0.8, 1.0]])
    Xp = np.array([[0.5, 1.0], [0.5, 1.0]])
    Xu = np.array([[0.9, 1.0], [0.9, 1.0]])
    r = share_iou(B, (Xa, S.f_mean), (Xp, S.f_mean), (Xu, S.f_mean))
    assert r["est"] == pytest.approx(0.75) and r["ci"] == pytest.approx([0.75, 0.75])
    Ra = np.array([[0.5, 1.0], [0.5, 1.0]])
    Ru = np.array([[0.8, 1.0], [0.8, 1.0]])
    r2 = share_ratio(B, (Ra, S.f_ratio), (Ru, S.f_ratio))
    assert r2["est"] == pytest.approx(0.625)


def test_share_on_pilot_numbers():
    """Pilot validation (PRESPEC section 7): 3-epoch LoRA vs prior and U-Net, LV."""
    import os
    m = json.load(open(os.path.join(os.path.dirname(__file__), "..", "results",
                                    "pilot_validation", "metrics.json")))
    L = m["localization"]
    iou = lambda a: L[a]["lv"]["mean_iou"]["est"]  # noqa: E731
    share = (iou("lora_3ep") - iou("prior")) / (iou("unet") - iou("prior"))
    assert share == pytest.approx(0.72, abs=0.01)
    R = m["responsiveness"]
    c = R["lora_3ep"]["lv"]["centered"]["est"] / R["unet"]["lv"]["centered"]["est"]
    u = R["lora_3ep"]["lv"]["uncentered"]["est"] / R["unet"]["lv"]["uncentered"]["est"]
    w = (m["warp"]["lora_3ep"]["lv"]["110"]["ratio_uncentered"]["est"]
         / m["warp"]["unet"]["lv"]["110"]["ratio_uncentered"]["est"])
    assert c == pytest.approx(0.62, abs=0.01) and u == pytest.approx(0.75, abs=0.01)
    assert w == pytest.approx(0.72, abs=0.01)


def test_share_zero_denominator_is_nan_not_error():
    B = S.Bootstrap(["a", "b"], n_resamples=10)
    X0 = np.array([[0.0, 1.0], [0.0, 1.0]])
    r = share_ratio(B, (X0, S.f_ratio), (X0, S.f_ratio))
    assert np.isnan(r["est"])


def test_cv_interpretability_gate():
    """An arm whose pooled mean IoU does not exceed the prior's gets 'not interpretable'
    responsiveness, contrasts and share (same rule as the official-split analysis)."""
    from fth.cvanalysis import CV
    rng = np.random.default_rng(0)
    pids = [f"p{i}" for i in range(10)]
    fold_of = {p: i % 2 for i, p in enumerate(pids)}
    idx, good, bad = [], {}, {}
    for p in pids:
        for v in ("2CH", "4CH"):
            for ph in ("ED", "ES"):
                b = np.array([30, 20, 70, 80], float) + rng.normal(0, 2, 4)
                idx.append({"pid": p, "view": v, "phase": ph, "W": 100, "H": 100,
                            "box_px": {"lv": list(b), "la": list(b + [0, 60, 0, 15])}})
                for s, bb in (("lv", b), ("la", b + [0, 60, 0, 15])):
                    good[(f"{p}_{v}_{ph}", s, "clean")] = {"status": "box", "box": list(bb / 100)}
                    bad[(f"{p}_{v}_{ph}", s, "clean")] = {"status": "box",
                                                          "box": [0.0, 0.0, 0.05, 0.05]}
    prior = {f"{v}/{s}": [0.25, 0.15, 0.75, 0.85] for v in ("2CH", "4CH") for s in ("lv", "la")}
    cv = CV(idx, fold_of, {0: prior, 1: prior}, {"unet": good, "vlm_ep6": bad}, n_resamples=20)
    out = cv.run(["unet", "vlm_ep6"], {"P1": ("unet", "vlm_ep6")}, share_arms=("vlm_ep6",))
    assert out["interpretable"]["unet"]["lv"] is True
    assert out["interpretable"]["vlm_ep6"]["lv"] is False
    assert out["arms"]["vlm_ep6"]["lv"]["r_sys_centered"]["interpretable"] is False
    assert out["contrasts"]["P1"]["lv"]["r_sys_centered"]["interpretable"] is False
    assert "interpretable" not in out["contrasts"]["P1"]["lv"]["mean_iou"]
    assert out["share_of_prior_to_unet"]["vlm_ep6"]["lv"] == {"interpretable": False}
