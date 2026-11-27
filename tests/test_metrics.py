"""Known-answer tests of the metric definitions and of scripts/analyze.py on synthetic data."""
import importlib.util
import json
import os

import numpy as np
import pytest

from fth import metrics as M
from fth import stats as S
from fth.boxes import scale_box_about
from fth.predio import clip_box, read_predictions, read_warp_truth, warp_cond

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "analyze", os.path.join(_HERE, "..", "scripts", "analyze.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

VIEWS = ("2CH", "4CH")


# ---------------------------------------------------------------- synthetic data
class FakeData:
    """Minimal stand-in for analyze.Data (no file access)."""

    def __init__(self, n_pat=24, seed=0, n_resamples=300):
        rng = np.random.default_rng(seed)
        self.patients = [f"patient{9000 + i}" for i in range(n_pat)]
        self.boot = S.Bootstrap(self.patients, n_resamples=n_resamples)
        self.frames, self.pairs = [], []
        iqs = ("Good", "Medium", "Poor")
        for pid in self.patients:
            for v in VIEWS:
                cx, cy = 0.5 + 0.05 * rng.normal(), 0.4 + 0.05 * rng.normal()
                w, h = 0.25 + 0.03 * rng.normal(), 0.45 + 0.04 * rng.normal()
                s = 0.75 + 0.1 * rng.random()          # ES/ED linear size, patient-specific
                dy = 0.02 + 0.02 * rng.random()        # base moves up in systole
                ed = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
                es = [cx - s * w / 2, cy - s * h / 2 + 0.01 * rng.normal(), cx + s * w / 2,
                      cy + s * h / 2 - dy]
                la_ed = [ed[0], ed[3], ed[2], ed[3] + 0.2 + 0.02 * rng.random()]
                la_es = [es[0] - 0.01, es[3], es[2] + 0.01, es[3] + 0.25 + 0.02 * rng.random()]
                iq = iqs[int(rng.integers(0, 3))]
                for ph, lv, la in (("ED", ed, la_ed), ("ES", es, la_es)):
                    self.frames.append({"pid": pid, "view": v, "phase": ph,
                                        "fkey": f"{pid}_{v}_{ph}",
                                        "pi": self.boot.pindex[pid], "W": 100, "H": 100,
                                        "IQ": iq, "EF": 40 + 30 * (1 - s),
                                        "ref": {"lv": lv, "la": la}})
                n = len(self.frames)
                self.pairs.append((n - 2, n - 1))
        self.prior = {}
        for v in VIEWS:
            for st in ("lv", "la"):
                self.prior[f"{v}/{st}"] = list(np.median(
                    [f["ref"][st] for f in self.frames if f["view"] == v], axis=0))
        self.warp_truth, self.warp_scales = {}, [1.1]
        for f in self.frames:
            for st in ("lv", "la"):
                b = f["ref"][st]
                self.warp_truth[(f["fkey"], st, 1.1)] = scale_box_about(
                    b, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), 1.1)

    def spacing_y(self, pid, view):
        return 0.3

    def myo_mask(self, i):
        raise AssertionError("no walls in the synthetic data")


def arm_from(name, data, fn, warp_fn=None):
    """Arm whose clean box for a frame is fn(frame, struct) and warp box warp_fn(...)."""
    preds = {}
    for f in data.frames:
        for st in ("lv", "la"):
            b = fn(f, st)
            preds[(f["fkey"], st, "clean")] = {"status": "box" if b is not None else "none",
                                               "box": b}
            if warp_fn is not None:
                bw = warp_fn(f, st)
                preds[(f["fkey"], st, warp_cond(st, 1.1))] = {
                    "status": "box" if bw is not None else "none", "box": bw}
    return A.Arm(name, preds)


def run(data, extra_arms):
    arms = {"prior": A.prior_arm("prior", data.prior, data, ("lv", "la"))}
    arms.update({a.name: a for a in extra_arms})
    an = A.Analysis(data, arms, ("lv", "la"))
    return an, an.run()


@pytest.fixture(scope="module")
def data():
    return FakeData()


def half_way(data):
    def fn(f, st):
        p = np.array(data.prior[f"{f['view']}/{st}"])
        return list(p + 0.5 * (np.array(f["ref"][st]) - p))
    return fn


# ---------------------------------------------------------------- end-to-end known answers
def test_oracle_model(data):
    oracle = arm_from("oracle", data, lambda f, st: list(f["ref"][st]),
                      lambda f, st: data.warp_truth[(f["fkey"], st, 1.1)])
    an, out = run(data, [oracle])
    for st in ("lv", "la"):
        assert out["localization"]["oracle"][st]["mean_iou"]["est"] == pytest.approx(1.0)
        R = out["responsiveness"]["oracle"][st]
        assert R["interpretable"]
        assert R["uncentered"]["est"] == pytest.approx(1.0)
        assert R["centered"]["est"] == pytest.approx(1.0)
        for feat in M.FEATURES:
            assert out["fig2b"]["oracle"][st][feat]["est"] == pytest.approx(1.0)
        assert out["warp"]["oracle"][st]["110"]["ratio_uncentered"]["est"] == pytest.approx(1.0)
        assert out["warp"]["oracle"][st]["iou_warped_110"]["est"] == pytest.approx(1.0)
    c = out["contraction"]["oracle"]
    assert c["area_change_ratio_of_means"]["est"] == pytest.approx(1.0)
    assert c["area_change_spearman_with_truth"]["est"] == pytest.approx(1.0)
    assert c["bottom_excursion_mm_mae"]["est"] == pytest.approx(0.0, abs=1e-12)
    assert c["bottom_excursion_pearson_r"]["est"] == pytest.approx(1.0)


def test_half_change_model(data):
    """Every edge moves exactly half as far as the truth (around the prior): R = 0.5, r = 1."""
    half = arm_from("half", data, half_way(data))
    _, out = run(data, [half])
    for st in ("lv", "la"):
        R = out["responsiveness"]["half"][st]
        assert R["uncentered"]["est"] == pytest.approx(0.5)
        assert R["centered"]["est"] == pytest.approx(0.5)
        for e in M.EDGES:
            assert R[f"uncentered_{e}_{M.EDGE_NAMES[e]}"]["est"] == pytest.approx(0.5)
        for feat in M.FEATURES:
            assert out["fig2b"]["half"][st][feat]["est"] == pytest.approx(1.0)


def test_mean_change_model(data):
    """Outputs the average ED->ES change for everybody: centered R = 0, uncentered R > 0."""
    mean_dt = {}
    for v in VIEWS:
        for st in ("lv", "la"):
            mean_dt[(v, st)] = np.mean([np.subtract(data.frames[j]["ref"][st],
                                                    data.frames[i]["ref"][st])
                                        for i, j in data.pairs if data.frames[i]["view"] == v],
                                       axis=0)

    def fn(f, st):
        p = np.array(data.prior[f"{f['view']}/{st}"])
        return list(p if f["phase"] == "ED" else p + mean_dt[(f["view"], st)])
    arm = arm_from("meanchange", data, fn)
    an, out = run(data, [arm])
    for st in ("lv", "la"):
        R = out["responsiveness"]["meanchange"][st]
        body = R if R["interpretable"] else R["raw_not_interpretable"]
        assert body["centered"]["est"] == pytest.approx(0.0, abs=1e-9)
        assert body["uncentered"]["est"] > 0.3


def test_prior_has_zero_responsiveness(data):
    _, out = run(data, [])
    for st in ("lv", "la"):
        R = out["responsiveness"]["prior"][st]
        assert R["uncentered"]["est"] == 0.0 and R["centered"]["est"] == 0.0
        assert R["uncentered"]["ci"] == [0.0, 0.0]
        assert out["warp"]["prior"][st]["110"]["ratio_uncentered"]["est"] == 0.0


def test_missing_box_rules(data):
    """Missing box: IoU 0 (miss), Δpred = 0 in R (counted), excluded from Fig. 2b and
    contraction (counted)."""
    oracle_fn = lambda f, st: list(f["ref"][st])  # noqa: E731
    first_pid = data.patients[0]

    def fn(f, st):
        if f["pid"] == first_pid and f["view"] == "2CH" and f["phase"] == "ES":
            return None
        return oracle_fn(f, st)
    arm = arm_from("holey", data, fn)
    an, out = run(data, [arm])
    L = out["localization"]["holey"]["lv"]
    assert L["n_none"] == 1 and L["n_box"] == len(data.frames) - 1
    assert L["mean_iou"]["est"] == pytest.approx((len(data.frames) - 1) / len(data.frames))
    R = out["responsiveness"]["holey"]["lv"]
    assert R["n_pairs_missing_box_dpred0"] == 1 and R["n_pairs"] == len(data.pairs)
    # direct computation with Δpred = 0 for the broken pair
    P = an.sys_pairs(an.arms["holey"], "lv")
    dt = P["dt"]
    dp = dt.copy()
    dp[0] = 0.0
    assert R["uncentered"]["est"] == pytest.approx(M.r_uncentered(dp, dt))
    assert R["centered"]["est"] == pytest.approx(M.r_centered(dp, dt, P["vi"]))
    assert out["fig2b"]["holey"]["lv"]["n_excluded_missing_box"] == 1
    assert out["fig2b"]["holey"]["lv"]["n_used"] == len(data.frames) - 1
    C = out["contraction"]["holey"]
    assert C["n_pairs_excluded_missing_box"] == 1
    assert C["n_pairs_used"] == len(data.pairs) - 1
    assert C["area_change_ratio_of_means"]["est"] == pytest.approx(1.0)


def test_gating_rule(data):
    """An arm whose mean IoU does not exceed the prior's: R and contraction not interpretable,
    raw numbers kept under a separate key; localization still reported."""
    def bad(f, st):
        p = data.prior[f"{f['view']}/{st}"]
        return [p[0] + 0.2, p[1] + 0.2, p[2] + 0.2, p[3] + 0.2]
    an, out = run(data, [arm_from("bad", data, bad)])
    assert out["localization"]["bad"]["lv"]["mean_iou"]["est"] < \
        out["localization"]["prior"]["lv"]["mean_iou"]["est"]
    for st in ("lv", "la"):
        R = out["responsiveness"]["bad"][st]
        assert R["interpretable"] is False and "uncentered" in R["raw_not_interpretable"]
    assert out["contraction"]["bad"]["interpretable"] is False
    assert out["interpretable"]["bad"] == {"lv": False, "la": False}
    assert M.interpretable(0.6, 0.5) and not M.interpretable(0.5, 0.5)
    # gated contrast
    c = an.contrast("bad", "prior")
    assert c["lv"]["r_sys_centered"]["interpretable"] is False
    assert "est" in c["lv"]["mean_iou"]


def test_contrast_with_itself_is_zero(data):
    half = arm_from("half", data, half_way(data))
    an, out = run(data, [half])
    an.arms["half2"] = half
    for k in list(an.suff):
        if k[0] == "half":
            an.suff[("half2",) + k[1:]] = an.suff[k]
    out["interpretable"]["half2"] = out["interpretable"]["half"]
    c = an.contrast("half", "half2")
    for st in ("lv", "la"):
        for m in ("mean_iou", "r_sys_uncentered", "r_sys_centered"):
            r = c[st][m]
            assert r["est"] == 0.0 and r["ci"] == [0.0, 0.0]


def test_skill_formula(data):
    assert M.skill(0.9, 0.7) == pytest.approx((0.9 - 0.7) / 0.3)
    assert S.f_skill(np.array([[9.0, 7.0, 10.0]]))[0] == pytest.approx(2 / 3)
    _, out = run(data, [arm_from("oracle", data, lambda f, st: list(f["ref"][st]))])
    ch = out["center_hit"]["oracle"]["la"]
    p = out["center_hit"]["prior"]["la"]["center_hit"]["est"]
    assert ch["center_hit"]["est"] == 1.0
    assert p < 1
    assert ch["skill"]["est"] == pytest.approx(1.0)
    assert "skill" not in out["center_hit"]["oracle"]["lv"]


def test_breakdowns_point_estimates(data):
    _, out = run(data, [arm_from("half", data, half_way(data))])
    b = out["breakdowns"]["half"]["lv"]
    assert b["view=2CH"]["n_pairs"] + b["view=4CH"]["n_pairs"] == len(data.pairs)
    assert b["view=2CH"]["r_sys_uncentered"] == pytest.approx(0.5)
    n_iq = sum(b[f"ImageQuality={q}"]["n_pairs"] for q in ("Good", "Medium", "Poor"))
    assert n_iq == len(data.pairs)


def test_bootstrap_identical_between_runs():
    outs = []
    for _ in range(2):
        S._matrices.cache_clear()
        d = FakeData(n_pat=12, seed=3, n_resamples=200)
        _, out = run(d, [arm_from("half", d, half_way(d))])
        outs.append(json.dumps(A.clean_json(out), sort_keys=True))
    assert outs[0] == outs[1]


# ---------------------------------------------------------------- unit metrics
def test_area_change_and_excursion():
    ed, es = [0.0, 0.0, 1.0, 1.0], [0.1, 0.1, 0.9, 0.9]
    assert M.area_change(ed, es) == pytest.approx(1 - 0.64)
    assert M.width_shortening(ed, es) == pytest.approx(0.2)
    assert M.bottom_excursion_mm(ed, es, H=500, spacing_y_mm=0.3) == pytest.approx(0.1 * 150)


def test_pred_delta_missing():
    d, miss = M.pred_delta(None, [0, 0, 1, 1])
    assert miss and np.all(d == 0)
    d, miss = M.pred_delta([0, 0, 1, 1], [0.1, 0, 1, 0.8])
    assert not miss and np.allclose(d, [0.1, 0, 0, -0.2])


def test_lower_median_index():
    assert M.lower_median_index([0.3, 0.1, 0.9]) == 0
    assert M.lower_median_index([0.4, 0.1, 0.9, 0.2]) == 3   # sorted 0.1, 0.2 | 0.4, 0.9
    assert M.per_view_ratio([0.5, 0.5, 0.5, 0.5], [1, 1, 1, 1]) == pytest.approx(0.5)


def test_wall_scores_on_mask():
    m = np.zeros((10, 20), bool)
    m[2:6, 4:8] = True
    cin, frac = M.wall_scores([4 / 20, 2 / 10, 8 / 20, 6 / 10], m)
    assert cin == 1.0 and frac == pytest.approx(1.0)
    assert M.wall_scores(None, m) == (0.0, 0.0)


# ---------------------------------------------------------------- reader
def _row(qid_parts, status, box):
    pid, view, phase, struct, cond = qid_parts
    return {"qid": f"{pid}_{view}_{phase}|{struct}|{cond}", "pid": pid, "view": view,
            "phase": phase, "struct": struct, "cond": cond, "status": status, "box_norm": box}


def test_reader_clipping_and_status(tmp_path):
    rows = [_row(("patient0001", "2CH", "ED", "lv", "clean"), "box", [-0.1, 0.2, 1.3, 0.8]),
            _row(("patient0001", "2CH", "ES", "lv", "clean"), "box", [1.1, 0.2, 1.3, 0.8]),
            _row(("patient0001", "4CH", "ED", "lv", "clean"), "declined", [0.1, 0.1, 0.2, 0.2]),
            _row(("patient0001", "4CH", "ES", "lv", "warp_lv_110"), "unparseable", None)]
    p = tmp_path / "p.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    preds, info = read_predictions(str(p))
    assert preds[("patient0001_2CH_ED", "lv", "clean")] == {"status": "box",
                                                            "box": [0.0, 0.2, 1.0, 0.8]}
    assert preds[("patient0001_2CH_ES", "lv", "clean")] == {"status": "none", "box": None}
    assert preds[("patient0001_4CH_ED", "lv", "clean")] == {"status": "declined", "box": None}
    assert preds[("patient0001_4CH_ES", "lv", "warp_lv_110")]["status"] == "unparseable"
    assert info["n_clipped"] == 1 and info["n_zero_area"] == 1
    assert info["n_box_dropped_non_box_status"] == 1
    assert clip_box([0.5, 0.5, 0.5, 0.9]) is None


def test_reader_rejects_bad_rows(tmp_path):
    bad = [_row(("patient0001", "2CH", "ED", "lv", "clean"), "box", None),
           _row(("patient0001", "2CH", "ED", "lv", "warp_la_110"), "none", None),
           dict(_row(("patient0001", "2CH", "ED", "lv", "clean"), "none", None), qid="x|lv|clean")]
    for r in bad:
        p = tmp_path / "b.jsonl"
        p.write_text(json.dumps(r) + "\n")
        with pytest.raises(ValueError):
            read_predictions(str(p))
    p = tmp_path / "dup.jsonl"
    r = _row(("patient0001", "2CH", "ED", "lv", "clean"), "none", None)
    p.write_text(json.dumps(r) + "\n" + json.dumps(r) + "\n")
    with pytest.raises(ValueError):
        read_predictions(str(p))


def test_warp_truth_scale_keys(tmp_path):
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"a_2CH_ED|lv|1.10": [0, 0, 1, 1], "a_2CH_ED|la|110": [0, 0, 1, 1],
                             "a_2CH_ES|lv|0.9": [0, 0, 1, 1]}))
    w = read_warp_truth(str(p))
    assert set(w) == {("a_2CH_ED", "lv", 1.1), ("a_2CH_ED", "la", 1.1), ("a_2CH_ES", "lv", 0.9)}
