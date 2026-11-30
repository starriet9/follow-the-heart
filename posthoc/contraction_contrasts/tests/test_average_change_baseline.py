"""posthoc/contraction_contrasts/average_change_baseline.py on synthetic data: the constants come
from the training split only, the bootstrap keeps them fixed, the contrast sign and the
"includes 0" rule; and, where the caller has set FTH_UNSEAL_TEST=1 and the inputs are on this
machine, the full run equals the saved result."""
import importlib.util
import json
import os

import numpy as np
import pytest

from fth import stats as S

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(FOLDER))
_spec = importlib.util.spec_from_file_location("average_change_baseline", os.path.join(FOLDER, "average_change_baseline.py"))
ACB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ACB)


class _Data:
    """The attributes of scripts/analyze.py Data that the baseline reads."""

    def __init__(self, n_pat, rises, seed=0, n_resamples=300, spacing=0.3, H=400):
        self.patients = [f"p{i}" for i in range(n_pat)]
        self.boot = S.Bootstrap(self.patients, n_resamples=n_resamples, seed=seed)
        self.frames, self.pairs, self._sp = [], [], spacing
        for i, pid in enumerate(self.patients):
            for v in ("2CH", "4CH"):
                mm = rises[(pid, v)]
                ed = [0.3, 0.2, 0.7, 0.8]
                es = [0.3, 0.2, 0.7, 0.8 - mm / (H * spacing)]
                for ph, b in (("ED", ed), ("ES", es)):
                    self.frames.append({"pid": pid, "view": v, "phase": ph, "fkey": f"{pid}_{v}_{ph}", "pi": i,
                                        "H": H, "EF": 50.0, "ref": {"lv": b}})
                self.pairs.append((len(self.frames) - 2, len(self.frames) - 1))

    def spacing_y(self, pid, view):
        return self._sp


class _Arm:
    def __init__(self, data, offset_mm):
        """Predicted boxes: the reference boxes with the ES bottom edge moved by offset_mm[pid, view]."""
        self.boxes = {}
        for (ied, ies) in data.pairs:
            fe, fs = data.frames[ied], data.frames[ies]
            self.boxes[fe["fkey"]] = fe["ref"]["lv"]
            o = offset_mm.get((fe["pid"], fe["view"]), 0.0) / (fe["H"] * data._sp)
            b = list(fs["ref"]["lv"])
            b[3] -= o
            self.boxes[fs["fkey"]] = b

    def get(self, fkey, s, cond=None):
        return "box", self.boxes[fkey]


def _rises(rng, n_pat, mean2, mean4, prefix="p"):
    return {(f"{prefix}{i}", v): float(rng.normal(m, 3.0)) for i in range(n_pat) for v, m in (("2CH", mean2), ("4CH", mean4))}


def test_constants_come_from_the_training_split_only():
    rng = np.random.default_rng(0)
    train = _Data(40, _rises(rng, 40, 9.0, 6.0))
    test = _Data(20, _rises(rng, 20, 7.0, 8.0))
    arms = {n: _Arm(test, {}) for n in ACB.ARMS}
    res = ACB.run(test, train, arms)
    for v in ("2CH", "4CH"):
        tr = [ACB.reference_excursions(train)[k][2] for k in range(len(train.pairs)) if train.frames[train.pairs[k][0]]["view"] == v]
        assert res["training_constants_mm"][v] == pytest.approx(np.mean(tr))
        assert res["training_views_per_view_type"][v] == 40
    # a different test set leaves the constants unchanged
    test2 = _Data(20, _rises(np.random.default_rng(9), 20, 3.0, 12.0))
    res2 = ACB.run(test2, train, {n: _Arm(test2, {}) for n in ACB.ARMS})
    assert res2["training_constants_mm"] == res["training_constants_mm"]
    assert res2["in_sample_variant"]["test_constants_mm"] != res["in_sample_variant"]["test_constants_mm"]
    assert res["n_test_views"] == 40 and res["n_test_patients"] == 20


def test_the_bootstrap_keeps_the_constants_fixed():
    rng = np.random.default_rng(1)
    test = _Data(15, _rises(rng, 15, 7.0, 8.0), n_resamples=50)
    rows = ACB.reference_excursions(test)
    const = {"2CH": 8.5, "4CH": 8.2}
    est, vals = ACB.baseline_stat(test.boot, rows, const)
    err = np.array([abs(const[v] - e) for _, v, e in rows])
    pi = np.array([p for p, _, _ in rows])
    assert est == pytest.approx(err.mean())
    for k in range(5):                         # each resample: the same constants, the resampled patients
        w = test.boot.counts[k][pi]
        assert vals[k] == pytest.approx((w * err).sum() / w.sum())


def test_contrast_sign_and_the_includes_zero_rule():
    rng = np.random.default_rng(2)
    train = _Data(40, _rises(rng, 40, 8.0, 8.0))
    test = _Data(30, _rises(rng, 30, 8.0, 8.0))
    arms = {"vlm_a_ep6": _Arm(test, {k: 6.0 for k in [(p, v) for p in test.patients for v in ("2CH", "4CH")]}),  # 6 mm off
            "vlm_a_vt_ep6": _Arm(test, {}), "detector": _Arm(test, {}), "unet": _Arm(test, {})}          # exact
    res = ACB.run(test, train, arms)
    c = {r["contrast"]: r for r in res["contrasts"]}
    b = res["baseline_mae"]["est"]
    assert c["unet - average_change_baseline"]["est"] == pytest.approx(-b) and c["unet - average_change_baseline"]["ci"][1] < 0
    assert not c["unet - average_change_baseline"]["includes_0"]
    assert c["vlm_a_ep6 - average_change_baseline"]["est"] == pytest.approx(6.0 - b) and c["vlm_a_ep6 - average_change_baseline"]["est"] > 0
    assert res["models"]["vlm_a_ep6"]["mae"]["est"] == pytest.approx(6.0) and res["models"]["unet"]["n_pairs"] == 60
    # an interval end at exactly 0 counts as including 0
    r = ACB.contrast((0.5, np.r_[np.zeros(40), np.ones(360)]), (0.0, np.zeros(400)))
    assert r["ci"][0] == 0.0 and r["includes_0"] is True


def test_refuses_without_the_flag(monkeypatch):
    monkeypatch.delenv("FTH_UNSEAL_TEST", raising=False)
    with pytest.raises(SystemExit) as e:
        ACB.main(["--out", "unused"])
    assert "FTH_UNSEAL_TEST=1" in str(e.value)


def test_full_run_reproduces_the_saved_result(tmp_path, monkeypatch):
    """Needs FTH_UNSEAL_TEST=1 from the caller, the test session's outputs, the training frame index
    and the CAMUS headers; skipped otherwise (the test never lifts the seal itself)."""
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        pytest.skip("reads the test split: run with FTH_UNSEAL_TEST=1 to include it")
    rd = os.path.join(REPO, "data", "reproduce", "test", "out")
    need = [os.path.join(rd, "derived", "index_test.json"), os.path.join(REPO, "data", "derived", "index_trainval.json"),
            os.path.join(REPO, "data", "camus", "database_split", "subgroup_testing.txt")]
    if not all(os.path.exists(p) for p in need):
        pytest.skip("the inputs are not on this machine")
    monkeypatch.chdir(REPO)
    ACB.main(["--out", str(tmp_path)])
    for f in ("average_change_baseline.json", "average_change_baseline.md"):
        assert open(tmp_path / f).read() == open(os.path.join(FOLDER, "results", f)).read(), f
