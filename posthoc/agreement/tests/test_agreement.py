"""posthoc/agreement/analyze.py: the summary on synthetic data, the saved result against results/test/metrics.json,
and (only when the caller has set FTH_UNSEAL_TEST=1 and the inputs are present) the full run against the saved file."""
import importlib.util
import json
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(FOLDER))
_spec = importlib.util.spec_from_file_location("agreement_analyze", os.path.join(FOLDER, "analyze.py"))
AG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AG)
SAVED = json.load(open(os.path.join(FOLDER, "results", "agreement.json")))
METRICS = json.load(open(os.path.join(REPO, "results", "test", "metrics.json")))


def test_summary_on_synthetic_data():
    rng = np.random.default_rng(0)
    ref = rng.uniform(4, 14, 200)
    der = ref + 0.5 + rng.normal(0, 2.0, 200)
    s = AG.agreement(ref, der)
    d = der - ref
    assert s["bias_mm"] == pytest.approx(d.mean()) and s["sd_mm"] == pytest.approx(d.std(ddof=1))
    assert s["limits_mm"] == pytest.approx([d.mean() - 1.96 * d.std(ddof=1), d.mean() + 1.96 * d.std(ddof=1)])
    assert s["n_outside_limits"] == int(((d < s["limits_mm"][0]) | (d > s["limits_mm"][1])).sum())
    assert s["mean_abs_difference_mm"] == pytest.approx(np.abs(d).mean())
    assert s["pearson_r"] == pytest.approx(np.corrcoef(der, ref)[0, 1])


def test_saved_mean_absolute_differences_equal_the_analysis():
    for a in AG.ARMS:
        assert abs(SAVED["arms"][a]["mean_abs_difference_mm"] - METRICS["contraction"][a]["bottom_excursion_mm_mae"]["est"]) < 1e-9, a
    bl = json.load(open(AG.BASELINE))
    assert abs(SAVED["average_rise_baseline"]["mean_abs_difference_mm"] - bl["baseline_mae"]["est"]) < 1e-9
    assert SAVED["post_hoc"] is True


def test_saved_limits_follow_from_bias_and_sd():
    for v in list(SAVED["arms"].values()) + [SAVED["average_rise_baseline"]]:
        assert v["limits_mm"] == pytest.approx([v["bias_mm"] - 1.96 * v["sd_mm"], v["bias_mm"] + 1.96 * v["sd_mm"]], abs=1e-12)
        assert v["half_width_mm"] == pytest.approx(1.96 * v["sd_mm"], abs=1e-12)
        assert v["n"] == 100
    assert SAVED["image_blind_box"]["bias_mm"] == pytest.approx(-METRICS["contraction"]["vlm_a_ep6"]["bottom_excursion_mm_truth_mean"]["est"], abs=1e-9)


def test_refuses_without_the_flag(monkeypatch):
    monkeypatch.delenv("FTH_UNSEAL_TEST", raising=False)
    with pytest.raises(SystemExit) as e:
        AG.main(["--out", "unused"])
    assert "FTH_UNSEAL_TEST=1" in str(e.value)


def test_full_run_reproduces_the_saved_result(tmp_path, monkeypatch):
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        pytest.skip("reads the test split: run with FTH_UNSEAL_TEST=1 to include it")
    if not os.path.exists(os.path.join(REPO, "data", "reproduce", "test", "out", "derived", "index_test.json")):
        pytest.skip("the test session's inputs are not on this machine")
    monkeypatch.chdir(REPO)
    AG.main(["--out", str(tmp_path)])
    assert open(tmp_path / "agreement.json").read() == open(os.path.join(FOLDER, "results", "agreement.json")).read()


def test_view_counts_on_synthetic_data_and_in_the_saved_result():
    by = {a: {} for a in AG.ARMS}
    for i, (m, v, d, u) in enumerate([(6.0, 1.0, 5.5, 0.0), (1.0, 2.0, 0.0, 7.0), (3.0, 3.0, 0.0, 0.0), (5.0, 0.5, -5.1, 0.0)]):
        for a, x in zip(AG.ARMS, (m, v, d, u)):
            by[a][(f"p{i}", "4CH")] = (10.0, 10.0 + x)
    c = AG.counts(by)
    assert c["views_abs_difference_above_threshold"] == {"vlm_a_ep6": 1, "vlm_a_vt_ep6": 0, "detector": 2, "unet": 1}   # 5.0 is not above 5
    assert c["vlm_a_ep6_vs_vlm_a_vt_ep6"] == {"main_larger": 2, "main_smaller": 1, "equal": 1}
    s = SAVED["view_counts"]
    p = s["vlm_a_ep6_vs_vlm_a_vt_ep6"]
    assert s["n_views"] == 100 and p["main_larger"] + p["main_smaller"] + p["equal"] == 100
