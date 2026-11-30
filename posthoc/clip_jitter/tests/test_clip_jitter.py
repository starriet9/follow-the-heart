"""posthoc/clip_jitter/analyze.py: the roughness on synthetic series (a straight line, white noise), independence of
the stored frame order, a missing box, and (only when the caller has set FTH_UNSEAL_TEST=1 and the inputs are present)
the full run against the saved files."""
import csv
import importlib.util
import json
import os

import numpy as np
import pytest

from fth import stats as S

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(FOLDER))
_spec = importlib.util.spec_from_file_location("clip_jitter_analyze", os.path.join(FOLDER, "analyze.py"))
CJ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CJ)


def test_a_straight_line_has_no_jitter():
    t = np.arange(20, dtype=float)
    assert CJ.roughness(3.0 + 0.7 * t) == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(CJ.roughness(np.stack([t, 2 * t, -t, 5 + 0 * t], 1)), 0.0, atol=1e-12)


def test_white_noise_of_sd_s_gives_about_s():
    rng = np.random.default_rng(0)
    s = 0.8
    x = 2.0 + 0.3 * np.arange(20000) + rng.normal(0, s, 20000)
    assert CJ.roughness(x) == pytest.approx(s, rel=0.03)


def test_the_stored_frame_order_does_not_matter():
    rng = np.random.default_rng(1)
    n = 15
    boxes = [[100 + rng.normal(0, 1), 80 + rng.normal(0, 1), 300 + rng.normal(0, 1), 350 - 4 * i + rng.normal(0, 1.5)] for i in range(n)]
    fwd, _ = CJ.clip_series(boxes, 0, n - 1, 0.3, 0.3)                    # stored ED -> ES
    rev, _ = CJ.clip_series(boxes[::-1], n - 1, 0, 0.3, 0.3)              # the same clip stored ES -> ED
    assert np.allclose(fwd, rev)
    assert CJ.clip_values(fwd) == CJ.clip_values(rev)


def test_a_missing_box_is_reported_not_filled():
    boxes = [[100, 80, 300, 350 - 4 * i] for i in range(10)]
    boxes[4] = None
    pos, missing = CJ.clip_series(boxes, 0, 9, 0.3, 0.3)
    assert pos is None and missing == [4]


def test_contrasts_and_counts_on_synthetic_clips():
    pats = [f"p{i}" for i in range(10)]
    B = S.Bootstrap(pats, n_resamples=200, seed=0)
    per = {"reference": {}, "vlm_a_ep6": {}, "vlm_a_vt_ep6": {}, "detector": {}, "unet": {}}
    for i, p in enumerate(pats[:8]):                       # two patients without a clip
        for n, v in (("reference", 0.1), ("vlm_a_ep6", 1.5 + 0.1 * i), ("vlm_a_vt_ep6", 0.8), ("detector", 0.5), ("unet", 0.3)):
            per[n][(p, "4CH")] = {"bottom": v, "four_edge_mean": v + 0.1}
    per["detector"][("p7", "4CH")] = None                  # a clip left out for one model
    out = CJ.summarize(B, B.pindex, per, list(per))
    assert out["means"]["vlm_a_ep6"]["bottom"]["est"] == pytest.approx(np.mean([1.5 + 0.1 * i for i in range(8)]))
    assert out["means"]["detector"]["bottom"]["n_clips"] == 7
    c = {(x["contrast"], x["quantity"]): x for x in out["contrasts"]}
    v = c[("vlm_a_vt_ep6 - vlm_a_ep6", "bottom")]
    assert v["est"] < 0 and v["n_clips_second_above_first"] == 8 and not v["includes_0"]
    assert c[("detector - vlm_a_ep6", "bottom")]["n_clips"] == 7


def test_saved_result_is_consistent():
    r = json.load(open(os.path.join(FOLDER, "results", "clip_jitter.json")))
    assert r["post_hoc"] is True and r["n_clips"] == 28 == len(r["clips"])
    rows = list(csv.DictReader(open(os.path.join(FOLDER, "results", "clip_jitter_per_clip.csv"))))
    assert len(rows) == 28 * 5
    for n in ("reference", "vlm_a_ep6", "vlm_a_vt_ep6", "detector", "unet"):
        x = [float(t["bottom_edge_mm"]) for t in rows if t["model"] == n]
        assert np.mean(x) == pytest.approx(r["means"][n]["bottom"]["est"], abs=1e-12)
    gif = json.load(open(os.path.join(REPO, "results", "test", "metrics.json")))["gif_case"]
    assert r["n_clips"] == gif["n_candidates"]


def test_refuses_without_the_flag(monkeypatch):
    monkeypatch.delenv("FTH_UNSEAL_TEST", raising=False)
    with pytest.raises(SystemExit) as e:
        CJ.main(["--out", "unused"])
    assert "FTH_UNSEAL_TEST=1" in str(e.value)


def test_full_run_reproduces_the_saved_files(tmp_path, monkeypatch):
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        pytest.skip("reads the test split: run with FTH_UNSEAL_TEST=1 to include it")
    if not os.path.exists(os.path.join(REPO, "data", "reproduce", "test", "out", "derived", "index_test.json")):
        pytest.skip("the test session's inputs are not on this machine")
    monkeypatch.chdir(REPO)
    CJ.main(["--out", str(tmp_path)])
    for f in ("clip_jitter.json", "clip_jitter_per_clip.csv"):
        assert open(tmp_path / f).read() == open(os.path.join(FOLDER, "results", f)).read(), f
