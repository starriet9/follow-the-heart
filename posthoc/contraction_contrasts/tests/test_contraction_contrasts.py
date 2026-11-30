"""posthoc/contraction_contrasts/analyze.py: the paired contrast and the self-check on synthetic
data, and, where the test session's inputs are on this machine, the full run: the self-check
against results/test/metrics.json passes and the headline contrast equals the saved value."""
import importlib.util
import json
import os

import numpy as np
import pytest

from fth import stats as S

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(FOLDER))
_spec = importlib.util.spec_from_file_location("contraction_contrasts_analyze",
                                               os.path.join(FOLDER, "analyze.py"))
CC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CC)


def synthetic_rows(rng, n_pat, noise):
    rows = []
    for p in range(n_pat):
        ef = rng.uniform(30, 70)
        for _ in range(2):                         # two views per patient
            a_t = rng.uniform(0.2, 0.5)
            e_t = rng.uniform(4, 14)
            rows.append({"pi": p, "EF": ef, "a_t": a_t, "a_p": a_t + rng.normal(0, noise),
                         "e_t": e_t, "e_p": e_t + rng.normal(0, 10 * noise)})
    return rows


def test_paired_contrast_and_self_check_on_synthetic_data():
    rng = np.random.default_rng(1)
    B = S.Bootstrap([f"p{i}" for i in range(30)], n_resamples=300, seed=0)
    names = sorted({x for c in CC.CONTRASTS for x in c})
    per = {n: CC.stats_of(B, synthetic_rows(rng, 30, 0.02 if "vt" in n or n in ("unet", "detector") else 0.08))
           for n in names}
    recs = CC.contrasts(per)
    assert len(recs) == len(CC.CONTRASTS) * len(CC.QUANT)
    assert all(r["post_hoc"] is True and "not part of PRESPEC.md" in r["note"] for r in recs)
    r = next(x for x in recs if (x["contrast"], x["quantity"]) == CC.HEADLINE)
    ea, va = per["vlm_a_vt_ep6"]["bottom_excursion_mm_mae"]
    eb, vb = per["vlm_a_ep6"]["bottom_excursion_mm_mae"]
    assert r["est"] == ea - eb                     # first minus second, the same resamples
    assert r["ci"] == S.summarize(ea - eb, np.asarray(va) - np.asarray(vb))["ci"]
    assert r["est"] < 0 and r["excludes_0"]        # the planted smaller error of the first arm
    # the self-check: exact reproduction passes, any difference is reported
    fake = {"contraction": {n: {"interpretable": True, **{q: S.summarize(*per[n][q]) for q in CC.QUANT}}
                            for n in names}}
    worst, probs = CC.reproduction_check(per, fake)
    assert worst == 0 and probs == []
    fake["contraction"]["unet"]["bottom_excursion_mm_mae"]["ci"][0] += 1e-12
    worst, probs = CC.reproduction_check(per, fake)
    assert probs and "unet bottom_excursion_mm_mae lo" in probs[0]


def test_refuses_without_the_unseal_flag(monkeypatch):
    monkeypatch.delenv("FTH_UNSEAL_TEST", raising=False)
    with pytest.raises(SystemExit) as e:
        CC.main(["--out", "unused"])
    assert "FTH_UNSEAL_TEST=1" in str(e.value)


def test_full_run_reproduces_the_saved_results(tmp_path, monkeypatch):
    """Needs FTH_UNSEAL_TEST=1 from the caller, the test session's inputs (index, predictions) and
    the CAMUS headers, which the repository does not ship; skipped otherwise (the test never lifts
    the seal itself)."""
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        pytest.skip("reads the test split: run with FTH_UNSEAL_TEST=1 to include it")
    rd = os.path.join(REPO, "data", "reproduce", "test", "out")
    need = [os.path.join(rd, "derived", "index_test.json"),
            os.path.join(rd, "preds", "vlm_a_ep6_test.jsonl"),
            os.path.join(REPO, "data", "camus", "database_split", "subgroup_testing.txt")]
    if not all(os.path.exists(p) for p in need):
        pytest.skip("the test session's inputs are not on this machine")
    monkeypatch.chdir(REPO)
    recs = CC.main(["--out", str(tmp_path)])           # exits non-zero if the self-check fails
    written = json.load(open(tmp_path / "contrasts.json"))
    assert written["self_check"]["passed"] is True and written["self_check"]["max_abs_difference"] == 0
    saved = json.load(open(os.path.join(FOLDER, "results", "contrasts.json")))
    key = lambda r: (r["contrast"], r["quantity"])  # noqa: E731
    s = {key(r): r for r in saved["contrasts"]}
    h = next(r for r in recs if key(r) == CC.HEADLINE)
    assert (h["est"], h["ci"]) == (s[CC.HEADLINE]["est"], s[CC.HEADLINE]["ci"])
    assert round(h["est"], 2) == -2.14 and [round(x, 2) for x in h["ci"]] == [-2.85, -1.5]
    assert all((r["est"], r["ci"]) == (s[key(r)]["est"], s[key(r)]["ci"]) for r in recs)
