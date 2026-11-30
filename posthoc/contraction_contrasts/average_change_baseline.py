"""Post hoc: the error of an "average change for every patient" baseline for the bottom-edge
excursion (test set, LV), next to the errors of the models.

Post hoc: added on 2026-11-29, after the test results were known, after an independent reading
pointed out that the image-blind box (which does not move) is not the baseline for this quantity.
Not part of PRESPEC.md. The quantity is box-derived (MAPSE-like); it is not MAPSE.

Baseline: every test view gets one constant per view type (2CH, 4CH): the mean reference
bottom-edge excursion over the training patients (database_split/subgroup_training.txt) of that
view type, with the same function (fth.metrics.bottom_excursion_mm), the same reference boxes (the
frame index of the training split, data/derived/index_trainval.json, as built by
scripts/build_index.py) and the same pixel spacing source (CAMUS NIfTI header of the ED frame) as
the test analysis. The two constants are fitted on training data only and stay fixed in every
resample.

Error: mean absolute error over the test pairs of the frozen analysis for this quantity (every
pair with a reference box at ED and ES; no pair is dropped for a model's missing box). Interval:
the patient bootstrap of the test analysis (fth.stats.Bootstrap over the 50 test patients in
split-list order, 2,000 resamples, seed 0, percentile 95%). Paired contrasts on the same
resamples: each model's mean absolute error (its pairs as in the analysis) minus the baseline's.

Usage (from the repository root; it reads the test split, so the caller sets FTH_UNSEAL_TEST=1):
    FTH_UNSEAL_TEST=1 .venv/bin/python -I posthoc/contraction_contrasts/average_change_baseline.py \
        [--results-dir data/reproduce/test/out] [--metrics results/test/metrics.json] \
        [--train-index data/derived/index_trainval.json] [--root data/camus] \
        [--out posthoc/contraction_contrasts/results]
Writes <out>/average_change_baseline.json and <out>/average_change_baseline.md. The model errors
must reproduce results/test/metrics.json exactly (self-check), else nothing is written.
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
from fth import metrics as M  # noqa: E402
from fth import stats as S  # noqa: E402
from fth.predio import read_predictions  # noqa: E402

_spec = importlib.util.spec_from_file_location("contraction_contrasts_analyze", os.path.join(HERE, "analyze.py"))
CC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CC)

ARMS = ("vlm_a_ep6", "vlm_a_vt_ep6", "detector", "unet")
NOTE = ("post hoc: added on 2026-11-29 after the test results were known; not part of PRESPEC.md; "
        "box-derived quantity (MAPSE-like bottom-edge excursion), not MAPSE")


def reference_excursions(d, s="lv"):
    """[(patient index, view, reference excursion mm)] over the pairs of a Data object with a
    reference box at ED and ES: the reference side of the pair loop of Analysis.contraction."""
    out = []
    for (ied, ies) in d.pairs:
        fe, fs = d.frames[ied], d.frames[ies]
        t0, t1 = fe["ref"].get(s), fs["ref"].get(s)
        if t0 is None or t1 is None:
            continue
        out.append((fe["pi"], fe["view"], M.bottom_excursion_mm(t0, t1, fe["H"], d.spacing_y(fe["pid"], fe["view"]))))
    return out


def view_constants(rows):
    """{view: (mean excursion mm, number of views)} of [(pi, view, e)] rows."""
    out = {}
    for v in sorted({r[1] for r in rows}):
        e = [r[2] for r in rows if r[1] == v]
        out[v] = (float(np.mean(e)), len(e))
    return out


def baseline_stat(B, test_rows, constants):
    """(estimate, resampled values) of the mean absolute error of the constant prediction; the
    constants are fixed (fitted outside the resampled patients)."""
    pi = np.array([r[0] for r in test_rows], int)
    err = np.array([abs(constants[r[1]] - r[2]) for r in test_rows], float)
    return B.stat(B.per_patient(pi, np.stack([err, np.ones(len(pi))], 1)), S.f_mean)


def model_stat(B, rows):
    """(estimate, resampled values) of a model's mean absolute error from CC.pair_rows rows (as
    Analysis.contraction computes bottom_excursion_mm_mae)."""
    pi = np.array([r["pi"] for r in rows], int)
    err = np.abs(np.array([r["e_p"] for r in rows]) - np.array([r["e_t"] for r in rows]))
    return B.stat(B.per_patient(pi, np.stack([err, np.ones(len(pi))], 1)), S.f_mean)


def contrast(first, second):
    """first minus second on the same resamples; 'includes_0' is lo <= 0 <= hi."""
    (ea, va), (eb, vb) = first, second
    r = S.summarize(ea - eb, np.asarray(va) - np.asarray(vb))
    r["includes_0"] = bool(r["ci"][0] <= 0 <= r["ci"][1])
    return r


def summary(st):
    r = S.summarize(*st)
    r["includes_0"] = bool(r["ci"][0] <= 0 <= r["ci"][1])
    return r


def run(test, train, arms):
    """test, train: Data objects (scripts/analyze.py); arms: {name: Arm}. Returns the result dict."""
    tr = reference_excursions(train)
    te = reference_excursions(test)
    const = view_constants(tr)
    cin = view_constants(te)
    B = test.boot
    base = baseline_stat(B, te, {v: c[0] for v, c in const.items()})
    insample = baseline_stat(B, te, {v: c[0] for v, c in cin.items()})
    per, n_pairs = {}, {}
    for name, arm in arms.items():
        rows = CC.pair_rows(test, arm)
        per[name] = model_stat(B, rows)
        n_pairs[name] = len(rows)
    e_te = np.array([r[2] for r in te])
    return {
        "post_hoc": True, "note": NOTE,
        "quantity": "bottom_excursion_mm_mae", "struct": "lv",
        "baseline": "every test view predicted by the mean reference bottom-edge excursion of the training patients "
                    "of its view type (2CH, 4CH); constants fitted on the training split only, fixed in every resample",
        "training_constants_mm": {v: c[0] for v, c in const.items()},
        "training_views_per_view_type": {v: c[1] for v, c in const.items()},
        "n_training_patients": len(train.patients),
        "n_test_views": len(te), "n_test_patients": len(test.patients),
        "baseline_mae": summary(base),
        "in_sample_variant": {"test_constants_mm": {v: c[0] for v, c in cin.items()},
                              "test_views_per_view_type": {v: c[1] for v, c in cin.items()},
                              "mae_est": float(insample[0]),
                              "note": "the same baseline with the test mean per view type (in-sample; for comparison only)"},
        "test_reference_excursion_mm": {"mean": float(e_te.mean()), "sd": float(e_te.std(ddof=1)),
                                        "by_view": {v: {"mean": float(np.mean([r[2] for r in te if r[1] == v])),
                                                        "sd": float(np.std([r[2] for r in te if r[1] == v], ddof=1))}
                                                    for v in sorted({r[1] for r in te})}},
        "models": {n: {"mae": summary(per[n]), "n_pairs": n_pairs[n]} for n in arms},
        "contrasts": [{"contrast": f"{n} - average_change_baseline", **contrast(per[n], base)} for n in arms],
        "method": "paired patient bootstrap of the test analysis (fth.stats.Bootstrap over the test patients in "
                  "split-list order, 2,000 resamples, seed 0, percentile 95%); model minus baseline on the same "
                  "resamples; per-pair values of scripts/analyze.py Analysis.contraction",
    }


def self_check(res, metrics):
    probs = []
    for n, v in res["models"].items():
        ref = metrics["contraction"][n]["bottom_excursion_mm_mae"]
        if (v["mae"]["est"], v["mae"]["ci"]) != (ref["est"], ref["ci"]):
            probs.append(f"{n}: {v['mae']['est']!r} {v['mae']['ci']!r} vs {ref['est']!r} {ref['ci']!r}")
    return probs


def table(res):
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    b = res["baseline_mae"]
    L = ["# Post hoc: an \"average change for every patient\" baseline for the bottom-edge excursion (test set, LV)", "",
         "**Post hoc:** added on 2026-11-29, after the test results were known; not part of PRESPEC.md. "
         "Box-derived (MAPSE-like), not MAPSE. An interval that includes 0 is not separated.", "",
         "Baseline: each test view gets the mean reference bottom-edge excursion of the training patients of its view "
         "type: " + ", ".join(f"{v} {f3(c)} mm ({res['training_views_per_view_type'][v]} views)"
                              for v, c in res["training_constants_mm"].items()) + ".", "",
         f"Test views: {res['n_test_views']} ({res['n_test_patients']} patients); reference excursion mean "
         f"{f3(res['test_reference_excursion_mm']['mean'])} mm, SD {f3(res['test_reference_excursion_mm']['sd'])} mm.", "",
         "| | mean absolute error, mm | 95% interval | pairs |", "|---|---|---|---|",
         f"| average-change baseline | {f3(b['est'])} | [{f3(b['ci'][0])}, {f3(b['ci'][1])}] | {res['n_test_views']} |"]
    for n, v in res["models"].items():
        L.append(f"| {n} | {f3(v['mae']['est'])} | [{f3(v['mae']['ci'][0])}, {f3(v['mae']['ci'][1])}] | {v['n_pairs']} |")
    L += ["", "| contrast (model minus baseline) | estimate, mm | 95% interval | includes 0 |", "|---|---|---|---|"]
    for c in res["contrasts"]:
        L.append(f"| {c['contrast']} | {f3(c['est'])} | [{f3(c['ci'][0])}, {f3(c['ci'][1])}] | "
                 f"{'yes (not separated)' if c['includes_0'] else 'no'} |")
    ins = res["in_sample_variant"]
    L += ["", "In-sample variant for comparison (test mean per view type: "
          + ", ".join(f"{v} {f3(c)} mm" for v, c in ins["test_constants_mm"].items())
          + f"): mean absolute error {f3(ins['mae_est'])} mm."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default="data/reproduce/test/out")
    ap.add_argument("--metrics", default="results/test/metrics.json")
    ap.add_argument("--prior", default="results/prior_train.json")
    ap.add_argument("--train-index", default="data/derived/index_trainval.json",
                    help="frame index of the training split (scripts/build_index.py --split train val)")
    ap.add_argument("--root", default=None, help="CAMUS root (default: the analysis default)")
    ap.add_argument("--out", default="posthoc/contraction_contrasts/results")
    a = ap.parse_args(argv)
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        sys.exit("refusing: this analysis reads the test split; run it with FTH_UNSEAL_TEST=1 "
                 "(reading only; no model is run)")
    if not os.path.exists(a.train_index):
        sys.exit(f"the training frame index {a.train_index} is missing; build it from a CAMUS copy with "
                 "scripts/build_index.py --split train val")
    AN = CC.load_analysis()
    m = json.load(open(a.metrics))
    root = a.root or AN.DEFAULT_ROOT
    test = AN.Data("test", os.path.join(a.results_dir, "derived", "index_test.json"), root, a.prior,
                   os.path.join(a.results_dir, "derived", "warp_truth_test.json"))
    train = AN.Data("train", a.train_index, root, a.prior, None)
    src = m["meta"]["arm_sources"]
    arms = {}
    for n in ARMS:
        preds, info = read_predictions(os.path.join(a.results_dir, "preds", src[n]))
        arms[n] = AN.Arm(n, preds, info, source=src[n])
    res = run(test, train, arms)
    probs = self_check(res, m)
    if probs:
        sys.exit("SELF-CHECK FAILED: the model errors do not reproduce " + a.metrics + "; nothing written:\n  "
                 + "\n  ".join(probs))
    res["self_check"] = {"reference": a.metrics, "n_values": 3 * len(ARMS), "passed": True}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "average_change_baseline.json"), "w"), indent=1)
    open(os.path.join(a.out, "average_change_baseline.md"), "w").write(table(res))
    b = res["baseline_mae"]
    print(f"self-check passed; baseline mean absolute error {b['est']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}] mm "
          f"over {res['n_test_views']} test views -> {a.out}")
    return res


if __name__ == "__main__":
    main()
