"""Post hoc: agreement of the box-derived bottom-edge excursion with the reference (test set, LV).

Post hoc: defined on 2026-11-30, after the test results were known; no plan was written beforehand. Not part
of PRESPEC.md. Descriptive only: no intervals. The quantity is box-derived (MAPSE-like); it is not MAPSE.

For each model (VLM-A at 6 epochs, the vision-tower run, the detector, the U-Net) and for the average-rise
baseline of posthoc/contraction_contrasts (one training constant per view type), over the test views of the
analysis: n, bias (mean of box-derived minus reference, mm), SD of the differences (ddof=1), the 95% limits of
agreement (bias plus or minus 1.96 SD), the number of views outside the limits, Pearson r of box-derived and
reference, and the mean absolute difference (which must equal bottom_excursion_mm_mae of
results/test/metrics.json). Also the bias of the image-blind box, which does not move, and per-view counts: for
each model the views whose absolute difference exceeds 5 mm, and for the vision-tower run against the main recipe
the views where the main recipe's absolute difference is larger, smaller or equal.

The per-view values come through the frozen analysis path: the Data and Arm objects of scripts/analyze.py and
the pair loop of Analysis.contraction (fth.figures.excursion_by_view, the values the evidence figure plots).

Usage (from the repository root; it reads the test split, so the caller sets FTH_UNSEAL_TEST=1):
    FTH_UNSEAL_TEST=1 .venv/bin/python -I posthoc/agreement/analyze.py [--results-dir data/reproduce/test/out] \
        [--out posthoc/agreement/results]
Writes <out>/agreement.json. No model is run.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
from fth import figures as F  # noqa: E402

ARMS = ("vlm_a_ep6", "vlm_a_vt_ep6", "detector", "unet")
METRICS = os.path.join(REPO, "results", "test", "metrics.json")
BASELINE = os.path.join(REPO, "posthoc", "contraction_contrasts", "results", "average_change_baseline.json")
NOTE = ("post hoc: defined on 2026-11-30 after the test results were known, without a plan written beforehand; "
        "not part of PRESPEC.md; descriptive (no intervals); box-derived (MAPSE-like), not MAPSE")


def agreement(reference, derived):
    """Bland-Altman summary of derived minus reference (mm)."""
    r, d = np.asarray(reference, float), np.asarray(derived, float)
    diff = d - r
    bias, sd = float(diff.mean()), float(diff.std(ddof=1))
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    return {"n": int(len(diff)), "bias_mm": bias, "sd_mm": sd, "limits_mm": [lo, hi], "half_width_mm": 1.96 * sd,
            "n_outside_limits": int(((diff < lo) | (diff > hi)).sum()),
            "pearson_r": float(np.corrcoef(d, r)[0, 1]) if np.std(d) > 0 else None,
            "mean_abs_difference_mm": float(np.abs(diff).mean())}


def counts(by_view, threshold_mm=5.0):
    """Per-view counts over the views common to the models: for each model the number of views whose absolute
    difference exceeds threshold_mm, and for the vision-tower run against the main recipe the number of views where
    the main recipe's absolute difference is larger, smaller and equal."""
    keys = [k for k in by_view["vlm_a_ep6"] if all(k in by_view[a] for a in ARMS)]
    ad = {a: np.array([abs(by_view[a][k][1] - by_view[a][k][0]) for k in keys]) for a in ARMS}
    m, v = ad["vlm_a_ep6"], ad["vlm_a_vt_ep6"]
    return {"n_views": len(keys), "threshold_mm": threshold_mm,
            "views_abs_difference_above_threshold": {a: int((ad[a] > threshold_mm).sum()) for a in ARMS},
            "vlm_a_ep6_vs_vlm_a_vt_ep6": {"main_larger": int((m > v).sum()), "main_smaller": int((m < v).sum()),
                                          "equal": int((m == v).sum())}}


def run(by_view, prior_by_view, constants):
    """by_view: {arm: {(pid, view): (reference mm, box-derived mm)}}; prior_by_view: the same for the image-blind
    box; constants: {view type: mm} of the average-rise baseline."""
    out = {"post_hoc": True, "note": NOTE, "quantity": "bottom-edge excursion, mm (box-derived)", "struct": "lv",
           "arms": {}}
    for a in ARMS:
        v = list(by_view[a].values())
        out["arms"][a] = agreement([x[0] for x in v], [x[1] for x in v])
    ref = by_view["vlm_a_ep6"]
    keys = list(ref)
    out["average_rise_baseline"] = {**agreement([ref[k][0] for k in keys], [constants[k[1]] for k in keys]),
                                    "constants_mm": dict(constants),
                                    "source": "posthoc/contraction_contrasts/results/average_change_baseline.json"}
    out["view_counts"] = counts(by_view)
    pv = list(prior_by_view.values())
    out["image_blind_box"] = {"n": len(pv), "bias_mm": float(np.mean([x[1] - x[0] for x in pv])),
                              "note": "the image-blind box does not move: its excursion is 0 in every view"}
    return out


def self_check(res, metrics):
    probs = []
    for a in ARMS:
        want = metrics["contraction"][a]["bottom_excursion_mm_mae"]["est"]
        got = res["arms"][a]["mean_abs_difference_mm"]
        if abs(got - want) > 1e-9:
            probs.append(f"{a}: mean absolute difference {got!r} vs bottom_excursion_mm_mae {want!r}")
    return probs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default="data/reproduce/test/out")
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default=os.path.join("posthoc", "agreement", "results"))
    a = ap.parse_args(argv)
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        sys.exit("refusing: this analysis reads the test split; run it with FTH_UNSEAL_TEST=1 (reading only; no model is run)")
    AN, data, arms, an = F.load_test_analysis(a.results_dir, a.root)
    by_view = {n: F.excursion_by_view(data, arms[n]) for n in ARMS}
    prior = AN.prior_arm("prior", data.prior, data, ("lv",))
    res = run(by_view, F.excursion_by_view(data, prior), json.load(open(BASELINE))["training_constants_mm"])
    probs = self_check(res, json.load(open(METRICS)))
    if probs:
        sys.exit("SELF-CHECK FAILED; nothing written:\n  " + "\n  ".join(probs))
    res["self_check"] = {"mean_abs_difference_equals": "results/test/metrics.json contraction bottom_excursion_mm_mae",
                         "tolerance": 1e-9, "passed": True}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "agreement.json"), "w"), indent=1)
    for k, v in list(res["arms"].items()) + [("average_rise_baseline", res["average_rise_baseline"])]:
        print("%-22s n %d  bias %+.2f  SD %.2f  limits [%.1f, %.1f]  outside %d  r %s" % (
            k, v["n"], v["bias_mm"], v["sd_mm"], *v["limits_mm"], v["n_outside_limits"],
            "%.3f" % v["pearson_r"] if v["pearson_r"] is not None else "n/a"))
    print("view counts", res["view_counts"])
    print("image-blind box bias %+.2f mm -> %s" % (res["image_blind_box"]["bias_mm"], a.out))
    return res


if __name__ == "__main__":
    main()
