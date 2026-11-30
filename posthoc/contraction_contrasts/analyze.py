"""Post hoc paired contrasts of box-derived contraction quantities on the test set (LV).

Post hoc: computed after the test results were known; not part of PRESPEC.md. The quantities are
box-derived (area change, width shortening, MAPSE-like bottom-edge excursion); they are not EF,
FAC or MAPSE.

Usage (from the repository root; it reads the test split, so the caller sets FTH_UNSEAL_TEST=1):
    FTH_UNSEAL_TEST=1 .venv/bin/python -I posthoc/contraction_contrasts/analyze.py \
        [--results-dir data/reproduce/test/out] [--metrics results/test/metrics.json] \
        [--root data/camus] [--out posthoc/contraction_contrasts/results]

Inputs: exactly those of the test analysis (scripts/pipeline/50_analyze_test.sh): the test index
and warp truth (<results-dir>/derived/), the test prediction files (<results-dir>/preds/<file>,
the files named in meta.arm_sources of results/test/metrics.json), the image-blind prior
results/prior_train.json and the CAMUS NIfTI headers (pixel spacing). No model is run;
results/test/ is only read.

Method: the per-pair values of scripts/analyze.py Analysis.contraction (the same Data and Arm
objects, the same pair loop and exclusion rule: a pair with a missing box is excluded for that
arm; fth.metrics.area_change, bottom_excursion_mm) and the same patient bootstrap
(fth.stats.Bootstrap over the 50 test patients in split-list order, 2,000 resamples, seed 0,
percentile 95% intervals), with the same statistic functions; a contrast is first minus second
on the same resamples. Self-check first: the per-arm estimates, intervals and non-finite counts
must reproduce results/test/metrics.json exactly, else nothing is written (non-zero exit).
Writes <out>/contrasts.json and <out>/contrasts.md.
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fth import metrics as M  # noqa: E402
from fth import stats as S  # noqa: E402
from fth.predio import read_predictions  # noqa: E402

NOTE = ("post hoc: computed after the test results were known; not part of PRESPEC.md; "
        "box-derived quantities (MAPSE-like excursion), not EF, FAC or MAPSE")
QUANT = ("bottom_excursion_mm_mae", "bottom_excursion_pearson_r", "area_change_spearman_with_truth",
         "patient_area_change_spearman_with_EF", "area_change_ratio_of_means")
CONTRASTS = (("vlm_a_vt_ep6", "vlm_a_ep6"), ("unet", "vlm_a_ep6"), ("detector", "vlm_a_ep6"),
             ("unet", "vlm_a_vt_ep6"), ("detector", "vlm_a_vt_ep6"),
             ("vlm_a_vt_seed1_ep6", "vlm_a_seed1_ep6"))
HEADLINE = ("vlm_a_vt_ep6 - vlm_a_ep6", "bottom_excursion_mm_mae")


def load_analysis():
    spec = importlib.util.spec_from_file_location("analysis", os.path.join(REPO, "scripts", "analyze.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pair_rows(d, arm, s="lv"):
    """The pair loop of scripts/analyze.py Analysis.contraction (same objects, same rule)."""
    rows = []
    for (ied, ies) in d.pairs:
        fe, fs = d.frames[ied], d.frames[ies]
        t0, t1 = fe["ref"].get(s), fs["ref"].get(s)
        if t0 is None or t1 is None:
            continue
        _, b0 = arm.get(fe["fkey"], s)
        _, b1 = arm.get(fs["fkey"], s)
        if b0 is None or b1 is None:
            continue                                    # excluded for this arm (missing box)
        sy = d.spacing_y(fe["pid"], fe["view"])
        rows.append({"pi": fe["pi"], "EF": fe["EF"],
                     "a_t": M.area_change(t0, t1), "a_p": M.area_change(b0, b1),
                     "e_t": M.bottom_excursion_mm(t0, t1, fe["H"], sy),
                     "e_p": M.bottom_excursion_mm(b0, b1, fe["H"], sy)})
    return rows


def stats_of(B, rows):
    """(estimate, resampled values) per quantity, as Analysis.contraction computes them."""
    A = {k: np.array([r[k] for r in rows], float) for k in ("a_t", "a_p", "e_t", "e_p", "EF")}
    pi = np.array([r["pi"] for r in rows], int)
    one = np.ones(len(pi))
    out = {
        "bottom_excursion_mm_mae": B.stat(B.per_patient(pi, np.stack([np.abs(A["e_p"] - A["e_t"]), one], 1)), S.f_mean),
        "bottom_excursion_pearson_r": B.stat(B.per_patient(pi, S.pearson_columns(A["e_p"], A["e_t"])), S.f_pearson),
        "area_change_spearman_with_truth": B.boot_items(pi, S.spearman, [A["a_p"], A["a_t"]]),
        "area_change_ratio_of_means": B.stat(B.per_patient(pi, np.stack([A["a_p"], A["a_t"]], 1)), S.f_ratio)}
    pts = sorted(set(pi.tolist()))
    pm = np.array([A["a_p"][pi == p].mean() for p in pts])
    ef = np.array([A["EF"][pi == p][0] for p in pts])
    out["patient_area_change_spearman_with_EF"] = B.boot_items(np.array(pts), S.spearman, [pm, ef])
    return out


def reproduction_check(per, metrics):
    """Per-arm summaries vs results/test/metrics.json: (max |difference|, all non-finite counts
    equal, list of problems). A value undefined here (NaN) must be null there."""
    diffs, probs = [], []
    for arm, st in per.items():
        node = metrics["contraction"][arm]
        if node.get("interpretable") is False:
            node = node["raw_not_interpretable"]
        for q in QUANT:
            mine, ref = S.summarize(*st[q]), node[q]
            for a, b, what in ((mine["est"], ref["est"], "est"), (mine["ci"][0], ref["ci"][0], "lo"),
                               (mine["ci"][1], ref["ci"][1], "hi")):
                if a is None or (isinstance(a, float) and math.isnan(a)) or b is None:
                    if not ((a is None or math.isnan(a)) and b is None):
                        probs.append(f"{arm} {q} {what}: {a} vs {b}")
                    continue
                diffs.append(abs(a - b))
                if abs(a - b) > 0:
                    probs.append(f"{arm} {q} {what}: {a!r} vs {b!r}")
            if mine["n_resamples_nonfinite"] != ref["n_resamples_nonfinite"]:
                probs.append(f"{arm} {q}: non-finite resamples {mine['n_resamples_nonfinite']} vs "
                             f"{ref['n_resamples_nonfinite']}")
    return (max(diffs) if diffs else float("nan")), probs


def contrasts(per):
    out = []
    for a, b in CONTRASTS:
        for q in QUANT:
            ea, va = per[a][q]
            eb, vb = per[b][q]
            out.append({"post_hoc": True, "note": NOTE, "contrast": f"{a} - {b}", "quantity": q,
                        "struct": "lv", **S.summarize(ea - eb, np.asarray(va) - np.asarray(vb))})
    return out


def table(recs, n_checked, worst):
    L = ["# Post hoc paired contrasts of box-derived contraction quantities (test set, LV)", "",
         "**Post hoc:** computed after the test results were known; not part of PRESPEC.md. "
         "Box-derived quantities (the bottom-edge excursion is MAPSE-like); not EF, FAC or MAPSE. "
         "An interval that includes 0 is not separated.", "",
         f"Self-check: the per-arm values of {n_checked} estimates and interval ends reproduce "
         f"results/test/metrics.json exactly (max |difference| {worst:.1e}).", "",
         "| contrast (first - second) | quantity | estimate | 95% interval | excludes 0 |",
         "|---|---|---|---|---|"]
    for c in recs:
        L.append(f"| {c['contrast']} | {c['quantity']} | {c['est']:.3f} | [{c['ci'][0]:.3f}, "
                 f"{c['ci'][1]:.3f}] | {'yes' if c['excludes_0'] else 'no (not separated)'} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default="data/reproduce/test/out",
                    help="the test session's output folder (derived/ and preds/)")
    ap.add_argument("--metrics", default="results/test/metrics.json")
    ap.add_argument("--prior", default="results/prior_train.json")
    ap.add_argument("--root", default=None, help="CAMUS root (default: the analysis default)")
    ap.add_argument("--out", default="posthoc/contraction_contrasts/results")
    a = ap.parse_args(argv)
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        sys.exit("refusing: this analysis reads the test split; run it with FTH_UNSEAL_TEST=1 "
                 "(reading only; no model is run)")
    AN = load_analysis()
    m = json.load(open(a.metrics))
    data = AN.Data("test", os.path.join(a.results_dir, "derived", "index_test.json"),
                   a.root or AN.DEFAULT_ROOT, a.prior,
                   os.path.join(a.results_dir, "derived", "warp_truth_test.json"))
    src = m["meta"]["arm_sources"]
    per = {}
    for name in sorted({x for c in CONTRASTS for x in c}):
        preds, info = read_predictions(os.path.join(a.results_dir, "preds", src[name]))
        per[name] = stats_of(data.boot, pair_rows(data, AN.Arm(name, preds, info, source=src[name])))
    worst, probs = reproduction_check(per, m)
    if probs:
        sys.exit("SELF-CHECK FAILED: the per-arm values do not reproduce " + a.metrics
                 + "; nothing written:\n  " + "\n  ".join(probs[:30]))
    recs = contrasts(per)
    n_checked = len(per) * len(QUANT) * 3
    os.makedirs(a.out, exist_ok=True)
    json.dump({"post_hoc": True, "note": NOTE,
               "method": "paired patient bootstrap of the test analysis (fth.stats.Bootstrap over "
                         "the 50 test patients in split-list order, 2,000 resamples, seed 0, "
                         "percentile 95%); first minus second on the same resamples; LV; per-pair "
                         "values of scripts/analyze.py Analysis.contraction (a pair with a missing "
                         "box excluded for that arm)",
               "self_check": {"n_values": n_checked, "max_abs_difference": worst,
                              "reference": a.metrics, "passed": True},
               "contrasts": recs},
              open(os.path.join(a.out, "contrasts.json"), "w"), indent=1)
    open(os.path.join(a.out, "contrasts.md"), "w").write(table(recs, n_checked, worst))
    h = next(c for c in recs if (c["contrast"], c["quantity"]) == HEADLINE)
    print(f"self-check passed ({n_checked} values, max |difference| {worst:.1e}); "
          f"{HEADLINE[0]}, {HEADLINE[1]}: {h['est']:.2f} [{h['ci'][0]:.2f}, {h['ci'][1]:.2f}] -> {a.out}")
    return recs


if __name__ == "__main__":
    main()
