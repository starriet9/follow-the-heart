"""Post hoc 5-fold cross-validation of the vision-tower recipe (posthoc/vt_cv/PLAN.md).

Not part of PRESPEC.md; everything written here is labeled post hoc. The analysis is the
cross-validation analysis of PRESPEC.md section 3 (fth.cvanalysis, unchanged): out-of-fold
predictions pooled over the five folds, mean IoU against each fold's own prior, centered R_sys with
centering per fold x view x edge and numerator and denominator summed over folds, bootstrap of
patients within each fold (2,000 resamples, seed 0, the same patients for both models of a
contrast), percentile 95% intervals, and the interpretability rule of section 3 with the pooled
out-of-fold mean IoU.

Usage (from the repository root):
    .venv/bin/python -I posthoc/vt_cv/analyze_vt_cv.py \
        [--preds 'run_s1/*/out/folds/fold{k}/preds'] [--vt-preds 'run_s1/*/out/folds/fold{k}/preds'] \
        [--index data/derived/index_trainval.json] [--folds data/derived/folds.json] \
        [--prior 'data/derived/prior_fold{k}.json'] [--main-recipe results/main_recipe.json] \
        [--reference results/cv/metrics_cv.json] [--out posthoc/vt_cv/results]

Inputs per fold k: the main-recipe fold files vlm_ep3, vlm_ep6, detector, unet (.jsonl) under
--preds (one folder per fold), and the vision-tower fold files vlm_vt_ep3, vlm_vt_ep6 under
--vt-preds (clean ED/ES frames of the 80 held-out patients). After a relaunch several folders can
match a fold: the one in which BOTH vision-tower files hold every expected row is used (both
epochs from the same folder); the others are listed in meta with the reason they were ignored;
two complete candidates are refused. Paths in the output are relative to the repository root
(a path outside it is written as "<outside the repository>/" + its last four parts). The analysis runs only if all five folds are complete for
all six files, every expected row present; otherwise it exits non-zero, lists what is missing and
writes nothing. Built-in check: every number of the main-recipe arms, of the prior and of the
pre-specified contrasts must equal --reference (the pre-specified cross-validation) exactly, else
it exits non-zero and writes nothing.

Writes <out>/metrics_vt_cv.json, <out>/per_fold.csv and <out>/wording.md.
"""
import argparse
import csv
import glob
import importlib.util
import json
import math
import os
import sys

from fth.cvanalysis import CV, completeness, incomplete
from fth.predio import read_predictions

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN_ARMS = ("vlm_ep3", "vlm_ep6", "detector", "unet")
VT_ARMS = ("vlm_vt_ep3", "vlm_vt_ep6")
SHARE_ARMS = ("vlm_ep3", "vlm_ep6", "detector")          # as in scripts/analyze_cv.py
INTEREST = "vision-tower - main recipe, ep6: vlm_vt_ep6 - vlm_ep6"

SENTENCE = ("In a post hoc 5-fold cross-validation of the vision-tower recipe over the 400 "
            "training patients (planned after the test results were known), vision-tower minus "
            "main recipe on the patient-specific part is {d} (95% interval [{lo}, {hi}]; patient "
            "sampling only, the five fold models taken as fixed).")
DIRECTION = {
    "above": "In this post hoc analysis the vision-tower fold models followed more than the "
             "main-recipe fold models.",
    "includes": "In this post hoc analysis the two recipes were not separated.",
    "below": "In this post hoc analysis the vision-tower fold models followed less than the "
             "main-recipe fold models."}
LIMITS = ("Limits: the fold models are trained on 320 patients, not 400; the patients are "
          "training patients of this study; the interval ignores that the training sets of the "
          "folds overlap and that one seed per fold was trained.")


def _fill_wording():
    spec = importlib.util.spec_from_file_location(
        "fill_wording", os.path.join(REPO, "scripts", "fill_wording.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FW = _fill_wording()
num = FW.num                  # three decimals; a value that rounds to zero is 0.000 unsigned


def side(g):
    """'above' / 'below' / 'includes' on the unrounded interval ends; an end exactly 0 counts as
    including 0 (PRESPEC section 3); None if not usable."""
    return FW.side(g)


def main_epochs(path):
    if path and os.path.isfile(path):
        return int(json.load(open(path))["main_epochs"])
    return None


def prespecified_contrasts(E):
    """The contrasts of scripts/analyze_cv.py, with the same names."""
    lengths = [E, 9 - E] if E else [6, 3]
    c = {}
    for e, tag in zip(lengths, ("main", "other")):
        c[f"P1 ({tag}, ep{e}): unet - vlm_ep{e}"] = ("unet", f"vlm_ep{e}")
        c[f"P2 ({tag}, ep{e}): detector - vlm_ep{e}"] = ("detector", f"vlm_ep{e}")
    c["unet - detector"] = ("unet", "detector")
    c["vlm_ep6 - vlm_ep3"] = ("vlm_ep6", "vlm_ep3")
    return c


def vt_contrasts():
    c = {}
    for e in (6, 3):
        c[f"vision-tower - main recipe, ep{e}: vlm_vt_ep{e} - vlm_ep{e}"] = (f"vlm_vt_ep{e}",
                                                                           f"vlm_ep{e}")
        c[f"U-Net - vision-tower, ep{e}: unet - vlm_vt_ep{e}"] = ("unet", f"vlm_vt_ep{e}")
        c[f"detector - vision-tower, ep{e}: detector - vlm_vt_ep{e}"] = ("detector",
                                                                          f"vlm_vt_ep{e}")
    return c


def load_arms(pattern, names, n_folds, missing):
    """{name: preds} pooled over folds; one file per fold and name (several matches: error)."""
    arms, src = {n: {} for n in names}, {}
    for k in range(n_folds):
        for n in names:
            hits = sorted(glob.glob(os.path.join(pattern.format(k=k), f"{n}.jsonl")))
            if len(hits) > 1:
                raise SystemExit(f"several files for fold{k}/{n}: {hits}")
            if hits:
                arms[n].update(read_predictions(hits[0])[0])
                src[f"fold{k}/{n}"] = hits[0]
            else:
                missing.append(f"fold{k}/{n}")
    return arms, src


def rel(path):
    """A path for the public output: relative to the repository root, never absolute."""
    a = os.path.abspath(path)
    if a == REPO or a.startswith(REPO + os.sep):
        return os.path.relpath(a, REPO)
    return "<outside the repository>/" + "/".join(a.split(os.sep)[-4:])


def expected_rows(index, fold_of, k):
    """(frame_key, struct, 'clean') rows expected for fold k (as fth.cvanalysis.completeness)."""
    from fth import PHASES, VIEWS
    rec = {(r["pid"], r["view"], r["phase"]): r for r in index}
    return {(f"{p}_{v}_{ph}", s, "clean") for p, f in fold_of.items() if f == k
            for v in VIEWS for ph in PHASES for s in ("lv", "la")
            if rec[(p, v, ph)]["box_px"].get(s) is not None}


def load_vt(pattern, index, fold_of, n_folds, missing):
    """Per fold: the one folder whose vlm_vt_ep3 and vlm_vt_ep6 are both complete."""
    arms, src, choice = {n: {} for n in VT_ARMS}, {}, {}
    for k in range(n_folds):
        exp = expected_rows(index, fold_of, k)
        dirs = sorted(d for d in glob.glob(pattern.format(k=k)) if os.path.isdir(d))
        complete, ignored = [], []
        for d in dirs:
            files = {n: os.path.join(d, f"{n}.jsonl") for n in VT_ARMS}
            absent = [n for n, f in files.items() if not os.path.isfile(f)]
            if len(absent) == len(VT_ARMS):
                continue                                   # a folder of another kind (main recipe)
            if absent:
                ignored.append({"folder": rel(d), "reason": f"{', '.join(absent)} absent"})
                continue
            preds, why = {}, []
            for n, f in files.items():
                try:
                    preds[n] = read_predictions(f)[0]
                except ValueError as e:
                    why.append(f"{n} unreadable ({str(e)[:80]})")
                    continue
                lack = len(exp - set(preds[n]))
                if lack:
                    why.append(f"{n} lacks {lack} of {len(exp)} expected rows")
            if why:
                ignored.append({"folder": rel(d), "reason": "; ".join(why)})
            else:
                complete.append((d, preds))
        if len(complete) > 1:
            raise SystemExit(f"fold{k}: two or more complete vision-tower folders: "
                             f"{[rel(d) for d, _ in complete]}; keep one")
        if not complete:
            missing += [f"fold{k}/{n}" for n in VT_ARMS]
            choice[f"fold{k}"] = {"used": None, "ignored": ignored}
            continue
        d, preds = complete[0]
        for n in VT_ARMS:
            arms[n].update(preds[n])
            src[f"fold{k}/{n}"] = os.path.join(d, f"{n}.jsonl")
        choice[f"fold{k}"] = {"used": rel(d), "ignored": ignored}
    return arms, src, choice


def gpu_of(pred_file):
    """GPU of the fold that wrote pred_file (run/out/folds/fold<k>/preds/): gpu_vt.txt of the fold
    (written by the item vtfold:K), else the GPU line of the run's versions.txt."""
    fold_dir = os.path.dirname(os.path.dirname(pred_file))
    g = os.path.join(fold_dir, "gpu_vt.txt")
    if os.path.isfile(g) and open(g).read().strip():
        return open(g).read().strip().splitlines()[0].split(",")[0].strip()
    out = os.path.dirname(os.path.dirname(fold_dir))
    p = os.path.join(out, "versions.txt")
    if not os.path.isfile(p):
        return "unknown"
    lines = open(p).read().splitlines()
    return lines[1].split(",")[0].strip() if len(lines) > 1 else "unknown"


def _same(a, b, path, diffs):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append(f"{path}/{k}: present in only one")
            else:
                _same(a[k], b[k], f"{path}/{k}", diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]", diffs)
    elif isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return
    elif a != b or type(a) is not type(b):
        diffs.append(f"{path}: {a!r} != {b!r}")


def equality_check(res, ref, contrast_names):
    """Exact equality with the pre-specified cross-validation (after a JSON round trip, as it was
    written). Returns the list of differences (empty if equal)."""
    res = json.loads(json.dumps(res))
    diffs = []
    for a in ("prior",) + MAIN_ARMS:
        _same(res["arms"].get(a), ref["arms"].get(a), f"arms/{a}", diffs)
    for a in MAIN_ARMS:
        _same(res["interpretable"].get(a), ref["interpretable"].get(a), f"interpretable/{a}",
              diffs)
    for name in contrast_names:
        _same(res["contrasts"].get(name), ref["contrasts"].get(name), f"contrasts/{name}", diffs)
    for fold in ref["per_fold"]:
        for a in MAIN_ARMS:
            _same(res["per_fold"].get(fold, {}).get(a), ref["per_fold"][fold].get(a),
                  f"per_fold/{fold}/{a}", diffs)
    _same(res["share_of_prior_to_unet"], ref["share_of_prior_to_unet"], "share_of_prior_to_unet",
          diffs)
    for k in ("folds", "n_patients", "n_resamples", "seed"):
        _same(res["meta"].get(k), ref["meta"].get(k), f"meta/{k}", diffs)
    return diffs


def wording(res):
    g = res["contrasts"][INTEREST]["lv"]["r_sys_centered"]
    lines = ["# Post hoc: 5-fold cross-validation of the vision-tower recipe", "",
             "Post hoc (posthoc/vt_cv/PLAN.md), not part of PRESPEC.md; reported after the "
             "test-set sentences of PRESPEC.md section 5, none of which it changes or replaces.",
             ""]
    sd = side(g)
    if sd is None:
        lines += ["The contrast of interest is not interpretable under the rule of PRESPEC.md "
                  "section 3 (pooled out-of-fold mean IoU); PLAN.md gives no sentence for this "
                  "case, so the sentence is not written.", ""]
    else:
        lines += [SENTENCE.format(d=num(g["est"]), lo=num(g["ci"][0]), hi=num(g["ci"][1]))
                  + " " + DIRECTION[sd], ""]
    lines += [LIMITS, "", "## Also reported (post hoc)", "",
              "| contrast | chamber | mean IoU | centered R_sys | uncentered R_sys |",
              "|---|---|---|---|---|"]

    def cell(node):
        if not node:
            return "not available"
        if node.get("interpretable") is False:
            return "not interpretable"
        return f"{num(node['est'])} [{num(node['ci'][0])}, {num(node['ci'][1])}]"
    for name in vt_contrasts():
        for s in ("lv", "la"):
            c = res["contrasts"][name].get(s, {})
            lines.append(f"| {name.split(':')[0]} | {s.upper()} | {cell(c.get('mean_iou'))} | "
                         f"{cell(c.get('r_sys_centered'))} | {cell(c.get('r_sys_uncentered'))} |")
    lines += ["", "Per fold (point estimates; vision-tower minus main recipe, ep6, LV centered "
              "R_sys): " + ", ".join(
                  f"{f} {num(v['vlm_vt_ep6']['lv']['r_sys_centered'] - v['vlm_ep6']['lv']['r_sys_centered'])}"
                  for f, v in res["per_fold"].items()) + ".", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preds", default="run_s1/*/out/folds/fold{k}/preds")
    ap.add_argument("--vt-preds", default="run_s1/*/out/folds/fold{k}/preds")
    ap.add_argument("--index", default="data/derived/index_trainval.json")
    ap.add_argument("--folds", default="data/derived/folds.json")
    ap.add_argument("--prior", default="data/derived/prior_fold{k}.json")
    ap.add_argument("--main-recipe", default="results/main_recipe.json")
    ap.add_argument("--reference", default="results/cv/metrics_cv.json")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--out", default="posthoc/vt_cv/results")
    a = ap.parse_args(argv)
    fj = json.load(open(a.folds))
    fold_of, n_folds = fj["fold_of"], fj["n_folds"]
    index = [r for r in json.load(open(a.index)) if r["split"] == "train"]
    missing, priors = [], {}
    for k in range(n_folds):
        pp = a.prior.format(k=k)
        if os.path.isfile(pp):
            priors[k] = json.load(open(pp))["prior_normalized_boxes_train"]
        else:
            missing.append(f"prior fold{k}")
    main_arms, src_main = load_arms(a.preds, MAIN_ARMS, n_folds, missing)
    vt_arms, src_vt, vt_choice = load_vt(a.vt_preds, index, fold_of, n_folds, missing)
    arms = {**main_arms, **vt_arms}
    comp = completeness(index, fold_of, priors, arms, n_folds)
    probs = incomplete(comp, MAIN_ARMS + VT_ARMS)
    if missing or probs:
        ign = [f"{f}: ignored {x['folder']} ({x['reason']})" for f, c in vt_choice.items()
               for x in c["ignored"]]
        sys.exit("post hoc vision-tower cross-validation not completed; nothing analyzed:\n  "
                 + "\n  ".join(sorted(set(missing)) + probs + ign))
    E = main_epochs(a.main_recipe)
    pre = prespecified_contrasts(E)
    contrasts = {**pre, **vt_contrasts()}
    cv = CV(index, fold_of, priors, arms, n_resamples=a.resamples)
    res = cv.run(list(MAIN_ARMS + VT_ARMS), contrasts, share_arms=SHARE_ARMS)
    ref = json.load(open(a.reference))
    diffs = equality_check(res, ref, list(pre))
    if diffs:
        sys.exit("EQUALITY CHECK FAILED: the main-recipe numbers differ from "
                 f"{a.reference} ({len(diffs)} differences); nothing written:\n  "
                 + "\n  ".join(diffs[:40]))
    res["meta"].update(
        post_hoc=True, plan="posthoc/vt_cv/PLAN.md", main_epochs=E,
        contrast_of_interest={"name": INTEREST, "chamber": "lv", "metric": "r_sys_centered"},
        completeness=comp, arms=list(MAIN_ARMS + VT_ARMS),
        inputs={k: rel(v) for k, v in {**src_main, **src_vt}.items()},
        vision_tower_folders=vt_choice,
        gpu_of_vision_tower_folds={f"fold{k}": gpu_of(src_vt[f"fold{k}/vlm_vt_ep6"])
                                   for k in range(n_folds)},
        equality_with_reference=f"exact ({rel(a.reference)}: prior, main-recipe arms, "
                                "pre-specified contrasts, per-fold values, share table)")
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "metrics_vt_cv.json"), "w"), indent=1)
    keys = ("mean_iou", "mean_iou_minus_prior", "r_sys_uncentered", "r_sys_centered")
    with open(os.path.join(a.out, "per_fold.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold", "arm", "struct"] + list(keys))
        for fold, per in res["per_fold"].items():
            for arm, ps in per.items():
                for s, v in ps.items():   # per-fold point estimates (not gated, descriptive)
                    w.writerow([fold, arm, s] + [round(v[k], 4) for k in keys])
            for e in (6, 3):
                for s in ("lv", "la"):
                    x, y = per[f"vlm_vt_ep{e}"][s], per[f"vlm_ep{e}"][s]
                    w.writerow([fold, f"vlm_vt_ep{e} - vlm_ep{e}", s]
                               + [round(x[k] - y[k], 4) for k in keys])
    with open(os.path.join(a.out, "wording.md"), "w") as f:
        f.write(wording(res))
    g = res["contrasts"][INTEREST]["lv"]["r_sys_centered"]
    print(f"post hoc vision-tower cross-validation: folds {res['meta']['folds']}, "
          f"{res['meta']['n_patients']} patients; equality with {a.reference}: exact; "
          f"contrast of interest {g.get('est', 'not interpretable')} -> {a.out}")


if __name__ == "__main__":
    main()
