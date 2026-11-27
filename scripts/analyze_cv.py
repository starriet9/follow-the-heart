"""Cross-validation ("precision") analysis of pooled out-of-fold predictions (fth.cvanalysis).

Usage (from the repository root):
    .venv/bin/python -I scripts/analyze_cv.py --preds 'run_s1/*/out/folds/fold{k}/preds' \
        --out results/cv
        [--index data/derived/index_trainval.json] [--folds data/derived/folds.json]
        [--prior 'data/derived/prior_fold{k}.json'] [--main-recipe results/main_recipe.json]

Per fold k the prediction folder holds vlm_ep3.jsonl, vlm_ep6.jsonl, detector.jsonl, unet.jsonl
(clean ED/ES frames of the 80 held-out training patients). The analysis runs only if all five
folds are complete (prior and the four files, every expected row present); otherwise it exits
non-zero and lists what is missing. --format-check reports completeness and row counts only. Contrasts, each for the main recipe and the other training length:
P1 = U-Net - VLM, P2 = detector - VLM; plus U-Net - detector and VLM ep6 - ep3.
Writes <out>/metrics_cv.json and <out>/per_fold.csv. Aggregates only.
"""
import argparse
import csv
import glob
import json
import os
import sys

from fth.cvanalysis import CV, completeness, incomplete
from fth.predio import read_predictions

ARMS = ("vlm_ep3", "vlm_ep6", "detector", "unet")


def main_epochs(path):
    if path and os.path.isfile(path):
        return int(json.load(open(path))["main_epochs"])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preds", required=True,
                    help="folder pattern with {k}; shell-style wildcards allowed (one match)")
    ap.add_argument("--index", default="data/derived/index_trainval.json")
    ap.add_argument("--folds", default="data/derived/folds.json")
    ap.add_argument("--prior", default="data/derived/prior_fold{k}.json")
    ap.add_argument("--main-recipe", default="results/main_recipe.json")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--format-check", action="store_true",
                    help="only report completeness and row counts per fold (no performance "
                         "numbers); exit 1 if incomplete")
    ap.add_argument("--allow-missing-rows", action="store_true",
                    help="analyze even if some files lack expected rows (all five folds and all "
                         "files must still be present)")
    a = ap.parse_args()
    fold_of = json.load(open(a.folds))["fold_of"]
    n_folds = json.load(open(a.folds))["n_folds"]
    index = [r for r in json.load(open(a.index)) if r["split"] == "train"]
    priors, arms, missing = {}, {n: {} for n in ARMS}, []
    for k in range(n_folds):
        pp = a.prior.format(k=k)
        if not os.path.isfile(pp):
            missing.append(f"prior fold{k}")
            continue
        priors[k] = json.load(open(pp))["prior_normalized_boxes_train"]
        for n in ARMS:
            hits = sorted(glob.glob(os.path.join(a.preds.format(k=k), f"{n}.jsonl")))
            if len(hits) > 1:
                raise SystemExit(f"several files for fold{k}/{n}: {hits}")
            f = hits[0] if hits else ""
            if os.path.isfile(f):
                arms[n].update(read_predictions(f)[0])
            else:
                missing.append(f"fold{k}/{n}")
    comp = completeness(index, fold_of, priors, arms, n_folds)
    probs = incomplete(comp, ARMS)
    if a.format_check:
        print(json.dumps(comp, indent=1))
        print("COMPLETE" if not probs else "INCOMPLETE:\n  " + "\n  ".join(probs))
        sys.exit(1 if probs else 0)
    hard = [p for p in probs if "lacks" not in p]
    if hard or (probs and not a.allow_missing_rows):
        raise SystemExit("cross-validation incomplete; nothing analyzed:\n  "
                         + "\n  ".join(probs))
    if not a.out:
        raise SystemExit("--out is required")
    E = main_epochs(a.main_recipe)
    lengths = [E, 9 - E] if E else [6, 3]
    contrasts = {}
    for e, tag in zip(lengths, ("main", "other")):
        contrasts[f"P1 ({tag}, ep{e}): unet - vlm_ep{e}"] = ("unet", f"vlm_ep{e}")
        contrasts[f"P2 ({tag}, ep{e}): detector - vlm_ep{e}"] = ("detector", f"vlm_ep{e}")
    contrasts["unet - detector"] = ("unet", "detector")
    contrasts["vlm_ep6 - vlm_ep3"] = ("vlm_ep6", "vlm_ep3")
    present = {n: p for n, p in arms.items() if p}
    cv = CV(index, fold_of, priors, present, n_resamples=a.resamples)
    res = cv.run(list(present), {k: v for k, v in contrasts.items()
                                 if v[0] in present and v[1] in present},
                 share_arms=("vlm_ep3", "vlm_ep6", "detector"))
    res["meta"].update(main_epochs=E, main_recipe_file_found=E is not None,
                       missing_inputs=missing, arms=list(present), completeness=comp,
                       missing_rows_allowed=bool(probs))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "metrics_cv.json"), "w"), indent=1)
    with open(os.path.join(a.out, "per_fold.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold", "arm", "struct", "mean_iou", "mean_iou_minus_prior",
                    "r_sys_uncentered", "r_sys_centered"])
        for fold, per in res["per_fold"].items():
            for arm, ps in per.items():
                for s, v in ps.items():  # per-fold point estimates (not gated, descriptive)
                    w.writerow([fold, arm, s] + [round(v[k], 4) for k in (
                        "mean_iou", "mean_iou_minus_prior", "r_sys_uncentered", "r_sys_centered")])
    print(f"cross-validation analysis: folds {res['meta']['folds']}, "
          f"{res['meta']['n_patients']} patients, arms {list(present)} -> {a.out}")
    if missing:
        print("missing:", ", ".join(missing))


if __name__ == "__main__":
    main()
