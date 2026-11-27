"""Prepare the cross-validation folds over the 400 training patients (fth.folds).

Usage (from the repository root, after scripts/prep_data.py --split train):
    .venv/bin/python -I scripts/prep_folds.py [--folds 0 1 2 3 4] [--root data/camus]
        [--prep data/prep] [--index data/derived/index_trainval.json]
        [--derived data/derived]

Writes, per fold k (never touching validation or test patients):
  <prep>/lf/camus_A_fold<k>.json          LLaMA-Factory samples of the 320 training-fold patients
                                          (the camus_A rows of those patients, same order)
  <prep>/folds/queries_fold<k>.json       clean ED/ES queries (4 structures) of the 80 held-out
                                          patients (cond 'clean', images of the training split)
  <derived>/prior_fold<k>.json            the image-blind prior fitted on the 320 patients
                                          (same construction as results/prior_train.json)
and once: <derived>/folds.json ({pid: fold}) and the camus_A_fold<k> entries of
<prep>/lf/dataset_info.json.
"""
import argparse
import json
import os

from fth.folds import N_FOLDS, fold_assignment, fold_split
from fth.io import DEFAULT_ROOT
from fth.prep import QUERY_STRUCTS, frame_key, lf_dataset_info, make_qid, query_prompt
from fth.prior import fit_prior

PRIOR_STRUCTS = ("lv", "la", "myo", "wall_l", "wall_r")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--prep", default="data/prep")
    ap.add_argument("--index", default="data/derived/index_trainval.json")
    ap.add_argument("--derived", default="data/derived")
    a = ap.parse_args()
    det = json.load(open(os.path.join(a.prep, "det_train.json")))["images"]
    by_key = {e["key"]: (rel, e) for rel, e in det.items()}
    rows_a = json.load(open(os.path.join(a.prep, "lf", "camus_A.json")))
    # camus_A rows are in patient, view, phase, structure order: 16 rows per patient
    train_pids = [e["pid"] for e in det.values()][::4]
    if len(rows_a) != 16 * len(train_pids):
        raise SystemExit("camus_A.json does not hold 16 rows per training patient")
    rows_of = {p: rows_a[16 * i:16 * (i + 1)] for i, p in enumerate(train_pids)}
    index = [r for r in json.load(open(a.index)) if r["split"] == "train"]
    os.makedirs(os.path.join(a.prep, "folds"), exist_ok=True)
    os.makedirs(a.derived, exist_ok=True)
    report = {}
    for k in a.folds:
        tr, held = fold_split(k, a.root)
        rows = [r for p in tr for r in rows_of[p]]
        json.dump(rows, open(os.path.join(a.prep, "lf", f"camus_A_fold{k}.json"), "w"))
        qs = []
        for p in held:
            for v in ("2CH", "4CH"):
                for ph in ("ED", "ES"):
                    key = frame_key(p, v, ph)
                    rel, e = by_key[key]
                    for s in QUERY_STRUCTS:
                        qs.append({"qid": make_qid(key, s, "clean"), "image": rel, "pid": p,
                                   "view": v, "phase": ph, "struct": s, "cond": "clean",
                                   "prompt": query_prompt(v, s), "w": e["w"], "h": e["h"],
                                   "W": e["W"], "H": e["H"]})
        json.dump(qs, open(os.path.join(a.prep, "folds", f"queries_fold{k}.json"), "w"))
        keep = set(tr)
        prior, n_used = fit_prior([r for r in index if r["pid"] in keep], PRIOR_STRUCTS)
        json.dump({"prior_normalized_boxes_train": prior, "n_train_boxes_used": n_used,
                   "fold": k, "n_patients": len(tr),
                   "definition": "per-coordinate median of normalized boxes of the training-fold "
                                 "patients, ED+ES pooled, per view x structure"},
                  open(os.path.join(a.derived, f"prior_fold{k}.json"), "w"), indent=1)
        report[f"fold{k}"] = {"train_patients": len(tr), "lf_samples": len(rows),
                              "heldout_patients": len(held), "queries": len(qs)}
    json.dump({"n_folds": N_FOLDS, "rule": "position in subgroup_training.txt mod 5",
               "fold_of": fold_assignment(a.root)},
              open(os.path.join(a.derived, "folds.json"), "w"), indent=0)
    info_path = os.path.join(a.prep, "lf", "dataset_info.json")
    info = json.load(open(info_path)) if os.path.isfile(info_path) else {}
    info.update(lf_dataset_info([f"camus_A_fold{k}" for k in range(N_FOLDS)]))
    json.dump(info, open(info_path, "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
