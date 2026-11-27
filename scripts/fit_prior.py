"""Fit the image-blind prior on the training split and evaluate it on the validation split.

Usage (from the repository root):
    .venv/bin/python -I scripts/fit_prior.py [--root data/camus]
        [--index data/derived/index_trainval.json] [--out results/prior_train.json]

Prior: per view x structure, the per-coordinate median of the normalized reference boxes of the
1,600 training frames (ED and ES pooled). Validation table (200 frames): mean IoU, recall@0.5,
recall@0.75 for lv, la, myo, wall_l, wall_r; for myo and the walls also the rate at which the
prior box center lies on the expert myocardial mask (label 2) and the mean fraction of the
prior box area on that mask (EchoLens-style wall scoring). Aggregates only.
"""
import argparse
import json
import os

import numpy as np

from fth.boxes import center_in_mask_and_fraction, iou
from fth.io import DEFAULT_ROOT, load_frame
from fth.prior import apply_prior, fit_prior
from fth.walls import SIDE_TO_STRUCT

STRUCTS = ("lv", "la", "myo", "wall_l", "wall_r")
MASK_SCORED = ("myo", "wall_l", "wall_r")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--index", default="data/derived/index_trainval.json")
    ap.add_argument("--out", default="results/prior_train.json")
    a = ap.parse_args()
    index = json.load(open(a.index))
    train = [r for r in index if r["split"] == "train"]
    val = [r for r in index if r["split"] == "val"]
    prior, n_used = fit_prior(train, STRUCTS)
    rows = []
    for r in val:
        _, m = load_frame(a.root, r["pid"], r["view"], r["phase"], want_img=False)
        myo = m == 2
        for s in STRUCTS:
            pb = apply_prior(prior, r["view"], s, r["W"], r["H"])
            row = {"view": r["view"], "struct": s, "iou": iou(pb, r["box_px"][s]),
                   "ref_missing": r["box_px"][s] is None}
            if s in MASK_SCORED:
                row["center_in"], row["frac"] = center_in_mask_and_fraction(pb, myo)
            rows.append(row)
    summ = {}
    for s in STRUCTS:
        for v in (None, "2CH", "4CH"):
            sel = [x for x in rows if x["struct"] == s and (v is None or x["view"] == v)]
            ious = np.array([x["iou"] for x in sel])
            d = {"n": len(sel), "n_ref_missing": int(sum(x["ref_missing"] for x in sel)),
                 "mean_iou": float(ious.mean()), "recall50": float((ious >= 0.5).mean()),
                 "recall75": float((ious >= 0.75).mean())}
            if s in MASK_SCORED:
                d["center_in_myo_mask"] = float(np.mean([x["center_in"] for x in sel]))
                d["mean_frac_box_on_myo_mask"] = float(np.mean([x["frac"] for x in sel]))
            summ[s if v is None else f"{s}/{v}"] = d
    out = {"prior_normalized_boxes_train": prior, "n_train_boxes_used": n_used,
           "val_summary": summ, "side_to_struct": SIDE_TO_STRUCT,
           "n_train_frames": len(train), "n_val_frames": len(val),
           "definition": "per-coordinate median of normalized training boxes, ED+ES pooled, "
                         "per view x structure"}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for k, d in summ.items():
        print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in d.items()})


if __name__ == "__main__":
    main()
