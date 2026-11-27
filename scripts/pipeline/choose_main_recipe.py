"""Main-recipe rule (training length of the main VLM arms), applied once on validation.

Usage: python -I scripts/pipeline/choose_main_recipe.py --ep3 PREDS_EP3.jsonl --ep6 PREDS_EP6.jsonl
           [--index data/derived/index_trainval.json] [--split val] [--out results/main_recipe.json]

Rule: main = 6 epochs, unless for VLM-A seed 0 on the validation split the mean IoU pooled over
LV and LA (clean frames with a reference box; boxes clipped to the image; a declined,
unparseable or zero-area answer = IoU 0; every expected row must be present in both files,
otherwise the script exits non-zero) at epoch 6 is lower than at epoch 3 by more than 0.01, in which
case main = 3. The other length is always analyzed as a named secondary arm. Writes the inputs
and the decision to --out; scripts/check_gates.py and scripts/analyze.py read it.
"""
import argparse
import json
import os

from fth.boxes import iou, norm_box
from fth.predio import read_predictions

MARGIN = 0.01
CHAMBERS = ("lv", "la")


def expected_keys(recs):
    """(frame, chamber, clean) keys queried on the split: every frame whose reference has the
    chamber (no query exists for a chamber the reference lacks)."""
    return [(f"{r['pid']}_{r['view']}_{r['phase']}", s, "clean")
            for r in recs for s in CHAMBERS if r["box_px"].get(s) is not None]


def pooled_iou(preds, recs):
    """Mean IoU pooled over LV and LA. A present row with a non-box status is the model's own
    miss (IoU 0); an absent row is an error (raise KeyError listing them)."""
    keys = expected_keys(recs)
    missing = [k for k in keys if k not in preds]
    if missing:
        raise KeyError(f"{len(missing)} expected rows missing, e.g. {missing[:3]}")
    ref = {(f"{r['pid']}_{r['view']}_{r['phase']}", s): norm_box(r["box_px"][s], r["W"], r["H"])
           for r in recs for s in CHAMBERS if r["box_px"].get(s) is not None}
    vals = []
    for k in keys:
        p = preds[k]
        vals.append(iou(p["box"] if p["status"] == "box" else None, ref[k[:2]]))
    return sum(vals) / len(vals), len(vals)


def decide(iou3, iou6, margin=MARGIN):
    return 3 if iou6 < iou3 - margin else 6


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ep3", required=True)
    ap.add_argument("--ep6", required=True)
    ap.add_argument("--index", default="data/derived/index_trainval.json")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default="results/main_recipe.json")
    a = ap.parse_args()
    recs = [r for r in json.load(open(a.index)) if r["split"] == a.split]
    try:
        i3, n3 = pooled_iou(read_predictions(a.ep3)[0], recs)
        i6, n6 = pooled_iou(read_predictions(a.ep6)[0], recs)
    except KeyError as e:
        raise SystemExit(f"incomplete prediction file: {e.args[0]}; no decision written")
    main_e = decide(i3, i6)
    res = {"main_epochs": main_e, "other_epochs": 9 - main_e,
           "rule": "main = 6 epochs unless the validation mean IoU pooled over LV and LA of "
                   "VLM-A seed 0 at epoch 6 is lower than at epoch 3 by more than 0.01",
           "inputs": {"split": a.split, "n_frame_structures": n3,
                      "pooled_mean_iou_ep3": i3, "pooled_mean_iou_ep6": i6,
                      "ep6_minus_ep3": i6 - i3, "margin": MARGIN,
                      "ep3_file": os.path.basename(a.ep3), "ep6_file": os.path.basename(a.ep6)}}
    if n3 != n6:
        raise SystemExit("ep3 and ep6 were scored on different frame sets")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"main recipe: {main_e} epochs (ep3 {i3:.4f}, ep6 {i6:.4f}, diff {i6 - i3:+.4f})")


if __name__ == "__main__":
    main()
