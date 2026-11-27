"""Zero-shot warp rule (PRESPEC section 1): warp queries are run for the zero-shot model only for
a chamber whose clean mean IoU exceeds the image-blind prior's on the evaluated split.

Usage: python -I scripts/pipeline/zs_vs_prior.py --pred ZS_CLEAN.jsonl --index INDEX.json
           --split test [--prior results/prior_train.json] [--out JSON]
Mean IoU per chamber over the split's frames with a reference box (missing / declined /
unparseable / zero-area prediction = IoU 0; boxes clipped to the image as in fth.predio), the
prior box from the training-split prior. Prints the eligible chambers (comma list) on the last
line ('' if none).
"""
import argparse
import json

import numpy as np

from fth.boxes import iou
from fth.predio import read_predictions

CHAMBERS = ("lv", "la")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--prior", default="results/prior_train.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    preds, _ = read_predictions(a.pred)
    prior = json.load(open(a.prior))["prior_normalized_boxes_train"]
    recs = [r for r in json.load(open(a.index)) if r["split"] == a.split]
    res = {}
    for s in CHAMBERS:
        zs, pr = [], []
        for r in recs:
            b = r["box_px"].get(s)
            if b is None:
                continue
            ref = [b[0] / r["W"], b[1] / r["H"], b[2] / r["W"], b[3] / r["H"]]
            key = (f"{r['pid']}_{r['view']}_{r['phase']}", s, "clean")
            if key not in preds:
                raise SystemExit(f"zero-shot prediction missing for {key}")
            zs.append(iou(preds[key]["box"], ref))
            pr.append(iou(prior[f"{r['view']}/{s}"], ref))
        res[s] = {"n_frames": len(zs), "zeroshot_mean_iou": float(np.mean(zs)),
                  "prior_mean_iou": float(np.mean(pr)),
                  "run_warp": bool(np.mean(zs) > np.mean(pr))}
    out = {"split": a.split, "rule": "zero-shot warp queries only where clean mean IoU > prior",
           "chambers": res, "eligible": [s for s in CHAMBERS if res[s]["run_warp"]]}
    print(json.dumps(out, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(",".join(out["eligible"]))


if __name__ == "__main__":
    main()
