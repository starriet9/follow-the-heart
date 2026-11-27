"""Write lf/camus_C.json (VLM-C) from the labeling detector's predictions, plus quality numbers.

Usage (from the repository root):
    .venv/bin/python -I scripts/make_pseudolabels.py --pred PRED.jsonl [--prep data/prep]
        [--split train] [--n-expert 100] [--tag det_B100_seed0]
        [--quality-out results/pseudolabel_quality_<tag>.json]

PRED.jsonl: contract rows of the detector trained on the first --n-expert training patients,
run on the clean training frames of the other patients
(scripts/infer_detector.py --frames-of train --patients 100:400).
camus_C = camus_B rows (expert-derived, unchanged) + one sample per frame-structure of the other
patients with the detector box as the answer (integer VLM-size pixels). Frame-structures without
a detector box are left out and counted; no decline is written. Image paths use the same absolute
prep root as camus_B (override with --abs-root). The quality file holds aggregates only: per
structure, IoU of the detector boxes against the expert-derived boxes (missing = IoU 0), recall
at IoU 0.5 / 0.75, and missing counts.
"""
import argparse
import json
import os

from fth.contract import read_jsonl, validate_rows
from fth.io import DEFAULT_ROOT
from fth.prep import split_patients
from fth.pseudo import abs_root_from_rows, build_camus_c


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred", required=True)
    ap.add_argument("--prep", default="data/prep")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n-expert", type=int, default=100)
    ap.add_argument("--patients", default=None,
                    help="a:b = pseudo-labeled lines a..b-1 of the split list (default: "
                         "n_expert to the end; a narrower range is for smoke tests)")
    ap.add_argument("--abs-root", default=None)
    ap.add_argument("--tag", default="det_B100_seed0")
    ap.add_argument("--quality-out", default=None)
    ap.add_argument("--out", default=None, help="default: <prep>/lf/camus_C.json")
    a = ap.parse_args()
    pids = split_patients(a.split, a.root)
    if a.patients:
        lo, hi = (int(x) if x else None for x in a.patients.split(":"))
        others = pids[lo:hi]
        if set(others) & set(pids[:a.n_expert]):
            raise SystemExit("--patients overlaps the expert-labeled patients")
    else:
        others = pids[a.n_expert:]
    rows_b = json.load(open(os.path.join(a.prep, "lf", "camus_B.json")))
    det = json.load(open(os.path.join(a.prep, f"det_{a.split}.json")))["images"]
    pred_rows = read_jsonl(a.pred)
    validate_rows(pred_rows, allowed_status=("box", "none"))
    preds = {r["qid"]: r for r in pred_rows}
    abs_root = a.abs_root or abs_root_from_rows(rows_b)
    rows_c, quality = build_camus_c(rows_b, det, preds, others, abs_root)
    out = a.out or os.path.join(a.prep, "lf", "camus_C.json")
    json.dump(rows_c, open(out, "w"))
    n_pseudo = len(rows_c) - len(rows_b)
    summary = {"tag": a.tag, "expert_patients": a.n_expert, "pseudo_patients": len(others),
               "samples_expert": len(rows_b), "samples_pseudo": n_pseudo,
               "samples_total": len(rows_c),
               "frame_structures_left_out": 16 * len(others) - n_pseudo,
               "quality_vs_expert_boxes": quality}
    qo = a.quality_out or f"results/pseudolabel_quality_{a.tag}.json"
    os.makedirs(os.path.dirname(qo) or ".", exist_ok=True)
    json.dump(summary, open(qo, "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
