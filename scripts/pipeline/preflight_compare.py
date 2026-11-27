"""Pre-flight check (PRESPEC section 3): do the frozen code and the uploaded weights reproduce the
session-1 validation boxes on the test machine?

Usage: python -I scripts/pipeline/preflight_compare.py --queries Q.json --index INDEX.json
           --arm ARM=NEW.jsonl,REF.jsonl [--arm ...] --out run/out/preflight.json
           [--min-agreement 0.97] [--max-iou-diff 0.01]
For each arm, over the queries of Q.json (clean LV and LA queries), pooled over LV and LA:
  (a) agreement: mean IoU between the new box and the session-1 box. A status mismatch (a box
      against a miss) counts as IoU 0; two misses count as 1 (both score IoU 0 in the analysis).
      Must be >= --min-agreement.
  (b) mean IoU against the reference (mask-derived) box, new minus session 1, on the same
      queries (a miss scores 0, as in the analysis); |difference| must be <= --max-iou-diff.
A query missing from either file fails the arm. Writes the per-arm numbers (n, agreement mean and
minimum, both mean IoUs and their difference, share of identical answers, pass) and the overall
verdict; prints one status line; exit 1 unless every arm passes.
"""
import argparse
import json
import sys

import numpy as np

from fth.boxes import iou, norm_box
from fth.predio import read_predictions


def compare(queries, ref_boxes, new, old):
    agree, iou_new, iou_old, same, missing, status_diff = [], [], [], 0, 0, 0
    for q in queries:
        key = (f"{q['pid']}_{q['view']}_{q['phase']}", q["struct"], q["cond"])
        if key not in new or key not in old:
            missing += 1
            continue
        a, b = new[key], old[key]
        ba, bb = a.get("box"), b.get("box")
        ref = ref_boxes[(key[0], key[1])]
        if ba is not None and bb is not None:
            agree.append(iou(ba, bb))
            same += int(list(ba) == list(bb))
        elif ba is None and bb is None:
            agree.append(1.0)
            same += int(a["status"] == b["status"])
            status_diff += int(a["status"] != b["status"])
        else:
            agree.append(0.0)
            status_diff += 1
        iou_new.append(iou(ba, ref) if ba is not None else 0.0)
        iou_old.append(iou(bb, ref) if bb is not None else 0.0)
    n = len(agree)
    out = {"n": n, "n_missing_rows": missing, "n_status_differs": status_diff,
           "agreement_mean_iou": float(np.mean(agree)) if n else None,
           "agreement_min_iou": float(np.min(agree)) if n else None,
           "mean_iou_vs_reference_new": float(np.mean(iou_new)) if n else None,
           "mean_iou_vs_reference_session1": float(np.mean(iou_old)) if n else None,
           "share_identical": same / n if n else None}
    out["mean_iou_difference_new_minus_session1"] = (
        out["mean_iou_vs_reference_new"] - out["mean_iou_vs_reference_session1"] if n else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--queries", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--arm", action="append", required=True, help="ARM=NEW.jsonl,REF.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-agreement", type=float, default=0.97)
    ap.add_argument("--max-iou-diff", type=float, default=0.01)
    a = ap.parse_args()
    queries = json.load(open(a.queries))
    ref_boxes = {}
    for r in json.load(open(a.index)):
        for s, b in r["box_px"].items():
            if b is not None:
                ref_boxes[(f"{r['pid']}_{r['view']}_{r['phase']}", s)] = norm_box(b, r["W"], r["H"])
    res = {"rule": f"per arm, LV and LA pooled: agreement mean IoU >= {a.min_agreement} and "
                   f"|mean IoU vs reference, new - session 1| <= {a.max_iou_diff}",
           "n_queries": len(queries),
           "patients": sorted({q["pid"] for q in queries}), "arms": {}}
    for spec in a.arm:
        arm, files = spec.split("=", 1)
        newp, refp = files.split(",", 1)
        r = {"new_file": newp.split("/")[-1], "session1_file": refp.split("/")[-1]}
        try:
            new, _ = read_predictions(newp)
            old, _ = read_predictions(refp)
        except (OSError, ValueError) as e:
            r.update({"pass": False, "reason": f"cannot read predictions: {e}"})
            res["arms"][arm] = r
            continue
        r.update(compare(queries, ref_boxes, new, old))
        reasons = []
        if r["n_missing_rows"] or not r["n"]:
            reasons.append(f"{r['n_missing_rows']} queries without a row")
        if r["n"] and r["agreement_mean_iou"] < a.min_agreement:
            reasons.append(f"agreement {r['agreement_mean_iou']:.4f} < {a.min_agreement}")
        if r["n"] and abs(r["mean_iou_difference_new_minus_session1"]) > a.max_iou_diff:
            reasons.append(f"mean IoU difference {r['mean_iou_difference_new_minus_session1']:+.4f}")
        r["pass"] = not reasons
        if reasons:
            r["reason"] = "; ".join(reasons)
        res["arms"][arm] = r
    res["pass"] = bool(res["arms"]) and all(r["pass"] for r in res["arms"].values())
    parts = [f"{k} {'ok' if r['pass'] else 'FAIL'}"
             + (f" ({r['agreement_mean_iou']:.3f}, {r['mean_iou_difference_new_minus_session1']:+.4f})"
                if r.get("n") else "") for k, r in res["arms"].items()]
    res["status"] = ("PREFLIGHT PASSED: " if res["pass"] else "PREFLIGHT FAILED: ") + ", ".join(parts)
    json.dump(res, open(a.out, "w"), indent=1)
    print(res["status"])
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
