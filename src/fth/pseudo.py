"""Label-source side experiment: VLM-C training set from detector boxes (pseudo-labels).

camus_C = the expert-derived samples of the first N training patients (identical rows to
camus_B) + samples of the other training patients whose answers are the labeling detector's
boxes (rounded to integer VLM-size pixels by prompts.format_answer). A frame-structure without a
detector box is left out and counted; a decline is never written.
"""
import os

import numpy as np

from . import PHASES, VIEWS
from .boxes import iou
from .prep import DET_STRUCT, QUERY_STRUCTS, frame_key, lf_row_vlm, make_qid


def abs_root_from_rows(rows):
    """Prep root of LLaMA-Factory rows whose images are '<root>/img/<key>.png'."""
    p = rows[0]["images"][0]
    return os.path.dirname(os.path.dirname(p))


def _box_vlm(box_norm, w, h):
    b = [box_norm[0] * w, box_norm[1] * h, box_norm[2] * w, box_norm[3] * h]
    b = [min(max(b[0], 0.0), w), min(max(b[1], 0.0), h), min(max(b[2], 0.0), w),
         min(max(b[3], 0.0), h)]
    r = [int(round(v)) for v in b]
    return b if (r[2] > r[0] and r[3] > r[1]) else None


def build_camus_c(rows_b, det_images, preds, other_pids, abs_root):
    """Return (rows_c, quality).

    rows_b: camus_B rows (copied unchanged, first). det_images: det_<split>.json 'images' (expert
    boxes in VLM-size pixels, used for the image size and the quality numbers). preds: {qid: row}
    of the detector on the clean frames of other_pids (contract rows). Order of the added rows:
    other_pids order, view, phase, structure.
    """
    by_key = {e["key"]: (path, e) for path, e in det_images.items()}
    rows = list(rows_b)
    q = {s: {"iou": [], "missing": 0, "zero_area": 0, "written": 0} for s in QUERY_STRUCTS}
    for pid in other_pids:
        for v in VIEWS:
            for ph in PHASES:
                key = frame_key(pid, v, ph)
                if key not in by_key:
                    raise KeyError(f"{key} not in the detector annotation file")
                rel, e = by_key[key]
                ref = {s: None for s in QUERY_STRUCTS}
                for b, lab in zip(e["boxes"], e["labels"]):
                    ref[DET_STRUCT[lab]] = b
                for s in QUERY_STRUCTS:
                    qid = make_qid(key, s, "clean")
                    if qid not in preds:
                        raise KeyError(f"no prediction row for {qid}")
                    p = preds[qid]
                    bv = (_box_vlm(p["box_norm"], e["w"], e["h"]) if p["status"] == "box"
                          else None)
                    if p["status"] != "box":
                        q[s]["missing"] += 1
                    elif bv is None:
                        q[s]["zero_area"] += 1
                    if ref[s] is not None:
                        q[s]["iou"].append(iou(bv, ref[s]) if bv is not None else 0.0)
                    if bv is None:
                        continue
                    rows.append(lf_row_vlm(os.path.join(abs_root, rel), v, s, bv))
                    q[s]["written"] += 1
    quality = {}
    for s, d in q.items():
        a = np.array(d["iou"], dtype=float)
        quality[s] = {"n_frames": int(len(a)), "mean_iou": float(a.mean()) if len(a) else None,
                      "recall_at_0.5": float((a >= 0.5).mean()) if len(a) else None,
                      "recall_at_0.75": float((a >= 0.75).mean()) if len(a) else None,
                      "missing": d["missing"], "zero_area_after_rounding": d["zero_area"],
                      "samples_written": d["written"]}
    return rows, quality
