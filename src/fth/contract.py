"""Prediction-file contract shared by every arm (JSONL, one row per query).

Row: {"qid": "<pid>_<view>_<phase>|<struct>|<cond>", "pid", "view": "2CH|4CH", "phase": "ED|ES",
      "struct": "lv|la|wall_l|wall_r", "cond": "clean|warp_lv_110|warp_la_110|warp_lv_090|
      warp_la_090", "status": "box|declined|unparseable|zero_area|none", "box_norm": [x1, y1, x2, y2] | None}
box_norm is normalized by image width and height. Under a warp condition only the warped chamber
is queried. The detector and the U-Net write status 'box' or 'none'.
"""
import json
import math
import re

from .prep import CLIP_COND, CONDS, QUERY_STRUCTS, WARP_CONDS, frame_key, make_qid

_CLIP_PHASE = re.compile(r"^f\d{2,3}$")

STATUSES = ("box", "declined", "unparseable", "zero_area", "none")
FIELDS = ("qid", "pid", "view", "phase", "struct", "cond", "status", "box_norm")


def pred_row(pid, view, phase, struct, cond, box_norm):
    """Contract row; status 'box' if box_norm is given, else 'none'."""
    return {"qid": make_qid(frame_key(pid, view, phase), struct, cond), "pid": pid,
            "view": view, "phase": phase, "struct": struct, "cond": cond,
            "status": "box" if box_norm is not None else "none",
            "box_norm": None if box_norm is None else [float(v) for v in box_norm]}


def row_for_query(q, box_norm):
    return pred_row(q["pid"], q["view"], q["phase"], q["struct"], q["cond"], box_norm)


def validate_rows(rows, queries=None, allowed_status=STATUSES):
    """Raise ValueError on any contract violation. With `queries`, also require exactly one row
    per query qid (same set, no duplicates). Returns the number of rows."""
    seen = set()
    for i, r in enumerate(rows):
        where = f"row {i} ({r.get('qid')})"
        if not set(FIELDS) <= set(r):
            raise ValueError(f"{where}: missing fields {sorted(set(FIELDS) - set(r))}")
        clip = r["cond"] == CLIP_COND
        if r["view"] not in ("2CH", "4CH") or not (
                r["phase"] in ("ED", "ES") or (clip and _CLIP_PHASE.match(r["phase"]))):
            raise ValueError(f"{where}: bad view/phase")
        if r["struct"] not in QUERY_STRUCTS or (r["cond"] not in CONDS and not clip):
            raise ValueError(f"{where}: bad struct/cond")
        if r["cond"] in WARP_CONDS and WARP_CONDS[r["cond"]][0] != r["struct"]:
            raise ValueError(f"{where}: struct {r['struct']} queried under {r['cond']}")
        if r["qid"] != make_qid(frame_key(r["pid"], r["view"], r["phase"]), r["struct"],
                                r["cond"]):
            raise ValueError(f"{where}: qid does not match its fields")
        if r["status"] not in allowed_status:
            raise ValueError(f"{where}: status {r['status']!r} not allowed")
        b = r["box_norm"]
        if r["status"] == "box":
            if (not isinstance(b, list) or len(b) != 4
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in b)):
                raise ValueError(f"{where}: status box needs 4 finite numbers")
        elif b is not None:
            raise ValueError(f"{where}: box_norm must be null when status is {r['status']}")
        if r["qid"] in seen:
            raise ValueError(f"{where}: duplicate qid")
        seen.add(r["qid"])
    if queries is not None:
        want = {q["qid"] for q in queries}
        if want != seen:
            raise ValueError(f"rows/queries mismatch: {len(want - seen)} missing, "
                             f"{len(seen - want)} extra")
    return len(rows)


def write_jsonl(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]
