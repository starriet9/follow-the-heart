"""Prediction files: the contract every arm follows, a validating reader and a writer.

Format: JSONL, one row per query.
  {"qid": "<pid>_<view>_<phase>|<struct>|<cond>", "pid": ..., "view": "2CH|4CH",
   "phase": "ED|ES", "struct": "lv|la|wall_l|wall_r", "cond": "clean|warp_lv_110|...",
   "status": "box|declined|unparseable|zero_area|none", "box_norm": [x1, y1, x2, y2] | null,
   "raw": "<optional model text>"}
box_norm is normalized by image width and height (0-1). Under a warp condition only the warped
chamber is queried (lv on warp_lv_*, la on warp_la_*).

Reader rules: boxes are clipped to [0, 1]; a box with zero or negative area after clipping
gets status "none"; a non-box status never carries a box.

Warp truth: JSON {"<pid>_<view>_<phase>|<struct>|<scale>": [x1, y1, x2, y2] normalized}.
The scale is read as a number ("1.10", "1.1" and the percent form "110" are all accepted).
"""
import json
import re

from . import PHASES, VIEWS

STATUSES = ("box", "declined", "unparseable", "zero_area", "none")
CLEAN = "clean"
WARP_SCALES = {"110": 1.10, "090": 0.90}
_WARP_RE = re.compile(r"^warp_(lv|la)_(\d{3})$")
CLIP = "clip"  # display-only clip frames: phase is 'f<NN>' (half-sequence frame index)
_CLIP_PHASE_RE = re.compile(r"^f\d{2,3}$")


def frame_key(pid, view, phase):
    return f"{pid}_{view}_{phase}"


def make_qid(pid, view, phase, struct, cond=CLEAN):
    return f"{frame_key(pid, view, phase)}|{struct}|{cond}"


def warp_cond(struct, scale):
    """'warp_lv_110' for ('lv', 1.10)."""
    return f"warp_{struct}_{int(round(scale * 100)):03d}"


def parse_cond(cond):
    """Return None for 'clean', else (struct, scale) for a warp condition; ValueError otherwise."""
    if cond == CLEAN:
        return None
    m = _WARP_RE.match(cond)
    if not m:
        raise ValueError(f"unknown condition {cond!r}")
    return m.group(1), int(m.group(2)) / 100.0


def clip_box(b):
    """Clip a normalized box to [0, 1]; None if the clipped box has no area."""
    if b is None:
        return None
    c = [min(1.0, max(0.0, float(v))) for v in b]
    if c[2] - c[0] <= 0 or c[3] - c[1] <= 0:
        return None
    return c


def read_predictions(path):
    """Read and validate a prediction file.

    Returns (preds, info):
      preds: {(frame_key, struct, cond): {"status": str, "box": [x1, y1, x2, y2] | None}}
      info: {"n_rows", "n_clipped", "n_zero_area", "n_box_dropped_non_box_status"}
    Raises ValueError on malformed rows, inconsistent qids, unknown status or duplicate qids.
    """
    preds = {}
    info = {"n_rows": 0, "n_clipped": 0, "n_zero_area": 0, "n_box_dropped_non_box_status": 0}
    with open(path) as f:
        for ln_no, ln in enumerate(f, 1):
            if not ln.strip():
                continue
            r = json.loads(ln)
            where = f"{path}:{ln_no}"
            for k in ("qid", "pid", "view", "phase", "struct", "cond", "status"):
                if k not in r:
                    raise ValueError(f"{where}: missing field {k!r}")
            if r["view"] not in VIEWS or (r["phase"] not in PHASES and not (
                    r["cond"] == CLIP and _CLIP_PHASE_RE.match(r["phase"]))):
                raise ValueError(f"{where}: bad view/phase")
            if r["status"] not in STATUSES:
                raise ValueError(f"{where}: unknown status {r['status']!r}")
            if r["qid"] != make_qid(r["pid"], r["view"], r["phase"], r["struct"], r["cond"]):
                raise ValueError(f"{where}: qid does not match its fields")
            wc = None if r["cond"] == CLIP else parse_cond(r["cond"])
            if wc is not None and wc[0] != r["struct"]:
                raise ValueError(f"{where}: warp condition {r['cond']} queried for {r['struct']}")
            key = (frame_key(r["pid"], r["view"], r["phase"]), r["struct"], r["cond"])
            if key in preds:
                raise ValueError(f"{where}: duplicate qid {r['qid']}")
            status, raw_box = r["status"], r.get("box_norm")
            box = None
            if status == "box":
                if raw_box is None or len(raw_box) != 4:
                    raise ValueError(f"{where}: status 'box' without a 4-number box_norm")
                box = clip_box(raw_box)
                if box is None:
                    status = "none"
                    info["n_zero_area"] += 1
                elif box != [float(v) for v in raw_box]:
                    info["n_clipped"] += 1
            elif raw_box is not None:
                info["n_box_dropped_non_box_status"] += 1
            preds[key] = {"status": status, "box": box}
            info["n_rows"] += 1
    return preds, info


def prediction_row(pid, view, phase, struct, cond, status, box_norm, raw=None):
    """One contract row (dict). box_norm must be None unless status == 'box'."""
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    if (status == "box") != (box_norm is not None):
        raise ValueError("box_norm must be given exactly when status == 'box'")
    row = {"qid": make_qid(pid, view, phase, struct, cond), "pid": pid, "view": view,
           "phase": phase, "struct": struct, "cond": cond, "status": status,
           "box_norm": None if box_norm is None else [float(v) for v in box_norm]}
    if raw is not None:
        row["raw"] = raw
    return row


def write_predictions(path, rows):
    """Write contract rows (dicts from prediction_row) as JSONL."""
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _scale_from_key(s):
    v = float(s)
    return v / 100.0 if v >= 10 else v


def read_warp_truth(path):
    """Return {(frame_key, struct, scale_rounded_to_2dp): normalized box}."""
    d = json.load(open(path))
    out = {}
    for k, b in d.items():
        fk, struct, sc = k.split("|")
        out[(fk, struct, round(_scale_from_key(sc), 2))] = None if b is None else \
            [float(v) for v in b]
    return out


def warp_truth_key(pid, view, phase, struct, scale):
    return f"{frame_key(pid, view, phase)}|{struct}|{scale:.2f}"
