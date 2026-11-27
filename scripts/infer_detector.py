"""Run a trained detector and write contract JSONL predictions (top-scoring box per class).

Usage (from the repository root), one of three input modes:
    # all queries of a split (clean x 4 structures + warp conditions x warped chamber)
    # (or --queries data/prep/queries_clips_<split>.json for the display-only clips)
    .venv/bin/python -I scripts/infer_detector.py --ckpt RUN/model_last.pt --split val
        [--prep data/prep] [--out results/preds/det_A_seed0_val.jsonl]
    # clean frames of a patient range of a split (e.g. pseudo-labels: training lines 100..399)
    ... --frames-of train --patients 100:400 --out data/runs/det_B100/preds_train_100_400.jsonl
    # an arbitrary list of images (paths relative to --prep, one per line)
    ... --image-list FILE --out preds.jsonl

Score threshold 0 and up to 1,000 detections per image (all candidates after per-class NMS are
considered); per class the top-scoring box is kept; a class without any box gives status
'none'. Boxes are normalized by the input image width and height. Inference in float32.
Rows follow src/fth/contract.py. In --image-list mode rows also carry 'image' and the qid uses
the file stem as the frame key.
"""
import argparse
import json
import os
import re
import time

import numpy as np
from PIL import Image

from fth.contract import pred_row, row_for_query, validate_rows, write_jsonl
from fth.det import build_model, check_native_scale, image_tensor, set_inference_params, \
    top_per_class
from fth.io import DEFAULT_ROOT
from fth.prep import QUERY_STRUCTS, split_patients

_KEY_RE = re.compile(r"^(.+)_(2CH|4CH)_(ED|ES)$")


def default_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def run(model, prep, paths, dev, bs):
    """{relative image path: {struct: (box_norm, score) | None}} and images/s."""
    import torch
    out, t0 = {}, time.time()
    model.eval()
    with torch.no_grad():
        for i in range(0, len(paths), bs):
            chunk = paths[i:i + bs]
            arrs = [np.asarray(Image.open(os.path.join(prep, p)).convert("L")) for p in chunk]
            res = model([image_tensor(x).to(dev) for x in arrs])
            for p, x, r in zip(chunk, arrs, res):
                out[p] = top_per_class(r, x.shape[1], x.shape[0])
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    return out, len(paths) / max(time.time() - t0, 1e-9)


def box_of(det, struct):
    return None if det[struct] is None else det[struct][0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prep", default="data/prep")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--split", help="queries_<split>.json")
    m.add_argument("--queries", help="a query file, e.g. queries_clips_<split>.json (clips)")
    m.add_argument("--frames-of", help="clean frames of this split (det_<split>.json)")
    m.add_argument("--image-list")
    ap.add_argument("--patients", default=None,
                    help="with --frames-of: a:b = lines a..b-1 of the split list (0-based)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N queries/images (smoke)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = a.device or default_device()
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    model.to(dev)
    set_inference_params(model)

    if a.split or a.queries:
        queries = json.load(open(a.queries or os.path.join(a.prep, f"queries_{a.split}.json")))
        if a.limit:
            queries = queries[:a.limit]
        paths = list(dict.fromkeys(q["image"] for q in queries))
        check_native_scale(model.transform, sorted({(q["w"], q["h"]) for q in queries}), dev)
        det, ips = run(model, a.prep, paths, dev, a.bs)
        rows = [row_for_query(q, box_of(det[q["image"]], q["struct"])) for q in queries]
        validate_rows(rows, queries, allowed_status=("box", "none"))
    elif a.frames_of:
        ann = json.load(open(os.path.join(a.prep, f"det_{a.frames_of}.json")))["images"]
        pids = split_patients(a.frames_of, a.root)
        if a.patients:
            lo, hi = (int(x) if x else None for x in a.patients.split(":"))
            pids = pids[lo:hi]
        keep = set(pids)
        paths = [p for p, e in ann.items() if e["pid"] in keep]
        if a.limit:
            paths = paths[:a.limit]
        check_native_scale(model.transform, sorted({(ann[p]["w"], ann[p]["h"]) for p in paths}),
                           dev)
        det, ips = run(model, a.prep, paths, dev, a.bs)
        rows = [pred_row(ann[p]["pid"], ann[p]["view"], ann[p]["phase"], s, "clean",
                         box_of(det[p], s)) for p in paths for s in QUERY_STRUCTS]
        validate_rows(rows, allowed_status=("box", "none"))
    else:
        paths = [ln.strip() for ln in open(a.image_list) if ln.strip()]
        if a.limit:
            paths = paths[:a.limit]
        det, ips = run(model, a.prep, paths, dev, a.bs)
        rows = []
        for p in paths:
            stem = os.path.splitext(os.path.basename(p))[0]
            mm = _KEY_RE.match(stem)
            pid, view, phase = mm.groups() if mm else (None, None, None)
            for s in QUERY_STRUCTS:
                b = box_of(det[p], s)
                rows.append({"qid": f"{stem}|{s}|clean", "pid": pid, "view": view,
                             "phase": phase, "struct": s, "cond": "clean",
                             "status": "box" if b is not None else "none", "box_norm": b,
                             "image": p})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    write_jsonl(rows, a.out)
    n_box = sum(r["status"] == "box" for r in rows)
    print(json.dumps({"rows": len(rows), "box": n_box, "none": len(rows) - n_box,
                      "images": len(paths), "images_per_s": ips, "device": dev,
                      "out": a.out}), flush=True)


if __name__ == "__main__":
    main()
