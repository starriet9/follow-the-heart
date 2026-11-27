"""Prepare images, queries, LLaMA-Factory datasets, detector and segmentation data per split.

Usage (from the repository root):
    .venv/bin/python -I scripts/prep_data.py --split train val [--root data/camus]
        [--out data/prep] [--derived data/derived] [--abs-root PATH] [--limit N]

Writes under --out (git-ignored; never committed):
  img/<key>.png                     VLM-size image (long side 560, multiples of 28, bicubic)
  img/<key>_warp_<lv|la>_<110|090>.png   warped images (non-training splits only)
  queries_<split>.json              non-training splits: clean x 4 structures + 4 warp conditions
                                    x the warped chamber, per frame (8 queries per frame)
  det_<split>.json                  detector annotations of the clean images, VLM-size pixels,
                                    class ids 1..4 = lv, la, wall_l, wall_r
  seg_<split>.npz                   288 x 384 image/mask arrays (+ warped variants for
                                    non-training splits), keys and original sizes
  lf/camus_A.json, lf/camus_B.json, lf/dataset_info.json   (training split only)
and --derived/warp_truth_<split>.json for non-training splits:
  {"<key>|<lv|la>|<110|090>": normalized tight box of the warped chamber's mask}.

LLaMA-Factory image paths: absolute paths under --abs-root (default: this machine's resolved
--out). On a training server pass --abs-root with the directory where the prep folder will
live there (LLaMA-Factory joins a relative path with its media_dir, which defaults to the
dataset_dir, so absolute paths avoid any dependence on that setting).

Patients come from fth.io.load_split (the test split stays sealed unless FTH_UNSEAL_TEST=1).
Sample order: patient list order, view (2CH, 4CH), phase (ED, ES), structure (lv, la, wall_l,
wall_r). Deterministic.
"""
import argparse
import collections
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from fth import PHASES, VIEWS
from fth.boxes import norm_box, tight_box
from fth.io import DEFAULT_ROOT, load_frame
from fth.prep import (CHAMBER_LABELS, CHAMBERS, DET_CLASS, QUERY_STRUCTS, SEG_H, SEG_W,
                      TRAIN_SPLIT, WARP_CONDS, WARP_SCALES, frame_key, lf_dataset_info, lf_row, make_qid,
                      query_prompt, ref_boxes, split_patients, warp_name, warp_truth_key)
from fth.sizing import box_to_vlm, vlm_size
from fth.warp import chamber_warp

N_SUBSET_B = 100
_G = {}


def _init(root, out):
    _G.update(root=root, out=out)


def _seg(img, msk):
    si = np.asarray(Image.fromarray(img).resize((SEG_W, SEG_H), Image.BILINEAR))
    sm = np.asarray(Image.fromarray(msk).resize((SEG_W, SEG_H), Image.NEAREST))
    return si, sm


def work(job):
    split, pid, view, phase = job
    img, m = load_frame(_G["root"], pid, view, phase)
    H, W = m.shape
    w, h = vlm_size(W, H)
    key = frame_key(pid, view, phase)
    Image.fromarray(img).resize((w, h), Image.BICUBIC).save(
        os.path.join(_G["out"], "img", key + ".png"))
    si, sm = _seg(img, m)
    res = {"split": split, "pid": pid, "view": view, "phase": phase, "key": key, "W": W, "H": H,
           "w": w, "h": h, "box_px": ref_boxes(m), "seg": [(key, si, sm)], "warp": {}}
    if split != TRAIN_SPLIT:
        for tag, sc in WARP_SCALES.items():
            for s in CHAMBERS:
                if res["box_px"][s] is None:
                    # the reference mask lacks this chamber: no warp image, no warp truth, no
                    # warped arrays and no query for it (PRESPEC section 3; counted in the report)
                    continue
                iw, mw, _ = chamber_warp(img, m, CHAMBER_LABELS[s], scale=sc)
                name = warp_name(key, s, tag)
                Image.fromarray(iw).resize((w, h), Image.BICUBIC).save(
                    os.path.join(_G["out"], "img", name + ".png"))
                res["warp"][(s, tag)] = norm_box(tight_box(mw == CHAMBER_LABELS[s]), W, H)
                wsi, wsm = _seg(iw, mw)
                res["seg"].append((name, wsi, wsm))
    return res


def check_against_index(results, index_paths):
    """Assert that the reference boxes equal those of the frame index files (where they have the
    frame). Returns the number of frames checked."""
    idx = {}
    for p in index_paths:
        if p and os.path.isfile(p):
            idx.update({(r["pid"], r["view"], r["phase"]): r for r in json.load(open(p))})
    n = 0
    for r in results:
        rec = idx.get((r["pid"], r["view"], r["phase"]))
        if rec is None:
            continue
        for s in QUERY_STRUCTS:
            if rec["box_px"][s] != r["box_px"][s]:
                raise AssertionError(f"{r['key']} {s}: {r['box_px'][s]} != index "
                                     f"{rec['box_px'][s]}")
        n += 1
    return n


def write_split(split, results, a):
    out = a.out
    img_rel = lambda name: f"img/{name}.png"  # noqa: E731
    # detector annotations (clean images only)
    det = {}
    for r in results:
        boxes, labels = [], []
        for s in QUERY_STRUCTS:
            b = box_to_vlm(r["box_px"][s], r["W"], r["H"])
            if b is not None:
                boxes.append([float(v) for v in b])
                labels.append(DET_CLASS[s])
        det[img_rel(r["key"])] = {"key": r["key"], "pid": r["pid"], "view": r["view"],
                                  "phase": r["phase"], "w": r["w"], "h": r["h"], "W": r["W"],
                                  "H": r["H"], "boxes": boxes, "labels": labels}
    json.dump({"classes": DET_CLASS, "images": det}, open(os.path.join(out, f"det_{split}.json"),
                                                        "w"))
    # segmentation arrays
    seg = [x for r in results for x in r["seg"]]
    size = {r["key"]: (r["W"], r["H"]) for r in results}
    src = [k.split("_warp_")[0] for k, _, _ in seg]
    np.savez(os.path.join(out, f"seg_{split}.npz"), img=np.stack([x[1] for x in seg]),
             msk=np.stack([x[2] for x in seg]), key=np.array([x[0] for x in seg]),
             W=np.array([size[s][0] for s in src]), H=np.array([size[s][1] for s in src]))
    counts = {"frames": len(results), "seg_arrays": len(seg), "det_images": len(det),
              "det_boxes": sum(len(v["boxes"]) for v in det.values())}
    if split == TRAIN_SPLIT:
        abs_root = os.path.abspath(a.abs_root or out)
        os.makedirs(os.path.join(out, "lf"), exist_ok=True)
        pids_b = set(split_patients(TRAIN_SPLIT, a.root)[:N_SUBSET_B])
        rows_a, rows_b, n_decl = [], [], 0
        for r in results:
            ipath = os.path.join(abs_root, img_rel(r["key"]))
            for s in QUERY_STRUCTS:
                if r["box_px"][s] is None:      # absent in the reference: no sample
                    n_decl += 1
                    continue
                row = lf_row(ipath, r["view"], s, r["box_px"][s], r["W"], r["H"])
                rows_a.append(row)
                if r["pid"] in pids_b:
                    rows_b.append(row)
        json.dump(rows_a, open(os.path.join(out, "lf", "camus_A.json"), "w"))
        json.dump(rows_b, open(os.path.join(out, "lf", "camus_B.json"), "w"))
        json.dump(lf_dataset_info(), open(os.path.join(out, "lf", "dataset_info.json"), "w"),
                  indent=1)
        counts.update(lf_camus_A=len(rows_a), lf_camus_B=len(rows_b),
                      lf_skipped_absent_structure=n_decl,
                      lf_patients_B=len({r["pid"] for r in results if r["pid"] in pids_b}))
    else:
        queries, truth = [], {}
        for r in results:
            base = {"pid": r["pid"], "view": r["view"], "phase": r["phase"], "w": r["w"],
                    "h": r["h"], "W": r["W"], "H": r["H"]}
            for s in QUERY_STRUCTS:
                if r["box_px"][s] is None:
                    continue
                queries.append({"qid": make_qid(r["key"], s, "clean"), "image": img_rel(r["key"]),
                                "struct": s, "cond": "clean", "prompt": query_prompt(r["view"], s),
                                **base})
            for cond, (s, tag) in WARP_CONDS.items():
                if r["box_px"][s] is None:
                    continue
                queries.append({"qid": make_qid(r["key"], s, cond),
                                "image": img_rel(warp_name(r["key"], s, tag)), "struct": s,
                                "cond": cond, "prompt": query_prompt(r["view"], s), **base})
                truth[warp_truth_key(r["key"], s, tag)] = r["warp"][(s, tag)]
        json.dump(queries, open(os.path.join(out, f"queries_{split}.json"), "w"))
        os.makedirs(a.derived, exist_ok=True)
        json.dump(truth, open(os.path.join(a.derived, f"warp_truth_{split}.json"), "w"))
        counts.update(queries=len(queries), warp_truth=len(truth),
                      queries_by_cond=dict(collections.Counter(q["cond"] for q in queries)))
    absent = [f"{r['key']}|{s}" for r in results for s in QUERY_STRUCTS if r["box_px"][s] is None]
    counts["absent_reference_structures"] = {
        "n": len(absent), "by_struct": dict(collections.Counter(x.split("|")[1] for x in absent)),
        "frame_structures": absent,
        "rule": "no image, warp, warp truth, sample or query for a structure the reference mask "
                "lacks (PRESPEC section 3)"}
    sizes = collections.Counter(f"{r['w']}x{r['h']}" for r in results)
    counts["vlm_sizes"] = dict(sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0])))
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", nargs="+", default=["train", "val"],
                    choices=["train", "val", "test"])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default="data/prep")
    ap.add_argument("--derived", default="data/derived")
    ap.add_argument("--index", nargs="*", default=None,
                    help="frame index files used to cross-check the reference boxes where they "
                         "have the frame (default: <derived>/index_trainval.json and "
                         "<derived>/index_<split>.json, if present)")
    ap.add_argument("--abs-root", default=None,
                    help="absolute prep root written into the LLaMA-Factory image paths "
                         "(default: the resolved --out on this machine)")
    ap.add_argument("--limit", type=int, default=0, help="first N patients per split (smoke)")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    report = {}
    for split in a.split:
        pids = split_patients(split, a.root)
        if a.limit:
            pids = pids[:a.limit]
        jobs = [(split, p, v, ph) for p in pids for v in VIEWS for ph in PHASES]
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.root, a.out)) as ex:
            results = list(ex.map(work, jobs, chunksize=4))
        idx_paths = a.index if a.index is not None else [
            os.path.join(a.derived, "index_trainval.json"),
            os.path.join(a.derived, f"index_{split}.json")]
        n_checked = check_against_index(results, idx_paths)
        report[split] = {"patients": len(pids), "index_crosschecked_frames": n_checked,
                         **write_split(split, results, a)}
        print(json.dumps({split: report[split]}, indent=1), flush=True)
    rp = os.path.join(a.out, "prep_report.json")
    old = json.load(open(rp)) if os.path.isfile(rp) else {}
    old.update(report)
    json.dump(old, open(rp, "w"), indent=1)


if __name__ == "__main__":
    main()
