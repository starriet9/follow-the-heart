"""Prepare half-sequence clips for display-only inference (the GIF of SPEC section 7).

Usage (from the repository root):
    .venv/bin/python -I scripts/prep_clips.py --split val [--view 4CH|2CH|all]
        [--quality Good|Medium|Poor|all] [--root data/camus] [--out data/prep]
        [--derived data/derived] [--limit N]

For every patient-view of the split that passes the view and ImageQuality filters (defaults:
4CH, Good) and whose half-sequence is usable (fth.io.load_half_sequence(...)
['lv_area_consistent'] is True; the others are listed as excluded), writes:
  <out>/clips/<pid>_<view>_f<NN>.png       every stored frame at VLM size (bicubic, as prep_data)
  <out>/queries_clips_<split>.json         lv and la per frame: qid '<pid>_<view>_f<NN>|<s>|clip',
                                           phase 'f<NN>', cond 'clip', the usual prompt
  <out>/seg_clips_<split>.npz              288 x 384 arrays (dataset masks) for the U-Net
  <out>/clips_images_<split>.txt           detector image list (paths relative to <out>)
  <derived>/clips_meta_<split>.json        per clip: n_frames, cfg ED/ES (0-based), frame order
                                           ED -> ES, frame rate, W, H, pixel spacing (mm), and per
                                           frame the dataset mask's normalized LV and LA tight
                                           boxes. Under data/: per-frame boxes are not published.
Clip predictions are display-only and enter no metric (PRESPEC section 6). NN is the stored
frame index (0-based); direction always comes from the cfg indices, never from frame order.
"""
import argparse
import collections
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from fth.boxes import norm_box, tight_box
from fth.io import DEFAULT_ROOT, load_cfg, load_half_sequence, load_pixel_spacing
from fth.prep import (CLIP_COND, CLIP_STRUCTS, SEG_H, SEG_W, clip_phase, make_qid, query_prompt,
                      split_patients)
from fth.sizing import vlm_size

_G = {}


def _init(root, out):
    _G.update(root=root, out=out)


def work(job):
    pid, view = job
    root, out = _G["root"], _G["out"]
    hs = load_half_sequence(root, pid, view)
    cfg = hs["cfg"]
    rec = {"pid": pid, "view": view, "ImageQuality": cfg.get("ImageQuality"),
           "usable": bool(hs["lv_area_consistent"])}
    if not rec["usable"]:
        return rec, [], []
    T, H, W = hs["frames"].shape
    w, h = vlm_size(W, H)
    ed, es = hs["ed_idx"], hs["es_idx"]
    order = list(range(ed, es + 1)) if ed <= es else list(range(ed, es - 1, -1))
    sp = load_pixel_spacing(root, pid, view, "ED")
    frames, seg = [], []
    for t in range(T):
        img, msk = hs["frames"][t], hs["masks"][t]
        ph = clip_phase(t)
        key = f"{pid}_{view}_{ph}"
        Image.fromarray(img).resize((w, h), Image.BICUBIC).save(
            os.path.join(out, "clips", key + ".png"))
        si = np.asarray(Image.fromarray(img).resize((SEG_W, SEG_H), Image.BILINEAR))
        sm = np.asarray(Image.fromarray(msk).resize((SEG_W, SEG_H), Image.NEAREST))
        seg.append((key, si, sm, W, H))
        frames.append({"phase": ph, "lv": norm_box(tight_box(msk == 1), W, H),
                       "la": norm_box(tight_box(msk == 3), W, H)})
    rec.update(n_frames=T, ed_idx=ed, es_idx=es, order_ed_to_es=[clip_phase(t) for t in order],
               ed_first=bool(hs["ed_first"]), frame_rate=float(cfg.get("FrameRate", "nan")),
               W=int(W), H=int(H), w=w, h=h, pixel_spacing_mm=[float(x) for x in sp],
               frames=frames)
    return rec, frames, seg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--view", default="4CH", choices=["2CH", "4CH", "all"])
    ap.add_argument("--quality", default="Good", choices=["Good", "Medium", "Poor", "all"])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default="data/prep")
    ap.add_argument("--derived", default="data/derived")
    ap.add_argument("--limit", type=int, default=0, help="first N patients (smoke)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "clips"), exist_ok=True)
    os.makedirs(a.derived, exist_ok=True)
    pids = split_patients(a.split, a.root)
    if a.limit:
        pids = pids[:a.limit]
    views = ("2CH", "4CH") if a.view == "all" else (a.view,)
    jobs, filtered = [], collections.Counter()
    for pid in pids:
        for v in views:
            iq = load_cfg(a.root, pid, v).get("ImageQuality")
            if a.quality != "all" and iq != a.quality:
                filtered[iq] += 1
                continue
            jobs.append((pid, v))
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.root, a.out)) as ex:
        res = list(ex.map(work, jobs))
    meta, queries, seg, images, excluded = {}, [], [], [], []
    n_absent = 0
    for rec, frames, sg in res:
        ck = f"{rec['pid']}_{rec['view']}"
        if not rec["usable"]:
            excluded.append(ck)
            continue
        meta[ck] = rec
        for f in frames:
            key = f"{ck}_{f['phase']}"
            images.append(f"clips/{key}.png")
            for s in CLIP_STRUCTS:
                if f[s] is None:            # the dataset mask of this frame lacks the structure
                    n_absent += 1
                    continue
                queries.append({"qid": make_qid(key, s, CLIP_COND), "image": f"clips/{key}.png",
                                "pid": rec["pid"], "view": rec["view"], "phase": f["phase"],
                                "struct": s, "cond": CLIP_COND,
                                "prompt": query_prompt(rec["view"], s), "w": rec["w"],
                                "h": rec["h"], "W": rec["W"], "H": rec["H"]})
        seg.extend(sg)
    json.dump(queries, open(os.path.join(a.out, f"queries_clips_{a.split}.json"), "w"))
    open(os.path.join(a.out, f"clips_images_{a.split}.txt"), "w").write(
        "".join(p + "\n" for p in images))
    if seg:
        np.savez(os.path.join(a.out, f"seg_clips_{a.split}.npz"),
                 img=np.stack([x[1] for x in seg]), msk=np.stack([x[2] for x in seg]),
                 key=np.array([x[0] for x in seg]), W=np.array([x[3] for x in seg]),
                 H=np.array([x[4] for x in seg]))
    json.dump({"split": a.split, "view": a.view, "quality": a.quality, "clips": meta,
               "excluded_lv_area_inconsistent": excluded},
              open(os.path.join(a.derived, f"clips_meta_{a.split}.json"), "w"))
    rep = {"split": a.split, "patients": len(pids), "views": list(views),
           "quality": a.quality, "filtered_out_by_quality": dict(filtered),
           "candidates": len(jobs), "clips": len(meta), "excluded_lv_area_inconsistent": excluded,
           "frames": len(images), "queries": len(queries),
           "frame_structures_absent_in_mask": n_absent,
           "frames_per_clip": {"min": min((m["n_frames"] for m in meta.values()), default=0),
                               "max": max((m["n_frames"] for m in meta.values()), default=0)}}
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
