"""Convert the validation pilot's prediction files into the prediction-file contract.

Usage (from the repository root; inputs are read only):
    .venv/bin/python -I scripts/convert_pilot_preds.py --pilot-dir <pilot results dir> \
        --index data/derived/index_trainval.json --out data/derived/pilot

Pilot formats:
- VLM rows (zs_all.jsonl, tuned_all.jsonl, tuned3_all.jsonl): "box" in pixels of the model input
  with "grid_hw" = [h, w] of that input (normalized by those), or null; "raw" model text;
  cond "g2" = the +10% warp of the queried chamber; structs lv, myo, la.
- unet_boxes.json: normalized boxes keyed "<frame>" and "<frame>_g2lv" / "<frame>_g2la".
- g2_truth.json: warped-truth boxes in original pixels, keyed "<frame>|<struct>".
Output: <out>/{zeroshot,lora_1ep,lora_3ep,unet}.jsonl and <out>/warp_truth.json.
"""
import argparse
import json
import os

from fth.boxes import norm_box
from fth.predio import prediction_row, warp_cond, warp_truth_key, write_predictions
from fth.prompts import parse_answer

VLM_FILES = {"zeroshot": "zs_all.jsonl", "lora_1ep": "tuned_all.jsonl",
             "lora_3ep": "tuned3_all.jsonl"}
PILOT_STRUCTS = ("lv", "myo", "la")
PILOT_SCALE = 1.10


def split_key(fkey):
    pid, view, phase = fkey.rsplit("_", 2)
    return pid, view, phase


def cond_of(c, struct):
    if c == "clean":
        return "clean"
    if c == "g2":
        return warp_cond(struct, PILOT_SCALE)
    raise ValueError(f"unknown pilot condition {c!r}")


def convert_vlm(path):
    rows = []
    for ln in open(path):
        if not ln.strip():
            continue
        r = json.loads(ln)
        fkey, struct, c = r["qid"].split("|")
        pid, view, phase = split_key(fkey)
        b = r.get("box")
        if b is not None:
            gh, gw = r["grid_hw"]
            status, bn = "box", [b[0] / gw, b[1] / gh, b[2] / gw, b[3] / gh]
        else:
            status, bn = parse_answer(r.get("raw"))["status"], None
            if status == "box":   # the pilot parser rejected it; keep the pilot's verdict
                status = "unparseable"
        rows.append(prediction_row(pid, view, phase, struct, cond_of(c, struct), status, bn,
                                   raw=r.get("raw")))
    return rows


def convert_unet(path, index):
    ub = json.load(open(path))
    rows = []
    for fkey in index:
        pid, view, phase = split_key(fkey)
        for s in PILOT_STRUCTS:
            b = ub[fkey][s]
            rows.append(prediction_row(pid, view, phase, s, "clean",
                                       "box" if b else "none", b if b else None))
        for s in ("lv", "la"):
            b = ub[f"{fkey}_g2{s}"][s]
            rows.append(prediction_row(pid, view, phase, s, warp_cond(s, PILOT_SCALE),
                                       "box" if b else "none", b if b else None))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot-dir", required=True,
                    help="folder with zs_all.jsonl, tuned_all.jsonl, tuned3_all.jsonl, "
                         "unet_boxes.json, g2_truth.json")
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    index = {f"{r['pid']}_{r['view']}_{r['phase']}": r for r in json.load(open(a.index))
             if r["split"] == "val"}
    os.makedirs(a.out, exist_ok=True)
    for name, fn in VLM_FILES.items():
        rows = convert_vlm(os.path.join(a.pilot_dir, fn))
        write_predictions(os.path.join(a.out, f"{name}.jsonl"), rows)
        print(name, len(rows), "rows")
    rows = convert_unet(os.path.join(a.pilot_dir, "unet_boxes.json"), index)
    write_predictions(os.path.join(a.out, "unet.jsonl"), rows)
    print("unet", len(rows), "rows")
    g2 = json.load(open(os.path.join(a.pilot_dir, "g2_truth.json")))
    wt = {}
    for k, v in g2.items():
        fkey, s = k.split("|")
        r = index[fkey]
        pid, view, phase = split_key(fkey)
        wt[warp_truth_key(pid, view, phase, s, PILOT_SCALE)] = norm_box(v["box_px"][s], r["W"],
                                                                       r["H"])
    with open(os.path.join(a.out, "warp_truth.json"), "w") as f:
        json.dump(wt, f)
    print("warp truth", len(wt), "boxes")


if __name__ == "__main__":
    main()
