"""Rebuild the inputs of the public analyses from a CAMUS download and the predictions of this repository.

Usage (from the repository root, after scripts/download_camus.py fetched the training, validation and test patients):
    FTH_UNSEAL_TEST=1 .venv/bin/python -I reproduce/rebuild_inputs.py [--root data/camus] [--out data/reproduce]

Writes (all under git-ignored folders; no model is run):
  data/derived/index_trainval.json           reference boxes of the training and validation frames
                                             (scripts/build_index.py --split train val), for the cross-validations
                                             and the average-rise baseline
  <out>/test/out/derived/index_test.json     reference boxes of the test frames (scripts/build_index.py --split test)
  <out>/test/out/derived/warp_truth_test.json  reference boxes of the warped test frames (the computation of
                                             scripts/prep_data.py for the test split, without its images)
  <out>/test/out/preds/                      copies of predictions/test/preds/
  <out>/test/out/{markers.txt,preds_test.sha256}, <out>/INFERENCE_ENDED   copies of the session's records
The layout is that of the test session's output folder, so scripts/pipeline/50_analyze_test.sh, the post hoc
analyses and the figure code read it with --results-dir <out>/test/out (and FTH_RUN_S2_ROOT=<out>).

Checks: every copied prediction file matches predictions/test/preds_test.sha256; the rebuilt index_test.json and
warp_truth_test.json are compared with the checksums the test session recorded (predictions/test/SHA256SUMS) and the
result is printed. The test split is read only with FTH_UNSEAL_TEST=1 (fth.io refuses otherwise).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PRED = os.path.join(REPO, "predictions")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_sums(p):
    out = {}
    for ln in open(p):
        if ln.strip():
            h, name = ln.split(None, 1)
            out[name.strip().lstrip("./").lstrip("/")] = h
    return out


def warp_truth(root, split="test"):
    """{'<key>|<lv|la>|<110|090>': normalized tight box of the warped chamber's mask}, in the order of
    scripts/prep_data.py (patients in split order, views, phases; the warp conditions in their fixed order)."""
    from fth import PHASES, VIEWS
    from fth.boxes import norm_box, tight_box
    from fth.io import load_frame
    from fth.prep import CHAMBER_LABELS, CHAMBERS, WARP_CONDS, WARP_SCALES, frame_key, ref_boxes, split_patients, warp_truth_key
    from fth.warp import chamber_warp
    truth = {}
    for pid in split_patients(split, root):
        for view in VIEWS:
            for phase in PHASES:
                img, m = load_frame(root, pid, view, phase)
                H, W = m.shape
                key = frame_key(pid, view, phase)
                box = ref_boxes(m)
                warp = {}
                for tag, sc in WARP_SCALES.items():
                    for s in CHAMBERS:
                        if box[s] is None:
                            continue
                        _, mw, _ = chamber_warp(img, m, CHAMBER_LABELS[s], scale=sc)
                        warp[(s, tag)] = norm_box(tight_box(mw == CHAMBER_LABELS[s]), W, H)
                for cond, (s, tag) in WARP_CONDS.items():
                    if box[s] is None:
                        continue
                    truth[warp_truth_key(key, s, tag)] = warp[(s, tag)]
    return truth


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="data/camus")
    ap.add_argument("--out", default=os.path.join("data", "reproduce"))
    ap.add_argument("--derived", default=os.path.join("data", "derived"),
                    help="where index_trainval.json is written (the default is where the analyses read it)")
    ap.add_argument("--skip-trainval", action="store_true", help="do not rebuild index_trainval.json")
    a = ap.parse_args(argv)
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        sys.exit("refusing: rebuilding the test inputs reads the test split of CAMUS; run with FTH_UNSEAL_TEST=1 "
                 "(reading only; no model is run)")
    py = sys.executable
    res = os.path.join(a.out, "test", "out")
    der = os.path.join(res, "derived")
    os.makedirs(der, exist_ok=True)
    os.makedirs(os.path.join(res, "preds"), exist_ok=True)
    # predictions and the session's records
    sums = read_sums(os.path.join(PRED, "test", "preds_test.sha256"))
    for name, h in sums.items():
        src = os.path.join(PRED, "test", name)
        if sha256(src) != h:
            sys.exit(f"{src}: checksum differs from predictions/test/preds_test.sha256")
        shutil.copyfile(src, os.path.join(res, name))
    for name in os.listdir(os.path.join(PRED, "test", "preds")):
        if name.endswith(".source.json"):
            shutil.copyfile(os.path.join(PRED, "test", "preds", name), os.path.join(res, "preds", name))
    for name in ("markers.txt", "preds_test.sha256"):
        shutil.copyfile(os.path.join(PRED, "test", name), os.path.join(res, name))
    shutil.copyfile(os.path.join(PRED, "test", "INFERENCE_ENDED"), os.path.join(a.out, "INFERENCE_ENDED"))
    # reference boxes from the CAMUS masks
    if not a.skip_trainval:
        subprocess.run([py, "-I", os.path.join(REPO, "scripts", "build_index.py"), "--root", a.root, "--split", "train", "val",
                        "--out", os.path.join(a.derived, "index_trainval.json")], check=True)
    subprocess.run([py, "-I", os.path.join(REPO, "scripts", "build_index.py"), "--root", a.root, "--split", "test",
                    "--out", os.path.join(der, "index_test.json")], check=True)
    json.dump(warp_truth(a.root), open(os.path.join(der, "warp_truth_test.json"), "w"))
    session = read_sums(os.path.join(PRED, "test", "SHA256SUMS"))
    for name in ("derived/index_test.json", "derived/warp_truth_test.json"):
        same = sha256(os.path.join(res, name)) == session.get(name)
        print(f"{name}: {'identical to' if same else 'DIFFERENT from'} the file of the test session")
    print(f"-> {res} (predictions: {len(sums)} files verified)")
    return {name: sha256(os.path.join(res, name)) == session.get(name) for name in ("derived/index_test.json", "derived/warp_truth_test.json")}


if __name__ == "__main__":
    main()
