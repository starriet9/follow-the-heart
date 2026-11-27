"""Content hashes of the prepared data, comparable across machines.

Usage: python -I scripts/pipeline/hash_prep.py [--prep data/prep] [--derived data/derived]
           [--expected FILE] [--out FILE] [--write-expected FILE]
JSON files are hashed byte-wise, except the LLaMA-Factory datasets, whose absolute image root
(machine-specific) is replaced by '<PREP>' first. NPZ arrays are hashed by their array contents
(dtype, shape, bytes); PNG images by their decoded pixels (independent of the PNG encoder).
With --expected, each hash is compared and the result printed (a mismatch is reported, not fatal:
it means a library version produced different bytes; the numbers then need a look).
"""
import argparse
import glob
import hashlib
import json
import os

import numpy as np

JSON_FILES = ("queries_val.json", "det_train.json", "det_val.json")
LF_FILES = ("lf/camus_A.json", "lf/camus_B.json", "lf/dataset_info.json")


def h_bytes(b):
    return hashlib.sha256(b).hexdigest()


def lf_normalized(path):
    rows = json.load(open(path))
    if isinstance(rows, list) and rows and "images" in rows[0]:
        roots = {os.path.dirname(os.path.dirname(r["images"][0])) for r in rows}
        if len(roots) != 1:
            raise ValueError(f"{path}: several image roots")
        root = roots.pop()
        txt = open(path).read().replace(json.dumps(root)[1:-1] + "/", "<PREP>/")
        return txt.encode()
    return open(path, "rb").read()


def h_npz(path):
    z = np.load(path)
    h = hashlib.sha256()
    for k in sorted(z.files):
        a = z[k]
        h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def h_images(prep):
    from PIL import Image
    h = hashlib.sha256()
    files = sorted(glob.glob(os.path.join(prep, "img", "*.png")))
    for p in files:
        im = Image.open(p)
        h.update(os.path.basename(p).encode() + str(im.size).encode() + im.mode.encode())
        h.update(np.asarray(im).tobytes())
    return h.hexdigest(), len(files)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prep", default="data/prep")
    ap.add_argument("--derived", default="data/derived")
    ap.add_argument("--expected", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--write-expected", default=None)
    a = ap.parse_args()
    out = {}
    for f in JSON_FILES:
        out[f] = h_bytes(open(os.path.join(a.prep, f), "rb").read())
    for f in LF_FILES:
        out[f + " (root-normalized)"] = h_bytes(lf_normalized(os.path.join(a.prep, f)))
    for f in ("warp_truth_val.json", "index_trainval.json"):
        out["derived/" + f] = h_bytes(open(os.path.join(a.derived, f), "rb").read())
    for f in ("seg_train.npz", "seg_val.npz"):
        out[f + " (arrays)"] = h_npz(os.path.join(a.prep, f))
    out["img/*.png (pixels)"], out["n_images"] = h_images(a.prep)
    res = {"hashes": out}
    if a.expected and os.path.isfile(a.expected):
        exp = json.load(open(a.expected))["hashes"]
        res["compare"] = {k: ("MATCH" if exp.get(k) == v else "MISMATCH") for k, v in out.items()}
        res["all_match"] = all(x == "MATCH" for x in res["compare"].values())
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    if a.write_expected:
        json.dump({"note": "content hashes of the reference machine's prepared data "
                           "(scripts/pipeline/hash_prep.py)", "hashes": out},
                  open(a.write_expected, "w"), indent=1)


if __name__ == "__main__":
    main()
