"""Choose the prediction files that may enter an analysis: an arm of arms.tsv is included only
if its stage marker is done (markers.txt fetched with the outputs) and, for the test split, its
file is listed in preds_test.sha256 with a matching checksum. Prints one 'NAME=PATH' per line
(stdout); the reason for every arm left out goes to stderr.

Usage: python -I scripts/pipeline/select_arms.py --split val|test --results DIR [DIR ...]
           [--arms scripts/pipeline/arms.tsv]
Validation markers: zeroshot -> zeroshot_val; VLM arm -> infer_<arm>_val; detector / U-Net ->
<stem>_val (e.g. det_A_seed0_val, unet_seed0_val). Test markers: test_<arm>.
Several DIRs (outputs of several pods, e.g. run_s2/test and a resumed run_s2/test_r2) are
searched; markers and checksum lists are read per folder; an arm done in more than one folder is
an error.
"""
import argparse
import hashlib
import os
import sys


def read_arms(path):
    rows = []
    for ln in open(path):
        if ln.strip() and not ln.startswith("#"):
            rows.append(ln.rstrip("\n").split("\t"))
    return rows


def markers(dirs):
    done = set()
    for d in dirs:
        p = os.path.join(d, "markers.txt")
        if os.path.isfile(p):
            done |= {ln.strip()[:-5] for ln in open(p) if ln.strip().endswith(".done")}
    return done


def sha_list(dirs):
    out = {}
    for d in dirs:
        p = os.path.join(d, "preds_test.sha256")
        if os.path.isfile(p):
            for ln in open(p):
                if ln.strip():
                    h, f = ln.split(None, 1)
                    out[os.path.join(d, f.strip().lstrip("*"))] = h
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def marker_of(row, split):
    arm, kind, _, stem = row[:4]
    if split == "test":
        return f"test_{arm}"
    if kind == "zeroshot":
        return "zeroshot_val"
    if kind == "vlm":
        return f"infer_{arm}_val"
    return f"{stem}_val"


def select(split, dirs, arms_path):
    """Markers and checksum lists are read per results folder. A folder holds an arm only if its
    markers.txt says the stage is done and, for test, its preds_test.sha256 lists the file with
    the file's actual checksum. Folders that have the file but fail one of these are rejected and
    reported with the reason (e.g. a fetch cut off on a first pod whose job was redone on a
    resumed pod). An arm held by more than one folder is an error."""
    per = [(d, markers([d]), sha_list([d]) if split == "test" else {}) for d in dirs]
    chosen, why = [], []
    for row in read_arms(arms_path):
        arm, stem = row[0], row[3]
        if split == "test" and row[5] not in ("yes", "optional"):
            continue
        fname = f"{arm}_test.jsonl" if split == "test" else f"{stem}_val.jsonl"
        mk = marker_of(row, split)
        good, rejected = [], []
        for d, done, shas in per:
            path = os.path.join(d, "preds", fname)
            if not os.path.isfile(path):
                continue
            if mk not in done:
                rejected.append(f"{d}: marker {mk}.done is absent (incomplete run?)")
            elif split == "test" and shas.get(path) is None:
                rejected.append(f"{d}: {fname} not listed in preds_test.sha256")
            elif split == "test" and shas[path] != sha256(path):
                rejected.append(f"{d}: checksum of {fname} differs from preds_test.sha256")
            else:
                good.append(path)
        for r in rejected:
            why.append(f"{arm}: rejected folder {r}")
        if len(good) > 1:
            raise SystemExit(f"{arm}: done in several result folders: "
                             f"{[os.path.dirname(os.path.dirname(g)) for g in good]}")
        if good:
            chosen.append((arm, good[0]))
        elif not rejected:
            why.append(f"{arm}: no {fname}")
    return chosen, why


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--arms", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "arms.tsv"))
    a = ap.parse_args()
    chosen, why = select(a.split, a.results, a.arms)
    for w in why:
        print("skip arm " + w, file=sys.stderr)
    for arm, p in chosen:
        print(f"{arm}={p}")


if __name__ == "__main__":
    main()
