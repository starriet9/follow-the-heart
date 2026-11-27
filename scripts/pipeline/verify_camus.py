"""Check a downloaded CAMUS tree: exactly the expected patients (train+val, val only, or test only).

Usage: python -I scripts/pipeline/verify_camus.py [--root data/camus] [--out run/out/camus_sha256.txt]
Patient folders must equal the union of the training and validation lists (read through
fth.io.load_split, which never reads the test list). The test list file must be absent (the
download script does not fetch it). Writes '<sha256>  <path relative to root>' for every file.
"""
import argparse
import hashlib
import os
import sys

from fth.io import load_split


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def required(pid):
    """Files every patient folder must hold (cfg, ED/ES images and masks of both views)."""
    names = {"Info_2CH.cfg", "Info_4CH.cfg"}
    for v in ("2CH", "4CH"):
        for ph in ("ED", "ES"):
            names |= {f"{pid}_{v}_{ph}.nii.gz", f"{pid}_{v}_{ph}_gt.nii.gz"}
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="data/camus")
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", default="trainval", choices=["trainval", "val", "test"],
                    help="trainval: the session-1 download; val: the validation patients of "
                         "the session-2 pre-flight check; test: the session-2 download "
                         "(test patients only; needs FTH_UNSEAL_TEST=1)")
    a = ap.parse_args()
    test = a.split == "test"
    sp = load_split(a.root, include_test=test)
    want = set(sp["test"]) if test else (set(sp["val"]) if a.split == "val"
                                         else set(sp["train"]) | set(sp["val"]))
    have = set(os.listdir(os.path.join(a.root, "database_nifti")))
    errs = []
    if have - want:
        errs.append(f"{len(have - want)} patient folders outside the expected split")
    if want - have:
        errs.append(f"{len(want - have)} expected patients missing")
    if not test and os.path.exists(os.path.join(a.root, "database_split",
                                                "subgroup_testing.txt")):
        errs.append("the test list file is present (not expected from a train/val download)")
    incomplete = []
    for pid in sorted(want & have):
        names = set(os.listdir(os.path.join(a.root, "database_nifti", pid)))
        if not required(pid) <= names:
            incomplete.append(pid)
    if incomplete:
        errs.append(f"{len(incomplete)} patients lack required files, e.g. {incomplete[:3]}")
    lines = []
    for dp, _, fs in os.walk(a.root):
        for f in fs:
            p = os.path.join(dp, f)
            lines.append(f"{sha256(p)}  {os.path.relpath(p, a.root)}")
    lines.sort(key=lambda x: x.split("  ", 1)[1])
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"patients {len(have)} ({a.split} expected {len(want)}), "
          f"files {len(lines)}")
    for e in errs:
        print("ERROR", e)
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
