"""Assert that two JSON files are equal (floats within --tol). Usage: compare_json.py A B [--tol]"""
import argparse
import json
import math
import sys


def diff(a, b, path="", out=None, tol=1e-12):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing on one side")
            else:
                diff(a[k], b[k], f"{path}/{k}", out, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, tol)
    elif isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))
                and math.isclose(a, b, rel_tol=tol, abs_tol=tol)):
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tol", type=float, default=1e-12)
    a = ap.parse_args()
    d = diff(json.load(open(a.a)), json.load(open(a.b)), tol=a.tol)
    for x in d[:50]:
        print("DIFF", x)
    print("EQUAL" if not d else f"{len(d)} differences")
    sys.exit(1 if d else 0)


if __name__ == "__main__":
    main()
