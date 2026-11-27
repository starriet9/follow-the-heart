"""Hard check that the arms PRESPEC never drops have their weights listed (and, with --weights,
present with matching sha256). Required: vlm_a_ep3, vlm_a_ep6, detector (seed 0), unet (seed 0);
zero-shot and the prior need no trained weights. A VLM arm needs both adapter_config.json and
adapter_model.safetensors. The session-1 validation predictions of these four arms, the reference
of the pre-flight check (PRESPEC section 3), are required as well:
preflight_ref/<validation stem>_val.jsonl under the weights root.

Usage: python -I scripts/pipeline/check_required_arms.py --manifest weights.sha256
           [--weights DIR] [--arms scripts/pipeline/arms.tsv]
Exit 1 with the list of problems if anything is missing or differs.
"""
import argparse
import hashlib
import os
import sys

REQUIRED = ("vlm_a_ep3", "vlm_a_ep6", "detector", "unet")
PREFLIGHT_DIR = "preflight_ref"


def arm_files(arms_path):
    out = {}
    for ln in open(arms_path):
        if ln.strip() and not ln.startswith("#"):
            r = ln.rstrip("\n").split("\t")
            w = r[2]
            out[f"preflight:{r[0]}"] = [f"{PREFLIGHT_DIR}/{r[3]}_val.jsonl"]
            if r[1] == "vlm":
                out[r[0]] = [f"{w}/adapter_config.json", f"{w}/adapter_model.safetensors"]
            elif w != "-":
                out[r[0]] = [w]
    return out


def read_manifest(path):
    m = {}
    for ln in open(path):
        if ln.strip():
            h, f = ln.split(None, 1)
            m[f.strip().lstrip("*")] = h
    return m


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def problems(manifest, files, weights=None, required=REQUIRED):
    probs = []
    for arm in list(required) + [f"preflight:{x}" for x in required]:
        for f in files[arm]:
            if f not in manifest:
                probs.append(f"{arm}: {f} not listed in the manifest")
            elif weights is not None:
                p = os.path.join(weights, f)
                if not os.path.isfile(p):
                    probs.append(f"{arm}: {f} missing under {weights}")
                elif sha256(p) != manifest[f]:
                    probs.append(f"{arm}: {f} sha256 differs from the manifest")
    return probs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--arms", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "arms.tsv"))
    a = ap.parse_args()
    if not os.path.isfile(a.manifest):
        raise SystemExit(f"manifest {a.manifest} not found")
    probs = problems(read_manifest(a.manifest), arm_files(a.arms), a.weights)
    if probs:
        print("REQUIRED ARMS INCOMPLETE:\n  " + "\n  ".join(probs))
        sys.exit(1)
    print(f"required arms and pre-flight references complete: {', '.join(REQUIRED)}"
          + (f" (verified under {a.weights})" if a.weights else ""))


if __name__ == "__main__":
    main()
