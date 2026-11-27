"""Check that a fetched session-2 output folder holds every test prediction it should: for each
finished test stage (test_*.done in markers.txt) its prediction file(s) exist, are listed in
preds_test.sha256 with a matching checksum, and are covered by SHA256SUMS. Exit 1 listing every
problem. A session that ended before any test stage (for example at the pre-flight check) passes
when its marker list is present; a finished or failed pre-flight check must have written
preflight.json (covered by SHA256SUMS). Used by fetch_results.sh / finish.sh before a session-2
pod may be deleted.

Usage: python -I scripts/pipeline/check_test_outputs.py OUT_DIR
"""
import hashlib
import os
import sys

NO_PREDS = {"test_data", "test_prep", "test_clips_prep"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def listing(path):
    out = {}
    if os.path.isfile(path):
        for ln in open(path):
            if ln.strip():
                h, f = ln.split(None, 1)
                out[os.path.normpath(f.strip().lstrip("*"))] = h
    return out


def expected_files(marker, out_dir):
    """Prediction files (relative to OUT_DIR) a finished test stage must have produced."""
    job = marker[len("test_"):]
    if job.startswith("clips_"):
        return [f"preds/clips_{job[len('clips_'):]}_test.jsonl"]
    if job == "zeroshot_warp":
        pd = os.path.join(out_dir, "preds")
        files = [f"preds/{f}" for f in sorted(os.listdir(pd))
                 if f.startswith("zeroshot_warp_") and f.endswith("_test.jsonl")] \
            if os.path.isdir(pd) else []
        return files + ["zeroshot_warp_decision_test.json"]
    return [f"preds/{job}_test.jsonl"]


def problems(out_dir):
    probs = []
    mk = os.path.join(out_dir, "markers.txt")
    if not os.path.isfile(mk):
        return ["markers.txt missing"]
    done = [ln.strip()[:-5] for ln in open(mk) if ln.strip().endswith(".done")]
    preds_sha = listing(os.path.join(out_dir, "preds_test.sha256"))
    all_sha = listing(os.path.join(out_dir, "SHA256SUMS"))
    all_sha = {os.path.normpath(k): v for k, v in all_sha.items()}
    for m in sorted(done):
        if not m.startswith("test_") or m in NO_PREDS:
            continue
        for rel in expected_files(m, out_dir):
            p = os.path.join(out_dir, rel)
            if not os.path.isfile(p):
                probs.append(f"{m}: {rel} missing")
                continue
            h = sha256(p)
            if rel.startswith("preds/") and preds_sha.get(os.path.normpath(rel)) != h:
                probs.append(f"{m}: {rel} not in preds_test.sha256 or checksum differs")
            if all_sha.get(os.path.normpath(rel)) != h:
                probs.append(f"{m}: {rel} not covered by SHA256SUMS or checksum differs")
    ended = [ln.strip() for ln in open(mk) if ln.strip() in ("preflight.done", "preflight.failed")]
    if ended:
        p = os.path.join(out_dir, "preflight.json")
        if not os.path.isfile(p):
            probs.append(f"{ended[0]}: preflight.json missing")
        elif all_sha.get("preflight.json") != sha256(p):
            probs.append(f"{ended[0]}: preflight.json not covered by SHA256SUMS or checksum differs")
    return probs


def main():
    out_dir = sys.argv[1]
    probs = problems(out_dir)
    if probs:
        print("TEST OUTPUTS INCOMPLETE:\n  " + "\n  ".join(probs))
        sys.exit(1)
    done = [ln.strip() for ln in open(os.path.join(out_dir, "markers.txt"))]
    n_test = sum(1 for m in done if m.startswith("test_") and m.endswith(".done"))
    print(f"test outputs complete in {out_dir} ({n_test} finished test stages"
          + ("; the session ended before any test stage" if not n_test else "") + ")")


if __name__ == "__main__":
    main()
