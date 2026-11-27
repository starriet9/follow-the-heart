"""Download CAMUS from its public Girder API (no login).

CAMUS: Leclerc et al., "Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D
Echocardiography", IEEE TMI 38(9), 2019. License: CC BY-NC-SA 4.0 (non-commercial research).
The data are not redistributed with this repository; this script fetches them from the source.

By default only training + validation patients are fetched (per patient: Info_2CH/4CH.cfg, ED/ES
images and masks, half-sequences and their masks). Test patients and the test list are fetched
only with --include-test.

Usage (from the repository root):
    .venv/bin/python -I scripts/download_camus.py [--out data/camus] [--threads 16]
        [--include-test [--patient-splits test]]
Writes <out>/database_split/*, <out>/database_nifti/<pid>/* and <out>/_manifest.json
(sha256 and size per file). Existing files with the expected size are not fetched again.
"""
import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

API = "https://humanheart-project.creatis.insa-lyon.fr/database/api/v1"
COLLECTION = "6373703d73e9f0047faa1bc8"
SPLIT_FILES = {"train": "subgroup_training.txt", "val": "subgroup_validation.txt",
               "test": "subgroup_testing.txt"}


def get(url, tries=6, timeout=120):
    last = None
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (401, 403, 404):
                break
            time.sleep(1 + 2 * t)
        except Exception as e:  # noqa: BLE001 - network errors: retry
            last = e
            time.sleep(1 + 2 * t)
    raise RuntimeError(f"failed {url}: {last!r}")


def get_json(path):
    return json.loads(get(API + path))


def wanted_names(pid):
    names = {"Info_2CH.cfg", "Info_4CH.cfg"}
    for v in ("2CH", "4CH"):
        for stem in ("ED", "ES", "half_sequence"):
            for g in ("", "_gt"):
                names.add(f"{pid}_{v}_{stem}{g}.nii.gz")
    return names


def main():
    ap = argparse.ArgumentParser(description="Download CAMUS (train+val by default) from the "
                                             "public Girder API.")
    ap.add_argument("--out", default="data/camus", help="output root (default: data/camus)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--patient-splits", default=None,
                    help="comma list of splits whose patients are fetched (default: all fetched "
                         "lists), e.g. 'test' with --include-test for the single test run")
    ap.add_argument("--include-test", action="store_true",
                    help="also fetch the test list and test patients (sealed split; only for "
                         "the single pre-specified test run)")
    a = ap.parse_args()
    if os.path.islink(a.out.rstrip(os.sep)):
        raise SystemExit(f"{a.out} is a symlink (probably to an existing copy); refusing to write "
                         "through it. Pass a real directory with --out.")
    t0 = time.time()
    splits = ("train", "val", "test") if a.include_test else ("train", "val")
    tops = {f["name"]: f["_id"] for f in
            get_json(f"/folder?parentType=collection&parentId={COLLECTION}&limit=0")}
    os.makedirs(os.path.join(a.out, "database_split"), exist_ok=True)
    keep_lists = {SPLIT_FILES[k] for k in splits}
    for it in get_json(f"/item?folderId={tops['database_split']}&limit=0"):
        if it["name"] in SPLIT_FILES.values() and it["name"] not in keep_lists:
            continue
        with open(os.path.join(a.out, "database_split", it["name"]), "wb") as f:
            f.write(get(f"{API}/item/{it['_id']}/download"))
    psplits = splits if not a.patient_splits else tuple(a.patient_splits.split(","))
    if not set(psplits) <= set(splits):
        raise SystemExit("--patient-splits must be among the fetched lists (test needs "
                         "--include-test)")
    want = set()
    for k in psplits:
        with open(os.path.join(a.out, "database_split", SPLIT_FILES[k])) as f:
            want |= {ln.strip() for ln in f if ln.strip()}
    pfolders = {f["name"]: f["_id"] for f in
                get_json(f"/folder?parentType=folder&parentId={tops['database_nifti']}&limit=0")}
    missing = sorted(want - set(pfolders))
    if missing:
        raise SystemExit(f"patients missing on server: {missing[:5]}")

    def list_patient(pid):
        names = wanted_names(pid)
        return [(it["_id"], it["size"], os.path.join(a.out, "database_nifti", pid, it["name"]))
                for it in get_json(f"/item?folderId={pfolders[pid]}&limit=0")
                if it["name"] in names]

    with ThreadPoolExecutor(a.threads) as ex:
        files = [x for L in ex.map(list_patient, sorted(want)) for x in L]
    print(f"listed {len(files)} files for {len(want)} patients in {time.time() - t0:.0f}s",
          flush=True)

    def dl(job):
        iid, size, path = job
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path) == size:
            with open(path, "rb") as f:
                data = f.read()
        else:
            data = get(f"{API}/item/{iid}/download")
            if len(data) != size:
                data = get(f"{API}/item/{iid}/download")
            if len(data) != size:
                raise RuntimeError(f"size mismatch {path}")
            with open(path, "wb") as f:
                f.write(data)
        return os.path.relpath(path, a.out), hashlib.sha256(data).hexdigest(), size

    done = []
    with ThreadPoolExecutor(a.threads) as ex:
        for i, r in enumerate(ex.map(dl, files)):
            done.append(r)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    per_pid = {}
    for rel, _, _ in done:
        pid = rel.split(os.sep)[1]
        per_pid[pid] = per_pid.get(pid, 0) + 1
    n_expected = len(wanted_names("x"))
    bad = {p: c for p, c in per_pid.items() if c != n_expected}
    with open(os.path.join(a.out, "_manifest.json"), "w") as f:
        json.dump({"files": {r: {"sha256": h, "size": s} for r, h, s in done},
                   "n_files": len(done), "patients": len(per_pid), "splits": list(splits),
                   "patients_with_wrong_count": bad}, f)
    print(f"downloaded {len(done)} files, {sum(s for _, _, s in done) / 1e6:.1f} MB in "
          f"{time.time() - t0:.0f}s; patients {len(per_pid)}; wrong counts {len(bad)}")


if __name__ == "__main__":
    main()
