"""Post hoc: frame-to-frame jitter of the left-ventricle box in the clips of PRESPEC section 6 (test set).

Post hoc and a declared departure from PRESPEC.md section 6 ("Clip inference is display-only and used in no
metric."), logged in section 8; defined after the clips had been viewed and after the test results were known.

For each eligible clip of section 6 (28 four-chamber test views) and each model (VLM-A at 6 epochs, the
vision-tower run, the detector, the U-Net) and for the dataset's reference boxes, the boxes of the clip frames are
taken in end-diastole to end-systole order (from the .cfg indices, whatever the storage order). For each box edge
(left, top, right, bottom; x in mm with the clip's column spacing, y with its row spacing) the roughness is
sqrt(mean(d2^2) / 6), where d2 are the second differences of the edge position over consecutive frames: for
independent noise of SD s around a locally linear movement, d2 has variance 6 s^2, so the roughness estimates s.
It uses no reference box: each series is compared only with itself. Reported per clip: the bottom edge and the
mean over the four edges; summarized as the mean over clips, with paired contrasts against VLM-A (patient
bootstrap of the test analysis: fth.stats.Bootstrap over the 50 test patients in split-list order, 2,000
resamples, seed 0, percentile 95%; patients without an eligible clip contribute nothing). A clip in which a model
has no box in some frame is left out for that model and reported. The reference boxes of the intermediate frames
come from the dataset's sequence masks, whose provenance is undocumented.

Usage (from the repository root; it reads the test split, so the caller sets FTH_UNSEAL_TEST=1):
    FTH_UNSEAL_TEST=1 .venv/bin/python -I posthoc/clip_jitter/analyze.py [--results-dir data/reproduce/test/out] \
        [--out posthoc/clip_jitter/results]
Writes <out>/clip_jitter.json and <out>/clip_jitter_per_clip.csv. No model is run.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
from fth import figures as F  # noqa: E402
from fth import stats as S  # noqa: E402

MODELS = {"vlm_a_ep6": "clips_vlm_a_test.jsonl", "vlm_a_vt_ep6": "clips_vlm_a_vt_test.jsonl",
          "detector": "clips_detector_test.jsonl", "unet": "clips_unet_test.jsonl"}
EDGES = ("left", "top", "right", "bottom")
CONTRASTS = (("vlm_a_vt_ep6", "vlm_a_ep6", "bottom"), ("detector", "vlm_a_ep6", "bottom"),
             ("unet", "vlm_a_ep6", "bottom"), ("vlm_a_vt_ep6", "vlm_a_ep6", "four_edge_mean"))
NOTE = ("post hoc; a declared departure from PRESPEC.md section 6 (clip inference was to be display-only), logged in "
        "section 8; defined after the clips had been viewed and the test results were known; no reference box is used")


def roughness(pos):
    """sqrt(mean(d2^2) / 6) of a position series (frames x edges, or frames), along the frames."""
    x = np.asarray(pos, float)
    if x.shape[0] < 3:
        raise ValueError("a clip needs at least three frames")
    d2 = x[2:] - 2 * x[1:-1] + x[:-2]
    return np.sqrt(np.mean(d2 ** 2, axis=0) / 6.0)


def clip_series(stored_boxes, ed_idx, es_idx, mm_x, mm_y):
    """Edge positions in mm (frames x 4: left, top, right, bottom) in end-diastole to end-systole order from the
    boxes in stored order (pixels; None = no box). Returns (positions, missing stored indices)."""
    order = F.clip_order(ed_idx, es_idx)
    missing = [i for i in order if stored_boxes[i] is None]
    if missing:
        return None, missing
    sc = np.array([mm_x, mm_y, mm_x, mm_y])
    return np.array([stored_boxes[i] for i in order], float) * sc, []


def clip_values(pos):
    r = roughness(pos)
    return {"bottom": float(r[3]), "four_edge_mean": float(r.mean()), "edges": {e: float(v) for e, v in zip(EDGES, r)}}


def read_clip_rows(results_dir, name):
    rows = {}
    for ln in open(os.path.join(results_dir, "preds", MODELS[name])):
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("struct") == "lv" and r.get("cond") == F.CLIP_COND:
            rows.setdefault((r["pid"], r["view"]), {})[int(F._CLIP_PHASE.match(r["phase"]).group(1))] = r
    return rows


def summarize(B, pindex, per_clip, names):
    """Means over clips and paired contrasts on the patient bootstrap (B over the test patients)."""
    out = {"means": {}, "contrasts": []}
    for n in names:
        out["means"][n] = {}
        for q in ("bottom", "four_edge_mean"):
            items = [(pindex[pid], v[q]) for (pid, _), v in per_clip[n].items() if v is not None]
            pi = np.array([i for i, _ in items], int)
            x = np.array([v for _, v in items], float)
            st = B.stat(B.per_patient(pi, np.stack([x, np.ones(len(x))], 1)), S.f_mean)
            out["means"][n][q] = {**S.summarize(*st), "n_clips": int(len(x))}
    for a, b, q in CONTRASTS:
        keys = [k for k in per_clip[a] if per_clip[a][k] is not None and per_clip[b].get(k) is not None]
        pi = np.array([pindex[k[0]] for k in keys], int)
        d = np.array([per_clip[a][k][q] - per_clip[b][k][q] for k in keys], float)
        st = B.stat(B.per_patient(pi, np.stack([d, np.ones(len(d))], 1)), S.f_mean)
        r = S.summarize(*st)
        r["includes_0"] = bool(r["ci"][0] <= 0 <= r["ci"][1])
        out["contrasts"].append({"contrast": f"{a} - {b}", "quantity": q, **r, "n_clips": int(len(d)),
                                 "n_clips_first_above_second": int((d > 0).sum()),
                                 "n_clips_second_above_first": int((d < 0).sum())})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default="data/reproduce/test/out")
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default=os.path.join("posthoc", "clip_jitter", "results"))
    a = ap.parse_args(argv)
    if os.environ.get("FTH_UNSEAL_TEST") != "1":
        sys.exit("refusing: this analysis reads the test split; run it with FTH_UNSEAL_TEST=1 (reading only; no model is run)")
    AN, data, arms, an = F.load_test_analysis(a.results_dir, a.root)
    cands = [pid for pid, _ in F.gif_candidates(AN, an)]
    rows = {n: read_clip_rows(a.results_dir, n) for n in MODELS}
    names = ["reference"] + list(MODELS)
    per_clip = {n: {} for n in names}
    missing = {n: {} for n in MODELS}
    csv_rows, n_frames = [], []
    for pid in cands:
        c = F.clip_inputs(a.results_dir, data.root, pid, "4CH")   # frames in ED->ES order, reference boxes from the masks
        H, W = c["frames"][0].shape[:2]
        n_frames.append(len(c["order"]))
        pos = np.array(c["ref"], float) * np.array([c["mm_x"], c["mm_y"], c["mm_x"], c["mm_y"]])
        per_clip["reference"][(pid, "4CH")] = clip_values(pos)
        T_ = max(c["order"]) + 1
        for n in MODELS:
            stored = [None] * T_
            for i in c["order"]:
                r = rows[n].get((pid, "4CH"), {}).get(i)
                b = r.get("box_norm") if r and r.get("status") == "box" else None
                stored[i] = None if b is None else [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
            ed, es = c["order"][0], c["order"][-1]
            p, miss = clip_series(stored, ed, es, c["mm_x"], c["mm_y"])
            per_clip[n][(pid, "4CH")] = None if p is None else clip_values(p)
            if miss:
                missing[n][pid] = miss
        for n in names:
            v = per_clip[n][(pid, "4CH")]
            csv_rows.append({"patient": pid, "view": "4CH", "model": n, "n_frames": len(c["order"]),
                             "bottom_edge_mm": "" if v is None else repr(v["bottom"]),
                             "four_edge_mean_mm": "" if v is None else repr(v["four_edge_mean"])})
    summ = summarize(data.boot, data.boot.pindex, per_clip, names)
    res = {"post_hoc": True, "note": NOTE, "struct": "lv", "view": "4CH",
           "definition": "per clip and box edge: sqrt(mean(d2^2) / 6) in mm, d2 = second differences of the edge "
                         "position over the frames in end-diastole to end-systole order; bottom edge and mean over "
                         "the four edges",
           "n_clips": len(cands), "clips": cands,
           "frames_per_clip": {"min": int(min(n_frames)), "median": float(np.median(n_frames)), "max": int(max(n_frames))},
           "clips_with_a_missing_box": {n: {"n": len(m), "patients": m} for n, m in missing.items()},
           **summ,
           "bootstrap": "fth.stats.Bootstrap over the 50 test patients in split-list order (2,000 resamples, seed 0, "
                        "percentile 95%); per-patient sums of the clip values; patients without a clip contribute "
                        "nothing; contrasts first minus second on the same clips and resamples"}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "clip_jitter.json"), "w"), indent=1)
    with open(os.path.join(a.out, "clip_jitter_per_clip.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["patient", "view", "model", "n_frames", "bottom_edge_mm", "four_edge_mean_mm"])
        w.writeheader()
        w.writerows(csv_rows)
    for n in names:
        m = res["means"][n]
        print("%-13s bottom %.3f [%.3f, %.3f]  four-edge mean %.3f  (n=%d)" % (n, m["bottom"]["est"], *m["bottom"]["ci"],
              m["four_edge_mean"]["est"], m["bottom"]["n_clips"]))
    for c in res["contrasts"]:
        print("%-28s %-15s %.3f [%.3f, %.3f]  first above second in %d of %d" % (c["contrast"], c["quantity"], c["est"], *c["ci"],
              c["n_clips_first_above_second"], c["n_clips"]))
    print("clips with a missing box:", {n: v["n"] for n, v in res["clips_with_a_missing_box"].items()}, "->", a.out)
    return res


if __name__ == "__main__":
    main()
