"""Gate W0: are the geometric mid-wall segment boxes usable reference boxes? (train + val)

Usage (from the repository root):
    .venv/bin/python -I scripts/check_w0.py [--root data/camus]
        [--index data/derived/index_trainval.json] [--out results/w0_gate.json]
        [--overlays checks/walls]

Criteria fixed in advance (1,800 train+val frames):
  (a) both wall segments exist (>= 50 px) in >= 98% of frames;
  (b) the center of the reference wall box lies on the myocardial mask (label 2) for >= 95% of
      the wall boxes;
  (c) human review of the overlays (not decided by this script).
Information only: per view x side existence, center-on-mask rate, mean and 5th percentile of
the fraction of the reference box area on the mask, median box size in VLM-size pixels,
base-midpoint fallback and multi-component counts, the fraction of the reference box area
outside the ultrasound sector, and the center-on-mask rate of an alternative 'whole half-wall'
box (t >= 1/3, basal + mid). Aggregates only.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fth.boxes import box_center, center_in_mask_and_fraction, tight_box
from fth.io import DEFAULT_ROOT, load_frame, load_split
from fth.sector import frac_box_outside, sector_mask
from fth.sizing import box_to_vlm
from fth.walls import SIDE_TO_STRUCT, SIDES, wall_segments

ROOT = DEFAULT_ROOT
GATE_A, GATE_B = 0.98, 0.95


def score(r):
    img, m = load_frame(ROOT, r["pid"], r["view"], r["phase"])
    myo = m == 2
    sector = sector_mask(img)
    out = {"pid": r["pid"], "view": r["view"], "phase": r["phase"], "split": r["split"]}
    for sd in SIDES:
        b = r["box_px"][sd]
        cin, frac = center_in_mask_and_fraction(b, myo) if b is not None else (0.0, 0.0)
        hb = r["half_wall_box_px"][sd]
        hcin = center_in_mask_and_fraction(hb, myo)[0] if hb is not None else 0.0
        vb = box_to_vlm(b, r["W"], r["H"]) if b is not None else None
        out[sd] = {"exists": r["wall"][sd]["exists"], "cin": cin, "frac": frac,
                   "half_cin": hcin, "half_exists": hb is not None,
                   "vlm_wh": None if vb is None else [vb[2] - vb[0], vb[3] - vb[1]],
                   "multi": r["wall"][sd]["multi_component"], "n_px": r["wall"][sd]["n_px"],
                   "out_sector": frac_box_outside(b, sector)}
    out["fallback"] = r["wall"]["base_fallback"]
    out["base_k"] = r["wall"]["base_k"]
    return out


def _init(root):
    global ROOT
    ROOT = root


def summarize(rows, sd):
    ex = np.array([x[sd]["exists"] for x in rows])
    have = [x for x in rows if x[sd]["exists"]]
    fr = np.array([x[sd]["frac"] for x in have])
    wh = np.array([x[sd]["vlm_wh"] for x in have])
    return {"n_frames": len(rows), "existence_rate": float(ex.mean()),
            "center_on_mask_rate": float(np.mean([x[sd]["cin"] for x in have])),
            "frac_box_on_mask_mean": float(fr.mean()),
            "frac_box_on_mask_p05": float(np.percentile(fr, 5)),
            "median_box_w_vlm_px": float(np.median(wh[:, 0])),
            "median_box_h_vlm_px": float(np.median(wh[:, 1])),
            "n_multi_component_fixed": int(sum(x[sd]["multi"] for x in rows)),
            "median_segment_px": float(np.median([x[sd]["n_px"] for x in rows])),
            "min_segment_px": int(min(x[sd]["n_px"] for x in rows)),
            "frac_box_outside_sector_mean": float(np.mean([x[sd]["out_sector"] for x in have])),
            "frac_box_outside_sector_p95": float(np.percentile([x[sd]["out_sector"]
                                                                for x in have], 95)),
            "rate_box_outside_sector_gt_10pct": float(np.mean([x[sd]["out_sector"] > 0.10
                                                               for x in have])),
            "half_wall_center_on_mask_rate": float(np.mean([x[sd]["half_cin"] for x in rows
                                                            if x[sd]["half_exists"]]))}


def overlay(root, rec, path, title_extra=""):
    from fth.viz import CAMUS_CREDIT, COLORS, draw_box, setup
    plt = setup()
    img, m = load_frame(root, rec["pid"], rec["view"], rec["phase"])
    ws = wall_segments(m, return_masks=True)
    names = SIDE_TO_STRUCT[rec["view"]]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.2))
    for a_ in ax:
        a_.imshow(img, cmap="gray", vmin=0, vmax=255)
        a_.axis("off")
    a_ = ax[1]
    a_.contour(m == 2, levels=[0.5], colors=COLORS["myo"], linewidths=0.8)
    tint = np.zeros(m.shape + (4,))
    rgb = {"wall_l": (1.0, 0.6, 0.0), "wall_r": (1.0, 0.0, 1.0)}
    for sd in SIDES:
        tint[ws["masks"][sd]] = rgb[sd] + (0.45,)
    a_.imshow(tint)
    A, B = ws["A"], ws["B"]
    a_.plot([A[0], B[0]], [A[1], B[1]], "y--", lw=1)
    a_.plot(*A, "y^", ms=6)
    a_.plot(*B, "yo", ms=6)
    myo = m == 2
    for sd in SIDES:
        b = ws[sd]["box"]
        if b is None:
            continue
        cin, frac = center_in_mask_and_fraction(b, myo)
        draw_box(a_, b, COLORS[sd], f"{names[sd]}  on-mask {frac:.2f}")
        c = box_center(b)
        a_.plot(c[0], c[1], "x", color="cyan" if cin else "red", ms=9, mew=2)
    lvb = tight_box(m == 1)
    ax[0].set_title(f"{rec['pid']}  {rec['view']}  {rec['phase']}  (clean)", fontsize=11)
    a_.set_title(f"{rec['pid']}  {rec['view']}  {rec['phase']}  mid-wall segments "
                 f"{title_extra}", fontsize=11)
    del lvb
    fig.suptitle("green: myocardium contour; dashed: apex A (triangle) -> base midpoint B "
                 "(dot); tinted: kept segment pixels; x: box center (cyan = on mask, red = off)"
                 f"\n{CAMUS_CREDIT}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--index", default="data/derived/index_trainval.json")
    ap.add_argument("--out", default="results/w0_gate.json")
    ap.add_argument("--overlays", default="checks/walls")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    a = ap.parse_args()
    index = json.load(open(a.index))
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.root,)) as ex:
        rows = list(ex.map(score, index, chunksize=8))
    n = len(rows)
    both = sum(x["wall_l"]["exists"] and x["wall_r"]["exists"] for x in rows)
    cins = [x[sd]["cin"] for x in rows for sd in SIDES if x[sd]["exists"]]
    crit_a = both / n
    crit_b = float(np.mean(cins))
    per = {}
    for v in ("2CH", "4CH"):
        for sd in SIDES:
            per[f"{v}/{sd}({SIDE_TO_STRUCT[v][sd]})"] = summarize(
                [x for x in rows if x["view"] == v], sd)
    out = {
        "n_frames": n, "frames": "train+val, ED+ES, 2CH+4CH",
        "criterion_a": {"rule": "both segments exist (>=50 px) in >= 98% of frames",
                        "value": crit_a, "n_both": both, "pass": crit_a >= GATE_A},
        "criterion_b": {"rule": "reference wall box center on myocardial mask for >= 95% of "
                                "wall boxes", "value": crit_b, "n_boxes": len(cins),
                        "n_center_on_mask": int(sum(cins)), "pass": crit_b >= GATE_B},
        "criterion_c": {"rule": "human review of overlays", "pass": None},
        "per_view_side": per,
        "base_midpoint": {"n_fallback": int(sum(x["fallback"] is not None for x in rows)),
                          "fallback_types": sorted({str(x["fallback"]) for x in rows}),
                          "k_used_counts": {str(k): int(sum(x["base_k"] == k for x in rows))
                                            for k in sorted({x["base_k"] for x in rows},
                                                            key=str)}},
        "n_multi_component_fixed_total": int(sum(x[sd]["multi"] for x in rows for sd in SIDES)),
        "multi_component_cases": [f"{x['pid']} {x['view']} {x['phase']} {sd}"
                                  for x in rows for sd in SIDES if x[sd]["multi"]],
        "side_to_struct": SIDE_TO_STRUCT,
    }
    out["auto_criteria_pass"] = bool(out["criterion_a"]["pass"] and out["criterion_b"]["pass"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    print(f"W0 (a) {'PASS' if out['criterion_a']['pass'] else 'FAIL'} {crit_a:.4f}; "
          f"(b) {'PASS' if out['criterion_b']['pass'] else 'FAIL'} {crit_b:.4f}; "
          "(c) human review pending")
    if a.overlays:
        # 20 overlays: first 20 validation patients in list order, alternating view and phase
        os.makedirs(a.overlays, exist_ok=True)
        rec_of = {(r["pid"], r["view"], r["phase"]): r for r in index}
        for i, pid in enumerate(load_split(a.root)["val"][:20]):
            v = "2CH" if i % 2 == 0 else "4CH"
            ph = "ED" if (i // 2) % 2 == 0 else "ES"
            overlay(a.root, rec_of[(pid, v, ph)],
                    os.path.join(a.overlays, f"wall_{i + 1:02d}_{pid}_{v}_{ph}.png"))
        wdir = os.path.join(a.overlays, "worst")
        os.makedirs(wdir, exist_ok=True)
        boxes = sorted(((x[sd]["frac"], x["pid"], x["view"], x["phase"], sd) for x in rows
                        for sd in SIDES if x[sd]["exists"]))[:5]
        for j, (fr, pid, v, ph, sd) in enumerate(boxes):
            overlay(a.root, rec_of[(pid, v, ph)],
                    os.path.join(wdir, f"worst_{j + 1}_{pid}_{v}_{ph}_{sd}.png"),
                    title_extra=f"[worst {j + 1}: {sd} on-mask {fr:.2f}]")
            print("worst", j + 1, pid, v, ph, sd, round(fr, 3))


if __name__ == "__main__":
    main()
