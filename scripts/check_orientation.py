"""Orientation and direction checks on train + val.

Usage (from the repository root):
    .venv/bin/python -I scripts/check_orientation.py [--root data/camus]
        [--out results/orientation_check.json] [--sheets checks/orientation]

1. A4C septum side. For every A4C ED frame, the two mid-wall segments are built (fth.walls).
   Just outside each segment (10-40 px beyond its epicardial edge along the outward normal of
   the LV long axis, unlabeled pixels inside the ultrasound sector only), the image intensity
   is sampled. The right-ventricular cavity (dark blood) lies next to the septum; outside the
   lateral wall there is pericardium/lung or the sector edge. Second, independent cue: the
   horizontal position of the LV centroid relative to the sector's horizontal center (the RV
   occupies the other half of the sector).
2. Half-sequence direction: for every train/val sequence, the cfg ED/ES order and the
   LV-cavity area at the cfg ED vs ES index (ED must be larger).
3. Contact sheets (CAMUS frames, not redistributed): 10 A4C ED and 6 A2C ED frames of validation
   patients chosen by list order.
Only aggregates are written to the JSON.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fth.io import DEFAULT_ROOT, load_frame, load_half_sequence, load_split
from fth.sector import sector_mask
from fth.walls import SIDE_TO_STRUCT, SIDES, axis_coords, wall_segments

ROOT = DEFAULT_ROOT
BAND = (10, 40)
N_TBINS = 8


def side_bands(img, msk, ws):
    """Return {side: (band_px_in_image, band_px_in_sector, median_intensity_in_sector)}."""
    A, B = np.array(ws["A"]), np.array(ws["B"])
    t, s = axis_coords(msk.shape, A, B)
    sector = sector_mask(img)
    out = {}
    edges = np.linspace(1 / 3, 2 / 3, N_TBINS + 1)
    for sd, sign in (("wall_l", 1.0), ("wall_r", -1.0)):
        seg = ws["masks"][sd]
        band = np.zeros_like(seg)
        so = s * sign  # outward = increasing so
        for lo, hi in zip(edges[:-1], edges[1:]):
            inbin = (t >= lo) & (t < hi)
            segbin = seg & inbin
            if not segbin.any():
                continue
            epi = so[segbin].max()
            band |= inbin & (so >= epi + BAND[0]) & (so <= epi + BAND[1])
        band &= msk == 0
        ins = band & sector
        med = float(np.median(img[ins])) if ins.any() else float("nan")
        out[sd] = (int(band.sum()), int(ins.sum()), med)
    return out, sector


def one_a4c(pid):
    img, m = load_frame(ROOT, pid, "4CH", "ED")
    ws = wall_segments(m, return_masks=True)
    bands, sector = side_bands(img, m, ws)
    xs = np.nonzero(sector)[1]
    sec_cx = (xs.min() + xs.max() + 1) / 2.0
    lv_cx = float(np.nonzero(m == 1)[1].mean() + 0.5)
    return {"pid": pid, "bands": bands, "lv_cx": lv_cx, "sector_cx": float(sec_cx),
            "W": int(m.shape[1])}


def one_seq(job):
    pid, view = job
    hs = load_half_sequence(ROOT, pid, view, want_img=False)
    area = (hs["masks"] == 1).reshape(hs["n_frames"], -1).sum(1)
    _, med = load_frame(ROOT, pid, view, "ED", want_img=False)
    _, mes = load_frame(ROOT, pid, view, "ES", want_img=False)

    def dice(a, b):
        return float(2 * (a & b).sum() / max(1, a.sum() + b.sum()))
    ed_m, es_m = hs["masks"][hs["ed_idx"]] == 1, hs["masks"][hs["es_idx"]] == 1
    return {"pid": pid, "view": view, "ed_first": hs["ed_first"], "T": hs["n_frames"],
            "T_cfg": int(hs["cfg"]["NbFrame"]),
            "area_ed": int(area[hs["ed_idx"]]), "area_es": int(area[hs["es_idx"]]),
            "ed_is_max": bool(area[hs["ed_idx"]] == area.max()),
            "es_is_min": bool(area[hs["es_idx"]] == area.min()),
            "endpoints": sorted([hs["ed_idx"], hs["es_idx"]]) == [0, hs["n_frames"] - 1],
            "dice_edidx_vs_EDgt": dice(ed_m, med == 1), "dice_edidx_vs_ESgt": dice(ed_m, mes == 1),
            "dice_esidx_vs_ESgt": dice(es_m, mes == 1), "dice_esidx_vs_EDgt": dice(es_m, med == 1)}


def _init(root):
    global ROOT
    ROOT = root


def contact_sheets(root, pids, view, outdir, per_sheet=2):
    from fth.viz import CAMUS_CREDIT, COLORS, draw_box, setup
    from fth.boxes import tight_box
    plt = setup()
    os.makedirs(outdir, exist_ok=True)
    names = SIDE_TO_STRUCT[view]
    files = []
    for k in range(0, len(pids), per_sheet):
        chunk = pids[k:k + per_sheet]
        fig, axes = plt.subplots(len(chunk), 2, figsize=(16, 5.9 * len(chunk)), squeeze=False)
        for row, pid in zip(axes, chunk):
            img, m = load_frame(root, pid, view, "ED")
            ws = wall_segments(m)
            for ax in row:
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                ax.axis("off")
            ax = row[1]
            draw_box(ax, tight_box(m == 1), COLORS["lv"], "LV")
            draw_box(ax, tight_box(m == 3), COLORS["la"], "LA")
            for sd in SIDES:
                draw_box(ax, ws[sd]["box"], COLORS[sd], f"{names[sd]} ({sd})")
            A, B = ws["A"], ws["B"]
            ax.plot([A[0], B[0]], [A[1], B[1]], "y--", lw=1)
            row[0].set_title(f"{pid}  {view}  ED  (clean)", fontsize=11)
            row[1].set_title(f"{pid}  {view}  ED  (reference boxes; image-left / image-right "
                             "as drawn)", fontsize=11)
        fig.suptitle(f"Orientation check {view}. {CAMUS_CREDIT}", fontsize=10)
        fig.tight_layout()
        fn = os.path.join(outdir, f"orientation_{view}_{k // per_sheet + 1:02d}.png")
        fig.savefig(fn, dpi=100)
        plt.close(fig)
        files.append(fn)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default="results/orientation_check.json")
    ap.add_argument("--sheets", default="checks/orientation")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    a = ap.parse_args()
    sp = load_split(a.root)
    pids = sp["train"] + sp["val"]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.root,)) as ex:
        a4c = list(ex.map(one_a4c, pids, chunksize=4))
        seqs = list(ex.map(one_seq, [(p, v) for p in pids for v in ("2CH", "4CH")], chunksize=4))

    # --- septum side
    def med(r, sd):
        return r["bands"][sd][2]

    def insec(r, sd):
        n, ni, _ = r["bands"][sd]
        return ni / n if n else 0.0
    both = [r for r in a4c if not np.isnan(med(r, "wall_l")) and not np.isnan(med(r, "wall_r"))]
    left_darker = sum(med(r, "wall_l") < med(r, "wall_r") for r in both)
    right_darker = sum(med(r, "wall_r") < med(r, "wall_l") for r in both)
    # sector-edge rule: a side whose band lies mostly outside the sector is not RV-adjacent
    rv_vote = {"wall_l": 0, "wall_r": 0, "undecided": 0}
    for r in a4c:
        fl, fr = insec(r, "wall_l"), insec(r, "wall_r")
        if fl < 0.25 <= fr:
            rv_vote["wall_r"] += 1
        elif fr < 0.25 <= fl:
            rv_vote["wall_l"] += 1
        elif fl >= 0.25 and fr >= 0.25:
            rv_vote["wall_l" if med(r, "wall_l") < med(r, "wall_r") else "wall_r"] += 1
        else:
            rv_vote["undecided"] += 1
    lv_right = sum(r["lv_cx"] > r["sector_cx"] for r in a4c)
    n = len(a4c)
    septum = {
        "n_frames": n, "frames": "train+val A4C ED",
        "band_px_beyond_epicardium": list(BAND),
        "median_intensity_outside_wall": {
            sd: {"mean_over_frames": float(np.nanmean([med(r, sd) for r in a4c])),
                 "median_over_frames": float(np.nanmedian([med(r, sd) for r in a4c]))}
            for sd in SIDES},
        "mean_fraction_of_band_inside_sector": {sd: float(np.mean([insec(r, sd) for r in a4c]))
                                                for sd in SIDES},
        "n_frames_both_bands_in_sector": len(both),
        "fraction_left_band_darker": left_darker / len(both),
        "fraction_right_band_darker": right_darker / len(both),
        "rv_adjacent_vote_with_sector_edge_rule": {k: v / n for k, v in rv_vote.items()},
        "fraction_lv_centroid_right_of_sector_center": lv_right / n,
        "conclusion_side_to_struct_4CH": SIDE_TO_STRUCT["4CH"],
    }
    # --- half-sequence direction
    es_first = [s for s in seqs if not s["ed_first"]]
    viol = [{"pid": s["pid"], "view": s["view"], "area_ed": s["area_ed"], "area_es": s["area_es"]}
            for s in seqs if not s["area_ed"] > s["area_es"]]
    direction = {
        "n_sequences": len(seqs),
        "n_cfg_ES_before_ED": len(es_first),
        "cfg_ES_before_ED_by_view": {v: sum(s["view"] == v for s in es_first) for v in ("2CH", "4CH")},
        "n_area_ED_gt_area_ES": sum(s["area_ed"] > s["area_es"] for s in seqs),
        "violations": viol,
        "n_ED_index_is_max_LV_area": sum(s["ed_is_max"] for s in seqs),
        "n_ES_index_is_min_LV_area": sum(s["es_is_min"] for s in seqs),
        "n_ED_ES_are_endpoints": sum(s["endpoints"] for s in seqs),
        "n_T_equals_cfg_NbFrame": sum(s["T"] == s["T_cfg"] for s in seqs),
        "lv_dice_seq_EDidx_vs_ED_gt": {"min": min(s["dice_edidx_vs_EDgt"] for s in seqs),
                                       "mean": float(np.mean([s["dice_edidx_vs_EDgt"] for s in seqs]))},
        "lv_dice_seq_ESidx_vs_ES_gt": {"min": min(s["dice_esidx_vs_ESgt"] for s in seqs),
                                       "mean": float(np.mean([s["dice_esidx_vs_ESgt"] for s in seqs]))},
        "n_EDidx_closer_to_ED_gt_than_ES_gt": sum(s["dice_edidx_vs_EDgt"] > s["dice_edidx_vs_ESgt"]
                                                  for s in seqs),
        "n_ESidx_closer_to_ES_gt_than_ED_gt": sum(s["dice_esidx_vs_ESgt"] > s["dice_esidx_vs_EDgt"]
                                                  for s in seqs),
    }
    out = {"septum_side_A4C": septum, "half_sequence_direction": direction,
           "side_to_struct": SIDE_TO_STRUCT,
           "note_2CH": "A2C side assignment is an assumption (standard display relation), "
                       "not checked from the data."}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    if a.sheets:
        val = sp["val"]
        f1 = contact_sheets(a.root, val[:10], "4CH", a.sheets)
        f2 = contact_sheets(a.root, val[10:16], "2CH", a.sheets)
        print("sheets:", len(f1) + len(f2))


if __name__ == "__main__":
    main()
