"""Numeric check of the controlled +/-10% chamber warp on all validation frames.

Usage (from the repository root):
    .venv/bin/python -I scripts/check_warp.py [--root data/camus]
        [--out results/warp_check.json] [--examples checks/warp_minus10]
        [--examples-plus checks/warp_plus10]

For LV cavity and LA on the 200 validation frames and scale in {1.10, 0.90}: IoU between the
box of the warped mask and the analytically scaled box (scale about the centroid), the largest
edge error in px, the area ratio (expected scale^2), whether any other structure disappears,
and the number of image pixels outside the original ultrasound sector whose warped value was
replaced by the original value (chamber_warp default keep_sector=True; masks are not affected). Six -10% examples
(3 LV, 3 LA; first six validation patients, alternating views, ED) and a fixed list of twenty
+10% validation frames (HUMAN_CHECK_PLUS10) are drawn for a visual check. Aggregates only.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fth import LABELS
from fth.boxes import iou, tight_box
from fth.io import DEFAULT_ROOT, load_frame
from fth.prep import split_patients
from fth.warp import chamber_warp, expected_scaled_box

ROOT = DEFAULT_ROOT
SCALES = (1.10, 0.90)

# Fixed list of +10% frames for the human check: (struct, pid, view, phase).
HUMAN_CHECK_PLUS10 = (
    [("la", p, v, ph) for p, v, ph in (
        ("patient0200", "4CH", "ED"), ("patient0206", "4CH", "ES"), ("patient0230", "4CH", "ES"),
        ("patient0236", "2CH", "ES"), ("patient0270", "4CH", "ED"), ("patient0282", "2CH", "ED"),
        ("patient0286", "2CH", "ED"), ("patient0289", "4CH", "ES"), ("patient0290", "2CH", "ES"),
        ("patient0333", "2CH", "ES"))]
    + [("lv", p, v, ph) for p, v, ph in (
        ("patient0247", "2CH", "ES"), ("patient0249", "4CH", "ED"), ("patient0259", "2CH", "ED"),
        ("patient0268", "2CH", "ED"), ("patient0283", "2CH", "ES"), ("patient0298", "2CH", "ED"),
        ("patient0303", "4CH", "ED"), ("patient0308", "4CH", "ED"), ("patient0314", "4CH", "ES"),
        ("patient0328", "4CH", "ES"))])


def one(job):
    pid, view, phase = job
    img, m = load_frame(ROOT, pid, view, phase)
    out = []
    for s in ("lv", "la"):
        lab = LABELS[s]
        for sc in SCALES:
            _, mw, info = chamber_warp(img, m, lab, scale=sc)
            b0, bw = tight_box(m == lab), tight_box(mw == lab)
            be = expected_scaled_box(b0, info["centroid"], sc)
            out.append({"struct": s, "scale": sc, "iou": iou(bw, be),
                        "max_edge_err": float(np.max(np.abs(np.array(bw) - np.array(be)))),
                        "area_ratio": float((mw == lab).sum() / (m == lab).sum()),
                        "lost": int(min(int((mw == v).sum() > 0) for v in LABELS.values()) == 0),
                        "edge_shift": abs(sc - 1) / 2 * (b0[2] - b0[0]),
                        "n_restored": info["n_restored"],
                        "touches_border": bool(b0[0] <= 0 or b0[1] <= 0 or b0[2] >= m.shape[1]
                                               or b0[3] >= m.shape[0])})
    return out


def _init(root):
    global ROOT
    ROOT = root


def example(root, pid, view, phase, s, scale, path):
    """2 x 2 check figure: top row original / warped without overlay; bottom row the same with
    contours (white dashed = original outline of the warped chamber), the original sector outline
    (cyan dotted) and the tight reference box of the chamber (yellow)."""
    from fth.sector import sector_mask
    from fth.viz import CAMUS_CREDIT, setup
    plt = setup()
    img, m = load_frame(root, pid, view, phase)
    lab = LABELS[s]
    iw, mw, info = chamber_warp(img, m, lab, scale=scale)
    sec = sector_mask(img)
    H, W = m.shape
    fig, ax = plt.subplots(2, 2, figsize=(12, 12 * H / W + 1.2))
    tag = f"{s.upper()} x{scale:.2f}"
    for j, (im_, mk_, t) in enumerate(((img, m, "original"), (iw, mw, f"warped {tag}"))):
        ax[0, j].imshow(im_, cmap="gray", vmin=0, vmax=255)
        ax[0, j].set_title(f"{pid} {view} {phase}: {t}", fontsize=10)
        ax[1, j].imshow(im_, cmap="gray", vmin=0, vmax=255)
        for lab2, col in ((2, "lime"), (3, "deepskyblue"), (1, "red")):
            ax[1, j].contour(mk_ == lab2, levels=[0.5], colors=col, linewidths=0.8)
        ax[1, j].contour(sec, levels=[0.5], colors="cyan", linewidths=0.6, linestyles="dotted")
        b = tight_box(mk_ == lab)
        ax[1, j].add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                         ec="yellow", lw=1))
        ax[1, j].set_title(f"{t} + contours, reference box", fontsize=10)
    ax[1, 1].contour(m == lab, levels=[0.5], colors="white", linewidths=0.8, linestyles="dashed")
    for a_ in ax.ravel():
        a_.axis("off")
    fig.suptitle("Controlled 2D warp (not an anatomical change). Contours: LV red, myocardium "
                 "green, LA blue; white dashed = original outline; yellow = tight box;\ncyan "
                 "dotted = original sector (outside it the original pixels are kept; "
                 f"{info['n_restored']} px restored)\n"
                 f"{CAMUS_CREDIT}; right column locally warped inside the original sector",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--out", default="results/warp_check.json")
    ap.add_argument("--examples", default="checks/warp_minus10")
    ap.add_argument("--examples-plus", default="checks/warp_plus10")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    a = ap.parse_args()
    val = split_patients(a.split, a.root)
    jobs = [(p, v, ph) for p in val for v in ("2CH", "4CH") for ph in ("ED", "ES")]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.root,)) as ex:
        rows = [x for L in ex.map(one, jobs, chunksize=4) for x in L]
    summ = {}
    for s in ("lv", "la"):
        for sc in SCALES:
            L = [x for x in rows if x["struct"] == s and x["scale"] == sc]
            g = lambda k: np.array([x[k] for x in L])  # noqa: E731
            summ[f"{s}/x{sc:.2f}"] = {
                "n": len(L), "iou_warped_vs_expected_min": float(g("iou").min()),
                "iou_warped_vs_expected_mean": float(g("iou").mean()),
                "max_edge_err_px_median": float(np.median(g("max_edge_err"))),
                "max_edge_err_px_max": float(g("max_edge_err").max()),
                "area_ratio_mean": float(g("area_ratio").mean()),
                "area_ratio_min": float(g("area_ratio").min()),
                "area_ratio_max": float(g("area_ratio").max()),
                "expected_area_ratio": sc * sc,
                "frames_losing_a_structure": int(g("lost").sum()),
                "mean_true_horizontal_edge_shift_px": float(g("edge_shift").mean()),
                "n_original_box_touching_image_border": int(g("touches_border").sum()),
                "restored_outside_sector_px_median": float(np.median(g("n_restored"))),
                "restored_outside_sector_px_mean": float(g("n_restored").mean()),
                "restored_outside_sector_px_max": int(g("n_restored").max()),
                "frames_with_restored_px": int((g("n_restored") > 0).sum())}
            inner = [x for x in L if not x["touches_border"]]
            if inner:
                summ[f"{s}/x{sc:.2f}"]["not_touching_border"] = {
                    "n": len(inner), "iou_min": float(min(x["iou"] for x in inner)),
                    "max_edge_err_px_max": float(max(x["max_edge_err"] for x in inner)),
                    "area_ratio_min": float(min(x["area_ratio"] for x in inner)),
                    "area_ratio_max": float(max(x["area_ratio"] for x in inner))}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"summary": summ, "frames": f"{a.split}, ED+ES, 2CH+4CH",
                   "keep_sector": "original values outside the original sector"}, f, indent=1)
    print(json.dumps(summ, indent=1))
    if a.examples and a.split == "val":
        os.makedirs(a.examples, exist_ok=True)
        for i, pid in enumerate(val[:6]):
            s = "lv" if i < 3 else "la"
            v = "2CH" if i % 2 == 0 else "4CH"
            example(a.root, pid, v, "ED", s, 0.90,
                    os.path.join(a.examples, f"warp_minus10_{s}_{pid}_{v}_ED.png"))
    if a.examples_plus and a.split == "val":
        os.makedirs(a.examples_plus, exist_ok=True)
        for s, pid, v, ph in HUMAN_CHECK_PLUS10:
            if pid not in val:
                raise ValueError(f"{pid} is not in the {a.split} split")
            example(a.root, pid, v, ph, s, 1.10,
                    os.path.join(a.examples_plus, f"warp_plus10_{s}_{pid}_{v}_{ph}.png"))


if __name__ == "__main__":
    main()
