"""Render the figures of SPEC section 7 from an analysis folder (metrics.json).

Usage (from the repository root):
    # main two-panel figure (writes <out>.png, .svg, .pdf)
    .venv/bin/python -I scripts/make_figures.py main --metrics results/<run>/metrics.json \
        --arm "Zero-shot VLM=zeroshot" --arm "Fine-tuned VLM=vlm_a" \
        --arm "Detector=detector" --arm "U-Net=unet" --out figures/fig_main \
        [--resp-arms "Fine-tuned VLM,Detector,U-Net"] [--watermark TEXT] [--footer TEXT]

    # contraction scatter (needs the predictions and the reference-box index)
    .venv/bin/python -I scripts/make_figures.py scatter --metrics results/<run>/metrics.json \
        --index data/derived/index_<split>.json \
        --arm "Fine-tuned VLM=vlm_a" --arm "Detector=detector" --arm "U-Net=unet" \
        --pred "Fine-tuned VLM=preds/vlm_a.jsonl" --pred "Detector=preds/detector.jsonl" \
        --pred "U-Net=preds/unet.jsonl" --out figures/fig_scatter.png [--watermark TEXT]

    # dose figure: R (centered) against mean IoU, checkpoints joined in training order
    .venv/bin/python -I scripts/make_figures.py dose --metrics results/<run>/metrics.json \
        --arm "VLM epoch 1=vlm_a_ep1" --arm "VLM epoch 3=vlm_a" --arm "U-Net=unet" \
        --path "VLM epoch 1,VLM epoch 3" --out figures/fig_dose.png [--watermark TEXT]

    # main figure of the 2026-11-26 design: three scatter panels of true vs predicted centered
    # edge change (tuned VLM, detector, U-Net) + P1/P2 interval panel (test; CV row if given)
    .venv/bin/python -I scripts/make_figures.py edges --metrics results/test/metrics.json \
        --index data/derived/index_test.json --vlm PREDS --detector PREDS --unet PREDS \
        [--cv-metrics results/cv/metrics_cv.json] [--main-recipe results/main_recipe.json] \
        [--p1 unet-vlm_a_ep6] [--p2 detector-vlm_a_ep6] --out figures/fig_edges

Arms are given as "Display label=metrics key" in display order; keys missing from the metrics
are skipped. The split of the scatter figure is read from metrics.json (meta.split); its patient
list comes from fth.io.load_split (the test split only with FTH_UNSEAL_TEST=1).
"""
import argparse
import json
import os

from fth import figures as F
from fth.compat import load_json


def _pairs(items, what):
    out = []
    for s in items or []:
        if "=" not in s:
            raise SystemExit(f"{what} must look like 'Label=value', got {s!r}")
        lab, val = s.split("=", 1)
        out.append((lab.strip(), val.strip()))
    return out


def _colors(items):
    return dict(_pairs(items, "--color")) or None


def cmd_main(a, metrics):
    arms = _pairs(a.arm, "--arm")
    resp = [s.strip() for s in a.resp_arms.split(",")] if a.resp_arms else None
    base = a.out[:-4] if a.out.endswith(".png") else a.out
    res = F.main_figure(metrics, arms, base, resp_arms=resp, watermark=a.watermark,
                        footer=a.footer, colors=_colors(a.color))
    return res["files"], {"not_interpretable": res["not_interpretable"],
                          "responsiveness_drawn": res["resp_drawn"]}


def cmd_scatter(a, metrics):
    from fth.io import load_split
    from fth.predio import read_predictions
    # arms absent from the metrics (e.g. no detector run) are skipped
    arms = [(lab, key) for lab, key in _pairs(a.arm, "--arm")
            if key in metrics.get("contraction", {})]
    preds = dict(_pairs(a.pred, "--pred"))
    split = metrics["meta"]["split"]
    patients = load_split(a.root, include_test=(split == "test"))[split]
    index = json.load(open(a.index))
    points = {}
    for lab, _ in arms:
        if lab not in preds:
            raise SystemExit(f"no --pred for arm {lab!r}")
        p, _ = read_predictions(preds[lab])
        points[lab] = F.contraction_points(index, p, split, patients)
    res = F.scatter_figure(points, metrics, arms, a.out, watermark=a.watermark,
                           footer=a.footer, colors=_colors(a.color))
    return res["files"], {lab: {k: v for k, v in d.items()} for lab, d in res["panels"].items()}


def cmd_dose(a, metrics):
    arms = _pairs(a.arm, "--arm")
    path = [s.strip() for s in a.path.split(",")] if a.path else []
    res = F.dose_figure(metrics, arms, a.out, path_labels=path, watermark=a.watermark,
                        footer=a.footer, colors=_colors(a.color))
    return res["files"], {"skipped_not_interpretable": res["skipped"]}


def cmd_edges(a, metrics):
    from fth.io import load_split
    from fth.predio import read_predictions
    split = metrics["meta"]["split"]
    patients = load_split(a.root, include_test=(split == "test"))[split]
    index = json.load(open(a.index))
    E = metrics.get("meta", {}).get("main_epochs")
    if a.main_recipe and os.path.isfile(a.main_recipe):
        E = json.load(open(a.main_recipe))["main_epochs"]
    E = E or 6
    p1 = a.p1 or f"unet-vlm_a_ep{E}"
    p2 = a.p2 or f"detector-vlm_a_ep{E}"
    panels = []
    for title, role, path in ((a.vlm_label or f"Fine-tuned VLM ({E} epochs)", "vlm", a.vlm),
                              ("Detector (same box labels)", "detector", a.detector),
                              ("U-Net (trained on outlines)", "unet", a.unet)):
        if path and os.path.isfile(path):
            dt, dp, _, _ = F.centered_edge_changes(index, read_predictions(path)[0], split,
                                                  patients)
            panels.append((title, role, (dt, dp)))
        else:
            panels.append((title, role, None))
    sname = F.SPLIT_NAMES.get(split, split)
    rows = [(f"U-Net minus VLM ({sname})", F.contrast_ci(metrics, p1), "test"),
            (f"Detector minus VLM ({sname})", F.contrast_ci(metrics, p2), "test")]
    if a.cv_metrics:
        cv = load_json(a.cv_metrics)
        for lab, key in (("U-Net minus VLM (cross-validation)", f"P1 (main, ep{E}): unet - vlm_ep{E}"),
                         ("Detector minus VLM (cross-validation)",
                          f"P2 (main, ep{E}): detector - vlm_ep{E}")):
            node = cv.get("contrasts", {}).get(key, {}).get("lv", {}).get("r_sys_centered")
            rows.append((lab, F.est_ci(node), "cv"))
    footer = a.footer or (F.default_footer(metrics) + " Data: CAMUS (Leclerc et al., IEEE TMI "
                          "2019), CC BY-NC-SA 4.0; no image shown.")
    res = F.edge_change_figure(panels, a.out[:-4] if a.out.endswith(".png") else a.out, rows,
                               watermark=a.watermark, footer=footer)
    return res["files"], {"panels": res["panels"], "intervals": res["intervals"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("edges")
    e.add_argument("--metrics", required=True)
    e.add_argument("--index", required=True)
    e.add_argument("--vlm")
    e.add_argument("--vlm-label", default=None)
    e.add_argument("--detector")
    e.add_argument("--unet")
    e.add_argument("--cv-metrics")
    e.add_argument("--main-recipe", default="results/main_recipe.json")
    e.add_argument("--p1")
    e.add_argument("--p2")
    e.add_argument("--root", default="data/camus")
    e.add_argument("--out", required=True)
    e.add_argument("--watermark", default=None)
    e.add_argument("--footer", default=None)
    for name in ("main", "scatter", "dose"):
        p = sub.add_parser(name)
        p.add_argument("--metrics", required=True)
        p.add_argument("--arm", action="append", required=True,
                       help="'Display label=metrics key', repeated, in display order")
        p.add_argument("--out", required=True)
        p.add_argument("--watermark", default=None)
        p.add_argument("--footer", default=None)
        p.add_argument("--color", action="append", help="'Display label=#rrggbb' override")
        if name == "main":
            p.add_argument("--resp-arms", default=None,
                           help="comma-separated labels for the responsiveness panel")
        if name == "scatter":
            p.add_argument("--index", required=True)
            p.add_argument("--pred", action="append", required=True,
                           help="'Display label=predictions.jsonl'")
            p.add_argument("--root", default="data/camus")
        if name == "dose":
            p.add_argument("--path", default=None,
                           help="comma-separated labels joined in training order")
    a = ap.parse_args()
    metrics = load_json(a.metrics)   # accepts the British keys of earlier outputs
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    files, info = {"main": cmd_main, "scatter": cmd_scatter, "dose": cmd_dose,
                   "edges": cmd_edges}[a.cmd](a, metrics)
    for f in files:
        print(f"wrote {f} ({os.path.getsize(f) / 1024:.0f} KB)")
    print(json.dumps(info, default=str))


if __name__ == "__main__":
    main()
